"""Build the NHANES wrist-worn accelerometer acquisition benchmark (WEAR-NHANES).

Device: ActiGraph GT3X+ on the non-dominant wrist, worn continuously for up to
9 days (NHANES 2011-2012 + 2013-2014 Physical Activity Monitor component).

Task: predict self-reported physical functional limitation from wearable-derived
daily activity features.  Monitoring intensity k = number of funded wear-days.
q_{i,(1..K)} = per-day predicted probabilities sorted in descending order,
r_i = mean over the participant's days.

Only accelerometer-derived features enter the risk model; demographics are held
out and used solely as sensitive-group attributes in the allocation study.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/nhanes")
ART = os.path.join(ROOT, "derived")
os.makedirs(ART, exist_ok=True)
K = 5
SEED = 20260818
FEATS = ["mims", "mims_rate", "wake_wear", "sleep_wear", "nonwear", "lux", "lux_rate",
         "weekend", "sleep_frac", "mims_p_mean", "mims_p_std", "mims_rel",
         "mims_p_min", "mims_p_max", "wake_p_mean"]

QUOTE_B = "b'"


def _read(name, suf):
    return pd.read_sas(os.path.join(DATA, name + "_" + suf + ".xpt"), format="xport")


def load_cycle(suf):
    day, hd = _read("PAXDAY", suf), _read("PAXHD", suf)
    demo, pfq = _read("DEMO", suf), _read("PFQ", suf)
    day = day.merge(hd.loc[hd["PAXSTS"] == 1, ["SEQN"]], on="SEQN", how="inner")
    day["PAXDAYWD"] = pd.to_numeric(day["PAXDAYWD"].astype(str).str.strip(QUOTE_B), errors="coerce")
    day["PAXDAYD"] = pd.to_numeric(day["PAXDAYD"].astype(str).str.strip(QUOTE_B), errors="coerce")
    for c in day.columns:                      # XPT encodes structural zeros as ~5.4e-79
        if pd.api.types.is_float_dtype(day[c]):
            day.loc[day[c].abs() < 1e-60, c] = 0.0
    # --- measured adherence / burden traces over the full 9-day wear protocol ---
    day["valid_day"] = ((day["PAXQFD"] == 0) & (day["PAXWWMD"] >= 600)
                        & (day["PAXVMD"] >= 1368)).astype(float)
    day["nonwear_frac"] = day["PAXNWMD"] / 1440.0
    adh = day.pivot_table(index="SEQN", columns="PAXDAYD", values="valid_day", aggfunc="max")
    adh = adh.reindex(columns=range(1, 10)).fillna(0.0)
    adh.columns = ["valid" + str(int(c)) for c in adh.columns]
    adh["nonwear_frac"] = day.groupby("SEQN")["nonwear_frac"].mean()
    adh["n_valid_total"] = day.groupby("SEQN")["valid_day"].sum()
    globals().setdefault("_ADH", []).append(adh.reset_index())

    day = day[day["valid_day"] == 1].copy()

    day["mims"] = day["PAXMTSD"]
    day["mims_rate"] = day["PAXMTSD"] / day["PAXWWMD"].clip(lower=1)
    day["wake_wear"] = day["PAXWWMD"]
    day["sleep_wear"] = day["PAXSWMD"]
    day["nonwear"] = day["PAXNWMD"]
    day["lux"] = np.log1p(day["PAXLXSD"])
    day["lux_rate"] = day["PAXLXSD"] / day["PAXWWMD"].clip(lower=1)
    day["weekend"] = day["PAXDAYWD"].isin([1, 7]).astype(float)
    day["sleep_frac"] = day["PAXSWMD"] / (day["PAXSWMD"] + day["PAXWWMD"]).clip(lower=1)
    g = day.groupby("SEQN")["mims"]
    day["mims_p_mean"] = day["SEQN"].map(g.mean())
    day["mims_p_std"] = day["SEQN"].map(g.std()).fillna(0.0)
    day["mims_p_min"] = day["SEQN"].map(g.min())
    day["mims_p_max"] = day["SEQN"].map(g.max())
    day["wake_p_mean"] = day["SEQN"].map(day.groupby("SEQN")["wake_wear"].mean())
    day["mims_rel"] = day["mims"] / day["mims_p_mean"].clip(lower=1e-6)

    # Label: any self-reported physical functional limitation (asked of all adults 20+).
    scr = ["PFQ049", "PFQ051", "PFQ054", "PFQ059"]
    P = pfq[["SEQN"] + scr].copy()
    for c in scr:
        P[c] = P[c].where(P[c] <= 2)
    P["label"] = (P[scr] == 1).any(axis=1).astype(float)
    P.loc[P[scr].isna().all(axis=1), "label"] = np.nan

    demo = demo[["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "INDFMPIR"]]
    day = day.merge(demo, on="SEQN", how="inner").merge(P[["SEQN", "label"]], on="SEQN", how="inner")
    day["cycle"] = suf
    return day


def _ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e, n = 0.0, len(y)
    for i in range(bins):
        s = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if s.sum():
            e += s.sum() / n * abs(y[s].mean() - p[s].mean())
    return e


def main():
    day = pd.concat([load_cycle(s) for s in ["G", "H"]], ignore_index=True)
    day = day[(day["RIDAGEYR"] >= 20) & day["label"].notna()]
    cnt = day.groupby("SEQN").size()
    day = day[day["SEQN"].isin(cnt[cnt >= K].index)].copy()
    day = day.sort_values(["SEQN", "PAXDAYD"]).groupby("SEQN").head(K).reset_index(drop=True)

    seqn = np.sort(day["SEQN"].unique())
    rng = np.random.default_rng(SEED)
    fold = pd.Series(rng.integers(1, 11, size=len(seqn)), index=seqn)
    day["fold"] = day["SEQN"].map(fold)
    day["split"] = "heldout"

    # 10-fold cross-fitting: every participant's risk score is produced by a model
    # that never saw that participant.  The fold immediately preceding the held-out
    # fold is used for isotonic calibration, so calibration is also out-of-sample.
    day["p"] = np.nan
    for f in range(1, 11):
        cal = f % 10 + 1
        tr = (~day["fold"].isin([f, cal])).values
        ca = (day["fold"] == cal).values
        ho = (day["fold"] == f).values
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             random_state=SEED + f)
        clf.fit(day.loc[tr, FEATS].values, day.loc[tr, "label"].values)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(clf.predict_proba(day.loc[ca, FEATS].values)[:, 1], day.loc[ca, "label"].values)
        day.loc[ho, "p"] = np.clip(iso.predict(clf.predict_proba(day.loc[ho, FEATS].values)[:, 1]),
                                   1e-4, 1 - 1e-4)
    assert day["p"].notna().all()

    te = np.ones(len(day), dtype=bool)
    m = {"auroc_day": float(roc_auc_score(day.loc[te, "label"], day.loc[te, "p"])),
         "auprc_day": float(average_precision_score(day.loc[te, "label"], day.loc[te, "p"])),
         "brier_day": float(brier_score_loss(day.loc[te, "label"], day.loc[te, "p"]))}

    piv = day.pivot_table(index="SEQN", columns=day.groupby("SEQN").cumcount(), values="p")
    piv.columns = ["p" + str(c + 1) for c in piv.columns]
    meta = day.groupby("SEQN").agg(sex=("RIAGENDR", "first"), age=("RIDAGEYR", "first"),
                                   race=("RIDRETH3", "first"), pir=("INDFMPIR", "first"),
                                   label_abnormal=("label", "first"), fold=("fold", "first"),
                                   split=("split", "first"), cycle=("cycle", "first")).reset_index()
    rec = meta.merge(piv.reset_index(), on="SEQN")
    qc = ["p" + str(k + 1) for k in range(K)]
    qs = np.sort(rec[qc].values, axis=1)[:, ::-1]
    for k in range(K):
        rec["q" + str(k + 1)] = qs[:, k]
    rec["r"] = rec[qc].mean(axis=1)
    rec["sex"] = (rec["sex"] == 1).astype(int)
    rec["age_group"] = (rec["age"] >= 65).astype(int)
    rec["minority"] = (~rec["race"].isin([3.0])).astype(int)
    rec["low_income"] = (rec["pir"].fillna(rec["pir"].median()) < 2.0).astype(int)
    adh = pd.concat(_ADH, ignore_index=True).drop_duplicates("SEQN")
    rec = rec.merge(adh, on="SEQN", how="left")
    vcols = ["valid" + str(j) for j in range(1, 10)]
    rec[vcols] = rec[vcols].fillna(0.0)
    # measured adherence a_i(k) = fraction of the first k protocol days actually delivered
    V = rec[vcols].values
    for k in range(1, K + 1):
        rec["a" + str(k)] = V[:, :k].mean(axis=1)

    te2 = np.ones(len(rec), dtype=bool)
    m.update({"n_participants": int(len(rec)), "n_heldout": int(len(rec)),
              "prevalence": float(rec["label_abnormal"].mean()),
              "auroc_record": float(roc_auc_score(rec.loc[te2, "label_abnormal"], rec.loc[te2, "r"])),
              "auprc_record": float(average_precision_score(rec.loc[te2, "label_abnormal"], rec.loc[te2, "r"])),
              "brier_record": float(brier_score_loss(rec.loc[te2, "label_abnormal"], rec.loc[te2, "r"])),
              "ece_record": float(_ece(rec.loc[te2, "label_abnormal"].values, rec.loc[te2, "r"].values))})
    for nm, mask in [("male", rec.sex == 1), ("female", rec.sex == 0),
                     ("age_lt65", rec.age < 65), ("age_ge65", rec.age >= 65),
                     ("nonminority", rec.minority == 0), ("minority", rec.minority == 1),
                     ("high_income", rec.low_income == 0), ("low_income", rec.low_income == 1)]:
        s = te2 & mask.values
        if s.sum() > 30 and rec.loc[s, "label_abnormal"].nunique() > 1:
            m["auroc_" + nm] = float(roc_auc_score(rec.loc[s, "label_abnormal"], rec.loc[s, "r"]))
    for a, b in [("male", "female"), ("age_lt65", "age_ge65"),
                 ("nonminority", "minority"), ("high_income", "low_income")]:
        if ("auroc_" + a) in m and ("auroc_" + b) in m:
            m["gap_" + a + "_" + b] = abs(m["auroc_" + a] - m["auroc_" + b])
    m["adherence_a5_mean"] = float(rec["a5"].mean())
    m["adherence_a5_age_ge65"] = float(rec.loc[rec.age >= 65, "a5"].mean())
    m["adherence_a5_age_lt65"] = float(rec.loc[rec.age < 65, "a5"].mean())
    m["adherence_a5_low_income"] = float(rec.loc[rec.low_income == 1, "a5"].mean())
    m["adherence_a5_high_income"] = float(rec.loc[rec.low_income == 0, "a5"].mean())
    m["nonwear_frac_mean"] = float(rec["nonwear_frac"].mean())
    m["nonwear_low_income"] = float(rec.loc[rec.low_income == 1, "nonwear_frac"].mean())
    m["nonwear_high_income"] = float(rec.loc[rec.low_income == 0, "nonwear_frac"].mean())
    day[["SEQN", "PAXDAYD", "fold", "label"] + FEATS].to_parquet(
        os.path.join(ART, "nhanes_days.parquet"), index=False)
    rec.to_parquet(os.path.join(ART, "nhanes_predictions.parquet"), index=False)
    with open(os.path.join(ART, "nhanes_risk_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
