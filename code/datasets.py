"""Benchmark loaders: PTB-XL clinical ECG and WEAR-NHANES wrist accelerometer."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from alloc_core import build_instance, Instance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "derived")

GROUP_AXES = {
    "ptbxl": {"age": "age_group", "sex": "sex", "age4": "age4",
              "age8": "age8", "age4sex": "age4sex"},
    "nhanes": {"age": "age_group", "income": "low_income", "sex": "sex",
               "race": "minority", "age_income": "age_income",
               "age4": "age4", "age8": "age8", "age4sex": "age4sex"},
}
# number of groups each axis induces (used by the group-scaling study)
AXIS_M = {"age": 2, "sex": 2, "income": 2, "race": 2,
          "age4": 4, "age_income": 4, "age8": 8, "age4sex": 8}


def load_pool(name: str) -> pd.DataFrame:
    if name == "ptbxl":
        df = pd.read_parquet(os.path.join(ART, "risk_predictions.parquet"))
        df = df[df["split"].isin(["val", "test"])].reset_index(drop=True)
        df["age4"] = pd.cut(df["age"], [-1, 49, 64, 74, 200], labels=[0, 1, 2, 3]).astype(int)
        df["age8"] = pd.qcut(df["age"].rank(method="first"), 8, labels=False).astype(int)
        df["age4sex"] = df["age4"].astype(int) * 2 + df["sex"].astype(int)
    elif name == "nhanes":
        df = pd.read_parquet(os.path.join(ART, "nhanes_predictions.parquet")).reset_index(drop=True)
        df["age_income"] = df["age_group"].astype(int) * 2 + df["low_income"].astype(int)
        df["age4"] = pd.cut(df["age"], [-1, 39, 54, 69, 200], labels=[0, 1, 2, 3]).astype(int)
        df["age8"] = pd.qcut(df["age"].rank(method="first"), 8, labels=False).astype(int)
        df["age4sex"] = df["age4"].astype(int) * 2 + df["sex"].astype(int)
    else:
        raise ValueError(name)
    df["_row"] = np.arange(len(df))
    return df


def preinfo_nhanes(pool: pd.DataFrame, K: int = 5) -> dict:
    """Pre-acquisition information for WEAR-NHANES.

    Uses only demographics and the baseline screening day (the first valid day),
    never the days whose funding is being decided.  Risk, adherence a(K) and the
    non-wear fraction are predicted with 10-fold cross-fitting, so no participant's
    own outcome or future wear log enters their prediction.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import roc_auc_score
    days = pd.read_parquet(os.path.join(ART, "nhanes_days.parquet"))
    day1 = days.sort_values(["SEQN", "PAXDAYD"]).groupby("SEQN").first()
    per_day = ["mims", "mims_rate", "wake_wear", "sleep_wear", "nonwear", "lux",
               "lux_rate", "weekend", "sleep_frac"]            # no participant-level aggregates
    X = pool[["SEQN", "age", "sex", "race", "pir"]].merge(
        day1[per_day].reset_index(), on="SEQN", how="left")
    feats = ["age", "sex", "race", "pir"] + per_day
    Xv = X[feats].to_numpy(float)
    folds = pool["fold"].to_numpy(int)
    y = pool["label_abnormal"].to_numpy(int)
    aK = pool[f"a{K}"].to_numpy(float)
    nw = pool["nonwear_frac"].to_numpy(float)
    r = np.zeros(len(pool)); ahat = np.zeros(len(pool)); nwhat = np.zeros(len(pool))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        c = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
        c.fit(Xv[tr], y[tr]); r[te] = c.predict_proba(Xv[te])[:, 1]
        ra = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
        ra.fit(Xv[tr], aK[tr]); ahat[te] = ra.predict(Xv[te])
        rn = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
        rn.fit(Xv[tr], nw[tr]); nwhat[te] = rn.predict(Xv[te])
    # adherence curve: population shape a(k) / a(K), rescaled by the predicted a(K)
    shape = np.array([pool[f"a{k}"].mean() for k in range(1, K + 1)]) / max(aK.mean(), 1e-9)
    a_pre = np.clip(np.clip(ahat, 0, 1)[:, None] * shape[None, :], 0, 1)
    return dict(r=np.clip(r, 1e-4, 1 - 1e-4), a=a_pre, nonwear=np.clip(nwhat, 0, 1),
                auc=float(roc_auc_score(y, r)),
                a_mae=float(np.abs(np.clip(ahat, 0, 1) - aK).mean()))


def make_instance(pool: pd.DataFrame, name: str, n: int, rng, K: int = 5,
                  group_axis: str = None, beta: float = 0.01,
                  score_noise: float = 0.0, group_bias: float = 0.0,
                  bias_group: int = 0, r_override: np.ndarray = None,
                  pre: dict = None) -> Instance:
    """Sample n participants and build an allocation instance.

    score_noise  additive Gaussian noise on the risk information given to the allocator
    group_bias   systematic downward shift applied to `bias_group`'s reported risk
                 (models a risk model that under-estimates an under-represented group)
    """
    axis = group_axis or "age"
    col = GROUP_AXES[name][axis]
    idx = rng.choice(len(pool), size=n, replace=(n > len(pool)))
    sub = pool.iloc[idx]
    r = sub["r"].to_numpy(float) if r_override is None else np.asarray(r_override)[idx]
    # PTB-XL: a reviewer reads the k most suspicious slices first (sorted q);
    # WEAR-NHANES: funded days are the first k in calendar order (chronological p)
    qcol = "p" if name == "nhanes" else "q"
    q = np.stack([sub[f"{qcol}{k}"].to_numpy(float) for k in range(1, K + 1)], axis=1)

    if score_noise > 0 or group_bias != 0:
        grp = sub[col].to_numpy(int)
        pert = rng.normal(0.0, score_noise, size=r.shape) if score_noise > 0 else 0.0
        shift = -group_bias * (grp == bias_group)
        r = np.clip(r + pert + shift, 1e-4, 1 - 1e-4)
        q = np.clip(q + (pert[:, None] if score_noise > 0 else 0.0)
                    + shift[:, None], 1e-4, 1 - 1e-4)
        if name != "nhanes":
            q = np.sort(q, axis=1)[:, ::-1]

    older = (sub["age"].to_numpy(float) >= 65).astype(float)
    if pre is not None:                      # pre-acquisition information only
        rp = pre["r"][idx]
        q = np.repeat(rp[:, None], K, axis=1)   # no per-unit signal before acquisition
        return build_instance(rp, q, sub[col].to_numpy(int), sub["label_abnormal"].to_numpy(int),
                              sub["_row"].to_numpy(int), K=K, beta=beta,
                              a_meas=pre["a"][idx], burden=1.0 + 4.0 * pre["nonwear"][idx],
                              older=older)
    if name == "nhanes":
        a_meas = np.stack([sub[f"a{k}"].to_numpy(float) for k in range(1, K + 1)], axis=1)
        burden = 1.0 + 4.0 * sub["nonwear_frac"].to_numpy(float)
        inst = build_instance(r, q, sub[col].to_numpy(int), sub["label_abnormal"].to_numpy(int),
                              sub["_row"].to_numpy(int), K=K, beta=beta,
                              a_meas=a_meas, burden=burden, older=older)
    else:
        inst = build_instance(r, q, sub[col].to_numpy(int), sub["label_abnormal"].to_numpy(int),
                              sub["_row"].to_numpy(int), K=K, beta=beta, older=older)
    return inst


DATASET_META = {
    "ptbxl": dict(label="PTB-XL", modality="clinical 12-lead ECG",
                  default_axis="age", axis_name="age ($<\\!65$ / $\\ge\\!65$)"),
    "nhanes": dict(label="WEAR-NHANES", modality="wrist accelerometer",
                   default_axis="income", axis_name="income (PIR $\\ge\\!2$ / $<\\!2$)"),
}
