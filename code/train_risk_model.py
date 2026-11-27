"""Train risk model on extracted PTB-XL features.

Trains a HistGradientBoostingClassifier on slice-level features to predict
binary abnormal vs normal, then aggregates slice-level probabilities into
record-level r_i and per-slice q_{i,1..K}. Reports AUROC/AUPRC overall and
stratified by sex and age.

Outputs:
    derived/risk_predictions.parquet  : one row per record with r, q1..qK, label, sex, age_group, fold
    derived/risk_model_metrics.json    : AUROC, AUPRC, Brier, ECE, stratified gaps
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="derived/features_ptbxl_100hz_2s.parquet")
    ap.add_argument("--train-folds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--val-fold", type=int, default=9)
    ap.add_argument("--test-fold", type=int, default=10)
    ap.add_argument("--output-predictions", default="derived/risk_predictions.parquet")
    ap.add_argument("--output-metrics", default="derived/risk_model_metrics.json")
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    args = ap.parse_args()

    df = pd.read_parquet(args.features)
    print(f"Loaded {len(df)} slice rows, {df['ecg_id'].nunique()} records", flush=True)

    feat_cols = [c for c in df.columns if c.startswith("f")]

    train_df = df[df.strat_fold.isin(args.train_folds)].copy()
    val_df = df[df.strat_fold == args.val_fold].copy()
    test_df = df[df.strat_fold == args.test_fold].copy()
    print(f"train slices: {len(train_df)}, val slices: {len(val_df)}, test slices: {len(test_df)}", flush=True)

    X_train = train_df[feat_cols].values
    y_train = train_df["label_abnormal"].values
    X_val = val_df[feat_cols].values
    y_val = val_df["label_abnormal"].values
    X_test = test_df[feat_cols].values
    y_test = test_df["label_abnormal"].values

    t0 = time.time()
    model = HistGradientBoostingClassifier(
        max_iter=args.max_iter, max_depth=args.max_depth, learning_rate=args.learning_rate,
        early_stopping=True, validation_fraction=0.1, random_state=0, verbose=0,
    )
    model.fit(X_train, y_train)
    print(f"Trained in {time.time()-t0:.1f}s, n_iter={getattr(model,'n_iter_','?')}", flush=True)

    # slice-level probabilities
    pred_train = model.predict_proba(X_train)[:, 1]
    pred_val = model.predict_proba(X_val)[:, 1]
    pred_test = model.predict_proba(X_test)[:, 1]

    auroc_test = float(roc_auc_score(y_test, pred_test))
    auprc_test = float(average_precision_score(y_test, pred_test))
    brier_test = float(brier_score_loss(y_test, pred_test))
    ece_test = expected_calibration_error(y_test, pred_test)
    auroc_val = float(roc_auc_score(y_val, pred_val))

    # stratified AUROC
    def strat_metric(metric_fn, y, p, mask):
        try:
            return float(metric_fn(y[mask], p[mask])) if mask.sum() > 10 else float("nan")
        except Exception:
            return float("nan")

    sex_test = test_df["sex"].values
    age_test = test_df["age_group"].values
    auroc_male = strat_metric(roc_auc_score, y_test, pred_test, sex_test == 1)
    auroc_female = strat_metric(roc_auc_score, y_test, pred_test, sex_test == 0)
    auroc_young = strat_metric(roc_auc_score, y_test, pred_test, age_test == 0)
    auroc_old = strat_metric(roc_auc_score, y_test, pred_test, age_test == 1)

    # Aggregate to record level: r_i = mean(prob over 5 slices); q_ij = each slice prob
    def record_aggregate(sub: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
        sub = sub.copy().reset_index(drop=True)
        sub["prob_slice"] = probs
        pivot = sub.pivot_table(index=["ecg_id", "patient_id", "sex", "age", "age_group", "strat_fold", "label_abnormal"],
                                columns="slice_id", values="prob_slice").reset_index()
        pivot = pivot.rename(columns={i: f"q{i+1}" for i in range(5)})
        # r_i: record-level abnormal probability = mean over slices
        pivot["r"] = pivot[[f"q{i+1}" for i in range(5)]].mean(axis=1)
        return pivot

    train_rec = record_aggregate(train_df, pred_train)
    val_rec = record_aggregate(val_df, pred_val)
    test_rec = record_aggregate(test_df, pred_test)

    # record-level AUROC
    auroc_test_rec = float(roc_auc_score(test_rec["label_abnormal"].values, test_rec["r"].values))
    auprc_test_rec = float(average_precision_score(test_rec["label_abnormal"].values, test_rec["r"].values))

    metrics = {
        "auroc_test_slice": auroc_test,
        "auprc_test_slice": auprc_test,
        "brier_test_slice": brier_test,
        "ece_test_slice": ece_test,
        "auroc_val_slice": auroc_val,
        "auroc_test_record": auroc_test_rec,
        "auprc_test_record": auprc_test_rec,
        "auroc_male_test": auroc_male,
        "auroc_female_test": auroc_female,
        "sex_auroc_gap": float(abs(auroc_male - auroc_female)),
        "auroc_young_test": auroc_young,
        "auroc_old_test": auroc_old,
        "age_auroc_gap": float(abs(auroc_young - auroc_old)),
        "n_train_slices": int(len(X_train)),
        "n_val_slices": int(len(X_val)),
        "n_test_slices": int(len(X_test)),
        "n_train_records": int(train_rec["ecg_id"].nunique()),
        "n_test_records": int(test_rec["ecg_id"].nunique()),
        "fit_seconds": float(time.time() - t0),
    }
    print(json.dumps(metrics, indent=2), flush=True)

    all_rec = pd.concat([train_rec.assign(split="train"),
                         val_rec.assign(split="val"),
                         test_rec.assign(split="test")], ignore_index=True)
    os.makedirs(os.path.dirname(args.output_predictions) or ".", exist_ok=True)
    all_rec.to_parquet(args.output_predictions)
    with open(args.output_metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote {args.output_predictions} ({len(all_rec)} rows) and {args.output_metrics}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
