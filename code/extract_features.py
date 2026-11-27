"""Extract handcrafted ECG features from PTB-XL records100 (100Hz, 10s, 12 leads).

For each record, slice the 1000-sample, 12-lead signal into 5 contiguous 2-second
slices (200 samples each). Per slice and per lead, compute 14 features:
    mean, std, min, max, median, RMS, skewness, kurtosis, zero-crossing rate,
    signal energy, first-difference energy, FFT band power (low/mid/high).

Total dimension per slice: 12 leads * 14 features = 168.

Output: a parquet file with one row per slice with columns ecg_id, patient_id,
slice_id, label_abnormal, sex, age, age_group, strat_fold, plus f0..f167.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
import time
import warnings
from typing import Dict

import numpy as np
import pandas as pd
import wfdb
from scipy.fft import rfft
from tqdm import tqdm

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SLICE_SECONDS = 2
SR = 100  # Hz for records100
SLICE_LEN = SR * SLICE_SECONDS  # 200
N_SLICES = 5  # 10 seconds / 2 seconds
FEAT_PER_LEAD = 14


def feat_slice(x: np.ndarray) -> np.ndarray:
    """x: [200, 12] -> [168]"""
    out = np.empty(12 * FEAT_PER_LEAD, dtype=np.float32)
    for j in range(12):
        v = x[:, j].astype(np.float64)
        idx = j * FEAT_PER_LEAD
        out[idx + 0] = v.mean()
        out[idx + 1] = v.std()
        out[idx + 2] = v.min()
        out[idx + 3] = v.max()
        out[idx + 4] = np.median(v)
        out[idx + 5] = float(np.sqrt(np.mean(v * v)))
        # skew/kurt
        m = v.mean(); std = v.std() + 1e-12
        out[idx + 6] = float(((v - m) ** 3).mean() / (std ** 3))
        out[idx + 7] = float(((v - m) ** 4).mean() / (std ** 4)) - 3.0
        # zero-crossing rate
        zc = ((v[:-1] * v[1:]) < 0).sum()
        out[idx + 8] = float(zc) / max(1, len(v) - 1)
        # energy
        out[idx + 9] = float((v * v).sum())
        # first-difference energy
        dv = np.diff(v)
        out[idx + 10] = float((dv * dv).sum())
        # FFT band power
        f = np.abs(rfft(v))
        n = len(f)
        # split into 3 bands roughly equal
        b1 = n // 3
        b2 = 2 * n // 3
        out[idx + 11] = float((f[:b1] ** 2).sum())
        out[idx + 12] = float((f[b1:b2] ** 2).sum())
        out[idx + 13] = float((f[b2:] ** 2).sum())
    return out


def feat_record(signal: np.ndarray) -> np.ndarray:
    """signal: [1000, 12] -> [5, 168]"""
    out = np.empty((N_SLICES, 12 * FEAT_PER_LEAD), dtype=np.float32)
    for s in range(N_SLICES):
        out[s] = feat_slice(signal[s * SLICE_LEN: (s + 1) * SLICE_LEN, :])
    return out


def derive_abnormal_label(scp_codes_str: str) -> int:
    """label_abnormal = 1 iff scp_codes does not contain a NORM-only diagnosis.

    Following PTB-XL convention: NORM is the normal class.
    """
    try:
        d = ast.literal_eval(scp_codes_str)
    except Exception:
        return 1
    # If only NORM (and possibly SR sinus rhythm), label as 0
    diag = set(d.keys())
    # remove rhythm-only entries that are typically benign
    is_normal = ("NORM" in diag) and (len(diag - {"NORM", "SR"}) == 0)
    return 0 if is_normal else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/ptbxl")
    ap.add_argument("--output", default="derived/features_ptbxl_100hz_2s.parquet")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N records (0 = all)")
    ap.add_argument("--skip-missing", action="store_true", default=True)
    ap.add_argument("--strict-fold", action="store_true", default=False,
                    help="Skip records missing files; continue if false")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df = pd.read_csv(os.path.join(args.data_dir, "ptbxl_database.csv"), index_col="ecg_id")
    if args.limit:
        df = df.iloc[: args.limit]

    # truncate age >89 to 90 per protocol; drop missing sex
    df = df[df.sex.isin([0, 1])].copy()
    df["age"] = df["age"].clip(upper=90)
    df["age_group"] = (df["age"] >= 65).astype(int)
    df["label_abnormal"] = df["scp_codes"].astype(str).map(derive_abnormal_label)

    # keep only first record per patient to avoid leakage
    df = df.sort_index().drop_duplicates(subset=["patient_id"], keep="first")

    rows = []
    skipped = 0
    print(f"Extracting features for {len(df)} records...", flush=True)
    t0 = time.time()
    for ecg_id, row in tqdm(df.iterrows(), total=len(df)):
        rel = row["filename_lr"]
        path = os.path.join(args.data_dir, rel)
        # rdrecord wants base name without extension
        if not os.path.exists(path + ".hea") or not os.path.exists(path + ".dat"):
            skipped += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rec = wfdb.rdrecord(path)
            signal = rec.p_signal  # [1000, 12]
            if signal.shape != (1000, 12):
                # some are downsampled differently
                skipped += 1
                continue
            feats = feat_record(signal)  # [5, 168]
        except Exception as e:
            skipped += 1
            continue
        for sid in range(N_SLICES):
            r = {
                "ecg_id": ecg_id,
                "patient_id": int(row["patient_id"]),
                "slice_id": sid,
                "label_abnormal": int(row["label_abnormal"]),
                "sex": int(row["sex"]),
                "age": float(row["age"]),
                "age_group": int(row["age_group"]),
                "strat_fold": int(row["strat_fold"]),
            }
            for fi in range(168):
                r[f"f{fi}"] = float(feats[sid, fi])
            rows.append(r)
    print(f"Extracted {len(rows)} slice rows; skipped {skipped} records.", flush=True)
    print(f"Elapsed: {time.time()-t0:.1f}s", flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(args.output)
    print(f"Wrote {args.output}, {len(out)} rows, {len(out.columns)} cols", flush=True)


if __name__ == "__main__":
    sys.exit(main())
