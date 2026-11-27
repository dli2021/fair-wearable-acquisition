"""Primal recovery for PDFM (Theorem 1(ii)): since lambda_1 = 0 and projection onto
lambda >= 0 only increases lambda, lambda_{T+1} >= gamma * sum_t h_t componentwise, so a
uniform lottery over the T raw greedy iterates violates every parity constraint in
expectation by at most lambda_{T+1} / (gamma T).  This script reports that bound and the
directly measured expected violation of the lottery on the main-study instances.
usage: RESULTS_DIR=... python primal_recovery.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alloc_core import make_budget, alloc_pdfm, group_rates, greedy_sweep, GAMMA0  # noqa: E402
from datasets import load_pool, make_instance  # noqa: E402
from run_all import SEEDS, N_DEFAULT, K, T_DEFAULT, OUT as RESULTS_DIR  # noqa: E402


def lottery_violation(inst, bud, T):
    """Re-run PDFM's dual loop, record h_t of every raw iterate, return the bound and the
    lottery's expected violation (max over constraints of the positive part of mean h_t)."""
    m, K_, n = inst.m, inst.K, inst.n
    lxp = np.zeros(m); lxn = np.zeros(m); lyp = np.zeros(m); lyn = np.zeros(m)
    gamma = float(inst.sizes.min() * GAMMA0 / np.sqrt(T))
    karr = np.arange(K_ + 1, dtype=float)
    H = []
    for _ in range(T):
        dx = (lxp - lxn) / inst.sizes - float((lxp - lxn).sum()) / n
        dy = (lyp - lyn) / inst.sizes - float((lyp - lyn).sum()) / n
        tv = inst.v.copy()
        for g in range(m):
            msk = inst.group == g
            tv[msk, 1:] -= dx[g]
            tv[msk, 1:] -= dy[g] * karr[1:][None, :]
        tv[:, 0] = 0.0
        z = greedy_sweep(inst, tv, tv / (inst.c + inst.delta), bud)
        xb, yb, xbar, ybar = group_rates(inst, z)
        h = np.concatenate([xb - xbar - bud.eps_x, xbar - xb - bud.eps_x,
                            yb - ybar - bud.eps_y, ybar - yb - bud.eps_y])
        H.append(h)
        lxp = np.maximum(lxp + gamma * h[:m], 0.0)
        lxn = np.maximum(lxn + gamma * h[m:2 * m], 0.0)
        lyp = np.maximum(lyp + gamma * h[2 * m:3 * m], 0.0)
        lyn = np.maximum(lyn + gamma * h[3 * m:], 0.0)
    lam = np.concatenate([lxp, lxn, lyp, lyn])
    hbar = np.mean(H, axis=0)
    bound = lam / (gamma * T)
    assert np.all(hbar <= bound + 1e-9)
    return dict(bound_x=float(bound[:2 * m].max()), bound_y=float(bound[2 * m:].max()),
                viol_x=float(np.maximum(hbar[:2 * m], 0).max()),
                viol_y=float(np.maximum(hbar[2 * m:], 0).max()))


def main():
    rows = []
    for ds in ["ptbxl", "nhanes"]:
        pool = load_pool(ds)
        for s in range(SEEDS):
            inst = make_instance(pool, ds, N_DEFAULT, np.random.default_rng(1000 + s), K=K)
            rec = lottery_violation(inst, make_budget(inst), T_DEFAULT)
            rec.update(dataset=ds, seed=s)
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "primal_recovery.csv"), index=False)
    print(df.groupby("dataset").agg(["mean", "max"]).drop(columns="seed").round(4).to_string())


if __name__ == "__main__":
    main()
