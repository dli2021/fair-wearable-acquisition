"""All experiments for the fair wearable-acquisition paper.

Usage:  python run_all.py <study> [<study> ...]      (study = all | main | frontier |
        converge | ablation | oracle | scale | incentive | downstream | robust | attrs)

Every study writes a CSV into results/.
"""
from __future__ import annotations

import json
import os
import sys
import time
import argparse
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alloc_core import (Instance, Budget, make_budget, welfare, metrics, group_rates,
                        rounded_residual, polish, repair, bootstrap_ci,
                        exact_residual, composition_tv, eps_x_of,
                        alloc_random, alloc_risk_greedy, alloc_greedy, alloc_group_quota,
                        alloc_lagrangian_index, alloc_fair_submodular, alloc_leximin,
                        alloc_proxy_lagrangian, alloc_lp_round, alloc_pdfm,
                        lp_solve, ilp_solve)
from datasets import load_pool, make_instance, GROUP_AXES, AXIS_M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, os.environ.get("RESULTS_DIR", "results"))
ART = os.path.join(ROOT, "derived")
os.makedirs(OUT, exist_ok=True)

DATASETS = ["ptbxl", "nhanes"]
N_DEFAULT = 2000
K = 5
T_DEFAULT = 50
SEEDS = 20
TAU_REL = 0.05 / 0.30      # rate-relative tolerance matching eps_x = 0.05 at the default budget

METHODS = [
    ("Random", lambda inst, bud, rng: alloc_random(inst, bud, rng)),
    ("RiskGreedy", lambda inst, bud, rng: alloc_risk_greedy(inst, bud)),
    ("Greedy", lambda inst, bud, rng: alloc_greedy(inst, bud)),
    ("LagIndex", lambda inst, bud, rng: alloc_lagrangian_index(inst, bud)),
    ("Quota", lambda inst, bud, rng: alloc_group_quota(inst, bud)),
    ("Leximin", lambda inst, bud, rng: alloc_leximin(inst, bud)),
    ("FairSubmod", lambda inst, bud, rng: alloc_fair_submodular(inst, bud)),
    ("ProxyLag", lambda inst, bud, rng: alloc_proxy_lagrangian(inst, bud, T=T_DEFAULT)),
    ("LPRound", lambda inst, bud, rng: alloc_lp_round(inst, bud, np.random.default_rng(12345))),
    ("PDFM", lambda inst, bud, rng: alloc_pdfm(inst, bud, T=T_DEFAULT)),
]


def _log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def _save(df: pd.DataFrame, name: str):
    path = os.path.join(OUT, name + ".csv")
    df.to_csv(path, index=False)
    _log(f"SAVED {name}.csv  ({len(df)} rows)")


# ----------------------------------------------------------------------
# 1. main table
# ----------------------------------------------------------------------

def study_main(seeds=SEEDS, n=N_DEFAULT):
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s)
            inst = make_instance(pool, ds, n, rng, K=K)
            bud = make_budget(inst)
            ref = alloc_greedy(inst, bud).welfare
            for name, fn in METHODS:
                a = fn(inst, bud, np.random.default_rng(7000 + s))
                mt = metrics(inst, a.z, bud, ref)
                mt.update(dataset=ds, method=name, seed=s, runtime=a.runtime)
                rows.append(mt)
        _log(f"main: {ds} done")
    df = pd.DataFrame(rows)
    _save(df, "main")

    # paired Wilcoxon: PDFM vs each baseline, per dataset, on welfare and gap_x
    tests = []
    for ds in DATASETS:
        d = df[df.dataset == ds]
        base = d[d.method == "PDFM"].sort_values("seed")
        for name, _ in METHODS:
            if name == "PDFM":
                continue
            oth = d[d.method == name].sort_values("seed")
            for col in ["welfare", "gap_x", "recall_s"]:
                x, y = base[col].values, oth[col].values
                try:
                    st, pv = wilcoxon(x, y)
                except ValueError:
                    st, pv = np.nan, 1.0
                tests.append(dict(dataset=ds, other=name, metric=col,
                                  pdfm_mean=float(x.mean()), other_mean=float(y.mean()),
                                  stat=float(st) if st == st else np.nan, p=float(pv)))
    _save(pd.DataFrame(tests), "main_tests")


# ----------------------------------------------------------------------
# 2. welfare-equity frontier
# ----------------------------------------------------------------------

def study_frontier(seeds=5, n=N_DEFAULT):
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for eps in [0.00, 0.02, 0.05, 0.10, 0.20]:
            for s in range(seeds):
                inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
                bud = make_budget(inst, eps_x=eps, eps_y=max(eps * 2, 0.02))
                ref = alloc_greedy(inst, bud).welfare
                a = alloc_pdfm(inst, bud, T=T_DEFAULT)
                mt = metrics(inst, a.z, bud, ref)
                mt.update(dataset=ds, eps=eps, seed=s)
                rows.append(mt)
        _log(f"frontier: {ds} done")
    _save(pd.DataFrame(rows), "frontier")


# ----------------------------------------------------------------------
# 3. convergence trace
# ----------------------------------------------------------------------

def study_converge(seeds=5, n=N_DEFAULT, T=200):
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for s in range(seeds):
            inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
            bud = make_budget(inst)
            ref = alloc_greedy(inst, bud).welfare
            a = alloc_pdfm(inst, bud, T=T, keep_trace=True)
            tr = a.extras["trace"]
            for t in range(1, T + 1):
                rows.append(dict(dataset=ds, seed=s, t=t,
                                 residual=float(tr.residual[t]),
                                 objective=float(tr.objective[t]) / ref,
                                 lam_norm=float(np.abs(tr.lam[t]).sum())))
        _log(f"converge: {ds} done")
    _save(pd.DataFrame(rows), "converge")


# ----------------------------------------------------------------------
# 4. ablation
# ----------------------------------------------------------------------

def study_ablation(seeds=10, n=N_DEFAULT):
    variants = {
        "PDFM (full)": dict(),
        "w/o dual updates": dict(static_dual=True),
        "w/o two-sided duals": dict(two_sided=False),
        "w/o certified repair": dict(do_repair=False),
        "w/o local polish": dict(do_polish=False),
        "w/o bang-per-capacity": dict(use_bpc=False),
    }
    # two regimes: the default 2-group / loose-tolerance setting, and a harder
    # many-group / tight-tolerance setting where the dual iterates have to work.
    regimes = [("2 groups, eps=0.05", None, 0.05, None),
               ("4 groups, eps=0.02", "age4", 0.02, None),
               ("8 groups, eps=0.03", "age4sex", 0.03, None),
               ("tight 2 groups", None, 0.0, 0.02),
               ("tight 8 groups", "age4sex", 0.0, 0.02)]
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for rname, ax, eps, eps_y in regimes:
            axis = ax if ax in GROUP_AXES[ds] else ("age_income" if ds == "nhanes" and ax else None)
            for s in range(seeds):
                inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K,
                                     group_axis=axis)
                bud = make_budget(inst, eps_x=eps, eps_y=eps_y if eps_y else max(2 * eps, 0.02))
                ref = alloc_greedy(inst, bud).welfare
                for name, kw in variants.items():
                    a = alloc_pdfm(inst, bud, T=T_DEFAULT, **kw)
                    mt = metrics(inst, a.z, bud, ref)
                    mt.update(dataset=ds, regime=rname, variant=name, seed=s,
                              runtime=a.runtime, m=inst.m)
                    rows.append(mt)
                a = alloc_fair_submodular(inst, bud)            # reference: Fair-Matroid
                mt = metrics(inst, a.z, bud, ref)
                mt.update(dataset=ds, regime=rname, variant="Fair-Matroid Greedy", seed=s,
                          runtime=a.runtime, m=inst.m)
                rows.append(mt)
            _log(f"ablation: {ds} {rname} done")
    _save(pd.DataFrame(rows), "ablation")


# ----------------------------------------------------------------------
# 5. LP / ILP optimality diagnostics
# ----------------------------------------------------------------------

def study_oracle(seeds=5):
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for n in [200, 500, 1000, 2000]:
            for s in range(seeds):
                inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
                bud = make_budget(inst)
                a = alloc_pdfm(inst, bud, T=T_DEFAULT)
                lpv, _, lprt = lp_solve(inst, bud, enforce_fair=True)
                tl = 60.0 if n <= 1000 else 300.0
                ilpv, ilpz, ilprt, st = ilp_solve(inst, bud, enforce_fair=True, time_limit=tl)
                ub = ilp_solve.last_bound
                ilpr, _, rtr, str_ = ilp_solve(inst, bud, enforce_fair=True, time_limit=tl,
                                               rounded=True)
                ubr = ilp_solve.last_bound
                rows.append(dict(dataset=ds, n=n, seed=s, w_pdfm=a.welfare,
                                 w_lp=lpv, w_ilp=ilpv, status=st, ilp_bound=ub,
                                 gap_bound=1 - a.welfare / ub if ub == ub and ub > 0 else np.nan,
                                 w_ilp_round=ilpr, status_round=str_, rt_ilp_round=rtr,
                                 ilp_bound_round=ubr,
                                 gap_ilp_round=1 - a.welfare / ilpr if ilpr == ilpr and ilpr > 0 else np.nan,
                                 gap_bound_round=1 - a.welfare / ubr if ubr == ubr and ubr > 0 else np.nan,
                                 res_exact_pdfm=exact_residual(inst, a.z, bud),
                                 res_round_pdfm=rounded_residual(inst, a.z, bud),
                                 gap_lp=1 - a.welfare / lpv if lpv == lpv and lpv > 0 else np.nan,
                                 gap_ilp=1 - a.welfare / ilpv if ilpv == ilpv and ilpv > 0 else np.nan,
                                 rt_pdfm=a.runtime, rt_lp=lprt, rt_ilp=ilprt))
            _log(f"oracle: {ds} n={n} done")
    _save(pd.DataFrame(rows), "oracle")


# ----------------------------------------------------------------------
# 6. scalability (PDFM vs LP-based allocation)
# ----------------------------------------------------------------------

def study_scale(seeds=3):
    import tracemalloc
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for n in [1000, 2000, 5000, 10000, 20000, 50000, 100000]:
            for s in range(seeds):
                inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
                bud = make_budget(inst)
                tracemalloc.start()
                a = alloc_pdfm(inst, bud, T=T_DEFAULT)
                mem = tracemalloc.get_traced_memory()[1] / 1e6
                tracemalloc.stop()
                ref = alloc_greedy(inst, bud).welfare
                rec = dict(dataset=ds, n=n, seed=s, rt_pdfm=a.runtime, mem_pdfm=mem,
                           r_ug=a.welfare / ref,
                           gap_x=metrics(inst, a.z, bud, ref)["gap_x"])
                if n <= 20000 and s == 0:
                    try:
                        tracemalloc.start()
                        t0 = time.perf_counter()
                        b = alloc_lp_round(inst, bud, np.random.default_rng(3))
                        rec["rt_lp"] = time.perf_counter() - t0
                        rec["mem_lp"] = tracemalloc.get_traced_memory()[1] / 1e6
                        tracemalloc.stop()
                        rec["r_ug_lp"] = b.welfare / ref
                    except Exception as e:
                        tracemalloc.stop()
                        rec["rt_lp"] = np.nan
                        rec["lp_error"] = repr(e)[:80]
                rows.append(rec)
            _log(f"scale: {ds} n={n} done")
    _save(pd.DataFrame(rows), "scale")


# ----------------------------------------------------------------------
# 7. manipulation audit across mechanisms
# ----------------------------------------------------------------------

def _perturb(inst: Instance, i: int, rho: float, rho_b: float, K: int) -> Instance:
    """Report-space perturbation for participant i: risk up by rho, burden down by rho_b."""
    import copy
    rep = copy.copy(inst)
    rep.v = inst.v.copy()
    rep.Delta = inst.Delta.copy()
    rep.p = inst.p.copy()
    rep.r = inst.r.copy()
    rep._members = inst._members
    r_new = float(np.clip(inst.r[i] + rho, 1e-4, 1 - 1e-4))
    scale = r_new / max(inst.r[i], 1e-9)
    b_old = inst.p[i, 1]
    b_new = max(b_old - rho_b, 0.0)
    for k in range(1, K + 1):
        rep.Delta[i, k] = min(inst.Delta[i, k] * scale, 1.0)
        rep.p[i, k] = b_new * k
        rep.v[i, k] = inst.a[i, k] * rep.Delta[i, k] - 0.01 * rep.p[i, k]
    rep.r[i] = r_new
    return rep


def study_incentive(seeds=5, n=1000, n_audit=40):
    grid = [(0.05, 0.05), (0.10, 0.05), (0.10, 0.10), (0.20, 0.10)]
    audit_methods = ["Greedy", "Quota", "FairSubmod", "LPRound", "ProxyLag", "PDFM"]
    fns = dict(METHODS)
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for s in range(seeds):
            inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
            bud = make_budget(inst)
            # Participant utility: the same net value the system optimises (aligned
            # preferences), evaluated at the TRUE type regardless of what was reported.
            U = inst.v
            vmax = float(np.max(inst.v))
            audit = np.random.default_rng(555 + s).choice(inst.n, size=n_audit, replace=False)
            for mname in audit_methods:
                fn = fns[mname]
                z0 = fn(inst, bud, np.random.default_rng(99)).z
                gmax = np.full(n_audit, -np.inf)
                for (rho, rb) in grid:
                    gains = []
                    for i in audit:
                        rep = _perturb(inst, int(i), rho, rb, K)
                        z1 = fn(rep, bud, np.random.default_rng(99)).z
                        gains.append((U[i, z1[i]] - U[i, z0[i]]) / max(vmax, 1e-9))
                    g = np.asarray(gains)
                    gmax = np.maximum(gmax, g)
                    rows.append(dict(dataset=ds, method=mname, seed=s, rho=rho, rho_b=rb,
                                     mean=float(g.mean()), p95=float(np.quantile(g, 0.95)),
                                     mx=float(g.max()), frac_pos=float((g > 1e-9).mean()),
                                     frac_changed=float((np.abs(g) > 1e-9).mean())))
                # participant-level: does ANY admissible grid perturbation pay off?
                rows.append(dict(dataset=ds, method=mname, seed=s, rho=-1.0, rho_b=-1.0,
                                 mean=float(np.maximum(gmax, 0).mean()),
                                 p95=float(np.quantile(np.maximum(gmax, 0), 0.95)),
                                 mx=float(gmax.max()), frac_pos=float((gmax > 1e-9).mean()),
                                 frac_changed=np.nan))
                _log(f"incentive: {ds} seed={s} {mname} done")
    _save(pd.DataFrame(rows), "incentive")


# ----------------------------------------------------------------------
# 8. closed-loop acquisition -> training -> downstream disparity
# ----------------------------------------------------------------------

def _slice_tables(ds: str):
    """Return (slice_df, key, feat_cols, group_col) for the retraining loop."""
    if ds == "ptbxl":
        sl = pd.read_parquet(os.path.join(ART, "features_ptbxl_100hz_2s.parquet"))
        feats = [c for c in sl.columns if c.startswith("f")]
        sl = sl.rename(columns={"ecg_id": "pid", "slice_id": "sidx", "label_abnormal": "lab"})
        sl["grp"] = (sl["age"] >= 65).astype(int)
        return sl[["pid", "sidx", "lab", "grp"] + feats], feats
    sl = pd.read_parquet(os.path.join(ART, "nhanes_days.parquet"))
    feats = [c for c in sl.columns if c not in ("SEQN", "PAXDAYD", "fold", "label")]
    rec = pd.read_parquet(os.path.join(ART, "nhanes_predictions.parquet"))[["SEQN", "age"]]
    sl = sl.merge(rec, on="SEQN").rename(columns={"SEQN": "pid", "PAXDAYD": "sidx", "label": "lab"})
    sl["grp"] = (sl["age"] >= 65).astype(int)
    sl["sidx"] = sl.groupby("pid").cumcount() + 1
    return sl[["pid", "sidx", "lab", "grp"] + feats], feats


def study_downstream(seeds=5, rounds=8, n_round=1500, n_seed_pool=250,
                     regimes=(("standard", 0.30, 250), ("scarce", 0.08, 100)),
                     datasets=None, tag="", regime_filter=None):
    """Closed loop: allocate -> collect -> retrain -> score the next pool.

    Policies ending in '-frozen' score every round with the seed model (no
    retraining in the acquisition loop) while the evaluated model is still refit on
    the collected corpus; this separates persistent selection bias from feedback
    through retraining.  'PDFM-rel' uses the rate-relative tolerance.
    Every policy sees the same candidate draw in a given (seed, regime, round);
    participants a policy has already collected are removed from its copy.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, brier_score_loss
    from alloc_core import build_instance
    policies = ["Greedy", "LagIndex", "Quota", "FairSubmod", "LPRound", "PDFM",
                "PDFM-rel", "FairSubmod-rel", "Greedy-frozen", "PDFM-frozen",
                "Greedy-rand", "PDFM-rand"]
    fns = dict(METHODS)
    rows = []
    for ds in (datasets or DATASETS):
        sl, feats = _slice_tables(ds)
        sl = sl.sort_values(["pid", "sidx"]).reset_index(drop=True)
        _grp = sl.groupby("pid", sort=True)
        pid_rows = {pid: np.asarray(idx) for pid, idx in _grp.indices.items()}
        sl_sidx = sl["sidx"].to_numpy()
        pids = np.sort(sl["pid"].unique())
        for s in range(seeds):
            rng = np.random.default_rng(2000 + s)
            perm = rng.permutation(pids)
            n_eval = int(0.3 * len(perm))
            pool_pids = perm[n_eval:]
            _er = np.sort(np.concatenate([pid_rows[p] for p in perm[:n_eval]]))
            ev = sl.iloc[_er]
            Xe, ye, ge, pe = ev[feats].values, ev["lab"].values, ev["grp"].values, ev["pid"].values
            pop_share = float(sl.groupby("pid")["grp"].first().mean())
            for ri, (reg_name, b_frac, n_seed) in enumerate(regimes):
                if regime_filter and reg_name not in regime_filter:
                    continue
                seed_pids = pool_pids[:n_seed]
                rest = pool_pids[n_seed:]
                draws = [np.random.default_rng(90000 + 1000 * s + 100 * ri + rd).choice(
                            rest, size=min(n_round, len(rest)), replace=False)
                         for rd in range(1, rounds + 1)]
                for pol in policies:
                    base = pol.split("-")[0]
                    frozen = pol.endswith("frozen")
                    randsc = pol.endswith("rand")
                    rel = pol.endswith("-rel")
                    rrng = np.random.default_rng(70000 + 1000 * s + 100 * ri)
                    _sr = np.sort(np.concatenate([pid_rows[p] for p in seed_pids]))
                    collected = sl.iloc[_sr].copy()
                    have = set(seed_pids.tolist())
                    clf_seed = None
                    for rd in range(1, rounds + 1):
                        clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.09,
                                                             min_samples_leaf=20, max_bins=64,
                                                             early_stopping=False, random_state=s)
                        clf.fit(collected[feats].values, collected["lab"].values)
                        if clf_seed is None:
                            clf_seed = clf
                        pv = clf.predict_proba(Xe)[:, 1]
                        edf = pd.DataFrame(dict(pid=pe, p=pv, y=ye, g=ge)).groupby("pid").agg(
                            p=("p", "mean"), y=("y", "first"), g=("g", "first"))
                        auc = roc_auc_score(edf.y, edf.p) if edf.y.nunique() > 1 else np.nan
                        aucs, briers = {}, {}
                        for gg in [0, 1]:
                            sub = edf[edf.g == gg]
                            aucs[gg] = roc_auc_score(sub.y, sub.p) if sub.y.nunique() > 1 else np.nan
                            briers[gg] = brier_score_loss(sub.y, sub.p) if len(sub) else np.nan
                        share = float((collected.groupby("pid")["grp"].first() == 1).mean())
                        row = dict(dataset=ds, regime=reg_name, policy=pol,
                                   seed=s, round=rd - 1,
                                   auc=auc, auc_g0=aucs[0], auc_g1=aucs[1],
                                   auc_gap=abs(aucs[0] - aucs[1]),
                                   auc_worst=float(np.nanmin([aucs[0], aucs[1]])),
                                   brier_worst=float(np.nanmax([briers[0], briers[1]])),
                                   brier_gap=abs(briers[0] - briers[1]),
                                   n_train=int(len(collected)),
                                   n_participants=int(collected["pid"].nunique()),
                                   share_g1=share, pop_share_g1=pop_share,
                                   drift=abs(share - pop_share))
                        if rd == rounds:
                            rows.append(row)
                            break
                        if frozen:
                            scorer = clf_seed
                        elif randsc:
                            # scorer retrained on a random corpus of the same number of
                            # participants: same data volume, no selection by the policy
                            npart = int(collected["pid"].nunique())
                            rp = rrng.choice(pool_pids, size=min(npart, len(pool_pids)), replace=False)
                            rr = np.sort(np.concatenate([pid_rows[q_] for q_ in rp]))
                            rsub = sl.iloc[rr]
                            scorer = HistGradientBoostingClassifier(
                                max_iter=120, learning_rate=0.09, min_samples_leaf=20, max_bins=64,
                                early_stopping=False, random_state=s).fit(rsub[feats].values,
                                                                          rsub["lab"].values)
                        else:
                            scorer = clf
                        cand = np.array([p for p in draws[rd - 1] if p not in have])
                        cand_rows = np.concatenate([pid_rows[p] for p in cand])
                        cd = sl.iloc[np.sort(cand_rows)]
                        cd = cd.assign(p=scorer.predict_proba(cd[feats].values)[:, 1])
                        agg = cd.groupby("pid").agg(r=("p", "mean"), grp=("grp", "first"),
                                                    lab=("lab", "first"))
                        qmat = np.zeros((len(agg), K))
                        order = {pid: j for j, pid in enumerate(agg.index)}
                        for pid, grp_ in cd.groupby("pid"):
                            # PTB-XL: the k most suspicious slices are reviewed first;
                            # WEAR-NHANES: funded days are the first k in calendar order
                            pr = (grp_.sort_values("sidx")["p"].values[:K] if ds == "nhanes"
                                  else np.sort(grp_["p"].values)[::-1][:K])
                            qmat[order[pid], :len(pr)] = pr
                            if len(pr) < K:
                                qmat[order[pid], len(pr):] = pr[-1] if len(pr) else 0.0
                        inst = build_instance(agg["r"].values, qmat, agg["grp"].values,
                                              agg["lab"].values, np.arange(len(agg)), K=K)
                        bud = make_budget(inst, b_frac=b_frac, rel_x=TAU_REL if rel else 0.0)
                        z = fns[base](inst, bud, np.random.default_rng(31 + rd)).z
                        row.update(round_xrate=float((z > 0).mean()),
                                   round_tv=composition_tv(inst, (z > 0).astype(float)),
                                   round_res=rounded_residual(inst, z, bud))
                        rows.append(row)
                        picked = agg.index.values[z > 0]
                        kk = z[z > 0]
                        take_rows = []
                        pmap = dict(zip(cd.index, cd["p"].values))
                        for pid, k in zip(picked, kk):
                            rws = pid_rows[pid]
                            if ds == "nhanes":
                                take_rows.append(rws[sl_sidx[rws] <= k])
                            else:                       # the k highest-scoring slices
                                sc_ = np.array([pmap.get(r_, -1.0) for r_ in rws])
                                take_rows.append(rws[np.argsort(-sc_)[:k]])
                        if take_rows:
                            take_rows = np.concatenate(take_rows)
                            collected = pd.concat([collected, sl.iloc[np.sort(take_rows)]],
                                                  ignore_index=True)
                        have.update(picked.tolist())
                    _log(f"downstream: {ds} {reg_name} seed={s} {pol} done")
    _save(pd.DataFrame(rows), "downstream" + tag)


# ----------------------------------------------------------------------
# 9. robustness to noisy / biased risk information
# ----------------------------------------------------------------------

def study_robust(seeds=10, n=N_DEFAULT):
    rows = []
    sub = ["Greedy", "Quota", "FairSubmod", "LPRound", "PDFM"]
    fns = dict(METHODS)
    for ds in DATASETS:
        pool = load_pool(ds)
        for noise, bias in [(0.0, 0.0), (0.05, 0.0), (0.10, 0.0), (0.20, 0.0),
                            (0.0, 0.05), (0.0, 0.10), (0.10, 0.10)]:
            for s in range(seeds):
                rng = np.random.default_rng(1000 + s)
                truth = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
                obs = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K,
                                    score_noise=noise, group_bias=bias)
                bud = make_budget(truth)
                ref = alloc_greedy(truth, bud).welfare
                for mname in sub:
                    z = fns[mname](obs, bud, np.random.default_rng(7000 + s)).z
                    mt = metrics(truth, z, bud, ref)          # scored against ground truth
                    mt.update(dataset=ds, method=mname, seed=s, noise=noise, bias=bias)
                    rows.append(mt)
        _log(f"robust: {ds} done")
    _save(pd.DataFrame(rows), "robust")


# ----------------------------------------------------------------------
# 10. sensitivity to the protected attribute
# ----------------------------------------------------------------------

def study_attrs(seeds=10, n=N_DEFAULT):
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for ax in GROUP_AXES[ds]:
            for s in range(seeds):
                inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s),
                                     K=K, group_axis=ax)
                bud = make_budget(inst)
                ref = alloc_greedy(inst, bud).welfare
                for mname, fn in [("Greedy", lambda i, b: alloc_greedy(i, b)),
                                  ("PDFM", lambda i, b: alloc_pdfm(i, b, T=T_DEFAULT))]:
                    a = fn(inst, bud)
                    mt = metrics(inst, a.z, bud, ref)
                    mt.update(dataset=ds, axis=ax, m=inst.m, method=mname, seed=s)
                    rows.append(mt)
        _log(f"attrs: {ds} done")
    _save(pd.DataFrame(rows), "attrs")


# ----------------------------------------------------------------------
# 11. hyper-parameter robustness
# ----------------------------------------------------------------------

def study_hyper(seeds=5, n=N_DEFAULT):
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for sweep, vals in [("T", [10, 25, 50, 100, 200]),
                            ("b_frac", [0.15, 0.20, 0.30, 0.40]),
                            ("cap_ratio", [3.2, 3.7, 4.2, 5.0])]:
            for v in vals:
                for s in range(seeds):
                    inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
                    kw = dict(b_frac=0.30, cap_ratio=4.2)
                    if sweep in kw:
                        kw[sweep] = v
                    bud = make_budget(inst, **kw)
                    ref = alloc_greedy(inst, bud).welfare
                    a = alloc_pdfm(inst, bud, T=int(v) if sweep == "T" else T_DEFAULT)
                    mt = metrics(inst, a.z, bud, ref)
                    mt.update(dataset=ds, sweep=sweep, value=v, seed=s, runtime=a.runtime)
                    rows.append(mt)
        _log(f"hyper: {ds} done")
    _save(pd.DataFrame(rows), "hyper")



# ----------------------------------------------------------------------
# 12. how methods behave as the number of protected groups grows
# ----------------------------------------------------------------------

def study_groups(seeds=10, n=N_DEFAULT):
    """Same budgets and tolerance, increasing group granularity (m = 2, 4, 8)."""
    axes = {"ptbxl": ["age", "age4", "age4sex"],
            "nhanes": ["age", "age_income", "age4sex"]}
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for ax in axes[ds]:
            for s in range(seeds):
                inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K,
                                     group_axis=ax)
                bud = make_budget(inst, eps_x=0.03, eps_y=0.06)
                ref = alloc_greedy(inst, bud).welfare
                for name, fn in METHODS:
                    if name in ("Random", "RiskGreedy"):
                        continue
                    a = fn(inst, bud, np.random.default_rng(7000 + s))
                    mt = metrics(inst, a.z, bud, ref)
                    mt.update(dataset=ds, axis=ax, m=inst.m, method=name, seed=s,
                              runtime=a.runtime)
                    rows.append(mt)
            _log(f"groups: {ds} {ax} done")
    _save(pd.DataFrame(rows), "groups")



# ----------------------------------------------------------------------
# 13. scarcity: composition drift against the enrolment rate (Proposition 2)
# ----------------------------------------------------------------------

def study_scarcity(seeds=10, n=N_DEFAULT):
    """Single-round allocations across device budgets.  Proposition 2 predicts that an
    absolute tolerance eps_x lets the enrolled composition drift by up to
    eps_x / (2 xbar), which grows as the budget shrinks, while the rate-relative
    tolerance tau caps it at tau / 2 at every budget."""
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for b in [0.05, 0.08, 0.12, 0.20, 0.30, 0.50]:
            for s in range(seeds):
                inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
                bud = make_budget(inst, b_frac=b)
                bud_rel = make_budget(inst, b_frac=b, rel_x=TAU_REL)
                ref = alloc_greedy(inst, bud).welfare
                runs = [("Greedy", alloc_greedy(inst, bud), bud),
                        ("Quota", alloc_group_quota(inst, bud), bud),
                        ("FairSubmod", alloc_fair_submodular(inst, bud), bud),
                        ("PDFM", alloc_pdfm(inst, bud, T=T_DEFAULT), bud),
                        ("PDFM-rel", alloc_pdfm(inst, bud_rel, T=T_DEFAULT), bud_rel),
                        ("FairSubmod-rel", alloc_fair_submodular(inst, bud_rel), bud_rel)]
                for name, a, bb in runs:
                    mt = metrics(inst, a.z, bb, ref)
                    mt.update(dataset=ds, b_frac=b, method=name, seed=s,
                              bound_abs=0.05 / max(2 * mt["x_rate"], 1e-9),
                              bound_rel=TAU_REL / 2)
                    rows.append(mt)
            _log(f"scarcity: {ds} b={b} done")
    _save(pd.DataFrame(rows), "scarcity")


# ----------------------------------------------------------------------
# 14. sensitivity to the value function (Eqs. 1-2)
# ----------------------------------------------------------------------

def _revalue(inst: Instance, spec: str) -> Instance:
    """Rebuild v under an alternative specification of the information value."""
    import copy
    out = copy.copy(inst)
    a, D, p = inst.a.copy(), inst.Delta.copy(), inst.p.copy()
    beta = 0.01
    if spec == "linear":                      # no diminishing returns in k
        for k in range(1, inst.K + 1):
            D[:, k] = inst.Delta[:, inst.K] * k / inst.K
    elif spec == "beta0":
        beta = 0.0
    elif spec == "beta05":
        beta = 0.05
    elif spec == "noadh":                     # ignore adherence
        a[:, 1:] = 1.0
    v = a * D - beta * p
    v[:, 0] = 0.0
    out.v, out.Delta, out.a = v, D, a
    return out


def study_valuefn(seeds=10, n=N_DEFAULT):
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for spec in ["default", "linear", "beta0", "beta05", "noadh"]:
            for s in range(seeds):
                inst = _revalue(make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K),
                                spec)
                bud = make_budget(inst)
                ref = alloc_greedy(inst, bud).welfare
                for name in ["Greedy", "Quota", "FairSubmod", "PDFM"]:
                    a = dict(METHODS)[name](inst, bud, np.random.default_rng(7000 + s))
                    mt = metrics(inst, a.z, bud, ref)
                    mt.update(dataset=ds, spec=spec, method=name, seed=s)
                    rows.append(mt)
            _log(f"valuefn: {ds} {spec} done")
    _save(pd.DataFrame(rows), "valuefn")


# ----------------------------------------------------------------------
# 15. pre-acquisition information only (WEAR-NHANES)
# ----------------------------------------------------------------------

def study_preinfo(seeds=SEEDS, n=N_DEFAULT):
    """Allocators see only what exists before acquisition (demographics and the
    baseline screening day); every allocation is scored with the full record."""
    from datasets import preinfo_nhanes
    rows = []
    ds = "nhanes"
    pool = load_pool(ds)
    pre = preinfo_nhanes(pool)
    sub = ["Greedy", "Quota", "FairSubmod", "LPRound", "PDFM"]
    fns = dict(METHODS)
    for s in range(seeds):
        truth = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
        obs = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K, pre=pre)
        bud = make_budget(truth)
        ref_true = alloc_greedy(truth, bud).welfare
        ref_obs = welfare(truth, alloc_greedy(obs, bud).z)
        for mname in sub:
            z = fns[mname](obs, bud, np.random.default_rng(7000 + s)).z
            mt = metrics(truth, z, bud, ref_obs)
            mt.update(dataset=ds, method=mname, seed=s,
                      r_true=welfare(truth, z) / ref_true, info="pre")
            rows.append(mt)
    pre_auc = pre.get("auc", float("nan"))
    df = pd.DataFrame(rows)
    df["pre_auc"] = pre_auc
    _save(df, "preinfo")


# ----------------------------------------------------------------------
# 16. per-group need: who is enrolled relative to prevalence
# ----------------------------------------------------------------------

def study_needs(seeds=SEEDS, n=N_DEFAULT):
    """Per age group: share, prevalence (need), enrolment rate and recall under greedy,
    coverage parity (PDFM, PDFM-rel, Fair-Matroid) and need-proportional parity
    (PDFM-need, reference rate proportional to the group's mean predicted risk)."""
    from sklearn.metrics import roc_auc_score
    from datasets import preinfo_nhanes
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for s in range(seeds):
            inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
            b0 = make_budget(inst)
            ref = alloc_greedy(inst, b0).welfare
            runs = [("Greedy", alloc_greedy(inst, b0), b0),
                    ("FairSubmod", alloc_fair_submodular(inst, b0), b0),
                    ("PDFM", alloc_pdfm(inst, b0, T=T_DEFAULT), b0)]
            bn = make_budget(inst, need=True)
            runs.append(("PDFM-need", alloc_pdfm(inst, bn, T=T_DEFAULT), bn))
            # the allocator sees risk biased down by 0.1 for the older (higher-need) group
            obs = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K,
                                group_bias=0.10, bias_group=1)
            bnb = make_budget(obs, need=True)
            runs.append(("PDFM-need-biased", alloc_pdfm(obs, bnb, T=T_DEFAULT), b0))
            runs.append(("PDFM-biased", alloc_pdfm(obs, make_budget(obs), T=T_DEFAULT), b0))
            for name, a, bb in runs:
                x = a.z > 0
                mt = metrics(inst, a.z, bb, ref)
                for g in range(inst.m):
                    msk = inst.group == g
                    ab = msk & (inst.y == 1)
                    rows.append(dict(dataset=ds, seed=s, method=name, group=g,
                                     share=float(msk.mean()), prevalence=float(inst.y[msk].mean()),
                                     mean_risk=float(inst.r[msk].mean()),
                                     enrol=float(x[msk].mean()),
                                     recall=float(x[ab].sum() / max(ab.sum(), 1)),
                                     r_ug=mt["r_ug"], recall_all=mt["recall_s"],
                                     residual=mt["residual"], comp_tv=mt["comp_tv"]))
        _log(f"needs: {ds} done")
    _save(pd.DataFrame(rows), "needs")
    pool = load_pool("nhanes")
    pre = preinfo_nhanes(pool)
    y = pool["label_abnormal"].to_numpy(int)
    g = pool["age_group"].to_numpy(int)
    out = []
    for name, r in [("full-record", pool["r"].to_numpy(float)), ("pre-acquisition", pre["r"])]:
        rec = dict(score=name, overall=roc_auc_score(y, r))
        for gg in [0, 1]:
            rec[f"within_g{gg}"] = roc_auc_score(y[g == gg], r[g == gg])
        out.append(rec)
    _save(pd.DataFrame(out), "preauc")


def study_safety(seeds=SEEDS, n=N_DEFAULT):
    """Individual safety and spill-over with age as the protected attribute.
    Per run: share of the top risk decile enrolled, share of truly abnormal participants
    in that decile enrolled, share of greedy's top-decile enrolments a policy drops, and
    (WEAR-NHANES) enrolment and recall by race/ethnicity and income, which are not
    constrained.  Also writes the pool-level link between adherence and those attributes."""
    rows = []
    for ds in DATASETS:
        pool = load_pool(ds)
        for s in range(seeds):
            inst = make_instance(pool, ds, n, np.random.default_rng(1000 + s), K=K)
            b0 = make_budget(inst)
            runs = [("Greedy", alloc_greedy(inst, b0)),
                    ("Quota", alloc_group_quota(inst, b0)),
                    ("FairSubmod", alloc_fair_submodular(inst, b0)),
                    ("PDFM", alloc_pdfm(inst, b0, T=T_DEFAULT)),
                    ("PDFM-need", alloc_pdfm(inst, make_budget(inst, need=True), T=T_DEFAULT))]
            top = inst.r >= np.quantile(inst.r, 0.9)
            xg = runs[0][1].z > 0
            for name, a in runs:
                x = a.z > 0
                rec = dict(dataset=ds, seed=s, method=name,
                           top_enrol=float(x[top].mean()),
                           top_ab_enrol=float(x[top & (inst.y == 1)].mean()),
                           top_lost=float((xg & top & ~x).sum() / max((xg & top).sum(), 1)),
                           enrol_all=float(x.mean()))
                if ds == "nhanes":
                    sub = pool.iloc[inst.pool_idx]
                    for col in ["minority", "low_income"]:
                        v = sub[col].to_numpy(int)
                        for val in [0, 1]:
                            msk = v == val
                            ab = msk & (inst.y == 1)
                            rec[f"{col}{val}_enrol"] = float(x[msk].mean())
                            rec[f"{col}{val}_recall"] = float(x[ab].sum() / max(ab.sum(), 1))
                rows.append(rec)
        _log(f"safety: {ds} done")
    _save(pd.DataFrame(rows), "safety")
    pool = load_pool("nhanes")
    inst = make_instance(pool, "nhanes", len(pool), np.random.default_rng(1000), K=K)
    sub = pool.iloc[inst.pool_idx]
    adh = inst.a[:, K]
    out = []
    for col in ["minority", "low_income", "age_group"]:
        v = sub[col].to_numpy(int)
        out.append(dict(attribute=col, adh_1=float(adh[v == 1].mean()),
                        adh_0=float(adh[v == 0].mean()),
                        corr=float(np.corrcoef(adh, v)[0, 1])))
    _save(pd.DataFrame(out), "adherence_attrs")


STUDIES = {
    "safety": study_safety,
    "needs": study_needs,
    "scarcity": study_scarcity, "valuefn": study_valuefn, "preinfo": study_preinfo,
    "main": study_main, "frontier": study_frontier, "converge": study_converge,
    "ablation": study_ablation, "oracle": study_oracle, "scale": study_scale,
    "incentive": study_incentive, "downstream": study_downstream,
    "robust": study_robust, "attrs": study_attrs, "hyper": study_hyper,
    "groups": study_groups,
}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if which == ["all"]:
        which = list(STUDIES)
    for w in which:
        _log(f"=== START {w} ===")
        t0 = time.time()
        if w.startswith("downstream:"):            # downstream:<dataset>:<regime>
            _, d_, r_ = w.split(":")
            study_downstream(datasets=[d_], regime_filter=[r_], tag=f"_{d_}_{r_}")
        else:
            STUDIES[w]()
        _log(f"=== END {w} ({time.time() - t0:.0f}s) ===")
