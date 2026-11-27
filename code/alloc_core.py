"""Core allocation library for fair, strategy-robust wearable data acquisition.

Implements exactly the target-based two-sided formulation used in the paper:

    max_z  sum_{i,k} v_i(k) z_{i,k}
    s.t.   sum_i (1 - z_{i,0}) <= B,          (device budget)
           sum_{i,k} c_i(k) z_{i,k} <= C,     (review capacity)
           |xbar_g - xbar| <= eps_x,          (enrolment parity, all g)
           |ybar_g - ybar| <= eps_y,          (intensity parity, all g)
           sum_k z_{i,k} = 1,  z binary,

where xbar and ybar are the population enrolment rate and mean intensity of the
same allocation, so the equity constraints restrict between-group differences and
never impose an absolute service level.

Everything downstream (PDFM, every baseline, LP/ILP references, metrics) uses this
same constraint set, so the analysed model and the evaluated system coincide.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

DELTA = 1e-6           # score regulariser
GAMMA0 = 0.25          # public value scale for the dual step (values lie in [-1, 1])
TIE = 1e-12


# ----------------------------------------------------------------------
# Instances
# ----------------------------------------------------------------------

@dataclass
class Instance:
    """One allocation instance over n candidate participants and K intensity levels."""
    n: int
    K: int
    v: np.ndarray            # [n, K+1] net value v_i(k); v[:,0] = 0
    c: np.ndarray            # [n, K+1] capacity cost c_i(k); c[:,0] = 0
    r: np.ndarray            # [n] record-level risk score
    Delta: np.ndarray        # [n, K+1] information value
    a: np.ndarray            # [n, K+1] adherence
    p: np.ndarray            # [n, K+1] burden
    group: np.ndarray        # [n] group id in 0..m-1
    m: int
    sizes: np.ndarray        # [m]
    y: np.ndarray            # [n] held-out outcome label (evaluation only)
    pool_idx: np.ndarray     # [n] row index into the source pool
    c0: float = 2.0          # fixed onboarding/review overhead per enrolled participant
    delta: float = DELTA

    _members: Optional[list] = None

    def members(self, g: int) -> np.ndarray:
        if self._members is None:
            self._members = [np.where(self.group == gg)[0] for gg in range(self.m)]
        return self._members[g]


@dataclass
class Budget:
    B: int
    C: float
    eps_x: float
    eps_y: float
    ref_x: float = 0.0        # enrolment rate a budget-exhausting policy attains
    rel_x: float = 0.0        # if > 0: rate-relative tolerance, eps_x := rel_x * xbar
    need_w: Optional[np.ndarray] = None   # per-group reference weights (need-proportional parity)


def eps_x_of(bud: "Budget", xbar: float) -> float:
    """Enrolment tolerance in force at population rate xbar.

    Absolute mode (rel_x == 0): the fixed eps_x of Eq. (4).  Rate-relative mode
    (rel_x = tau > 0): eps_x = tau * xbar, which bounds the composition drift of the
    enrolled set by tau / 2 at every budget (Proposition 2 in the paper).
    """
    return float(bud.rel_x * xbar) if bud.rel_x > 0 else float(bud.eps_x)


def need_weights(inst: Instance) -> np.ndarray:
    """Need-proportional reference: group g's target enrolment rate is xbar * w_g with
    w_g = (mean predicted risk of g) / (pool mean risk), so sum_g p_g w_g = 1."""
    rg = np.bincount(inst.group, weights=inst.r, minlength=inst.m) / inst.sizes
    return rg / float(inst.r.mean())


def ref_rates(inst: Instance, bud: "Budget", xbar: float) -> np.ndarray:
    """Per-group reference enrolment rates: xbar (coverage parity) or xbar * w_g."""
    if bud.need_w is None:
        return np.full(inst.m, xbar)
    return xbar * bud.need_w


def make_budget(inst: Instance, b_frac: float = 0.30, cap_ratio: float = 4.2,
                eps_x: float = 0.05, eps_y: float = 0.10, rel_x: float = 0.0,
                need: bool = False) -> Budget:
    """Device budget B, review capacity C = cap_ratio * B, and equity tolerances.

    cap_ratio is the average review cost affordable per enrolled participant, so
    cap_ratio - c0 is the mean intensity a budget-exhausting policy can sustain.
    """
    B = int(round(b_frac * inst.n))
    return Budget(B=B, C=float(cap_ratio * B), eps_x=eps_x, eps_y=eps_y,
                  ref_x=B / inst.n, rel_x=rel_x,
                  need_w=need_weights(inst) if need else None)


def build_instance(r, q, group, y, pool_idx, K=5, beta=0.01,
                   a_meas=None, burden=None, older=None, entropy_burden=True,
                   c0=2.0) -> Instance:
    """Assemble an Instance from risk scores and (measured or stylised) burden/adherence.

    r        [n]      record-level calibrated risk
    q        [n, K]   per-slice / per-day probabilities, descending
    a_meas   [n, K]   measured adherence a_i(k); if None a stylised exp(-lam k) is used
    burden   [n]      measured burden coefficient b_i; if None a stylised form is used
    older    [n]      0/1 indicator entering the stylised burden model
    """
    r = np.asarray(r, dtype=float)
    q = np.asarray(q, dtype=float)
    n = r.shape[0]
    eps = 1e-12
    rc = np.clip(r, eps, 1 - eps)
    H = -(rc * np.log(rc) + (1 - rc) * np.log(1 - rc)) / math.log(2.0)

    Delta = np.zeros((n, K + 1))
    a = np.zeros((n, K + 1))
    p = np.zeros((n, K + 1))
    c = np.zeros((n, K + 1))
    if older is None:
        older = np.zeros(n)
    if burden is None:
        b = 1.0 + 0.25 * older + (0.25 * H if entropy_burden else 0.0)
    else:
        b = np.asarray(burden, dtype=float)
    lam = 0.03 + 0.02 * older + (0.02 * H if entropy_burden else 0.0)

    for k in range(1, K + 1):
        Delta[:, k] = r * (1.0 - np.prod(1.0 - q[:, :k], axis=1))
        a[:, k] = a_meas[:, k - 1] if a_meas is not None else np.exp(-lam * k)
        p[:, k] = b * k
        c[:, k] = c0 + float(k)
    v = a * Delta - beta * p
    v[:, 0] = 0.0

    group = np.asarray(group, dtype=int)
    gs = np.unique(group)
    remap = {g: i for i, g in enumerate(gs)}
    group = np.array([remap[g] for g in group], dtype=int)
    sizes = np.array([(group == i).sum() for i in range(len(gs))], dtype=float)
    return Instance(n=n, K=K, v=v, c=c, r=r, Delta=Delta, a=a, p=p, group=group,
                    m=len(gs), sizes=sizes, y=np.asarray(y, dtype=int),
                    pool_idx=np.asarray(pool_idx, dtype=int), c0=float(c0))


# ----------------------------------------------------------------------
# Basic quantities
# ----------------------------------------------------------------------

def welfare(inst: Instance, z: np.ndarray) -> float:
    return float(inst.v[np.arange(inst.n), z].sum())


def group_rates(inst: Instance, z: np.ndarray):
    """Per-group enrolment rate and mean intensity, plus the population values."""
    zf = z.astype(np.float64)
    xb = np.bincount(inst.group, weights=(zf > 0).astype(np.float64), minlength=inst.m) / inst.sizes
    yb = np.bincount(inst.group, weights=zf, minlength=inst.m) / inst.sizes
    return xb, yb, float((z > 0).mean()), float(zf.mean())


def group_counts(inst: Instance, z: np.ndarray) -> np.ndarray:
    return np.bincount(inst.group, weights=(z > 0).astype(np.float64),
                       minlength=inst.m).astype(int)


def rounded_residual(inst: Instance, z: np.ndarray, bud: Budget) -> float:
    """R_round(z): parity violation net of one indivisible participant per group."""
    xb, yb, xbar, ybar = group_rates(inst, z)
    rx = np.max(np.abs(xb - ref_rates(inst, bud, xbar)) - eps_x_of(bud, xbar) - 1.0 / inst.sizes)
    ry = np.max(np.abs(yb - ybar) - bud.eps_y - inst.K / inst.sizes)
    return float(max(0.0, rx, ry))


def exact_residual(inst: Instance, z: np.ndarray, bud: Budget) -> float:
    """R_exact(z): violation of Eq. (4) itself, with no integrality allowance."""
    xb, yb, xbar, ybar = group_rates(inst, z)
    rx = np.max(np.abs(xb - ref_rates(inst, bud, xbar)) - eps_x_of(bud, xbar))
    ry = np.max(np.abs(yb - ybar) - bud.eps_y)
    return float(max(0.0, rx, ry))


def composition_tv(inst: Instance, w: np.ndarray) -> float:
    """Total-variation distance between the group composition of weights w and the
    pool's group shares: 0.5 * sum_g |W_g / W - n_g / n| (0 if W = 0)."""
    w = np.asarray(w, dtype=np.float64)
    W = float(w.sum())
    if W <= 0:
        return 0.0
    Wg = np.bincount(inst.group, weights=w, minlength=inst.m)
    return float(0.5 * np.abs(Wg / W - inst.sizes / inst.sizes.sum()).sum())


def budget_ok(inst: Instance, z: np.ndarray, bud: Budget) -> bool:
    return ((z > 0).sum() <= bud.B + 1e-9
            and inst.c[np.arange(inst.n), z].sum() <= bud.C + 1e-6)


# ----------------------------------------------------------------------
# Greedy machinery
# ----------------------------------------------------------------------

def _sorted_candidates(value: np.ndarray, score: np.ndarray, cost: np.ndarray):
    """(i, k, value, cost) of all positive-value candidates, sorted by decreasing score."""
    ii, kk = np.where(value[:, 1:] > 0.0)
    kk = kk + 1
    if ii.size == 0:
        return (np.empty(0, int), np.empty(0, int), np.empty(0), np.empty(0))
    s = score[ii, kk]
    # deterministic tie-break: higher score, then smaller i, then smaller k
    order = np.lexsort((kk, ii, -s))
    return ii[order], kk[order], value[ii[order], kk[order]], cost[ii[order], kk[order]]


def greedy_sweep(inst: Instance, value: np.ndarray, score: np.ndarray, bud: Budget,
                 lower: Optional[np.ndarray] = None,
                 upper: Optional[np.ndarray] = None) -> np.ndarray:
    """Sequential greedy over sorted candidates with device/capacity budgets.

    lower/upper: optional per-group caps on the number of assigned participants
    (a partition-matroid fairness constraint); ``lower`` is filled in a second pass.
    """
    ii, kk, vv, cc = _sorted_candidates(value, score, inst.c)
    z = np.zeros(inst.n, dtype=int)
    if ii.size:
        # Fast exact path: with one selection per participant, the greedy sweep
        # picks each participant's highest-scoring candidate unless a budget
        # blocks it.  We therefore vectorise over first occurrences and fall back
        # to the sequential sweep only from the first position where a budget
        # actually binds.
        _, first_pos = np.unique(ii, return_index=True)
        first_pos = np.sort(first_pos)
        fc = cc[first_pos]
        cum_c = np.cumsum(fc)
        cnt = np.arange(1, first_pos.size + 1)
        ok = (cum_c <= bud.C + 1e-9) & (cnt <= bud.B)
        take = int(np.argmin(ok)) if not ok.all() else first_pos.size
        if upper is not None:
            gsel = inst.group[ii[first_pos[:take]]]
            over = np.zeros(inst.m, dtype=int)
            lim = take
            for t in range(take):
                g = gsel[t]
                over[g] += 1
                if over[g] > upper[g]:
                    lim = t
                    break
            take = lim
        sel = first_pos[:take]
        z[ii[sel]] = kk[sel]
        usedB = int(take)
        usedC = float(cum_c[take - 1]) if take else 0.0
        start = int(first_pos[take]) if take < first_pos.size else ii.size
        if take < first_pos.size:
            taken = z > 0
            gcount = np.bincount(inst.group[ii[sel]], minlength=inst.m) if take else \
                np.zeros(inst.m, dtype=int)
            cmin = float(inst.c[:, 1].min())
            for t in range(start, ii.size):
                if usedB >= bud.B or usedC + cmin > bud.C + 1e-9:
                    break
                i = ii[t]
                if taken[i]:
                    continue
                g = inst.group[i]
                if upper is not None and gcount[g] >= upper[g]:
                    continue
                if usedC + cc[t] > bud.C + 1e-9:
                    continue
                z[i] = kk[t]
                taken[i] = True
                gcount[g] += 1
                usedB += 1
                usedC += cc[t]
    if lower is not None:
        z = _fill_group_lower(inst, z, bud, lower, score)
    return z


def _fill_group_lower(inst, z, bud, lower, score):
    """Second pass: top up groups below their lower bound, evicting the globally
    cheapest-value selections from groups that are above their own lower bound."""
    for g in range(inst.m):
        mem = inst.members(g)
        need = int(lower[g]) - int((z[mem] > 0).sum())
        if need <= 0:
            continue
        cands = mem[z[mem] == 0]
        if cands.size == 0:
            continue
        best_k = np.argmax(score[cands, 1:], axis=1) + 1
        order = np.argsort(-score[cands, best_k])
        usedB = int((z > 0).sum())
        usedC = float(inst.c[np.arange(inst.n), z].sum())
        for o in order[:need]:
            i, k = cands[o], best_k[o]
            while usedB + 1 > bud.B or usedC + inst.c[i, k] > bud.C + 1e-9:
                victim = _cheapest_evictable(inst, z, lower, g)
                if victim < 0:
                    break
                usedC -= inst.c[victim, z[victim]]
                z[victim] = 0
                usedB -= 1
            if usedB + 1 <= bud.B and usedC + inst.c[i, k] <= bud.C + 1e-9:
                z[i] = k
                usedB += 1
                usedC += inst.c[i, k]
    return z


def _cheapest_evictable(inst, z, lower, protect_g):
    sel = np.where(z > 0)[0]
    if sel.size == 0:
        return -1
    cnt = group_counts(inst, z)
    gs = inst.group[sel]
    ok = sel[(gs != protect_g) & (cnt[gs] > lower[gs])]
    if ok.size == 0:
        return -1
    return int(ok[np.argmin(inst.v[ok, z[ok]])])


# ----------------------------------------------------------------------
# Feasibility repair (shared by PDFM and every fairness-constrained baseline)
# ----------------------------------------------------------------------

def repair(inst: Instance, z: np.ndarray, bud: Budget,
           score: Optional[np.ndarray] = None) -> np.ndarray:
    """Deterministic two-phase repair to the target-parity box, budgets preserved.

    Phase 1 fixes assignment rates, phase 2 fixes mean intensities.  All comparisons
    use a fixed tie-break (value, then index), never the held-out outcome label.
    """
    z = z.copy()
    if score is None:
        score = inst.v / (inst.c + inst.delta)

    def _bounds(zc):
        # the reference rate is recomputed from the current allocation on every pass
        xbar = float((zc > 0).mean())
        ex = eps_x_of(bud, xbar)
        ref = ref_rates(inst, bud, xbar)
        lo = np.maximum(np.ceil((ref - ex) * inst.sizes - 1e-9), 0).astype(int)
        hi = np.minimum(np.floor((ref + ex) * inst.sizes + 1e-9),
                        inst.sizes).astype(int)
        return lo, hi

    lo, hi = _bounds(z)

    # ---- phase 1: enrolment parity --------------------------------------
    for _ in range(6):
        lo, hi = _bounds(z)
        cnt = group_counts(inst, z)
        # drop from over-target groups (lowest value first)
        for g in np.where(cnt > hi)[0]:
            mem = inst.members(g)
            sel = mem[z[mem] > 0]
            drop = sel[np.argsort(inst.v[sel, z[sel]])][: cnt[g] - hi[g]]
            z[drop] = 0
        cnt = group_counts(inst, z)
        # add to under-target groups (highest score first), evicting if needed
        for g in np.where(cnt < lo)[0]:
            need = lo[g] - cnt[g]
            mem = inst.members(g)
            free = mem[z[mem] == 0]
            if free.size == 0:
                continue
            bk = np.argmax(score[free, 1:], axis=1) + 1
            order = np.argsort(-score[free, bk])
            usedB = int((z > 0).sum())
            usedC = float(inst.c[np.arange(inst.n), z].sum())
            for o in order:
                if need <= 0:
                    break
                i, k = free[o], bk[o]
                while (usedB + 1 > bud.B or usedC + inst.c[i, k] > bud.C + 1e-9):
                    v = _evict_victim(inst, z, hi, lo, g)
                    if v < 0:
                        break
                    usedC -= inst.c[v, z[v]]
                    usedB -= 1
                    z[v] = 0
                if usedB + 1 <= bud.B and usedC + inst.c[i, k] <= bud.C + 1e-9:
                    z[i] = k
                    usedB += 1
                    usedC += inst.c[i, k]
                    need -= 1
        lo, hi = _bounds(z)
        cnt = group_counts(inst, z)
        if np.all(cnt >= lo) and np.all(cnt <= hi):
            break

    # ---- phase 2: intensity parity --------------------------------------
    for _ in range(8):
        _, yb, _, ybar = group_rates(inst, z)
        if float(np.max(np.abs(yb - ybar))) <= bud.eps_y + 1e-12:
            break
        moved = False
        for g in range(inst.m):
            if yb[g] > ybar + bud.eps_y:                       # too much intensity: downgrade
                mem = inst.members(g)
                sel = mem[z[mem] > 1]
                if sel.size == 0:
                    continue
                marg = inst.v[sel, z[sel]] - inst.v[sel, z[sel] - 1]
                need = int(np.ceil((yb[g] - ybar - bud.eps_y) * inst.sizes[g]))
                for i in sel[np.argsort(marg)][:max(need, 1)]:
                    z[i] -= 1
                    moved = True
            elif yb[g] < ybar - bud.eps_y:                     # too little: upgrade
                mem = inst.members(g)
                sel = mem[(z[mem] > 0) & (z[mem] < inst.K)]
                if sel.size == 0:
                    continue
                marg = inst.v[sel, np.minimum(z[sel] + 1, inst.K)] - inst.v[sel, z[sel]]
                need = int(np.ceil((ybar - bud.eps_y - yb[g]) * inst.sizes[g]))
                usedC = inst.c[np.arange(inst.n), z].sum()
                for i in sel[np.argsort(-marg)][:max(need, 1)]:
                    add = inst.c[i, z[i] + 1] - inst.c[i, z[i]]
                    if usedC + add <= bud.C + 1e-9:
                        z[i] += 1
                        usedC += add
                        moved = True
        if not moved:
            break
    return z


def _evict_victim(inst, z, hi, lo, protect_g):
    sel = np.where(z > 0)[0]
    if sel.size == 0:
        return -1
    cnt = group_counts(inst, z)
    gs = inst.group[sel]
    mask = (gs != protect_g) & (cnt[gs] > lo[gs])
    ok = sel[mask]
    if ok.size == 0:
        ok = sel[gs != protect_g]
    if ok.size == 0:
        return -1
    return int(ok[np.argmin(inst.v[ok, z[ok]])])


# ----------------------------------------------------------------------
# Feasibility-preserving polish (applied identically to every equity-aware method)
# ----------------------------------------------------------------------

def polish(inst: Instance, z: np.ndarray, bud: Budget, passes: int = 3) -> np.ndarray:
    """Improve welfare without changing any group's enrolment count or intensity
    profile, then spend residual capacity on the highest-marginal-value upgrades.

    Step 1 keeps, for every (group, intensity) bucket, the same number of enrolled
    participants, so xbar_g and ybar_g are invariant and any certified residual is
    preserved exactly.  Step 2 only makes moves that leave the residual at or below
    its current value and respect both budgets.
    """
    z = z.copy()
    z_in = z.copy()
    n, K = inst.n, inst.K
    for _ in range(passes):
        before = welfare(inst, z)
        # --- step 1: within-(group, level) exchange -------------------------
        # Bucket counts are kept, so xbar_g, ybar_g and both budget totals are
        # invariant; the re-selection is accepted per group only if it raises
        # that group's welfare, so this step never lowers welfare.
        for g in range(inst.m):
            members = inst.members(g)
            if members.size == 0:
                continue
            counts = np.array([(z[members] == k).sum() for k in range(1, K + 1)])
            if counts.sum() == 0:
                continue
            avail = np.ones(members.size, dtype=bool)
            newz = np.zeros(members.size, dtype=int)
            # allocate the most expensive levels first
            for k in range(K, 0, -1):
                need = int(counts[k - 1])
                if need == 0:
                    continue
                vals = np.where(avail, inst.v[members, k], -np.inf)
                pick = np.argpartition(-vals, min(need, vals.size - 1))[:need]
                newz[pick] = k
                avail[pick] = False
            old_w = float(inst.v[members, z[members]].sum())
            new_w = float(inst.v[members, newz].sum())
            dcap = float(inst.c[members, newz].sum() - inst.c[members, z[members]].sum())
            capC = float(inst.c[np.arange(n), z].sum())
            if new_w > old_w + 1e-12 and capC + dcap <= bud.C + 1e-9:
                z[members] = newz
        # --- step 2: capacity-slack upgrades / loss-making drops -------------
        usedC = inst.c[np.arange(n), z].sum()
        usedB = int((z > 0).sum())
        sel = np.where(z > 0)[0]
        if sel.size:
            neg = sel[inst.v[sel, z[sel]] < 0]
            R0 = rounded_residual(inst, z, bud)
            for i in neg[np.argsort(inst.v[neg, z[neg]])]:
                k_old = z[i]
                z[i] = 0
                if rounded_residual(inst, z, bud) <= R0 + 1e-12:   # certificate kept
                    usedC -= inst.c[i, k_old]
                    usedB -= 1
                else:
                    z[i] = k_old
        up = np.where((z > 0) & (z < K))[0]
        if up.size:
            R0 = rounded_residual(inst, z, bud)
            marg = inst.v[up, np.minimum(z[up] + 1, K)] - inst.v[up, z[up]]
            for i in up[np.argsort(-marg)]:
                gain = inst.v[i, z[i] + 1] - inst.v[i, z[i]]
                if gain <= 0:
                    break
                add = inst.c[i, z[i] + 1] - inst.c[i, z[i]]
                if usedC + add > bud.C + 1e-9:
                    continue
                z[i] += 1
                R1 = rounded_residual(inst, z, bud)
                if R1 <= R0 + 1e-12:
                    usedC += add
                    R0 = R1
                else:
                    z[i] -= 1
        # --- step 3: enrol unused device budget where it is feasible -------
        R0 = rounded_residual(inst, z, bud)
        if usedB < bud.B:
            free = np.where(z == 0)[0]
            if free.size:
                bk = np.argmax(inst.v[free, 1:], axis=1) + 1
                gains = inst.v[free, bk]
                order = np.argsort(-gains)
                for o in order:
                    if usedB >= bud.B:
                        break
                    i, k = free[o], bk[o]
                    if gains[o] <= 0:
                        break
                    if usedC + inst.c[i, k] > bud.C + 1e-9:
                        continue
                    z[i] = k
                    R1 = rounded_residual(inst, z, bud)
                    if R1 <= R0 + 1e-12:
                        usedC += inst.c[i, k]
                        usedB += 1
                        R0 = R1
                    else:
                        z[i] = 0
        if welfare(inst, z) <= before + 1e-12:
            break
    # every accepted move is welfare-increasing and residual-non-increasing; this
    # guard only documents the invariant
    if (welfare(inst, z) < welfare(inst, z_in) - 1e-9
            or rounded_residual(inst, z, bud) > rounded_residual(inst, z_in, bud) + 1e-12):
        return z_in
    return z


# ----------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------

@dataclass
class Alloc:
    z: np.ndarray
    welfare: float
    runtime: float
    extras: Dict = field(default_factory=dict)


def _finish(inst, z, t0, **extras) -> Alloc:
    return Alloc(z=z, welfare=welfare(inst, z), runtime=time.perf_counter() - t0, extras=extras)


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------

def alloc_random(inst: Instance, bud: Budget, rng) -> Alloc:
    t0 = time.perf_counter()
    z = np.zeros(inst.n, dtype=int)
    usedB, usedC = 0, 0.0
    for i in rng.permutation(inst.n):
        if usedB >= bud.B:
            break
        for k in rng.permutation(np.arange(1, inst.K + 1)):
            if usedC + inst.c[i, k] <= bud.C + 1e-9:
                z[i] = k
                usedC += inst.c[i, k]
                usedB += 1
                break
    return _finish(inst, polish(inst, z, bud), t0)


def alloc_risk_greedy(inst: Instance, bud: Budget) -> Alloc:
    """Rank by raw risk r_i, take the highest affordable intensity. No fairness, no cost model."""
    t0 = time.perf_counter()
    z = np.zeros(inst.n, dtype=int)
    usedB, usedC = 0, 0.0
    for i in np.argsort(-inst.r):
        if usedB >= bud.B:
            break
        for k in range(inst.K, 0, -1):
            if usedC + inst.c[i, k] <= bud.C + 1e-9:
                z[i] = k
                usedC += inst.c[i, k]
                usedB += 1
                break
    return _finish(inst, polish(inst, z, bud), t0)


def alloc_greedy(inst: Instance, bud: Budget) -> Alloc:
    """Bang-per-capacity greedy: the efficiency reference (no equity constraint)."""
    t0 = time.perf_counter()
    score = inst.v / (inst.c + inst.delta)
    z = polish(inst, greedy_sweep(inst, inst.v, score, bud), bud)
    return _finish(inst, z, t0)


def alloc_group_quota(inst: Instance, bud: Budget) -> Alloc:
    """Hard proportional quota per group, then in-group bang-per-capacity greedy."""
    t0 = time.perf_counter()
    share = inst.sizes / inst.sizes.sum()
    Bg = np.floor(share * bud.B).astype(int)
    Cg = share * bud.C
    z = np.zeros(inst.n, dtype=int)
    score = inst.v / (inst.c + inst.delta)
    for g in range(inst.m):
        sub = inst.members(g)
        val = np.zeros((sub.size, inst.K + 1))
        val[:, :] = inst.v[sub]
        sc = score[sub]
        ii, kk = np.where(val[:, 1:] > 0)
        kk += 1
        if ii.size == 0:
            continue
        order = np.lexsort((kk, ii, -sc[ii, kk]))
        ub, uc = 0, 0.0
        seen = np.zeros(sub.size, bool)
        for t in order:
            i, k = ii[t], kk[t]
            if seen[i] or ub >= Bg[g]:
                continue
            if uc + inst.c[sub[i], k] > Cg[g] + 1e-9:
                continue
            z[sub[i]] = k
            seen[i] = True
            ub += 1
            uc += inst.c[sub[i], k]
    z = polish(inst, z, bud)
    return _finish(inst, z, t0)


def alloc_lagrangian_index(inst: Instance, bud: Budget, iters: int = 40) -> Alloc:
    """Lagrangian / Whittle-style index policy: bisect a capacity price mu, assign each
    participant its price-adjusted best intensity, then take the top-B indices.

    This is the standard budgeted-index heuristic used for resource allocation in
    restless-bandit health programmes; it is a strictly stronger efficiency baseline
    than greedy because it prices capacity globally instead of sweeping locally.
    """
    t0 = time.perf_counter()
    lo, hi = 0.0, float(np.max(inst.v) / max(1e-9, np.min(inst.c[:, 1:]))) + 1.0
    best = np.zeros(inst.n, dtype=int)
    for _ in range(iters):
        mu = 0.5 * (lo + hi)
        adj = inst.v - mu * inst.c
        k_star = np.argmax(adj, axis=1)
        gain = adj[np.arange(inst.n), k_star]
        cand = np.where((k_star > 0) & (gain > 0))[0]
        if cand.size > bud.B:
            cand = cand[np.argsort(-gain[cand])[: bud.B]]
        z = np.zeros(inst.n, dtype=int)
        z[cand] = k_star[cand]
        used = inst.c[np.arange(inst.n), z].sum()
        if used > bud.C:
            lo = mu
        else:
            hi = mu
            best = z
    z = best
    if (z > 0).sum() == 0:
        z = alloc_greedy(inst, bud).z
    return _finish(inst, polish(inst, z, bud), t0)


def alloc_fair_submodular(inst: Instance, bud: Budget) -> Alloc:
    """Fair greedy under a partition-matroid fairness constraint.

    Adaptation of fairness-constrained submodular maximisation (per-group lower and
    upper cardinality bounds enforced during the greedy sweep, then a top-up pass).
    """
    t0 = time.perf_counter()
    ex = eps_x_of(bud, bud.ref_x)
    ref = ref_rates(inst, bud, bud.ref_x)
    lo = np.maximum(np.ceil((ref - ex) * inst.sizes - 1e-9), 0).astype(int)
    hi = np.minimum(np.floor((ref + ex) * inst.sizes + 1e-9),
                    inst.sizes).astype(int)
    score = inst.v / (inst.c + inst.delta)
    z = greedy_sweep(inst, inst.v, score, bud, lower=lo, upper=hi)
    z = polish(inst, repair(inst, z, bud, score), bud)
    return _finish(inst, z, t0)


def alloc_leximin(inst: Instance, bud: Budget) -> Alloc:
    """Equitable (max-min) index policy: repeatedly serve the group whose current
    assignment rate is lowest, taking its best remaining candidate."""
    t0 = time.perf_counter()
    score = inst.v / (inst.c + inst.delta)
    best_k = np.argmax(score[:, 1:], axis=1) + 1
    order = {g: list(inst.members(g)[np.argsort(-score[inst.members(g), best_k[inst.members(g)]])])
             for g in range(inst.m)}
    ptr = {g: 0 for g in range(inst.m)}
    z = np.zeros(inst.n, dtype=int)
    cnt = np.zeros(inst.m)
    usedB, usedC = 0, 0.0
    while usedB < bud.B:
        g = int(np.argmin(cnt / inst.sizes))
        placed = False
        while ptr[g] < len(order[g]):
            i = order[g][ptr[g]]
            ptr[g] += 1
            k = best_k[i]
            if inst.v[i, k] <= 0:
                continue
            if usedC + inst.c[i, k] <= bud.C + 1e-9:
                z[i] = k
                usedB += 1
                usedC += inst.c[i, k]
                cnt[g] += 1
                placed = True
                break
        if not placed:
            cnt[g] = np.inf
            if np.all(np.isinf(cnt)):
                break
    z = polish(inst, z, bud)
    return _finish(inst, z, t0)


def alloc_proxy_lagrangian(inst: Instance, bud: Budget, T: int = 100) -> Alloc:
    """Constrained-optimisation baseline in the proxy-Lagrangian style: multiplicative
    weights on a simplex over the fairness constraints, best iterate returned.
    Like the published method it enforces the equity constraints only approximately,
    through the dual iterates: it has no residual-certified repair stage, so a returned
    allocation carries no parity certificate.  It receives the same local polish as
    every other method."""
    t0 = time.perf_counter()
    nc = 2 * inst.m
    w = np.ones(nc) / nc
    eta = 0.5
    best_z, best_key = None, None
    for t in range(1, T + 1):
        adj = inst.v.copy()
        for g in range(inst.m):
            pen = (w[g] - w[inst.m + g]) / inst.sizes[g]
            adj[inst.group == g, 1:] -= pen * np.max(np.abs(inst.v)) * inst.n / 10.0
        adj[:, 0] = 0.0
        z = greedy_sweep(inst, adj, adj / (inst.c + inst.delta), bud)
        xb, _, xbar, _ = group_rates(inst, z)
        viol = np.concatenate([xb - xbar - bud.eps_x, xbar - xb - bud.eps_x])
        w = w * np.exp(eta * viol / max(1e-9, np.abs(viol).max()))
        w = w / w.sum()
        key = (rounded_residual(inst, z, bud), -welfare(inst, z))
        if best_key is None or key < best_key:
            best_key, best_z = key, z.copy()
    return _finish(inst, polish(inst, best_z, bud), t0)


def alloc_lp_round(inst: Instance, bud: Budget, rng=None, enforce_fair: bool = True) -> Alloc:
    """LP relaxation + independent randomised rounding + feasibility repair."""
    t0 = time.perf_counter()
    val, zf, _ = lp_solve(inst, bud, enforce_fair=enforce_fair, want_solution=True)
    if zf is None:
        return alloc_greedy(inst, bud)
    rng = rng or np.random.default_rng(0)
    z = np.zeros(inst.n, dtype=int)
    for i in range(inst.n):
        pr = np.clip(zf[i], 0, None)
        s = pr.sum()
        if s <= 0:
            continue
        pr = pr / max(s, 1e-12) * min(1.0, s)
        u = rng.random()
        cum = 0.0
        for k in range(1, inst.K + 1):
            cum += pr[k - 1]
            if u <= cum:
                z[i] = k
                break
    # enforce budgets, then repair parity
    order = np.argsort(-(inst.v[np.arange(inst.n), z] / (inst.c[np.arange(inst.n), z] + inst.delta)))
    keep = np.zeros(inst.n, bool)
    usedB, usedC = 0, 0.0
    for i in order:
        if z[i] == 0:
            continue
        if usedB + 1 <= bud.B and usedC + inst.c[i, z[i]] <= bud.C + 1e-9:
            keep[i] = True
            usedB += 1
            usedC += inst.c[i, z[i]]
    z = np.where(keep, z, 0)
    z = polish(inst, repair(inst, z, bud), bud)
    return _finish(inst, z, t0)


# ----------------------------------------------------------------------
# PDFM
# ----------------------------------------------------------------------

@dataclass
class PDFMTrace:
    residual: np.ndarray
    objective: np.ndarray
    lam: np.ndarray


def alloc_pdfm(inst: Instance, bud: Budget, T: int = 100, gamma: Optional[float] = None,
               two_sided: bool = True, do_repair: bool = True, use_bpc: bool = True,
               keep_trace: bool = False, static_dual: bool = False,
               do_polish: bool = True) -> Alloc:
    """Primal-Dual Fair Mechanism (Algorithm 1)."""
    t0 = time.perf_counter()
    m, K, n = inst.m, inst.K, inst.n
    lxp = np.zeros(m); lxn = np.zeros(m); lyp = np.zeros(m); lyn = np.zeros(m)
    if gamma is None:
        # report-independent step: n_min times a public value scale, over sqrt(T)
        gamma = float(inst.sizes.min() * GAMMA0 / np.sqrt(max(T, 1)))
    wneed = bud.need_w if bud.need_w is not None else np.ones(m)
    lam_sum = np.zeros(4 * m)
    karr = np.arange(K + 1, dtype=float)
    best_z, best_key = None, None
    res_hist = np.zeros(T + 1)
    obj_hist = np.zeros(T + 1)
    lam_hist = np.zeros((T + 1, 4 * m))

    for t in range(1, T + 1):
        # population-referenced parity: group term minus population term
        dx = (lxp - lxn) / inst.sizes - float(((lxp - lxn) * wneed).sum()) / n
        dy = (lyp - lyn) / inst.sizes - float((lyp - lyn).sum()) / n
        tv = inst.v.copy()
        for g in range(m):
            msk = inst.group == g
            tv[msk, 1:] -= dx[g]
            tv[msk, 1:] -= dy[g] * karr[1:][None, :]
        tv[:, 0] = 0.0
        score = tv / (inst.c + inst.delta) if use_bpc else tv
        z_raw = greedy_sweep(inst, tv, score, bud)

        xb, yb, xbar, ybar = group_rates(inst, z_raw)
        ex = eps_x_of(bud, xbar)
        ref = ref_rates(inst, bud, xbar)
        hxp = xb - ref - ex
        hxn = ref - xb - ex
        hyp = yb - ybar - bud.eps_y
        hyn = ybar - yb - bud.eps_y

        z_t = repair(inst, z_raw, bud, score) if do_repair else z_raw
        R = rounded_residual(inst, z_t, bud)
        W = welfare(inst, z_t)
        if budget_ok(inst, z_t, bud):
            key = (R, -W)
            if best_key is None or key < best_key:
                best_key, best_z = key, z_t.copy()

        lam_sum += np.concatenate([lxp, lxn, lyp, lyn])
        if not static_dual:
            lxp = np.maximum(lxp + gamma * hxp, 0.0)
            lyp = np.maximum(lyp + gamma * hyp, 0.0)
            if two_sided:
                lxn = np.maximum(lxn + gamma * hxn, 0.0)
                lyn = np.maximum(lyn + gamma * hyn, 0.0)
        res_hist[t] = float(np.sum(np.maximum(hxp, 0)) + np.sum(np.maximum(hxn, 0))
                            + np.sum(np.maximum(hyp, 0)) + np.sum(np.maximum(hyn, 0)))
        obj_hist[t] = W
        lam_hist[t] = np.concatenate([lxp, lxn, lyp, lyn])

    if best_z is None:
        best_z = z_t
    if do_polish:
        best_z = polish(inst, best_z, bud)
    extras = {"residual": rounded_residual(inst, best_z, bud),
              "lam_bar": lam_sum / max(T, 1)}           # averaged (published) prices
    if keep_trace:
        extras["trace"] = PDFMTrace(res_hist, obj_hist, lam_hist)
    return _finish(inst, best_z, t0, **extras)


# ----------------------------------------------------------------------
# LP / ILP references
# ----------------------------------------------------------------------

def _constraint_matrix(inst: Instance, bud: Budget, enforce_fair: bool, rounded: bool = False):
    from scipy.sparse import lil_matrix
    n, K = inst.n, inst.K
    nk = n * K
    nrows = 2 + n + (4 * inst.m if enforce_fair else 0)
    A = lil_matrix((nrows, nk))
    lb = np.full(nrows, -np.inf)
    ub = np.zeros(nrows)
    A[0, :] = 1.0
    ub[0] = bud.B
    A[1, :] = inst.c[:, 1:].flatten()
    ub[1] = bud.C
    for i in range(n):
        A[2 + i, i * K:(i + 1) * K] = 1.0
        ub[2 + i] = 1.0
    if enforce_fair:
        row = 2 + n
        for g in range(inst.m):
            idx = np.where(inst.group == g)[0]
            cols = (idx[:, None] * K + np.arange(K)[None, :]).ravel()
            # xbar_g - xbar <= eps_x and xbar - xbar_g <= eps_x (likewise for y)
            krep = np.tile(np.arange(1.0, K + 1), n)
            gx = np.zeros(nk); gx[cols] = 1.0 / inst.sizes[g]
            px = np.full(nk, 1.0 / n)
            gy = np.zeros(nk); gy[cols] = krep[cols] / inst.sizes[g]
            py = krep / n
            ex = bud.eps_x + (1.0 / inst.sizes[g] if rounded else 0.0)
            if bud.rel_x > 0:                 # |xbar_g - xbar| <= tau xbar, linear in z
                A[row, :] = gx - (1 + bud.rel_x) * px; ub[row] = 0.0; row += 1
                A[row, :] = (1 - bud.rel_x) * px - gx; ub[row] = 0.0; row += 1
                ey = bud.eps_y + (inst.K / inst.sizes[g] if rounded else 0.0)
                A[row, :] = gy - py; ub[row] = ey; row += 1
                A[row, :] = py - gy; ub[row] = ey; row += 1
                continue
            ey = bud.eps_y + (inst.K / inst.sizes[g] if rounded else 0.0)
            A[row, :] = gx - px; ub[row] = ex; row += 1
            A[row, :] = px - gx; ub[row] = ex; row += 1
            A[row, :] = gy - py; ub[row] = ey; row += 1
            A[row, :] = py - gy; ub[row] = ey; row += 1
    return A.tocsr(), lb, ub


def lp_solve(inst: Instance, bud: Budget, enforce_fair: bool = True, want_solution: bool = False):
    from scipy.optimize import linprog
    A, lb, ub = _constraint_matrix(inst, bud, enforce_fair)
    obj = -inst.v[:, 1:].flatten()
    t0 = time.perf_counter()
    res = linprog(obj, A_ub=A, b_ub=ub, bounds=(0.0, 1.0), method="highs")
    rt = time.perf_counter() - t0
    if not res.success:
        return float("nan"), None, rt
    zf = res.x.reshape(inst.n, inst.K) if want_solution else None
    return float(-res.fun), zf, rt


def ilp_solve(inst: Instance, bud: Budget, enforce_fair: bool = True, time_limit: float = 120.0,
              rounded: bool = False):
    from scipy.optimize import milp, LinearConstraint, Bounds
    A, lb, ub = _constraint_matrix(inst, bud, enforce_fair, rounded)
    obj = -inst.v[:, 1:].flatten()
    nk = obj.size
    t0 = time.perf_counter()
    res = milp(c=obj, constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(nk), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 1e-4})
    rt = time.perf_counter() - t0
    if res.x is None:
        return float("nan"), None, rt, "no_solution"
    zf = res.x.reshape(inst.n, inst.K)
    z = np.zeros(inst.n, dtype=int)
    sel = zf.max(axis=1) > 0.5
    z[sel] = np.argmax(zf[sel], axis=1) + 1
    status = "optimal" if res.status == 0 else f"status_{res.status}"
    # best proven bound on the optimum (maximisation), from the solver's dual bound
    db = getattr(res, "mip_dual_bound", None)
    ilp_solve.last_bound = float(-db) if db is not None and np.isfinite(db) else float("nan")
    ilp_solve.last_gap = float(getattr(res, "mip_gap", float("nan")) or float("nan"))
    return float(-res.fun), z, rt, status


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def metrics(inst: Instance, z: np.ndarray, bud: Budget, ref_welfare: Optional[float] = None) -> Dict:
    xb, yb, xbar, ybar = group_rates(inst, z)
    x = (z > 0).astype(float)
    zf = z.astype(np.float64)
    deliv = inst.a[np.arange(inst.n), z] * zf          # expected delivered units
    out = {
        "residual_exact": exact_residual(inst, z, bud),
        "x_rate": float(x.mean()),
        "comp_tv": composition_tv(inst, x),            # enrolled-participant composition
        "comp_tv_units": composition_tv(inst, zf),     # funded-unit composition
        "comp_tv_deliv": composition_tv(inst, deliv),  # expected delivered-unit composition
        "welfare": welfare(inst, z),
        "gap_x": float(xb.max() - xb.min()),
        "gap_y": float(yb.max() - yb.min()),
        "max_dev_x": float(np.max(np.abs(xb - xbar))),
        "max_dev_y": float(np.max(np.abs(yb - ybar))),
        "residual": rounded_residual(inst, z, bud),
        "rwc": float((x * inst.r).sum() / max(inst.r.sum(), 1e-12)),
        "recall_s": float((x * inst.y).sum() / max(inst.y.sum(), 1e-12)),
        "n_assigned": int(x.sum()),
        "cap_used": float(inst.c[np.arange(inst.n), z].sum()),
        "budget_ok": bool(budget_ok(inst, z, bud)),
    }
    if ref_welfare:
        out["r_ug"] = out["welfare"] / ref_welfare
    return out


def bootstrap_ci(vals, n_boot=2000, ci=0.95, seed=0):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    a = (1 - ci) / 2
    return float(v.mean()), float(0.5 * (np.quantile(bs, 1 - a) - np.quantile(bs, a)))
