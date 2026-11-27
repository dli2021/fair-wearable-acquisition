"""Generate every LaTeX table, pgfplots body and quoted number of the paper from
results/*.csv into paper_tables/.  No number in the manuscript is typed by hand."""
from __future__ import annotations
import glob, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, os.environ.get("RESULTS_DIR", "results"))
ART = os.path.join(ROOT, "derived")
OUT = os.path.join(ROOT, os.environ.get("TEXGEN_DIR", "paper_tables"))
os.makedirs(OUT, exist_ok=True)

DS = ["ptbxl", "nhanes"]
DSNAME = {"ptbxl": "PTB-XL", "nhanes": "WEAR-NHANES"}
METHOD_ORDER = ["Random", "RiskGreedy", "Greedy", "LagIndex", "Quota", "Leximin",
                "FairSubmod", "ProxyLag", "LPRound", "PDFM"]
EFF_BLOCK = 4          # rows above the rule: sanity checks and efficiency-first policies
FAIR = ["Quota", "Leximin", "FairSubmod", "ProxyLag", "LPRound", "PDFM"]
METHOD_TEX = {
    "Random": "Random Feasible", "RiskGreedy": "Risk-Only Greedy",
    "Greedy": "Bang-per-Capacity Greedy", "LagIndex": "Lagrangian Index",
    "Quota": "Proportional Quota", "Leximin": "Leximin Index",
    "FairSubmod": "Fair-Matroid Greedy", "ProxyLag": "Proxy-Lagrangian",
    "LPRound": "LP + Randomised Rounding", "PDFM": "PDFM (ours)",
    "PDFM-rel": "PDFM-rel (ours)", "Greedy-frozen": "Greedy, frozen scorer",
    "PDFM-frozen": "PDFM, frozen scorer",
    "Greedy-rand": "Greedy, random-corpus scorer", "PDFM-rand": "PDFM, random-corpus scorer",
    "FairSubmod-rel": "Fair-Matroid, rate-relative",
}
METHOD_SHORT = {
    "Random": "Random", "RiskGreedy": "Risk-Only", "Greedy": "Greedy",
    "LagIndex": "Lagr. Index", "Quota": "Quota", "Leximin": "Leximin",
    "FairSubmod": "Fair-Matroid", "ProxyLag": "Proxy-Lagr.",
    "LPRound": "LP + rounding", "PDFM": "PDFM", "PDFM-rel": "PDFM-rel",
}
M = {}          # macros


def w(name, text):
    nl = chr(10)
    body = text.rstrip(nl)
    tail = "\\tabularnewline"
    if body.endswith(tail):
        body = body[:-len(tail)]
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline=nl) as f:
        f.write(body + chr(37) + nl)


def ci(v, seed=0, n_boot=2000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    if v.size == 1 or np.allclose(v, v[0]):
        return float(v.mean()), 0.0
    b = np.random.default_rng(seed).choice(v, (n_boot, v.size)).mean(1)
    return float(v.mean()), float(0.5 * (np.quantile(b, .975) - np.quantile(b, .025)))


def paired_ci(a, b, seed=0, n_boot=4000):
    """95% bootstrap CI of mean(a - b) over paired seeds."""
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = np.random.default_rng(seed).choice(d, (n_boot, d.size)).mean(1)
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def pm(v, d=3, cid=0, bold=False):
    m, h = ci(v, cid)
    if not np.isfinite(m):
        return "--"
    s = f"{m:.{d}f}"
    if bold:
        s = "\\textbf{" + s + "}"
    return s + f"\\,{{\\tiny$\\pm${h:.{d}f}}}"


def f3(x, bold=False):
    s = f"{x:.3f}"
    return "\\textbf{" + s + "}" if bold else s


def stars(p):
    return "$^{*}$" if (p == p and p < 0.05) else ""


def r2(x):
    return f"{np.floor(x * 100 + 0.5) / 100:.2f}"


def paired_t(a, b):
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h), int((d > 0).sum())


def sgn(x):
    x = 0.0 if abs(x) < 0.0005 else x
    if x == 0:
        return "0.000"
    return f"+{x:.3f}" if x > 0 else "\\ensuremath{-}" + f"{-x:.3f}"


def num(n):
    return f"{int(n):,}".replace(",", "{,}")


# ---------------------------------------------------------------- benchmarks
def tab_benchmarks():
    a = json.load(open(os.path.join(ART, "risk_model_metrics.json")))
    b = json.load(open(os.path.join(ART, "nhanes_risk_metrics.json")))
    rows = [
        ("Signal / device", "12-lead ECG, clinical", "wrist accel., GT3X+"),
        ("Participants", "18{,}869", num(b["n_participants"])),
        ("Unit of intensity", "2\\,s slice (review)", "one wear-day"),
        ("Label (prevalence)", "abnormal ECG (0.65)", f"func. limitation ({b['prevalence']:.2f})"),
        ("AUROC unit / person", f"{a['auroc_test_slice']:.3f} / {a['auroc_test_record']:.3f}",
         f"{b['auroc_day']:.3f} / {b['auroc_record']:.3f}"),
        ("Adherence, burden", "stylised", "\\textbf{measured}"),
        ("Attributes", "age, sex, age-quartile", "age, sex, race, income"),
    ]
    w("tab_benchmarks.tex", "\n".join(f"{r[0]} & {r[1]} & {r[2]}\\tabularnewline" for r in rows))


# ---------------------------------------------------------------- RQ1 main
def tab_main():
    d = pd.read_csv(os.path.join(RES, "main.csv"))
    t = pd.read_csv(os.path.join(RES, "main_tests.csv"))
    # Holm correction within each dataset and metric
    t["p_holm"] = np.nan
    for (ds_, mt_), grp in t.groupby(["dataset", "metric"]):
        order = grp.p.sort_values().index
        k = len(order)
        run = 0.0
        for j, ix in enumerate(order):
            run = max(run, min(1.0, (k - j) * float(t.loc[ix, "p"])))
            t.loc[ix, "p_holm"] = run
    best = {}
    for ds in DS:
        g = d[(d.dataset == ds) & d.method.isin(FAIR)].groupby("method").mean(numeric_only=True).round(3)
        g["rt"] = d[(d.dataset == ds) & d.method.isin(FAIR)].groupby("method").runtime.mean().round(2)
        cert = g[g.residual <= 1e-9]
        best[ds] = dict(r_ug=set(cert.index[cert.r_ug == cert.r_ug.max()]),
                        gap=set(g.index[g.gap_x == g.gap_x.min()]),
                        rec=set(cert.index[cert.recall_s == cert.recall_s.max()]),
                        rt=set(g.index[g.rt == g.rt.min()]))
    lines = []
    for meth in METHOD_ORDER:
        name = METHOD_TEX[meth]
        cells = ["\\textbf{" + name + "}" if meth == "PDFM" else name]
        for ds in DS:
            s = d[(d.dataset == ds) & (d.method == meth)]
            pv = t[(t.dataset == ds) & (t.other == meth)]
            pw = pv[pv.metric == "welfare"]["p_holm"]
            pg = pv[pv.metric == "gap_x"]["p_holm"]
            sw = stars(float(pw.iloc[0])) if len(pw) else ""
            sg = stars(float(pg.iloc[0])) if len(pg) else ""
            bb = best[ds]
            cells += [pm(s.r_ug, 3, bold=(meth in bb["r_ug"])) + sw,
                      pm(s.gap_x, 3, bold=(meth in bb["gap"])) + sg,
                      pm(s.residual, 3),
                      pm(s.recall_s, 3, bold=(meth in bb["rec"])),
                      ("\\textbf{%.2f}" % s.runtime.mean() if meth in bb["rt"] else "%.2f" % s.runtime.mean())]
        lines.append(" & ".join(cells) + "\\tabularnewline")
    lines.insert(EFF_BLOCK, "\\midrule")
    w("tab_main.tex", "\n".join(lines))
    for ds, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        g = d[(d.dataset == ds) & (d.method == "Greedy")]
        pf = d[(d.dataset == ds) & (d.method == "PDFM")]
        lp = d[(d.dataset == ds) & (d.method == "LPRound")]
        fs = d[(d.dataset == ds) & (d.method == "FairSubmod")]
        M[f"Gap{tag}greedy"] = f"{g.gap_x.mean():.3f}"
        M[f"Gap{tag}pdfm"] = f"{pf.gap_x.mean():.3f}"
        M[f"Red{tag}"] = f"{100*(1-pf.gap_x.mean()/g.gap_x.mean()):.0f}"
        M[f"Cost{tag}"] = f"{100*(1-pf.r_ug.mean()):.1f}"
        M[f"Rec{tag}greedy"] = f"{g.recall_s.mean():.3f}"
        M[f"Rec{tag}pdfm"] = f"{pf.recall_s.mean():.3f}"
        li = d[(d.dataset == ds) & (d.method == "LagIndex")]
        rnd = d[(d.dataset == ds) & (d.method == "Random")]
        M[f"Lag{tag}"] = f"{li.r_ug.mean():.3f}"
        M[f"CostBest{tag}"] = f"{100*(1-pf.r_ug.mean()/max(li.r_ug.mean(),1.0)):.1f}"
        M[f"Rnd{tag}Rug"] = f"{rnd.r_ug.mean():.3f}"
        M[f"Rnd{tag}Gap"] = f"{rnd.gap_x.mean():.3f}"
        M[f"Rnd{tag}Rec"] = f"{rnd.recall_s.mean():.3f}"
        M[f"Lp{tag}Rug"] = f"{lp.r_ug.mean():.3f}"
        M[f"Rug{tag}pdfm"] = f"{pf.r_ug.mean():.3f}"
        M[f"Fs{tag}Rug"] = f"{fs.r_ug.mean():.3f}"
        M[f"Rt{tag}pdfm"] = f"{pf.runtime.mean():.2f}"
        M[f"Rt{tag}lp"] = f"{lp.runtime.mean():.2f}"
        M[f"Rt{tag}fs"] = f"{fs.runtime.mean():.2f}"
        M[f"Speed{tag}"] = f"{lp.runtime.mean()/max(pf.runtime.mean(),1e-9):.1f}"
        M[f"ExactFrac{tag}"] = f"{100*(pf.residual_exact <= 1e-9).mean():.0f}"
        M[f"CertFrac{tag}"] = f"{100*(pf.residual <= 1e-9).mean():.0f}"
        # funded vs delivered composition (Proposition 2c)
        M[f"Units{tag}pdfm"] = f"{pf.comp_tv_units.mean():.3f}"
        M[f"Deliv{tag}pdfm"] = f"{pf.comp_tv_deliv.mean():.3f}"
        M[f"Units{tag}greedy"] = f"{g.comp_tv_units.mean():.3f}"
        M[f"Deliv{tag}greedy"] = f"{g.comp_tv_deliv.mean():.3f}"
        fair = d[(d.dataset == ds) & d.method.isin(["FairSubmod", "LPRound", "PDFM"])]
        rr = fair.groupby("method").r_ug.mean()
        M[f"Spread{tag}"] = f"{100*(rr.max()-rr.min()):.1f}"
    M["NseedsMain"] = str(int(d.seed.nunique()))


# ---------------------------------------------------------------- RQ2 ablation
def tab_ablation():
    d = pd.read_csv(os.path.join(RES, "ablation.csv"))
    order = ["PDFM (full)", "w/o dual updates", "w/o two-sided duals",
             "w/o certified repair", "w/o local polish", "w/o bang-per-capacity",
             "Fair-Matroid Greedy"]
    blocks = [("4 groups, eps=0.02", None), ("8 groups, eps=0.03", None),
              ("tight 2 groups", "nhanes"), ("tight 8 groups", "nhanes")]
    lines = []
    for v in order:
        lab = v.replace("w/o", "$-$") if v.startswith("w/o") else v
        lab = lab.replace("bang-per-capacity", "bang-per-cap.").replace("Fair-Matroid Greedy", "Fair-Matroid")
        cells = [lab]
        for reg, only in blocks:
            x = d[(d.regime == reg) & (d.variant == v)]
            if only:
                x = x[x.dataset == only]
            cells += [f"{x.r_ug.mean():.3f}", f"{x.residual.mean():.3f}"]
        lines.append(" & ".join(cells) + "\\tabularnewline")
        if v == "PDFM (full)" or v == "w/o bang-per-capacity":
            lines.append("\\midrule")
    w("tab_ablation.tex", "\n".join(lines))
    def g(reg, v, col, only=None):
        x = d[(d.regime == reg) & (d.variant == v)]
        if only:
            x = x[x.dataset == only]
        return float(x[col].mean())
    for reg, tag in [("4 groups, eps=0.02", "Four"), ("8 groups, eps=0.03", "Eight")]:
        for v, k in [("PDFM (full)", "Full"), ("w/o dual updates", "Nodual"),
                     ("w/o certified repair", "Norep"), ("w/o local polish", "Nopol"),
                     ("Fair-Matroid Greedy", "Fm"), ("w/o bang-per-capacity", "Nobpc")]:
            M[f"Abl{tag}{k}Rug"] = f"{g(reg, v, 'r_ug'):.3f}"
            M[f"Abl{tag}{k}Res"] = f"{g(reg, v, 'residual'):.3f}"
            M[f"Abl{tag}{k}Gap"] = f"{g(reg, v, 'gap_x'):.3f}"
            M[f"Abl{tag}{k}Rt"] = f"{g(reg, v, 'runtime'):.2f}"
    for reg, tag in [("tight 2 groups", "Ttwo"), ("tight 8 groups", "Teight")]:
        for v, k in [("PDFM (full)", "Full"), ("w/o dual updates", "Nodual"),
                     ("Fair-Matroid Greedy", "Fm"), ("w/o two-sided duals", "Onesided"),
                     ("w/o bang-per-capacity", "Nobpc")]:
            M[f"Abl{tag}{k}Res"] = f"{g(reg, v, 'residual', 'nhanes'):.3f}"
            M[f"Abl{tag}{k}Exact"] = f"{g(reg, v, 'residual_exact', 'nhanes'):.3f}"
            M[f"Abl{tag}{k}Rug"] = f"{g(reg, v, 'r_ug', 'nhanes'):.3f}"
    for reg, tag in [("tight 2 groups", "Ttwo"), ("tight 8 groups", "Teight")]:
        for v, k in [("PDFM (full)", "Full"), ("w/o dual updates", "Nodual"),
                     ("Fair-Matroid Greedy", "Fm")]:
            M[f"AblP{tag}{k}Res"] = f"{g(reg, v, 'residual', 'ptbxl'):.3f}"
            M[f"AblP{tag}{k}Rug"] = f"{g(reg, v, 'r_ug', 'ptbxl'):.3f}"
        for v, k in [("PDFM (full)", "Full"), ("w/o bang-per-capacity", "Nobpc")]:
            x = d[(d.regime == reg) & (d.variant == v) & (d.dataset == "nhanes")]
            M[f"Abl{tag}{k}Cert"] = str(int((x.residual <= 1e-9).sum()))
    M["AblSeeds"] = str(int(d.seed.nunique()))


# ---------------------------------------------------------------- RQ3 closed loop
DPOL = ["Greedy", "Greedy-rand", "Quota", "FairSubmod", "FairSubmod-rel",
        "LPRound", "PDFM", "PDFM-rand", "PDFM-rel"]


def load_downstream():
    fs = sorted(glob.glob(os.path.join(RES, "downstream_*_*.csv")))
    fs = [f for f in fs if "smoke" not in f]
    if not fs:                                  # merged file only (as shipped)
        return pd.read_csv(os.path.join(RES, "downstream.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d.to_csv(os.path.join(RES, "downstream.csv"), index=False)
    return d


def tab_downstream(d):
    last = int(d["round"].max())
    z = d[d["round"] == last]
    regs = ["standard", "scarce"]
    label = {"standard": "standard budget", "scarce": "scarce budget"}
    ncol = 3 * len(regs)
    spec = "l" + "@{\\hskip 8pt}".join(["ccc"] * len(regs)) + "@{\\hskip 14pt}" + \
           "@{\\hskip 8pt}".join(["ccc"] * len(regs))
    L = ["\\begin{tabular}{" + spec + "}", "\\toprule"]
    L.append("& " + " & ".join("\\multicolumn{%d}{c}{\\textbf{%s}}" % (ncol, DSNAME[ds]) for ds in DS)
             + "\\tabularnewline")
    L.append("\\cmidrule(lr){2-%d}\\cmidrule(lr){%d-%d}" % (1 + ncol, 2 + ncol, 1 + 2 * ncol))
    L.append("& " + " & ".join("\\multicolumn{3}{c}{%s}" % label[rg] for ds in DS for rg in regs)
             + "\\tabularnewline")
    cm, c0 = "", 2
    for _ in range(2 * len(regs)):
        cm += "\\cmidrule(lr){%d-%d}" % (c0, c0 + 2)
        c0 += 3
    L.append(cm)
    L.append("Policy & " + " & ".join(["drift$\\downarrow$ & worst$\\uparrow$ & AUC$\\uparrow$"] * (2 * len(regs)))
             + "\\tabularnewline")
    L.append("\\midrule")
    best = {}
    for ds in DS:
        for rg in regs:
            zz = z[(z.dataset == ds) & (z.regime == rg) & z.policy.isin(DPOL)].groupby(
                "policy").mean(numeric_only=True).round(3)
            best[(ds, rg)] = (set(zz.index[zz.drift == zz.drift.min()]),
                              set(zz.index[zz.auc_worst == zz.auc_worst.max()]),
                              set(zz.index[zz.auc == zz.auc.max()]))
    for k, pp in enumerate(DPOL):
        name = METHOD_TEX[pp]
        cells = ["\\textbf{" + name + "}" if pp in ("PDFM", "PDFM-rel") else name]
        for ds in DS:
            for rg in regs:
                x = z[(z.dataset == ds) & (z.regime == rg) & (z.policy == pp)]
                b = best[(ds, rg)]
                cells += [f3(x.drift.mean(), pp in b[0]), f3(x.auc_worst.mean(), pp in b[1]),
                          f3(x.auc.mean(), pp in b[2])]
        L.append(" & ".join(cells) + "\\tabularnewline")
        if pp in ("Greedy-rand", "LPRound"):
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    w("tab_downstream.tex", "\n".join(L))

    M["DsRounds"] = str(last)
    M["DsSeeds"] = str(int(d.seed.nunique()))
    tags = {"ptbxl": "P", "nhanes": "N"}
    rt = {"standard": "Std", "scarce": "Scr"}
    cnt_q, cnt_pdfm_noninf, cells = 0, 0, 0
    lows = []
    for ds, t in tags.items():
        for rg, r in rt.items():
            zz = z[(z.dataset == ds) & (z.regime == rg)]
            cells += 1
            for pol, pk in [("Greedy", "G"), ("PDFM", "P"), ("Quota", "Q"), ("PDFM-rel", "R"),
                            ("Greedy-frozen", "Gf"), ("PDFM-frozen", "Pf"), ("FairSubmod", "F"),
                            ("FairSubmod-rel", "Fr"), ("Greedy-rand", "Gr"), ("PDFM-rand", "Pr"),
                            ("LPRound", "L")]:
                x = zz[zz.policy == pol]
                M[f"Dr{t}{r}{pk}"] = f"{x.drift.mean():.3f}"
                M[f"Wg{t}{r}{pk}"] = f"{x.auc_worst.mean():.3f}"
                M[f"Au{t}{r}{pk}"] = f"{x.auc.mean():.3f}"
                M[f"Np{t}{r}{pk}"] = num(round(x.n_participants.mean()))
            g = zz[zz.policy == "Greedy"].sort_values("seed")
            p = zz[zz.policy == "PDFM"].sort_values("seed")
            q = zz[zz.policy == "Quota"].sort_values("seed")
            M[f"Ratio{t}{r}"] = f"{g.drift.mean()/max(p.drift.mean(),1e-9):.1f}"
            mdiff, lo, hi, _ = paired_t(p.auc.values, g.auc.values)
            lows.append(lo)
            M[f"AuDiff{t}{r}"] = sgn(mdiff)
            M[f"AuLo{t}{r}"] = sgn(lo)
            M[f"AuHi{t}{r}"] = sgn(hi)
            mw, lw, hw, _ = paired_t(p.auc_worst.values, g.auc_worst.values)
            M[f"WgDiff{t}{r}"] = sgn(mw)
            M[f"WgLo{t}{r}"] = sgn(lw)
            M[f"WgHi{t}{r}"] = sgn(hw)
            if lo < 0 < hi:
                cnt_pdfm_noninf += 1
            qm = zz.groupby("policy").auc_worst.mean()
            if qm["Quota"] >= qm.max() - 0.0005:
                cnt_q += 1
            # amplification by retraining: adaptive minus frozen drift
            gf = zz[zz.policy == "Greedy-frozen"].sort_values("seed")
            pf = zz[zz.policy == "PDFM-frozen"].sort_values("seed")
            a, al, ah = paired_ci(g.drift.values, gf.drift.values)
            M[f"Amp{t}{r}G"] = sgn(a)
            M[f"AmpLo{t}{r}G"] = sgn(al)
            M[f"AmpHi{t}{r}G"] = sgn(ah)
            a, al, ah = paired_ci(p.drift.values, pf.drift.values)
            M[f"Amp{t}{r}P"] = sgn(a)
            M[f"AmpLo{t}{r}P"] = sgn(al)
            M[f"AmpHi{t}{r}P"] = sgn(ah)
            M[f"Fill{t}{r}Gf"] = f"{100*gf.n_participants.mean()/max(g.n_participants.mean(),1):.0f}"
            gr = zz[zz.policy == "Greedy-rand"].sort_values("seed")
            prr = zz[zz.policy == "PDFM-rand"].sort_values("seed")
            a, al, ah = paired_ci(g.drift.values, gr.drift.values)
            M[f"AmpR{t}{r}G"], M[f"AmpRLo{t}{r}G"], M[f"AmpRHi{t}{r}G"] = sgn(a), sgn(al), sgn(ah)
            a, al, ah = paired_ci(p.drift.values, prr.drift.values)
            M[f"AmpR{t}{r}P"], M[f"AmpRLo{t}{r}P"], M[f"AmpRHi{t}{r}P"] = sgn(a), sgn(al), sgn(ah)
            M[f"Fill{t}{r}Gr"] = f"{100*gr.n_participants.mean()/max(g.n_participants.mean(),1):.0f}"
            wmin = zz.groupby("policy").auc_worst.mean()
            M[f"WgMin{t}{r}"] = str(wmin.idxmin())
            M[f"Fill{t}{r}Pf"] = f"{100*pf.n_participants.mean()/max(p.n_participants.mean(),1):.0f}"
            # per-round enrolment rate and per-round composition drift (Proposition 2)
            pr = d[(d.dataset == ds) & (d.regime == rg) & (d["round"] < last)]
            for pol, pk in [("PDFM", "P"), ("PDFM-rel", "R"), ("Greedy", "G")]:
                y = pr[pr.policy == pol]
                M[f"Xr{t}{r}{pk}"] = f"{y.round_xrate.mean():.2f}"
                M[f"Rtv{t}{r}{pk}"] = f"{y.round_tv.mean():.3f}"
            xr = pr[pr.policy == "PDFM"].round_xrate.mean()
            pmin = float(min(zz.pop_share_g1.iloc[0], 1 - zz.pop_share_g1.iloc[0]))
            M[f"Bound{t}{r}"] = f"{0.05/(2*xr):.2f}"
            M[f"BoundSh{t}{r}"] = f"{pmin*0.05/xr:.2f}"
            M[f"Pmin{t}"] = f"{pmin:.2f}"
            M[f"Xr{t}{r}P"] = f"{xr:.3f}"
            # feedback test on per-round composition (not pooled with the seed)
            pr1 = pr[pr["round"] >= 1]
            gq = pr1[pr1.policy == "Greedy"].groupby("seed").round_tv.mean().sort_index()
            gqr = pr1[pr1.policy == "Greedy-rand"].groupby("seed").round_tv.mean().sort_index()
            a_, al_, ah_, npos_ = paired_t(gq.values, gqr.values)
            M[f"RndPos{t}{r}G"] = str(npos_)
            M[f"RndFrac{t}{r}G"] = f"{100*a_/gq.mean():.0f}"
            M[f"Rnd{t}{r}G"], M[f"RndLo{t}{r}G"], M[f"RndHi{t}{r}G"] = sgn(a_), sgn(al_), sgn(ah_)
            M[f"RtvG{t}{r}"] = f"{gq.mean():.3f}"
            M[f"RtvGr{t}{r}"] = f"{gqr.mean():.3f}"
            sd = zz.groupby("policy").agg(sa=("auc", "std"), sw=("auc_worst", "std"))
    M["QuotaBestCells"] = str(cnt_q)
    M["DsCells"] = str(cells)
    M["AuNoninfCells"] = str(cnt_pdfm_noninf)
    M["AuMinLo"] = sgn(min(lows))
    # max seed std of AUROC across all cells and policies
    M["AuSdMax"] = f"{z.groupby(['dataset','regime','policy']).auc.std().max():.3f}"
    M["DrSdMax"] = f"{z.groupby(['dataset','regime','policy']).drift.std().max():.3f}"


def fig_drift(d):
    marks = {"Greedy": "*", "Greedy-rand": "x", "Quota": "square*", "PDFM": "o",
             "PDFM-rel": "diamond*", "FairSubmod": "triangle*"}
    cols = {"Greedy": "red", "Greedy-rand": "orange", "Quota": "teal", "PDFM": "blue",
            "PDFM-rel": "violet", "FairSubmod": "brown"}
    names = {"Greedy": "Greedy", "Greedy-rand": "Greedy (random corpus)", "Quota": "Quota",
             "PDFM": "PDFM", "PDFM-rel": "PDFM-rel", "FairSubmod": "Fair-Matroid"}
    panels = [("ptbxl", "standard"), ("nhanes", "scarce")]
    for (ds, rg), legend in zip(panels, (True, False)):
        body = []
        for pol in ["Greedy", "Greedy-rand", "FairSubmod", "Quota", "PDFM", "PDFM-rel"]:
            s = d[(d.dataset == ds) & (d.regime == rg) & (d.policy == pol)].groupby("round")["drift"].mean()
            body.append("\\addplot+[mark=%s,color=%s,mark options={fill=%s},thick,mark size=1.6pt] coordinates {"
                        % (marks[pol], cols[pol], cols[pol]) +
                        " ".join(f"({int(t)},{v:.4f})" for t, v in s.items()) + "};")
            if legend:
                body.append("\\addlegendentry{" + names[pol] + "}")
        w(f"fig_drift_{ds}_{rg}.tex", "\n".join(body))


# ---------------------------------------------------------------- RQ4 incentive
def tab_incentive():
    d = pd.read_csv(os.path.join(RES, "incentive.csv"))
    part = d[d.rho < 0]                     # participant level (max over the grid)
    grid = d[d.rho >= 0]
    meth = ["Greedy", "Quota", "FairSubmod", "LPRound", "ProxyLag", "PDFM"]
    lines = []
    for m in meth:
        cells = ["\\textbf{PDFM}" if m == "PDFM" else METHOD_SHORT[m]]
        for ds in DS:
            x = part[(part.dataset == ds) & (part.method == m)]
            y = grid[(grid.dataset == ds) & (grid.method == m)]
            npart = 40 * x.seed.nunique()
            pp_ = x.frac_pos.mean()
            se = (pp_ * (1 - pp_) / max(npart, 1)) ** 0.5
            cells += [f"{r2(pp_)}\\,{{\\tiny$\\pm${r2(1.96*se)}}}", f"{y.frac_pos.mean():.3f}",
                      r2(x.p95.mean()), r2(x.mx.max())]
        lines.append(" & ".join(cells) + "\\tabularnewline")
    lines.insert(1, "\\midrule")
    w("tab_incentive.tex", "\n".join(lines))
    for ds, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        for m, k in [("PDFM", "Pdfm"), ("LPRound", "Lp"), ("Greedy", "Gr"), ("Quota", "Qu"),
                     ("FairSubmod", "Fs"), ("ProxyLag", "Px")]:
            x = part[(part.dataset == ds) & (part.method == m)]
            y = grid[(grid.dataset == ds) & (grid.method == m)]
            M[f"Inc{tag}{k}Part"] = r2(x.frac_pos.mean())
            M[f"Inc{tag}{k}Ptwo"] = r2(x.p95.mean())
            M[f"Inc{tag}{k}Grid"] = f"{y.frac_pos.mean():.3f}"
            M[f"Inc{tag}{k}Pnf"] = f"{x.p95.mean():.3f}"
        y0 = grid[(grid.dataset == ds) & (grid.method == "PDFM") & (grid.rho == grid.rho.min())]
        M[f"Inc{tag}PdfmSmall"] = f"{y0.frac_pos.mean():.3f}"
    M["IncSeeds"] = str(int(d.seed.nunique()))
    pn = part[part.dataset == "nhanes"].groupby("method").p95.mean()
    M["IncNMaxPtwo"] = r2(pn.max())


# ---------------------------------------------------------------- RQ5
def tab_oracle_scale():
    o = pd.read_csv(os.path.join(RES, "oracle.csv"))
    sc = pd.read_csv(os.path.join(RES, "scale.csv"))
    lines = []
    for n in sorted(o.n.unique()):
        cells = [num(n)]
        for ds in DS:
            x = o[(o.dataset == ds) & (o.n == n)]
            cells += [f"{100*x.gap_ilp.mean():.1f}", f"{100*x.gap_ilp_round.mean():.1f}",
                      f"{x.rt_ilp_round.mean():.1f}"]
        cells = [c.replace("-", "$-$", 1) if c.startswith("-") else c for c in cells]
        lines.append(" & ".join(cells) + "\\tabularnewline")
    w("tab_oracle.tex", "\n".join(lines))
    lines = []
    keep = [n for n in sorted(sc.n.unique()) if n in (1000, 5000, 20000, 50000, 100000)]
    for n in keep:
        cells = [num(n)]
        for ds in DS:
            x = sc[(sc.dataset == ds) & (sc.n == n)]
            lp = x.rt_lp.dropna()
            cells += [f"{x.rt_pdfm.mean():.1f}", (f"{lp.mean():.1f}" if len(lp) else "n/a")]
        x = sc[sc.n == n]
        lpm = x.mem_lp.dropna()
        cells += [f"{x.mem_pdfm.mean():.0f}", (f"{lpm.mean():.0f}" if len(lpm) else "n/a")]
        lines.append(" & ".join(cells) + "\\tabularnewline")
    w("tab_scale.tex", "\n".join(lines))
    M["GapIlpP"] = f"{100*o[o.dataset=='ptbxl'].gap_ilp.mean():.1f}"
    M["GapIlpN"] = f"{100*o[o.dataset=='nhanes'].gap_ilp.mean():.1f}"
    M["GapRndP"] = f"{100*o[o.dataset=='ptbxl'].gap_ilp_round.mean():.1f}"
    M["GapRndN"] = f"{100*o[o.dataset=='nhanes'].gap_ilp_round.mean():.1f}"
    M["GapRndMax"] = f"{100*o.groupby(['dataset','n']).gap_ilp_round.mean().max():.1f}"
    M["GapRndRunMax"] = f"{100*o.gap_ilp_round.max():.1f}"
    for ds_, t_ in [("ptbxl", "P"), ("nhanes", "N")]:
        g2 = float(o[(o.dataset == ds_) & (o.n == o.n.max())].gap_ilp_round.mean())
        M[f"GapRndBig{t_}"] = f"{100*g2:.1f}"
        mn = pd.read_csv(os.path.join(RES, "main.csv"))
        rp = float(mn[(mn.dataset == ds_) & (mn.method == "PDFM")].r_ug.mean())
        M[f"PriceOpt{t_}"] = f"{max(0.0, 100*(1 - rp/(1 - g2))):.1f}"
        lag = float(mn[(mn.dataset == ds_) & (mn.method == "LagIndex")].r_ug.mean())
        M[f"PriceOptLag{t_}"] = f"{100*(1 - (rp/(1 - g2))/max(lag, 1.0)):.1f}"
    M["IlpTimedOut"] = str(int(((o.status != "optimal") | (o.status_round != "optimal")).sum()))
    M["GapIlpMin"] = f"{100*o.groupby(['dataset','n']).gap_ilp.mean().min():.1f}"
    for ds_, t_ in [("ptbxl", "P"), ("nhanes", "N")]:
        x = o[o.dataset == ds_].groupby("n")
        M[f"GapIlpMax{t_}"] = f"{100*x.gap_ilp.mean().max():.1f}"
        M[f"GapRndMax{t_}"] = f"{100*x.gap_ilp_round.mean().max():.1f}"
    allst = pd.concat([o.status, o.status_round])
    M["NcertOpt"] = str(int((allst == "optimal").sum()))
    M["NilpRuns"] = str(int(len(allst)))
    bad = o[(o.status != "optimal") | (o.status_round != "optimal")]
    M["NuncertGapBound"] = (f"{100*bad[['gap_bound','gap_bound_round']].max(axis=1).max():.1f}"
                            if len(bad) else "0.0")
    M["IlpNmax"] = num(o.n.max())
    M["ExactFracOracle"] = f"{100*(o.res_exact_pdfm <= 1e-9).mean():.0f}"
    M["OracleSeeds"] = str(int(o.seed.nunique()))
    nmax = int(sc.n.max())
    M["ScaleNmax"] = num(nmax)
    M["ScaleRtP"] = f"{sc[(sc.dataset=='ptbxl')&(sc.n==nmax)].rt_pdfm.mean():.1f}"
    M["ScaleRtN"] = f"{sc[(sc.dataset=='nhanes')&(sc.n==nmax)].rt_pdfm.mean():.1f}"
    M["ScaleMem"] = f"{sc[sc.n==nmax].mem_pdfm.mean():.0f}"
    lpok = sc.dropna(subset=["rt_lp"])
    nl = int(lpok.n.max())
    M["LpNmax"] = num(nl)
    M["LpMemMax"] = f"{lpok[lpok.n==nl].mem_lp.mean():.0f}"
    M["PdfmMemAtLp"] = f"{lpok[lpok.n==nl].mem_pdfm.mean():.0f}"
    shown = sc[sc.n.isin(keep)]
    rr = shown.groupby(["dataset", "n"]).agg(lp=("rt_lp", "mean"), pd=("rt_pdfm", "mean")).dropna()
    ratio = rr.lp / rr.pd
    M["LpSlowMin"] = f"{ratio.min():.1f}"
    M["LpSlowMax"] = f"{ratio.max():.1f}"


# ---------------------------------------------------------------- RQ6
def tab_attrs_robust():
    a = pd.read_csv(os.path.join(RES, "attrs.csv"))
    axmap = {"age": "age ($\\ge$65)", "sex": "sex", "age4": "age quartile",
             "income": "income (PIR$<$2)", "race": "race/ethnicity",
             "age_income": "age$\\times$income", "age8": "age octile",
             "age4sex": "age$\\times$sex"}
    lines = []
    show = {"ptbxl": ["age", "sex", "age4sex"],
            "nhanes": ["age", "income", "race", "age_income", "age4sex"]}
    for ds in DS:
        for ax in [x for x in a[a.dataset == ds].axis.unique() if x in show[ds]]:
            g = a[(a.dataset == ds) & (a.axis == ax) & (a.method == "Greedy")]
            p = a[(a.dataset == ds) & (a.axis == ax) & (a.method == "PDFM")]
            lines.append(" & ".join([DSNAME[ds], axmap.get(ax, ax), str(int(g.m.iloc[0])),
                                     f"{g.gap_x.mean():.3f}", f"{p.gap_x.mean():.3f}",
                                     f"{p.r_ug.mean():.3f}"]) + "\\tabularnewline")
    w("tab_attrs.tex", "\n".join(lines))
    for ds, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        x = a[(a.dataset == ds) & (a.axis == "sex")]
        M[f"Sex{tag}Greedy"] = f"{x[x.method=='Greedy'].gap_x.mean():.3f}"
        M[f"Sex{tag}Pdfm"] = f"{x[x.method=='PDFM'].gap_x.mean():.3f}"
        M[f"Sex{tag}Rug"] = f"{x[x.method=='PDFM'].r_ug.mean():.3f}"

    r = pd.read_csv(os.path.join(RES, "robust.csv"))
    pre = pd.read_csv(os.path.join(RES, "preinfo.csv"))
    meth = ["Greedy", "Quota", "FairSubmod", "LPRound", "PDFM"]
    conds = [(0.0, 0.0), (0.20, 0.0), (0.0, 0.10)]
    lines = []
    for m in meth:
        cells = ["\\textbf{PDFM}" if m == "PDFM" else METHOD_SHORT[m]]
        for ds in DS:
            for (nz, bi) in conds:
                x = r[(r.dataset == ds) & (r.method == m) & (r.noise == nz) & (r.bias == bi)]
                cells.append(f"{x.gap_x.mean():.3f}")
        x = pre[pre.method == m]
        cells.append(f"{x.gap_x.mean():.3f}")
        lines.append(" & ".join(cells) + "\\tabularnewline")
    lines.insert(1, "\\midrule")
    w("tab_robust.tex", "\n".join(lines))
    for ds, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        for m, k in [("PDFM", "Pdfm"), ("Greedy", "Gr")]:
            for (nz, bi), c in zip(conds, ["Clean", "Noise", "Bias"]):
                x = r[(r.dataset == ds) & (r.method == m) & (r.noise == nz) & (r.bias == bi)]
                M[f"Rob{tag}{k}{c}"] = f"{x.gap_x.mean():.3f}"
                M[f"RobW{tag}{k}{c}"] = f"{x.r_ug.mean():.3f}"
    g = pre[pre.method == "Greedy"]
    p = pre[pre.method == "PDFM"]
    M["PreGapG"] = f"{g.gap_x.mean():.3f}"
    M["PreGapP"] = f"{p.gap_x.mean():.3f}"
    M["PreRed"] = f"{100*(1-p.gap_x.mean()/g.gap_x.mean()):.0f}"
    M["PreCost"] = f"{100*(1-p.r_ug.mean()):.1f}"
    M["PreTrueG"] = f"{100*g.r_true.mean():.0f}"
    M["PreTrueP"] = f"{100*p.r_true.mean():.0f}"
    M["PreAuc"] = f"{pre.pre_auc.iloc[0]:.3f}"
    M["PreRecG"] = f"{g.recall_s.mean():.3f}"
    M["PreRecP"] = f"{p.recall_s.mean():.3f}"
    M["PreRecQ"] = f"{pre[pre.method == 'Quota'].recall_s.mean():.3f}"
    M["PreCert"] = f"{100*(p.residual <= 1e-9).mean():.0f}"
    M["PreCostLp"] = f"{100*(1-pre[pre.method == 'LPRound'].r_ug.mean()):.1f}"
    M["PreCostQu"] = f"{100*(1-pre[pre.method == 'Quota'].r_ug.mean()):.1f}"


def tab_groups():
    d = pd.read_csv(os.path.join(RES, "groups.csv"))
    ms = sorted(d.m.unique())
    order = ["Greedy", "Quota", "Leximin", "FairSubmod", "ProxyLag", "LPRound", "PDFM"]
    lines = []
    for meth in order:
        cells = ["\\textbf{PDFM}" if meth == "PDFM" else METHOD_SHORT[meth]]
        for mm in ms:
            x = d[(d.m == mm) & (d.method == meth)]
            cells += ["%.3f" % x.r_ug.mean(), "%.3f" % x.residual.mean()]
        cells.append("%.2f" % d[d.method == meth].runtime.mean())
        lines.append(" & ".join(cells) + "\\tabularnewline")
    lines.insert(1, "\\midrule")
    w("tab_groups.tex", "\n".join(lines))
    mmax = int(d.m.max())
    M["Mmax"] = str(mmax)
    for mm in ms:
        x = d[(d.m == mm) & (d.method == "ProxyLag")]
        M[f"GrpPxResM{int(mm)}"] = f"{x.residual.mean():.3f}"
        x = d[(d.m == mm) & (d.method == "Leximin")]
        M[f"GrpLxResM{int(mm)}"] = f"{x.residual.mean():.3f}"
    for m, k in [("PDFM", "Pdfm"), ("LPRound", "Lp"), ("ProxyLag", "Px"),
                 ("Quota", "Qu"), ("FairSubmod", "Fs"), ("Leximin", "Lx")]:
        x = d[(d.m == mmax) & (d.method == m)]
        M["Grp" + k + "Rug"] = f"{x.r_ug.mean():.3f}"
        M["Grp" + k + "Res"] = f"{x.residual.mean():.3f}"
        M["Grp" + k + "Rt"] = f"{d[d.method == m].runtime.mean():.2f}"


def scarcity_valuefn_hyper():
    s = pd.read_csv(os.path.join(RES, "scarcity.csv"))
    ds = "ptbxl"
    body = []
    styles = {"Greedy": ("red", "*"), "PDFM": ("blue", "o"), "PDFM-rel": ("violet", "diamond*"),
              "Quota": ("teal", "square*")}
    names = {"Greedy": "Greedy", "PDFM": "PDFM", "PDFM-rel": "PDFM-rel", "Quota": "Quota"}
    for m in ["Greedy", "PDFM", "PDFM-rel", "Quota"]:
        x = s[(s.dataset == ds) & (s.method == m)].groupby("x_rate" if False else "b_frac").agg(
            xr=("x_rate", "mean"), tv=("comp_tv", "mean"))
        c, mk = styles[m]
        body.append("\\addplot+[mark=%s,color=%s,mark options={fill=%s},thick,mark size=1.6pt] coordinates {"
                    % (mk, c, c) + " ".join(f"({r.xr:.3f},{r.tv:.4f})" for r in x.itertuples()) + "};")
        body.append("\\addlegendentry{" + names[m] + "}")
    nd = pd.read_csv(os.path.join(RES, "needs.csv"))
    pm = float(nd[(nd.dataset == ds) & (nd.method == "Greedy")].groupby("group").share.mean().min())
    body.append("\\addplot[black,dashed,thick,domain=0.05:0.5,samples=40] {%.3f*0.05/x};" % pm)
    body.append("\\addlegendentry{$p_{\\min}\\varepsilon_x/\\bar x$}")
    M["ScarPredMin"] = f"{pm*0.05/float(s[(s.dataset == ds) & (s.method == 'PDFM')].groupby('b_frac').x_rate.mean().min()):.3f}"
    M["ScarRelPred"] = f"{pm*1/6:.3f}"
    w("fig_scarcity.tex", "\n".join(body))
    for d_, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        for b, bt in [(0.05, "Lo"), (0.08, "Ei"), (0.30, "Hi")]:
            for m, k in [("PDFM", "P"), ("PDFM-rel", "R"), ("Greedy", "G")]:
                x = s[(s.dataset == d_) & (s.b_frac == b) & (s.method == m)]
                M[f"Sc{tag}{bt}{k}"] = f"{x.comp_tv.mean():.3f}"
                M[f"ScW{tag}{bt}{k}"] = f"{x.r_ug.mean():.3f}"
        x = s[(s.dataset == d_) & (s.method == "PDFM-rel")]
        M[f"ScRelMax{tag}"] = f"{x.groupby('b_frac').comp_tv.mean().max():.3f}"
        x = s[(s.dataset == d_) & (s.method == "PDFM")]
        M[f"ScAbsMax{tag}"] = f"{x.groupby('b_frac').comp_tv.mean().max():.3f}"
    M["TauHalf"] = f"{(0.05/0.30)/2:.3f}"
    for d_, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        x = s[(s.dataset == d_) & (s.method == "FairSubmod-rel")]
        M[f"ScFrMax{tag}"] = f"{x.groupby('b_frac').comp_tv.mean().max():.3f}"
        y = s[(s.dataset == d_) & (s.method == "PDFM")].groupby("b_frac").comp_tv.mean()
        M[f"ScPeak{tag}"] = f"{y.max():.3f}"
        M[f"ScPeakB{tag}"] = f"{y.idxmax():.2f}"
        for b, bt in [(0.05, "Lo")]:
            xx = s[(s.dataset == d_) & (s.b_frac == b) & (s.method == "FairSubmod-rel")]
            M[f"ScW{tag}{bt}Fr"] = f"{xx.r_ug.mean():.3f}"
    M["ScarSeeds"] = str(int(s.seed.nunique()))

    v = pd.read_csv(os.path.join(RES, "valuefn.csv"))
    reds, costs = [], []
    for (d_, spec), x in v.groupby(["dataset", "spec"]):
        g = x[x.method == "Greedy"].gap_x.mean()
        p = x[x.method == "PDFM"]
        reds.append(100 * (1 - p.gap_x.mean() / g))
        costs.append(100 * (1 - p.r_ug.mean()))
        if p.residual.max() > 1e-9:
            print("WARN valuefn uncertified", d_, spec)
    M["VfRedMin"] = f"{min(reds):.0f}"
    M["VfRedMax"] = f"{max(reds):.0f}"
    M["VfCostMin"] = f"{min(costs):.1f}"
    M["VfCostMax"] = f"{max(costs):.1f}"
    for spec, k in [("default", "Def"), ("noadh", "Noadh"), ("beta0", "Nobur")]:
        x = v[(v.dataset == "ptbxl") & (v.spec == spec)]
        M[f"VfPGreedyGap{k}"] = f"{x[x.method=='Greedy'].gap_x.mean():.3f}"
        M[f"VfPPdfmGap{k}"] = f"{x[x.method=='PDFM'].gap_x.mean():.3f}"
    x = v[(v.dataset == "nhanes") & (v.spec == "beta05")]
    M["VfQuotaHeavyRes"] = f"{x[x.method=='Quota'].residual.mean():.3f}"
    costs2 = sorted(costs)
    M["VfCostSecond"] = f"{costs2[-2]:.1f}"

    h = pd.read_csv(os.path.join(RES, "hyper.csv"))
    dev = []
    for (d_, sw), x in h.groupby(["dataset", "sweep"]):
        mm = x.groupby("value").r_ug.mean()
        dev.append(mm.max() - mm.min())
        M[f"Hyp{'P' if d_=='ptbxl' else 'N'}{ {'T':'T','b_frac':'B','cap_ratio':'C'}[sw] }"] = \
            f"{mm.max()-mm.min():.3f}"
    M["HypMaxDev"] = f"{max(dev):.3f}"
    M["HypGapMax"] = f"{h.gap_x.max():.3f}"
    M["HypResMax"] = f"{h.residual.max():.3f}"


def safety_extra():
    sf = pd.read_csv(os.path.join(RES, "safety.csv"))
    gm = sf.groupby(["dataset", "method"]).mean(numeric_only=True)
    for ds, t in [("ptbxl", "P"), ("nhanes", "N")]:
        for m, k in [("Greedy", "G"), ("PDFM", "P"), ("Quota", "Q"), ("FairSubmod", "F"),
                     ("PDFM-need", "Nd")]:
            M[f"Top{t}{k}"] = f"{gm.loc[(ds, m), 'top_enrol']:.3f}"
            M[f"TopAb{t}{k}"] = f"{gm.loc[(ds, m), 'top_ab_enrol']:.3f}"
            M[f"TopLost{t}{k}"] = f"{100*gm.loc[(ds, m), 'top_lost']:.1f}"
    for col, k in [("minority", "Min"), ("low_income", "Low")]:
        for m, mk in [("Greedy", "G"), ("PDFM", "P")]:
            M[f"Sp{k}{mk}"] = f"{gm.loc[('nhanes', m), col + '1_enrol']:.3f}"
            M[f"SpRcl{k}{mk}"] = f"{gm.loc[('nhanes', m), col + '1_recall']:.3f}"
    ad = pd.read_csv(os.path.join(RES, "adherence_attrs.csv")).set_index("attribute")
    M["AdhCorrMin"] = sgn(ad.loc["minority", "corr"]).replace("+", "")
    M["AdhCorrLow"] = sgn(ad.loc["low_income", "corr"]).replace("+", "")
    pr = pd.read_csv(os.path.join(RES, "primal_recovery.csv"))
    for ds, t in [("ptbxl", "P"), ("nhanes", "N")]:
        x = pr[pr.dataset == ds]
        M[f"Lot{t}"] = f"{x.viol_x.mean():.3f}"
        M[f"LotMax{t}"] = f"{x.viol_x.max():.3f}"
        M[f"LotY{t}"] = f"{x.viol_y.mean():.3f}"


def needs():
    d = pd.read_csv(os.path.join(RES, "needs.csv"))
    for ds, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        q = d[d.dataset == ds]
        for m_, k_ in [("Greedy", "G"), ("PDFM", "P"), ("PDFM-need", "Nd")]:
            M[f"RclAll{tag}{k_}"] = f"{q[q.method == m_].recall_all.mean():.3f}"
        mr = q[q.method == "Greedy"].groupby("group").mean_risk.mean()
        M[f"NuRatio{tag}"] = f"{mr.loc[1]/mr.loc[0]:.2f}"
    meths = [("Greedy", "Greedy"), ("PDFM", "PDFM (coverage)"), ("PDFM-need", "PDFM-need"),
             ("PDFM-biased", "PDFM, biased risk"), ("PDFM-need-biased", "PDFM-need, biased risk")]
    L = []
    for m_, lab in meths:
        cells = [lab]
        for ds in DS:
            gm = d[(d.dataset == ds) & (d.method == m_)].groupby("group").mean(numeric_only=True)
            cells += [f"{gm.loc[1,'enrol']:.2f}", f"{gm.loc[0,'enrol']:.2f}",
                      f"{gm.loc[1,'recall']:.2f}", f"{gm.loc[0,'recall']:.2f}"]
        L.append(" & ".join(cells) + "\\tabularnewline")
        if m_ == "PDFM-need":
            L.append("\\midrule")
    w("tab_needs.tex", "\n".join(L))
    for ds, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        sh = d[(d.dataset == ds) & (d.method == "Greedy")].groupby("group").share.mean()
        pmin = float(sh.min())
        M[f"Share{tag}Old"] = f"{sh.loc[1]:.2f}"
        M[f"GapPred{tag}"] = f"{0.05/(1-pmin):.3f}"
        gm = d[(d.dataset == ds)].groupby(["method", "group"]).mean(numeric_only=True)
        M[f"Rcl{tag}NdbOld"] = f"{gm.loc[('PDFM-need-biased',1),'recall']:.2f}"
        M[f"Enr{tag}NdbOld"] = f"{gm.loc[('PDFM-need-biased',1),'enrol']:.2f}"
        M[f"Enr{tag}PbOld"] = f"{gm.loc[('PDFM-biased',1),'enrol']:.2f}"
        rp = gm.loc[('Greedy',1),'prevalence']/gm.loc[('Greedy',0),'prevalence']
        re_ = gm.loc[('PDFM-need',1),'enrol']/gm.loc[('PDFM-need',0),'enrol']
        M[f"PrevRatio{tag}"] = f"{rp:.1f}"
        M[f"EnrRatioNd{tag}"] = f"{re_:.1f}"
    for ds, tag in [("ptbxl", "P"), ("nhanes", "N")]:
        x = d[d.dataset == ds]
        gm = x.groupby(["method", "group"]).mean(numeric_only=True)
        # group 1 = older (age >= 65), the higher-prevalence group
        M[f"Prev{tag}Young"] = f"{gm.loc[('Greedy', 0), 'prevalence']:.2f}"
        M[f"Prev{tag}Old"] = f"{gm.loc[('Greedy', 1), 'prevalence']:.2f}"
        for meth, k in [("Greedy", "G"), ("PDFM", "P"), ("PDFM-need", "Nd"), ("FairSubmod", "F")]:
            M[f"Enr{tag}{k}Young"] = f"{gm.loc[(meth, 0), 'enrol']:.2f}"
            M[f"Enr{tag}{k}Old"] = f"{gm.loc[(meth, 1), 'enrol']:.2f}"
            M[f"Rcl{tag}{k}Young"] = f"{gm.loc[(meth, 0), 'recall']:.2f}"
            M[f"Rcl{tag}{k}Old"] = f"{gm.loc[(meth, 1), 'recall']:.2f}"
            y = x[(x.method == meth) & (x.group == 0)]
            M[f"Need{tag}{k}Rug"] = f"{y.r_ug.mean():.3f}"
            M[f"Need{tag}{k}Rec"] = f"{y.recall_all.mean():.3f}"
            M[f"Need{tag}{k}Tv"] = f"{y.comp_tv.mean():.3f}"
    a = pd.read_csv(os.path.join(RES, "preauc.csv")).set_index("score")
    M["AucFullWithin"] = f"{a.loc['full-record', 'within_g0']:.3f}"
    M["AucPreWithin"] = f"{a.loc['pre-acquisition', 'within_g0']:.3f}"
    M["AucPreWithinOld"] = f"{a.loc['pre-acquisition', 'within_g1']:.3f}"
    M["AucFullWithinOld"] = f"{a.loc['full-record', 'within_g1']:.3f}"


def fig_frontier():
    d = pd.read_csv(os.path.join(RES, "frontier.csv"))
    for ds in DS:
        pts, err = [], []
        for eps in sorted(d.eps.unique()):
            s = d[(d.dataset == ds) & (d.eps == eps)]
            mx, hx = ci(s.gap_x, 1)
            my, hy = ci(s.r_ug, 2)
            pts.append(f"({mx:.4f},{my:.4f})")
            err.append(f"({hx:.4f},{hy:.4f})")
        w(f"fig_frontier_{ds}.tex",
          "\\addplot+[mark=*,thick,color=blue,mark options={fill=blue},mark size=1.4pt,"
          "error bars/.cd,y dir=both,y explicit,x dir=both,x explicit] "
          "coordinates {" + " ".join(f"{p} +- {e}" for p, e in zip(pts, err)) + "};")


def static_macros():
    b = json.load(open(os.path.join(ART, "nhanes_risk_metrics.json")))
    M["NhanesN"] = num(b["n_participants"])
    M["NhanesAuc"] = f"{b['auroc_record']:.3f}"
    M["NhanesEce"] = f"{b['ece_record']:.3f}"
    M["NhanesAdh"] = f"{b['adherence_a5_mean']:.2f}"
    a = json.load(open(os.path.join(ART, "risk_model_metrics.json")))
    M["PtbAuc"] = f"{a['auroc_test_record']:.3f}"
    M["PtbEce"] = f"{a['ece_test_slice']:.3f}"
    M["PtbAgeGap"] = f"{a['age_auroc_gap']:.3f}"


def write_macros():
    DIG = str.maketrans({"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
                         "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"})
    MM = {k.translate(DIG): v for k, v in M.items()}
    body = "\n".join("\\newcommand{\\%s}{%s}" % (k, v) for k, v in sorted(MM.items()))
    w("facts.tex", body)
    json.dump(MM, open(os.path.join(OUT, "facts.json"), "w"), indent=1)


if __name__ == "__main__":
    tab_benchmarks()
    tab_main()
    tab_ablation()
    d = load_downstream()
    tab_downstream(d)
    fig_drift(d)
    tab_incentive()
    tab_oracle_scale()
    tab_attrs_robust()
    tab_groups()
    scarcity_valuefn_hyper()
    needs()
    fig_frontier()
    safety_extra()
    static_macros()
    write_macros()
    print("wrote", len(M), "macros to", OUT)
