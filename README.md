# Fair and strategy-robust acquisition of wearable health streams

Code and results for the paper. Everything reported in the paper is produced by
the scripts in `code/` from the data in `derived/`, and every table, figure and
quoted number is generated from the CSVs in `results/`.

```
code/            mechanism, baselines, benchmark builders, experiment driver
derived/         per-participant risk scores and measured wear traces (small, shipped)
results/         one CSV per study; every number in the paper comes from these
paper_tables/    the LaTeX fragments and number macros generated from results/
requirements.txt
```

## 1. Install

Python 3.10 or newer.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`wfdb` is needed only to rebuild the ECG benchmark from raw signals (Section 4);
the allocation experiments run without it.

## 2. Reproduce every number in the paper

Run from the package root. Each command writes its CSV into `results/`. Set
`OMP_NUM_THREADS=1` to reproduce the single-core timings.

```bash
python code/run_all.py main groups ablation attrs robust frontier hyper
python code/run_all.py scarcity valuefn preinfo needs safety
python code/primal_recovery.py
python code/run_all.py oracle scale incentive
python code/make_tex.py
```

`make_tex.py` rewrites `paper_tables/`. The shipped fragments are exactly what
the paper compiles, so comparing a fresh run against them is the fastest
end-to-end check; a clean rerun reproduces them up to solver tie-breaking.

The closed-loop study also needs the ECG slice features, which are too large to
ship; rebuild them first (Section 4). The study can run as one command or as four
independent parts that `make_tex.py` merges:

```bash
python code/run_all.py downstream:ptbxl:standard downstream:ptbxl:scarce \
                       downstream:nhanes:standard downstream:nhanes:scarce
```

Approximate single-core runtimes on a 2.3 GHz laptop CPU: `main` 1 minute,
`groups` 2, `ablation` 5, `attrs` and `robust` 3, `frontier` and `hyper` 2,
`scarcity`, `valuefn`, `preinfo`, `needs` and `safety` 5 together, `primal_recovery.py` 1, `oracle` 8, `scale` 17 (it goes to
n = 100,000), `incentive` 17, and each closed-loop part 10 (WEAR-NHANES) to 30
(PTB-XL) minutes. The parts are independent and can run in parallel.

### Which study produces which table or figure

| Paper item | Study | CSV |
|---|---|---|
| Table 2, allocation quality (RQ1) | `main` | `results/main.csv`, `results/main_tests.csv` |
| Table 3, per-group enrolment and recall, coverage against need (RQ1) | `needs` | `results/needs.csv` |
| Table 4, ablation (RQ2) | `ablation` | `results/ablation.csv` |
| Table 5 and Figure 1, closed loop (RQ3) | `downstream` | `results/downstream.csv` |
| Table 6, manipulation audit (RQ4) | `incentive` | `results/incentive.csv` |
| Table 7, distance to the branch-and-bound optimum (RQ5) | `oracle` | `results/oracle.csv` |
| Table 8, noisy, biased and pre-acquisition information (RQ6) | `robust`, `preinfo` | `results/robust.csv`, `results/preinfo.csv`, `results/preauc.csv` |
| Figure 2, frontier and scarcity (RQ6) | `frontier`, `scarcity` | `results/frontier.csv`, `results/scarcity.csv` |
| Benchmark statistics quoted in Section 6 | benchmark builders | `derived/*_metrics.json` |
| Scaling, attribute and group-count results quoted in the text (RQ5, RQ6) | `scale`, `attrs`, `groups` | `results/scale.csv`, `results/attrs.csv`, `results/groups.csv` |
| Value-function and hyper-parameter results quoted in the text (RQ6) | `valuefn`, `hyper` | `results/valuefn.csv`, `results/hyper.csv` |
| Lottery bound of Theorem 1 measured on the main instances (Section 5) | `primal_recovery.py` | `results/primal_recovery.csv` |
| Top-risk-decile safety, spill-over to unconstrained groups, adherence by attribute (Ethical Considerations) | `safety` | `results/safety.csv`, `results/adherence_attrs.csv` |

## 3. Code map

| File | Contents |
|---|---|
| `code/alloc_core.py` | Instance and budget definitions (absolute and rate-relative tolerances), the parity-adjusted greedy step, the certified repair, the monotone polish, the mechanism itself, all nine baselines, the LP reference and the exact branch-and-bound reference (exact and rounded tolerances), and the metrics, including exact and rounded parity residuals and corpus composition drift |
| `code/datasets.py` | Loads a benchmark into allocation instances; defines the sensitive-attribute partitions, the score-corruption options, and the pre-acquisition information model |
| `code/run_all.py` | One function per study; writes one CSV per study |
| `code/make_tex.py` | Turns those CSVs into the LaTeX fragments and the macros holding every number quoted in the prose |
| `code/primal_recovery.py` | Re-runs the mechanism's dual loop, records every raw iterate's parity residual, and checks the lottery bound of Theorem 1 |

The mechanism is `alloc_pdfm` in `code/alloc_core.py`; the rate-relative variant
is the same function with `make_budget(..., rel_x=tau)`, and the need-proportional
variant uses `make_budget(..., need=True)`. The closed-loop policies with the
suffixes `-frozen` and `-rand` use the seed model and a scorer retrained on a
random corpus of equal size, respectively. Baselines are the other
`alloc_*` functions in the same file, all behind one interface, so swapping one
in is a one-line change in `METHODS` in `code/run_all.py`.

## 4. Rebuilding the benchmarks from the original public data

Both source datasets are public and free; neither requires credentialed access.
The steps below regenerate everything in `derived/` from scratch.

### ECG benchmark

Source: the PTB-XL 12-lead ECG dataset, version 1.0.3, distributed by PhysioNet
at `https://physionet.org/content/ptb-xl/1.0.3/`. Roughly 2 GB for the 100 Hz
records, released under the Open Data Commons Attribution licence.

```bash
python code/download_ptbxl.py --dest data/ptbxl
python code/extract_features.py --data-dir data/ptbxl \
       --output derived/features_ptbxl_100hz_2s.parquet
python code/train_risk_model.py
```

The first command mirrors `records100/` plus the metadata CSVs. The second slices
each 10-second recording into five 2-second segments and computes 14 waveform
descriptors per lead. The third trains the risk model on folds 1 to 8 and writes
`derived/risk_predictions.parquet` and `derived/risk_model_metrics.json`.

### Wearable accelerometer benchmark

Source: the National Health and Nutrition Examination Survey, Physical Activity
Monitor component, cycles 2011-2012 and 2013-2014, distributed by the US National
Center for Health Statistics at `https://wwwn.cdc.gov/nchs/nhanes/`. The day-level
summary files and the demographic and questionnaire files together are about
60 MB and are public-use files that need no application.

```bash
python code/download_nhanes.py
python code/build_nhanes_benchmark.py
```

The download step fetches the `PAXDAY`, `PAXHD`, `DEMO`, `PFQ`, `MCQ`, `BMX`,
`DIQ`, `BPQ` and `SMQ` files for both cycles from the survey's public data-file
endpoint into `data/nhanes/`. The build step keeps adults aged 20 and over with at
least five valid wear-days, derives the day-level activity features, fits the risk
model by ten-fold cross-fitting so no participant contributes to their own score,
and extracts each participant's measured adherence and non-wear burden from their
own wear log. It writes `derived/nhanes_predictions.parquet`,
`derived/nhanes_days.parquet` and `derived/nhanes_risk_metrics.json`.

The pre-acquisition information used by the `preinfo` study is computed on the fly
from these files: demographics and the first valid wear-day only, with ten-fold
cross-fitting.

## 5. Determinism and hardware

Every allocation method is deterministic given its inputs, apart from LP
rounding, which takes an explicit seed; the manipulation audit reruns it with the
same seed (common random numbers). Instance sampling, the audit sample, the
closed-loop splits and the closed-loop candidate draws all use seeded generators,
so a rerun on the same machine reproduces the CSVs exactly. Small differences
across platforms can appear in the LP and branch-and-bound references, which
depend on the solver build, and in the gradient-boosting risk models.

All timings in the paper were measured on one core of a 2.3 GHz laptop CPU with
no GPU. Peak allocator memory stays under 100 MB for every study except the LP
reference, which is the point of the scaling comparison.

## 6. Data licences and use

The two source datasets are redistributed here only as derived per-participant
risk scores and wear-time summaries. Both originals are public and de-identified,
and are subject to their own licences; consult the source pages above before
redistributing raw signals. The `derived/` tables keep each dataset's public
record identifier so that results can be traced back to the source release, and
contain no direct identifiers.

## 7. Reproducibility checklist

| Item | Where |
|---|---|
| Code for every method, baseline and study | `code/` (Section 3) |
| Exact commands for every table, figure and quoted number | Section 2 |
| Paper tables and number macros as compiled | `paper_tables/` |
| Raw result logs behind every table | `results/` |
| Derived benchmark tables | `derived/` |
| Instructions to rebuild the benchmarks from the public sources | Section 4 |
| Dependencies with minimum versions | `requirements.txt` |
| Random seeds | fixed in `code/run_all.py`; see Section 5 |
| Hyper-parameters | fixed in `code/run_all.py` and `code/alloc_core.py`; listed in the paper's protocol paragraph |
| Number of runs and how intervals are computed | each study function in `code/run_all.py`; `code/make_tex.py` |
| Hardware and runtimes | Sections 2 and 5 |
| Data licences | Section 6 |
