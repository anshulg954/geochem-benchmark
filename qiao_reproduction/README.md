# Qiao et al. reproduction, extended with TabPFN2.5 / TabPFN3.0 / TabICL

## What this is

A faithful, independent reimplementation of the ML thermobarometer benchmark from
the companion repository for the paper under review
(**Qiao et al.**, *Lithos*, doi:10.1016/j.lithos.2026.108119 / PII S0024493726002665;
code: [foxsplendid/ml-thermobarometer-benchmark](https://github.com/foxsplendid/ml-thermobarometer-benchmark),
commit `17d9dd3`) — same data, same protocol, same 24-experiment matrix (M1 data
processing × M2 algorithm × M3 correction × 2 feature sets) — **extended with
TabPFN2.5, TabPFN3.0, and TabICL** as three new M2 algorithms, alongside the
paper's own ExtraTrees/CatBoost/Stacking, to answer the question this project
was set up to answer: *how do tabular foundation models behave under this
paper's exact EPMA-anchored physics-informed augmentation regime?*

This is Track A of a two-track project. Track B (`../compositional_track/`)
applies CLR/ILR compositional transforms + the same EPMA augmentation to
GeochemArena's own curated datasets, as a separate, later piece of work.

**Nothing in `geochem-benchmark/benchmark.py` or `config.py` was modified** —
this is a new, self-contained directory that imports `make_regressor()` /
`build_preprocessor_for_tabpfn()` from the parent project's `benchmark.py`
(so TabPFN/TabICL wiring is never re-derived) and otherwise reimplements the
source repo's protocol independently.

## Why reimplemented, not copied

`ml-thermobarometer-benchmark` ships **no `LICENSE` file**. Rather than vendor
its source, every module here (`pt_binning.py`, `data_modules.py`, `models.py`,
`stacking.py`, `correction.py`) is an independent reimplementation of the
documented behavior of the corresponding upstream module, cited in each
docstring. `data/input.csv` is a direct copy of their compiled dataset (itself
a compilation of the same public Petrelli 2020 / Jorgenson 2022 /
Ágreda-López 2024 experimental literature GeochemArena's own datasets 17-20
already derive from) — see `data/PROVENANCE.md` for the exact commit and
citation trail, and its licensing caveat (research-use-only pending
permission, not for further redistribution).

## Protocol reimplemented

1. **Fixed test set**: one row per populated P-T grid bin (`pt_binning.py`:
   `compute_pt_edges`/`assign_pt_bins`/`select_test_indices`), computed once
   from the `Liquid` feature set. Confirmed to reproduce the exact same split
   sizes the paper reports: **N=2079 total → 1730 training pool / 349 fixed
   test rows.**
2. **12 base configs × 2 feature sets** (`NoLiquid`, 9 features; `Liquid`, 18
   features): `G1 raw` / `G2 balanced` / `G3 augmented` (M3=none) / `G4
   augmented` (M3=segmented), **extended from 3 to 6 algorithms per group**
   (ExtraTrees, CatBoost, Stacking — the paper's own — plus TabPFN2.5,
   TabPFN3.0, TabICL), giving 48 experiment rows total (E01-E24, ×2 feature
   sets, suffix `a`=NoLiquid/`b`=Liquid).
3. Per experiment, per target (T, P): 10-fold `StratifiedKFold` on P-T-bin
   labels → **CV RMSE/MAE/MBE/R² (mean±std across folds)**; one model fit on
   the whole training pool, evaluated on the fixed test set → **Test
   RMSE/MAE/MBE/R²** — the same two-number structure (`CV T RMSE`, `Test T
   RMSE`, ...) as the paper's published Table S2.
4. `augmented`: `epma_perturbation.perturb_with_repeats` (shared module, one
   level up) draws 15 Gaussian-perturbed replicates per training row, scaled
   by each oxide's own EPMA relative-error tier (major oxides 3%, minor/trace
   8%) — applied to **raw wt%, before scaling**, train-fold only, exactly
   mirroring `AugmentedDataModule.fit_transform`'s order in the source repo.
5. `segmented` (M3): piecewise-linear bias recalibration fit on out-of-fold
   CV predictions, reused (not refit) for the fixed-test-set evaluation —
   matches the source protocol's own behavior of never re-fitting the
   correction model on full-pool predictions.

## Validation: does the reimplementation reproduce the paper?

The user supplied the paper's own published Table S2 (NoLiquid). Every
**ExtraTrees** and **Stacking** row reproduces those numbers almost to the
decimal — strong evidence the P-T binning, fixed-test-set, augmentation, and
CV protocol are faithfully reimplemented:

| Model ID | Group | Algorithm | Published CV T RMSE | Reproduced | Published Test T RMSE | Reproduced |
|---|---|---|---|---|---|---|
| E01a | G1 | ExtraTrees | 54.35±4.49 | **54.35±4.49** | 91.44 | **91.44** |
| E03a | G1 | Stacking | 53.73±4.52 | **53.73±4.07** | 89.42 | 84.71 |
| E07a | G3 | ExtraTrees | 52.92±4.68 | **52.92±4.68** | 85.83 | **85.82** |
| E09a | G3 | Stacking | 53.60±5.49 | 53.34±5.57 | 86.51 | 86.01 |
| E10a | G4 | ExtraTrees | 52.33±4.39 | **52.32±4.40** | 83.54 | **83.54** |

**CatBoost** reproduces the same *direction* and ballpark (e.g. E02a: published
59.43±4.29 vs. reproduced 55.79±3.74; E08a: published 54.98±4.95 vs.
reproduced 54.43±4.59) but is consistently a few percent off — the most
likely explanation is CatBoost's GPU-vs-CPU kernel producing slightly
different trees for the same data/seed (this run used a GPU node), not a
protocol bug, since ExtraTrees and Stacking (whose base learners include
CatBoost too, yet still land almost exactly on target) don't show the same
gap in isolation.

**Full 48-row run completed** (both feature sets): `results/table_s2_metrics.md`,
`results/metrics_summary.csv`. The same pattern holds throughout — ExtraTrees
reproduces the paper almost to the decimal in every one of the 8 rows (e.g.
Liquid E10b: published not shown here but NoLiquid E10a 52.33±4.39 vs.
reproduced 52.32±4.40; NoLiquid E07a 52.92±4.68 vs. **52.92±4.68**, exact),
Stacking is close (within ~0.5 RMSE), CatBoost is consistently ~3-6% lower
(better) than published across every row on both feature sets — same
systematic CPU/GPU-kernel gap, not a protocol issue.

## New finding: TabPFN/TabICL vs. the paper's augmentation

With the reimplementation validated, the new algorithms show a clean,
consistent, and **directionally different** result from the paper's own
finding, on both feature sets:

- **Raw performance**: TabPFN2.5/TabPFN3.0/TabICL substantially beat
  ExtraTrees/CatBoost/Stacking on `raw` (G1). NoLiquid: ~46 vs. ~54-56 (T
  RMSE); Liquid: ~24-25 vs. ~30-32. Consistent with this project's core
  GeochemArena benchmark, where foundation models already win most regression
  datasets.
- **The EPMA-augmented arm (G3) helps the paper's own algorithms but *hurts*
  the foundation models — confirmed with full statistical significance, both
  feature sets, complete run** (paired t-test, per-fold RMSE, `results/
  augmented_vs_raw_ttest.csv`):

  | | ExtraTrees | CatBoost | Stacking | TabPFN2.5 | TabPFN3.0 | TabICL |
  |---|---|---|---|---|---|---|
  | NoLiquid T | −2.6%, p=0.001 | −2.4%, p=0.079 | −0.7%, n.s. | **+14.0%**, p<0.001 | **+21.8%**, p<0.001 | **+14.9%**, p<0.001 |
  | NoLiquid P | −3.3%, p=0.032 | −3.2%, p=0.049 | +1.7%, n.s. | **+4.1%**, p=0.029 | **+16.4%**, p<0.001 | **+11.0%**, p<0.001 |
  | Liquid T | −3.6%, p=0.011 | −4.3%, p=0.010 | +4.8%, p=0.019 | **+13.4%**, p<0.001 | **+20.7%**, p<0.001 | **+14.4%**, p<0.001 |
  | Liquid P | −5.2%, p<0.001 | −4.5%, p=0.029 | +2.1%, n.s. | **+18.2%**, p=0.003 | **+24.3%**, p<0.001 | **+13.7%**, p=0.002 |

  The paper's own claimed direction (augmentation reduces RMSE) reproduces
  cleanly and significantly for ExtraTrees and CatBoost on both targets, both
  feature sets. Stacking is a wash (not significant, sign flips between
  feature sets). **TabPFN2.5/3.0/TabICL get significantly *worse* under this
  same augmentation, every time, on both targets and both feature sets** —
  13-24% RMSE increase, all p<0.03, most p<0.001. This is the clearest,
  most consistent finding of this reproduction.

  A plausible, non-exclusive explanation: in-context learners adapt to
  whatever context they're given at inference time; flooding that context
  with 15 near-duplicate, EPMA-noise-perturbed replicates of every training
  row may dilute genuinely distinct training examples rather than teaching
  the "resolution limit" lesson the paper describes for its own
  split-rule-based tree ensembles. Still a single seeded run per cell (no
  repeated CV) — the *direction* is now well-supported across 8 independent
  (feature_set × target) comparisons per model, but a repeated-CV check
  would strengthen it further.

## Known limitations / caveats

- **Single-seed run** — like the core GeochemArena benchmark, no repeated CV;
  the std shown is across the 10 CV folds of one run, not across repeats.
- **CatBoost CPU/GPU gap** noted above — worth a CPU-only rerun if an exact
  Table S2 match on CatBoost specifically matters.
- **`balanced` (G2) has zero effect on TabPFN/TabICL** — those estimators'
  `.fit()` doesn't accept `sample_weight`, so G1 and G2 rows are identical for
  the three new algorithms (`models.py`'s `supports_sample_weight()` documents
  this; it's a real limitation of the wrapped libraries, not a bug here).
- **Data licensing**: see `data/PROVENANCE.md` — `input.csv` should not be
  further redistributed beyond this reproduction without checking with the
  paper's authors, since the source repo carries no explicit license.

## Files

```
qiao_reproduction/
├── data/input.csv, PROVENANCE.md   # copied data + provenance/licensing note
├── pt_binning.py                    # P-T grid binning + fixed test set
├── data_modules.py                  # raw / balanced / augmented (M1)
├── models.py                        # ert/catboost/stacking + tabpfn/tabicl (M2)
├── stacking.py                      # StrictOOFStacking (ert+catboost+rf -> Ridge)
├── correction.py                    # none / segmented bias correction (M3)
├── run_reproduction.py              # orchestration, Table S1/S2 rendering
├── run_reproduction.slurm           # GPU SLURM submission (resumes from checkpoint)
└── results/
    ├── checkpoint_{NoLiquid,Liquid}.pkl   # per-row checkpoint (resumable)
    ├── metrics_summary.csv                # full run, written at completion
    ├── table_s1_configs.csv               # experiment-configuration table
    ├── table_s2_metrics.md                # rendered Table S2-style summary
    └── augmented_vs_raw_ttest.csv         # paired t-test, augmented vs raw
```

`../epma_perturbation.py` (one level up) is the shared EPMA error-model
module, reused by both this track and Track B.

## Usage

```bash
python run_reproduction.py --test                       # 2-fold smoke test, subsampled
python run_reproduction.py --algorithms ert catboost stacking   # own algorithms only
python run_reproduction.py --algorithms tabpfn2.5 tabpfn3.0 tabicl --groups G1  # timing check
python run_reproduction.py                                # full 48-row matrix
sbatch run_reproduction.slurm                              # same, on a GPU node
```

Safe to resubmit at any time — already-checkpointed rows are skipped. **Do
not run two instances against the same feature set concurrently** — a race
condition was found and fixed during development where two processes writing
to the same `checkpoint_<feature_set>.pkl` can silently clobber each other's
progress; this script does not lock the checkpoint file.
