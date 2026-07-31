# Compositional track: CLR/ILR × EPMA physics-informed augmentation

## What this is

Track B of a two-track project (Track A: `../qiao_reproduction/`). Applies
**CLR/ILR compositional log-ratio transforms** and the same **EPMA-anchored
physics-informed augmentation** used in Qiao et al.'s "Augmented" arm to
GeochemArena's own curated datasets, evaluated across the **full existing
model zoo** (LinReg/LogReg, KNN, RandomForest, SVM/SVR, MLP, XGBoost,
LightGBM, CatBoost, TabPFN2.5, TabPFN3.0, TabICL).

**`benchmark.py`/`config.py` were not modified** — this is a new,
self-contained directory that imports dataset-resolution helpers
(`resolve_target_column`, `resolve_group_column`, `resolve_excluded_columns`,
`detect_task_type_from_filename`) and model factories (`make_regressor`,
`make_classifier`, `available_*_models`, `rmse_safe`, `roc_auc_safe`,
`predict_proba_safe`) from the parent project's `benchmark.py`, and never
writes to `results/benchmark_outputs_combined/` (the core track's own
output).

## Ordering, and why

Per explicit correction during design: **perturb raw wt% oxides first, THEN
apply the CLR/ILR transform** — never the reverse. The EPMA error model is
defined in raw-wt%-error terms (e.g. "SiO2 has ~3% relative analytical
error"); applying it to already-log-ratio-transformed coordinates would be
the wrong error model in the wrong space. `benchmark_compositional.py`'s
per-fold loop enforces this order structurally: augmentation happens on the
oxide sub-block in raw units, and only the (possibly augmented) result is
handed to `CompositionalTransformer`.

## Dataset scope: auto-detected, not hand-curated

Every one of the 20 core GeochemArena datasets is a *candidate*. Each
dataset's feature columns are matched against the EPMA oxide table
(`epma_perturbation.recognized_oxide_mask` — case-insensitive, strips
`.cpx`/`.liq`/`_Cpx`/`_Liq` phase suffixes, `(WT%)`-style annotations, and a
trailing `*` for "total Fe as FeO" notation). A dataset is **included** only
if at least `MIN_OXIDE_COLS = 5` columns are recognized oxides; otherwise
CLR/ILR closure isn't a meaningful operation on it, and it's skipped with a
printed reason. This expanded the originally-planned scope (the 8
thermobarometry sets, 13-20) to **12 of 20 datasets**:

| # | Dataset | Task | Oxide cols | Status |
|---|---|---|---|---|
| 1 | TE_Data | classification | 0/12 | skipped — trace elements (ppm), no oxides |
| 2 | Labelled_dataset_MajorI | classification | 9/9 | **included** |
| 3 | Labelled_dataset_Trace | classification | 0/30 | skipped — trace elements (ppm) |
| 4 | zircon_trace | classification | 0/31 | skipped — elemental (not oxide) names |
| 5 | water_prediction | regression | 8/22 | **included** (partial — see below) |
| 6 | Volcano_Rock | classification | 2/13 | skipped — only TiO2, P2O5 present (<5) |
| 7-10 | Zircon age × 4 | regression | 0/17-18 | skipped — REE + derived ratios (Th/U, Eu/Eu*, ...), no oxides |
| 11 | Lubbers23 | classification | 10/31 | **included** (partial) |
| 12 | AutomaticRock | classification | 10/10 | **included** |
| 13-20 | Jorgenson / Petrelli-Ágreda-López | regression | 9-12/9-12 | **included** (full) |

**Partial-composition handling** (datasets 5, 11): where oxides coexist with
trace elements in ppm (a different analytical method with no matching EPMA
error entry), only the recognized-oxide sub-block is closed / CLR-or-ILR
transformed / perturbed; the trace-element columns are mean-imputed and
concatenated back **untransformed and unperturbed**. E.g. dataset 11
(Lubbers23): oxide sub-composition = `[SiO2, TiO2, Al2O3, FeOT, MnO, MgO,
CaO, Na2O, K2O, P2O5]` (10 cols); passthrough = 21 raw isotope-count columns
(`Si, 45Sc, 47Ti, ..., Cl`).

## Per-dataset missingness (why imputation-before-closure matters)

Several included datasets have real not-analyzed-in-every-study gaps, not
true zeros:

| Dataset | Worst missing column(s) |
|---|---|
| 17/18 (Pressure/Temp_Liq) | H2O 65.8%, Cr2O3 56.8%, P2O5 53.7%, MnO 13.4%, K2O 5.7% |
| 19/20 (Pressure/Temp_Cpx) | K2O 69.4%, Cr2O3 44.4%, MnO 14.3%, TiO2 2.1% |
| 2 (Labelled_dataset_MajorI) | Cr2O3 19.3%, MnO 3.1%, TiO2 1.1% |
| 13-16 (Jorgenson), 11, 12 | 0% — fully populated |

## Bugs found and fixed during development

1. **NaN-before-closure corruption (critical).** An early version applied
   `close()`/CLR/ILR directly to the raw feature matrix. Any single NaN oxide
   (e.g. one of dataset 19's 69%-missing K2O values) makes the whole row's
   sum `NaN`, which propagates through `log()` and corrupts **every**
   log-ratio coordinate for that row — not just the missing one. This showed
   up as CLR/ILR scoring catastrophically worse than raw on dataset 19 (LinReg
   RMSE score −0.83 vs. raw's −0.50). **Fix**: mean-impute (fit on the train
   fold) *before* augmentation/closure, applied uniformly to all three
   `feature_transform` arms — after the fix, CLR/ILR scores landed in the
   same ballpark as raw (LinReg: −0.48 CLR vs. −0.50 raw — CLR slightly
   *better*, as expected for a linear model on log-ratio coordinates).
2. **Column-name matching too strict.** `epma_perturbation`'s oxide-name
   lookup only handled Qiao et al.'s `.cpx`/`.liq`-suffixed names, so
   AutomaticRock's `SIO2(WT%)`-style columns and water_prediction's `FeO*`
   raised `ValueError: Missing EPMA error mapping`. **Fix**: normalize by
   stripping phase suffixes, `(...)` annotations, and a trailing `*`, then
   match case-insensitively — covers every column-naming convention seen
   across all 20 datasets without a per-dataset alias table.

## CLR/ILR implementation (`clr_ilr.py`)

- `ClosureZeroReplacer`: closes each row's oxide subset to sum 100;
  non-positive entries replaced with `0.65 × detection_limit` (Martín-Fernández
  et al. 2003 multiplicative replacement), where `detection_limit` is the
  smallest positive value observed **in that column, in the training fold
  only** (fit on train, applied to test — no leakage).
- `clr(X)`: `log(x_i) − row-mean(log(x))`.
- `ilr(X)`: `clr(X) @ V`, `V` a fixed Helmert-style orthonormal basis
  (Egozcue et al. 2003) for the `D−1` balances — verified numerically that
  `ilr(X) @ V.T` recovers `clr(X)` exactly (round-trip test, max abs error
  ~1e-16).
- `raw` arm is a true no-op (returns input untouched) — closure is a cost
  paid only by the arms that need strictly-positive closed input, so `raw`
  stays byte-identical to what the core `benchmark.py` track already
  evaluates.

## 6-variant ablation, per included dataset

`feature_transform ∈ {raw, clr, ilr} × data_module ∈ {none, augmented}`,
full model zoo, both split types where a group key exists (random `KFold`/
`StratifiedKFold` + grouped `GroupKFold`/`StratifiedGroupKFold`, mirroring
the core track's own random-vs-grouped leakage-gap design), 5 folds.
Checkpointed per `(dataset, feature_transform, data_module, model)` to
`results/benchmark_outputs_compositional/raw_combined_results.csv` — a killed
job resumes without recomputing finished cells.

## Known limitations / caveats

- **Compute cost is dominated by a few slow cells**, not dataset count:
  CatBoost and TabPFN2.5's *augmented* arm on datasets with many rows
  (AutomaticRock: 67,126 rows → ~1M-row augmented pool) take minutes per
  variant even on GPU (observed: CatBoost ~17 min, TabPFN2.5 ~21 min on
  Lubbers23's smaller 1,718-row augmented pool alone) — full-matrix runtime
  is realistically hours, not minutes.
- **AutomaticRock's target is a deterministic formula** of 3 of its own
  features (TAS `Rock_name` from SiO2/Na2O/K2O) — kept per the core track's
  own `BENCHMARK_STATUS` caution, as a sanity-check reference, not a genuine
  model comparison.
- **Datasets 5 and 11's trace-element passthrough columns get no
  augmentation** — there's no EPMA error model for LA-ICP-MS trace-element
  ppm data, so those columns are simply repeated unperturbed across
  synthetic replicates; only the oxide sub-block is actually perturbed.
- Same single-run-per-cell caveat as the rest of GeochemArena — no repeated
  CV yet.

## Files

```
compositional_track/
├── clr_ilr.py                          # ClosureZeroReplacer, clr, ilr, CompositionalTransformer
├── benchmark_compositional.py          # orchestration: dataset scan, 6-variant loop, checkpointing
├── run_eval_compositional.slurm        # GPU SLURM submission (resumes from checkpoint)
└── results/benchmark_outputs_compositional/
    └── raw_combined_results.csv        # ds, task, method, feature_transform, data_module,
                                         #   split_type, split_number, rmse/roc, score
```

`../epma_perturbation.py` (one level up) is the shared EPMA error-model
module, reused from Track A.

## Usage

```bash
python benchmark_compositional.py --datasets 19_Pressure_Cpx_regression --models LinReg RandomForest  # smoke test
python benchmark_compositional.py                          # full 12-dataset matrix, full model zoo
sbatch run_eval_compositional.slurm                          # same, on a GPU node
```

Safe to resubmit — already-checkpointed `(dataset, feature_transform,
data_module, model)` combinations are skipped. Runs as a single sequential
process; do not run two instances concurrently against the same
`raw_combined_results.csv` (same class of checkpoint-race risk as Track A —
see its README).
