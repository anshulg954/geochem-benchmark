# GeochemArena — A Rigorous Tabular ML Benchmark for Geochemistry

A benchmarking pipeline that evaluates classical ML, gradient-boosted trees, and tabular foundation models (TabPFN 2.5 / 3.0, TabICL) across curated geochemistry datasets, under an evaluation protocol designed around how geochemical data actually behaves: compositional, 
grouped by experiment/sample/study, and frequently mis-served by a plain random train/test
split. It is the seed implementation of **GeochemArena** — a TabArena-style [[1]](#ref-1),
living benchmark for the field, built on the audit and design work in
[`geochem-benchmark-datasets/FIXES.md`](geochem-benchmark-datasets/FIXES.md) and
[`geochem-benchmark-datasets/Geochemreport.md`](geochem-benchmark-datasets/Geochemreport.md).

> **TL;DR.** Geochemistry's published ML benchmarks are dominated by tree ensembles and SVMs
> evaluated with plain random k-fold CV, on data that is almost never IID — the same
> experiment, deposit, eruption, or reference study contributes many correlated rows.
> Random splits leak those correlations across train/test and inflate reported accuracy.
> This pipeline curates 20 compositional datasets to remove that leakage, runs both a
> random-CV and a group-aware CV pass side by side so the leakage gap is a *measured
> quantity* rather than an assumption, and keeps a separate spectral track for the Raman
> datasets that don't belong in a tabular comparison at all.

---

## Table of Contents

1. [Motivation: why geochemistry needs its own benchmark](#motivation)
2. [Datasets](#datasets)
3. [Why grouped cross-validation](#why-grouped-cv)
4. [Evaluation protocol](#evaluation-protocol)
5. [Pipeline architecture](#pipeline-architecture)
6. [Models](#models)
7. [Repository layout](#repository-layout)
8. [Configuration](#configuration)
9. [Usage](#usage)
10. [Outputs](#outputs)
11. [Results](#results)
12. [Limitations](#limitations)
13. [Roadmap / future contributions](#roadmap)
14. [References](#references)

---

<a id="motivation"></a>
## 1. Motivation: why geochemistry needs its own benchmark

Tabular ML benchmarking has matured fast in the general ML literature — Grinsztajn et al.
(2022) [[2]](#ref-2) showed tree ensembles remain state-of-the-art on medium-sized tabular
data; TabPFN v2 (Hollmann et al., *Nature* 2025) [[3]](#ref-3) showed a pretrained transformer
can beat tuned baselines on small tabular data in seconds; TabArena (Erickson et al., NeurIPS
2025) [[1]](#ref-1) turned this into a living, 51-dataset, Elo-ranked benchmark with fixed
splits and a strict curation funnel; BeyondArena [[4]](#ref-4) extended that funnel to
non-IID (temporal/grouped) data.

Geochemistry's own ML literature — clinopyroxene thermobarometry [[5]](#ref-5), tectonic
discrimination from basalt chemistry [[6]](#ref-6)[[7]](#ref-7), MORB water-content regression
[[8]](#ref-8), pyrite deposit-type classification [[9]](#ref-9), tephra provenance [[10]](#ref-10),
zircon classification [[11]](#ref-11), volcanic-rock nomenclature [[12]](#ref-12) — is
methodologically almost twenty years behind this: tree ensembles and SVMs dominate, TabPFN is
essentially unused, and evaluation is overwhelmingly plain random k-fold CV on data that is
**not IID**. TabArena's own curation numbers make the scale of the problem explicit: of their
candidate pool, only 51 of 119 datasets survived the "is a random split even appropriate"
test [[1]](#ref-1). Geochemistry's datasets are, if anything, *more* prone to this failure —
every dataset audited for this project (see [Datasets](#datasets) below) had at least one
group-structure or leakage issue that a random split would silently exploit.

GeochemArena adapts TabArena/BeyondArena's living-benchmark machinery — fixed repeated
splits, a diverse tuned+foundation model zoo, an aggregate leaderboard — and adds what
general tabular benchmarks don't need: mandatory grouped/spatial splitting, a
measurement-vs-interpretation target-validity check, and (on the near-term roadmap) a
compositional-data preprocessing layer. See
[`Geochemreport.md`](geochem-benchmark-datasets/Geochemreport.md) for the full audit this
implementation is built from.

---

<a id="datasets"></a>
## 2. Datasets

### 2.1 Core compositional benchmark (20 datasets)

Sourced from published geochemistry ML studies and public compilations. Each dataset was
independently audited against TabArena's curation criteria [[1]](#ref-1) — uniqueness, IID
validity, genuine (non-deterministic) predictive task, adequate size, no leakage — plus two
geochemistry-specific additions: **compositional integrity** and **no ID/bookkeeping
columns**. Full per-dataset findings are in
[`Geochemreport.md`](geochem-benchmark-datasets/Geochemreport.md) Part 3.

| # | Dataset | Task | Source | Domain |
|---|---|---|---|---|
| 1 | TE_Data | Classification (pyrite origin) | Kang et al. 2024, *GCA* [[9]](#ref-9) | Ore deposits |
| 2 | Labelled_dataset_MajorI | Classification (metasomatism) | Qin et al. 2022, *JGR:SE* [[13]](#ref-13) | Mantle petrology |
| 3 | Labelled_dataset_Trace | Classification (metasomatism) | Qin et al. 2022, *JGR:SE* [[13]](#ref-13) | Mantle petrology |
| 4 | zircon_trace | Classification (rock type) | Itano & Sawada; cf. github.com/keitaitano/Zrn_classification | Zircon provenance |
| 5 | water_prediction | Regression (H₂O content) | Zhou et al. 2023, *G-Cubed* [[8]](#ref-8) | MORB volatiles |
| 6 | Volcano_Rock | Classification (rock type) | — | Volcanic petrology |
| 7–10 | Zironc_database (1–4) | Regression (age) | — | Zircon geochronology |
| 11 | Lubbers23 | Classification (source volcano) | Lubbers et al. 2023, *G-Cubed* [[10]](#ref-10) | Tephra provenance |
| 12 | AutomaticRock | Classification (TAS rock name) | cf. Lang et al. 2023, *Chem. Geol.* [[12]](#ref-12) | Volcanic nomenclature |
| 13–16 | Jorgenson (Liq/Cpx × P/T) | Regression (P, T) | Jorgenson et al. 2022, *JGR:SE* [[5]](#ref-5) | Cpx thermobarometry |
| 17–20 | Pressure/Temp (Liq/Cpx) | Regression (P, T) | Petrelli et al. 2020 [[14]](#ref-14); Ágreda-López et al. 2024 [[15]](#ref-15) | Cpx thermobarometry |

### 2.2 Spectral track (3 datasets, run separately)

| # | Dataset | Source |
|---|---|---|
| 21 | rruff_mineral_raw | RRUFF, Lafuente et al. 2015 [[16]](#ref-16) |
| 22 | rruff_mineral_preprocess | RRUFF [[16]](#ref-16) |
| 23 | mlrod | MLROD, Berlanga et al. 2022, doi:10.48484/PWRB-R137 [[17]](#ref-17) |

Raw Raman spectral channels are a different modality from compositional geochemistry —
TabArena's own curation excludes "featurized other-modality" data for exactly this reason
[[1]](#ref-1) — and MLROD's CC BY-NC license restricts redistribution. Rather than drop these
three datasets, they are evaluated in full but kept in a fully separate pipeline pass with
its own output directory (`results/benchmark_outputs_spectral/`), so nothing from the
spectral track ever enters the core compositional leaderboard.

### 2.3 Data curation

The datasets above are used in their **corrected** form
(`geochem-benchmark-datasets/`), not as originally published or scraped. The corrections —
detailed row-by-row in [`FIXES.md`](geochem-benchmark-datasets/FIXES.md) — fall into three
categories, each addressing a specific, cited failure mode:

**Target and ID leakage.** Several datasets shipped a feature column that is deterministically
(or near-deterministically) derived from the target -- exactly the failure TabArena's
leakage criterion excludes [[1]](#ref-1). In TE_Data, a `Deposit` identifier column maps
1:1 to the origin label for all 73 deposits; in zircon_trace, whole-rock `SiO2` is (by
definition) one of the variables rock names are assigned from. Both are removed as features.
Reference/citation/sample-ID columns (`References`, `Age reference`, `Sample Name`,
`Ciatations`, ...) are dropped throughout, per the same logic Ágreda-López et al. (2024)
[[15]](#ref-15) and Lubbers et al. (2023) [[10]](#ref-10) apply to their own compiled data.

**Group structure made explicit.** Nine of the twenty datasets have rows that are not independent draws — they cluster by experiment, reference study, deposit, or eruption. Each such dataset now carries an explicit `group_*` column (`group_experiment`, `group_ref`, `group_deposit`, `group_eruption`) recording that structure, so it can drive `GroupKFold`/`StratifiedGroupKFold` instead of being silently ignored (see [§3](#why-grouped-cv)). The group columns are never used as model features.

**Task-validity flags.** A handful of datasets have a caveat that column-dropping can't fix:
AutomaticRock's TAS rock-name target is a deterministic function of `SiO2, Na2O, K2O` — a
formula, not a prediction, per TabArena's "trivial task" exclusion [[1]](#ref-1) — and is
kept only as a sanity-check reference point, flagged in every output table. Dataset 9
(Zironc_database_3, n=65) sits below TabArena's 500-sample floor [[1]](#ref-1) and is flagged
accordingly (currently included by project decision — see `config.py`). Datasets 13–16 and
17–20 are two experimental compilations reused across four regression targets each and
should not be double-counted as eight independent datasets when aggregating.

These are tracked in [`config.py`](config.py) as `GROUP_COLUMNS` (group keys),
`EXCLUDE_COLUMNS` (leakage/ID columns to drop), and `BENCHMARK_STATUS` (task-validity
notes, some of which the pipeline enforces automatically). The original, uncorrected configuration is preserved at [`config_legacy.py`](config_legacy.py) for provenance.

---

<a id="why-grouped-cv"></a>
## 3. Why grouped cross-validation

**The problem with `StratifiedKFold` on geochemical data.** Stratified k-fold CV guarantees that class proportions are preserved across folds — it says nothing about whether the *rows* themselves are independent. Most geochemical tabular datasets violate that independence:

- Petrelli et al. (2020) [[14]](#ref-14) and Jorgenson et al. (2022) [[5]](#ref-5) compile
  P–T regression data where **the same experiment** contributes both a clinopyroxene-only row
  and a clinopyroxene–liquid-pair row sharing one true (P, T) label.
- Lubbers et al. (2023) [[10]](#ref-10) analyze many LA-ICP-MS shards per tephra sample, all
  from the **same eruption**.
- Kang et al. (2024) [[9]](#ref-9) report multiple trace-element analyses per **deposit**.
- Zircon and reference-compiled datasets here have several analyses per **source study**.

Under a random (or stratified-random) split, rows from the same experiment/eruption/deposit routinely land on *both* sides of the split. The model doesn't need to generalize across experiments — it can partially memorize experiment-specific idiosyncrasies and still score well on a "held out" row from the same group. The result is a systematically **inflated** accuracy estimate that says more about how many groups leaked across the split than about real predictive skill.

This is not a hypothetical concern in the tabular-ML literature:

- Airola et al. (2019, *Data Mining & Knowledge Discovery*) [[18]](#ref-18) show random CV
  overestimates AUC for spatially/grouped mineral-prospectivity data and introduce spatial
  leave-pair-out CV to correct it.
- TabArena's own curation funnel found the majority of candidate datasets (68 of 119) failed
  the "random split is appropriate" (IID) test [[1]](#ref-1), and treats this as a
  first-class exclusion criterion — not an afterthought.
- Wieser, Kent & Till (2023), *"Barometers Behaving Badly I"* [[19]](#ref-19), show that
  analytical-uncertainty propagation alone generates several-kbar spread in Cpx-Liq
  barometry — self-validated (train = test) calibrations "underestimate SEE," compounding
  the same optimism a leaky split would.
- Ágreda-López et al. (2024) [[15]](#ref-15) build their own P–T ML pipeline directly on top
  of `GroupKFold`/`StratifiedGroupKFold`, explicitly to prevent this exact experiment-level
  leakage in the Jorgenson-style compiled datasets this project also uses.

**What this pipeline does about it.** For every dataset with a configured group key, two complete evaluations are run and both are kept:

- **`random`** — `StratifiedKFold` (classification) / `KFold` (regression), identical to a standard benchmark. Rows from the same group can appear in both train and test.
- **`grouped`** — `StratifiedGroupKFold` (classification) / `GroupKFold` (regression). Every row from a given group is guaranteed to be entirely in train *or* entirely in test.

Both are tagged by a `split_type` column and reported side by side (see
[`leakage_gap_report.csv`](#outputs)), so the size of the leakage effect is a **measured output of the benchmark**, not an assumption baked into the methodology. Datasets without a usable group key (5 of the 20 core datasets) only get the `random` pass, and their scores are explicitly reported as optimistic upper bounds — never silently presented as equivalent to a grouped result.

---

<a id="evaluation-protocol"></a>
## 4. Evaluation protocol

### 4.1 Unified score

Classification uses ROC-AUC (one-vs-rest, weighted, for multiclass); regression uses
negative RMSE, so **higher is always better** across both tasks:

```
score(d, t, s, m) =  ROC-AUC(d, t, s, m)          if task(d) = classification
                    = −RMSE(d, t, s, m)             if task(d) = regression
```
for dataset `d`, split type `t ∈ {random, grouped}`, fold `s ∈ {1, …, k}` (`k = 5`), model `m`.

### 4.2 Per-fold normalization

Raw ROC-AUC and −RMSE live on incompatible scales (bounded [0,1] vs. unbounded, target-unit
dependent). To make cross-dataset, cross-task comparison meaningful, scores are min-max
normalized **within each (dataset, split type, fold) cell**, across the set of methods `M`
that produced a valid score in that cell:

```
                    score(d,t,s,m) − min_{m'∈M} score(d,t,s,m')
norm(d,t,s,m) = ───────────────────────────────────────────────────────
                 max_{m'∈M} score(d,t,s,m') − min_{m'∈M} score(d,t,s,m') + ε
```

with `ε = 1e-12` guarding the degenerate all-tied case. This is exactly the normalization
TabArena-style benchmarks use to combine heterogeneous metrics into one leaderboard, and it
is why `random` and `grouped` results are normalized **separately** — they are different
evaluation regimes on different fold partitions and are never min-maxed against each other.

### 4.3 Headline (leaderboard) aggregation

For every dataset, the **grouped** split is used as the headline result if it was computed;
otherwise the pipeline falls back to `random` (this is the *only* place a dataset-level
choice is made — everything upstream keeps both):

```
t*(d) = grouped   if grouped-CV was run for d
      = random    otherwise
```

Per-dataset score, collapsing folds:
```
score_dataset(d, m) = (1/|S|) · Σ_{s∈S} norm(d, t*(d), s, m)
```

Cross-dataset leaderboard (mean ± standard error of the mean, over the datasets where `m`
produced a valid score):
```
mean(m)  = (1/|D_m|) · Σ_{d∈D_m} score_dataset(d, m)
sem(m)   = std_{d∈D_m}( score_dataset(d, m) ) / √|D_m|
```

`LogReg` (classification) and `LinReg` (regression) are pooled into a single `Linear` label
at this stage, since they play the same methodological role in their respective tasks.

### 4.4 Leakage-gap metric

For every (dataset, method) pair that has *both* split types, the raw (non-normalized) mean
score per split type is compared directly, since a percentage-style relative gap is
unit-free and comparable across classification and regression alike:

```
score_t(d, m) = (1/k) · Σ_s score(d, t, s, m),   t ∈ {random, grouped}

gap_abs(d, m) = score_random(d, m) − score_grouped(d, m)
gap_rel(d, m) = gap_abs(d, m) / ( |score_grouped(d, m)| + ε )
```

`gap_rel(d, m) > 0` means random-CV overstated `m`'s performance on `d` relative to the
leakage-free grouped evaluation. Following TabArena/GeochemArena practice, `|gap_rel| > 0.15`
is flagged as likely leakage-dominated — a signal that the *task*, not just the split, needs
re-scoping. This table (`leakage_gap_report.csv`) is arguably the most important scientific
output of the pipeline: it turns "random-CV is probably optimistic here" from a qualitative
audit finding into a per-model, per-dataset number.

---

<a id="pipeline-architecture"></a>
## 5. Pipeline architecture

```
                    ┌─────────────────────┐        ┌──────────────────────────┐
                    │  geochem-benchmark- │        │ geochem-benchmark-       │
                    │  datasets/ (20 csv) │        │ datasets-spectral/ (3)   │
                    └──────────┬──────────┘        └────────────┬─────────────┘
                               │                                │
                    run_eval_core.slurm                run_eval_spectral.slurm
                    `benchmark.py --pass core`        `benchmark.py --pass spectral`
                               │                                │
                               ▼                                ▼
                 results/benchmark_outputs_combined/  results/benchmark_outputs_spectral/
```

`benchmark.py --pass {core,spectral,both}` drives `run_benchmark_pass()`, shared by both
tracks, which for every dataset:

1. resolves target column, group column, and excluded columns from `config.py`;
2. builds the `random` (+ `grouped`, where applicable) split plan;
3. fits every configured model on every split, computing the task-appropriate metric;
4. **checkpoints after every single model** — not just every dataset — merging its new rows
   into `raw_combined_results.csv` on disk immediately.

That last point matters operationally as much as scientifically: the spectral track's
`ManyClassClassifier`-wrapped TabPFN passes are slow at high class cardinality (dataset 21
has 257 classes after rare-class filtering), and the compute partition's hard walltime cap
is 24h. Per-model checkpointing means a job that runs out of time mid-dataset keeps every
model it finished — a resubmission of the same SLURM script picks up exactly where it left
off, re-reading only the datasets/models not yet in the cache, rather than restarting a
multi-hour pass from zero.

On every run, downstream artifacts (plots, big table, leakage-gap report, per-task
summaries) are rebuilt from the **headline** view (§4.3) of the full cache — so results stay
current with whatever has been computed so far, whether that's one dataset or all twenty.

---

<a id="models"></a>
## 6. Models

| Classification | Regression | Backend |
|---|---|---|
| `LogReg` | `LinReg` | scikit-learn |
| `KNN` | `KNN` | scikit-learn |
| `RandomForest` | `RandomForest` | scikit-learn |
| `SVM` | `SVR` | scikit-learn |
| `MLP` | `MLP` | scikit-learn |
| `XGBoost` | `XGBoost` | xgboost |
| `LightGBM` | `LightGBM` | lightgbm |
| `CatBoost` | `CatBoost` | catboost |
| `TabPFN2.5` | `TabPFN2.5` | tabpfn (`ModelVersion.V2_5`) |
| `TabPFN3.0` | `TabPFN3.0` | tabpfn (`ModelVersion.V3`) |
| `TabICL` | `TabICL` | tabicl [[23]](#ref-23) |

TabPFN is pinned to a specific `ModelVersion` explicitly — the installed `tabpfn` package
defaults to 3.0 from v8.x onward, so comparing "TabPFN" without pinning would silently drop
the 2.5-vs-3.0 comparison. Classes beyond TabPFN2.5's native 10-class / TabPFN3.0's native
160-class ceiling are handled via `ManyClassClassifier` [[3]](#ref-3).

TabICL [[23]](#ref-23) — from the same Soda/Inria group behind TabArena — was the easiest
foundation model to add to the zoo: it ships both a classifier and regressor with a plain
scikit-learn `fit`/`predict_proba` interface, handles missing values internally like TabPFN
(so it shares TabPFN's minimal preprocessing path — `build_preprocessor_for_tabpfn`:
ordinal-encoded categoricals, no numeric imputation), and handles high class
cardinality **natively** (`support_many_classes=True`) — unlike TabPFN it needs no external
`ManyClassClassifier` wrapper at all, at any class count. Its authors report it matches
TabPFNv2 accuracy while running up to 10x faster, and — notably for the larger, higher
class-count spectral track — it is the only foundation model here validated on datasets up
to 500K rows.

Any backend that isn't installed is skipped automatically (`HAVE_XGB`, `HAVE_LIGHTGBM`,
`HAVE_TABICL`, ... flags), so the pipeline degrades gracefully rather than failing.

---

<a id="repository-layout"></a>
## 7. Repository layout

```
geochem-benchmark/
├── benchmark.py                          # Main pipeline
├── config.py                             # Active TARGET_COLUMNS / GROUP_COLUMNS /
│                                          #   EXCLUDE_COLUMNS / BENCHMARK_STATUS
├── config_legacy.py                      # Original (pre-curation) config, kept for provenance
├── requirements.txt                      # Pinned dependency versions
├── run_eval_core.slurm                   # SLURM: core compositional benchmark
├── run_eval_spectral.slurm               # SLURM: spectral (Raman) track
├── geochem-benchmark-datasets/           # 20 curated core datasets
│   ├── config_corrected.py               # Reference copy of the corrected config
│   ├── FIXES.md                          # Per-dataset curation log
│   └── Geochemreport.md                  # Full literature + criteria audit
├── geochem-benchmark-datasets-spectral/  # 3 Raman datasets (separate track)
├── datasets/                             # Original, uncorrected CSVs (reference only)
├── logs/                                 # SLURM job logs
└── results/
    ├── benchmark_outputs_combined/       # Core benchmark outputs
    └── benchmark_outputs_spectral/       # Spectral track outputs
```

---

<a id="configuration"></a>
## 8. Configuration

`config.py` — three dictionaries keyed by dataset stem (filename without `.csv`):

| Dict | Purpose |
|---|---|
| `TARGET_COLUMNS` | Which column is the prediction target |
| `GROUP_COLUMNS` | Which column is the group key for `GroupKFold` (absent ⇒ random-only) |
| `EXCLUDE_COLUMNS` | Feature columns to drop (leakage, IDs, the group key itself) |
| `BENCHMARK_STATUS` | `"EXCLUDE: ..."` skips a dataset entirely; anything else is an advisory note carried into `big_table_all_datasets.csv` |

`benchmark.py` constants:

| Parameter | Default | Description |
|---|---|---|
| `DATA_DIR` | `geochem-benchmark-datasets/` | Core dataset directory |
| `SPECTRAL_DATA_DIR` | `geochem-benchmark-datasets-spectral/` | Spectral dataset directory |
| `n_splits` | `5` | CV folds (applies to both `random` and `grouped`) |
| `seed` | `42` | Fixed seed for every splitter |
| `max_rows` | `50000` | Stratified subsample above this row count |
| `max_columns` | `2000` | Dataset skipped above this feature count |

---

<a id="usage"></a>
## 9. Usage

```bash
# Everything (core + spectral) in one process
python3 benchmark.py --pass both

# Core compositional benchmark only
python3 benchmark.py --pass core

# Spectral track only
python3 benchmark.py --pass spectral
```

On the cluster:
```bash
sbatch run_eval_core.slurm
sbatch run_eval_spectral.slurm
```

Both are safe to resubmit at any time — already-completed (dataset, model) pairs are
skipped automatically (see [§5](#pipeline-architecture)).

---

<a id="outputs"></a>
## 10. Outputs

Written under `results/benchmark_outputs_{combined,spectral}/`:

| File | Contents |
|---|---|
| `raw_combined_results.csv` | Every (dataset, method, split_type, fold) score — the full cache |
| `normalized_combined_results.csv` | Same, plus the per-fold normalized score (§4.2) |
| `leakage_gap_report.csv` | Random-vs-grouped gap per (dataset, method) (§4.4) |
| `big_table_all_datasets.csv` | One row per dataset: raw/normalized/rank per model, `domain`, `split_type` used, `benchmark_status` note |
| `aggregate_barplot_ranked.pdf` | Cross-dataset leaderboard, mean ± SEM (§4.3) |
| `barplot_{dataset}.pdf` | Per-dataset normalized score |
| `raw_metric_plots/barplot_{dataset}.pdf` | Per-dataset raw ROC-AUC / RMSE, mean ± 1.96·SEM |

---

<a id="results"></a>
## 11. Results

Numbers below are from the completed core run (20 compositional datasets, headline split
per §4.3 — grouped where available, random otherwise). `LogReg`/`LinReg` are pooled into
`Linear` as in the aggregate plots. The spectral track (Raman, 21–23) runs separately and
is not included here.

### 11.1 Headline leaderboards

**Classification** (7 datasets — the other 13 core datasets are regression):

| Rank | Model | Mean normalized score | SEM |
|---|---|---|---|
| 1 | CatBoost | 0.966 | ±0.012 |
| 2 | TabPFN2.5 | 0.934 | ±0.044 |
| 3 | RandomForest | 0.934 | ±0.033 |
| 4 | TabICL | 0.929 | ±0.060 |
| 5 | TabPFN3.0 | 0.914 | ±0.076 |
| 6 | XGBoost | 0.912 | ±0.040 |
| 7 | LightGBM | 0.767 | ±0.135 |
| 8 | MLP | 0.432 | ±0.135 |
| 9 | SVM | 0.336 | ±0.126 |
| 10 | Linear | 0.326 | ±0.139 |

![Classification leaderboard](assets/leaderboard_classification.png)

**Regression** (13 datasets):

| Rank | Model | Mean normalized score | SEM |
|---|---|---|---|
| 1 | TabPFN3.0 | 0.970 | ±0.013 |
| 2 | TabICL | 0.958 | ±0.019 |
| 3 | TabPFN2.5 | 0.943 | ±0.012 |
| 4 | CatBoost | 0.842 | ±0.027 |
| 5 | LightGBM | 0.788 | ±0.034 |
| 6 | RandomForest | 0.784 | ±0.033 |
| 7 | XGBoost | 0.711 | ±0.039 |
| 8 | Linear | 0.465 | ±0.084 |
| 9 | SVR | 0.262 | ±0.103 |
| 10 | MLP | 0.254 | ±0.059 |

![Regression leaderboard](assets/leaderboard_regression.png)

### 11.2 Best model per dataset

| # | Dataset | Task | Split used | Best model | Score |
|---|---|---|---|---|---|
| 1 | TE_Data | Classification | grouped | **CatBoost** | 0.976 ROC-AUC |
| 2 | Labelled_dataset_MajorI | Classification | random | **TabICL** | 0.987 ROC-AUC |
| 3 | Labelled_dataset_Trace | Classification | random | **TabPFN2.5** | 0.999 ROC-AUC |
| 4 | zircon_trace | Classification | grouped | **CatBoost** | 0.807 ROC-AUC |
| 5 | water_prediction | Regression | random | **TabICL** | 0.067 RMSE |
| 6 | Volcano_Rock | Classification | random | **TabPFN3.0** | 0.991 ROC-AUC |
| 7 | Zironc_database_1 | Regression | grouped | **CatBoost** | 792.7 RMSE |
| 8 | Zironc_database_2 | Regression | random | **TabPFN3.0** | 26.1 RMSE |
| 9 | Zironc_database_3 | Regression | random | **LightGBM** | 128.8 RMSE |
| 10 | Zironc_database_4 | Regression | grouped | **TabPFN3.0** | 253.4 RMSE |
| 11 | Lubbers23 | Classification | grouped | **TabICL** | 0.994 ROC-AUC |
| 12 | AutomaticRock | Classification | random | **TabPFN3.0** | 1.000 ROC-AUC — deterministic target, see caution below |
| 13 | Jorgenson_Liq | Regression | grouped | **TabPFN3.0** | 3.39 RMSE |
| 14 | Jorgenson_Pressure_Cpx | Regression | grouped | **TabPFN3.0** | 2.50 RMSE |
| 15 | Jorgenson_Temp_Cpx | Regression | grouped | **TabPFN3.0** | 60.9 RMSE |
| 16 | Jorgenson_Temp_Liq | Regression | grouped | **TabPFN3.0** | 47.0 RMSE |
| 17 | Pressure_Liq | Regression | grouped | **TabICL** | 0.320 RMSE |
| 18 | Temp_Liq | Regression | grouped | **TabPFN3.0** | 42.5 RMSE |
| 19 | Pressure_Cpx | Regression | grouped | **TabICL** | 0.292 RMSE |
| 20 | Temp_Cpx | Regression | grouped | **TabICL** | 58.3 RMSE |

Row 12 (AutomaticRock) wins go to whichever model happens to fit the SiO2/Na2O/K2O → TAS
formula best — every model scores ≥0.99 there (see `BENCHMARK_STATUS` in §2.3) — so it
isn't a genuine model comparison and is excluded from the discussion below.

### 11.3 Discussion — why isn't TabPFN outright SOTA here?

**In regression it is.** TabPFN3.0/TabICL/TabPFN2.5 sweep the top 3 of the aggregate
leaderboard (0.94–0.97) and, excluding row 12, win 11 of the 13 regression datasets
outright — often by a wide margin (e.g. Jorgenson_Pressure_Cpx: TabPFN3.0 RMSE 2.50 vs.
CatBoost 2.96). This matches Hollmann et al.'s original claim [[3]](#ref-3) cleanly.

**In classification, CatBoost tops the aggregate — but foundation models still win more
datasets by count** (TabICL/TabPFN2.5/TabPFN3.0 take 4 of 6 non-trivial classification
datasets). The aggregate ranking is decided by *how much* each model wins or loses by, not
how often — and that's where the two **grouped-CV** classification datasets (TE_Data,
zircon_trace) matter disproportionately: CatBoost's wins there are wide, while the
foundation models' wins elsewhere (mostly random-CV, near-saturated at 0.98–1.0) are
narrow. The clearest single case is `zircon_trace`:

![zircon_trace random vs grouped](assets/leakage_gap_zircon_trace.png)

Under random-CV every model looks essentially perfect (0.98–1.00 ROC-AUC) — rows from the
same reference study leak across train/test, so this number mostly reflects how well a
model memorizes per-study idiosyncrasies, not genuine chemical discrimination. Once split
by study (grouped-CV), the picture changes: CatBoost (0.807), RandomForest (0.776), and
XGBoost (0.768) hold up best; TabPFN2.5 (0.765) and TabICL (0.747) fall slightly behind
them; **TabPFN3.0 (0.728) drops to second-to-last of all 10 models**, ahead of only
LogReg/MLP/SVM. The `leakage_gap_report.csv` relative-gap numbers tell the same story from
a different angle: TabPFN3.0's random-vs-grouped gap here is 37.0%, TabICL's is 33.6%,
TabPFN2.5's is 30.2% — all larger than CatBoost's 22.8% or RandomForest's 27.3%. The
foundation models' apparent strength on this task was *more* inflated by leakage than the
tree ensembles', and once that inflation is removed, they land behind CatBoost.

**Why might this happen?** This is exploratory, not a mechanistic proof, but a few
plausible, non-exclusive contributors:

- **In-context learning has no explicit mechanism to separate "real chemical signal" from
  "study-specific artifact."** TabPFN/TabICL adapt to whatever training rows they're given
  at inference time; if the training context is dominated by a handful of reference
  studies, subtle inter-study instrument/calibration signatures can look exactly like
  class-discriminative structure. A tree ensemble's explicit, axis-aligned split rules on
  named chemical features may happen to generalize past that more easily — though this is
  a hypothesis, not something this benchmark isolates directly.
- **This matches published literature at a larger scale.** BeyondArena's headline finding
  [[4]](#ref-4) is that foundation models lead on small-to-medium *IID* data but tree/deep
  models retake the lead on non-IID (temporal/grouped) data. `zircon_trace` is a small,
  concrete, in-domain replication of exactly that pattern.
- **Every model here runs on library/framework defaults** — no hyperparameter tuning, no
  ensembling beyond each model's own built-in default (TabPFN's/TabICL's ensemble size,
  CatBoost's default iteration count, etc.). A fair fixed-budget comparison, but it also
  means neither side has been pushed toward its best achievable score.
- **Single-repeat 5-fold CV** (not TabArena's 10×3) means these are noisy point estimates,
  especially for the 5-of-18 zircon_trace classes with only one eruption/study each (see
  the wide error bars above) — a genuine data-scarcity limit, not a modeling one.

**Scope for improvement, in priority order:**

1. **Repeated grouped CV** to shrink the noise visible in the error bars above before
   drawing firmer conclusions about model ordering on any single grouped dataset.
2. **Push each foundation model's own ensembling knobs** (TabPFN's `n_estimators`/context
   permutations, TabICL's `n_estimators`) rather than leaving them at library defaults,
   since both are designed to trade inference cost for accuracy this way.
3. **Compositional log-ratio preprocessing** ([§13](#roadmap) below) — closure-driven spurious
   correlation is exactly the kind of structure an in-context learner has no way to know is
   spurious; a tree ensemble's split-based rules may be comparatively robust to it already.
4. **Per-study/per-deposit normalization** ahead of the foundation models specifically, to
   strip out study-level calibration artifacts before in-context learning ever sees them —
   worth testing in isolation against the tree ensembles, which don't seem to need it as
   much on this evidence.
5. **Hyperparameter tuning for the tree ensembles**, so the "CatBoost wins" result isn't
   itself an artifact of defaults happening to suit this data better than TabPFN's/TabICL's
   defaults do.

---

<a id="limitations"></a>
## 12. Limitations

This is a seed implementation, not a finished GeochemArena. Known gaps, in rough priority
order:

- **No compositional log-ratio transform.** Geochemical majors/traces are compositional
  (closed to ~100 wt%), so raw Euclidean treatment introduces spurious correlations
  [[20]](#ref-20)[[21]](#ref-21). CLR/ILR feature views are the single highest-priority
  addition on the roadmap.
- **No feature scaling.** Only imputation is applied before the model; distance/gradient-based
  models (SVM, MLP, KNN, LogReg) are structurally disadvantaged relative to scale-invariant
  tree ensembles in the current comparison.
- **No detection-limit / censored-value handling.** Below-detection-limit entries (common in
  trace-element REE data) are not distinguished from true missingness.
- **No hyperparameter tuning.** Every model runs on library defaults — an honest, reproducible
  baseline, but not the "tuned + ensembled" zoo TabArena benchmarks against.
- **Single-repeat 5-fold CV**, vs. TabArena's 10×3 repeated CV [[1]](#ref-1) — noisier
  per-dataset estimates, especially for small datasets (dataset 9, n=65, below TabArena's
  own 500-sample floor).
- **Min-max leaderboard aggregation**, not an Elo/Bradley-Terry ranking — simpler, but less
  robust to outlier datasets than TabArena's approach.
- **ROC-AUC only for classification** — no macro-F1/balanced accuracy for imbalanced tasks.
- **TabPFN's `ignore_pretraining_limits=True`** lets it run on datasets that exceed its
  documented safe operating envelope (rows/features/classes); its scores there should not be
  read as representative of TabPFN's real strength zone (small, low-dimensional data)
  [[3]](#ref-3).
- No fixed, versioned splits published externally (OpenML/HuggingFace) yet — reproducibility
  currently depends on the fixed seed, not a shared, hosted split definition.

---

<a id="roadmap"></a>
## 13. Roadmap / future contributions

Following the staged plan in [`Geochemreport.md`](geochem-benchmark-datasets/Geochemreport.md)
Part 5 / Recommendations:

- **Compositional preprocessing layer** — ship CLR/ILR feature views alongside raw, per
  Aitchison [[20]](#ref-20) and Buccianti & Grunsky [[21]](#ref-21); document closure and
  detection-limit policy per dataset.
- **Repeated grouped CV** — extend to TabArena's 10×3-style repeated splits where group
  counts allow, with fixed, published split indices.
- **Hyperparameter search + ensembling** — a tuned model zoo and post-hoc weighted
  ensemble, matching TabArena's protocol [[1]](#ref-1).
- **Elo leaderboard** — replace/augment the min-max aggregate with TabArena's Bradley-Terry
  ranking for robustness to outlier datasets.
- **Richer metrics** — macro-F1 / balanced accuracy for imbalanced classification;
  calibration/interval coverage wherever uncertainty is propagated.
- **Domain baselines** — compare ML against the tools geochemists already use (Thermobar
  [[22]](#ref-22), Zr/TiO₂–Nb/Y diagrams, TAS) so ML gains are measured against something
  practitioners recognize.
- **New subdomains** — amphibole/olivine thermobarometry, isotope-based provenance,
  LIBS/XRF tabular tasks, environmental/soil geochemistry — one canonical dataset per
  subdomain, per the gap analysis in `Geochemreport.md`.
- **OpenML + Hugging Face hosting**, Croissant metadata, and a per-dataset datasheet
  (provenance, license, group key, detection-limit policy) before any leaderboard numbers
  are published externally — the standing rule this project holds itself to: never accept a
  dataset without an identified group key, an open license, and a passed
  measurement-vs-interpretation target-validity check.

Contributions are welcome against any of the above — see `Geochemreport.md` Part 2 for the
full G1–G12 curation checklist a new dataset should pass before being added.

---

<a id="references"></a>
## 14. References

<a id="ref-1"></a>[1] Erickson, N., Purucker, L., Tschalzev, A., Holzmüller, D., Mutalik
Desai, A., Salinas, D., & Hutter, F. (2025). *TabArena: A Living Benchmark for Machine
Learning on Tabular Data.* NeurIPS 2025 (Spotlight). arXiv:2506.16791.

<a id="ref-2"></a>[2] Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do
tree-based models still outperform deep learning on tabular data?* NeurIPS 2022 Datasets &
Benchmarks. arXiv:2207.08815.

<a id="ref-3"></a>[3] Hollmann, N. et al. (2025). *Accurate predictions on small data with a
tabular foundation model.* Nature, 637, 319–326.

<a id="ref-4"></a>[4] Purucker, L. et al. (2026). *Beyond IID: How General Are Tabular
Foundation Models, Really?* arXiv:2606.30410.

<a id="ref-5"></a>[5] Jorgenson, C. et al. (2022). *A Machine Learning-Based Approach to
Clinopyroxene Thermobarometry.* JGR: Solid Earth, 127. doi:10.1029/2021JB022904.

<a id="ref-6"></a>[6] Petrelli, M. & Perugini, D. (2016). *Solving petrological problems
through machine learning: the study case of tectonic discrimination using geochemical and
isotopic data.* Contributions to Mineralogy and Petrology, 171, 81.
doi:10.1007/s00410-016-1292-2.

<a id="ref-7"></a>[7] Ueki, K. et al. (2018). *Geochemical Discrimination and Characteristics
of Magmatic Tectonic Settings.* Geochemistry, Geophysics, Geosystems, 19.
doi:10.1029/2017GC007401.

<a id="ref-8"></a>[8] Zhou, J. et al. (2023). *Predicting Water Content of MORB Glasses via
Machine Learning.* Geochemistry, Geophysics, Geosystems. doi:10.1029/2023GC010984.

<a id="ref-9"></a>[9] Kang, J. et al. (2024). *Machine-learning-assisted determination of
pyrite deposit type using trace-element chemistry.* Geochimica et Cosmochimica Acta, 364, 1.
doi:10.1016/j.gca.2023.11.005.

<a id="ref-10"></a>[10] Lubbers, J. et al. (2023). *Machine Learning Applications for
Tephra Correlation.* Geochemistry, Geophysics, Geosystems. doi:10.1029/2023GC011037.

<a id="ref-11"></a>[11] Zhong, S. et al. (2023). *Machine learning zircon classifiers.*
Contributions to Mineralogy and Petrology, 178, 35.

<a id="ref-12"></a>[12] Lang, D. et al. (2023). *Immobile-element rock classification via
Random Forest.* Chemical Geology.

<a id="ref-13"></a>[13] Qin, T. et al. (2022). *Machine learning identification of
metasomatized clinopyroxene.* JGR: Solid Earth. doi:10.1029/2021JB023614.

<a id="ref-14"></a>[14] Petrelli, M. et al. (2020). *Machine Learning Thermo-Barometry:
Application to Clinopyroxene-Bearing Magmas.* JGR: Solid Earth, 125.
doi:10.1029/2020JB020130.

<a id="ref-15"></a>[15] Ágreda-López, M. et al. (2024). *A machine learning approach to
clinopyroxene thermobarometry with uncertainty propagation.* Computers & Geosciences.
doi:10.1016/j.cageo.2024.105707.

<a id="ref-16"></a>[16] Lafuente, B. et al. (2015). *The power of databases: the RRUFF
project.* In: Highlights in Mineralogical Crystallography.

<a id="ref-17"></a>[17] Berlanga, G. et al. (2022). *MLROD: Machine Learning Raman
Open Dataset.* doi:10.48484/PWRB-R137.

<a id="ref-18"></a>[18] Airola, A. et al. (2019). *A spatial leave-pair-out
cross-validation method for supervised prediction of mineral prospectivity.* Data Mining and
Knowledge Discovery. doi:10.1007/s10618-018-00607-x.

<a id="ref-19"></a>[19] Wieser, P., Kent, A., & Till, C. (2023). *Barometers Behaving Badly
I: Assessing the Influence of Analytical and Experimental Imprecision on Clinopyroxene-Liquid
Barometers.* Journal of Petrology, 64(2), egac126. doi:10.1093/petrology/egac126.

<a id="ref-20"></a>[20] Aitchison, J. (1986). *The Statistical Analysis of Compositional
Data.* Chapman & Hall.

<a id="ref-21"></a>[21] Buccianti, A. & Grunsky, E. (2014). *Compositional data analysis in
geochemistry: Are we sure to see what really occurs during natural processes?* Journal of
Geochemical Exploration, 141, 1–5.

<a id="ref-22"></a>[22] Wieser, P. et al. (2022). *Thermobar: An open-source Python3 tool for
thermobarometry and hygrometry.* Volcanica, 5(2), 349.

<a id="ref-23"></a>[23] Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025).
*TabICL: A Tabular Foundation Model for In-Context Learning on Large Data.* ICML 2025.
arXiv:2502.05564. github.com/soda-inria/tabicl.

Additional literature-survey and per-dataset citations (deposit-type classification,
zircon provenance, AutoML frameworks, spatial-CV debate) are compiled in
[`Geochemreport.md`](geochem-benchmark-datasets/Geochemreport.md) and the companion audit
that seeded this project.
