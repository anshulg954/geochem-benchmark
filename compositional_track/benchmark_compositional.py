#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compositional preprocessing track: CLR/ILR x EPMA physics-informed
augmentation, evaluated across the full GeochemArena model zoo.

A new, self-contained track -- imports `benchmark.py`/`config.py` from the
parent GeochemArena project for dataset resolution and model factories, but
never modifies them. Does not touch `results/benchmark_outputs_combined/`
(the core track's output).

Dataset scope is auto-detected, not hand-curated: every one of the 20 core
datasets is scanned, its feature columns are matched against the EPMA oxide
table (`epma_perturbation.recognized_oxide_mask`, suffix/case/`(WT%)`/`*`
insensitive), and a dataset is included only if at least MIN_OXIDE_COLS
columns are recognized oxides -- otherwise CLR/ILR closure isn't a
meaningful operation (e.g. Volcano_Rock has only 2 oxide columns among
mostly trace-element features; the four Zircon age datasets and the
pure-trace-element sets have none at all) and the dataset is skipped with a
printed reason. Datasets that mix oxides with trace elements (5
water_prediction, 11 Lubbers23) are handled as PARTIAL compositions: only
the recognized-oxide sub-block is closed/CLR/ILR-transformed and perturbed;
the remaining trace-element columns are imputed and passed through
untransformed/unperturbed (no EPMA error model applies to them), then
concatenated back before modeling.

For every included dataset, evaluates a 6-variant ablation:

    feature_transform in {raw, clr, ilr}  x  data_module in {none, augmented}

`augmented`: perturbs the *raw* wt% training fold (oxide sub-block only) via
the EPMA error model (`epma_perturbation.py`, shared with the Qiao et al.
reproduction in `qiao_reproduction/`) BEFORE any CLR/ILR transform -- perturb
raw units first, log-ratio-transform second, matching the physical error
model's own units. `feature_transform`: closure/zero-replacement + CLR or ILR
are fit on the (possibly augmented) training fold's oxide sub-block only,
then applied identically to the untouched test fold.

Both split types (random / grouped, mirroring benchmark.py's own
random-vs-grouped leakage-gap design) and the full model zoo (regression or
classification, detected per dataset) are run, checkpointed per
(dataset, feature_transform, data_module, model) so a killed job resumes
without recomputation.

AutomaticRock's Rock_name target is a deterministic formula of SiO2/Na2O/K2O
(TabArena "trivial target" caveat, same as the core track's own
BENCHMARK_STATUS note) -- kept as a sanity-check reference, not a genuine
model comparison; flagged wherever it's reported.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
for p in (str(HERE), str(PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark as bm  # noqa: E402  (parent project -- imported, never modified)
import config as cfg  # noqa: E402
from clr_ilr import CompositionalTransformer  # noqa: E402
from epma_perturbation import get_rel_err_vector, perturb_with_repeats, recognized_oxide_mask  # noqa: E402

DATA_DIR = PARENT / "geochem-benchmark-datasets"
RESULTS_DIR = HERE / "results" / "benchmark_outputs_compositional"
RESULTS_CSV = RESULTS_DIR / "raw_combined_results.csv"

# Every core dataset is a *candidate* -- run_dataset() auto-skips any whose
# recognized-oxide column count falls below MIN_OXIDE_COLS (see module
# docstring). Excludes the spectral track (21-23, different modality,
# handled entirely separately by the core benchmark.py already).
ALL_CORE_DATASETS = sorted(cfg.TARGET_COLUMNS.keys() - {
    "21_rruff_mineral_raw_classification",
    "22_rruff_mineral_preprocess_classification",
    "23_mlrod_classification",
})

FEATURE_TRANSFORMS = ["raw", "clr", "ilr"]
DATA_MODULES = ["none", "augmented"]
N_SPLITS = 5
SEED = 42
N_AUG = 15
MIN_OXIDE_COLS = 5


def load_dataset(stem: str):
    """Returns (task, X, y, groups, feature_names)."""
    p = DATA_DIR / f"{stem}.csv"
    task = bm.detect_task_type_from_filename(stem)
    df = pd.read_csv(p)
    df.replace({"": np.nan, "NA": np.nan, "N/A": np.nan}, inplace=True)

    target_col = bm.resolve_target_column(p, df)

    if task == "classification":
        # Mirrors evaluate_classification: drop classes too rare to fill
        # every CV fold, then label-encode.
        class_counts = df[target_col].value_counts()
        valid_classes = class_counts[class_counts >= N_SPLITS].index
        if len(valid_classes) < len(class_counts):
            df = df[df[target_col].isin(valid_classes)].reset_index(drop=True)
        y = LabelEncoder().fit_transform(df[target_col].values).astype(np.float64)
    else:
        df = df.dropna(subset=[target_col])
        y_num = pd.to_numeric(df[target_col], errors="coerce")
        nan_mask = y_num.isna()
        if nan_mask.any():
            df = df[~nan_mask].reset_index(drop=True)
            y_num = y_num[~nan_mask].reset_index(drop=True)
        y = y_num.to_numpy(dtype=np.float64)

    group_col = bm.resolve_group_column(p, df.columns)
    groups = df[group_col].to_numpy() if group_col else None

    X_df = df.drop(columns=[target_col])
    excl = bm.resolve_excluded_columns(p, X_df.columns)
    if excl:
        X_df = X_df.drop(columns=excl)
    if group_col and group_col in X_df.columns:
        X_df = X_df.drop(columns=[group_col])
    X_df = X_df.loc[:, X_df.nunique(dropna=False) > 1]

    # Non-numeric columns (if any) can't be part of a wt% composition or fed
    # to the plain SimpleImputer+model path this track uses; drop them here
    # rather than one-hot/ordinal-encoding, since none of the auto-included
    # (oxide-column-rich) datasets carry categorical features in practice.
    X_df = X_df.select_dtypes(include=[np.number])

    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)
    return task, X, y, groups, feature_names


def build_split_variants(task: str, X, y, groups, n_splits: int, seed: int):
    if task == "classification":
        primary = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        grouped_cls = StratifiedGroupKFold
    else:
        primary = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        grouped_cls = GroupKFold

    variants = [("random", list(primary.split(X, y)))]
    if groups is not None:
        n_groups = len(np.unique(groups))
        if n_groups >= n_splits:
            gsplitter = grouped_cls(n_splits=n_splits, shuffle=True, random_state=seed)
            variants.append(("grouped", list(gsplitter.split(X, y, groups=groups))))
    return variants


def load_completed(results_csv: Path) -> set:
    if not results_csv.exists():
        return set()
    df = pd.read_csv(results_csv)
    key_cols = ["ds", "feature_transform", "data_module", "method"]
    return set(df[key_cols].itertuples(index=False, name=None))


def checkpoint_rows(rows: List[Dict], results_csv: Path):
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if results_csv.exists():
        existing = pd.read_csv(results_csv)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(results_csv, index=False)


def _score_regression(pipe, X_te_t, y_te) -> Dict[str, float]:
    preds = pipe.predict(X_te_t)
    rmse = bm.rmse_safe(y_te, preds)
    return {"rmse": rmse, "neg_rmse": -rmse, "score": -rmse}


def _score_classification(pipe, X_te_t, y_te, model_classes_override=None) -> Dict[str, float]:
    if model_classes_override is not None:
        # XGBoost path: classes_ is a read-only property we can't rewrite
        # after fitting on fold-locally re-encoded labels, so the caller
        # passes the correct original-space class array directly instead of
        # relying on predict_proba_safe's `getattr(est, "classes_")`.
        proba = pipe.predict_proba(X_te_t)
        model_classes = model_classes_override
    else:
        proba, model_classes = bm.predict_proba_safe(pipe, X_te_t)

    # Defensive renormalization: under grouped CV, a class tied to very few
    # groups/eruptions can be entirely absent from a training fold (the
    # group must go wholly to train or wholly to test). Most classifiers
    # tolerate this fine, but it has been observed to occasionally leave a
    # predict_proba row not summing to exactly 1 (e.g. MLP on a
    # rare-class-depleted fold), which sklearn's multiclass roc_auc_score
    # rejects outright. Renormalize (falling back to uniform for a
    # degenerate all-zero row) rather than losing the whole fold to an
    # avoidable ValueError.
    row_sums = proba.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0):
        uniform = np.full_like(proba, 1.0 / proba.shape[1])
        proba = np.divide(proba, row_sums, out=uniform.copy(), where=row_sums > 0)
    roc = bm.roc_auc_safe(y_te, proba, model_classes=model_classes)
    return {"roc": roc, "score": roc}


def _fit_classifier_fold_safe(pipe: Pipeline, X_tr_t: np.ndarray, y_tr_pool: np.ndarray, model_name: str):
    """Fit `pipe`, working around XGBoost's stricter-than-sklearn label contract.

    XGBClassifier requires the training fold's labels to be the exact
    contiguous range 0..n_unique-1 -- unlike every other classifier in this
    zoo, it hard-errors (rather than just training on however many classes
    it saw) whenever a class is missing from a fold, which grouped CV with
    small/rare classes routinely produces (e.g. dataset 11's Lubbers23: 18
    classes, some with as few as 9 members across 66 eruption-groups).

    Fold-locally re-encode to a contiguous range for XGBoost only, fit on
    that, and return the LabelEncoder alongside the fitted pipe so the
    caller can score with the correct original-space class labels
    (`local_encoder.classes_`, sorted the same way its transformed indices
    are) instead of the model's own local 0..k-1 `classes_` -- xgboost 3.x
    exposes `classes_` as a read-only property, so it can't be rewritten
    after the fact the way a plain sklearn estimator's attribute could be.

    Returns (pipe, local_encoder_or_None); the second element is None for
    every non-XGBoost model, signaling the caller to use the model's own
    `classes_` as usual.
    """
    if model_name != "XGBoost":
        pipe.fit(X_tr_t, y_tr_pool)
        return pipe, None

    local_encoder = LabelEncoder().fit(y_tr_pool)
    pipe.fit(X_tr_t, local_encoder.transform(y_tr_pool))
    return pipe, local_encoder


def run_dataset(stem: str, models: List[str] | None, completed: set):
    task, X, y, groups, feature_names = load_dataset(stem)

    oxide_mask = recognized_oxide_mask(feature_names)
    oxide_idx = np.where(oxide_mask)[0]
    other_idx = np.where(~oxide_mask)[0]

    print(f"\n{'=' * 70}\n{stem} ({task})  X={X.shape}\n{'=' * 70}", flush=True)

    if len(oxide_idx) < MIN_OXIDE_COLS:
        print(f"  Skipping: only {len(oxide_idx)}/{len(feature_names)} column(s) recognized as "
              f"EPMA oxides (need >= {MIN_OXIDE_COLS}) -- CLR/ILR closure and EPMA augmentation "
              f"aren't meaningful on a sub-composition this small.", flush=True)
        return

    oxide_names = [feature_names[i] for i in oxide_idx]
    print(f"  Oxide sub-composition ({len(oxide_idx)} cols): {oxide_names}", flush=True)
    if len(other_idx):
        other_names = [feature_names[i] for i in other_idx]
        print(f"  Passthrough (non-oxide, untransformed/unperturbed, {len(other_idx)} cols): "
              f"{other_names}", flush=True)

    default_models = (bm.available_classification_models() if task == "classification"
                      else bm.available_regression_models())
    use_models = models if models else default_models
    n_classes = int(len(np.unique(y))) if task == "classification" else None

    split_variants = build_split_variants(task, X, y, groups, N_SPLITS, SEED)

    for feature_transform in FEATURE_TRANSFORMS:
        for data_module in DATA_MODULES:
            # Precompute (train, test) arrays for every (split_type, fold) --
            # independent of model, so this is done once and reused by every
            # model instead of re-transforming per model.
            fold_data: Dict[Tuple[str, int], Tuple] = {}
            for split_type, splits in split_variants:
                for split_id, (tr, te) in enumerate(splits, 1):
                    X_tr_raw, X_te_raw = X[tr], X[te]
                    y_tr, y_te = y[tr], y[te]

                    # Several oxide columns here are not-analyzed-in-every-study
                    # (e.g. dataset 19: K2O missing in 69% of rows, Cr2O3 in
                    # 44%) rather than true zeros. Mean-impute (fit on the
                    # train fold) BEFORE augmentation/closure, uniformly for
                    # all three feature_transform arms -- otherwise a single
                    # NaN oxide propagates through CLR/ILR's row sum and
                    # corrupts the whole row's log-ratio coordinates.
                    col_imputer = SimpleImputer(strategy="mean")
                    X_tr_imputed = col_imputer.fit_transform(X_tr_raw)
                    X_te_imputed = col_imputer.transform(X_te_raw)

                    X_tr_oxide, X_tr_other = X_tr_imputed[:, oxide_idx], X_tr_imputed[:, other_idx]
                    X_te_oxide, X_te_other = X_te_imputed[:, oxide_idx], X_te_imputed[:, other_idx]

                    if data_module == "augmented":
                        rel_err_vec = get_rel_err_vector(oxide_names, strict=True)
                        rng = np.random.RandomState(SEED + split_id)
                        X_tr_oxide_pool, y_tr_pool = perturb_with_repeats(
                            X_tr_oxide, y_tr, rel_err_vec, n_aug=N_AUG, rng=rng
                        )
                        n_repeat = X_tr_oxide_pool.shape[0] // max(X_tr_other.shape[0], 1)
                        X_tr_other_pool = np.tile(X_tr_other, (n_repeat, 1)) if len(other_idx) else X_tr_other
                    else:
                        X_tr_oxide_pool, y_tr_pool = X_tr_oxide, y_tr
                        X_tr_other_pool = X_tr_other

                    transformer = CompositionalTransformer(feature_transform).fit(X_tr_oxide_pool)
                    X_tr_oxide_t = transformer.transform(X_tr_oxide_pool)
                    X_te_oxide_t = transformer.transform(X_te_oxide)

                    if len(other_idx):
                        X_tr_t = np.hstack([X_tr_oxide_t, X_tr_other_pool])
                        X_te_t = np.hstack([X_te_oxide_t, X_te_other])
                    else:
                        X_tr_t, X_te_t = X_tr_oxide_t, X_te_oxide_t

                    fold_data[(split_type, split_id)] = (X_tr_t, y_tr_pool, X_te_t, y_te)

            for model_name in use_models:
                key = (stem, feature_transform, data_module, model_name)
                if key in completed:
                    continue

                if task == "classification":
                    est_factory = lambda name=model_name: bm.make_classifier(name, n_classes=n_classes)
                else:
                    est_factory = lambda name=model_name: bm.make_regressor(name)
                if est_factory() is None:
                    continue

                t0 = time.time()
                rows = []
                for (split_type, split_id), (X_tr_t, y_tr_pool, X_te_t, y_te) in fold_data.items():
                    step_name = "clf" if task == "classification" else "reg"
                    pipe = Pipeline([
                        ("impute", SimpleImputer(strategy="mean")),
                        (step_name, est_factory()),
                    ])
                    stage = "fit"
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            if task == "classification":
                                pipe, local_encoder = _fit_classifier_fold_safe(pipe, X_tr_t, y_tr_pool, model_name)
                                classes_override = local_encoder.classes_ if local_encoder is not None else None
                                stage = "score"
                                # Rare edge case, left as a known, accepted limitation rather
                                # than patched here: under grouped CV with very rare classes, a
                                # model can put its full probability mass on classes absent
                                # from this fold's test set; the shared bm.roc_auc_safe's
                                # zero-row guard (row_sums==0 -> denominator 1) then leaves a
                                # row summing to 0 rather than 1, which sklearn's multiclass
                                # roc_auc_score rejects. Fixing it would mean touching
                                # benchmark.py's shared metric function -- out of scope here;
                                # the outer except below just skips that one fold instead.
                                metrics = _score_classification(pipe, X_te_t, y_te, classes_override)
                            else:
                                pipe.fit(X_tr_t, y_tr_pool)
                                stage = "score"
                                metrics = _score_regression(pipe, X_te_t, y_te)
                        if not np.isfinite(metrics["score"]):
                            continue
                    except Exception as e:
                        print(f"  {stage.capitalize()} failed [{stem}/{feature_transform}/{data_module}/{model_name}] "
                              f"{split_type} split {split_id}: {e}", file=sys.stderr)
                        continue

                    rows.append({
                        "ds": stem, "task": task, "method": model_name,
                        "feature_transform": feature_transform, "data_module": data_module,
                        "split_type": split_type, "split_number": split_id,
                        **metrics,
                    })

                checkpoint_rows(rows, RESULTS_CSV)
                completed.add(key)
                mean_score = np.mean([r["score"] for r in rows]) if rows else float("nan")
                print(f"  [{feature_transform:4s}/{data_module:9s}] {model_name:14s} "
                      f"mean_score={mean_score:.4f} ({time.time() - t0:.1f}s)", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None,
                         help="Restrict to these dataset stems (default: all 20 core datasets, "
                              "auto-filtered by recognized-oxide-column count)")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Restrict to these model names (default: full zoo per task type)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = args.datasets if args.datasets else ALL_CORE_DATASETS
    print(f"Candidate datasets ({len(datasets)}): {datasets}", flush=True)
    if args.models:
        print(f"Model override: {args.models}", flush=True)

    completed = load_completed(RESULTS_CSV)
    if completed:
        print(f"Resuming: {len(completed)} (dataset, transform, data_module, model) "
              f"combinations already checkpointed.", flush=True)

    for stem in datasets:
        run_dataset(stem, args.models, completed)

    print(f"\nDone. Results in {RESULTS_CSV}")


if __name__ == "__main__":
    main()
