#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce Qiao et al.'s M1xM2xM3 thermobarometer benchmark, extended with
TabPFN2.5 / TabPFN3.0 / TabICL alongside their own ExtraTrees / CatBoost /
Stacking.

Protocol (reimplemented independently from the cloned, LICENSE-less companion
repo foxsplendid/ml-thermobarometer-benchmark -- see data/PROVENANCE.md):

  1. Fixed test set: one row per populated P-T grid bin (`pt_binning.py`),
     computed once from the Liquid feature set, shared across every experiment.
  2. For every (group, algorithm, feature_set, target in {T, P}):
       - 10-fold StratifiedKFold on the training pool, stratified by P-T bin
         label -> CV RMSE/MAE/MBE/R2 (mean +/- std across folds).
       - One model fit on the *whole* training pool, evaluated on the fixed
         test set -> Test RMSE/MAE/MBE/R2.
  3. Paired t-test (per-fold RMSE) of `augmented` vs `raw`, per algorithm.

Usage:
    python run_reproduction.py --test     # quick smoke run (2 folds, 2 groups)
    python run_reproduction.py            # full 24-experiment-per-feature-set matrix
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
for p in (str(HERE), str(PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pt_binning import compute_pt_edges, assign_pt_bins, select_test_indices
from data_modules import get_data_module
from correction import get_correction
from models import build_model, fit_model, ALL_ALGORITHMS

# ---------------------------------------------------------------------------
DATA_PATH = HERE / "data" / "input.csv"
RESULTS_DIR = HERE / "results"

FEATURE_SETS = {
    "NoLiquid": [
        "SiO2.cpx", "TiO2.cpx", "Al2O3.cpx", "Cr2O3.cpx",
        "FeO.cpx", "MgO.cpx", "MnO.cpx", "CaO.cpx", "Na2O.cpx",
    ],
    "Liquid": [
        "SiO2.cpx", "TiO2.cpx", "Al2O3.cpx", "Cr2O3.cpx",
        "FeO.cpx", "MgO.cpx", "MnO.cpx", "CaO.cpx", "Na2O.cpx",
        "SiO2.liq", "TiO2.liq", "Al2O3.liq", "FeO.liq",
        "MgO.liq", "MnO.liq", "CaO.liq", "Na2O.liq", "K2O.liq",
    ],
}
TARGET_T, TARGET_P = "T", "P"
N_SPLITS_FULL = 10
N_AUG = 15
BASE_SEED = 42
P_SEED_OFFSET = 1000

OWN_ALGORITHMS = ["ert", "catboost", "stacking"]
NEW_ALGORITHMS = ["tabpfn2.5", "tabpfn3.0", "tabicl"]
GROUPS = [
    ("G1", "raw", "none"),
    ("G2", "balanced", "none"),
    ("G3", "augmented", "none"),
    ("G4", "augmented", "segmented"),
]

ALGO_DISPLAY = {
    "ert": "ExtraTrees", "catboost": "CatBoost", "stacking": "Stacking",
    "tabpfn2.5": "TabPFN2.5", "tabpfn3.0": "TabPFN3.0", "tabicl": "TabICL",
}


def build_experiment_list() -> List[Dict]:
    """(exp_num, group_key, data_arm, corr_arm, algorithm) for all 24 combos."""
    experiments = []
    exp_num = 1
    for algos in (OWN_ALGORITHMS, NEW_ALGORITHMS):
        for group_key, data_arm, corr_arm in GROUPS:
            for algo in algos:
                experiments.append({
                    "exp_num": exp_num, "group": group_key,
                    "data_arm": data_arm, "corr_arm": corr_arm, "algorithm": algo,
                })
                exp_num += 1
    # Reorder to group-major (G1..G4), matching Table S1's own row order,
    # while keeping the exp_num assigned above (own algos first: 1-12, new: 13-24).
    experiments.sort(key=lambda e: (["G1", "G2", "G3", "G4"].index(e["group"]),
                                     (OWN_ALGORITHMS + NEW_ALGORITHMS).index(e["algorithm"])))
    return experiments


def load_data(feature_set: str):
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    drop_cols = [c for c in df.columns if "Unnamed:" in c or "﻿" in c or c.lower().endswith("index")]
    df = df.drop(columns=drop_cols, errors="ignore")

    feature_cols = FEATURE_SETS[feature_set]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    X = df[feature_cols].values.astype(np.float64)
    y_T = df[TARGET_T].values.astype(np.float64)
    y_P = df[TARGET_P].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0)
    return X, y_T, y_P


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mbe = float(np.mean(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "mbe": mbe, "r2": r2}


def run_one_target(
    X_train_pool: np.ndarray,
    y_train_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    stratify_labels: np.ndarray,
    feature_names: List[str],
    data_arm: str,
    corr_arm: str,
    algorithm: str,
    target_seed: int,
    n_splits: int,
) -> Dict[str, float]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=target_seed)

    oof_pred_raw = np.full(len(y_train_pool), np.nan)
    fold_rmse: List[float] = []
    fold_mae: List[float] = []
    fold_mbe: List[float] = []
    fold_r2: List[float] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splitter.split(X_train_pool, stratify_labels)):
        fold_seed = target_seed + fold_idx
        X_tr, y_tr = X_train_pool[tr_idx], y_train_pool[tr_idx]
        X_val, y_val = X_train_pool[val_idx], y_train_pool[val_idx]

        dm = get_data_module(data_arm, n_aug=N_AUG, random_seed=fold_seed)
        X2, y2, weights, state = dm.fit_transform(X_tr, y_tr, feature_names=feature_names, fold_seed=fold_seed)

        model = build_model(algorithm, random_seed=fold_seed)
        fit_model(model, X2, y2, weights, algorithm)

        X_val_scaled = dm.transform(X_val, state)
        y_pred_raw = model.predict(X_val_scaled)
        oof_pred_raw[val_idx] = y_pred_raw

    corr_module = get_correction(corr_arm)
    corr_model = corr_module.fit(y_train_pool, oof_pred_raw)

    # Per-fold corrected metrics (re-split identically to recover val_idx per fold)
    for fold_idx, (tr_idx, val_idx) in enumerate(splitter.split(X_train_pool, stratify_labels)):
        y_val = y_train_pool[val_idx]
        y_pred_corr = corr_module.apply(corr_model, oof_pred_raw[val_idx])
        m = compute_metrics(y_val, y_pred_corr)
        fold_rmse.append(m["rmse"]); fold_mae.append(m["mae"])
        fold_mbe.append(m["mbe"]); fold_r2.append(m["r2"])

    # Full-training-pool fit -> fixed test set, corrected with the CV-derived
    # correction model (matches the source protocol: the correction model is
    # never refit on the full-pool predictions, only reused).
    dm_full = get_data_module(data_arm, n_aug=N_AUG, random_seed=target_seed)
    X2_full, y2_full, w_full, state_full = dm_full.fit_transform(
        X_train_pool, y_train_pool, feature_names=feature_names, fold_seed=target_seed
    )
    model_full = build_model(algorithm, random_seed=target_seed)
    fit_model(model_full, X2_full, y2_full, w_full, algorithm)
    X_test_scaled = dm_full.transform(X_test, state_full)
    y_test_pred_raw = model_full.predict(X_test_scaled)
    y_test_pred_corr = corr_module.apply(corr_model, y_test_pred_raw)
    test_metrics = compute_metrics(y_test, y_test_pred_corr)

    return {
        "cv_rmse_mean": np.mean(fold_rmse), "cv_rmse_std": np.std(fold_rmse, ddof=1),
        "cv_mae_mean": np.mean(fold_mae), "cv_mae_std": np.std(fold_mae, ddof=1),
        "cv_mbe_mean": np.mean(fold_mbe), "cv_mbe_std": np.std(fold_mbe, ddof=1),
        "cv_r2_mean": np.mean(fold_r2),
        "test_rmse": test_metrics["rmse"], "test_mae": test_metrics["mae"],
        "test_mbe": test_metrics["mbe"], "test_r2": test_metrics["r2"],
        "fold_rmse": fold_rmse,
    }


def run_feature_set(feature_set: str, experiments: List[Dict], n_splits: int,
                     verbose: bool = True, subsample: Optional[int] = None,
                     checkpoint_path: Optional[Path] = None) -> pd.DataFrame:
    print(f"\n{'=' * 70}\nFeature set: {feature_set}\n{'=' * 70}", flush=True)
    X, y_T, y_P = load_data(feature_set)

    # Fixed test set is computed once, from the Liquid feature set, and the
    # resulting row indices are reused positionally for every feature set
    # (rows are in identical order across feature sets -- same source df).
    X_liquid, y_T_liquid, y_P_liquid = load_data("Liquid")
    bins = compute_pt_edges(y_T_liquid, y_P_liquid)
    tp_bins = assign_pt_bins(y_T_liquid, y_P_liquid, bins)
    test_idx = select_test_indices(tp_bins, random_state=BASE_SEED)
    train_mask = np.ones(len(X), dtype=bool)
    train_mask[test_idx] = False
    train_idx = np.where(train_mask)[0]
    tp_bins_train = tp_bins[train_idx]

    if subsample is not None and subsample < len(train_idx):
        # --test-only speed-up: shrink the *rows* processed, not the protocol
        # itself, purely to make wiring checks (esp. CPU TabPFN/TabICL) fast.
        rng = np.random.RandomState(BASE_SEED)
        keep = rng.choice(len(train_idx), size=subsample, replace=False)
        train_idx = train_idx[keep]
        tp_bins_train = tp_bins_train[keep]
        keep_test = rng.choice(len(test_idx), size=min(subsample // 4, len(test_idx)), replace=False)
        test_idx = test_idx[keep_test]

    print(f"  Train pool: {len(train_idx)}, fixed test set: {len(test_idx)} "
          f"({len(np.unique(tp_bins))} populated P-T bins)", flush=True)

    feature_names = FEATURE_SETS[feature_set]
    X_train_pool, X_test = X[train_idx], X[test_idx]

    # Resume support: a killed/slow job (esp. Stacking's nested CV, or
    # CPU-only TabPFN/TabICL) shouldn't have to recompute already-finished
    # experiment rows -- checkpoint after EVERY row, not just at the end.
    rows: List[Dict] = []
    done_exp_nums = set()
    if checkpoint_path is not None and checkpoint_path.exists():
        existing = pd.read_pickle(checkpoint_path)
        rows = existing.to_dict("records")
        done_exp_nums = set(existing["exp_num"])
        if done_exp_nums:
            print(f"  Resuming: {len(done_exp_nums)} experiment(s) already checkpointed.", flush=True)

    for exp in experiments:
        if exp["exp_num"] in done_exp_nums:
            print(f"  [{exp['exp_num']:02d}] {exp['group']} {ALGO_DISPLAY[exp['algorithm']]:10s} "
                  f"-- already checkpointed, skipping", flush=True)
            continue

        row = {
            "exp_num": exp["exp_num"], "group": exp["group"],
            "algorithm": ALGO_DISPLAY[exp["algorithm"]], "feature_set": feature_set,
            "data_arm": exp["data_arm"], "corr_arm": exp["corr_arm"],
        }
        t0 = time.time()
        for target_name, y_full in ((TARGET_T, y_T), (TARGET_P, y_P)):
            target_seed = BASE_SEED + (P_SEED_OFFSET if target_name == TARGET_P else 0)
            y_train_pool, y_test = y_full[train_idx], y_full[test_idx]

            result = run_one_target(
                X_train_pool, y_train_pool, X_test, y_test, tp_bins_train,
                feature_names, exp["data_arm"], exp["corr_arm"], exp["algorithm"],
                target_seed, n_splits,
            )
            for k, v in result.items():
                row[f"{target_name}_{k}"] = v

        rows.append(row)
        if verbose:
            print(f"  [{exp['exp_num']:02d}] {exp['group']} {ALGO_DISPLAY[exp['algorithm']]:10s} "
                  f"T_cv_rmse={row['T_cv_rmse_mean']:.2f} P_cv_rmse={row['P_cv_rmse_mean']:.3f} "
                  f"({time.time() - t0:.1f}s)", flush=True)

        if checkpoint_path is not None:
            pd.DataFrame(rows).to_pickle(checkpoint_path)

    return pd.DataFrame(rows)


def build_table_s1(experiments: List[Dict]) -> pd.DataFrame:
    rows = []
    for fset_suffix, fset_name in (("a", "NoLiquid"), ("b", "Liquid")):
        for exp in experiments:
            rows.append({
                "Model ID": f"E{exp['exp_num']:02d}{fset_suffix}",
                "Data File ID": f"E{exp['exp_num']:02d}_{exp['algorithm']}_{exp['data_arm']}_{exp['corr_arm']}_"
                                f"{'noliq' if fset_name == 'NoLiquid' else 'liq'}",
                "Group": exp["group"],
                "M1 Data Processing": exp["data_arm"].capitalize(),
                "M2 Algorithm": ALGO_DISPLAY[exp["algorithm"]],
                "M3 Post-processing": "None" if exp["corr_arm"] == "none" else "Segmented",
                "Feature Set": fset_name,
            })
    return pd.DataFrame(rows)


def fmt_mean_std(mean: float, std: float, decimals: int = 2) -> str:
    return f"{mean:.{decimals}f}±{std:.{decimals}f}"


def render_table_s2(df: pd.DataFrame, feature_set: str, suffix: str) -> str:
    sub = df[df["feature_set"] == feature_set].sort_values("exp_num")
    lines = [f"### ({suffix}) {feature_set}\n"]
    header = ("| Model ID | Group | Algorithm | CV T RMSE (°C) | T MAE | T MBE | T R² mean | "
              "Test T RMSE | CV P RMSE (kbar) | P MAE | P MBE | P R² mean | Test P RMSE |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)
    for _, r in sub.iterrows():
        model_id = f"E{r['exp_num']:02d}{suffix}"
        lines.append(
            f"| {model_id} | {r['group']} | {r['algorithm']} | "
            f"{fmt_mean_std(r['T_cv_rmse_mean'], r['T_cv_rmse_std'])} | {r['T_cv_mae_mean']:.2f} | "
            f"{fmt_mean_std(r['T_cv_mbe_mean'], r['T_cv_mbe_std'])} | {r['T_cv_r2_mean']:.3f} | "
            f"{r['T_test_rmse']:.2f} | "
            f"{fmt_mean_std(r['P_cv_rmse_mean'], r['P_cv_rmse_std'])} | {r['P_cv_mae_mean']:.2f} | "
            f"{fmt_mean_std(r['P_cv_mbe_mean'], r['P_cv_mbe_std'])} | {r['P_cv_r2_mean']:.3f} | "
            f"{r['P_test_rmse']:.2f} |"
        )
    return "\n".join(lines)


def paired_ttest_augmented_vs_raw(all_results: pd.DataFrame) -> pd.DataFrame:
    """Paired t-test (per-fold RMSE) of augmented (G3) vs raw (G1), per algorithm/feature_set/target."""
    rows = []
    for feature_set in all_results["feature_set"].unique():
        sub = all_results[all_results["feature_set"] == feature_set]
        for algo in sub["algorithm"].unique():
            algo_rows = sub[sub["algorithm"] == algo]
            raw_row = algo_rows[algo_rows["group"] == "G1"]
            aug_row = algo_rows[algo_rows["group"] == "G3"]
            if raw_row.empty or aug_row.empty:
                continue
            raw_row, aug_row = raw_row.iloc[0], aug_row.iloc[0]
            for target in (TARGET_T, TARGET_P):
                raw_folds = np.asarray(raw_row[f"{target}_fold_rmse"])
                aug_folds = np.asarray(aug_row[f"{target}_fold_rmse"])
                if len(raw_folds) != len(aug_folds) or len(raw_folds) < 2:
                    continue
                t_stat, p_val = stats.ttest_rel(aug_folds, raw_folds)
                pct_change = (aug_folds.mean() - raw_folds.mean()) / raw_folds.mean() * 100
                rows.append({
                    "feature_set": feature_set, "algorithm": algo, "target": target,
                    "raw_rmse_mean": raw_folds.mean(), "augmented_rmse_mean": aug_folds.mean(),
                    "pct_change": pct_change, "t_stat": t_stat, "p_value": p_val,
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Qiao et al. reproduction + TabPFN/TabICL extension")
    parser.add_argument("--test", action="store_true", help="Quick smoke run: 2 folds, first 2 groups only")
    parser.add_argument("--algorithms", nargs="+", default=None, help="Restrict to these algorithm keys")
    parser.add_argument("--groups", nargs="+", default=None, help="Restrict to these group keys (G1-G4)")
    parser.add_argument("--subsample", type=int, default=None,
                         help="Row-subsample the training pool (--test default: 150) -- wiring checks only")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    experiments = build_experiment_list()
    if args.algorithms:
        experiments = [e for e in experiments if e["algorithm"] in args.algorithms]
    if args.groups:
        experiments = [e for e in experiments if e["group"] in args.groups]
    n_splits = N_SPLITS_FULL
    subsample = args.subsample
    if args.test:
        experiments = [e for e in experiments if e["group"] in ("G1", "G3")]
        n_splits = 2
        if subsample is None:
            subsample = 150
        print(f"*** --test mode: {len(experiments)} experiments, n_splits={n_splits}, "
              f"subsample={subsample} ***")

    out_prefix = "test_" if args.test else ""

    all_results = []
    for feature_set in FEATURE_SETS:
        checkpoint_path = RESULTS_DIR / f"{out_prefix}checkpoint_{feature_set}.pkl"
        run_feature_set(feature_set, experiments, n_splits=n_splits, subsample=subsample,
                         checkpoint_path=checkpoint_path)
        # Reload the FULL checkpoint (may include algorithms computed in a
        # prior invocation of this script) so final tables always reflect
        # everything checkpointed so far, not just this invocation's subset.
        all_results.append(pd.read_pickle(checkpoint_path))
    all_results = pd.concat(all_results, ignore_index=True)

    csv_cols = [c for c in all_results.columns if not c.endswith("_fold_rmse")]
    all_results[csv_cols].to_csv(RESULTS_DIR / f"{out_prefix}metrics_summary.csv", index=False)

    table_s1 = build_table_s1(build_experiment_list())
    table_s1.to_csv(RESULTS_DIR / f"{out_prefix}table_s1_configs.csv", index=False)

    with open(RESULTS_DIR / f"{out_prefix}table_s2_metrics.md", "w") as f:
        f.write("# Table S2. Comprehensive summary of experimental performance metrics\n\n")
        f.write(render_table_s2(all_results, "NoLiquid", "a"))
        f.write("\n\n")
        f.write(render_table_s2(all_results, "Liquid", "b"))
        f.write("\n")

    ttest_df = paired_ttest_augmented_vs_raw(all_results)
    ttest_df.to_csv(RESULTS_DIR / f"{out_prefix}augmented_vs_raw_ttest.csv", index=False)

    print(f"\nWrote results to {RESULTS_DIR}/")
    print("\nAugmented vs. raw (paired t-test, per-fold RMSE):")
    print(ttest_df.to_string(index=False))


if __name__ == "__main__":
    main()
