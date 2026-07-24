#!/usr/bin/env python3
"""
Combined Classification and Regression Benchmark

Evaluates all datasets in the all_real_datasets directory.
Includes sanity checks to ensure identical data splits across models.

For regression, we use negative RMSE so higher is better (compatible with classification metrics).
"""

from __future__ import annotations
import sys, warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch, gc
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import (
    StratifiedKFold, KFold, StratifiedGroupKFold, GroupKFold, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.impute import SimpleImputer

# Classification models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Regression models
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

# Dataset configuration from config.py.
#   * TARGET_COLUMNS: maps dataset name -> target column name.
#     (also accepts TARGETS / DATASET_TARGETS / config)
#   * EXCLUDE_COLUMNS: maps dataset name -> list of feature columns to drop.
#     (also accepts EXCLUDED_COLUMNS / DROP_COLUMNS)
try:
    import config as _cfg
    TARGET_COLUMNS = (
        getattr(_cfg, "TARGET_COLUMNS", None)
        or getattr(_cfg, "TARGETS", None)
        or getattr(_cfg, "DATASET_TARGETS", None)
        or getattr(_cfg, "config", None)
        or {}
    )
    if not isinstance(TARGET_COLUMNS, dict):
        print(
            "config.py found but no target-mapping dict "
            "(TARGET_COLUMNS/TARGETS/DATASET_TARGETS/config); falling back to last column.",
            file=sys.stderr,
        )
        TARGET_COLUMNS = {}

    EXCLUDE_COLUMNS = (
        getattr(_cfg, "EXCLUDE_COLUMNS", None)
        or getattr(_cfg, "EXCLUDED_COLUMNS", None)
        or getattr(_cfg, "DROP_COLUMNS", None)
        or {}
    )
    if not isinstance(EXCLUDE_COLUMNS, dict):
        print(
            "config.py found but EXCLUDE_COLUMNS is not a dict; "
            "no columns will be excluded.",
            file=sys.stderr,
        )
        EXCLUDE_COLUMNS = {}

    # GROUP_COLUMNS: maps dataset -> group-key column name, for
    # GroupKFold/StratifiedGroupKFold. Datasets without an entry get random
    # (non-grouped) CV only.
    GROUP_COLUMNS = getattr(_cfg, "GROUP_COLUMNS", None) or {}
    if not isinstance(GROUP_COLUMNS, dict):
        print("config.py found but GROUP_COLUMNS is not a dict; no grouped CV "
              "will be run.", file=sys.stderr)
        GROUP_COLUMNS = {}

    # BENCHMARK_STATUS: maps dataset (or dataset family) -> a caution/exclusion
    # note. Values starting with "EXCLUDE" cause the dataset to be skipped.
    BENCHMARK_STATUS = getattr(_cfg, "BENCHMARK_STATUS", None) or {}
    if not isinstance(BENCHMARK_STATUS, dict):
        print("config.py found but BENCHMARK_STATUS is not a dict; ignoring.",
              file=sys.stderr)
        BENCHMARK_STATUS = {}
except Exception as e:
    TARGET_COLUMNS = {}
    EXCLUDE_COLUMNS = {}
    GROUP_COLUMNS = {}
    BENCHMARK_STATUS = {}
    print(f"config.py not available ({e}); falling back to last column for targets "
          f"and no column exclusions.", file=sys.stderr)

# Optional backends
HAVE_XGB = True
try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception as e:
    HAVE_XGB = False
    print("XGBoost not available:", e, file=sys.stderr)

HAVE_LIGHTGBM = True
try:
    import lightgbm as lgb
except Exception as e:
    HAVE_LIGHTGBM = False
    print("LightGBM not available:", e, file=sys.stderr)

HAVE_CATBOOST = True
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception as e:
    HAVE_CATBOOST = False
    print("CatBoost not available:", e, file=sys.stderr)

HAVE_TABPFNv2 = False
HAVE_TABPFN = True      # TabPFN 2.5
HAVE_TABPFN3 = True     # TabPFN 3.0
HAVE_REAL_TABPFN = False
try:
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn_extensions.many_class import ManyClassClassifier
    from tabpfn.constants import ModelVersion
    # Version pinning requires the specific enum members to exist in the
    # installed tabpfn build. TabPFN-3 is the package default from v8.x on;
    # older installs may lack ModelVersion.V3 (and very old ones V2_5).
    HAVE_TABPFN = hasattr(ModelVersion, "V2_5")
    HAVE_TABPFN3 = hasattr(ModelVersion, "V3")
    if not HAVE_TABPFN:
        print("Installed tabpfn has no ModelVersion.V2_5; TabPFN2.5 disabled.", file=sys.stderr)
    if not HAVE_TABPFN3:
        print("Installed tabpfn has no ModelVersion.V3; TabPFN3.0 disabled. "
              "Upgrade with `pip install -U tabpfn`.", file=sys.stderr)
except Exception as e:
    HAVE_TABPFNv2 = False
    HAVE_TABPFN = False
    HAVE_TABPFN3 = False
    HAVE_REAL_TABPFN = False
    print("TabPFN not available:", e, file=sys.stderr)

HAVE_TABICL = True
try:
    from tabicl import TabICLClassifier, TabICLRegressor
    # Unlike TabPFN, TabICL handles high class cardinality natively
    # (support_many_classes=True by default) — no ManyClassClassifier wrapper
    # needed. It also handles missing values internally, like TabPFN.
except Exception as e:
    HAVE_TABICL = False
    print("TabICL not available:", e, file=sys.stderr)

# TabPFN native multi-class limits (above these, wrap with ManyClassClassifier).
TABPFN25_MAX_CLASSES = 10
TABPFN3_MAX_CLASSES = 160

# Configuration
DATA_DIR = Path("/work/dlclarge1/guptaa-geochem/geochem-benchmark/geochem-benchmark-datasets/")
# Spectral track (Raman): separate modality from the compositional core, run
# and reported independently. See BENCHMARK_STATUS in config.py for caveats
# (TabPFN many-class slowdown risk, MLROD license).
SPECTRAL_DATA_DIR = Path("/work/dlclarge1/guptaa-geochem/geochem-benchmark/geochem-benchmark-datasets-spectral/")
OUT_DIR = Path("/work/dlclarge1/guptaa-geochem/geochem-benchmark/results/")


# -----------------------
# Target column resolution
# -----------------------

def resolve_target_column(p: Path, df: pd.DataFrame) -> str:
    """
    Resolve the target column for a dataset using the config mapping.

    Lookup order on TARGET_COLUMNS: file stem (e.g. 'foo'), then full file
    name (e.g. 'foo.csv'). If neither is present, fall back to the last
    column (the previous default behaviour) with a warning.

    Raises KeyError if the configured target name is not actually a column
    in the dataframe, so misconfigurations are caught loudly rather than
    silently using the wrong target.
    """
    target = TARGET_COLUMNS.get(p.stem, TARGET_COLUMNS.get(p.name))
    if target is None:
        target = df.columns[-1]
        print(
            f"  No target configured for '{p.stem}' in config.py; "
            f"falling back to last column '{target}'."
        )
        return target

    if target not in df.columns:
        raise KeyError(
            f"Configured target column '{target}' for dataset '{p.stem}' "
            f"not found in CSV. Available columns: {list(df.columns)}"
        )
    print(f"  Using configured target column '{target}' for '{p.stem}'.")
    return target


def resolve_excluded_columns(p: Path, columns) -> List[str]:
    """
    Resolve the list of feature columns to exclude for a dataset using the
    EXCLUDE_COLUMNS config mapping.

    Lookup order on EXCLUDE_COLUMNS: file stem (e.g. 'foo'), then full file
    name (e.g. 'foo.csv'). A single string is accepted and treated as a
    one-element list.

    Returns the subset of configured columns that actually exist in the
    dataframe. Columns listed in config but not present in the CSV are
    reported and skipped rather than raising (so a config shared across a
    varying set of datasets doesn't crash the run).
    """
    excluded = EXCLUDE_COLUMNS.get(p.stem, EXCLUDE_COLUMNS.get(p.name))
    if not excluded:
        return []

    if isinstance(excluded, str):
        excluded = [excluded]
    excluded = list(excluded)

    present = [c for c in excluded if c in columns]
    missing = [c for c in excluded if c not in columns]
    if missing:
        print(
            f"  Warning: configured excluded columns not found in '{p.stem}' "
            f"(skipped): {missing}"
        )
    if present:
        print(f"  Excluding {len(present)} configured column(s) from '{p.stem}': {present}")
    return present


def resolve_group_column(p: Path, columns) -> str | None:
    """
    Resolve the group-key column for a dataset using the GROUP_COLUMNS config
    mapping (lookup order: file stem, then full file name).

    Returns None if no group key is configured, or if the configured column
    is not actually present in the dataframe (reported as a warning rather
    than raising, so a shared config doesn't crash a run over one dataset).
    """
    group_col = GROUP_COLUMNS.get(p.stem, GROUP_COLUMNS.get(p.name))
    if group_col is None:
        return None
    if group_col not in columns:
        print(f"  Warning: configured group column '{group_col}' for '{p.stem}' "
              f"not found in CSV; grouped CV will be skipped for this dataset.")
        return None
    print(f"  Using group column '{group_col}' for '{p.stem}' (GroupKFold).")
    return group_col


def resolve_benchmark_status(p: Path) -> str | None:
    """Look up an advisory/exclusion note for this dataset from BENCHMARK_STATUS."""
    return BENCHMARK_STATUS.get(p.stem, BENCHMARK_STATUS.get(p.name))

# -----------------------
# Estimator factories
# -----------------------

def _build_tabpfn(cls, version):
    """
    Instantiate a TabPFN estimator (classifier or regressor) pinned to a
    specific ModelVersion.

    Version pinning matters because TabPFN-3 is the package default from v8.x
    onward: a bare TabPFNClassifier()/TabPFNRegressor() would silently give
    3.0, so both 2.5 and 3.0 must be requested explicitly to compare them.

    Config knobs (device / random_state / fit_mode / memory_saving_mode /
    ignore_pretraining_limits) are forwarded to create_default_for_version,
    which passes them through to the constructor.
    """
    return cls.create_default_for_version(
        version,
        device=("cuda" if torch.cuda.is_available() else "cpu"),
        random_state=42,
        ignore_pretraining_limits=True,
        fit_mode="low_memory",
        memory_saving_mode=True,
    )


def make_classifier(name: str, n_classes: int | None = None):
    if name == "LogReg":
        return LogisticRegression(random_state=42, n_jobs=-1)
    if name == "KNN":
        return KNeighborsClassifier(n_jobs=-1)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=42, n_jobs=-1)
    if name == "SVM":
        return SVC(probability=True, random_state=42)
    if name == "MLP":
        return MLPClassifier(random_state=42)
    if name == "XGBoost" and HAVE_XGB:
        return XGBClassifier(random_state=42, verbose=-1, n_jobs=-1)
    if name == "LightGBM" and HAVE_LIGHTGBM:
        return lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1)
    if name == "CatBoost" and HAVE_CATBOOST:
        return CatBoostClassifier(random_state=42, verbose=False, thread_count=-1)
    if name == "TabPFNv2" and HAVE_TABPFNv2:
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, ignore_pretraining_limits=True)
    if name == "TabPFN2.5" and HAVE_TABPFN:
        clf = _build_tabpfn(TabPFNClassifier, ModelVersion.V2_5)
        # TabPFN-2.5 natively supports up to TABPFN25_MAX_CLASSES classes;
        # wrap beyond that with the many-class extension.
        if n_classes is not None and n_classes > TABPFN25_MAX_CLASSES:
            return ManyClassClassifier(
                estimator=clf,
                alphabet_size=TABPFN25_MAX_CLASSES,
                n_estimators_redundancy=4,  # Increase redundancy for better stability
                random_state=42,
            )
        return clf
    if name == "TabPFN3.0" and HAVE_TABPFN3:
        clf = _build_tabpfn(TabPFNClassifier, ModelVersion.V3)
        # TabPFN-3 handles many-class natively up to TABPFN3_MAX_CLASSES;
        # only wrap for higher-cardinality targets.
        if n_classes is not None and n_classes > TABPFN3_MAX_CLASSES:
            return ManyClassClassifier(
                estimator=clf,
                alphabet_size=TABPFN3_MAX_CLASSES,
                n_estimators_redundancy=4,
                random_state=42,
            )
        return clf
    if name == "TabICL" and HAVE_TABICL:
        # support_many_classes=True (default) handles high cardinality
        # natively -- no external many-class wrapper needed.
        return TabICLClassifier(
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            random_state=42,
            n_jobs=-1,
        )
    return None

def make_regressor(name: str):
    if name == "LinReg":
        return LinearRegression(n_jobs=-1)
    if name == "KNN":
        return KNeighborsRegressor(n_jobs=-1)
    if name == "RandomForest":
        return RandomForestRegressor(random_state=42, n_jobs=-1)
    if name == "SVR":
        return SVR()
    if name == "MLP":
        return MLPRegressor(random_state=42)
    if name == "XGBoost" and HAVE_XGB:
        return XGBRegressor(random_state=42, verbosity=0, n_jobs=-1)
    if name == "LightGBM" and HAVE_LIGHTGBM:
        return lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1)
    if name == "CatBoost" and HAVE_CATBOOST:
        return CatBoostRegressor(random_state=42, verbose=False, thread_count=-1)
    if name == "TabPFNv2" and HAVE_TABPFNv2:
        return TabPFNRegressor.create_default_for_version(ModelVersion.V2, ignore_pretraining_limits=True)
    if name == "TabPFN2.5" and HAVE_TABPFN:
        return _build_tabpfn(TabPFNRegressor, ModelVersion.V2_5)
    if name == "TabPFN3.0" and HAVE_TABPFN3:
        return _build_tabpfn(TabPFNRegressor, ModelVersion.V3)
    if name == "TabICL" and HAVE_TABICL:
        return TabICLRegressor(
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            random_state=42,
            n_jobs=-1,
        )
    return None

def available_classification_models() -> List[str]:
    names = ["LogReg", "RandomForest", "SVM", "MLP"]
    if HAVE_XGB: names.append("XGBoost")
    if HAVE_LIGHTGBM: names.append("LightGBM")
    if HAVE_CATBOOST: names.append("CatBoost")
    if HAVE_TABPFNv2: names.append("TabPFNv2")
    if HAVE_TABPFN: names.append("TabPFN2.5")
    if HAVE_TABPFN3: names.append("TabPFN3.0")
    if HAVE_REAL_TABPFN: names.append("RealTabPFN")
    if HAVE_TABICL: names.append("TabICL")
    return names

def available_regression_models() -> List[str]:
    names = ["LinReg", "RandomForest", "MLP", "SVR"]
    if HAVE_XGB: names.append("XGBoost")
    if HAVE_LIGHTGBM: names.append("LightGBM")
    if HAVE_CATBOOST: names.append("CatBoost")
    if HAVE_TABPFNv2: names.append("TabPFNv2")
    if HAVE_TABPFN: names.append("TabPFN2.5")
    if HAVE_TABPFN3: names.append("TabPFN3.0")
    if HAVE_REAL_TABPFN: names.append("RealTabPFN")
    if HAVE_TABICL: names.append("TabICL")
    return names

# -----------------------
# Preprocessor builders
# -----------------------

def build_preprocessor_for_tabpfn():
    """TabPFN2.5 preprocessing: categorical OrdinalEncode only, numeric passthrough."""
    categorical = Pipeline(steps=[
        ("ord", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.float32
        ))
    ])
    categorical_selector = make_column_selector(
        dtype_include=["object", "category", "bool", "boolean", "string", pd.StringDtype]
    )
    return make_column_transformer(
        (categorical, categorical_selector),
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

def build_preprocessor_for_others(
    numeric_strategy: str = "mean",
    numeric_constant: float = 0.0,
    cat_missing_token: str = "__MISSING__",
):
    """Others: categorical impute + OrdinalEncode, numeric impute."""
    if numeric_strategy not in {"mean", "constant"}:
        raise ValueError("numeric_strategy must be 'mean' or 'constant'.")
    
    numeric_imputer = (
        SimpleImputer(strategy="mean")
        if numeric_strategy == "mean"
        else SimpleImputer(strategy="constant", fill_value=numeric_constant)
    )
    
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=cat_missing_token)),
        ("ord", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.float32
        )),
    ])
    
    numeric = Pipeline(steps=[("imputer", numeric_imputer)])
    
    categorical_selector = make_column_selector(
        dtype_include=["object", "category", "bool", "boolean", "string", pd.StringDtype]
    )
    
    return make_column_transformer(
        (categorical, categorical_selector),
        (numeric, make_column_selector(dtype_include=[np.number])),
        remainder="drop",
        verbose_feature_names_out=False,
    )

# -----------------------
# Metrics
# -----------------------

def roc_auc_safe(y_true, proba, model_classes=None) -> float:
    """
    ROC-AUC, robust to a fold with incomplete class coverage — which grouped
    CV can produce whenever a class is tied to very few groups (e.g. a
    volcano sampled in only one eruption: that eruption/group must go
    entirely to train or entirely to test, so the class can never appear on
    both sides no matter which group-respecting splitter is used).

    Rows whose true label the model never saw in training are dropped (no
    probability column exists for them — they cannot be scored). The metric
    is then computed over whichever known classes remain represented, rather
    than discarding the whole fold outright.
    """
    y_true = np.asarray(y_true)
    if model_classes is None:
        model_classes = np.arange(proba.shape[1])
    model_classes = np.asarray(model_classes)

    if proba.ndim == 2 and proba.shape[1] == 2:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, proba[:, 1]))

    known_mask = np.isin(y_true, model_classes)
    y_eval, proba_eval = y_true[known_mask], proba[known_mask]
    present = np.unique(y_eval)
    if len(present) < 2:
        return float("nan")
    if len(present) < len(model_classes):
        idx = [int(np.where(model_classes == c)[0][0]) for c in present]
        proba_eval = proba_eval[:, idx]
        row_sums = proba_eval.sum(axis=1, keepdims=True)
        proba_eval = proba_eval / np.where(row_sums == 0, 1, row_sums)
    return float(roc_auc_score(y_eval, proba_eval, multi_class="ovr", average="weighted", labels=present))

def predict_proba_safe(clf: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Returns (proba, classes_) — classes_ gives the class label each proba column
    corresponds to, needed by roc_auc_safe to handle incomplete-class-coverage folds."""
    est = clf.named_steps["clf"]
    if hasattr(est, "predict_proba"):
        proba = clf.predict_proba(X)
        classes = getattr(est, "classes_", np.arange(proba.shape[1]))
        return proba, np.asarray(classes)
    if hasattr(est, "decision_function"):
        dec = clf.decision_function(X)
        classes = getattr(est, "classes_", None)
        if dec.ndim == 1:
            p1 = 1.0 / (1.0 + np.exp(-dec))
            proba = np.vstack([1 - p1, p1]).T
            return proba, np.asarray(classes if classes is not None else [0, 1])
        e = np.exp(dec - dec.max(axis=1, keepdims=True))
        proba = e / e.sum(axis=1, keepdims=True)
        return proba, np.asarray(classes if classes is not None else np.arange(proba.shape[1]))
    raise RuntimeError(f"{est.__class__.__name__} cannot produce probabilities.")

def rmse_safe(y_true, y_pred) -> float:
    return float(root_mean_squared_error(y_true, y_pred))

# -----------------------
# Evaluation functions
# -----------------------

def detect_task_type_from_filename(filename: str) -> str | None:
    """
    Detect task type from CSV filename.
    Returns: "classification", "regression", or None if neither found.
    """
    filename_lower = filename.lower()
    if "classification" in filename_lower:
        return "classification"
    elif "regression" in filename_lower:
        return "regression"
    return None

def evaluate_classification(
    data_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
    max_rows: int | None = 50000,
    max_columns: int | None = 2000,
    models: List[str] | None = None,
    numeric_strategy: str = "mean",
    numeric_constant: float = 0.0,
    cat_missing_token: str = "__MISSING__",
    completed_models: set[tuple[str, str]] | None = None,
    on_dataset_done: Callable[[str, pd.DataFrame], None] | None = None,
) -> pd.DataFrame:
    """Evaluate classification datasets.

    completed_models is a set of (dataset_stem, method) pairs already present
    in a prior cache. A dataset is skipped entirely, without even opening its
    CSV, only if EVERY model that would actually run for it is already in
    completed_models. Otherwise the file is read and only the still-missing
    models are (re-)fit — this lets a dataset resume correctly after a job
    dies partway through it (e.g. one slow model, like TabPFN on a
    high-cardinality target, hangs after several other models already
    completed and got checkpointed).

    For datasets with a configured group key (see GROUP_COLUMNS in config.py),
    BOTH a random-CV (StratifiedKFold) and a grouped-CV (StratifiedGroupKFold)
    pass are run, tagged by the "split_type" column ("random"/"grouped"), so
    the gap between them can be used to quantify group leakage. Datasets
    without a group key only get the random-CV pass.

    on_dataset_done, if given, is called with (dataset_stem, new_rows_df)
    immediately after each model finishes (all its split types) — used to
    checkpoint progress to disk mid-run, so a killed/timed-out job doesn't
    lose everything computed before the point it died.
    """
    csvs = sorted(data_dir.glob("*.csv"))
    if models is None:
        models = available_classification_models()
    completed_models = completed_models or set()
    available_names = set(models) & set(available_classification_models())
    completed_by_ds: Dict[str, set] = {}
    for ds_stem, method in completed_models:
        completed_by_ds.setdefault(ds_stem, set()).add(method)

    rows: List[Dict] = []

    # -------------------------------------------------------------
    # CRITICAL: We define the splitters HERE with a fixed seed. Each
    # generator will produce the EXACT same split indices every time we
    # call .split(X, y, groups) as long as X, y and groups are unchanged.
    # -------------------------------------------------------------
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for i, p in enumerate(csvs, 1):
        # Detect task type from filename - skip if not classification
        task_type = detect_task_type_from_filename(p.name)
        if task_type != "classification":
            if task_type == "regression":
                print(f"Skipping {p.name}: detected as regression (not classification)")
            else:
                print(f"Skipping {p.name}: no task type found in filename")
            continue

        if available_names and available_names <= completed_by_ds.get(p.stem, set()):
            print(f"Skipping {p.name}: all {len(available_names)} model(s) already in cached results.")
            continue

        status = resolve_benchmark_status(p)
        if status and status.upper().startswith("EXCLUDE"):
            print(f"Skipping {p.name}: {status}")
            continue

        print(f"\n[{i}/{len(csvs)}] {p.name} (Classification)")
        df = pd.read_csv(p)
        df.replace({"": np.nan, "NA": np.nan, "N/A": np.nan}, inplace=True)
        
        target_col = resolve_target_column(p, df)
        
        if max_rows is not None and df.shape[0] > max_rows:
            y_temp = df[target_col]
            try:
                df, _ = train_test_split(
                    df, 
                    train_size=max_rows, 
                    stratify=y_temp, 
                    random_state=seed
                )
                print(f"Sampled {max_rows} rows (Stratified).")
            except ValueError:
                # Fallback if a class has only 1 member and cannot be stratified
                df = df.sample(n=max_rows, random_state=seed)
                print(f"Sampled {max_rows} rows (Random as stratification failed)")

        # Drop Rare Classes (Prevents StratifiedKFold & CatBoost crashes)
        y_temp_c = df[target_col]
        class_counts = y_temp_c.value_counts()
        valid_classes = class_counts[class_counts >= n_splits].index
        
        if len(valid_classes) < len(class_counts):
            dropped_count = len(class_counts) - len(valid_classes)
            print(f"  Dropping {dropped_count} rare classes (fewer than {n_splits} samples).")
            df = df[df[target_col].isin(valid_classes)].reset_index(drop=True)

        if df.empty or df[target_col].nunique() < 2:
            print(f"Skipping {p.name}: fewer than 2 classes remaining after filtering.")
            continue

        y_raw = df[target_col].values
        y = LabelEncoder().fit_transform(y_raw)
        
        if len(np.unique(y)) < 2:
            print(f"Skipping {p.name}: less than 2 unique values in target.")
            continue
        
        n_classes = int(len(np.unique(y)))
        if n_classes > TABPFN25_MAX_CLASSES:
            print(f"  Note: {n_classes} classes. TabPFN2.5 wraps with ManyClassClassifier "
                  f"above {TABPFN25_MAX_CLASSES}; TabPFN3.0 handles up to "
                  f"{TABPFN3_MAX_CLASSES} natively.")

        # Group key (if configured) is captured now, from the fully row-filtered
        # df, so it stays row-aligned with X/y below.
        group_col = resolve_group_column(p, df.columns)
        groups = df[group_col].to_numpy() if group_col else None

        X = df.drop(columns=[target_col])

        # Drop any configured excluded feature columns for this dataset
        cols_to_exclude = resolve_excluded_columns(p, X.columns)
        if cols_to_exclude:
            X = X.drop(columns=cols_to_exclude)

        # Defensive: the group key must never leak into the feature matrix,
        # even if EXCLUDE_COLUMNS in config.py forgets to list it.
        if group_col and group_col in X.columns:
            X = X.drop(columns=[group_col])

        if max_columns is not None and X.shape[1] > max_columns:
            print(f"Skipping {p.name}: more than {max_columns} columns.")
            continue

        X = X.loc[:, X.nunique(dropna=False) > 1]
        print(f"  X: {X.shape}, y: {y.shape}")

        # Random-CV always runs; grouped-CV is added when a usable group key
        # was resolved (enough distinct groups to fill every fold).
        split_variants = [("random", skf, None)]
        if groups is not None:
            n_groups = len(np.unique(groups))
            if n_groups >= n_splits:
                split_variants.append(("grouped", sgkf, groups))
            else:
                print(f"  Warning: only {n_groups} groups (<{n_splits} splits); "
                      f"skipping grouped CV for '{p.stem}'.")

        for name in models:
            if name in completed_by_ds.get(p.stem, set()):
                print(f"  Skipping {name} for '{p.stem}': already in cached results.")
                continue

            est = make_classifier(name, n_classes=n_classes)
            if est is None:
                print(f"Skipping {name}: not available.")
                continue

            if name in ["TabPFNv2", "TabPFN2.5", "TabPFN3.0", "RealTabPFN", "TabICL"]:
                pre = build_preprocessor_for_tabpfn()
            else:
                pre = build_preprocessor_for_others(
                    numeric_strategy=numeric_strategy,
                    numeric_constant=numeric_constant,
                    cat_missing_token=cat_missing_token,
                )

            pipe = Pipeline([("pre", pre), ("clf", est)])
            rows_before_model = len(rows)

            for split_type, splitter, split_groups in split_variants:
                for split_id, (tr, te) in enumerate(splitter.split(X, y, groups=split_groups), 1):
                    # --- SANITY CHECK: ENSURE IDENTICAL DATA SPLITS ---
                    train_sum = tr.sum()
                    test_sum = te.sum()
                    # print(f"DEBUG: {name} | {split_type} | Split {split_id} | Train Sum: {train_sum} | Test Sum: {test_sum}")
                    # Uncomment the above line if you want to see the checksums in your terminal

                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            pipe.fit(X.iloc[tr], y[tr])
                    except Exception as e:
                        print(f"Fit failed [{p.stem}/{name}] {split_type} split {split_id}: {e}", file=sys.stderr)
                        continue

                    try:
                        proba, model_classes = predict_proba_safe(pipe, X.iloc[te])
                        n_test_classes = len(np.unique(y[te]))
                        n_common = len(np.intersect1d(np.unique(y[te]), model_classes))
                        if n_common < n_test_classes:
                            print(f"  Note [{p.stem}/{name}] {split_type} split {split_id}: "
                                  f"test fold has {n_test_classes} classes but only {n_common} were "
                                  f"seen in training (small/rare group); ROC-AUC computed over those "
                                  f"{n_common} only.", file=sys.stderr)
                        roc = roc_auc_safe(y[te], proba, model_classes=model_classes)
                        if not np.isfinite(roc):
                            # Fewer than 2 scoreable classes remain even after restricting to
                            # known/present classes — most common with grouped CV on a class
                            # tied to very few groups. Skip rather than record an undefined score.
                            print(f"Skipping [{p.stem}/{name}] {split_type} split {split_id}: "
                                  f"ROC AUC undefined (fewer than 2 scoreable classes).",
                                  file=sys.stderr)
                            continue
                        rows.append({
                            "ds": p.stem,
                            "task": "classification",
                            "method": name,
                            "split_type": split_type,
                            "split_number": split_id,
                            "roc": roc,
                            "score": roc,  # For compatibility
                            "split_checksum": train_sum # Store checksum for later verification
                        })
                        print(f"{name:12s} | {split_type:7s} | split {split_id:02d} | ROC AUC: {roc:.4f} | Train Sum: {train_sum} | Test Sum: {test_sum}")
                    except Exception as e:
                        print(f"Eval failed [{p.stem}/{name}] {split_type} split {split_id}: {e}", file=sys.stderr)

            # Checkpoint after every model (not just every dataset): a slow
            # model like TabPFN hanging on one dataset must not discard the
            # other models already completed for it.
            if on_dataset_done is not None:
                on_dataset_done(p.stem, pd.DataFrame(rows[rows_before_model:]))

    return pd.DataFrame(rows)

def evaluate_regression(
    data_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
    max_rows: int | None = 50000,
    max_columns: int | None = 2000,
    models: List[str] | None = None,
    numeric_strategy: str = "mean",
    numeric_constant: float = 0.0,
    cat_missing_token: str = "__MISSING__",
    completed_models: set[tuple[str, str]] | None = None,
    on_dataset_done: Callable[[str, pd.DataFrame], None] | None = None,
) -> pd.DataFrame:
    """Evaluate regression datasets.

    completed_models is a set of (dataset_stem, method) pairs already present
    in a prior cache. A dataset is skipped entirely, without even opening its
    CSV, only if EVERY model that would actually run for it is already in
    completed_models. Otherwise the file is read and only the still-missing
    models are (re-)fit — this lets a dataset resume correctly after a job
    dies partway through it (e.g. one slow model hangs after several other
    models already completed and got checkpointed).

    For datasets with a configured group key (see GROUP_COLUMNS in config.py),
    BOTH a random-CV (KFold) and a grouped-CV (GroupKFold) pass are run,
    tagged by the "split_type" column ("random"/"grouped"), so the gap
    between them can be used to quantify group leakage. Datasets without a
    group key only get the random-CV pass.

    on_dataset_done, if given, is called with (dataset_stem, new_rows_df)
    immediately after each model finishes (all its split types) — used to
    checkpoint progress to disk mid-run, so a killed/timed-out job doesn't
    lose everything computed before the point it died.
    """
    csvs = sorted(data_dir.glob("*.csv"))
    if models is None:
        models = available_regression_models()
    completed_models = completed_models or set()
    available_names = set(models) & set(available_regression_models())
    completed_by_ds: Dict[str, set] = {}
    for ds_stem, method in completed_models:
        completed_by_ds.setdefault(ds_stem, set()).add(method)

    rows: List[Dict] = []

    # -------------------------------------------------------------
    # CRITICAL: We define the splitters HERE with a fixed seed. Each
    # generator will produce the EXACT same split indices every time we
    # call .split(X, y, groups) as long as X, y and groups are unchanged.
    # -------------------------------------------------------------
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for i, p in enumerate(csvs, 1):
        # Detect task type from filename - skip if not regression
        task_type = detect_task_type_from_filename(p.name)
        if task_type != "regression":
            if task_type == "classification":
                print(f"Skipping {p.name}: detected as classification (not regression)")
            else:
                print(f"Skipping {p.name}: no task type found in filename")
            continue

        if available_names and available_names <= completed_by_ds.get(p.stem, set()):
            print(f"Skipping {p.name}: all {len(available_names)} model(s) already in cached results.")
            continue

        status = resolve_benchmark_status(p)
        if status and status.upper().startswith("EXCLUDE"):
            print(f"Skipping {p.name}: {status}")
            continue

        print(f"\n[{i}/{len(csvs)}] {p.name} (Regression)")
        df = pd.read_csv(p)
        df.replace({"": np.nan, "NA": np.nan, "N/A": np.nan}, inplace=True)
        
        target_col = resolve_target_column(p, df)
        
        # Drop rows with missing target
        df = df.dropna(subset=[target_col])
        
        if max_rows is not None and df.shape[0] > max_rows:
            df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
            print(f"Sampled {max_rows} rows.")
        
        y_raw = df[target_col]
        y = pd.to_numeric(y_raw, errors="coerce")
        
        nan_mask = y.isna()
        if nan_mask.any():
            print(f"  Dropping {nan_mask.sum()} rows where target couldn't be converted to numeric")
            df = df[~nan_mask].reset_index(drop=True)
            y = y[~nan_mask].reset_index(drop=True)
        
        if y.isna().all() or y.nunique(dropna=True) < 2:
            print(f"Skipping {p.name}: non-numeric or near-constant target.")
            continue

        # Group key (if configured) is captured now, from the fully row-filtered
        # df, so it stays row-aligned with X/y below.
        group_col = resolve_group_column(p, df.columns)
        groups = df[group_col].to_numpy() if group_col else None

        X = df.drop(columns=[target_col])

        # Drop any configured excluded feature columns for this dataset
        cols_to_exclude = resolve_excluded_columns(p, X.columns)
        if cols_to_exclude:
            X = X.drop(columns=cols_to_exclude)

        # Defensive: the group key must never leak into the feature matrix,
        # even if EXCLUDE_COLUMNS in config.py forgets to list it.
        if group_col and group_col in X.columns:
            X = X.drop(columns=[group_col])

        if max_columns is not None and X.shape[1] > max_columns:
            print(f"Skipping {p.name}: more than {max_columns} columns.")
            continue

        X = X.loc[:, X.nunique(dropna=False) > 1]
        print(f"  X: {X.shape}, y: {y.shape}")

        # Random-CV always runs; grouped-CV is added when a usable group key
        # was resolved (enough distinct groups to fill every fold).
        split_variants = [("random", kf, None)]
        if groups is not None:
            n_groups = len(np.unique(groups))
            if n_groups >= n_splits:
                split_variants.append(("grouped", gkf, groups))
            else:
                print(f"  Warning: only {n_groups} groups (<{n_splits} splits); "
                      f"skipping grouped CV for '{p.stem}'.")

        for name in models:
            if name in completed_by_ds.get(p.stem, set()):
                print(f"  Skipping {name} for '{p.stem}': already in cached results.")
                continue

            est = make_regressor(name)
            if est is None:
                print(f"Skipping {name}: not available.")
                continue

            if name in ["TabPFNv2", "TabPFN2.5", "TabPFN3.0", "RealTabPFN", "TabICL"]:
                pre = build_preprocessor_for_tabpfn()
            else:
                pre = build_preprocessor_for_others(
                    numeric_strategy=numeric_strategy,
                    numeric_constant=numeric_constant,
                    cat_missing_token=cat_missing_token,
                )

            pipe = Pipeline([("pre", pre), ("reg", est)])
            rows_before_model = len(rows)

            for split_type, splitter, split_groups in split_variants:
                for split_id, (tr, te) in enumerate(splitter.split(X, y, groups=split_groups), 1):
                    # --- SANITY CHECK: ENSURE IDENTICAL DATA SPLITS ---
                    train_sum = tr.sum()
                    test_sum = te.sum()
                    # print(f"DEBUG: {name} | {split_type} | Split {split_id} | Train Sum: {train_sum} | Test Sum: {test_sum}")
                    # Uncomment the above line if you want to see the checksums in your terminal

                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            pipe.fit(X.iloc[tr], y.iloc[tr])
                    except Exception as e:
                        print(f"Fit failed [{p.stem}/{name}] {split_type} split {split_id}: {e}", file=sys.stderr)
                        continue

                    try:
                        preds = pipe.predict(X.iloc[te])
                        rmse = rmse_safe(y.iloc[te].values, preds)
                        neg_rmse = -rmse  # Higher is better
                        rows.append({
                            "ds": p.stem,
                            "task": "regression",
                            "method": name,
                            "split_type": split_type,
                            "split_number": split_id,
                            "rmse": rmse,
                            "neg_rmse": neg_rmse,
                            "score": neg_rmse,  # For compatibility
                            "split_checksum": train_sum # Store checksum for later verification
                        })
                        print(f"{name:12s} | {split_type:7s} | split {split_id:02d} | RMSE: {rmse:.6f}")
                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception as e:
                        print(f"Eval failed [{p.stem}/{name}] {split_type} split {split_id}: {e}", file=sys.stderr)

            # Checkpoint after every model (not just every dataset): a slow
            # model like TabPFN hanging on one dataset must not discard the
            # other models already completed for it.
            if on_dataset_done is not None:
                on_dataset_done(p.stem, pd.DataFrame(rows[rows_before_model:]))

    return pd.DataFrame(rows)

# -----------------------
# Normalization
# -----------------------

def normalized_per_dataset_split(df: pd.DataFrame, metric="score") -> pd.DataFrame:
    """Normalize scores per dataset, split type, and split (min-max normalization).

    Grouping includes split_type so "random" and "grouped" CV scores are never
    normalized against each other — they are different evaluation regimes on
    different fold partitions. Older cached results without a split_type
    column are treated as "random" for backward compatibility.
    """
    tmp = df.copy()
    if "split_type" not in tmp.columns:
        tmp["split_type"] = "random"
    else:
        tmp["split_type"] = tmp["split_type"].fillna("random")
    key = ["ds", "split_type", "split_number"]
    mins = tmp.groupby(key)[metric].min()
    maxs = tmp.groupby(key)[metric].max()
    tmp["normalized"] = tmp.apply(
        lambda r: (r[metric] - mins[(r["ds"], r["split_type"], r["split_number"])]) /
                  (maxs[(r["ds"], r["split_type"], r["split_number"])] -
                   mins[(r["ds"], r["split_type"], r["split_number"])] + 1e-12),
        axis=1
    )
    return tmp


def select_headline_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pick one split_type per dataset for headline reporting (plots, big table,
    task summaries): "grouped" where it was computed (the honest,
    leakage-free evaluation), falling back to "random" for datasets with no
    usable group key. Both split types remain in the raw/normalized CSVs;
    this filtered view is only for the summary artifacts.
    """
    if "split_type" not in df.columns:
        return df.copy()
    has_grouped = set(df.loc[df["split_type"] == "grouped", "ds"].unique())
    is_headline = df["ds"].isin(has_grouped) & (df["split_type"] == "grouped")
    is_headline |= ~df["ds"].isin(has_grouped) & (df["split_type"] == "random")
    return df.loc[is_headline].copy()


def build_leakage_gap_report(df_combined: pd.DataFrame) -> pd.DataFrame:
    """
    For every (dataset, method) with both a random-CV and a grouped-CV score,
    compute how much random-CV overstated performance relative to the
    leakage-free grouped split.

    The unified "score" column (higher is always better) is on wildly
    different scales across tasks: bounded ~[0,1] ROC-AUC for classification,
    but -RMSE in the target's raw physical units (kbar, °C, ppm...) for
    regression. A flat absolute-point threshold is meaningless for the
    latter, so the headline metric here is a unit-free RELATIVE gap,
    (random_score - grouped_score) / abs(grouped_score) — e.g. 0.20 means
    random-CV looked 20% better than the grouped, leakage-free evaluation.
    The raw absolute gap is included too, for reference within one task.
    """
    if "split_type" not in df_combined.columns:
        return pd.DataFrame()

    means = (
        df_combined
        .groupby(["ds", "task", "method", "split_type"], as_index=False)["score"]
        .mean()
    )
    wide = means.pivot(index=["ds", "task", "method"], columns="split_type", values="score").reset_index()
    if "random" not in wide.columns or "grouped" not in wide.columns:
        return pd.DataFrame()

    wide = wide.dropna(subset=["random", "grouped"]).copy()
    wide["gap_absolute"] = wide["random"] - wide["grouped"]
    wide["gap_relative"] = wide["gap_absolute"] / (wide["grouped"].abs() + 1e-9)
    wide = wide.rename(columns={"random": "random_score", "grouped": "grouped_score"})
    return wide.sort_values("gap_relative", ascending=False).reset_index(drop=True)

# -----------------------
# Plotting
# -----------------------
def _sanitize_filename(name: str) -> str:
    """Replace characters that are unsafe in filenames with underscores."""
    import re
    return re.sub(r'(?u)[^-\w.]', '_', name)


def create_aggregate_barplot(df_normalized: pd.DataFrame, out_png: Path):
    """
    1) After normalization, average across splits within each dataset → one value per (ds, method).
    2) Compute overall mean across datasets per method.
    3) Error bars = SEM across those dataset-level means.
    
    Combines LogReg (classification) and LinReg (regression) into a single "Linear" method.
    """
    # Combine LogReg (classification) and LinReg (regression) into a single "Linear" method
    df_combined = df_normalized.copy()
    # Map LogReg -> Linear for classification, LinReg -> Linear for regression
    df_combined["method"] = df_combined.apply(
        lambda row: "Linear" if row["method"] in ["LogReg", "LinReg"] else row["method"],
        axis=1
    )
    
    # 1) Collapse splits within datasets
    per_ds = (
        df_combined
        .groupby(["ds", "method"], as_index=False)["normalized"]
        .mean()
        .rename(columns={"normalized": "score_per_dataset"})
    )

    # 2) Aggregate across datasets
    summary = (
        per_ds
        .groupby("method", as_index=False)["score_per_dataset"]
        .agg(mean="mean", std="std", count="count")
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["count"].replace(0, np.nan))
    summary = summary.sort_values("mean", ascending=False)

    # Display names (optional)
    rename_map = {
        "Linear": "Linear",  # Combined LogReg (classification) + LinReg (regression)
        "SVM": "SVM",
        "SVR": "SVR",
        "XGBoost": "XGB",
        "RandomForest": "RF",
        "LightGBM": "LGBM",
        "CatBoost": "CB",
        "TabPFNv2": "TabPFNv2",
        "TabPFN2.5": "TabPFN2.5",
        "TabPFN3.0": "TabPFN3.0",
        "RealTabPFN": "Real-TabPFN-2.5",
        "TabICL": "TabICL",
        "KNN": "KNN",
        "MLP": "MLP",
    }
    summary["method_display"] = summary["method"].map(rename_map).fillna(summary["method"])

    # Plot (bars = mean; error bars = SEM)
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "legend.fontsize": 8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    methods_disp = summary["method_display"].tolist()
    methods_raw = summary["method"].tolist()
    means = summary["mean"].values
    errs = summary["sem"].values  # SEM

    x = np.arange(len(methods_disp))

    # Highlight TabPFN / RealTabPFN by raw method name
    highlight = {"TabPFNv2", "TabPFN2.5", "TabPFN3.0", "RealTabPFN", "TabICL"}
    colors = ["#101075" if m in highlight else "#1f77b4" for m in methods_raw]

    bars = ax.bar(
        x, means, width=0.6,
        color=colors, edgecolor="black", linewidth=1.5
    )
    ax.errorbar(
        x, means, yerr=errs, fmt="none",
        ecolor="black", elinewidth=1.2, capsize=3
    )

    ax.set_ylabel("Mean Normalized Score (higher is better)", fontsize=14)
    # ax.set_xlabel("Method", fontsize=14)
    # ax.set_title("Aggregate Performance Across Datasets (error bars = SEM)", fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(methods_disp, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Numeric labels above bars (placed above mean + SEM)
    for i, (bar, mean_val, sem_val) in enumerate(zip(bars, means, errs)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            bar.get_height() + (sem_val if np.isfinite(sem_val) else 0.0) + 0.01,
            f"{mean_val:.3f}",
            ha="center", va="bottom", fontsize=9
        )

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_png}")

    # Return concise summary
    return summary[["method", "method_display", "mean", "sem", "count"]]

def create_per_dataset_barplots(df_normalized: pd.DataFrame, out_dir: Path):
    """
    Create individual bar plots for each dataset.
    For each dataset:
    1) Compute mean and SEM across splits per method
    2) Create bar plot with same styling as aggregate plot
    """
    # Combine LogReg (classification) and LinReg (regression) into a single "Linear" method
    df_combined = df_normalized.copy()
    df_combined["method"] = df_combined.apply(
        lambda row: "Linear" if row["method"] in ["LogReg", "LinReg"] else row["method"],
        axis=1
    )
    
    # Display names mapping
    rename_map = {
        "Linear": "Linear",
        "SVM": "SVM",
        "SVR": "SVR",
        "XGBoost": "XGB",
        "RandomForest": "RF",
        "LightGBM": "LGBM",
        "CatBoost": "CB",
        "TabPFNv2": "TabPFNv2",
        "TabPFN2.5": "TabPFN2.5",
        "TabPFN3.0": "TabPFN3.0",
        "RealTabPFN": "Real-TabPFN-2.5",
        "TabICL": "TabICL",
        "KNN": "KNN",
        "MLP": "MLP",
    }
    
    # Plot settings
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "legend.fontsize": 8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })
    
    # Get unique datasets
    datasets = sorted(df_combined["ds"].unique())
    
    for dataset_name in datasets:
        # Filter data for this dataset
        df_ds = df_combined[df_combined["ds"] == dataset_name].copy()
        
        # Compute mean and SEM across splits for each method
        summary = (
            df_ds
            .groupby("method", as_index=False)["normalized"]
            .agg(mean="mean", std="std", count="count")
        )
        summary["sem"] = summary["std"] / np.sqrt(summary["count"].replace(0, np.nan))
        summary = summary.sort_values("mean", ascending=False)
        summary["method_display"] = summary["method"].map(rename_map).fillna(summary["method"])
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
        
        methods_disp = summary["method_display"].tolist()
        methods_raw = summary["method"].tolist()
        means = summary["mean"].values
        errs = summary["sem"].values
        
        x = np.arange(len(methods_disp))
        
        # Highlight TabPFN / RealTabPFN
        highlight = {"TabPFNv2", "TabPFN2.5", "TabPFN3.0", "RealTabPFN", "TabICL"}
        colors = ["#101075" if m in highlight else "#1f77b4" for m in methods_raw]
        
        bars = ax.bar(
            x, means, width=0.6,
            color=colors, edgecolor="black", linewidth=1.5
        )
        ax.errorbar(
            x, means, yerr=errs, fmt="none",
            ecolor="black", elinewidth=1.2, capsize=3
        )
        
        # Get task type for this dataset
        task_type = df_ds["task"].iloc[0]
        ax.set_ylabel("Normalized Score (higher is better)", fontsize=14)
        # ax.set_xlabel("Method", fontsize=14)
        # ax.set_title(f"{dataset_name} ({task_type}) - Error bars = SEM", fontsize=16)
        ax.set_xticks(x)
        ax.set_xticklabels(methods_disp, rotation=45, ha="right")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        
        # Numeric labels above bars
        for i, (bar, mean_val, sem_val) in enumerate(zip(bars, means, errs)):
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                bar.get_height() + (sem_val if np.isfinite(sem_val) else 0.0) + 0.01,
                f"{mean_val:.3f}",
                ha="center", va="bottom", fontsize=9
            )
        
        plt.tight_layout()
        
        # Save plot with sanitized filename
        safe_name = dataset_name.replace(" ", "_").replace("/", "_")
        out_file = out_dir / f"barplot_{safe_name}.pdf"
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_file}")
    
    print(f"\nCreated {len(datasets)} per-dataset bar plots")


def create_raw_metric_barplots(df_raw: pd.DataFrame, out_dir: Path) -> None:
    """
    For every dataset in df_raw, create a bar plot of the task-appropriate raw
    metric (ROC-AUC for classification, RMSE for regression) with 95 % CI error
    bars across CV folds.  Bars are sorted best → worst.
 
    Per-task behaviour is controlled by a small config dict so both tasks share
    one code path:
 
    * Classification — metric column ``score`` (ROC-AUC), sorted descending,
      labels centred **inside** each bar (white, bold).
    * Regression — metric column ``rmse``, sorted ascending (lower is better),
      labels placed **above** each error whisker.
 
    One PDF per dataset is written to *out_dir* as ``barplot_{ds_name}.pdf``.
 
    Parameters
    ----------
    df_raw:
        Combined raw results DataFrame (output of ``pd.concat([df_class, df_reg])``).
        Must contain columns: ``ds``, ``task``, ``method``, ``score``, ``rmse``.
    out_dir:
        Directory where PDFs are written (must already exist).
    """
    # Per-task configuration — the only things that actually differ between tasks
    TASK_CFG = {
        "classification": dict(
            metric="score",
            ylabel="Mean ROC-AUC across 5-fold CV (Higher is Better)",
            ascending=False,          # best = highest
            label_inside=True,        # white labels centred inside bar
        ),
        "regression": dict(
            metric="rmse",
            ylabel="Mean RMSE across 5-fold CV (Lower is Better)",
            ascending=True,           # best = lowest
            label_inside=False,       # labels above the error whisker
        ),
    }
 
    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    })
 
    datasets = sorted(df_raw["ds"].unique())
    n_saved = 0
 
    for ds_name in datasets:
        ds_df = df_raw[df_raw["ds"] == ds_name].copy()
        task = ds_df["task"].iloc[0]
 
        cfg = TASK_CFG.get(task)
        if cfg is None:
            print(f"Skipping {ds_name}: unknown task type '{task}'.")
            continue
 
        metric = cfg["metric"]
 
        method_order = (
            ds_df.groupby("method")[metric]
            .mean()
            .sort_values(ascending=cfg["ascending"])
            .index.tolist()
        )
 
        fig, ax = plt.subplots(figsize=(12, 7))
 
        sns.barplot(
            data=ds_df,
            x="method",
            y=metric,
            order=method_order,
            palette="viridis",
            # Analytic mean +/- 1.96*SEM, not a bootstrap CI: with n_splits=5
            # folds a bootstrap 95% CI is unreliable, and it also wouldn't
            # match the 1.96*SEM formula the regression label placement below
            # already uses — this keeps the drawn whisker and printed label
            # numerically consistent with each other.
            errorbar=("se", 1.96),
            capsize=0.1,
            ax=ax,
        )
 
        if cfg["label_inside"]:
            # Labels centred inside the bar (classification)
            for container in ax.containers:
                ax.bar_label(
                    container,
                    fmt="%.3f",
                    label_type="center",
                    color="white",
                    fontweight="bold",
                    fontsize=10,
                )
        else:
            # Labels just above the 95 % CI whisker (regression)
            for i, method in enumerate(method_order):
                vals = ds_df[ds_df["method"] == method][metric].dropna()
                if vals.empty:
                    continue
                mean_val = vals.mean()
                sem_val = vals.sem() if len(vals) > 1 else 0.0
                error_top = mean_val + 1.96 * sem_val
                ax.text(
                    i,
                    error_top + abs(error_top) * 0.02 + ax.get_ylim()[1] * 0.005,
                    f"{mean_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                )
            # Extra headroom so labels are never clipped
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(y_min, y_max * 1.12)
 
        ax.set_ylabel(cfg["ylabel"], fontsize=12)
        ax.set_xlabel("Model", fontsize=12)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
 
        plt.tight_layout()
        out_path = out_dir / f"barplot_{_sanitize_filename(ds_name)}.pdf"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved ({task}): {out_path}")
        n_saved += 1
 
    print(f"\nCreated {n_saved} raw-metric bar plots.")

# -----------------------
# Big Table Creation
# -----------------------

def extract_domain_from_dataset_name(dataset_name: str, task: str) -> str:
    """
    Extract a short domain/name label from a dataset stem.

    Actual naming convention in this project is "{number}_{name}_{task}"
    (e.g. "13_Jorgenson_Liq_regression") — the task type is always a SUFFIX,
    never a "_task_" middle infix. (The previous implementation searched for
    a middle infix and so returned "unknown" for every dataset, always.)
    """
    import re
    name = re.sub(r'^\d+_', '', dataset_name)  # strip leading "<number>_"
    suffix = f"_{task}"
    if name.endswith(suffix):
        name = name[: -len(suffix)]
    return name if name else "unknown"

def get_dataset_shape(data_dir: Path, dataset_name: str, task: str) -> Tuple[int | None, int | None]:
    """Get the number of rows and columns for a dataset."""
    # Try to find the CSV file - need to reconstruct filename
    # Format: {domain}_{task}_{dataset_name}.csv
    # But we only have dataset_name which is the stem
    # So we need to search for files matching the pattern
    csv_files = list(data_dir.glob(f"*{task}*.csv"))
    for csv_file in csv_files:
        if csv_file.stem == dataset_name:
            try:
                df = pd.read_csv(csv_file)
                return len(df), len(df.columns)
            except Exception as e:
                print(f"Warning: Could not read dataset {csv_file}: {e}", file=sys.stderr)
                return None, None
    return None, None

def compute_ranks(wide_df: pd.DataFrame, higher_is_better: bool = True) -> pd.DataFrame:
    """Rank within each dataset (row). Method columns are ranked; smaller rank number is better."""
    ascending = not higher_is_better
    ranks = wide_df.rank(axis=1, method="min", ascending=ascending)
    ranks = ranks.astype("Int64")
    return ranks

def build_big_table(
    df_combined: pd.DataFrame,
    df_normalized: pd.DataFrame,
    data_dir: Path,
) -> pd.DataFrame:
    """
    Build a big table with all datasets, domains, tasks, methods, raw scores, normalized scores, and ranks.
    
    Format:
    - Each row is a dataset
    - Columns: dataset, domain, task, num_rows, num_columns
    - Then for each method: {method}_raw, {method}_normalized, {method}_rank
    """
    all_rows = []
    
    # Get unique datasets
    datasets = sorted(df_normalized["ds"].unique())
    
    for ds_name in datasets:
        # Get task type for this dataset
        ds_data = df_normalized[df_normalized["ds"] == ds_name]
        task = ds_data["task"].iloc[0] if len(ds_data) > 0 else "unknown"
        
        # Extract domain from dataset name
        domain = extract_domain_from_dataset_name(ds_name, task)
        
        # Get dataset shape
        num_rows, num_columns = get_dataset_shape(data_dir, ds_name, task)
        
        # Average across splits for raw scores
        raw_ds = df_combined[df_combined["ds"] == ds_name]
        raw_mean = raw_ds.groupby("method")["score"].mean()
        
        # Average across splits for normalized scores
        norm_ds = df_normalized[df_normalized["ds"] == ds_name]
        norm_mean = norm_ds.groupby("method")["normalized"].mean()
        
        # Get all methods
        all_methods = sorted(set(raw_mean.index.tolist() + norm_mean.index.tolist()))

        # Which split_type these headline scores come from ("grouped" if a
        # group key was available, else "random" — see select_headline_rows).
        split_type_used = (
            raw_ds["split_type"].iloc[0] if "split_type" in raw_ds.columns and len(raw_ds) > 0
            else "random"
        )

        # Create row dictionary
        row_dict = {
            "dataset": ds_name,
            "domain": domain,
            "task": task,
            "num_rows": num_rows,
            "num_columns": num_columns,
            "split_type": split_type_used,
            "benchmark_status": BENCHMARK_STATUS.get(ds_name, ""),
        }
        
        # Add raw scores
        for method in all_methods:
            raw_val = raw_mean.get(method)
            row_dict[f"{method}_raw"] = float(raw_val) if raw_val is not None and not pd.isna(raw_val) else None
        
        # Add normalized scores
        for method in all_methods:
            norm_val = norm_mean.get(method)
            row_dict[f"{method}_normalized"] = float(norm_val) if norm_val is not None and not pd.isna(norm_val) else None
        
        all_rows.append(row_dict)
    
    if not all_rows:
        return pd.DataFrame()
    
    df = pd.DataFrame(all_rows)
    
    # Compute ranks based on normalized scores
    # Create pivot table for normalized scores
    norm_cols = [col for col in df.columns if col.endswith("_normalized")]
    methods_for_rank = [col.replace("_normalized", "") for col in norm_cols]
    
    if methods_for_rank:
        norm_wide = df.set_index("dataset")[norm_cols]
        norm_wide.columns = methods_for_rank  # Remove _normalized suffix
        
        # Compute ranks (higher normalized score is better)
        ranks = compute_ranks(norm_wide, higher_is_better=True)
        
        # Add rank columns
        for method in methods_for_rank:
            if method in ranks.columns:
                df[f"{method}_rank"] = df["dataset"].map(ranks[method])
            else:
                df[f"{method}_rank"] = None
    
    # Reorder columns: dataset, domain, task, num_rows, num_columns, then for each method: raw, normalized, rank
    method_set = set()
    for col in df.columns:
        if col.endswith("_raw") or col.endswith("_normalized") or col.endswith("_rank"):
            method = col.replace("_raw", "").replace("_normalized", "").replace("_rank", "")
            method_set.add(method)
    
    method_list = sorted(method_set)
    ordered_cols = ["dataset", "domain", "task", "num_rows", "num_columns",
                     "split_type", "benchmark_status"]
    for method in method_list:
        ordered_cols.extend([f"{method}_raw", f"{method}_normalized", f"{method}_rank"])
    
    # Only keep columns that exist
    ordered_cols = [col for col in ordered_cols if col in df.columns]
    df = df[ordered_cols]
    
    return df

# -----------------------
# Main
# -----------------------

def run_benchmark_pass(
    data_dir: Path,
    out_dir: Path,
    pass_name: str,
    models: List[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
    max_rows: int | None = 50000,
    max_columns: int | None = 2000,
) -> None:
    """
    Run one full benchmark pass (classification + regression) over every CSV
    in data_dir, writing all outputs under out_dir. Used for both the core
    compositional benchmark and the separate spectral track, so results from
    the two never mix.
    """
    out_dir.mkdir(exist_ok=True, parents=True)
    raw_plots_dir = out_dir / "raw_metric_plots"
    raw_plots_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print(f"{pass_name}")
    print("=" * 60)

    # Load cached results (if any) so already-evaluated (dataset, model) pairs
    # are not re-run. Delete raw_combined_results.csv to force a full re-run
    # (e.g. after changing models or preprocessing).
    raw_csv = out_dir / "raw_combined_results.csv"
    df_cached = pd.DataFrame()
    if raw_csv.exists():
        df_cached = pd.read_csv(raw_csv)
        print(f"Loaded cached results: {df_cached.shape[0]} rows across "
              f"{df_cached['ds'].nunique()} dataset(s) from {raw_csv}")
    completed_models = (
        set(zip(df_cached["ds"], df_cached["method"])) if not df_cached.empty else set()
    )
    key_cols = ["ds", "task", "method", "split_type", "split_number"]

    def checkpoint(ds_stem: str, new_rows: pd.DataFrame) -> None:
        """Merge one model's newly-computed rows into the on-disk cache
        immediately, so a killed/timed-out job keeps whatever it finished."""
        nonlocal df_cached
        if new_rows.empty:
            return
        combined = pd.concat([df_cached, new_rows], ignore_index=True)
        present_key_cols = [c for c in key_cols if c in combined.columns]
        if present_key_cols:
            combined = combined.drop_duplicates(subset=present_key_cols, keep="last").reset_index(drop=True)
        combined.to_csv(raw_csv, index=False)
        df_cached = combined
        print(f"  [checkpoint] saved {len(new_rows)} new row(s) for '{ds_stem}' "
              f"({len(combined)} total on disk)")

    # Classification
    print("\n" + "=" * 60)
    print("CLASSIFICATION EVALUATION")
    print("=" * 60)
    df_class = evaluate_classification(
        data_dir=data_dir,
        n_splits=n_splits,
        seed=seed,
        max_rows=max_rows,
        max_columns=max_columns,
        models=models,
        completed_models=completed_models,
        on_dataset_done=checkpoint,
    )
    print(f"\nClassification results: {df_class.shape[0]} new rows")

    # Regression
    print("\n" + "=" * 60)
    print("REGRESSION EVALUATION")
    print("=" * 60)
    df_reg = evaluate_regression(
        data_dir=data_dir,
        n_splits=n_splits,
        seed=seed,
        max_rows=max_rows,
        max_columns=max_columns,
        models=models,
        completed_models=completed_models,
        on_dataset_done=checkpoint,
    )
    print(f"\nRegression results: {df_reg.shape[0]} new rows")

    # df_cached already reflects every checkpointed model, both from this run
    # and any prior one — it IS the full combined result set at this point.
    df_combined = df_cached
    if df_combined.empty:
        print("No results available (no cached data and no datasets found). Exiting.")
        return

    print(f"\nTotal results: {df_combined.shape[0]} rows across {df_combined['ds'].nunique()} datasets")
    print(f"Tasks: {df_combined['task'].value_counts().to_dict()}")

    # Random-vs-grouped leakage-gap report (only meaningful for datasets that
    # got both split types; empty if none did).
    gap_report = build_leakage_gap_report(df_combined)
    if not gap_report.empty:
        gap_csv = out_dir / "leakage_gap_report.csv"
        gap_report.to_csv(gap_csv, index=False)
        print(f"\nSaved leakage-gap report: {gap_csv}")
        print("Relative gap = (random_score - grouped_score) / |grouped_score|, by "
              "(dataset, method) — positive means random-CV overstated performance:")
        print(gap_report[["ds", "task", "method", "random_score", "grouped_score",
                           "gap_absolute", "gap_relative"]].head(20))
        large_gap = gap_report[gap_report["gap_relative"].abs() > 0.15]
        if not large_gap.empty:
            print(f"\n{len(large_gap)} (dataset, method) pairs show a relative gap "
                  f"> 15% — likely leakage-dominated, per TabArena/GeochemArena practice:")
            print(large_gap[["ds", "method", "gap_relative"]].head(20))

    # Headline view: one split_type per dataset (grouped where available, else
    # random) — used for every downstream plot/table below. The full,
    # both-split-types data stays in raw_combined_results.csv above.
    df_combined_headline = select_headline_rows(df_combined)

    # Raw-metric bar plots (before normalization)
    print("\n" + "=" * 60)
    print("CREATING RAW-METRIC BAR PLOTS (ROC-AUC / RMSE per dataset)")
    print("=" * 60)
    create_raw_metric_barplots(df_combined_headline, raw_plots_dir)

    # Normalize per dataset & split (on the full data, so both split types
    # stay comparably normalized within their own group)
    print("\n" + "=" * 60)
    print("NORMALIZING RESULTS (per dataset, per split)")
    print("=" * 60)
    df_normalized = normalized_per_dataset_split(df_combined, metric="score")

    # Save normalized
    norm_csv = out_dir / "normalized_combined_results.csv"
    df_normalized.to_csv(norm_csv, index=False)
    print(f"Saved normalized results: {norm_csv}")

    df_normalized_headline = select_headline_rows(df_normalized)

    # Bar plot with SEM error bars (after per-dataset averaging)
    print("\n" + "=" * 60)
    print("CREATING AGGREGATE BAR PLOT (mean across datasets; error bars = SEM)")
    print("=" * 60)
    summary_df = create_aggregate_barplot(
        df_normalized_headline,
        out_dir / "aggregate_barplot_ranked.pdf"
    )

    print("\nMethod Rankings (mean ± SEM):")
    print(summary_df[["method_display", "mean", "sem", "count"]])

    # Create per-dataset bar plots
    print("\n" + "=" * 60)
    print("CREATING PER-DATASET BAR PLOTS (mean across splits; error bars = SEM)")
    print("=" * 60)
    create_per_dataset_barplots(df_normalized_headline, out_dir)

    # Also print per-task summaries following the same rule (collapse splits → SEM across datasets)
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS BY TASK (mean ± SEM across datasets)")
    print("=" * 60)
    per_ds_task = (
        df_normalized_headline
        .groupby(["ds", "task", "method"], as_index=False)["normalized"]
        .mean()
        .rename(columns={"normalized": "score_per_dataset"})
    )
    task_summary = (
        per_ds_task
        .groupby(["task", "method"], as_index=False)["score_per_dataset"]
        .agg(mean="mean", std="std", count="count")
    )
    task_summary["sem"] = task_summary["std"] / np.sqrt(task_summary["count"].replace(0, np.nan))
    print(task_summary.sort_values(["task", "mean"], ascending=[True, False]))

    # Create big table
    print("\n" + "=" * 60)
    print("CREATING BIG TABLE (dataset-level summary with ranks)")
    print("=" * 60)
    big_table = build_big_table(df_combined_headline, df_normalized_headline, data_dir)

    if not big_table.empty:
        big_table_csv = out_dir / "big_table_all_datasets.csv"
        big_table.to_csv(big_table_csv, index=False)
        print(f"Saved big table: {big_table_csv}")
        print(f"  Shape: {big_table.shape}")
        print(f"  Columns: {len(big_table.columns)}")
        print(f"  Datasets: {len(big_table)}")
    else:
        print("Warning: Big table is empty!")

    # Aggregate-level caveats (e.g. "these 4 tasks share one experimental
    # compilation") don't key to a single dataset stem, so print them here.
    dataset_stems = set(df_combined["ds"].unique())
    aggregate_notes = {k: v for k, v in BENCHMARK_STATUS.items() if k not in dataset_stems}
    if aggregate_notes:
        print("\nGeneral benchmark caveats:")
        for key, note in aggregate_notes.items():
            print(f"  [{key}] {note}")

    print(f"\nDone. Outputs in: {out_dir}")


def main(which: str = "both"):
    """
    which: "core" (20 compositional datasets), "spectral" (Raman 21-23), or
    "both". Split into separate SLURM jobs via run_eval_core.slurm /
    run_eval_spectral.slurm so a spectral-track stall (known risk: TabPFN's
    ManyClassClassifier is very slow at 257 classes) can't burn the walltime
    budget that would otherwise also cover the core benchmark.
    """
    n_splits = 5
    seed = 42
    max_rows = 50000
    max_columns = 2000

    print("=" * 60)
    print("GEOCHEM BENCHMARK")
    print("=" * 60)

    if which in ("core", "both"):
        # Core compositional benchmark (20 datasets, corrected data, grouped
        # CV where a group key is available).
        run_benchmark_pass(
            data_dir=DATA_DIR,
            out_dir=OUT_DIR / "benchmark_outputs_combined",
            pass_name="CORE COMPOSITIONAL BENCHMARK",
            n_splits=n_splits,
            seed=seed,
            max_rows=max_rows,
            max_columns=max_columns,
        )

    if which in ("spectral", "both"):
        # Spectral track (Raman: 21-23) — separate modality, separate output
        # dir, never mixed into the core aggregate/leaderboard. See
        # BENCHMARK_STATUS in config.py for per-dataset caveats (TabPFN
        # many-class slowdown risk on datasets 21/22, MLROD license on 23).
        if which == "both":
            print("\n\n")
        run_benchmark_pass(
            data_dir=SPECTRAL_DATA_DIR,
            out_dir=OUT_DIR / "benchmark_outputs_spectral",
            pass_name="SPECTRAL TRACK (RAMAN) — SEPARATE FROM CORE BENCHMARK",
            n_splits=n_splits,
            seed=seed,
            max_rows=max_rows,
            max_columns=max_columns,
        )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Geochem tabular ML benchmark.")
    parser.add_argument("--pass", dest="which", choices=["core", "spectral", "both"],
                         default="both", help="Which benchmark pass to run.")
    args = parser.parse_args()
    main(which=args.which)