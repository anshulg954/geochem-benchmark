# -*- coding: utf-8 -*-
"""Model (M2) factories: Qiao et al.'s own algorithms + the extended axis.

`ert` / `catboost` / `stacking` reimplement (independently — no LICENSE in the
source repo) the hyperparameters documented in that repo's `config.py`
(`ModelDefaults`) and `src/model_modules.py`, so this reproduction can be
checked row-for-row against their published Table S2 before trusting the new
algorithms sitting alongside them.

`tabpfn2.5` / `tabpfn3.0` / `tabicl` are the extension this reproduction adds:
built via `make_regressor()` imported directly from `geochem-benchmark/
benchmark.py` (no modification to that file) so the TabPFN version-pinning /
TabICL wiring is never re-derived.
"""

import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

_PARENT_DIR = str(Path(__file__).resolve().parent.parent)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)


def _build_ert(random_seed: int = 42):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(
        n_estimators=200, max_depth=15, min_samples_split=5,
        n_jobs=-1, random_state=random_seed,
    )


def _build_rf(random_seed: int = 42):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=5,
        n_jobs=-1, random_state=random_seed,
    )


def _build_catboost(random_seed: int = 42):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(
        iterations=1000, depth=6, learning_rate=0.03, loss_function="RMSE",
        random_seed=random_seed, verbose=False, allow_writing_files=False,
    )


def _build_ridge(alpha: float = 1.0):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=alpha)


# Base-model registry for stacking (ert/catboost/rf), keyed like model_modules.py's
BASE_MODEL_BUILDERS: Dict[str, Callable[[int], Any]] = {
    "ert": _build_ert,
    "catboost": _build_catboost,
    "rf": _build_rf,
}

# Models that accept sample_weight in .fit(); the rest (TabPFN/TabICL) don't,
# so `balanced`-arm sample weighting is skipped for them (noted as a known gap).
_SUPPORTS_SAMPLE_WEIGHT = {"ert", "catboost", "rf"}

_OWN_ALGORITHMS = {"ert", "catboost", "rf", "stacking"}
_EXTENDED_ALGORITHMS = {"tabpfn2.5": "TabPFN2.5", "tabpfn3.0": "TabPFN3.0", "tabicl": "TabICL"}


def supports_sample_weight(name: str) -> bool:
    return name.lower() in _SUPPORTS_SAMPLE_WEIGHT


def build_model(name: str, random_seed: int = 42):
    """Return a fresh, unfitted estimator with .fit(X, y[, sample_weight]) / .predict(X)."""
    key = name.lower()

    if key == "ert":
        return _build_ert(random_seed)
    if key == "rf":
        return _build_rf(random_seed)
    if key == "catboost":
        return _build_catboost(random_seed)
    if key == "stacking":
        from stacking import StrictOOFStacking
        return StrictOOFStacking(random_seed=random_seed)
    if key in _EXTENDED_ALGORITHMS:
        import benchmark as bm
        est = bm.make_regressor(_EXTENDED_ALGORITHMS[key])
        if est is None:
            raise RuntimeError(
                f"benchmark.make_regressor could not build {_EXTENDED_ALGORITHMS[key]!r} "
                "(backend not installed in this environment)."
            )
        return est

    raise ValueError(f"Unknown model: {name!r}")


def fit_model(model, X: np.ndarray, y: np.ndarray, sample_weights: Optional[np.ndarray], name: str):
    """Fit `model` in place, honoring sample_weight only where supported."""
    if sample_weights is not None and supports_sample_weight(name):
        model.fit(X, y, sample_weight=sample_weights)
    elif hasattr(model, "fit") and name.lower() == "stacking":
        model.fit(X, y, sample_weights)
    else:
        model.fit(X, y)
    return model


ALL_ALGORITHMS = ["ert", "catboost", "stacking", "tabpfn2.5", "tabpfn3.0", "tabicl"]
