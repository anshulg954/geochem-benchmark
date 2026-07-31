# -*- coding: utf-8 -*-
"""M1 data-processing arms: raw / balanced / augmented.

Reimplements, independently (no LICENSE in the source repo), the behavior of
`RawDataModule`/`BalancedDataModule`/`AugmentedDataModule` in foxsplendid/
ml-thermobarometer-benchmark's `src/data_modules.py`. `augmented` is the
paper's physics-informed arm: it calls `epma_perturbation.perturb_with_repeats`
(this project's shared, independently-reimplemented module) on the *raw* wt%
training fold *before* fitting the StandardScaler -- perturb raw units first,
scale second, exactly mirroring the source repo's own ordering.

Every module follows the same fit_transform(X_train, y_train) / transform(X_val)
contract: state (scaler, etc.) is fit on the training fold only and re-applied,
never re-fit, on the held-out fold -- so no data module here ever perturbs or
looks at test/validation rows.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer


class DataModuleState:
    def __init__(self, scaler, extra: Optional[Dict[str, Any]] = None):
        self.scaler = scaler
        self.extra = extra or {}


class RawDataModule:
    def fit_transform(self, X_train, y_train, feature_names=None, fold_seed=None):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        weights = np.ones(len(y_train))
        return X_scaled, y_train.copy(), weights, DataModuleState(scaler)

    def transform(self, X_val, state):
        return state.scaler.transform(X_val)


class BalancedDataModule:
    def __init__(self, n_bins: int = 10, strategy: str = "quantile"):
        self.n_bins = n_bins
        self.strategy = strategy

    def fit_transform(self, X_train, y_train, feature_names=None, fold_seed=None):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)

        kbd = KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal", strategy=self.strategy, subsample=None)
        bins = kbd.fit_transform(y_train.reshape(-1, 1)).flatten().astype(int)
        bin_counts = np.bincount(bins, minlength=self.n_bins)
        bin_weights = 1.0 / (bin_counts + 1e-8)
        raw_weights = bin_weights[bins]
        weights = raw_weights / raw_weights.sum() * len(y_train)

        return X_scaled, y_train.copy(), weights, DataModuleState(scaler)

    def transform(self, X_val, state):
        return state.scaler.transform(X_val)


class AugmentedDataModule:
    def __init__(self, n_aug: int = 15, random_seed: int = 42):
        self.n_aug = n_aug
        self.random_seed = random_seed

    def fit_transform(self, X_train, y_train, feature_names: List[str], fold_seed: Optional[int] = None):
        from epma_perturbation import get_rel_err_vector, perturb_with_repeats

        effective_seed = fold_seed if fold_seed is not None else self.random_seed
        rng = np.random.RandomState(effective_seed)
        rel_err_vec = get_rel_err_vector(feature_names, strict=True)

        # Perturb raw wt% oxides first (train fold only), THEN fit the scaler
        # on the augmented pool -- never the reverse.
        X_aug, y_aug = perturb_with_repeats(X_train, y_train, rel_err_vec, n_aug=self.n_aug, rng=rng)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_aug)
        weights = np.ones(len(y_aug))

        return X_scaled, y_aug, weights, DataModuleState(scaler, extra={"n_aug": self.n_aug})

    def transform(self, X_val, state):
        return state.scaler.transform(X_val)


def get_data_module(name: str, n_aug: int = 15, random_seed: int = 42):
    name = name.lower().strip()
    if name == "raw":
        return RawDataModule()
    if name == "balanced":
        return BalancedDataModule()
    if name == "augmented":
        return AugmentedDataModule(n_aug=n_aug, random_seed=random_seed)
    raise ValueError(f"Unknown data module: {name!r}")
