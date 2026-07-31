# -*- coding: utf-8 -*-
"""Strict out-of-fold stacking ensemble (ERT + CatBoost + RandomForest -> Ridge).

Reimplements, independently (no LICENSE in the source repo), the behavior of
`StrictOOFStacking` in foxsplendid/ml-thermobarometer-benchmark's
`src/model_modules.py`: base learners are fit on inner-CV folds and their
out-of-fold predictions become the meta-learner's training features (never
in-sample base predictions), then all base learners are refit on the full
training data for inference. "Strict" OOF avoids the leakage a naive stack
(meta-learner trained on each base model's own in-sample predictions) would
introduce.
"""

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


class StrictOOFStacking:

    def __init__(
        self,
        base_model_keys: Optional[List[str]] = None,
        inner_cv: int = 5,
        use_meta_scaler: bool = True,
        random_seed: int = 42,
    ):
        from models import BASE_MODEL_BUILDERS

        self.base_model_keys = base_model_keys or ["ert", "catboost", "rf"]
        self.base_builders = [BASE_MODEL_BUILDERS[k] for k in self.base_model_keys]
        self.inner_cv = inner_cv
        self.use_meta_scaler = use_meta_scaler
        self.random_seed = random_seed

        self._fitted_base_models: List[Any] = []
        self._meta_model = None
        self._meta_scaler: Optional[StandardScaler] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, sample_weights: Optional[np.ndarray] = None):
        from models import _build_ridge

        n_samples = len(y_train)
        n_base = len(self.base_builders)

        splitter = KFold(n_splits=self.inner_cv, shuffle=True, random_state=self.random_seed)
        oof_meta = np.zeros((n_samples, n_base))

        for inner_train_idx, inner_val_idx in splitter.split(X_train):
            X_it, y_it = X_train[inner_train_idx], y_train[inner_train_idx]
            w_it = sample_weights[inner_train_idx] if sample_weights is not None else None
            X_iv = X_train[inner_val_idx]

            for j, builder in enumerate(self.base_builders):
                model = builder(self.random_seed)
                if w_it is not None:
                    model.fit(X_it, y_it, sample_weight=w_it)
                else:
                    model.fit(X_it, y_it)
                oof_meta[inner_val_idx, j] = model.predict(X_iv)

        if self.use_meta_scaler:
            self._meta_scaler = StandardScaler()
            oof_meta_scaled = self._meta_scaler.fit_transform(oof_meta)
        else:
            oof_meta_scaled = oof_meta

        self._meta_model = _build_ridge(alpha=1.0)
        if sample_weights is not None:
            self._meta_model.fit(oof_meta_scaled, y_train, sample_weight=sample_weights)
        else:
            self._meta_model.fit(oof_meta_scaled, y_train)

        self._fitted_base_models = []
        for builder in self.base_builders:
            model = builder(self.random_seed)
            if sample_weights is not None:
                model.fit(X_train, y_train, sample_weight=sample_weights)
            else:
                model.fit(X_train, y_train)
            self._fitted_base_models.append(model)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        meta_features = np.column_stack([m.predict(X) for m in self._fitted_base_models])
        if self._meta_scaler is not None:
            meta_features = self._meta_scaler.transform(meta_features)
        return self._meta_model.predict(meta_features)
