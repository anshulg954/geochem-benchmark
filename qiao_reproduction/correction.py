# -*- coding: utf-8 -*-
"""Prediction-bias correction (M3): none, or a segmented-linear recalibration.

Reimplements, independently (no LICENSE in the source repo), the behavior of
`NoCorrection`/`SegmentedLinearCorrector` in foxsplendid/
ml-thermobarometer-benchmark's `src/correction_modules.py`: fit on
out-of-fold CV predictions (never on the held-out test set), split the
predicted range into `n_segments` quantile bins, fit an independent
y_true ~ y_pred linear recalibration per bin, and clip corrected predictions
to the training target range.
"""

from typing import Any, Dict, List, Optional

import numpy as np

DEFAULT_N_SEGMENTS = 3
DEFAULT_SEGMENT_QUANTILES = [1 / 3, 2 / 3]
MIN_SEGMENT_SAMPLES = 5


class NoCorrection:
    def fit(self, y_true_train: np.ndarray, y_pred_train: np.ndarray) -> Any:
        return None

    def apply(self, corr_model: Any, y_pred: np.ndarray) -> np.ndarray:
        return y_pred.copy()


class SegmentedLinearCorrector:

    def __init__(self, n_segments: int = DEFAULT_N_SEGMENTS,
                 quantiles: Optional[List[float]] = None,
                 clip_to_train_range: bool = True):
        self.n_segments = n_segments
        self.quantiles = quantiles if quantiles is not None else DEFAULT_SEGMENT_QUANTILES
        self.clip_to_train_range = clip_to_train_range

    def fit(self, y_true_train: np.ndarray, y_pred_train: np.ndarray) -> Dict[str, Any]:
        from sklearn.linear_model import LinearRegression

        boundaries = [y_pred_train.min()]
        for q in self.quantiles:
            boundaries.append(np.percentile(y_pred_train, q * 100))
        boundaries.append(y_pred_train.max())

        segment_models = []
        for i in range(len(boundaries) - 1):
            if i == len(boundaries) - 2:
                mask = (y_pred_train >= boundaries[i]) & (y_pred_train <= boundaries[i + 1])
            else:
                mask = (y_pred_train >= boundaries[i]) & (y_pred_train < boundaries[i + 1])

            if np.sum(mask) < MIN_SEGMENT_SAMPLES:
                segment_models.append(None)
                continue

            model = LinearRegression()
            model.fit(y_pred_train[mask].reshape(-1, 1), y_true_train[mask])
            segment_models.append(model)

        return {
            "boundaries": boundaries,
            "segment_models": segment_models,
            "y_min": float(np.min(y_true_train)),
            "y_max": float(np.max(y_true_train)),
            "clip_to_train_range": self.clip_to_train_range,
        }

    def apply(self, corr_model: Dict[str, Any], y_pred: np.ndarray) -> np.ndarray:
        boundaries = corr_model["boundaries"]
        segment_models = corr_model["segment_models"]
        y_corr = np.copy(y_pred)

        for i, model in enumerate(segment_models):
            if model is None:
                continue
            if i == len(segment_models) - 1:
                mask = (y_pred >= boundaries[i]) & (y_pred <= boundaries[i + 1])
            else:
                mask = (y_pred >= boundaries[i]) & (y_pred < boundaries[i + 1])
            if np.sum(mask) > 0:
                y_corr[mask] = model.predict(y_pred[mask].reshape(-1, 1))

        if corr_model.get("clip_to_train_range"):
            y_corr = np.clip(y_corr, corr_model["y_min"], corr_model["y_max"])

        return y_corr


def get_correction(name: str):
    name = name.lower().strip()
    if name == "none":
        return NoCorrection()
    if name == "segmented":
        return SegmentedLinearCorrector()
    raise ValueError(f"Unknown correction module: {name!r}")
