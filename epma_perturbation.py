# -*- coding: utf-8 -*-
"""Physics-informed (EPMA-error-anchored) data augmentation.

Reimplements, independently (the source repo ships no LICENSE), the "M1
Augmented" arm described in Qiao et al. and implemented in their companion
repository (foxsplendid/ml-thermobarometer-benchmark, src/perturbation.py):
for each training row, draw `n_aug` synthetic replicates by perturbing every
oxide with Gaussian noise whose scale is anchored to that oxide's own EPMA
analytical-precision tier (major oxides ~3% relative error, minor/trace
oxides ~8%) rather than an arbitrary, tuned noise level. The error tiers
follow the two-tier EPMA error model operationalized from Ágreda-López et al.
(2024, Computers & Geosciences, doi:10.1016/j.cageo.2024.105707).

This module is shared by both the Qiao et al. reproduction (Track A,
`qiao_reproduction/`) and the CLR/ILR compositional track (Track B,
`compositional_track/`), so the error table has a single source of truth.

Caller contract, matching the paper's own rule: perturb only the training
fold, and perturb *raw* wt% oxide values *before* any downstream transform
(scaling, CLR/ILR) — the error model is defined in raw-wt% space, so applying
it after a log-ratio transform would be the wrong error model in the wrong
space.
"""

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_OXIDE_REL_ERR: Dict[str, float] = {
    # Major oxides: ~3% relative EPMA error
    "SiO2": 0.03,
    "Al2O3": 0.03,
    "FeO": 0.03,
    "FeOt": 0.03,
    "MgO": 0.03,
    "CaO": 0.03,
    # Minor/trace oxides: ~8% relative EPMA error
    "TiO2": 0.08,
    "Cr2O3": 0.08,
    "MnO": 0.08,
    "Na2O": 0.08,
    "K2O": 0.08,
    "NiO": 0.08,
    "P2O5": 0.08,
    "H2O": 0.08,
}

_SUFFIX_RE = re.compile(r"[._](cpx|liq)$", re.IGNORECASE)
_PAREN_RE = re.compile(r"\(.*?\)")


def _base_oxide_name(feature_name: str) -> str:
    """Normalize a feature name to its bare oxide formula for table lookup.

    Strips a trailing '.cpx'/'.liq'/'_Cpx'/'_Liq' phase suffix (lets one
    table serve Qiao et al.'s 'SiO2.cpx'-style names and this project's
    'SiO2_Cpx'-style names), any '(...)' annotation such as '(WT%)'
    (AutomaticRock's 'SIO2(WT%)'-style columns), and a trailing '*'
    ("total iron" notation, e.g. water_prediction's 'FeO*'). Matching
    against the table itself is case-insensitive, so 'SIO2' and 'SiO2'
    both resolve.
    """
    name = _SUFFIX_RE.sub("", feature_name)
    name = _PAREN_RE.sub("", name)
    return name.strip().rstrip("*").strip()


def _lookup_table(oxide_rel_err: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    if oxide_rel_err is None:
        oxide_rel_err = DEFAULT_OXIDE_REL_ERR
    return {k.lower(): v for k, v in oxide_rel_err.items()}


def is_recognized_oxide(feature_name: str, oxide_rel_err: Optional[Dict[str, float]] = None) -> bool:
    """Whether `feature_name` matches a known oxide in the EPMA error table.

    Used to auto-detect the closed-composition subset of a dataset's
    columns (vs. trace-element/other columns that should pass through
    untransformed and unperturbed) without needing a hand-curated column
    list per dataset.
    """
    lookup = _lookup_table(oxide_rel_err)
    return _base_oxide_name(feature_name).lower() in lookup


def recognized_oxide_mask(feature_names: List[str], oxide_rel_err: Optional[Dict[str, float]] = None) -> np.ndarray:
    return np.array([is_recognized_oxide(name, oxide_rel_err) for name in feature_names])


def get_rel_err_vector(
    feature_names: List[str],
    oxide_rel_err: Optional[Dict[str, float]] = None,
    default_rel_err: Optional[float] = None,
    strict: bool = True,
) -> np.ndarray:
    """Look up the per-feature relative-error vector for EPMA perturbation."""
    lookup = _lookup_table(oxide_rel_err)

    base_names = [_base_oxide_name(name) for name in feature_names]
    missing = [
        orig for orig, base in zip(feature_names, base_names)
        if base.lower() not in lookup
    ]
    if missing and (strict or default_rel_err is None):
        raise ValueError(f"Missing EPMA error mapping for feature names: {missing}")

    return np.array([
        lookup.get(base.lower(), default_rel_err)
        for base in base_names
    ])


def epma_perturb(
    X: np.ndarray,
    rel_err_vec: np.ndarray,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Perturb raw wt% values: X_perturbed = X + N(0, rel_err * |X|)."""
    scale = rel_err_vec * np.abs(X)
    noise = rng.normal(0.0, scale, size=X.shape)
    return X + noise


def perturb_with_repeats(
    X: np.ndarray,
    y: np.ndarray,
    rel_err_vec: np.ndarray,
    n_aug: int = 15,
    rng: Optional[np.random.RandomState] = None,
    random_seed: int = 42,
    include_original: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the augmented (X, y) pool: original rows + n_aug perturbed replicates each.

    Train-fold only — never call this on a held-out/test fold.
    """
    if rng is None:
        rng = np.random.RandomState(random_seed)

    X_list = [X] if include_original else []
    y_list = [y] if include_original else []

    for _ in range(n_aug):
        X_list.append(epma_perturb(X, rel_err_vec, rng))
        y_list.append(y)

    return np.vstack(X_list), np.concatenate(y_list)
