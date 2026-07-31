# -*- coding: utf-8 -*-
"""Compositional-data (CLR/ILR) transforms for closed oxide wt% compositions.

Geochemical major-oxide analyses are compositional: they are closed to (near)
100 wt%, so raw Euclidean treatment of the columns introduces the spurious
negative correlations Aitchison (1986) and Buccianti & Grunsky (2014)
describe (GeochemArena README, Limitations). CLR/ILR re-express the
composition as unconstrained log-ratio coordinates before handing it to any
model.

Both transforms are "fit on train, transform test" -- the only thing learned
from data is each column's detection-limit-derived zero-replacement value
(`ClosureZeroReplacer`), fit on the training fold only, exactly like every
other preprocessing step in `benchmark.py`.

Pipeline: close_and_replace_zeros -> clr -> (ilr optionally applies a fixed
orthonormal rotation on top of clr; both live in the same log-ratio space).
"""

from typing import List, Optional

import numpy as np


class ClosureZeroReplacer:
    """Closes a row's oxide subset to sum 100, replacing non-positive entries
    with a small value anchored to that column's own detection limit
    (Martin-Fernandez et al. 2003 multiplicative replacement), so CLR/ILR's
    log() never sees a zero.
    """

    def __init__(self, delta_frac: float = 0.65):
        self.delta_frac = delta_frac
        self.detection_limits_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "ClosureZeroReplacer":
        n_cols = X_train.shape[1]
        limits = np.empty(n_cols)
        for j in range(n_cols):
            positive = X_train[:, j][X_train[:, j] > 0]
            limits[j] = positive.min() if positive.size > 0 else 0.01
        self.detection_limits_ = limits
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.detection_limits_ is None:
            raise RuntimeError("ClosureZeroReplacer.transform called before fit().")

        X = X.copy()
        deltas = self.delta_frac * self.detection_limits_
        for j in range(X.shape[1]):
            zero_mask = X[:, j] <= 0
            X[zero_mask, j] = deltas[j]

        row_sums = X.sum(axis=1, keepdims=True)
        return X / row_sums * 100.0

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def clr(X_closed: np.ndarray) -> np.ndarray:
    """Centered log-ratio: log(x_i) - row-mean(log(x))."""
    log_x = np.log(X_closed)
    return log_x - log_x.mean(axis=1, keepdims=True)


def build_helmert_basis(n_parts: int) -> np.ndarray:
    """Orthonormal (D x D-1) basis for the CLR hyperplane (Egozcue et al. 2003).

    Column j (0-indexed) is the balance between the first j+1 parts and part
    j+2: entries 0..j = 1/sqrt((j+1)(j+2)), entry j+1 = -(j+1)/sqrt((j+1)(j+2)),
    remaining entries 0. ILR(x) = CLR(x) @ V; since V has orthonormal columns,
    CLR(x) = ILR(x) @ V.T recovers the CLR coordinates exactly.
    """
    D = n_parts
    V = np.zeros((D, D - 1))
    for j in range(D - 1):
        k = j + 1
        norm = np.sqrt(k * (k + 1))
        V[:k, j] = 1.0 / norm
        V[k, j] = -k / norm
    return V


def ilr(X_closed: np.ndarray) -> np.ndarray:
    """Isometric log-ratio via CLR + a fixed Helmert orthonormal basis."""
    V = build_helmert_basis(X_closed.shape[1])
    return clr(X_closed) @ V


class CompositionalTransformer:
    """fit/transform wrapper combining closure+zero-replacement with clr or ilr.

    `kind='raw'` is a true no-op (returns X untouched, exactly as
    `benchmark.py`'s existing core track already feeds every model) --
    closure/zero-replacement is a cost paid only by the `clr`/`ilr` arms
    that actually need strictly-positive, closed input.
    """

    def __init__(self, kind: str = "clr", delta_frac: float = 0.65):
        if kind not in ("raw", "clr", "ilr"):
            raise ValueError(f"Unknown transform kind: {kind!r}")
        self.kind = kind
        self.closer = ClosureZeroReplacer(delta_frac=delta_frac)

    def fit(self, X_train: np.ndarray) -> "CompositionalTransformer":
        if self.kind != "raw":
            self.closer.fit(X_train)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "raw":
            return X
        X_closed = self.closer.transform(X)
        return clr(X_closed) if self.kind == "clr" else ilr(X_closed)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)
