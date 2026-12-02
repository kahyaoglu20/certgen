"""
Embeddings of tabular rows in R^p.

A transport distance is defined only after the rows have been embedded, and
no embedding is canonical. Two transforms are provided; both are fitted on
real rows only and applied unchanged to generated rows.

Standardizer            (x - mean) / sd per column (certgen.baselines).
NormalScoreTransformer  each column is replaced by the normal score of its
                        mid-rank under the real empirical distribution,
                        Phi^-1((rank - 1/2) / N), interpolated between the
                        distinct real values and clipped outside their range.
                        It keeps the dependence between columns (the copula)
                        and removes the influence of extreme rows, which can
                        dominate a squared-cost distance on standardised
                        columns.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.stats import norm

from .baselines import Standardizer

__all__ = ["Standardizer", "NormalScoreTransformer", "top_row_variance_share"]


class NormalScoreTransformer:
    """Per-column normal-score transform fitted on real rows.

    For a column with distinct sorted real values u_1 < ... < u_k and mid-rank
    empirical distribution F(u_i) = (#{x < u_i} + #{x = u_i} / 2) / N, a value
    y maps to Phi^-1(F(y)), with F interpolated linearly between the u_i and
    held at F(u_1) below u_1 and at F(u_k) above u_k. Tied real values share
    one score, so discrete columns stay discrete.
    """

    def __init__(self):
        self.values_: Optional[List[np.ndarray]] = None
        self.cdf_: Optional[List[np.ndarray]] = None
        self.n_: int = 0

    def fit(self, X: np.ndarray) -> "NormalScoreTransformer":
        X = np.asarray(X, float)
        N = len(X)
        if N < 2:
            raise ValueError("need at least two rows to fit")
        self.values_, self.cdf_, self.n_ = [], [], N
        for j in range(X.shape[1]):
            u, counts = np.unique(X[:, j], return_counts=True)
            below = np.concatenate([[0], np.cumsum(counts)[:-1]])
            self.values_.append(u)
            self.cdf_.append((below + 0.5 * counts) / N)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.values_ is None:
            raise RuntimeError("NormalScoreTransformer.fit must be called first")
        X = np.asarray(X, float)
        out = np.empty_like(X)
        for j, (u, F) in enumerate(zip(self.values_, self.cdf_)):
            if len(u) == 1:
                out[:, j] = 0.0
                continue
            out[:, j] = norm.ppf(np.interp(X[:, j], u, F))
        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def top_row_variance_share(X: np.ndarray, k: Optional[int] = None) -> np.ndarray:
    """For every column, the share of its sum of squared deviations carried
    by its k most extreme rows (default: 0.1% of the rows, at least one).

    A value near 1 means that a handful of rows carries the column's
    variance; on standardised columns such rows dominate any squared-cost
    distance. For a standardised column the share of a single row is at most
    (N - 1) / N, attained when one row carries all of it.
    """
    X = np.asarray(X, float)
    N = len(X)
    k = max(1, int(round(0.001 * N))) if k is None else int(k)
    dev2 = (X - X.mean(0)) ** 2
    tot = dev2.sum(0)
    top = np.sort(dev2, axis=0)[::-1][:k].sum(0)
    return np.where(tot > 0, top / np.where(tot > 0, tot, 1.0), 0.0)
