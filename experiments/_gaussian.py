"""Exact squared 2-Wasserstein distance between Gaussian laws, the ground
truth of the simulation studies (equivalence_test, skill_scale,
statistic_comparison)."""
from __future__ import annotations

import numpy as np


def _sqrt_psd(S: np.ndarray) -> np.ndarray:
    w, U = np.linalg.eigh(0.5 * (S + S.T))
    return (U * np.sqrt(np.clip(w, 0.0, None))) @ U.T


def bures(S1, S2, dm=None) -> float:
    """W2^2(N(m1, S1), N(m2, S2))
    = |m1 - m2|^2 + tr S1 + tr S2 - 2 tr (S1^{1/2} S2 S1^{1/2})^{1/2},
    dm = m1 - m2 (None for equal means). Square roots are taken by symmetric
    eigendecomposition, and the covariance term is clipped at zero, which
    rounding can cross when S2 is close to S1."""
    S1, S2 = np.asarray(S1, float), np.asarray(S2, float)
    r = _sqrt_psd(S1)
    M = r @ S2 @ r
    w = np.linalg.eigvalsh(0.5 * (M + M.T))
    b = float(np.trace(S1) + np.trace(S2) - 2.0 * np.sqrt(np.clip(w, 0.0, None)).sum())
    return max(b, 0.0) + (0.0 if dm is None else float(np.dot(dm, dm)))
