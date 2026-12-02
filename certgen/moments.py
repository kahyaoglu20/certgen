"""
The same-law distance and its moments.

For a law P on R^p and a per-side size n, with X_n, X'_n independent
samples of P and D the plug-in W2 between their empirical measures,

    phi(n)  = E D(X_n, X'_n)       the population floor,
    phi2(n) = E D^2(X_n, X'_n)     its squared counterpart.

They are estimands; certgen.floor and `null_moments` estimate them from
disjoint subsamples of N real rows. Three exact facts organise everything
the package reports (manuscript, Section 3 and Appendix A; the identity is
machine-checked in formal/CertgenFormal/Translation.lean):

1. Scalar-affine identity. For T(y) = c + v + lam (y - c) with lam > 0 the
   optimal assignment between X and T(Y) is the one between X and Y, and

       D^2(X, TY) = lam D^2(X, Y) + (1 - lam) A + lam (lam - 1) B
                    + |v|^2 - 2 <v, (xbar - c) - lam (ybar - c)>,

   with A = mean |x_i - c|^2 and B = mean |y_i - c|^2.

2. Exact moments. If X and Y are independent samples of P, c is the mean of
   P and tau^2 = tr Cov P, then for Q = T#P

       E D^2(X, TY) = W2^2(P, Q) + lam phi2(n),
       W2^2(P, Q)   = |v|^2 + (1 - lam)^2 tau^2,

   and for a translation (lam = 1) Var D^2 = Var D0^2 + 8 v' Cov(P) v / n.
   The plug-in bias of a contracted generator (lam < 1) is smaller than the
   same-law bias, and over the dilation family E D^2 is smallest at
   lam* = 1 - phi2 / (2 tau^2) < 1: the raw distance, and any score that
   subtracts the data floor alone, rewards under-dispersion.

3. Convexity. For every pair of laws W2^2(P, Q) <= E D^2(X_n, Y_n), and
   E W2^2(P, P_n) <= phi2(n); with Minkowski's inequality this brackets the
   population distance by computable quantities,

       sqrt(E D^2) - sqrt(phi2_P) - sqrt(phi2_Q) <= W2(P, Q) <= sqrt(E D^2).

Spreads. Re-splitting one pool of N rows gives draws of D that are
conditionally dependent: their variance is the variance given the pool,
which is much smaller than the variance between independent samples when
2n is a large share of N. `null_moments` therefore estimates spreads only
from disjoint blocks: each round partitions a random permutation of the rows
into floor(N / 2n) disjoint pairs of halves, whose distances are independent,
and the variance is the mean of the within-round sample variances. This
needs N >= 4n; with fewer rows only the levels are estimated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

__all__ = ["NullMoments", "null_moments", "same_law_blocks", "affine_statistics",
           "affine_d2", "measurement_bracket", "dilation_optimum",
           "affine_w2sq"]


def _w2sq(A: np.ndarray, B: np.ndarray) -> float:
    C = cdist(A, B, "sqeuclidean")
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


def same_law_blocks(X: np.ndarray, n: int, rounds: int, seed: int = 0):
    """Squared distances between disjoint halves, organised in rounds.

    Returns (values, round_index): in each round a random permutation of the
    rows is cut into k = floor(N / 2n) disjoint pairs of n rows, so the k
    values of one round are independent draws of D^2(X_n, X'_n).
    """
    X = np.asarray(X, float)
    N = len(X)
    k = N // (2 * n)
    if k < 1:
        raise ValueError(f"need N >= 2n (N={N}, n={n})")
    rng = np.random.default_rng(seed)
    vals, rid = [], []
    for r in range(rounds):
        perm = rng.permutation(N)
        for b in range(k):
            idx = perm[2 * n * b: 2 * n * (b + 1)]
            vals.append(_w2sq(X[idx[:n]], X[idx[n:]]))
            rid.append(r)
    return np.asarray(vals), np.asarray(rid)


@dataclass
class NullMoments:
    """Moments of the same-law squared distance at per-side size n.

    phi2 and phi estimate E D^2 and E D; sd_d2 and sd_d are unconditional
    standard deviations from disjoint blocks (nan when N < 4n). sigma, mean,
    tau2 and lam_max describe the law itself; r = sqrt(phi2 / tau2) is the
    floor relative to the data scale.
    """
    n: int
    N: int
    phi2: float
    phi: float
    sd_d2: float
    sd_d: float
    se_phi2: float
    n_draws: int
    blocks_per_round: int
    tau2: float
    lam_max: float
    mean: np.ndarray
    sigma: np.ndarray
    values: np.ndarray
    warnings: List[str] = field(default_factory=list)

    @property
    def r(self) -> float:
        """Floor relative to the data scale, sqrt(phi2 / tau2)."""
        return float(np.sqrt(self.phi2 / self.tau2)) if self.tau2 > 0 else float("nan")

    @property
    def lam_star(self) -> float:
        """Dilation factor that minimises E D^2 over the family
        m + lam (Y - m): 1 - phi2 / (2 tau2)."""
        return dilation_optimum(self.phi2, self.tau2)

    @property
    def spreads_available(self) -> bool:
        return bool(np.isfinite(self.sd_d2))

    def predict(self, v: Optional[np.ndarray] = None, lam: float = 1.0) -> dict:
        """Predicted moments of D^2 for the generator m + v + lam (Y - m).

        The mean is exact (fact 2 of the module docstring). The variance is
        exact for translations (lam = 1); for lam != 1 it needs joint moments
        of (D0^2, A, B) and is left to `affine_d2` on observed pairs.
        """
        v = np.zeros(len(self.mean)) if v is None else np.asarray(v, float)
        w2sq = affine_w2sq(v, lam, self.tau2)
        out = {"w2sq": w2sq, "mean_d2": w2sq + lam * self.phi2,
               "bias": lam * self.phi2}
        if lam == 1.0 and self.spreads_available:
            out["var_d2"] = self.sd_d2 ** 2 + 8.0 * float(v @ self.sigma @ v) / self.n
        else:
            out["var_d2"] = float("nan")
        return out

    def summary(self) -> str:
        L = [f"same-law moments at n={self.n} (N={self.N}, {self.n_draws} draws, "
             f"{self.blocks_per_round} disjoint blocks per round)",
             f"  phi2 = E D^2 = {self.phi2:.6g}   phi = E D = {self.phi:.6g}   "
             f"r = {self.r:.4f}",
             f"  sd(D^2) = {self.sd_d2:.4g}   sd(D) = {self.sd_d:.4g}   "
             f"tau^2 = {self.tau2:.4g}   lambda_max = {self.lam_max:.4g}",
             f"  under-dispersion optimum lam* = {self.lam_star:.4f}"]
        L += [f"  [!] {w}" for w in self.warnings]
        return "\n".join(L)


def null_moments(X: np.ndarray, n: int, n_draws: int = 64, seed: int = 0) -> NullMoments:
    """Estimate phi2(n), phi(n) and the unconditional spreads at size n.

    `n_draws` disjoint-block distances are computed (rounded up to whole
    rounds). The level estimates are unbiased for any N >= 2n; the spreads
    need N >= 4n and come from the within-round variances.
    """
    X = np.asarray(X, float)
    N, p = X.shape
    if n < 2:
        raise ValueError("n must be at least 2")
    k = N // (2 * n)
    if k < 1:
        raise ValueError(f"need N >= 2n (N={N}, n={n})")
    rounds = int(np.ceil(n_draws / k))
    vals, rid = same_law_blocks(X, n, rounds, seed=seed)
    warn: List[str] = []
    if k >= 2:
        groups = [vals[rid == r] for r in range(rounds)]
        var_d2 = float(np.mean([g.var(ddof=1) for g in groups]))
        var_d = float(np.mean([np.sqrt(g).var(ddof=1) for g in groups]))
        sd_d2, sd_d = float(np.sqrt(var_d2)), float(np.sqrt(var_d))
        # the round means are independent across rounds
        se = float(np.std([g.mean() for g in groups], ddof=1) / np.sqrt(rounds)) \
            if rounds > 1 else sd_d2 / np.sqrt(len(vals))
    else:
        sd_d2 = sd_d = float("nan")
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else float("nan")
        warn.append(f"N = {N} < 4n = {4 * n}: draws share rows, so only the "
                    "levels phi2 and phi are estimated; spreads need N >= 4n.")
    if k == 2 or k == 3:
        warn.append(f"only {k} disjoint blocks per round; the spread estimates "
                    "are unbiased but noisy.")
    Xc = X - X.mean(0)
    S = np.atleast_2d(np.cov(X, rowvar=False))
    lam_max = float(np.linalg.eigvalsh(S).max())
    tau2 = float((Xc ** 2).sum(1).mean())
    return NullMoments(n=int(n), N=int(N), phi2=float(vals.mean()),
                       phi=float(np.sqrt(vals).mean()), sd_d2=sd_d2, sd_d=sd_d,
                       se_phi2=se, n_draws=int(len(vals)), blocks_per_round=int(k),
                       tau2=tau2, lam_max=lam_max, mean=X.mean(0), sigma=S,
                       values=vals, warnings=warn)


def affine_w2sq(v: np.ndarray, lam: float, tau2: float) -> float:
    """W2^2(P, Q) for Q the law of m + v + lam (Y - m), Y ~ P, lam >= 0:
    |v|^2 + (1 - lam)^2 tau^2 (the map is the gradient of a convex quadratic,
    hence optimal)."""
    v = np.asarray(v, float)
    return float(v @ v + (1.0 - lam) ** 2 * tau2)


def affine_statistics(X: np.ndarray, Y: np.ndarray, c: np.ndarray) -> dict:
    """The quantities of the scalar-affine identity for one pair (X, Y):
    D0^2, A = mean |x - c|^2, B = mean |y - c|^2, xbar - c and ybar - c."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    c = np.asarray(c, float)
    return {"d2": _w2sq(X, Y),
            "A": float(((X - c) ** 2).sum(1).mean()),
            "B": float(((Y - c) ** 2).sum(1).mean()),
            "xbar": X.mean(0) - c, "ybar": Y.mean(0) - c}


def affine_d2(stats, v: np.ndarray, lam: float) -> np.ndarray:
    """D^2(X, c + v + lam (Y - c)) for every stored pair, without solving any
    transport problem: the scalar-affine identity is exact for lam > 0.

    `stats` is one dict of `affine_statistics` or a list of them.
    """
    if lam <= 0:
        raise ValueError("the identity needs lam > 0")
    if isinstance(stats, dict):
        stats = [stats]
    v = np.asarray(v, float)
    out = np.empty(len(stats))
    for i, s in enumerate(stats):
        out[i] = (lam * s["d2"] + (1.0 - lam) * s["A"] + lam * (lam - 1.0) * s["B"]
                  + float(v @ v) - 2.0 * float(v @ (s["xbar"] - lam * s["ybar"])))
    return out


def measurement_bracket(d2_mean: float, phi2_p: float, phi2_q: float):
    """(lower, upper) bounds on W2(P, Q) from E D^2(P_n, Q_n) and the two
    squared floors:  sqrt(E D^2) - sqrt(phi2_P) - sqrt(phi2_Q) <= W2 <=
    sqrt(E D^2). Plug in estimates to obtain estimated bounds."""
    up = float(np.sqrt(max(d2_mean, 0.0)))
    lo = up - float(np.sqrt(max(phi2_p, 0.0))) - float(np.sqrt(max(phi2_q, 0.0)))
    return max(lo, 0.0), up


def dilation_optimum(phi2: float, tau2: float) -> float:
    """lam* = 1 - phi2 / (2 tau2): the dilation factor of the family
    m + lam (Y - m) with the smallest E D^2 = lam phi2 + (1 - lam)^2 tau2."""
    return float(1.0 - phi2 / (2.0 * tau2)) if tau2 > 0 else float("nan")
