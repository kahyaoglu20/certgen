"""
Tests of a generated sample against real data.

permutation_test       the pooled permutation test of "same law": exact for
                       every n, N and law when the pooled rows are
                       exchangeable (manuscript Proposition 7; the counting
                       argument is machine-checked in
                       formal/CertgenFormal/Exchangeable.lean).
same_law_test          the same, with the standardiser fitted on real rows
                       outside the pooled reference, so that the pooled rows
                       stay exchangeable after standardisation.
minimum_detectable_shift
                       the smallest translation that the test detects at
                       (alpha, power), from the exact moments of
                       certgen.moments (Proposition 8).
equivalence_test       H0: W2(P, Q) >= delta0 against H1: W2(P, Q) < delta0
                       on the scale of the laws. With correction = 0 it uses
                       only W2^2 <= E D^2 (convexity) and is valid for every
                       generator; with the geometric correction
                       sqrt(phi2_P phi2_Q) it is exact in expectation on the
                       scalar-affine family and more powerful.
plugin_upper_bound     the inverted assumption-free test: an upper
                       confidence bound for W2(P, Q).

The replicate p-values of certgen.floor compare a fresh generated sample
with re-splits of one pool and are not calibrated when 2n is a large share
of N; they are kept as descriptions of the pool.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import norm

from .discrepancy import clt_variance, get_discrepancy

__all__ = ["PermutationResult", "permutation_test", "same_law_test",
           "minimum_detectable_shift", "minimum_establishable_margin",
           "equivalence_test", "boundary_sd", "observed_sd",
           "plugin_upper_bound"]


@dataclass
class PermutationResult:
    """Outcome of `permutation_test`.

    p_hi = (1 + #{b : T_b >= T}) / (B + 1) is small when the samples are
    farther apart than exchangeable splits of their union (distinguishable);
    p_lo = (1 + #{b : T_b <= T}) / (B + 1) is small when they are closer
    (a sample that shares rows with the reference).
    """
    observed: float
    null: np.ndarray
    n_perm: int
    p_hi: float
    p_lo: float
    statistic: str
    n: int

    def summary(self) -> str:
        return (f"pooled permutation test [{self.statistic}] n={self.n} "
                f"B={self.n_perm}: T={self.observed:.6g}, p_hi={self.p_hi:.4f}, "
                f"p_lo={self.p_lo:.4f}")


def _assign(C: np.ndarray) -> float:
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


def permutation_test(X: np.ndarray, Y: np.ndarray, n_perm: int = 99,
                     statistic: str = "w2sq", seed: int = 0,
                     stat_kwargs: Optional[dict] = None,
                     pool_matrix_max_n: int = 4096) -> PermutationResult:
    """Pooled permutation test of H0: X and Y are samples of one law.

    The 2n rows of the pool are split uniformly at random `n_perm` times and
    the observed statistic is ranked among the split statistics. Under H0
    the pooled rows are exchangeable and both p-values are exact,
    P(p <= a) <= a for every a, n, N and law (Hemerik and Goeman 2018).
    For W2 the squared distance is used; its p-values are those of W2. Up to
    `pool_matrix_max_n` rows per side the pooled cost matrix is computed
    once and every split reads its block from it.
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("expected two 2-D arrays with the same number of columns")
    n = len(X)
    if len(Y) != n:
        raise ValueError("the permutation test is implemented for equal sizes")
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    rng = np.random.default_rng(seed)
    Z = np.vstack([X, Y])
    kw = dict(stat_kwargs or {})
    if statistic in ("w2sq", "w2"):
        if n <= pool_matrix_max_n:
            Cz = cdist(Z, Z, "sqeuclidean")

            def stat(ia, ib):
                return _assign(Cz[np.ix_(ia, ib)])
        else:
            def stat(ia, ib):
                return _assign(cdist(Z[ia], Z[ib], "sqeuclidean"))
    else:
        fn: Callable = get_discrepancy(statistic)

        def stat(ia, ib):
            return float(fn(Z[ia], Z[ib], **kw))
    idx = np.arange(2 * n)
    obs = stat(idx[:n], idx[n:])
    null = np.empty(n_perm)
    for b in range(n_perm):
        p = rng.permutation(2 * n)
        null[b] = stat(p[:n], p[n:])
    p_hi = float((1 + np.sum(null >= obs)) / (n_perm + 1))
    p_lo = float((1 + np.sum(null <= obs)) / (n_perm + 1))
    return PermutationResult(obs, null, int(n_perm), p_hi, p_lo, statistic, n)


def same_law_test(X_real: np.ndarray, X_gen: np.ndarray, n: Optional[int] = None,
                  n_perm: int = 99, standardize: bool = True, seed: int = 0,
                  statistic: str = "w2sq") -> PermutationResult:
    """`permutation_test` of a generated sample against a real reference.

    A reference of n real rows is drawn; when `standardize`, the columns are
    standardised with a transform fitted on the remaining real rows, which
    are disjoint from the pool, so the transform does not depend on which
    pooled rows are labelled real. n defaults to min(N - 2, len(X_gen))
    capped at N // 2.
    """
    from .baselines import Standardizer
    X_real, X_gen = np.asarray(X_real, float), np.asarray(X_gen, float)
    N = len(X_real)
    n = int(n or min(N // 2, len(X_gen)))
    if n < 2 or n > N - 2 or n > len(X_gen):
        raise ValueError(f"n={n} is not compatible with N={N} real and "
                         f"{len(X_gen)} generated rows")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    ref, rest = perm[:n], perm[n:]
    Xr, Yg = X_real[ref], X_gen[rng.permutation(len(X_gen))[:n]]
    if standardize:
        st = Standardizer().fit(X_real[rest])
        Xr, Yg = st.transform(Xr), st.transform(Yg)
    return permutation_test(Xr, Yg, n_perm=n_perm, statistic=statistic,
                            seed=seed + 1)


def _z(q: float) -> float:
    return float(norm.ppf(q))


def minimum_detectable_shift(moments, alpha: float = 0.05, power: float = 0.80,
                             lam: Optional[float] = None,
                             method: str = "normal") -> float:
    """Smallest |v| for which the one-sided same-law test detects P(. - v).

    With the exact moments E D_v^2 = phi2 + d^2 and
    Var D_v^2 = s0^2 + 8 d^2 lam / n (lam = u' Cov u, the worst direction by
    default), the threshold solves

        d^2 = k_a s0 + k_b sqrt(s0^2 + 8 d^2 lam / n),

    with k = z quantiles (method 'normal') or Cantelli factors
    sqrt((1 - q) / q) (method 'cantelli', distribution-free for the test that
    rejects when D^2 exceeds phi2 + k_a s0). Needs the unconditional spread
    of `moments` (N >= 4n).
    """
    if not moments.spreads_available:
        raise ValueError("the null spread is not available (N < 4n); measure "
                         "null_moments on more rows")
    if method == "normal":
        ka, kb = _z(1 - alpha), _z(power)
    elif method == "cantelli":
        ka = float(np.sqrt((1 - alpha) / alpha))
        kb = float(np.sqrt(power / (1 - power)))
    else:
        raise ValueError("method must be 'normal' or 'cantelli'")
    s0 = moments.sd_d2
    lam = moments.lam_max if lam is None else float(lam)
    c = 8.0 * lam / moments.n
    a = ka * s0
    # (d2 - a)^2 = kb^2 (s0^2 + c d2), root with d2 >= a
    B = 2 * a + kb ** 2 * c
    disc = B ** 2 - 4 * (a ** 2 - kb ** 2 * s0 ** 2)
    d2 = 0.5 * (B + np.sqrt(max(disc, 0.0)))
    return float(np.sqrt(d2))


def minimum_establishable_margin(moments, alpha: float = 0.05,
                                 power: float = 0.80, mode: str = "free",
                                 lam: Optional[float] = None) -> float:
    """Smallest margin delta0 at which `equivalence_test` declares an honest
    generator (Q = P) equivalent with probability `power`.

    mode 'free' (no correction): D^2 has mean phi2 under Q = P, so the
    margin must exceed about sqrt(phi2): an evaluation at size n cannot
    certify closeness below the floor without an assumption on the
    generator. mode 'debiased' (geometric correction, mean 0 under Q = P):
    the margin is the dual of the minimum detectable shift, with the roles
    of alpha and the power exchanged. Both use the boundary spread
    `boundary_sd` in the worst direction.
    """
    if not moments.spreads_available:
        raise ValueError("the null spread is not available (N < 4n)")
    ka, kb = _z(1 - alpha), _z(power)
    s0 = moments.sd_d2
    lam = moments.lam_max if lam is None else float(lam)
    c = 8.0 * lam / moments.n
    base = moments.phi2 if mode == "free" else 0.0
    if mode not in ("free", "debiased"):
        raise ValueError("mode must be 'free' or 'debiased'")
    # d2 = base + kb s0 + ka sqrt(s0^2 + c d2)
    a = base + kb * s0
    B = 2 * a + ka ** 2 * c
    disc = B ** 2 - 4 * (a ** 2 - ka ** 2 * s0 ** 2)
    d2 = 0.5 * (B + np.sqrt(max(disc, 0.0)))
    return float(np.sqrt(d2))


def boundary_sd(moments, delta0: float, lam: Optional[float] = None) -> float:
    """sd of D^2 at a translation boundary |v| = delta0 in the worst
    direction: sqrt(s0^2 + 8 delta0^2 lam_max / n) (exact for translations,
    certgen.moments)."""
    lam = moments.lam_max if lam is None else float(lam)
    return float(np.sqrt(moments.sd_d2 ** 2 + 8.0 * delta0 ** 2 * lam / moments.n))


def observed_sd(X: np.ndarray, Y: np.ndarray, null_sd_d2: float = 0.0) -> float:
    """sd of D^2 at the observed pair: the plug-in variance of the central
    limit theorem from optimal potentials plus the same-law variance, which
    the limit theorem does not see (exact sum for translations)."""
    return float(np.sqrt(clt_variance(X, Y) + null_sd_d2 ** 2))


def equivalence_test(d2_obs: float, delta0: float, sd: float,
                     alpha: float = 0.05, correction: float = 0.0) -> dict:
    """Test of H0: W2(P, Q) >= delta0 against H1: W2(P, Q) < delta0.

    The statistic is d2_obs - correction; equivalence is declared when it is
    at most delta0^2 - z_{1-alpha} sd, and the p-value is
    Phi((statistic - delta0^2) / sd).

    correction = 0 (assumption-free): under H0, E D^2 >= W2^2 >= delta0^2
    for every generator by convexity, so the test is valid up to the normal
    approximation of D^2 with standard deviation sd.
    correction = sqrt(phi2_P phi2_Q) (debiased): exact in expectation for
    generators of the scalar-affine family, whose plug-in bias is
    lam phi2_P = sqrt(phi2_P phi2_Q); for other generators its size is an
    empirical matter.
    """
    if sd <= 0 or not np.isfinite(sd):
        raise ValueError("sd must be positive")
    stat = float(d2_obs - correction)
    zstat = (stat - delta0 ** 2) / sd
    p = float(norm.cdf(zstat))
    return {"statistic": stat, "delta0": float(delta0), "sd": float(sd),
            "z": float(zstat), "p_value": p, "equivalent": bool(p <= alpha),
            "alpha": float(alpha), "correction": float(correction)}


def plugin_upper_bound(d2_obs: float, sd: float, alpha: float = 0.05) -> float:
    """Upper confidence bound sqrt(d2_obs + z_{1-alpha} sd) for W2(P, Q).

    It inverts the assumption-free equivalence test and needs no Lipschitz
    constant, no triangle inequality and no assumption on the generator
    beyond the normal approximation of D^2: W2^2 <= E D^2 by convexity.
    """
    return float(np.sqrt(max(d2_obs + _z(1 - alpha) * sd, 0.0)))
