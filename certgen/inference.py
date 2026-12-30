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
                       on the scale of the laws (Proposition 9). With
                       correction = 0 (the plug-in test) it uses only
                       W2^2 <= E D^2 (convexity), needs no model of the bias
                       and has asymptotic level alpha for every generator;
                       with the geometric correction sqrt(phi2_P phi2_Q) it
                       is exact in expectation on the scalar-affine family
                       and more powerful.
plugin_upper_bound     the inverted plug-in test: an upper confidence bound
                       for W2(P, Q) with asymptotic coverage.
cantelli_upper_bound   the same with Cantelli's factor and a variance bound
                       valid at every n (Theorem 1).
bounded_upper_bound,   finite-sample versions for laws on a set of known
bounded_equivalence_test
                       diameter R (Proposition 9 (iii), McDiarmid).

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

from .discrepancy import clt_variance, get_discrepancy, pooled_sinkhorn_eps

__all__ = ["PermutationResult", "permutation_test", "same_law_test",
           "minimum_detectable_shift", "minimum_establishable_margin",
           "equivalence_test", "correction_se_geometric", "boundary_sd",
           "observed_sd", "plugin_upper_bound", "cantelli_upper_bound", "bounded_margin",
           "bounded_upper_bound", "bounded_equivalence_test"]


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

    Exactness needs one statistic for every relabelling: a tuning value may
    depend on the pooled rows but not on which of them are labelled X. For
    the Sinkhorn divergence without an explicit `eps`, the regularisation is
    therefore `pooled_sinkhorn_eps` of the pooled rows (with `eps_rel` from
    `stat_kwargs`, default 0.05), held fixed across the splits.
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
        if statistic == "sinkhorn" and "eps" not in kw:
            kw["eps"] = pooled_sinkhorn_eps(X, Y, kw.pop("eps_rel", 0.05))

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
    rejects when D^2 exceeds phi2 + k_a s0). The normal version is an
    approximation without a limit theorem behind it: under Q = P the linear
    term of the expansion of D^2 vanishes and the null law is in general not
    normal but skewed to the right, most of all in low dimension and on few
    atoms (experiments/null_quantiles.py measures it). Needs the
    unconditional spread of `moments` (N >= 4n).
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
                                 power: float = 0.80, mode: str = "plugin",
                                 lam: Optional[float] = None) -> float:
    """Smallest margin delta0 at which `equivalence_test` declares an honest
    generator (Q = P) equivalent with probability `power`.

    mode 'plugin' (no correction; 'free' is accepted as its older name):
    D^2 has mean phi2 under Q = P, so the margin must exceed about
    sqrt(phi2): an evaluation at size n cannot certify closeness below the
    floor without a model of the bias. mode 'debiased' (geometric
    correction, mean 0 under Q = P):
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
    if mode not in ("plugin", "free", "debiased"):
        raise ValueError("mode must be 'plugin' or 'debiased'")
    base = moments.phi2 if mode in ("plugin", "free") else 0.0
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
                     alpha: float = 0.05, correction: float = 0.0,
                     correction_se: float = 0.0) -> dict:
    """Test of H0: W2(P, Q) >= delta0 against H1: W2(P, Q) < delta0
    (manuscript Proposition 9).

    The statistic is d2_obs - correction; equivalence is declared when it is
    at most delta0^2 - z_{1-alpha} s, and the p-value is
    Phi((statistic - delta0^2) / s), with s = sqrt(sd^2 + correction_se^2).

    correction = 0 (the plug-in test): under H0, E D^2 >= W2^2 >= delta0^2
    for every generator by convexity, so the test needs no model of the
    bias; its level is asymptotic, through the normal approximation of D^2
    with standard deviation sd (Proposition 9 (i)).
    correction = sqrt(phi2_P phi2_Q) (debiased): exact in expectation for
    generators of the scalar-affine family, whose plug-in bias is
    lam phi2_P = sqrt(phi2_P phi2_Q). With estimated floors its level is
    alpha only if the error of the correction is small against sd
    (Proposition 9 (ii)); otherwise pass its standard error as
    `correction_se` (delta method, `correction_se_geometric`), which is added
    in quadrature. For generators off the family its level is measured, and it
    fails for a generator that has collapsed onto fewer dimensions than the
    data, where the correction exceeds the bias. The diagnostics of `evaluate`
    miss mild cases, so use the plug-in test unless the generator is known to
    be on the family (experiments/equivalence_test.py).
    """
    if sd <= 0 or not np.isfinite(sd):
        raise ValueError("sd must be positive")
    if correction_se < 0 or not np.isfinite(correction_se):
        raise ValueError("correction_se must be finite and non-negative")
    s = float(np.sqrt(sd ** 2 + correction_se ** 2))
    stat = float(d2_obs - correction)
    zstat = (stat - delta0 ** 2) / s
    p = float(norm.cdf(zstat))
    return {"statistic": stat, "delta0": float(delta0), "sd": s,
            "z": float(zstat), "p_value": p, "equivalent": bool(p <= alpha),
            "alpha": float(alpha), "correction": float(correction),
            "correction_se": float(correction_se)}


def correction_se_geometric(phi2_p: float, se_p: float, phi2_q: float,
                            se_q: float) -> float:
    """Delta-method standard error of sqrt(phi2_P phi2_Q) from independent
    estimates of the two floors with standard errors se_p and se_q:
    sqrt((phi2_Q / phi2_P) se_p^2 / 4 + (phi2_P / phi2_Q) se_q^2 / 4)."""
    if phi2_p <= 0 or phi2_q <= 0:
        raise ValueError("the floors must be positive")
    return float(0.5 * np.sqrt(phi2_q / phi2_p * se_p ** 2 + phi2_p / phi2_q * se_q ** 2))


def plugin_upper_bound(d2_obs: float, sd: float, alpha: float = 0.05) -> float:
    """Upper confidence bound sqrt(d2_obs + z_{1-alpha} sd) for W2(P, Q).

    It inverts the plug-in equivalence test and needs no model of the bias,
    no Lipschitz constant and no triangle inequality: W2^2 <= E D^2 by
    convexity. Its coverage is asymptotic, through the normal approximation
    of D^2 (Proposition 9 (i)); `bounded_upper_bound` gives a finite-sample
    bound for laws on a set of known diameter.
    """
    return float(np.sqrt(max(d2_obs + _z(1 - alpha) * sd, 0.0)))


def cantelli_upper_bound(d2_obs: float, variance: float, alpha: float = 0.05) -> float:
    """Upper confidence bound (d2_obs + k V^{1/2})^{1/2} for W2(P, Q) with
    Cantelli's factor k = ((1 - alpha) / alpha)^{1/2}.

    With V a bound of Var D^2, its coverage is at least 1 - alpha at every n
    and for every pair of laws with finite fourth moments, without a normal
    approximation (manuscript Theorem 1 (ii)); `potential_variance_bound`
    estimates such a V without bias, and the average of several estimates
    should be used, since the statement is about V itself. The margin is
    k / z_{1-alpha} (2.65 at alpha = 0.05) times that of `plugin_upper_bound`
    for the same variance, and far below `bounded_margin`."""
    if variance < 0 or not np.isfinite(variance) or not 0 < alpha < 1:
        raise ValueError("need a finite variance >= 0 and 0 < alpha < 1")
    return float(np.sqrt(d2_obs + np.sqrt((1.0 - alpha) / alpha * variance)))


def bounded_margin(n: int, diameter: float, alpha: float = 0.05) -> float:
    """R^2 (log(1/alpha) / n)^{1/2}: the deviation of D^2 below its mean that
    has probability at most alpha for laws on a set of diameter R.

    Each of the 2n points changes D^2 by at most R^2 / n when it is replaced
    (manuscript Proposition 9 (iii)), so McDiarmid's inequality gives
    P(D^2 <= E D^2 - t) <= exp(-n t^2 / R^4) for every n and every law on the
    set, atoms and any dimension allowed."""
    if n < 1 or diameter <= 0 or not 0 < alpha < 1:
        raise ValueError("need n >= 1, diameter > 0 and 0 < alpha < 1")
    return float(diameter ** 2 * np.sqrt(np.log(1.0 / alpha) / n))


def bounded_upper_bound(d2_obs: float, n: int, diameter: float,
                        alpha: float = 0.05) -> float:
    """Finite-sample upper confidence bound (d2_obs + bounded_margin)^{1/2}
    for W2(P, Q) when both laws live on a set of diameter R: coverage at
    least 1 - alpha for every n (Proposition 9 (iii)). It needs no normal
    approximation and no model of the bias, and is wider than
    `plugin_upper_bound` by a margin of order R^2 n^{-1/2}."""
    return float(np.sqrt(d2_obs + bounded_margin(n, diameter, alpha)))


def bounded_equivalence_test(d2_obs: float, n: int, delta0: float,
                             diameter: float, alpha: float = 0.05) -> dict:
    """Finite-sample test of H0: W2(P, Q) >= delta0 for laws on a set of
    diameter R (Proposition 9 (iii)): equivalence is declared when
    d2_obs <= delta0^2 - bounded_margin(n, R, alpha), and the p-value
    exp(-n (delta0^2 - d2_obs)_+^2 / R^4) (one when d2_obs >= delta0^2) has
    P(p <= a) <= a under H0 for every n."""
    if delta0 <= 0:
        raise ValueError("delta0 must be positive")
    margin = bounded_margin(n, diameter, alpha)
    gap = delta0 ** 2 - float(d2_obs)
    p = float(np.exp(-n * gap ** 2 / diameter ** 4)) if gap > 0 else 1.0
    return {"statistic": float(d2_obs), "delta0": float(delta0), "margin": margin,
            "p_value": p, "equivalent": bool(d2_obs <= delta0 ** 2 - margin),
            "alpha": float(alpha), "n": int(n), "diameter": float(diameter)}
