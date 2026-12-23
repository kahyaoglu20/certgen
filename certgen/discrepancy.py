"""
Two-sample discrepancies between empirical measures.

Every function compares two finite samples. With equal sizes and uniform
weights, the 2-Wasserstein distance between two empirical measures is a
linear assignment problem and is computed exactly. The plug-in distance is
biased upward as an estimator of the population distance; for every pair of
laws, W2^2(P, Q) <= E W2^2(P_n, Q_n) (joint convexity, see certgen.moments),
and for Q = P the bias is the resolution floor (certgen.floor).

w2_exact             exact assignment (scipy linear_sum_assignment); no
                     regularisation, no slicing; returns W2.
w2_squared           the same on the squared scale, for equal sample sizes.
w2_duals             W2^2 together with optimal dual potentials of the
                     assignment problem (vectorised Bellman-Ford on the
                     reduced costs of the optimal assignment).
w2_squared_multiple  W2^2 between samples of n and K n points.
potential_variance_bound
                     estimate of a bound of Var W2^2 that holds at every n and
                     for every law with fourth moments (Theorem 1).
clt_variance         (Var u + Var v) / n from those potentials: the variance
                     of the central limit theorem of del Barrio and Loubes
                     (Ann. Probab. 47(2), 2019) for the two-sample cost.
energy_distance      energy distance (Szekely & Rizzo 2013), unbiased form.
mmd_rbf              square root of the unbiased MMD^2 with an RBF kernel
                     whose bandwidth is the median off-diagonal pairwise
                     distance of the first sample (Gretton et al. 2012).
mmd2_unbiased        the unbiased MMD^2 itself, unclipped (for tests).
sliced_w2            sliced 2-Wasserstein distance.
sinkhorn_divergence  debiased entropic transport cost
                     OT_e(X,Y) - OT_e(X,X)/2 - OT_e(Y,Y)/2 (Genevay et al.
                     2019), with e relative to the mean squared distance.

The unbiased statistics have expectation zero under the same-law null, so
they have no floor (FLOOR_IS_POSITIVE); sliced W2 has a floor whose decay is
not governed by the dimension (DIMENSION_GOVERNED_RATE).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

__all__ = ["w2_exact", "w2_squared", "w2_assignment", "w2_duals", "DualResult",
           "clt_variance", "energy_distance", "energy_unbiased", "mmd_rbf",
           "mmd2_unbiased", "sliced_w2", "sinkhorn_divergence",
           "pooled_sinkhorn_eps",
           "DISCREPANCIES", "get_discrepancy", "FLOOR_IS_POSITIVE",
           "DIMENSION_GOVERNED_RATE"]

_DEFAULT_MAX_N = 4000


def _subsample(X: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(X) <= n:
        return X
    return X[rng.choice(len(X), n, replace=False)]


def w2_exact(X: np.ndarray, Y: np.ndarray, max_n: int = _DEFAULT_MAX_N,
             seed: int = 0) -> float:
    """Exact 2-Wasserstein distance between two uniform empirical measures.

    Both samples are subsampled to n = min(len(X), len(Y), max_n) and the
    assignment problem between them is solved exactly. When an input exceeds
    `max_n` a RuntimeWarning states the size actually used; pass a larger
    `max_n` to compute at the full size.
    """
    rng = np.random.default_rng(seed)
    n = min(len(X), len(Y), max_n)
    if n < 2:
        raise ValueError("need at least 2 points per sample")
    if len(X) > max_n or len(Y) > max_n:
        warnings.warn(
            f"w2_exact: inputs of size {len(X)}x{len(Y)} exceed max_n={max_n} "
            f"and were subsampled to n={n}. The value returned is the exact "
            "W2 at n={} per side, NOT at the input size; do not record "
            "n_per_side above max_n.".format(n),
            RuntimeWarning, stacklevel=2)
    X, Y = _subsample(X, n, rng), _subsample(Y, n, rng)
    C = cdist(X, Y, "sqeuclidean")
    i, j = linear_sum_assignment(C)
    return float(np.sqrt(C[i, j].mean()))


def _equal_sizes(X, Y):
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("expected two 2-D arrays with the same number of columns")
    if len(X) != len(Y):
        raise ValueError(f"equal sample sizes are required (got {len(X)} and "
                         f"{len(Y)}); subsample the larger one first")
    if len(X) < 2:
        raise ValueError("need at least 2 points per sample")
    return X, Y


def w2_assignment(X: np.ndarray, Y: np.ndarray):
    """(W2^2, cols): the squared distance and the optimal assignment, row i of
    X being matched to row cols[i] of Y. Equal sample sizes are required."""
    X, Y = _equal_sizes(X, Y)
    C = cdist(X, Y, "sqeuclidean")
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean()), c


def w2_squared(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> float:
    """Exact W2^2 between two uniform empirical measures of equal size.

    No subsampling: the statistic of the permutation test and of the moment
    identities of certgen.moments is the full-sample squared distance.
    `seed` is accepted for interface compatibility and not used.
    """
    return w2_assignment(X, Y)[0]


def w2_distance(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> float:
    """Exact W2 between two uniform empirical measures of equal size, at the
    full input size.

    This is the registry's "w2", used by `resolution_floor`,
    `fit_floor_law` and the tests. Unlike `w2_exact` it never subsamples:
    a floor recorded at n per side is computed at n per side. (Release 4.0.0
    fixed a silent cap: the registry used `w2_exact`, whose default `max_n`
    of 4000 subsampled every split above that size.) `seed` is accepted for
    interface compatibility and not used.
    """
    return float(np.sqrt(max(w2_assignment(X, Y)[0], 0.0)))


@dataclass
class DualResult:
    """W2^2 with dual potentials u (on X) and v (on Y) of the assignment
    problem: u_i + v_j <= |x_i - y_j|^2 with equality on the optimal
    assignment, and mean(u) + mean(v) = W2^2."""
    d2: float
    u: np.ndarray
    v: np.ndarray
    cols: np.ndarray
    iterations: int
    max_violation: float
    converged: bool = True


def w2_duals(X: np.ndarray, Y: np.ndarray,
             max_iter: Optional[int] = None) -> DualResult:
    """Exact W2^2 and optimal dual potentials.

    scipy's solver returns the optimal assignment but not its duals. With the
    assignment fixed, column potentials v solve the difference constraints
    v_j - v_k <= C[s(k), j] - C[s(k), k], s(k) the row matched to column k,
    which are feasible because the assignment is optimal (no negative cycle);
    the shortest-path solution is found by Bellman-Ford relaxations, each one
    a vectorised O(n^2) step, and u_i = C[i, sigma(i)] - v_sigma(i).

    The relaxations stop when no potential decreases by more than 1e-12 times
    the largest cost. Tied data (integer-valued columns) have optimal
    assignments with cycles of zero reduced cost, which rounding can make
    marginally negative; an exact fixed point is then never reached and the
    potentials would creep down by rounding errors until the iteration cap.
    The tolerance bounds the constraint violation by the same amount, and
    `max_violation` reports it.
    """
    X, Y = _equal_sizes(X, Y)
    n = len(X)
    C = cdist(X, Y, "sqeuclidean")
    r, c = linear_sum_assignment(C)
    inv = np.empty(n, dtype=int)
    inv[c] = r
    W = C[inv, :] - C[inv, np.arange(n)][:, None]
    v = np.zeros(n)
    tol = 1e-12 * max(1.0, float(C.max()))
    it, cap, converged = 0, (max_iter or 4 * n), False
    while it < cap:
        it += 1
        new = np.minimum(v, (v[:, None] + W).min(axis=0))
        step = float((v - new).max())
        v = new
        if step <= tol:
            converged = True
            break
    u = np.empty(n)
    u[inv] = C[inv, np.arange(n)] - v
    viol = float(-(C - u[:, None] - v[None, :]).min())
    shift = 0.5 * (u.mean() - v.mean())          # balance the two means
    return DualResult(float(C[r, c].mean()), u - shift, v + shift, c, it,
                      max(viol, 0.0), converged)


def w2_squared_multiple(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact W2^2 between the empirical measures of n and m = K n points.

    Real rows are limited and generated rows are not: with K generated rows
    per real row the bias of D^2 falls for every generator, and so does the
    generated part of its variance (manuscript Theorem 2). An optimal plan
    sends the mass 1/n of every point of the smaller sample to K points of
    the larger one, so the problem is an assignment between the larger sample
    and the smaller one repeated K times. The time is that of samples of
    max(n, m) points.
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("expected two 2-D arrays with the same number of columns")
    if len(X) > len(Y):
        X, Y = Y, X
    if len(X) == 0 or len(Y) % len(X):
        raise ValueError(f"the larger size must be a multiple of the smaller "
                         f"(got {len(X)} and {len(Y)})")
    return w2_squared(np.repeat(X, len(Y) // len(X), axis=0), Y)


def potential_variance_bound(X: np.ndarray, Y: np.ndarray, X_new: np.ndarray,
                             Y_new: np.ndarray) -> float:
    """Unbiased estimate of the bound V of Var D^2 (manuscript Theorem 1 (i)).

    With optimal potentials (u, v) of the assignment problem between X and Y,
    extended by u(x) = min_j |x - y_j|^2 - v_j and its mirror image,

        V = E[ mean_i (u(x_i) - u(x'))_+^2 + mean_j (v(y_j) - v(y'))_+^2 ] / n

    bounds Var D^2(X, Y) at every n and for all laws with finite fourth
    moments, atoms included and Q = P included. X_new and Y_new are further
    rows of the two laws, independent of X and Y; the expectation over x' and
    y' is their average. `clt_variance` estimates the variance of the limit
    theorem instead, whose conditions include densities.
    """
    r = w2_duals(X, Y)
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    X_new, Y_new = np.asarray(X_new, float), np.asarray(Y_new, float)
    if len(X_new) == 0 or len(Y_new) == 0:
        raise ValueError("the bound needs fresh rows of both laws")
    u_new = (cdist(X_new, Y, "sqeuclidean") - r.v).min(axis=1)
    v_new = (cdist(Y_new, X, "sqeuclidean") - r.u).min(axis=1)
    a = np.maximum(r.u[:, None] - u_new[None, :], 0.0) ** 2
    b = np.maximum(r.v[:, None] - v_new[None, :], 0.0) ** 2
    return float((a.mean() + b.mean()) / len(X))


def clt_variance(X: np.ndarray, Y: np.ndarray) -> float:
    """Plug-in variance (Var u + Var v) / n of the two-sample W2^2.

    For P != Q this is the variance of the central limit theorem of del
    Barrio and Loubes (2019, Theorem 3.3 and its corollary), estimated with
    the potentials of the empirical problem. For a translation Q = P(. - v)
    the population value is 8 v' Cov(P) v / n, the cross-term variance of
    certgen.moments; the limit theorem does not see the same-law term
    Var(D0^2), which certgen.inference adds where the boundary of a test
    is close to P.
    """
    dr = w2_duals(X, Y)
    n = len(dr.u)
    return float((dr.u.var(ddof=1) + dr.v.var(ddof=1)) / n)


def energy_unbiased(X: np.ndarray, Y: np.ndarray, max_n: int = _DEFAULT_MAX_N,
                    seed: int = 0) -> float:
    """Unbiased energy distance 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||, unclipped."""
    rng = np.random.default_rng(seed)
    X, Y = _subsample(X, max_n, rng), _subsample(Y, max_n, rng)
    n, m = len(X), len(Y)
    if n < 2 or m < 2:
        raise ValueError("need at least 2 points per sample")
    dxy = cdist(X, Y).mean()
    dxx = cdist(X, X).sum() / (n * (n - 1))
    dyy = cdist(Y, Y).sum() / (m * (m - 1))
    return float(2 * dxy - dxx - dyy)


def energy_distance(X: np.ndarray, Y: np.ndarray, max_n: int = _DEFAULT_MAX_N,
                    seed: int = 0) -> float:
    """Unbiased energy distance, clipped at zero."""
    return float(max(energy_unbiased(X, Y, max_n=max_n, seed=seed), 0.0))


def _median_bandwidth(X: np.ndarray, rng: np.random.Generator) -> float:
    sub = _subsample(X, 500, rng)
    D = cdist(sub, sub)
    tri = D[np.triu_indices(len(sub), k=1)]
    med = float(np.median(tri)) if len(tri) else 0.0
    return med if med > 0 else 1.0


def mmd2_unbiased(X: np.ndarray, Y: np.ndarray,
                  bandwidth: Optional[float] = None,
                  max_n: int = _DEFAULT_MAX_N, seed: int = 0) -> float:
    """Unbiased MMD^2 with an RBF kernel, unclipped.

    The bandwidth is the median off-diagonal pairwise distance of the first
    (real) sample unless given. In a permutation test pass a fixed bandwidth,
    so that the kernel does not change with the split.
    """
    rng = np.random.default_rng(seed)
    X, Y = _subsample(X, max_n, rng), _subsample(Y, max_n, rng)
    n, m = len(X), len(Y)
    if n < 2 or m < 2:
        raise ValueError("need at least 2 points per sample")
    if bandwidth is None:
        bandwidth = _median_bandwidth(X, rng)
    g = 1.0 / (2.0 * bandwidth ** 2)
    Kxx = np.exp(-g * cdist(X, X, "sqeuclidean"))
    Kyy = np.exp(-g * cdist(Y, Y, "sqeuclidean"))
    Kxy = np.exp(-g * cdist(X, Y, "sqeuclidean"))
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    return float(Kxx.sum() / (n * (n - 1)) + Kyy.sum() / (m * (m - 1))
                 - 2.0 * Kxy.mean())


def mmd_rbf(X: np.ndarray, Y: np.ndarray, bandwidth: Optional[float] = None,
            max_n: int = _DEFAULT_MAX_N, seed: int = 0) -> float:
    """Square root of the unbiased MMD^2 with an RBF kernel, clipped at zero.

    Bandwidth is the median pairwise distance of the REAL sample, computed on
    the off-diagonal (the zero diagonal would bias the median down). Fitting
    on pooled data would let the model under test influence its own metric.
    """
    val = mmd2_unbiased(X, Y, bandwidth=bandwidth, max_n=max_n, seed=seed)
    return float(np.sqrt(max(val, 0.0)))


def sliced_w2(X: np.ndarray, Y: np.ndarray, n_proj: int = 512,
              max_n: int = _DEFAULT_MAX_N, seed: int = 0) -> float:
    """Sliced 2-Wasserstein distance over `n_proj` random directions."""
    rng = np.random.default_rng(seed)
    n = min(len(X), len(Y), max_n)
    X, Y = _subsample(X, n, rng), _subsample(Y, n, rng)
    th = rng.normal(size=(X.shape[1], n_proj))
    th /= np.linalg.norm(th, axis=0, keepdims=True)
    px, py = np.sort(X @ th, axis=0), np.sort(Y @ th, axis=0)
    return float(np.sqrt(((px - py) ** 2).mean()))


def _entropic_cost(C: np.ndarray, eps: float, n_iter: int, tol: float,
                   symmetric: bool) -> float:
    """Entropic transport cost OT_e between two uniform measures, by
    Sinkhorn iterations; the value is <a, f> + <b, g> at the fixed point (the
    dual objective, whose exponential term vanishes there). For a symmetric
    problem the potentials are averaged with their update, which converges
    for a cost matrix of one sample against itself.

    The iterations run in the scaling domain (matrix-vector products with
    K = exp(-C / eps), shifted by the row minima of C for stability) and fall
    back to the log domain when the kernel underflows; both compute the same
    fixed point."""
    n, m = C.shape
    shift = C.min(axis=1)
    K = np.exp(-(C - shift[:, None]) / eps)
    if np.all(K.sum(axis=1) > 1e-280) and np.all(K.sum(axis=0) > 1e-280):
        # potentials f_i = shift_i + eps log(a_i-free scaling); work with
        # u_i = exp((f_i - shift_i) / eps) and v_j = exp(g_j / eps)
        b = np.full(m, 1.0 / m)
        a = np.full(n, 1.0 / n)
        u, v = np.ones(n), np.ones(m)
        for it in range(n_iter):
            if symmetric:
                # g = f; v_j = exp(f_j / eps) = u_j exp(shift_j / eps): track f
                f = shift + eps * np.log(u)
                vv = np.exp((f - f.max()) / eps)
                f_new = shift - eps * np.log(K @ (b * vv)) - (f.max() - 0.0)
                f_new = 0.5 * (f + f_new)
                done = np.max(np.abs(f_new - f)) < tol
                u = np.exp((f_new - shift) / eps)
                if done:
                    break
            else:
                u_new = 1.0 / (K @ (b * v))
                v_new = 1.0 / (K.T @ (a * u_new))
                if it % 10 == 9 or it == n_iter - 1:
                    df = eps * np.max(np.abs(np.log(u_new) - np.log(u)))
                    dg = eps * np.max(np.abs(np.log(v_new) - np.log(v)))
                    u, v = u_new, v_new
                    if max(df, dg) < tol:
                        break
                else:
                    u, v = u_new, v_new
        if np.all(np.isfinite(u)) and (symmetric or np.all(np.isfinite(v))):
            if symmetric:
                f = shift + eps * np.log(u)
                return float(2.0 * f.mean())
            f = shift + eps * np.log(u)
            g = eps * np.log(v)
            return float(f.mean() + g.mean())
    from scipy.special import logsumexp
    la, lb = -np.log(n), -np.log(m)
    f, g = np.zeros(n), np.zeros(m)
    for _ in range(n_iter):
        if symmetric:
            f_new = -eps * logsumexp(lb + (f[None, :] - C) / eps, axis=1)
            f_new = 0.5 * (f + f_new)
            done = np.max(np.abs(f_new - f)) < tol
            f = f_new
            g = f
        else:
            f_new = -eps * logsumexp(lb + (g[None, :] - C) / eps, axis=1)
            g_new = -eps * logsumexp(la + (f_new[:, None] - C) / eps, axis=0)
            done = (np.max(np.abs(f_new - f)) < tol
                    and np.max(np.abs(g_new - g)) < tol)
            f, g = f_new, g_new
        if done:
            break
    return float(f.mean() + g.mean())


def sinkhorn_divergence(X: np.ndarray, Y: np.ndarray, eps: Optional[float] = None,
                        eps_rel: float = 0.05, n_iter: int = 500,
                        tol: float = 1e-7, max_n: int = _DEFAULT_MAX_N,
                        seed: int = 0) -> float:
    """Sinkhorn divergence S_e = OT_e(X,Y) - OT_e(X,X)/2 - OT_e(Y,Y)/2.

    The squared-Euclidean cost is used, so S_e is a debiased surrogate of
    W2^2 whose sample complexity does not degrade with the dimension
    (Genevay et al. 2019; Chizat et al. 2020). Unless `eps` is given it is
    `eps_rel` times the mean squared distance between the two samples. That
    default depends on which rows are labelled X: to hold one regularisation
    fixed across the relabellings of a permutation test, take it from
    `pooled_sinkhorn_eps`, which does not (certgen.permutation_test does).
    """
    rng = np.random.default_rng(seed)
    X, Y = _subsample(np.asarray(X, float), max_n, rng), \
        _subsample(np.asarray(Y, float), max_n, rng)
    Cxy = cdist(X, Y, "sqeuclidean")
    if eps is None:
        eps = eps_rel * float(Cxy.mean())
    tol_abs = tol * float(Cxy.mean())
    oxy = _entropic_cost(Cxy, eps, n_iter, tol_abs, symmetric=False)
    oxx = _entropic_cost(cdist(X, X, "sqeuclidean"), eps, n_iter, tol_abs, True)
    oyy = _entropic_cost(cdist(Y, Y, "sqeuclidean"), eps, n_iter, tol_abs, True)
    return float(oxy - 0.5 * oxx - 0.5 * oyy)


def pooled_sinkhorn_eps(X: np.ndarray, Y: np.ndarray, eps_rel: float = 0.05) -> float:
    """Regularisation of the Sinkhorn divergence that ignores the labels.

    `eps_rel` times the mean squared distance over distinct pairs of the
    m = len(X) + len(Y) pooled rows, 2m/(m-1) (mean ||z||^2 - ||z_bar||^2),
    computed without a cost matrix. It is the same for every relabelling of
    the pooled rows, so a permutation test that holds it fixed compares one
    statistic across relabellings and stays exact (manuscript Proposition 7).
    The mean over the cross block of one labelling exceeds the pooled mean
    by about ||x_bar - y_bar||^2 / 2 and would change with the labels.
    """
    Z = np.vstack([np.asarray(X, float), np.asarray(Y, float)])
    m = len(Z)
    if m < 2:
        raise ValueError("need at least two pooled rows")
    zbar = Z.mean(0)
    msd = 2.0 * m / (m - 1) * (float((Z ** 2).sum(1).mean()) - float(zbar @ zbar))
    return float(eps_rel * msd)


DISCREPANCIES: Dict[str, Callable] = {
    "w2": w2_distance, "w2sq": w2_squared, "energy": energy_distance,
    "mmd": mmd_rbf, "sliced_w2": sliced_w2, "sinkhorn": sinkhorn_divergence,
    # unclipped forms, for permutation tests (clipping at zero creates ties)
    "energy_u": energy_unbiased, "mmd2_u": mmd2_unbiased,
}

# Whether the same-law expectation of a statistic is positive. The plug-in W2
# satisfies E W2(X_n, X'_n) > 0 = W2(P, P); the unbiased statistics have
# expectation zero under the same-law null, a large fraction of their null
# replicates is clipped to zero, and log(floor) is undefined. For them the
# design quantity is the null variance (a classical two-sample power
# analysis). The Sinkhorn divergence is biased upward but its floor decays at
# a dimension-free rate, so it carries no dimension information.
FLOOR_IS_POSITIVE: Dict[str, bool] = {
    "w2": True,          # biased upward under the null
    "w2sq": True,
    "sliced_w2": True,   # also biased upward, but see the module docstring
    "sinkhorn": True,
    "energy": False,     # unbiased U-statistic; null mean exactly 0
    "mmd": False,        # unbiased MMD^2; null mean exactly 0
    "energy_u": False,
    "mmd2_u": False,
}

DIMENSION_GOVERNED_RATE: Dict[str, bool] = {
    "w2": True,
    "w2sq": True,
    "sliced_w2": False,  # projection removes the dimension dependence
    "sinkhorn": False,   # entropic smoothing does as well
    "energy": False,
    "mmd": False,
    "energy_u": False,
    "mmd2_u": False,
}


def get_discrepancy(name: str) -> Callable:
    if name not in DISCREPANCIES:
        raise KeyError(f"unknown metric '{name}'; available: {sorted(DISCREPANCIES)}")
    return DISCREPANCIES[name]
