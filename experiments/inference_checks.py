"""Three measurements behind the inference of the library and the paper.

1. Shared random numbers across the grid (behind fit_floor_law). It uses
   the same seed at every grid size, so the subsamples at different n are
   nested. On a five-dimensional Gaussian table (4000 rows, grid
   {125, 250, 500, 1000}, n_rep = 8, 30 seeds) this measures the correlation
   of the log-floor medians across grid sizes and the variance of the drift
   statistic under shared and under independent seeds, with a 90% interval
   for the ratio of the two variances from the F distribution.
2. Coverage of the exponent interval (behind FloorLaw.d_eff_ci). 90%
   intervals for a mean of eight replicates with the normal and with the
   Student-t quantile, 4000 trials.
3. Level of the pooled permutation test for every statistic of Section 4.5:
   two independent samples of a correlated Gaussian law (d = 8, correlation
   0.6^|i-j|, n = 200 per side), 19 permutations, 4000 trials, rejection rates
   at 0.05 in both tails, with the settings of statistic_comparison.py (fixed
   kernel bandwidth, fixed projections, fixed entropic regularisation).

The power of the two-standard-deviation rule at a gap of exactly two
standard deviations is one half by symmetry, whatever the standard
deviation; a simulation of it cannot fail and is not reported.

    python experiments/inference_checks.py [--workers K]

Writes results/inference_checks.json (a few minutes on several workers).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from scipy import stats

import _artifacts as art
import certgen as cg

warnings.filterwarnings("ignore")

N_ROWS, D, GRID, N_REP, N_PANEL = 4000, 5, (125, 250, 500, 1000), 8, 30
SEEDS = list(range(N_PANEL))


def _median_floors(X, base_seed, shared: bool):
    """Log-floor medians at each grid size, with the same seed at every size
    (shared) or a different one (independent)."""
    out = []
    for k, n in enumerate(GRID):
        s = base_seed if shared else base_seed + 7919 * k
        fr = cg.resolution_floor(X, n, metric="w2", n_rep=N_REP, seed=s)
        out.append(float(np.log(fr.median)))
    return np.asarray(out)


def _half_slopes(logf):
    logn = np.log(np.asarray(GRID, float))
    d = []
    for idx in ([0, 1], [2, 3]):
        s = np.polyfit(logn[idx], logf[idx], 1)[0]
        d.append(-1.0 / s if s < 0 else np.nan)
    return d


def shared_random_numbers():
    X = cg.Standardizer().fit_transform(
        np.random.default_rng(2024).normal(size=(N_ROWS, D)))
    crn = np.asarray([_median_floors(X, s, True) for s in SEEDS])
    ind = np.asarray([_median_floors(X, s, False) for s in SEEDS])
    corr_crn = np.corrcoef(crn.T)
    off_crn = corr_crn[np.triu_indices(len(GRID), k=1)]
    off_ind = np.corrcoef(ind.T)[np.triu_indices(len(GRID), k=1)]

    def _drift_var(panels):
        dr = []
        for lf in panels:
            a, b = _half_slopes(lf)
            if np.isfinite(a) and np.isfinite(b) and min(a, b) > 0:
                dr.append(max(a, b) / min(a, b))
        dr = np.asarray(dr)
        return float(np.var(dr, ddof=1)), float(np.mean(dr))

    var_crn, mean_crn = _drift_var(crn)
    var_ind, mean_ind = _drift_var(ind)
    return {
        "logfloor_median_correlation_crn": {
            "matrix": [[round(float(v), 3) for v in row] for row in corr_crn],
            "offdiag_mean": float(off_crn.mean()),
            "offdiag_min": float(off_crn.min()),
            "offdiag_max": float(off_crn.max())},
        "logfloor_median_correlation_independent": {
            "offdiag_mean": float(off_ind.mean()),
            "offdiag_min": float(off_ind.min()),
            "offdiag_max": float(off_ind.max())},
        "drift_statistic": {
            "var_crn": var_crn, "mean_crn": mean_crn,
            "var_independent": var_ind, "mean_independent": mean_ind,
            "var_ratio_crn_over_independent": (
                float(var_crn / var_ind) if var_ind > 0 else float("nan")),
            "var_ratio_ci90": _ratio_ci(var_crn / var_ind, len(SEEDS) - 1)}}


def _ratio_ci(ratio, dof):
    """90% interval for a ratio of two variances, each on `dof` degrees of
    freedom, from the F distribution."""
    lo, hi = stats.f.ppf([0.05, 0.95], dof, dof)
    return [float(ratio / hi), float(ratio / lo)]


def exponent_interval_coverage():
    true_ex, sd, NB, TRIALS = 1.0 / 5.0, 0.5, 8, 4000
    z_q, t_q = 1.645, stats.t.ppf(0.95, NB - 1)
    cov_z = cov_t = 0
    rng = np.random.default_rng(11)
    for _ in range(TRIALS):
        reps = true_ex + rng.normal(0.0, sd, NB)
        ex, se = reps.mean(), reps.std(ddof=1) / np.sqrt(NB)
        if se > 0:
            cov_z += int(abs(ex - true_ex) <= z_q * se)
            cov_t += int(abs(ex - true_ex) <= t_q * se)
    return {"n_replicates": NB, "z_quantile": z_q, "t_quantile": float(t_q),
            "simulated_cover_z": float(cov_z / TRIALS),
            "simulated_cover_t": float(cov_t / TRIALS)}


PERM_STATS = ("w2sq", "energy_u", "mmd2_u", "sliced_w2", "sinkhorn")
PERM_N, PERM_D, PERM_B, PERM_TRIALS, PERM_CHUNK = 200, 8, 19, 4000, 50


def _perm_law():
    C = 0.6 ** np.abs(np.subtract.outer(np.arange(PERM_D), np.arange(PERM_D)))
    return np.linalg.cholesky(C)


def _perm_block(c0):
    from scipy.spatial.distance import cdist, pdist
    L = _perm_law()
    bw = float(np.median(pdist(np.random.default_rng(5).normal(size=(500, PERM_D)) @ L.T)))
    up = {s: 0 for s in PERM_STATS}
    lo = {s: 0 for s in PERM_STATS}
    for t in range(c0, c0 + PERM_CHUNK):
        rng = np.random.default_rng([2027, t])
        X = rng.normal(size=(PERM_N, PERM_D)) @ L.T
        Y = rng.normal(size=(PERM_N, PERM_D)) @ L.T
        for s in PERM_STATS:
            kw = {"mmd2_u": {"bandwidth": bw}, "sliced_w2": {"seed": t},
                  "sinkhorn": {"eps": 0.05 * float(cdist(X, Y, "sqeuclidean").mean())}
                  }.get(s, {})
            r = cg.permutation_test(X, Y, n_perm=PERM_B, statistic=s, seed=t, stat_kwargs=kw)
            up[s] += int(r.p_hi <= 0.05)
            lo[s] += int(r.p_lo <= 0.05)
    return {"upper": up, "lower": lo}


def permutation_level(workers=None):
    from _parallel import run_tasks
    parts = run_tasks(_perm_block, list(range(0, PERM_TRIALS, PERM_CHUNK)), workers=workers)
    return {"n_per_side": PERM_N, "d": PERM_D, "n_perm": PERM_B, "trials": PERM_TRIALS,
            "mc_se_at_005": float(np.sqrt(0.05 * 0.95 / PERM_TRIALS)),
            "upper": {s: sum(p["upper"][s] for p in parts) / PERM_TRIALS for s in PERM_STATS},
            "lower": {s: sum(p["lower"][s] for p in parts) / PERM_TRIALS for s in PERM_STATS}}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = {"_definition": ("shared random numbers across the floor grid, the "
                           "coverage of the exponent interval, and the level of the "
                           "pooled permutation test for every statistic"),
           "_regime": {"rows": N_ROWS, "d": D, "grid": list(GRID),
                       "n_rep": N_REP, "panel_seeds": N_PANEL}}
    out["crn_vs_independent"] = shared_random_numbers()
    out["exponent_ci_quantile"] = exponent_interval_coverage()
    out["permutation_level"] = permutation_level(a.workers)
    print("permutation level, upper/lower:", {s: (out["permutation_level"]["upper"][s],
                                                  out["permutation_level"]["lower"][s])
                                              for s in PERM_STATS})
    out["elapsed_s"] = round(time.time() - t0, 1)
    v = out["crn_vs_independent"]["drift_statistic"]
    print(f"Var(drift) shared/independent = "
          f"{v['var_ratio_crn_over_independent']:.3f}")
    q = out["exponent_ci_quantile"]
    print(f"exponent interval coverage: z {q['simulated_cover_z']:.4f}, "
          f"t {q['simulated_cover_t']:.4f}")
    art.save("inference_checks.json", out, indent=2)


if __name__ == "__main__":
    main()
