"""Rejection rates of the specification tests on smooth laws, in the regime
of the benchmark study (Appendix C.2, Appendix C.6).

The rejection rates at nominal 0.05 of the drift and quadratic tests of
certgen.fit_floor_law are measured end to end, from samples of the law
through the splits, on N = 8000 rows (grid 125, ..., 4000), n_rep = 20 and
drift_boot = 2000: the protocol of the benchmark study on a pool of half its
size, whose smaller sizes carry more finite-size curvature, so the rates are
if anything upper bounds for the full pools. Laws: standard Gaussians in
d = 3, 4, 6, 8, 12 (asymptotically single exponents; Goldman and Trevisan
2021), a correlated Gaussian in d = 8 and the Gaussian copula of certgen.data
in d = 6; 100 data sets each. The mean signed log drift log(d_low / d_high)
of the profiles is reported as well. Over a finite grid the floor of such a
law can bend: the exponent may not have reached its limit, and with unequal
variances the directions resolved change with n. A rejection then detects a
real departure, and a rate is a size only where the floor is a power law over
the grid; the size on exact power-law profiles is measured by
curvature_test_power.py.

Two diagnostics separate the sources of a rejection. The re-split replicates
at n close to N/2 vary much less than independent samples would (the
finite-pool factor of Section 3.6), and the bootstrap null takes its standard
errors from them. With 100 independent pools per law the spread of the
quadratic coefficient across pools is its true sampling spread, which is
compared with the spread the bootstrap null assumes (`q_sd_across_pools`
against `q_sd_null`). And every pool is also fitted on the grid
N/256, ..., N/8, where the factor is close to one (`reject_*_eighth`).

    python experiments/curvature_test_size.py [--workers K] [--trials T]

Writes results/curvature_test_size.json (about 10 CPU hours).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
from _parallel import run_tasks

N, N_REP, DRIFT_BOOT = 8000, 20, 2000
LAWS = ("gaussian_d3", "gaussian_d4", "gaussian_d6", "gaussian_d8", "gaussian_d12",
        "corr_gaussian_d8", "copula_d6")


def draw(law, rng):
    import certgen as cg
    if law.startswith("gaussian_d"):
        return rng.normal(size=(N, int(law.split("_d")[1])))
    if law == "corr_gaussian_d8":
        C = 0.6 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
        return rng.normal(size=(N, 8)) @ np.linalg.cholesky(C).T
    return cg.data.gaussian_copula(N, 6, seed=int(rng.integers(0, 2 ** 31 - 1)))


def trial(task):
    law, t = task
    import certgen as cg
    rng = np.random.default_rng([60000, LAWS.index(law), t])
    X = cg.Standardizer().fit_transform(draw(law, rng))
    L = cg.fit_floor_law(X, n_rep=N_REP, seed=t, drift_boot=DRIFT_BOOT)
    S = cg.fit_floor_law(X, n_grid=[N // 256, N // 128, N // 64, N // 32, N // 16, N // 8],
                         n_rep=N_REP, seed=t, drift_boot=DRIFT_BOOT)
    return {"law": law, "d_eff": L.d_eff, "drift_p": L.drift_p_value,
            "quad_p": L.quad_p_value, "decreasing": bool(L.decreasing),
            "log_drift": float(np.log(L.d_eff_low / L.d_eff_high))
            if np.isfinite(L.d_eff_low) and np.isfinite(L.d_eff_high) else float("nan"),
            "q": _quad(L)[0], "q_sd_null": _quad(L)[1],
            "drift_p_eighth": S.drift_p_value, "quad_p_eighth": S.quad_p_value}


def _quad(L):
    """Quadratic coefficient of the weighted fit of log f on centred log n
    (as certgen.design._wls_quad) and its standard deviation under the
    bootstrap null, a linear functional of independent normal errors with
    the standard errors se_log."""
    x = np.log(L.n_grid) - np.log(L.n_grid).mean()
    w = (L.floors / L.stds) ** 2
    V = np.column_stack([x ** 2, x, np.ones_like(x)])
    a = np.linalg.solve(V.T @ (w[:, None] * V), (w[:, None] * V).T)[0]
    q = float(a @ np.log(L.floors))
    return q, float(np.sqrt(np.sum(a ** 2 * np.asarray(L.se_log, float) ** 2)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--trials", type=int, default=100)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(law, t) for law in LAWS for t in range(a.trials)]
    res = run_tasks(trial, tasks, workers=a.workers, label="size", progress_every=50)
    cells = []
    for law in LAWS:
        rs = [r for r in res if r["law"] == law]
        ok = [r for r in rs if np.isfinite(r["drift_p"]) and np.isfinite(r["quad_p"])]
        k = len(ok)
        s_d = float(np.mean([r["drift_p"] < 0.05 for r in ok]))
        s_q = float(np.mean([r["quad_p"] < 0.05 for r in ok]))
        cells.append({"law": law, "trials": k,
                      "d_eff_median": float(np.median([r["d_eff"] for r in ok])),
                      "reject_drift": s_d, "reject_quadratic": s_q,
                      "se_drift": float(np.sqrt(s_d * (1 - s_d) / k)),
                      "se_quadratic": float(np.sqrt(s_q * (1 - s_q) / k)),
                      "decreasing_rate": float(np.mean([r["decreasing"] for r in rs])),
                      "mean_log_drift": float(np.nanmean([r["log_drift"] for r in ok])),
                      "q_mean": float(np.mean([r["q"] for r in ok])),
                      "q_sd_across_pools": float(np.std([r["q"] for r in ok], ddof=1)),
                      "q_sd_null": float(np.mean([r["q_sd_null"] for r in ok])),
                      "reject_drift_eighth": float(np.mean(
                          [r["drift_p_eighth"] < 0.05 for r in rs
                           if np.isfinite(r["drift_p_eighth"])])),
                      "reject_quadratic_eighth": float(np.mean(
                          [r["quad_p_eighth"] < 0.05 for r in rs
                           if np.isfinite(r["quad_p_eighth"])]))})
        c = cells[-1]
        print(f"  {law:<17} d_eff {c['d_eff_median']:.2f} rejection drift {s_d:.3f} quad "
              f"{s_q:.3f} (N/8 grid {c['reject_drift_eighth']:.3f} / "
              f"{c['reject_quadratic_eighth']:.3f}); q sd across pools "
              f"{c['q_sd_across_pools']:.4f} vs null {c['q_sd_null']:.4f}", flush=True)
    art.save("curvature_test_size.json", {
        "_definition": ("rejection rates at nominal 0.05 of the drift and quadratic "
                        "specification tests on smooth laws, end to end at N = 8000 "
                        "with the benchmark protocol; the floors of these laws need "
                        "not be single power laws over the grid, so a rate is a size "
                        "only where the floor is one, and the spread of the quadratic "
                        "coefficient across independent pools is compared with the "
                        "spread its bootstrap null assumes"),
        "N": N, "n_rep": N_REP, "drift_boot": DRIFT_BOOT, "trials_per_law": a.trials,
        "cells": cells, "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
