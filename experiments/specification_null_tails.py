"""Calibration of the bootstrap null of the specification tests on heavy-tailed,
discrete and mixed laws (Section 3.7, Appendix B.9; release 5.1.0).

The parametric bootstrap of certgen.fit_floor_law draws independent normal
errors on log f(n) at every grid size, with the standard error se_log(n) of
the median of the re-split distances (a bootstrap over the n_rep replicates).
Re-splits of one pool are independent given the pool, so se_log measures the
Monte Carlo error given the pool; near n = N/2 the re-splits share most rows
and vary less than independent samples would (the finite-pool factor kappa
of Section 3.6), most of all for heavy-tailed laws. Whether the null is
nevertheless calibrated is measured as in experiments/curvature_test_size.py,
which covers seven smooth laws: over 100 independent pools per law, the
standard deviation of the curvature coefficient q across pools (its true
sampling spread, which includes the pool) is compared with the standard
deviation that the bootstrap null assumes.

Laws (all with N = 8000 rows, standardised, the protocol of that experiment):
independent Student-t(3) and lognormal marginals in d = 6 and three binary
with three Gaussian columns (laws of the calibration study, Appendix B.3),
and four five-level integer-coded columns (625 atoms; a law of the rate
regimes, Appendix B.8). Reported per law:
rejection rates of both tests at the nominal 5% on the full grid
(125, ..., 4000) and on the grid ending at N/8, where kappa is close to one;
the mean of q and its spread across pools against the null's, on both grids.

    python experiments/specification_null_tails.py [--workers K] [--trials T]

Writes results/specification_null_tails.json (about 16 processor hours).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
from _parallel import run_tasks
from curvature_test_size import DRIFT_BOOT, N, N_REP, _quad

LAWS = ("t3_d6", "lognormal_d6", "discrete_4x5", "mixed_3b3g")
EIGHTH = [N // 256, N // 128, N // 64, N // 32, N // 16, N // 8]


def draw(law, rng):
    if law == "t3_d6":
        return rng.standard_t(3, size=(N, 6))
    if law == "lognormal_d6":
        return np.exp(rng.normal(size=(N, 6)))
    if law == "discrete_4x5":
        return rng.integers(0, 5, (N, 4)).astype(float)
    if law == "mixed_3b3g":
        return np.column_stack([rng.integers(0, 2, (N, 3)).astype(float),
                                rng.normal(size=(N, 3))])
    raise ValueError(law)


def trial(task):
    law, t = task
    import certgen as cg
    rng = np.random.default_rng([61000, LAWS.index(law), t])
    X = cg.Standardizer().fit_transform(draw(law, rng))
    out = {"law": law}
    for key, grid in (("full", None), ("eighth", EIGHTH)):
        L = cg.fit_floor_law(X, n_grid=grid, n_rep=N_REP, seed=t, drift_boot=DRIFT_BOOT)
        q, q_sd = _quad(L) if np.all(np.asarray(L.floors) > 0) else (float("nan"),) * 2
        out[key] = {"d_eff": float(L.d_eff), "drift_p": float(L.drift_p_value),
                    "quad_p": float(L.quad_p_value), "decreasing": bool(L.decreasing),
                    "q": q, "q_sd_null": q_sd}
    return out


def summary(rs, key):
    ok = [r[key] for r in rs if np.isfinite(r[key]["quad_p"]) and np.isfinite(r[key]["q"])]
    k = len(ok)
    if k < 2:
        return {"trials": k}
    s_d = float(np.mean([r["drift_p"] < 0.05 for r in ok]))
    s_q = float(np.mean([r["quad_p"] < 0.05 for r in ok]))
    q = np.array([r["q"] for r in ok])
    q_null = float(np.mean([r["q_sd_null"] for r in ok]))
    return {"trials": k, "decreasing_rate": float(np.mean([r[key]["decreasing"] for r in rs])),
            "d_eff_median": float(np.median([r["d_eff"] for r in ok])),
            "reject_drift": s_d, "reject_quadratic": s_q,
            "se_quadratic": float(np.sqrt(s_q * (1 - s_q) / k)),
            "q_mean": float(q.mean()), "q_sd_across_pools": float(q.std(ddof=1)),
            "q_sd_null": q_null, "sd_ratio": float(q.std(ddof=1) / q_null),
            "q_mean_over_null_sd": float(q.mean() / q_null)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--trials", type=int, default=100)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(law, t) for law in LAWS for t in range(a.trials)]
    res = run_tasks(trial, tasks, workers=a.workers, label="tails", progress_every=50)
    cells = []
    for law in LAWS:
        rs = [r for r in res if r["law"] == law]
        c = {"law": law, "pools": len(rs), "full": summary(rs, "full"),
             "eighth": summary(rs, "eighth")}
        cells.append(c)
        f, e = c["full"], c["eighth"]
        print(f"  {law:<13} full: quad {f.get('reject_quadratic', float('nan')):.3f} "
              f"sd ratio {f.get('sd_ratio', float('nan')):.2f} | N/8: quad "
              f"{e.get('reject_quadratic', float('nan')):.3f} sd ratio "
              f"{e.get('sd_ratio', float('nan')):.2f}", flush=True)
    art.save("specification_null_tails.json", {
        "_definition": ("calibration of the bootstrap null of the specification tests "
                        "on heavy-tailed, discrete and mixed laws: rejection rates at "
                        "nominal 0.05 and the spread of the curvature coefficient across "
                        "independent pools against the spread the null assumes, on the "
                        "benchmark grid and on the grid ending at N/8"),
        "N": N, "n_rep": N_REP, "drift_boot": DRIFT_BOOT, "trials_per_law": a.trials,
        "laws": list(LAWS), "cells": cells, "elapsed_s": round(time.time() - t0, 1)},
        indent=2)


if __name__ == "__main__":
    main()
