"""Power and size of the specification tests by grid design and floor
precision (Appendix C.2, Appendix C.6).

Floor profiles are simulated at the replicate level and passed through
certgen.fit_floor_law (its `_replicates` argument), so every trial uses the
library's own standard errors, weighted fits and p-values. Two tests are
measured on the same profiles: the drift test (ratio of the half-grid
exponents) and the quadratic test (curvature coefficient of a weighted
quadratic fit in log n), both calibrated by the same parametric bootstrap,
and their Bonferroni combination. The alternative is the two-scale floor
n^(-1/2) + 0.35 n^(-1/8); the null is the single power law n^(-0.2). Two grid
families are compared:

  range_extension  4 to 12 points doubling from n = 125 (the range grows);
  densified        6 to 12 points equally spaced in log n over [125, 4000].

The floor precision is set by the median standard error of log f
(1%, 3%, 5%), which spans the precision reached on the benchmark tables.
The test used for admissibility in the benchmark study is the one with the
higher power at nominal size on the six-point grid, chosen from this
artifact before the benchmark profiles are examined.

    python experiments/curvature_test_power.py [--workers K]

Writes results/curvature_test_power.json (about 15 CPU minutes).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
from _parallel import run_tasks

TRIALS = 200
N_REP = 20
DRIFT_BOOT = 200
MEDIAN_SES = (0.01, 0.03, 0.05)
GRIDS = (("range_extension", (4, 6, 8, 10, 12)), ("densified", (6, 8, 10, 12)))


def make_grid(kind: str, k: int) -> np.ndarray:
    if kind == "range_extension":
        return np.array([125.0 * 2 ** i for i in range(k)])
    lo, hi = 125.0, 4000.0
    ratio = (hi / lo) ** (1.0 / (k - 1))
    return np.array([lo * ratio ** i for i in range(k)])


def run_cell(task) -> dict:
    kind, k, median_se = task
    import certgen as cg
    rng = np.random.default_rng(1000 * int(median_se * 1000) + k
                                + (0 if kind == "range_extension" else 500))
    grid = make_grid(kind, k)
    rep_cv = median_se * np.sqrt(N_REP) / np.sqrt(np.pi / 2.0)
    out = {}
    for label, f0 in (("alternative", grid ** -0.5 + 0.35 * grid ** -0.125),
                      ("null", grid ** -0.2)):
        rej = {"drift": 0, "quadratic": 0, "both": 0}
        ok = 0
        for t in range(TRIALS):
            reps = {int(n): np.exp(np.log(mu) + rng.normal(0.0, rep_cv, N_REP))
                    for n, mu in zip(grid, f0)}
            law = cg.fit_floor_law(_replicates=reps, n_grid=[int(n) for n in grid],
                                   metric="w2", n_rep=N_REP, seed=t,
                                   drift_boot=DRIFT_BOOT)
            pd_, pq = law.drift_p_value, law.quad_p_value
            if not (np.isfinite(pd_) and np.isfinite(pq)):
                continue
            ok += 1
            rej["drift"] += int(pd_ < 0.05)
            rej["quadratic"] += int(pq < 0.05)
            rej["both"] += int(min(1.0, 2 * min(pd_, pq)) < 0.05)
        out[label] = {k2: v / max(ok, 1) for k2, v in rej.items()}
        out[label + "_trials"] = ok
    return {"grid_kind": kind, "n_points": k, "n_min": float(grid.min()),
            "n_max": float(grid.max()), "median_se": median_se,
            "replicate_cv": float(rep_cv),
            "power": out["alternative"]["drift"], "size": out["null"]["drift"],
            "power_quadratic": out["alternative"]["quadratic"],
            "size_quadratic": out["null"]["quadratic"],
            "power_both": out["alternative"]["both"],
            "size_both": out["null"]["both"],
            "finite_power_trials": out["alternative_trials"],
            "finite_size_trials": out["null_trials"], "trials": TRIALS}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(kind, k, se) for se in MEDIAN_SES for kind, ks in GRIDS for k in ks]
    cells = run_tasks(run_cell, tasks, workers=a.workers)
    for c in cells:
        print(f"  SE={c['median_se']:.2f} {c['grid_kind']:<16} k={c['n_points']:>2} "
              f"power drift/quad/both {c['power']:.3f}/{c['power_quadratic']:.3f}/"
              f"{c['power_both']:.3f}  size {c['size']:.3f}/{c['size_quadratic']:.3f}/"
              f"{c['size_both']:.3f}", flush=True)
    six = [c for c in cells if c["grid_kind"] == "densified" and c["n_points"] == 6]
    mean_power = {t: float(np.mean([c[key] for c in six]))
                  for t, key in (("drift", "power"), ("quadratic", "power_quadratic"),
                                 ("both", "power_both"))}
    mean_size = {t: float(np.mean([c[key] for c in six]))
                 for t, key in (("drift", "size"), ("quadratic", "size_quadratic"),
                                ("both", "size_both"))}
    valid = [t for t in mean_power if mean_size[t] <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / TRIALS)]
    chosen = max(valid, key=lambda t: mean_power[t]) if valid else "drift"
    art.save("curvature_test_power.json", {
        "_definition": ("power and size at nominal 0.05 of the drift test, the "
                        "quadratic test and their Bonferroni combination, by grid "
                        "family, number of grid points and median standard error "
                        "of log f; the chosen test maximises the mean power on "
                        "the six-point grid among tests whose mean size is within "
                        "two Monte-Carlo errors of 0.05"),
        "_alternative": "n^-1/2 + 0.35 n^-1/8", "_null": "n^-0.2",
        "_n_rep": N_REP, "_drift_boot": DRIFT_BOOT,
        "six_point_mean_power": mean_power, "six_point_mean_size": mean_size,
        "chosen_test": chosen,
        "cells": cells, "elapsed_s": round(time.time() - t0, 1)}, indent=2)
    print("chosen specification test:", chosen, mean_power, mean_size)


if __name__ == "__main__":
    main()
