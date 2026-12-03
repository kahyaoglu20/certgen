"""Cost of one exact two-sample W2 between samples of different laws (Sections 3.8 and 11).

ot_cost.py times the exact assignment between two samples of one law. The
running time of the shortest-augmenting-path solver depends on the cost
matrix and not only on n, and it is longer when the two samples come from
different laws, which is the case of every generator under evaluation. This
experiment times both in the same run, on the laws of
debiasing_known_truth.py in d = 8:

  same law     two samples of N(0, R), R the correlation 0.9^|i-j|
  independent  N(0, R) against N(0, I), its independent-columns version
  low rank     the planar law with covariance 4 (e1 e1' + e2 e2') against N(0, I)

for n in {1000, 2000, 4000} per side, three repeats each, one thread. The
median of the repeats is reported with the ratio of each pair of different
laws to the same-law time at that n. The ratios, measured under the same
conditions, describe the solver; the absolute times depend on the machine
and its load, which the artifact records only as the processor name.

    python experiments/ot_cost_laws.py

Writes results/ot_cost_laws.json (about 3 minutes).
"""
from __future__ import annotations

import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

import _artifacts as art  # noqa: E402

D = 8
N_GRID = (1000, 2000, 4000)
REPEATS = 3


def covariances():
    R = 0.9 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))
    plane = np.zeros((D, D))
    plane[0, 0] = plane[1, 1] = 4.0
    return {"corr": R, "iso": np.eye(D), "plane": plane}


PAIRS = {"same law": ("corr", "corr"), "independent": ("corr", "iso"),
         "low rank": ("plane", "iso")}


def draw(cov, n, rng):
    w, V = np.linalg.eigh(cov)
    return rng.normal(size=(n, D)) @ (V * np.sqrt(np.clip(w, 0, None))).T


def main():
    covs = covariances()
    rows = []
    for n in N_GRID:
        for r in range(REPEATS):
            for case, (a, b) in PAIRS.items():
                rng = np.random.default_rng([2207, n, r, len(case)])
                X, Y = draw(covs[a], n, rng), draw(covs[b], n, rng)
                t0 = time.perf_counter()
                C = cdist(X, Y, "sqeuclidean")
                t1 = time.perf_counter()
                i, j = linear_sum_assignment(C)
                t2 = time.perf_counter()
                float(C[i, j].mean())
                rows.append({"case": case, "n": n, "repeat": r,
                             "seconds_cost": t1 - t0, "seconds_assignment": t2 - t1})
                print(f"n={n:>5} {case:<12} {t2 - t0:8.2f} s", flush=True)
    cells = []
    for n in N_GRID:
        med = {c: float(np.median([x["seconds_cost"] + x["seconds_assignment"]
                                   for x in rows if x["case"] == c and x["n"] == n]))
               for c in PAIRS}
        cells.append({"n": n, "seconds_median": med,
                      "time_ratio_to_same_law": {c: med[c] / med["same law"] for c in PAIRS}})
    art.save("ot_cost_laws.json", {
        "_definition": ("wall time of one exact two-sample W2 (dense squared-Euclidean "
                        "cost matrix and scipy linear_sum_assignment, one thread) between "
                        "samples of one law and of two different laws, median of repeats"),
        "cpu": art.processor_name(), "d": D, "repeats": REPEATS, "pairs": PAIRS,
        "cells": cells, "runs": rows})


if __name__ == "__main__":
    main()
