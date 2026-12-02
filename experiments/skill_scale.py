"""The scale of the skill score (Section 6.1).

P is a centred Gaussian in d = 8 with correlation 0.6^|i-j|; its
independent-columns reference T1 is N(0, I), and every W2 below is exact
(Bures formula). Three generators share the population distance
W2(P, Q) = W2(P, T1) / 2, so their squared-scale ratio is 1/4 and their
distance ratio 1/2: a translation along the top eigenvector, a contraction
m + lam (Y - m), and a shrinkage of the correlation towards the identity. For
n in {125, 500, 2000} (60, 60 and 20 replicates) the ratio against T1 is
estimated by

  release 3.3   (D - f) / (D_T1 - f), f the floor median, on the D scale;
  one-sided     (D^2 - phi2_P) / (D_T1^2 - phi2_P);
  arithmetic    D^2 - (phi2_P + phi2_Q) / 2 over the same for T1;
  geometric     D^2 - sqrt(phi2_P phi2_Q) over the same for T1,

with every term a mean over the replicates, and the relative error of each
debiased squared distance of T1 against W2^2(P, T1).

    python experiments/skill_scale.py [--workers K]

Writes results/skill_scale.json (about 15 CPU minutes).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.optimize import brentq

import _artifacts as art
from _gaussian import bures
from _parallel import run_tasks

D = 8
N_GRID = {125: 60, 500: 60, 2000: 20}
GENS = ("translation", "contraction", "shrinkage", "T1")


def sigma():
    return 0.6 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))


def generators():
    S = sigma()
    w_t1 = np.sqrt(bures(S, np.eye(D)))
    target = 0.5 * w_t1
    w, U = np.linalg.eigh(S)
    tau = np.sqrt(np.trace(S))
    lam = 1 - target / tau
    t = brentq(lambda t: np.sqrt(bures(S, (1 - t) * S + t * np.eye(D))) - target, 1e-9, 1.0)
    return {"translation": (target * U[:, -1], S),
            "contraction": (np.zeros(D), lam ** 2 * S),
            "shrinkage": (np.zeros(D), (1 - t) * S + t * np.eye(D)),
            "T1": (np.zeros(D), np.eye(D))}, w_t1, {"lam": float(lam), "t": float(t)}


def replicate(task):
    n, k = task
    import certgen as cg
    gens, _, _ = generators()
    rng = np.random.default_rng([66, n, k])
    LP = np.linalg.cholesky(sigma())

    def draw(name, m):
        mu, S = gens[name]
        return mu + rng.normal(size=(m, D)) @ np.linalg.cholesky(S).T
    X = rng.normal(size=(n, D)) @ LP.T
    out = {"pp": cg.w2_squared(rng.normal(size=(n, D)) @ LP.T,
                               rng.normal(size=(n, D)) @ LP.T)}
    for g in GENS:
        Y = draw(g, n)
        out[g] = {"d2": cg.w2_squared(X, Y), "self": cg.w2_squared(draw(g, n), draw(g, n))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    gens, w_t1, params = generators()
    truth = {g: bures(sigma(), gens[g][1], gens[g][0]) for g in GENS}
    tasks = [(n, k) for n, R in N_GRID.items() for k in range(R)]
    reps = run_tasks(replicate, tasks, workers=a.workers)
    cells = []
    for n in N_GRID:
        rs = [r for (nn, _), r in zip(tasks, reps) if nn == n]
        pp = float(np.mean([r["pp"] for r in rs]))
        f = float(np.median(np.sqrt([r["pp"] for r in rs])))
        m = {g: {"d2": float(np.mean([r[g]["d2"] for r in rs])),
                 "d": float(np.mean(np.sqrt([r[g]["d2"] for r in rs]))),
                 "self": float(np.mean([r[g]["self"] for r in rs]))} for g in GENS}

        def deb(g, kind):
            c = {"one-sided": pp, "arithmetic": 0.5 * (pp + m[g]["self"]),
                 "geometric": np.sqrt(pp * m[g]["self"])}[kind]
            return m[g]["d2"] - c
        row = {"n": n, "replicates": len(rs), "phi2_P": pp, "floor_median": f,
               "self": {g: m[g]["self"] for g in GENS}, "ratios": {},
               "t1_relative_error": {k: float(deb("T1", k) / truth["T1"] - 1)
                                     for k in ("one-sided", "arithmetic", "geometric")}}
        for g in GENS[:-1]:
            row["ratios"][g] = {
                "release_3_3": float((m[g]["d"] - f) / (m["T1"]["d"] - f)),
                "one-sided": float(deb(g, "one-sided") / deb("T1", "one-sided")),
                "arithmetic": float(deb(g, "arithmetic") / deb("T1", "arithmetic")),
                "geometric": float(deb(g, "geometric") / deb("T1", "geometric")),
                "truth_squared": float(truth[g] / truth["T1"]),
                "truth_distance": float(np.sqrt(truth[g] / truth["T1"]))}
        cells.append(row)
        print(f"  n={n:>5}: T1 errors {row['t1_relative_error']}", flush=True)
        for g, r in row["ratios"].items():
            print(f"     {g:<12} 3.3 {r['release_3_3']:.3f} one {r['one-sided']:.3f} "
                  f"arith {r['arithmetic']:.3f} geo {r['geometric']:.3f} "
                  f"(truth {r['truth_squared']:.3f} / {r['truth_distance']:.3f})", flush=True)
    art.save("skill_scale.json", {
        "_definition": ("squared-scale and release-3.3 skill ratios against T1 for "
                        "generators at a known population distance, and the errors of "
                        "the debiased squared distance of T1"),
        "d": D, "w2_P_T1": w_t1, "w2sq_truth": truth, "params": params,
        "cells": cells, "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
