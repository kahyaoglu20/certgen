"""Calibration of same-law tests as a function of n / N (Sections 3.6 and 4.1, Appendix B.3).

A generator that draws fresh samples from the data law is evaluated against
N real rows at n = 400 per side, for N in {800, 1600, 3200, 6400}
(n / N = 1/2, 1/4, 1/8, 1/16) and six laws: an isotropic and a correlated
Gaussian (d = 8), independent Student-t(3) and lognormal marginals (d = 6),
the Gaussian copula of certgen.data (d = 6), and a mixed law of three binary
and three Gaussian columns. Two tests at nominal 0.05 per tail:

  replicate  the test of release 3.3: the observed distance is ranked among
             19 re-splits of the N real rows (columns standardised on all of
             them);
  permutation  certgen.same_law_test: the pooled permutation test with 19
             permutations, the transform fitted on real rows outside the
             reference.

1000 data sets per cell. The mechanism is measured as well: the ratio of the
variance of D across re-splits of one pool to its variance between
independent pairs (40 pools of 19 splits; 400 independent pairs).

    python experiments/same_law_calibration.py [--workers K]

Writes results/same_law_calibration.json (about 3 CPU hours).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
from _parallel import run_tasks

N_SIDE = 400
N_POOL = (800, 1600, 3200, 6400)
TRIALS = 1000
CHUNK = 100
N_REP = 19
LAWS = ("gaussian_d8", "corr_gaussian_d8", "t3_d6", "lognormal_d6", "copula_d6",
        "mixed_d6")


def draw(law: str, m: int, rng: np.random.Generator) -> np.ndarray:
    import certgen as cg
    if law == "gaussian_d8":
        return rng.normal(size=(m, 8))
    if law == "corr_gaussian_d8":
        C = 0.6 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
        return rng.normal(size=(m, 8)) @ np.linalg.cholesky(C).T
    if law == "t3_d6":
        return rng.standard_t(3, size=(m, 6))
    if law == "lognormal_d6":
        return np.exp(rng.normal(size=(m, 6)))
    if law == "copula_d6":
        return cg.data.gaussian_copula(m, 6, seed=int(rng.integers(0, 2 ** 31 - 1)))
    if law == "mixed_d6":
        return np.column_stack([rng.integers(0, 2, size=(m, 3)).astype(float),
                                rng.normal(size=(m, 3))])
    raise ValueError(law)


def chunk(task) -> dict:
    law, N, c0 = task
    import certgen as cg
    from certgen.discrepancy import w2_exact
    rep_hi = rep_lo = perm_hi = perm_lo = 0
    rep_hi10 = rep_lo10 = perm_hi10 = perm_lo10 = 0
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([2026, LAWS.index(law), N, t])
        X, Y = draw(law, N, rng), draw(law, N_SIDE, rng)
        st = cg.Standardizer().fit(X)
        Xs, Ys = st.transform(X), st.transform(Y)
        fl = cg.resolution_floor(Xs, N_SIDE, n_rep=N_REP, seed=t)
        Xr = Xs[rng.permutation(N)[:N_SIDE]]
        D = w2_exact(Xr, Ys, max_n=N_SIDE)
        ph, pl = fl.p_value(D), fl.p_value_low(D)
        pt = cg.same_law_test(X, Y, n=N_SIDE, n_perm=N_REP, seed=t)
        rep_hi += ph <= 0.05; rep_lo += pl <= 0.05
        rep_hi10 += ph <= 0.10; rep_lo10 += pl <= 0.10
        perm_hi += pt.p_hi <= 0.05; perm_lo += pt.p_lo <= 0.05
        perm_hi10 += pt.p_hi <= 0.10; perm_lo10 += pt.p_lo <= 0.10
    return {"law": law, "N": N, "trials": CHUNK,
            "replicate": [int(rep_hi), int(rep_lo), int(rep_hi10), int(rep_lo10)],
            "permutation": [int(perm_hi), int(perm_lo), int(perm_hi10), int(perm_lo10)]}


def pool_ratio(task) -> dict:
    law, N = task
    from certgen.discrepancy import w2_exact
    rng = np.random.default_rng([77, LAWS.index(law), N])
    ind = np.array([w2_exact(draw(law, N_SIDE, rng), draw(law, N_SIDE, rng),
                             max_n=N_SIDE) for _ in range(400)])
    within = []
    for _ in range(40):
        X = draw(law, N, rng)
        vals = []
        for _ in range(19):
            idx = rng.permutation(N)[:2 * N_SIDE]
            vals.append(w2_exact(X[idx[:N_SIDE]], X[idx[N_SIDE:]], max_n=N_SIDE))
        within.append(np.var(vals, ddof=1))
    return {"law": law, "N": N, "var_within_pool": float(np.mean(within)),
            "var_independent": float(ind.var(ddof=1)),
            "kappa": float(np.mean(within) / ind.var(ddof=1))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(law, N, c) for law in LAWS for N in N_POOL for c in range(0, TRIALS, CHUNK)]
    parts = run_tasks(chunk, tasks, workers=a.workers, label="calibration",
                      progress_every=24)
    kap = run_tasks(pool_ratio, [(law, N) for law in LAWS for N in N_POOL],
                    workers=a.workers)
    cells = []
    for law in LAWS:
        for N in N_POOL:
            ps = [p for p in parts if p["law"] == law and p["N"] == N]
            tr = sum(p["trials"] for p in ps)
            r = np.sum([p["replicate"] for p in ps], axis=0) / tr
            q = np.sum([p["permutation"] for p in ps], axis=0) / tr
            k = next(x for x in kap if x["law"] == law and x["N"] == N)
            cells.append({"law": law, "N": N, "n_per_side": N_SIDE,
                          "n_over_N": N_SIDE / N, "trials": int(tr),
                          "replicate_hi_05": float(r[0]), "replicate_lo_05": float(r[1]),
                          "replicate_hi_10": float(r[2]), "replicate_lo_10": float(r[3]),
                          "permutation_hi_05": float(q[0]), "permutation_lo_05": float(q[1]),
                          "permutation_hi_10": float(q[2]), "permutation_lo_10": float(q[3]),
                          "kappa": k["kappa"]})
            print(f"  {law:<17} N={N:>5}: replicate {r[0]:.3f}/{r[1]:.3f}  "
                  f"permutation {q[0]:.3f}/{q[1]:.3f}  kappa {k['kappa']:.2f}", flush=True)
    se = float(np.sqrt(0.05 * 0.95 / TRIALS))
    art.save("same_law_calibration.json", {
        "_definition": ("rejection rates at nominal 0.05 and 0.10 per tail of the "
                        "release-3.3 replicate test and of the pooled permutation "
                        "test for generators that draw from the data law, by law "
                        "and n/N; kappa = Var(D | pool) / Var(D) between "
                        "independent pairs"),
        "n_per_side": N_SIDE, "n_rep": N_REP, "trials_per_cell": TRIALS,
        "mc_se_at_005": se, "cells": cells,
        "permutation_max_dev_005": float(max(abs(c[k] - 0.05) for c in cells
                                             for k in ("permutation_hi_05",
                                                       "permutation_lo_05"))),
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
