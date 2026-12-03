"""The minimum detectable shift and the detection of dilations (Section 4.2, Appendix B.4).

For two laws (the Gaussian copula of certgen.data in d = 6 and a correlated
Gaussian in d = 8) and n in {300, 800}:

  prediction  the null moments E D0^2 and sd(D0^2) from 800 independent
              pairs, Cov from 200000 draws, and the minimum detectable shift
              of certgen.minimum_detectable_shift (normal and Cantelli forms)
              at alpha = 0.05, power 0.80, in three directions (the top
              eigenvector of Cov, the first coordinate, the diagonal);
  oracle      the power of the moment test (critical value: the 95% quantile
              of 400 null pairs) at the predicted shift, from the exact
              translation identity on 400 further pairs;
  tests       the power of the pooled permutation test (39 permutations) and
              of the release-3.3 replicate test (19 re-splits of a pool of
              N = 4n real rows) against translations at 0.5, 1 and 1.5 times
              the shift in the worst direction and at the shift in the other
              directions, and against dilations m + lam (Y - m) with
              lam in {0.8, 0.9, 0.95, 1.05, 1.1, 1.2}; for the replicate test
              also the rate at which the lower tail fires (read in release
              3.3 as leakage). 200 trials per alternative.

    python experiments/detectability.py [--workers K]

Writes results/detectability.json (about 4 CPU hours).
"""
from __future__ import annotations

import argparse
import functools
import time
import zlib

import numpy as np

import _artifacts as art
from _parallel import run_tasks

LAWS = {"copula_d6": 6, "corr_gaussian_d8": 8}
N_GRID = (300, 800)
TRIALS = 200
N_PERM = 39
LAMS = (0.8, 0.9, 0.95, 1.05, 1.1, 1.2)


def draw(law, m, rng):
    import certgen as cg
    if law == "copula_d6":
        return cg.data.gaussian_copula(m, 6, seed=int(rng.integers(0, 2 ** 31 - 1)))
    C = 0.6 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
    return rng.normal(size=(m, 8)) @ np.linalg.cholesky(C).T


@functools.lru_cache(maxsize=None)
def constants(law):
    Z = draw(law, 200000, np.random.default_rng([8, len(law)]))
    S = np.cov(Z, rowvar=False)
    w, U = np.linalg.eigh(S)
    return Z.mean(0), S, U[:, -1], float(w[-1])


def directions(law):
    d = LAWS[law]
    _, _, top, _ = constants(law)
    return {"top eigenvector": top, "first coordinate": np.eye(d)[0],
            "diagonal": np.ones(d) / np.sqrt(d)}


def null_pairs(task):
    law, n, c0, c1 = task
    import certgen as cg
    m = constants(law)[0]
    out = []
    for k in range(c0, c1):
        rng = np.random.default_rng([21, len(law), n, k])
        X, Y = draw(law, n, rng), draw(law, n, rng)
        s = cg.affine_statistics(X, Y, m)
        out.append((s["d2"], (s["xbar"] - s["ybar"]).tolist()))
    return out


def trial_block(task):
    law, n, alt, value, t0, t1 = task
    import certgen as cg
    from certgen.discrepancy import w2_exact
    m, S, top, _ = constants(law)
    u = directions(law).get(alt, top)
    hi = lo = rep_hi = rep_lo = 0
    for t in range(t0, t1):
        rng = np.random.default_rng([31, len(law), n, zlib.crc32(alt.encode()) % 10007, int(1000 * value), t])
        X, Y = draw(law, 4 * n, rng), draw(law, n, rng)
        if alt == "dilation":
            Y = m + value * (Y - m)
        elif alt != "null":
            Y = Y + value * u
        pt = cg.permutation_test(X[:n], Y, n_perm=N_PERM, seed=t)
        hi += pt.p_hi <= 0.05
        lo += pt.p_lo <= 0.05
        fl = cg.resolution_floor(X, n, n_rep=19, seed=t)
        Dobs = w2_exact(X[rng.permutation(4 * n)[:n]], Y, max_n=n)
        rep_hi += fl.p_value(Dobs) <= 0.05
        rep_lo += fl.p_value_low(Dobs) <= 0.05
    return [int(hi), int(lo), int(rep_hi), int(rep_lo), t1 - t0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    from scipy.stats import norm
    import certgen as cg
    ntasks = [(law, n, c, c + 100) for law in LAWS for n in N_GRID for c in range(0, 800, 100)]
    nparts = run_tasks(null_pairs, ntasks, workers=a.workers)
    cells, trial_tasks, plan = [], [], []
    for law in LAWS:
        m, S, top, lam_top = constants(law)
        for n in N_GRID:
            recs = [r for (lw, nn, _, _), part in zip(ntasks, nparts)
                    if lw == law and nn == n for r in part]
            d2 = np.array([r[0] for r in recs])
            dm = np.array([r[1] for r in recs])
            cal, val = d2[:400], d2[400:]
            crit = float(np.quantile(cal, 0.95))

            class M:   # the moments certgen.minimum_detectable_shift reads
                pass
            mo = M()
            mo.sd_d2, mo.n, mo.spreads_available = float(cal.std(ddof=1)), n, True
            mo.lam_max = lam_top
            preds = {}
            for name, u in directions(law).items():
                lam_u = float(u @ S @ u)
                dn = cg.minimum_detectable_shift(mo, lam=lam_u)
                dc = cg.minimum_detectable_shift(mo, lam=lam_u, method="cantelli")
                Dv = val + dn ** 2 - 2 * dn * (dm[400:] @ u)
                preds[name] = {"u_sigma_u": lam_u, "delta_min": dn,
                               "delta_min_cantelli": dc,
                               "oracle_power": float(np.mean(Dv > crit))}
            phi2 = float(cal.mean())
            tau2 = float(np.trace(S))
            simple = float(np.sqrt(2 * (norm.ppf(0.95) + norm.ppf(0.8))
                                   * np.sqrt(phi2) * np.sqrt(cal).std(ddof=1)))
            cells.append({"law": law, "n": n, "phi2": phi2, "sd_d2": mo.sd_d2,
                          "tau2": tau2, "lam_max": lam_top, "critical": crit,
                          "predictions": preds, "delta_simple": simple,
                          "lam_star": 1 - phi2 / (2 * tau2)})
            dmin = preds["top eigenvector"]["delta_min"]
            alts = ([("null", 0.0)]
                    + [("top eigenvector", f * dmin) for f in (0.5, 1.0, 1.5)]
                    + [(nm, preds[nm]["delta_min"]) for nm in ("first coordinate", "diagonal")]
                    + [("dilation", lam) for lam in LAMS])
            for alt, value in alts:
                plan.append((law, n, alt, value))
                for c in range(0, TRIALS, 50):
                    trial_tasks.append((law, n, alt, float(value), c, c + 50))
    res = run_tasks(trial_block, trial_tasks, workers=a.workers, label="trials",
                    progress_every=40)
    tests = []
    for law, n, alt, value in plan:
        rows = [r for tk, r in zip(trial_tasks, res) if tk[:4] == (law, n, alt, float(value))]
        tot = np.sum(rows, axis=0)
        k = tot[4]
        tests.append({"law": law, "n": n, "alternative": alt, "value": float(value),
                      "trials": int(k), "permutation_hi": tot[0] / k,
                      "permutation_lo": tot[1] / k, "replicate_hi": tot[2] / k,
                      "replicate_lo": tot[3] / k})
        print(f"  {law:<17} n={n:>4} {alt:<17} {value:7.4f}: perm {tot[0] / k:.3f}/"
              f"{tot[1] / k:.3f}  replicate {tot[2] / k:.3f}/{tot[3] / k:.3f}", flush=True)
    art.save("detectability.json", {
        "_definition": ("predicted minimum detectable shifts, oracle power at them, and "
                        "the power of the permutation and replicate tests against "
                        "translations and dilations"),
        "alpha": 0.05, "power": 0.80, "trials": TRIALS, "n_perm": N_PERM,
        "cells": cells, "tests": tests,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
