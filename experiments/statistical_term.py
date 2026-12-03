"""The statistical term of a certificate, computed directly (Section 9.2, Appendix B.12).

For P = N(0, I_d) and one sample of N points with empirical measure mu_N,
S = W2(P, mu_N) is a semi-discrete transport cost. By duality, for every
weight vector w,

    S^2 >= mean_i w_i + E_x [ min_i ( |x - x_i|^2 - w_i ) ],

so any w gives a lower bound, estimated without bias on fresh draws from P.
The weights are found by averaged stochastic ascent on this dual (2500 steps,
batches of 8192 or 16384 draws), and the bound is evaluated on 40 fresh
batches with its Monte-Carlo error. The convexity bracket of certgen.moments
gives the upper side, E S^2 <= E D^2(X_N, X'_N), with E D^2 the mean square
of the two-sample replicates of results/reference_tables.json. Three samples
mu_N per cell, for d in {8, 16, 32, 64, 128} at N in {256, 1024} and
d in {32, 64} at N = 4096.

    python experiments/statistical_term.py [--workers K] [--threads T]

Writes results/statistical_term.json (about 4 CPU hours with multi-threaded
linear algebra).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

import _artifacts as art

CELLS = ([(d, N) for N in (256, 1024) for d in (8, 16, 32, 64, 128)]
         + [(32, 4096), (64, 4096)])
REPS = 3
STEPS = 2500
EVAL_BATCHES = 40


def dual_bound(task):
    d, N, rep, threads = task
    t0 = time.time()
    rng = np.random.default_rng([2026, d, N, rep])
    x = rng.normal(size=(N, d))
    x2 = (x ** 2).sum(1)
    B = 8192 if N <= 256 else 16384
    w = np.zeros(N)
    wbar, nbar = np.zeros(N), 0
    for t in range(STEPS):
        Xb = rng.normal(size=(B, d))
        idx = np.argmax(2.0 * Xb @ x.T - x2 + w, axis=1)
        m = np.bincount(idx, minlength=N) / B
        w += 2.0 * np.sqrt(d) / (1.0 + t / 150.0) ** 0.7 * (1.0 / N - m) * N
        w -= w.mean()
        if t >= STEPS // 2:
            wbar += w
            nbar += 1
    wbar /= nbar
    vals = []
    for _ in range(EVAL_BATCHES):
        Xb = rng.normal(size=(B, d))
        best = (2.0 * Xb @ x.T - x2 + wbar).max(axis=1)
        vals.append(float(np.mean((Xb ** 2).sum(1) - best)) + float(wbar.mean()))
    vals = np.asarray(vals)
    return {"d": d, "N": N, "rep": rep, "dual_mean": float(vals.mean()),
            "dual_se": float(vals.std(ddof=1) / np.sqrt(len(vals))),
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    import concurrent.futures as cf
    import multiprocessing as mp
    # linear-algebra threads per worker, inherited by the spawned workers
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    t0 = time.time()
    tasks = [(d, N, r, a.threads) for d, N in CELLS for r in range(REPS)]
    tasks.sort(key=lambda t: -(t[1] * t[0]))
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
        res = list(ex.map(dual_bound, tasks))
    ref = art.load("reference_tables.json")
    rcell = {(c["N"], c["d"]): c for c in ref["r_cells"]}
    rows = []
    for d, N in CELLS:
        rs = [r for r in res if (r["d"], r["N"]) == (d, N)]
        s2 = float(np.mean([r["dual_mean"] for r in rs]))
        c = rcell.get((N, d))
        tau = np.sqrt(d)
        if c is not None:
            vals = np.asarray(c["values"], float)        # D / tau per replicate
            r_mean, r_rms = float(vals.mean()), float(np.sqrt(np.mean(vals ** 2)))
        else:
            r_mean = r_rms = float("nan")
        s_lo = np.sqrt(max(s2, 0.0)) / tau
        rows.append({"d": d, "N": N, "reps": len(rs), "S_over_tau_lower": float(s_lo),
                     "S2_lower": s2, "S2_lower_se": float(np.sqrt(np.mean(
                         [r["dual_se"] ** 2 for r in rs]) / len(rs))),
                     "S2_between_samples_sd": float(np.std([r["dual_mean"] for r in rs], ddof=1)),
                     "r_mean": r_mean, "r_rms": r_rms,
                     "ratio_r_over_S": float(r_mean / s_lo) if s_lo > 0 else float("nan"),
                     "bracket_low": r_mean / 2.0, "bracket_high": r_rms,
                     "seconds": float(sum(r["seconds"] for r in rs))})
        print(f"  d={d:>3} N={N:>5}: S/tau >= {s_lo:.4f}; r = {r_mean:.4f} "
              f"(ratio {rows[-1]['ratio_r_over_S']:.4f}); bracket "
              f"[{r_mean / 2:.4f}, {r_rms:.4f}]", flush=True)
    art.save("statistical_term.json", {
        "_definition": ("dual lower bound on S = W2(P, mu_N) for isotropic Gaussian P, "
                        "the two-sample floor ratio r of the reference tables, and the "
                        "bracket E D / 2 <= E S <= (E D^2)^{1/2}, all over tau"),
        "steps": STEPS, "eval_batches": EVAL_BATCHES, "reps": REPS, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
