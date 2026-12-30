"""The power that nineteen permutations cost (Appendix B.6).

experiments/statistic_comparison.py calibrates every statistic with 19
permutations, the least number that allows a level of 0.05, while MMDAgg runs
with 2000 + 2000 wild bootstrap draws. On the same draws of the synthetic
alternatives (same seeds), the permutation test with D^2 is repeated with 199
permutations, of which the first 19 are those of that experiment, so both
powers come from the same samples: 150 trials per alternative.

    python experiments/permutation_budget.py [--workers K]

Writes results/permutation_budget.json (about 30 processor minutes).
"""
from __future__ import annotations

import argparse
import time
import zlib

import _artifacts as art
import _fast_duals as F
import numpy as np
import statistic_comparison as S
from _parallel import run_tasks
from scipy.spatial.distance import cdist

B_LARGE, CHUNK = 199, 10
ALTS = [("null", 0.0)] + [(f, v) for f in ("translation", "contraction", "shrinkage")
                          for v in (0.5, 1.0)]


def block(task):
    name, value, c0 = task
    mds = S.reference()[0]
    mu, SQ = S.alternative(name, value * mds)
    LP, LQ = np.linalg.cholesky(S.sigma()), np.linalg.cholesky(SQ)
    n, out = S.N_SIDE, []
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([12, zlib.crc32(b"synthetic"), zlib.crc32(name.encode()),
                                     int(1000 * value), t])
        X = rng.normal(size=(n, S.D)) @ LP.T
        Y = mu + rng.normal(size=(n, S.D)) @ LQ.T
        Z = np.vstack([X, Y])
        C = cdist(Z, Z, "sqeuclidean")

        def stat(i, j):
            K = C[np.ix_(i, j)]
            return float(K[np.arange(n), F.fast_assignment(K)[0]].mean())
        obs = stat(np.arange(n), np.arange(n, 2 * n))
        g = np.random.default_rng(t)               # as in certgen.permutation_test
        ge = []
        for _ in range(B_LARGE):
            p = g.permutation(2 * n)
            ge.append(stat(p[:n], p[n:]) >= obs)
        out.append((bool((1 + sum(ge[:S.N_PERM])) / (S.N_PERM + 1) <= 0.05),
                    bool((1 + sum(ge)) / (B_LARGE + 1) <= 0.05)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(f, v, c) for f, v in ALTS for c in range(0, S.TRIALS, CHUNK)]
    res = run_tasks(block, tasks, workers=a.workers, label="budget", progress_every=35)
    old = art.load("statistic_comparison.json")
    rows = []
    for f, v in ALTS:
        x = np.array([r for t, o in zip(tasks, res) if t[:2] == (f, v) for r in o])
        rows.append({"family": f, "factor": v, "trials": len(x), "power_19": float(x[:, 0].mean()),
                     "power_199": float(x[:, 1].mean())})
        print(f"  {f:<12} {v}: B=19 {rows[-1]['power_19']:.3f}  B=199 {rows[-1]['power_199']:.3f}",
              flush=True)
    art.save("permutation_budget.json", {
        "_definition": ("power of the permutation test with D^2 at 19 and at 199 permutations, on "
                        "the draws of statistic_comparison.json"),
        "source_trials": old.get("trials"), "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
