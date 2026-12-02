"""The exact solver against known asymptotics of random matching
(Section 3.7).

  square  two samples of n uniform points on [0, 1]^2: Ambrosio, Stra and
          Trevisan (2019) prove n E W2^2(mu_n, nu_n) / log n -> 1 / (2 pi);
          the slope of n E W2^2 against log n over n = 500 ... 8000 is
          compared with 1 / (2 pi);
  cube    two samples on [0, 1]^3: Goldman and Trevisan (2021) prove that
          n^{2/3} E W2^2(mu_n, nu_n) converges to a positive constant; the
          renormalised cost is reported over the same sizes.

Replicates: 320, 240, 160, 80, 40 at n = 500, 1000, 2000, 4000, 8000.

    python experiments/matching_constants.py [--workers K]

Writes results/matching_constants.json (about 1 CPU hour).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
from _parallel import run_tasks

PLAN = {500: 320, 1000: 240, 2000: 160, 4000: 80, 8000: 40}


def solve(task):
    dim, n, k = task
    import certgen as cg
    rng = np.random.default_rng([2019, dim, n, k])
    return cg.w2_squared(rng.random((n, dim)), rng.random((n, dim)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(dim, n, k) for dim in (2, 3) for n, R in PLAN.items() for k in range(R)]
    tasks.sort(key=lambda t: -t[1])
    vals = run_tasks(solve, tasks, workers=a.workers)
    out = {}
    for dim in (2, 3):
        rows = []
        for n, R in PLAN.items():
            v = np.array([x for t, x in zip(tasks, vals) if t[0] == dim and t[1] == n])
            scale = n if dim == 2 else n ** (2.0 / 3.0)
            rows.append({"n": n, "replicates": int(len(v)),
                         "renormalised": float(scale * v.mean()),
                         "se": float(scale * v.std(ddof=1) / np.sqrt(len(v)))})
        out[dim] = rows
    ns = np.array([r["n"] for r in out[2]], float)
    y = np.array([r["renormalised"] for r in out[2]])
    w = 1.0 / np.array([r["se"] for r in out[2]]) ** 2
    X = np.column_stack([np.log(ns), np.ones_like(ns)])
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = cov @ (X.T @ (w * y))
    art.save("matching_constants.json", {
        "_definition": ("renormalised expected squared matching cost of two uniform "
                        "samples on the unit square (n E W2^2) and cube "
                        "(n^{2/3} E W2^2), exact assignment"),
        "square": out[2], "cube": out[3],
        "square_slope_in_log_n": float(beta[0]),
        "square_slope_se": float(np.sqrt(cov[0, 0])),
        "theory_slope": float(1.0 / (2.0 * np.pi)),
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)
    print(f"slope {beta[0]:.4f} +/- {np.sqrt(cov[0, 0]):.4f} vs 1/(2 pi) = {1 / (2 * np.pi):.4f}")


if __name__ == "__main__":
    main()
