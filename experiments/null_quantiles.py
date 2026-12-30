"""How good are normal quantiles for the null law of the plug-in distance?
(Section 4.2)

The minimum detectable shift of Proposition 8 is distribution-free with the
factors of Cantelli's inequality. The version in use replaces them by normal
quantiles, which no limit theorem justifies: under Q = P the linear term of the
expansion of D^2 vanishes. For the seven laws of experiments/variance_bound.py
against themselves and n in {64, 128, 256, 512}, 4000 independent pairs of
samples give the null law of D^2. Reported per law and size, with phi2 and
sigma_0 the mean and the standard deviation of the 4000 values:

  skewness   of D^2 under Q = P;
  level      P(D^2 > phi2 + z_{0.95} sigma_0), nominal 0.05;
  cantelli   the same with k_{0.05} in place of z_{0.95}, at most 0.05;
  power      of the first test at the shift MDS(n) with normal quantiles, along
             the leading eigenvector of the covariance, nominal 0.80, from the
             identity D^2(X, Y + v) = D^2(X, Y) + |v|^2 - 2 <v, xbar - ybar>.

    python experiments/null_quantiles.py [--workers K]

Writes results/null_quantiles.json (about 5 processor minutes).
"""
from __future__ import annotations

import argparse
import time

import _artifacts as art
import _fast_duals as F
import numpy as np
from _parallel import run_tasks
from scipy.stats import norm, skew
from variance_bound import CASES, draw

LAWS = [c for c, (p, _, q) in CASES.items() if p == q]
N_GRID, REPS, CHUNK = (64, 128, 256, 512), 4000, 200
ALPHA, POWER = 0.05, 0.80


def block(task):
    law, n, c = task
    kind, d, _ = CASES[law]
    out = []
    for r in range(CHUNK):
        rng = np.random.default_rng([2003, LAWS.index(law), n, c, r])
        X, Y = draw(kind, d, n, rng), draw(kind, d, n, rng)
        # every law has a covariance that is a multiple of the identity, so
        # the first axis is a leading eigenvector
        out.append((F.fast_d2(X, Y), float(X[:, 0].mean() - Y[:, 0].mean())))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(w, n, c) for n in sorted(N_GRID, reverse=True) for w in LAWS
             for c in range(REPS // CHUNK)]
    res = run_tasks(block, tasks, workers=a.workers, label="null", progress_every=140)
    import certgen as cg
    rows = []
    for w in LAWS:
        kind, d, _ = CASES[w]
        lam = {"cube": 1 / 12, "gauss": 1.0, "bits": 0.25}[kind]
        for n in N_GRID:
            v = np.array([x for t, r in zip(tasks, res) if t[0] == w and t[1] == n for x in r])
            d2, diff = v.T

            class M:
                sd_d2, lam_max, spreads_available = float(d2.std(ddof=1)), lam, True
            M.n = n
            phi2, s0 = float(d2.mean()), M.sd_d2
            shift = cg.minimum_detectable_shift(M, ALPHA, POWER)
            thr = phi2 + norm.ppf(1 - ALPHA) * s0
            rows.append({"law": w, "d": d, "n": n, "replicates": len(d2), "phi2": phi2,
                         "sd_d2": s0, "skewness": float(skew(d2)),
                         "level_normal": float((d2 > thr).mean()),
                         "level_cantelli": float(
                             (d2 > phi2 + np.sqrt((1 - ALPHA) / ALPHA) * s0).mean()),
                         "mds": shift, "power_normal": float(
                             (d2 + shift ** 2 - 2 * shift * diff > thr).mean())})
            r = rows[-1]
            print(f"  {w:<7} n={n:<4} skew {r['skewness']:+.2f} level {r['level_normal']:.3f} "
                  f"cantelli {r['level_cantelli']:.4f} power {r['power_normal']:.3f}", flush=True)
    art.save("null_quantiles.json", {
        "_definition": ("skewness of the same-law squared distance, and the level and the power "
                        "at the minimum detectable shift of the moment test with normal "
                        "quantiles"),
        "alpha": ALPHA, "power": POWER, "replicates": REPS, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
