"""May the pilot and the final comparison use the same real rows? (Section 8.3)

The recommended workflow fixes n from a pilot of ten replicates on the trained
models and then compares them. Real rows are scarce, so the pilot would like to
draw its references from the pool that later supplies the final one. Here the
truth is known: P = N(0, I_8), generator A translates P and generator B contracts
it, with W2^2 = 0.4 for both, so that the target of the comparison is zero
(both are on the scalar-affine family), or with A at 0.4 + Delta, so that it is
Delta. In every trial a pool of 4000 rows is drawn; ten references of n0 rows,
drawn from it with replacement between replicates, give the spread from the
optimal potentials; the size n*(Delta) for the power 0.80 is computed from it, at
most 2000; and the comparison is run at that size

  reused    with a reference drawn from the same pool, pilot rows included;
  disjoint  with a reference from 2000 rows that the pilot never saw, the pilot
            being confined to the other 2000.

The floors are exact, from independent pairs in advance. Reported for n0 in
{100, 250, 500}: the level (target zero) and the power (target Delta) of the
per-study test in both arms, over 1000 trials each, and the size chosen; and the
spread that the pilot predicts for n = 1000 over the one observed.

    python experiments/pilot_reuse.py [--workers K]

Writes results/pilot_reuse.json (about 40 processor minutes).
"""
from __future__ import annotations

import argparse
import functools
import time

import _artifacts as art
import _fast_duals as F
import numpy as np
from _parallel import run_tasks
from scipy.stats import norm

D, POOL, N0S, REPS, TRIALS, CHUNK = 8, 4000, (100, 250, 500), 10, 1000, 10
W2SQ, DELTA, N_MAX, N_MIN = 0.4, 0.24, 2000, 100
Z = float(norm.ppf(0.975))
MULT = Z + float(norm.ppf(0.80))
FLOOR_NS = (100, 150, 250, 400, 650, 1000, 1500, 2000)


def shift(w2sq):
    return np.sqrt(w2sq)


def gen(kind, w2sq, n, rng):
    """A: translation along the first axis; B: contraction about the mean."""
    Y = rng.normal(size=(n, D))
    if kind == "A":
        Y[:, 0] += shift(w2sq)
        return Y
    return (1 - np.sqrt(w2sq / D)) * Y


def floor_task(task):
    n, k = task
    rng = np.random.default_rng([2010, n, k])
    return F.fast_d2(rng.normal(size=(n, D)), rng.normal(size=(n, D)))


def evaluate(X, wa, rng, corr_ratio, phi):
    """Paired difference of debiased distances and its per-study standard error."""
    n = len(X)
    da, ua, va = F.fast_duals(X, gen("A", wa, n, rng))
    db, ub, vb = F.fast_duals(X, gen("B", W2SQ, n, rng))
    se = np.sqrt(((ua - ub).var(ddof=1) + va.var(ddof=1) + vb.var(ddof=1)) / n)
    # corrections: lambda phi2(n), one for the translation
    return (da - phi) - (db - corr_ratio * phi), se


def block(task):
    n0, delta, c0, floors = task
    lam = 1 - np.sqrt(W2SQ / D)
    x, y = np.log([f[0] for f in floors]), np.log([f[1] for f in floors])
    phi2 = functools.partial(np.interp, xp=x, fp=y)
    out = []
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([2011, n0, int(1000 * delta), t])
        pool = rng.normal(size=(POOL, D))
        rec = []
        for arm in ("reused", "disjoint"):
            pilot = pool if arm == "reused" else pool[:POOL // 2]
            final = pool if arm == "reused" else pool[POOL // 2:]
            v = []
            for _ in range(REPS):
                X = pilot[rng.choice(len(pilot), n0, replace=False)]
                v.append(evaluate(X, W2SQ + delta, rng, lam, np.exp(phi2(np.log(n0))))[1] ** 2)
            s0 = np.sqrt(np.mean(v))
            n = int(np.clip(np.ceil(n0 * (MULT * s0 / DELTA) ** 2), N_MIN, N_MAX))
            e, se = evaluate(final[rng.choice(len(final), n, replace=False)], W2SQ + delta, rng,
                             lam, np.exp(phi2(np.log(n))))
            rec += [n, float(abs(e) > Z * se), float(s0 * np.sqrt(n0 / 1000)), float(e)]
        out.append(rec)
    return out


def spread_task(k):
    rng = np.random.default_rng([2012, k])
    X = rng.normal(size=(1000, D))
    return (F.fast_d2(X, gen("A", W2SQ + DELTA, 1000, rng))
            - F.fast_d2(X, gen("B", W2SQ, 1000, rng)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    ft = [(n, k) for n in FLOOR_NS for k in range(400)]
    fv = run_tasks(floor_task, ft, workers=a.workers, label="floors", progress_every=1600)
    floors = tuple((n, float(np.mean([v for t, v in zip(ft, fv) if t[0] == n]))) for n in FLOOR_NS)
    sd = float(np.std(run_tasks(spread_task, list(range(600)), workers=a.workers), ddof=1))
    tasks = [(n0, d, c, floors) for n0 in N0S for d in (0.0, DELTA)
             for c in range(0, TRIALS, CHUNK)]
    res = run_tasks(block, tasks, workers=a.workers, label="trials", progress_every=100)
    rows = []
    for n0 in N0S:
        row = {"n0": n0}
        for name, d in (("level", 0.0), ("power", DELTA)):
            x = np.array([r for t, o in zip(tasks, res) if t[:2] == (n0, d) for r in o])
            for i, arm in enumerate(("reused", "disjoint")):
                row[f"{name}_{arm}"] = float(x[:, 4 * i + 1].mean())
                if d:
                    row[f"n_median_{arm}"] = float(np.median(x[:, 4 * i]))
                    row[f"capped_{arm}"] = float((x[:, 4 * i] >= N_MAX).mean())
                    row[f"predicted_over_observed_spread_{arm}"] = float(
                        np.sqrt(np.mean(x[:, 4 * i + 2] ** 2)) / sd)
                else:
                    row[f"mean_{arm}"] = float(x[:, 4 * i + 3].mean())
        rows.append(row)
        print("  ", {k: round(v, 3) for k, v in row.items()}, flush=True)
    art.save("pilot_reuse.json", {
        "_definition": ("level and power of the paired comparison at a size chosen from a pilot, "
                        "with the final reference drawn from the rows of the pilot or from others"),
        "d": D, "pool": POOL, "pilot_replicates": REPS, "trials": TRIALS, "w2sq": W2SQ,
        "delta": DELTA, "n_max": N_MAX, "sd_at_1000": sd, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
