"""Reusing the rows of the pilot on laws with heavy tails, atoms and mixed columns
(Section 8.3, Appendix B.9).

pilot_reuse.py answers the question for a Gaussian law, with sizes up to half of
the pool. Here the same comparison is made on seven laws and with the constraint
of the procedure, n <= N / 4: a Gaussian law, six Student-t(3) columns (no fourth
moment), four columns of five levels, three binary with three Gaussian columns,
and the encoded rows of three benchmark tables, each taken as a law of its own:
electricity:E1 and MiniBooNE:E1, whose extreme rows carry the spread, and
adult:E2oh with its one-hot columns. Rows are drawn independently from the law,
so the truth is known on all of them: generator A translates it, generator B
contracts it about its mean, both on the scalar-affine family, at W2^2 = 0.05 of
the total variance, or A at 0.05 of it plus Delta. With the exact floors the target
of the comparison is zero or Delta (Corollary 1 (i)).

In every trial a pool of N = 4000 rows is drawn. Ten references of n0 = 250 rows
from it give the spread, from the optimal potentials, and the size n*(Delta) for
the power 0.80, at least 100 and at most N / 4 = 1000. The comparison is then run
once at that size

  reused     with a reference drawn from the same pool, pilot rows included;
  disjoint   with the pilot confined to one half of the pool and the reference to
             the other;
  estimated  as `reused`, but with the size for the difference that the pilot
             itself measured in place of the fixed Delta (target zero only).

Delta is fixed in advance by the law: the difference that n = 500 detects with
power 0.80 given the spread at 500 over 2000 independent replicates. The floors are
means over independent pairs of samples (4000 pairs at each of six sizes).
Reported per law: the level over 2000 trials and the power over 1000, the median size, the share of trials at the upper limit, and the difference between
the two arms with its standard error.

    python experiments/pilot_reuse_laws.py [--workers K]

Reads the cached pools. Writes results/pilot_reuse_laws.json (about 5 processor
hours).
"""
from __future__ import annotations

import argparse
import functools
import time

import _artifacts as art
import _benchmarks as B
import _fast_duals as F
import numpy as np
from _parallel import run_tasks
from scipy.stats import norm

POOL, N0, REPS, CHUNK = 4000, 250, 10, 20
TRIALS = (2000, 1000)                       # for the level and for the power
SHARE, N_MIN, N_MAX, N_REF, SPREAD_REPS = 0.05, 100, POOL // 4, 500, 2000
FLOOR_NS, FLOOR_PAIRS = (100, 160, 250, 400, 650, 1000), 4000
Z = float(norm.ppf(0.975))
MULT = Z + float(norm.ppf(0.80))
LAWS = ("gaussian_d8", "t3_d6", "discrete_4x5", "mixed_3b3g", "electricity:E1",
        "MiniBooNE:E1", "adult:E2oh")


def draw(law, n, rng):
    if law == "gaussian_d8":
        return rng.normal(size=(n, 8))
    if law == "t3_d6":
        return rng.standard_t(3, size=(n, 6)) / np.sqrt(3.0)
    if law == "discrete_4x5":
        return (rng.integers(0, 5, (n, 4)) - 2.0) / np.sqrt(2.0)
    if law == "mixed_3b3g":
        return np.column_stack([2.0 * rng.integers(0, 2, (n, 3)) - 1.0, rng.normal(size=(n, 3))])
    P = B.pool(law)
    return P[rng.integers(0, len(P), n)]


@functools.lru_cache(maxsize=None)
def moments(law):
    """Mean and total variance of the law."""
    if ":" in law:
        P = B.pool(law)
        return P.mean(0), float(P.var(0).sum())
    d = {"gaussian_d8": 8, "t3_d6": 6, "discrete_4x5": 4, "mixed_3b3g": 6}[law]
    return np.zeros(d), float(d)


def gen(law, kind, w2sq, n, rng):
    """A: translation along the diagonal; B: contraction about the mean."""
    m, tau2 = moments(law)
    Y = draw(law, n, rng)
    if kind == "A":
        return Y + np.sqrt(w2sq / len(m))
    return m + (1 - np.sqrt(w2sq / tau2)) * (Y - m)


LAM = 1 - np.sqrt(SHARE)


def pair(law, X, delta, rng, phi):
    """Paired difference of the debiased distances and its per-study standard error."""
    n, w = len(X), SHARE * moments(law)[1]
    da, ua, va = F.fast_duals(X, gen(law, "A", w + delta, n, rng))
    db, ub, vb = F.fast_duals(X, gen(law, "B", w, n, rng))
    se = np.sqrt(((ua - ub).var(ddof=1) + va.var(ddof=1) + vb.var(ddof=1)) / n)
    return (da - phi) - (db - LAM * phi), se


def floor_task(task):
    law, n, c = task
    rng = np.random.default_rng([2110, LAWS.index(law), n, c])
    return [F.fast_d2(draw(law, n, rng), draw(law, n, rng)) for _ in range(100)]


def spread_task(task):
    law, c = task
    rng = np.random.default_rng([2112, LAWS.index(law), c])
    return [pair(law, draw(law, N_REF, rng), 0.0, rng, 0.0) for _ in range(50)]


def block(task):
    law, target, delta, c0, floors = task
    x, y = np.log([f[0] for f in floors]), np.log([f[1] for f in floors])

    def phi(n):
        return float(np.exp(np.interp(np.log(n), x, y)))

    def size(s0, d):
        n = N0 * (MULT * s0 / d) ** 2 if d > 0 else np.inf
        return int(np.clip(np.ceil(min(n, 1e9)), N_MIN, N_MAX))
    out = []
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([2111, LAWS.index(law), int(target > 0), t])
        pool, rec = draw(law, POOL, rng), {}
        for arm in ("reused", "disjoint"):
            pilot = pool if arm == "reused" else pool[:POOL // 2]
            final = pool if arm == "reused" else pool[POOL // 2:]
            r = [pair(law, pilot[rng.choice(len(pilot), N0, replace=False)], target, rng, phi(N0))
                 for _ in range(REPS)]
            s0 = float(np.sqrt(np.mean([v[1] ** 2 for v in r])))
            sizes = {arm: size(s0, delta)}
            if arm == "reused" and target == 0:
                sizes["estimated"] = size(s0, abs(float(np.mean([v[0] for v in r]))))
            for k, n in sizes.items():
                e, se = pair(law, final[rng.choice(len(final), n, replace=False)], target, rng,
                             phi(n))
                rec[k] = [n, int(abs(e) > Z * se)]
        out.append(rec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    ft = sorted(((w, n, c) for w in LAWS for n in FLOOR_NS for c in range(FLOOR_PAIRS // 100)),
                key=lambda t: -t[1])
    fv = run_tasks(floor_task, ft, workers=a.workers, label="floors", progress_every=400)
    st = [(w, c) for w in LAWS for c in range(SPREAD_REPS // 50)]
    sv = run_tasks(spread_task, st, workers=a.workers, label="spread", progress_every=100)
    info = {}
    for w in LAWS:
        fl, err = [], []
        for n in FLOOR_NS:
            v = np.array([x for t, o in zip(ft, fv) if t[:2] == (w, n) for x in o])
            fl.append((n, float(v.mean())))
            err.append(float(v.std(ddof=1) / np.sqrt(len(v)) / v.mean()))
        e = np.array([x[0] for t, o in zip(st, sv) if t[0] == w for x in o])
        sd = float(e.std(ddof=1))
        info[w] = {"floors": tuple(fl), "floor_rel_se": max(err), "sd_at_500": sd,
                   "delta": MULT * sd, "tau2": moments(w)[1],
                   "kurtosis_of_difference": float(((e - e.mean()) ** 4).mean() / e.var() ** 2)}
        print(f"  {w:<16} sd(500) {sd:.4g}  delta/tau2 {MULT * sd / info[w]['tau2']:.3f}  "
              f"floor rel. se {max(err):.4f}", flush=True)
    tasks = [(w, info[w]["delta"] if p else 0.0, info[w]["delta"], c, info[w]["floors"])
             for w in LAWS for p in (0, 1) for c in range(0, TRIALS[p], CHUNK)]
    res = run_tasks(block, tasks, workers=a.workers, label="trials", progress_every=100)
    rows = []
    for w in LAWS:
        row = {"law": w, **{k: v for k, v in info[w].items() if k != "floors"},
               "phi2": [list(f) for f in info[w]["floors"]]}
        for name, p in (("level", False), ("power", True)):
            R = [r for t, o in zip(tasks, res) if t[0] == w and (t[1] > 0) == p for r in o]
            for arm in R[0]:
                x = np.array([r[arm] for r in R], float)
                row[f"{name}_{arm}"] = float(x[:, 1].mean())
                row[f"n_median_{name}_{arm}"] = float(np.median(x[:, 0]))
                row[f"at_limit_{name}_{arm}"] = float((x[:, 0] >= N_MAX).mean())
            d = np.array([r["reused"][1] - r["disjoint"][1] for r in R], float)
            row[f"{name}_reused_minus_disjoint"] = float(d.mean())
            row[f"{name}_difference_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
        rows.append(row)
        print(f"  {w:<16} level {row['level_reused']:.3f} {row['level_disjoint']:.3f} estimated "
              f"{row['level_estimated']:.3f}; power {row['power_reused']:.3f} "
              f"{row['power_disjoint']:.3f}; n {row['n_median_level_reused']:.0f}", flush=True)
    art.save("pilot_reuse_laws.json", {
        "_definition": ("level and power of the paired comparison at a size chosen from a pilot "
                        "that shares its pool of real rows, by law, with n at most N / 4"),
        "pool": POOL, "n0": N0, "pilot_replicates": REPS, "trials_level": TRIALS[0],
        "trials_power": TRIALS[1], "n_min": N_MIN,
        "n_max": N_MAX, "w2sq_over_tau2": SHARE, "floor_pairs": FLOOR_PAIRS,
        "spread_replicates": SPREAD_REPS, "rows": rows, "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
