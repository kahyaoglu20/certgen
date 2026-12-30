"""The level of the paired test between two different generators where a few rows carry
the spread (Section 5.2).

The studies of trained generators check the level of the per-study test on identical
copies of one generator, where the part of the reference cancels. Here the two
generators differ and are equally far from the data: A translates the law and B contracts
it about its mean, both at W2^2 = 0.05 of the total variance (the generators of
pilot_reuse_laws.py), so that with the exact floors the target of the comparison is zero
at every size. The laws are the rows of electricity:E1 and MiniBooNE:E1, whose extreme
rows carry the spread, the same two tables in normal scores (E1r), six Student-t(3)
columns, and a Gaussian law.

For n in {250, 1000}, over 2000 trials: the rejection rate at the nominal 5%, on either
side; the mean and the median of the difference over the median standard error; and the
rejection rate of the test centred at the mean over the trials, which no error of the
floors can affect. The floors are means over 4000 independent pairs of samples.

    python experiments/level_heavy_tails.py [--workers K]

Reads the cached pools. Writes results/level_heavy_tails.json (about 1 processor hour).
"""
from __future__ import annotations

import argparse
import time

import _artifacts as art
import _fast_duals as F
import numpy as np
from _parallel import run_tasks
from pilot_reuse_laws import LAM, Z, draw, pair

LAWS = ("electricity:E1", "MiniBooNE:E1", "electricity:E1r", "MiniBooNE:E1r", "t3_d6",
        "gaussian_d8")
NS, TRIALS, PAIRS, CHUNK = (250, 1000), 2000, 4000, 50


def floor_task(task):
    law, n, c = task
    rng = np.random.default_rng([2170, LAWS.index(law), n, c])
    return [F.fast_d2(draw(law, n, rng), draw(law, n, rng)) for _ in range(CHUNK)]


def trial_task(task):
    law, n, c = task
    rng = np.random.default_rng([2171, LAWS.index(law), n, c])
    return [pair(law, draw(law, n, rng), 0.0, rng, 0.0) for _ in range(CHUNK)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    keys = [(w, n) for n in reversed(NS) for w in LAWS]
    ft = [(*k, c) for k in keys for c in range(PAIRS // CHUNK)]
    fv = run_tasks(floor_task, ft, workers=a.workers, label="floors", progress_every=300)
    tt = [(*k, c) for k in keys for c in range(TRIALS // CHUNK)]
    tv = run_tasks(trial_task, tt, workers=a.workers, label="trials", progress_every=200)
    rows = []
    for w in LAWS:
        for n in NS:
            phi = np.array([x for t, v in zip(ft, fv) if t[:2] == (w, n) for x in v])
            x = np.array([y for t, v in zip(tt, tv) if t[:2] == (w, n) for y in v])
            e, se = x[:, 0] - (1 - LAM) * phi.mean(), x[:, 1]
            rows.append({
                "law": w, "n": n, "phi2": float(phi.mean()),
                "phi2_rel_se": float(phi.std(ddof=1) / np.sqrt(len(phi)) / phi.mean()),
                "level": float((np.abs(e) > Z * se).mean()),
                "level_low_side": float((e < -Z * se).mean()),
                "level_high_side": float((e > Z * se).mean()),
                "level_centred": float((np.abs(e - e.mean()) > Z * se).mean()),
                "mean_over_se": float(e.mean() / np.median(se)),
                "mean_mc_se_over_se": float(e.std(ddof=1) / np.sqrt(len(e)) / np.median(se)),
                "median_over_se": float(np.median(e) / np.median(se)),
                "sd_over_median_se": float(e.std(ddof=1) / np.median(se))})
            print("  {law:<16} n={n:<5} level {level:.3f} (low {level_low_side:.3f} high "
                  "{level_high_side:.3f}) centred {level_centred:.3f}  mean/se {mean_over_se:+.2f} "
                  "(+-{mean_mc_se_over_se:.2f}) median/se {median_over_se:+.2f} sd/se "
                  "{sd_over_median_se:.1f}  floor se {phi2_rel_se:.4f}".format(**rows[-1]), flush=True)
    art.save("level_heavy_tails.json", {
        "_definition": ("level of the paired test between a translation and a contraction of one law "
                        "at equal distance from it, on tables with extreme rows, on their normal "
                        "scores and on two synthetic laws"),
        "trials": TRIALS, "floor_pairs": PAIRS, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
