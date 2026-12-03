"""Two further two-sample tests on the draws of the statistic comparison (Section 4.5, Appendix B.6).

statistic_comparison.py compares five statistics under one permutation
calibration. This experiment adds the two tests a referee in kernel testing
or tabular generation would expect, on exactly the same draws (the same
seeds, trial by trial):

  c2st     a classifier two-sample test (Lopez-Paz and Oquab, 2017): the
           statistic is the held-out accuracy of a gradient-boosted tree
           classifier (scikit-learn HistGradientBoostingClassifier, default
           settings, fixed random state, no early stopping) trained to tell the
           reference rows from the generated rows on a fixed half of each,
           chosen at random once per trial. It is calibrated by the pooled
           permutation test (19 permutations of the rows, the split held fixed
           by position), which is exact by Proposition 7.
  mmdagg   the aggregated MMD test of Schrab et al. (2023), with its authors'
           numpy implementation (experiments/_mmdagg_np.py) and their default
           settings: Laplace and Gaussian kernels, ten bandwidths each, uniform
           weights, 2000 + 2000 wild-bootstrap draws and 50 bisection steps.
           Its level is its own, non-asymptotic, calibration.

The rows are those of statistic_comparison.py: on the Gaussian law in d = 8
with correlation 0.6^|i-j| at n = 500, the null and translations,
contractions and shrinkages of the correlation at 0.5, 1 and 1.5 times the
minimum detectable shift of W2; and the reference generators T1 and T2 on the
pools of MagicTelescope:E1r and letter:E1r at n in {250, 500}; 150 trials
each, at level 0.05. As a check that the draws are those of
statistic_comparison.py, the power of W2 is recomputed on two rows (the null
and the change of dependence at one shift) and must equal the stored value.

    python experiments/statistic_baselines.py [--workers K]

Reads results/statistic_comparison.json and the cached pools. Writes
results/statistic_baselines.json (about 12 processor hours: 50 minutes on 14
workers).
"""
from __future__ import annotations

import argparse
import time
import zlib

import numpy as np

import _artifacts as art
import _benchmarks as B
import statistic_comparison as SC
from _parallel import run_tasks

TESTS = ("c2st", "mmdagg")
N_PERM = 19
ALPHA = 0.05
CHUNK = 10
CHECK_ROWS = (("synthetic", "null", 0.0), ("synthetic", "shrinkage", 1.0))


def draw(kind, name, value, t):
    """The pair (X, Y) of trial t of a row, exactly as in
    statistic_comparison.power_block."""
    rng = np.random.default_rng([12, zlib.crc32(kind.encode()), zlib.crc32(name.encode()),
                                 int(1000 * value), t])
    if kind == "synthetic":
        mds, _, _, _ = SC.reference()
        mu, SQ = SC.alternative(name, value * mds)
        X = rng.normal(size=(SC.N_SIDE, SC.D)) @ np.linalg.cholesky(SC.sigma()).T
        Y = mu + rng.normal(size=(SC.N_SIDE, SC.D)) @ np.linalg.cholesky(SQ).T
    else:
        tag, gen = name.split("|")
        n = int(value)
        P = B.pool(tag)
        perm = rng.permutation(len(P))
        X, src = P[perm[:n]], P[perm[n:]]
        if gen == "T1":
            Y = B.t1_blocks(src, n, rng, B.column_blocks(tag))
        else:
            Y = rng.multivariate_normal(src.mean(0), np.cov(src, rowvar=False), size=n)
    return X, Y


def c2st_p(X, Y, seed):
    """Upper-tail permutation p-value of the held-out accuracy."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    n = len(X)
    Z = np.vstack([X, Y])
    lab = np.r_[np.zeros(n), np.ones(len(Y))]
    rs = np.random.default_rng(seed)
    tr = np.r_[rs.permutation(n)[: n // 2], n + rs.permutation(len(Y))[: len(Y) // 2]]
    te = np.setdiff1d(np.arange(len(Z)), tr)

    def acc(Zp):
        clf = HistGradientBoostingClassifier(early_stopping=False, random_state=0)
        clf.fit(Zp[tr], lab[tr])
        return float(np.mean(clf.predict(Zp[te]) == lab[te]))
    t0 = acc(Z)
    tb = [acc(Z[rs.permutation(len(Z))]) for _ in range(N_PERM)]
    return (1 + sum(x >= t0 for x in tb)) / (N_PERM + 1), t0


def block(task):
    kind, name, value, c0 = task
    import certgen as cg
    from _mmdagg_np import mmdagg
    rej = {s: 0 for s in TESTS}
    acc = []
    w2_rej = 0
    check = (kind, name, value) in CHECK_ROWS
    for t in range(c0, c0 + CHUNK):
        X, Y = draw(kind, name, value, t)
        key = zlib.crc32(f"{kind}|{name}|{value}|{t}".encode())
        p, a = c2st_p(X, Y, key)
        rej["c2st"] += int(p <= ALPHA)
        acc.append(a)
        rej["mmdagg"] += int(mmdagg(X, Y, alpha=ALPHA, seed=key))
        if check:
            r = cg.permutation_test(X, Y, n_perm=SC.N_PERM, statistic="w2sq", seed=t)
            w2_rej += int(r.p_hi <= 0.05)
    return {"kind": kind, "name": name, "value": value, "c0": c0, "trials": CHUNK,
            "rejections": rej, "accuracy": acc, "w2_rejections": w2_rej if check else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    stored = {(r["kind"], r["name"], r["value"]): r for r in
              art.load("statistic_comparison.json")["rows"]}
    configs = list(stored)
    for tag in SC.TABLE_CELLS:
        B.column_blocks(tag)
    SC.reference()
    tasks = [(k, nm, v, c) for k, nm, v in configs for c in range(0, SC.TRIALS, CHUNK)]
    parts = run_tasks(block, tasks, workers=a.workers, label="tests", progress_every=20)
    rows = []
    for k, nm, v in configs:
        ps = [p for p in parts if (p["kind"], p["name"], p["value"]) == (k, nm, v)]
        tr = sum(p["trials"] for p in ps)
        row = {"kind": k, "name": nm, "value": v, "trials": int(tr),
               "rejections": {s: sum(p["rejections"][s] for p in ps) for s in TESTS},
               "power": {s: sum(p["rejections"][s] for p in ps) / tr for s in TESTS},
               "c2st_mean_accuracy": float(np.mean([x for p in ps for x in p["accuracy"]])),
               "w2sq_power_stored": stored[(k, nm, v)]["power"]["w2sq"]}
        if (k, nm, v) in CHECK_ROWS:
            row["w2sq_power_recomputed"] = sum(p["w2_rejections"] for p in ps) / tr
            if row["w2sq_power_recomputed"] != row["w2sq_power_stored"]:
                raise SystemExit(f"draws differ from statistic_comparison.py on {k} {nm} {v}: "
                                 f"{row['w2sq_power_recomputed']} != {row['w2sq_power_stored']}")
        rows.append(row)
        print(f"  {k:<9} {nm:<26} {v:>6}: " + " ".join(
            f"{s}={row['power'][s]:.2f}" for s in TESTS)
            + f"  (w2sq {row['w2sq_power_stored']:.2f})", flush=True)
    art.save("statistic_baselines.json", {
        "_definition": ("power at alpha = 0.05 of a classifier two-sample test and of "
                        "MMDAgg on the draws of statistic_comparison.json"),
        "n_perm_c2st": N_PERM, "alpha": ALPHA, "trials": SC.TRIALS,
        "mmdagg": {"source": "github.com/antoninschrab/mmdagg mmdagg/np.py",
                   "commit": "baca0a989273b0961b81135b4488fb5695a9e7ab",
                   "kernel": "laplace_gaussian", "number_bandwidths": 10,
                   "weights_type": "uniform", "B1": 2000, "B2": 2000, "B3": 50,
                   "approximation": "wild bootstrap (equal sample sizes)"},
        "c2st": {"classifier": "sklearn HistGradientBoostingClassifier",
                 "settings": "defaults, early_stopping=False, random_state=0",
                 "split": "half of each sample for training, fixed per trial",
                 "statistic": "held-out accuracy", "calibration": "pooled permutation"},
        "check_rows": [list(r) for r in CHECK_ROWS], "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
