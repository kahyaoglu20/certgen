"""The variance rule in high dimension (Section 5.2, Appendix B.7).

The rule of Proposition 10 says that the spread of the paired difference of
two generators' distances to a shared reference decays as n^{-1/2} whatever
the dimension. The benchmark evidence is at dimension 16 at most; this
experiment checks the rule where evaluations of image models work, in
dimensions up to 512, and on a 64-dimensional table.

  gaussian  P = N(0, I_d), d in {8, 32, 128, 512}. Generator A translates P
            along the first axis and generator B contracts it about its
            mean, both at W2^2(P, Q) = 0.05 d (5% of the total variance), so
            both lie on the scalar-affine family and the target of the
            comparison is exactly zero. For n in {250, 500, 1000, 2000, 4000},
            120 replicates of Delta = D^2(X, Y_A) - D^2(X, Y_B) with a fresh
            shared reference X.
  digits    the 1797 images of scikit-learn's digits data, 8 x 8 pixels
            (64 columns, the constant ones dropped), standardised. The
            independent-columns reference T1 against the Gaussian reference
            T2, both fitted on all rows, against a reference of n rows drawn
            without replacement, for n in {50, 100, 200, 400} (at most 22% of
            the rows; the finite-population factor 1 - n/1797 lowers the
            spread at n = 400 by at most 12%); 120 replicates.

Reported per setting and n: the standard deviation of Delta over the
replicates with a 90% interval, the slope of log sd against log n, and the
ratio of the spread observed at every n to the spread extrapolated from the
smallest size by the rule, s(n) = s(n0) (n0 / n)^{1/2}.

    python experiments/variance_rule_high_dim.py [--workers K]

Writes results/variance_rule_high_dim.json (about 6 processor hours).
"""
from __future__ import annotations

import argparse
import time
import zlib

import numpy as np
from scipy.stats import chi2

import _artifacts as art
from _parallel import run_tasks

DIMS = (8, 32, 128, 512)
N_GRID = (250, 500, 1000, 2000, 4000)
DIGITS_GRID = (50, 100, 200, 400)
REPS = 120
CHUNK = 5
SHARE = 0.05                     # W2^2(P, Q) / tr Sigma_P of both generators


def digits_rows():
    from sklearn.datasets import load_digits
    X = load_digits().data.astype(float)
    X = X[:, X.std(0) > 0]
    return (X - X.mean(0)) / X.std(0)


def task(t):
    setting, d, n, c0 = t
    import certgen as cg
    out = []
    if setting == "gaussian":
        w2 = SHARE * d
        lam = 1.0 - np.sqrt(SHARE)                  # (1 - lam)^2 d = w2
        v = np.zeros(d)
        v[0] = np.sqrt(w2)
        for r in range(c0, c0 + CHUNK):
            rng = np.random.default_rng([4041, d, n, r])
            X = rng.normal(size=(n, d))
            YA = rng.normal(size=(n, d)) + v
            YB = lam * rng.normal(size=(n, d))
            out.append(cg.w2_squared(X, YA) - cg.w2_squared(X, YB))
    else:
        Z = digits_rows()
        t1, t2 = cg.get_baseline("T1_marginals"), cg.get_baseline("T2_gaussian")
        for r in range(c0, c0 + CHUNK):
            rng = np.random.default_rng([4042, zlib.crc32(b"digits"), n, r])
            X = Z[rng.choice(len(Z), n, replace=False)]
            YA = t1(Z, n, seed=int(rng.integers(2 ** 31)))
            YB = t2(Z, n, seed=int(rng.integers(2 ** 31)))
            out.append(cg.w2_squared(X, YA) - cg.w2_squared(X, YB))
    return {"setting": setting, "d": d, "n": n, "c0": c0, "delta": out}


def summarise(ns, vals):
    sds = np.array([np.std(vals[n], ddof=1) for n in ns])
    k = REPS - 1
    lo = sds * np.sqrt(k / chi2.ppf(0.95, k))
    hi = sds * np.sqrt(k / chi2.ppf(0.05, k))
    slope = float(np.polyfit(np.log(ns), np.log(sds), 1)[0])
    pred = sds[0] * np.sqrt(ns[0] / np.array(ns, float))
    return {"n": list(ns), "sd": sds.tolist(), "sd_ci90": [lo.tolist(), hi.tolist()],
            "mean": [float(np.mean(vals[n])) for n in ns],
            "slope_log_sd": slope, "observed_over_extrapolated": (sds / pred).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    p_digits = int(digits_rows().shape[1])
    tasks = [("gaussian", d, n, c) for d in DIMS for n in N_GRID for c in range(0, REPS, CHUNK)]
    tasks += [("digits", p_digits, n, c) for n in DIGITS_GRID for c in range(0, REPS, CHUNK)]
    tasks.sort(key=lambda t: -(t[2] ** 2.5) * (1 + t[1] / 64))
    parts = run_tasks(task, tasks, workers=a.workers, label="delta", progress_every=40)
    vals = {}
    for p in parts:
        vals.setdefault((p["setting"], p["d"]), {}).setdefault(p["n"], []).extend(p["delta"])
    rows = []
    for d in DIMS:
        s = summarise(N_GRID, vals[("gaussian", d)])
        rows.append({"setting": "gaussian", "d": d, "w2sq_each": SHARE * d,
                     "lam": 1.0 - np.sqrt(SHARE), **s})
        print(f"  gaussian d={d:<4d} slope {s['slope_log_sd']:+.3f}  obs/extrap "
              + " ".join(f"{x:.2f}" for x in s["observed_over_extrapolated"]), flush=True)
    s = summarise(DIGITS_GRID, vals[("digits", p_digits)])
    rows.append({"setting": "digits", "d": p_digits, "rows_total": 1797, **s})
    print(f"  digits   d={p_digits:<4d} slope {s['slope_log_sd']:+.3f}  obs/extrap "
          + " ".join(f"{x:.2f}" for x in s["observed_over_extrapolated"]), flush=True)
    art.save("variance_rule_high_dim.json", {
        "_definition": ("spread of the paired difference of two generators' squared "
                        "distances to a shared reference against n, in dimensions up "
                        "to 512 and on the digits table"),
        "replicates": REPS, "share": SHARE, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
