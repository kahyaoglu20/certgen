"""Coverage of the prescription interval when the sizes of the grid share one
pool (Appendix C.7).

experiments/interval_coverage.py checks the interval of a prescription on exact
power laws with independent replicates. On data the re-splits at every size come
from one pool, so the errors of log f(n) are correlated across sizes, and the
largest sizes, which reuse most rows, are weighted up. Here the coverage is
measured over independent pools, in a paired design that separates this from
the bending of the floors: for each of five laws and 100 trials the floor law is
fitted

  shared       to re-splits of one pool of N = 4000 rows (grid 62, ..., 2000,
               20 replicates per size), the protocol of the benchmark study;
  independent  to as many replicates between independent samples of the law.

Both fits see the same floor, whatever its shape, and differ in the dependence
only. The targets are the floors at n = 2000, the edge of the grid, 4000 and
8000, measured as medians over independent pairs of samples (all pairs of the
independent fits at 2000, 200 at 4000 and 100 at 8000). Reported: the coverage
of the calibrated 90% interval of `FloorLaw.required_n_interval` for the true
size, the median ratio of the point prescription to that size, and the standard
deviation of the log prescription across trials over the one that the fit
states (the root mean square of its delta-method standard errors), which is one
for a calibrated fit. Every trial counts, whether or not the specification test
admits its profile; the share admitted is given.

Laws, standardised with their population moments: standard Gaussians in d = 4
and 6, four five-level columns, three binary with three Gaussian columns, and
six Student-t(3) columns (those of curvature_test_size.py and
specification_null_tails.py).

    python experiments/prescription_pools.py [--workers K] [--analyse]

Writes results/prescription_pools.json (about 2 processor hours); --analyse
recomputes the intervals from the profiles stored there (a minute).
"""
from __future__ import annotations

import argparse
import time

import _artifacts as art
import _fast_duals as F
import numpy as np
from _parallel import run_tasks

N, N_REP, TRIALS, DRIFT_BOOT = 4000, 20, 100, 200
GRID = [N // 64, N // 32, N // 16, N // 8, N // 4, N // 2]
LAWS = ("gaussian_d4", "gaussian_d6", "discrete_4x5", "mixed_3b3g", "t3_d6")
TARGETS = {2000: 0, 4000: 200, 8000: 100}      # size: independent pairs


def draw(law, n, rng):
    if law.startswith("gaussian_d"):
        return rng.normal(size=(n, int(law.split("_d")[1])))
    if law == "discrete_4x5":
        return (rng.integers(0, 5, (n, 4)) - 2.0) / np.sqrt(2.0)
    if law == "mixed_3b3g":
        return np.column_stack([2.0 * rng.integers(0, 2, (n, 3)) - 1.0, rng.normal(size=(n, 3))])
    if law == "t3_d6":
        return rng.standard_t(3, size=(n, 6)) / np.sqrt(3.0)
    raise ValueError(law)


def fit_task(task):
    law, t = task
    import certgen as cg
    rng = np.random.default_rng([62000, LAWS.index(law), t])
    X = draw(law, N, rng)
    shared, indep = {}, {}
    for n in GRID:
        s, i = [], []
        for _ in range(N_REP):
            p = rng.permutation(N)[: 2 * n]
            s.append(np.sqrt(F.fast_d2(X[p[:n]], X[p[n:]])))
            i.append(np.sqrt(F.fast_d2(draw(law, n, rng), draw(law, n, rng))))
        shared[n], indep[n] = np.array(s), np.array(i)
    out = {"law": law, "top": indep[GRID[-1]].tolist()}
    for k, reps in (("shared", shared), ("independent", indep)):
        L = cg.fit_floor_law(_replicates=reps, n_grid=GRID, metric="w2", n_rep=N_REP, seed=t,
                             drift_boot=DRIFT_BOOT)
        out[k] = {"floors": [float(x) for x in L.floors], "stds": [float(x) for x in L.stds],
                  "C": float(L.C), "d_eff": float(L.d_eff), "ok": bool(L.single_exponent_ok)}
    return out


def truth_task(task):
    law, n, k = task
    rng = np.random.default_rng([62001, LAWS.index(law), n, k])
    return float(np.sqrt(F.fast_d2(draw(law, n, rng), draw(law, n, rng))))


def assess(law_fit, target, n_true, seed):
    """Interval and delta-method standard error of the log prescription."""
    iv = law_fit.required_n_interval(target, level=0.90, seed=seed, calibrate=True)
    beta, cov, _ = law_fit._wls_cov()
    x = (np.log(target) - beta[1]) / beta[0]            # log n = (log f - a) / b
    g = np.array([-x / beta[0], -1.0 / beta[0]])
    return {"covered": bool(iv["n_lo"] <= n_true <= iv["n_hi"]), "calibrated": iv["calibrated"],
            "admitted": law_fit.single_exponent_ok, "log_ratio": float(x - np.log(n_true)),
            "se": float(np.sqrt(g @ cov @ g))}


def rebuild(rec):
    """The fitted law from its stored profile, for the interval (no bootstrap)."""
    from types import SimpleNamespace

    from certgen.design import FloorLaw
    s = SimpleNamespace(n_grid=np.array(GRID, float), floors=np.array(rec["floors"]),
                        stds=np.array(rec["stds"]), C=rec["C"], d_eff=rec["d_eff"],
                        n_rep=N_REP, single_exponent_ok=rec["ok"])
    s._wls_cov = lambda: FloorLaw._wls_cov(s)
    s.required_n_interval = lambda *a, **k: FloorLaw.required_n_interval(s, *a, **k)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    tt = [(w, n, k) for n in sorted(TARGETS, reverse=True) for w in LAWS for k in range(TARGETS[n])]
    if a.analyse:
        old = art.load("prescription_pools.json")
        truth, fits = old["truth"], old["fits"]
        for f in fits:
            f["top"] = old["top"][f["law"]]
        a.trials = old["trials"]
    else:
        truth = run_tasks(truth_task, tt, workers=a.workers, label="truth", progress_every=300)
        tasks = [(w, t) for w in LAWS for t in range(a.trials)]
        fits = run_tasks(fit_task, tasks, workers=a.workers, label="fits", progress_every=100)
        for w in LAWS:              # the median over all trials stands for the replicates
            v = np.array([x for f in fits if f["law"] == w for x in f["top"]])
            top = [float(np.median(v)), float(v.std(ddof=1)), len(v)]
            for f in fits:
                if f["law"] == w:
                    f["top"] = top
    rows = []
    for w in LAWS:
        fs = [f for f in fits if f["law"] == w]
        for n in TARGETS:
            v = np.array([x for t, x in zip(tt, truth) if t[0] == w and t[1] == n])
            f_true, sd, m = fs[0]["top"] if n == GRID[-1] else (
                float(np.median(v)), float(v.std(ddof=1)), len(v))
            row = {"law": w, "n": n, "floor": f_true, "pairs": int(m), "relative_se_floor": float(
                1.2533 * sd / np.sqrt(m) / f_true)}
            for k in ("shared", "independent"):
                r = [assess(rebuild(f[k]), f_true, n, t) for t, f in enumerate(fs)]
                lr = np.array([x["log_ratio"] for x in r])
                row[k] = {"coverage": float(np.mean([x["covered"] for x in r])),
                          "calibrated_share": float(np.mean([x["calibrated"] for x in r])),
                          "admitted_share": float(np.mean([x["admitted"] for x in r])),
                          "median_ratio": float(np.exp(np.median(lr))),
                          "sd_log_n": float(lr.std(ddof=1)),
                          "sd_over_stated": float(lr.std(ddof=1) / np.sqrt(
                              np.mean([x["se"] ** 2 for x in r])))}
            rows.append(row)
            s, i = row["shared"], row["independent"]
            print(f"  {w:<13} n={n}: coverage shared {s['coverage']:.2f} independent "
                  f"{i['coverage']:.2f}; sd/stated {s['sd_over_stated']:.2f} "
                  f"{i['sd_over_stated']:.2f}; ratio {s['median_ratio']:.3f} "
                  f"{i['median_ratio']:.3f}; cal {s['calibrated_share']:.2f}", flush=True)
    art.save("prescription_pools.json", {
        "_definition": ("coverage of the calibrated 90% prescription interval over independent "
                        "pools, with the grid sizes sharing one pool and with independent "
                        "replicates"),
        "N": N, "grid": GRID, "n_rep": N_REP, "trials": a.trials, "rows": rows,
        "truth": truth, "top": {w: next(f["top"] for f in fits if f["law"] == w) for w in LAWS},
        "fits": [{k: v for k, v in f.items() if k != "top"} for f in fits],
        "elapsed_s": round(time.time() - t0, 1)}, indent=None)


if __name__ == "__main__":
    main()
