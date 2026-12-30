"""Coverage of the specification envelope when the sizes of the grid share one pool
(Appendix C.7).

prescription_pools.py measures the coverage of the prescription interval alone.
The text recommends the specification envelope, whose severity threshold is itself
computed from errors given the pool. Here the envelope is measured on the same
trials: the profiles of prescription_pools.py are drawn again from its seeds (the
floors are checked against the stored ones), each with the bootstrap standard errors
of its log-medians, the severity threshold delta_50 of the profile is computed as for
the benchmark cells (eight repetitions, 600 null and 200 alternative profiles), and
the calibrated 90% interval widened to the envelope at that threshold is compared
with the true size of the targets of prescription_pools.py.

Reported per law and target, for one pool and for independent samples: the coverage
of the interval and of the envelope, over all trials and over the trials whose
profile the specification test admits, for which alone the procedure reports a
prescription; and the width of both, as the median ratio of the upper to the lower
end. A trial whose threshold is not defined counts with its interval alone.

    python experiments/envelope_pools.py [--workers K]

Reads results/prescription_pools.json. Writes results/envelope_pools.json (about 3
processor hours).
"""
from __future__ import annotations

import argparse
import time

import _artifacts as art
import _fast_duals as F
import numpy as np
from _parallel import run_tasks
from prescription_pools import DRIFT_BOOT, GRID, LAWS, N, N_REP, TARGETS, draw

KINDS = ("shared", "independent")


def trial(task):
    law, t, stored, targets = task
    import certgen as cg
    rng = np.random.default_rng([62000, LAWS.index(law), t])
    X = draw(law, N, rng)
    reps = {k: {} for k in KINDS}
    for n in GRID:
        s, i = [], []
        for _ in range(N_REP):
            p = rng.permutation(N)[: 2 * n]
            s.append(np.sqrt(F.fast_d2(X[p[:n]], X[p[n:]])))
            i.append(np.sqrt(F.fast_d2(draw(law, n, rng), draw(law, n, rng))))
        reps["shared"][n], reps["independent"][n] = np.array(s), np.array(i)
    out = {"law": law, "t": t}
    for k in KINDS:
        L = cg.fit_floor_law(_replicates=reps[k], n_grid=GRID, metric="w2", n_rep=N_REP, seed=t,
                             drift_boot=DRIFT_BOOT)
        assert np.allclose(L.floors, stored[k], rtol=1e-9)
        d50 = float("nan")
        if np.isfinite(L.drift_p_value):
            d50 = float(L.severity_panel()["drift_50"])
        rec = {"admitted": bool(L.single_exponent_ok), "drift_50": d50}
        for n, f in targets:
            iv = L.required_n_interval(f, level=0.90, seed=t, calibrate=True)
            env = L.required_n_interval(f, level=0.90, seed=t, calibrate=True,
                                        specification_drift=d50 if np.isfinite(d50) else None)
            rec[str(n)] = [iv["n_lo"], iv["n_hi"], env["n_lo"], env["n_hi"]]
        out[k] = rec
    return out


def summary(R, n, k):
    A = np.array([r[k][str(n)] for r in R], float)
    ok = np.array([r[k]["admitted"] for r in R])

    def cov(lo, hi, sel):
        return float(((A[sel, lo] <= n) & (n <= A[sel, hi])).mean()) if sel.any() else None
    every = np.ones(len(R), bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = [float(np.median(A[:, b] / A[:, a])) for a, b in ((0, 1), (2, 3))]
    return {"interval": cov(0, 1, every), "envelope": cov(2, 3, every),
            "interval_admitted": cov(0, 1, ok), "envelope_admitted": cov(2, 3, ok),
            "admitted": int(ok.sum()), "width_interval": w[0], "width_envelope": w[1],
            "median_drift_50": float(np.nanmedian([r[k]["drift_50"] for r in R]))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    old = art.load("prescription_pools.json")
    floor = {(r["law"], r["n"]): r["floor"] for r in old["rows"]}
    seen, tasks = dict.fromkeys(LAWS, 0), []
    for f in old["fits"]:
        w = f["law"]
        tasks.append((w, seen[w], {k: f[k]["floors"] for k in KINDS},
                      [(n, floor[w, n]) for n in TARGETS]))
        seen[w] += 1
    res = run_tasks(trial, tasks, workers=a.workers, label="trials", progress_every=50)
    rows = []
    for w in LAWS:
        R = [r for r in res if r["law"] == w]
        for n in TARGETS:
            row = {"law": w, "n": n, **{k: summary(R, n, k) for k in KINDS}}
            before = next(r for r in old["rows"] if (r["law"], r["n"]) == (w, n))
            assert all(abs(row[k]["interval"] - before[k]["coverage"]) < 1e-12 for k in KINDS)
            rows.append(row)
            s, i = row["shared"], row["independent"]
            print(f"  {w:<13} n={n}: shared {s['interval']:.2f} -> {s['envelope']:.2f} "
                  f"(admitted {s['admitted']}: {s['envelope_admitted']}), independent "
                  f"{i['interval']:.2f} -> {i['envelope']:.2f}; width {s['width_interval']:.2f} -> "
                  f"{s['width_envelope']:.2f}", flush=True)
    art.save("envelope_pools.json", {
        "_definition": ("coverage of the calibrated 90% prescription interval and of its "
                        "specification envelope over the pools of prescription_pools.json"),
        "N": N, "grid": GRID, "n_rep": N_REP, "trials": old["trials"], "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
