"""Out-of-sample validation of the bias-based prescription (Appendix C.4).

The floor law of every E1 and E1r cell is fitted on its analysis pool of
16000 rows (results/benchmark_floor_laws.json, grid 250 ... 8000). On rows
outside the pool, transformed with the transforms fitted on the pool, the
floor is measured beyond the grid at n = 16384 and 32768 (about 2 and 4 times
the largest grid size) and, as a check at the edge of the grid, at n = 8192,
where the table has enough rows outside the pool (2n rows per replicate; 6, 4
and 2 replicates). For every measured size:

  prediction  the fitted floor C n^{-1/d_eff} against the measured median,
              and the relative error;
  coverage    whether n lies in the calibrated 90% prescription interval for
              the target equal to the measured floor, without and with the
              specification envelope at the cell's severity threshold
              (results/severity.json); and the ratio of the point
              prescription to n.
  range       the largest distance of a row from the mean of the pool, in the
              pool's standardised units, inside the pool and among the rows
              outside it (a sample that contains a row at distance M from
              every row of the other sample is at least M / sqrt(n) from it).

One solve at n = 32768 holds an 8.6 GB cost matrix, so the three sizes run in
phases with 6, 3 and 1 workers.

    python experiments/prescription_validation.py [--phases 8192,16384,32768]

The summary is given separately beyond the grid (n at least twice its largest
size) and at its edge, over the qualifying cells.

Reads the cached tables. Writes results/prescription_validation.json (about
7 processor hours, 5 hours of wall time with the phases above). elapsed_s
accumulates over resumed runs.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
import _benchmarks as B
from _parallel import iter_tasks

PLAN = {8192: (6, 6), 16384: (4, 3), 32768: (2, 1)}   # n: (replicates, workers)
NAME = "prescription_validation.json"


def solve(task):
    tag, n, k = task
    from certgen.discrepancy import w2_exact
    O = B.outside(tag)
    rng = np.random.default_rng([2048, n, k])
    idx = rng.permutation(len(O))[: 2 * n]
    return {"tag": tag, "n": n, "rep": k,
            "d": float(w2_exact(O[idx[:n]], O[idx[n:]], max_n=n))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="8192,16384,32768")
    a = ap.parse_args(argv)
    t0 = time.time()
    src = art.load("benchmark_floor_laws.json")
    sev = {t["dataset"]: t for t in art.load("severity.json")["tables"]} \
        if art.exists("severity.json") else {}
    recs = {r["dataset"]: r for r in src["records"]}
    state = art.load(NAME) if art.exists(NAME) else {"solves": []}
    done = {(s["tag"], s["n"], s["rep"]) for s in state["solves"]}
    tags = [t for t, _, e in B.cells() if e in ("E1", "E1r")]
    for n in [int(x) for x in a.phases.split(",")]:
        reps, workers = PLAN[n]
        tasks = [(t, n, k) for t in tags for k in range(reps)
                 if B.outside_rows(t) >= 2 * n and (t, n, k) not in done]
        print(f"phase n={n}: {len(tasks)} solves with {workers} workers", flush=True)
        for _, res in iter_tasks(solve, tasks, workers=workers, label=f"n={n}",
                                 progress_every=4):
            state["solves"].append(res)
            art.save(NAME, state, quiet=True)
    state["solves"].sort(key=lambda s: (s["tag"], s["n"], s["rep"]))
    rows = []
    for t in tags:
        rec = recs[t]
        law = B.law_from_record(rec, int(src["_config"]["n_rep"]),
                                drift_boot=int(src["_config"]["drift_boot"]))
        d50 = sev.get(t, {}).get("drift_50_median")
        gmax = max(int(v) for v in rec["n_grid"])
        rng = None
        for n in PLAN:
            vals = [s["d"] for s in state["solves"] if s["tag"] == t and s["n"] == n]
            if not vals:
                continue
            meas = float(np.median(vals))
            if rng is None:
                rng = (float(np.linalg.norm(B.pool(t), axis=1).max()),
                       float(np.linalg.norm(B.outside(t), axis=1).max()))
            pred = law.floor_at(n)
            iv = law.required_n_interval(meas, level=0.90, seed=3, calibrate=True)
            ive = law.required_n_interval(meas, level=0.90, seed=3, calibrate=True,
                                          specification_drift=d50 if d50 else None)
            n_point = float((law.C / meas) ** law.d_eff)
            rows.append({"dataset": t, "n": n, "replicates": len(vals),
                         "measured_floor": meas, "predicted_floor": pred,
                         "relative_error": float(pred / meas - 1.0),
                         "admissible": bool(rec.get("admissible", False)),
                         "qualifies": t in set(src["summary"]["qualifying"]),
                         "n_point_full_fit": n_point,
                         "point_over_n": n_point / n,
                         "interval": [iv["n_lo"], iv["n_hi"]],
                         "covered": bool(iv["n_lo"] <= n <= iv["n_hi"]),
                         "interval_envelope": [ive["n_lo"], ive["n_hi"]],
                         "covered_envelope": bool(ive["n_lo"] <= n <= ive["n_hi"]),
                         "drift_50": d50,
                         "grid_max": gmax, "beyond_grid": bool(n >= 2 * gmax),
                         "pool_max_norm": rng[0], "outside_max_norm": rng[1]})
            r = rows[-1]
            print(f"  {t:<22} n={n:>5}: floor {meas:.4f} predicted {pred:.4f} "
                  f"({r['relative_error']:+.2%}); n*/n {r['point_over_n']:.2f}; covered "
                  f"{r['covered']}/{r['covered_envelope']}", flush=True)
    def summary(q):
        return {"cases": len(q), "cells": len({r["dataset"] for r in q}),
                "coverage": float(np.mean([r["covered"] for r in q])) if q else None,
                "coverage_envelope": float(np.mean([r["covered_envelope"] for r in q]))
                if q else None,
                "median_abs_relative_error": float(np.median(
                    [abs(r["relative_error"]) for r in q])) if q else None}

    qual = [r for r in rows if r["qualifies"]]
    state.update({"_definition": ("floor measured on rows outside the pool, beyond the "
                                  "fitting grid (n at least twice its largest size) and at "
                                  "its edge, against the fitted floor law and its "
                                  "prescription interval"),
                  "plan": {str(k): v[0] for k, v in PLAN.items()},
                  "rows": rows,
                  "summary": {"beyond_grid": summary([r for r in qual if r["beyond_grid"]]),
                              "edge_of_grid": summary([r for r in qual if not r["beyond_grid"]])},
                  "elapsed_s": round(state.get("elapsed_s", 0.0) + time.time() - t0, 1)})
    art.save(NAME, state, indent=1)


if __name__ == "__main__":
    main()
