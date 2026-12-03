"""Coverage of the sample-size interval (Section 5.3, Appendix B.10).

Floor profiles are drawn on the six-point grid {125, ..., 4000} with
n_rep = 20 lognormal replicates and passed through certgen.fit_floor_law
(`_replicates`). Four measurements:

  1. implementation check: coverage of the 90% interval on exact power laws
     C n^(-1/d) (C = 3) for the targets n = 1000 and 40000 and of the
     exponent interval, d in {4, 5, 6, 8}, replicate CV in {0.03, 0.08,
     0.13}; this verifies the construction under its own model and cannot
     fail for any other reason;
  2. level calibration: delivered coverage at six nominal levels on the same
     laws and its inversion, the map certgen.design.INTERVAL_LEVEL_CALIBRATION;
  3. misspecification: the truth is the two-scale floor n^(-1/2) + 0.35
     n^(-1/8); among the profiles that pass the gate (decreasing floor,
     specification test p >= 0.05), the coverage of the calibrated 90%
     interval for the sizes at which the true floor reaches its values at
     n = 10000 and 40000, without and with the specification envelope at the
     profile's own severity threshold drift_50 (400 trials per precision);
  4. the interval widths on the qualifying benchmark cells at targets
     2.5 and 10 times the top of their grids (results/benchmark_floor_laws.json);
     widths describe the precision of the fit, not the accuracy of the
     extrapolation, which experiments/prescription_validation.py measures.

    python experiments/interval_coverage.py [--workers K] [--real-only]

Writes results/interval_coverage.json (about 1.5 CPU hours).
"""
from __future__ import annotations

import argparse

import numpy as np

import _artifacts as art
from _benchmarks import law_from_record
from _parallel import run_tasks

TRIALS = 200
N_REP = 20
LEVEL = 0.90
LEVELS = (0.80, 0.85, 0.90, 0.925, 0.95, 0.975)
GRID = np.array([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])
MIS_TRIALS = 400


def profile(rng, f0, cv, seed, drift_boot=100):
    import certgen as cg
    reps = {int(n): np.exp(np.log(mu) + rng.normal(0.0, cv, N_REP))
            for n, mu in zip(GRID, f0)}
    return cg.fit_floor_law(_replicates=reps, n_grid=[int(n) for n in GRID],
                            metric="w2", n_rep=N_REP, seed=seed, drift_boot=drift_boot)


def coverage_cell(task):
    d_known, cv = task
    rng = np.random.default_rng(int(d_known * 100) + int(cv * 1000))
    f0 = 3.0 * GRID ** (-1.0 / d_known)
    ci = ce = cd = 0
    wi, we = [], []
    for t in range(TRIALS):
        law = profile(rng, f0, cv, t)
        t_int, t_ext = 3.0 * 1000.0 ** (-1 / d_known), 3.0 * 40000.0 ** (-1 / d_known)
        a = law.required_n_interval(float(t_int), level=LEVEL, seed=t)
        b = law.required_n_interval(float(t_ext), level=LEVEL, seed=t)
        ci += int(a["n_lo"] <= 1000.0 <= a["n_hi"])
        ce += int(b["n_lo"] <= 40000.0 <= b["n_hi"])
        cd += int(a["d_lo"] <= d_known <= a["d_hi"])
        wi.append(a["n_hi"] / a["n_lo"])
        we.append(b["n_hi"] / b["n_lo"])
    return {"d_known": d_known, "replicate_cv": cv,
            "coverage_n_interior": ci / TRIALS, "coverage_n_extrapolated": ce / TRIALS,
            "coverage_exponent": cd / TRIALS,
            "width_interior_med": float(np.median(wi)),
            "width_extrapolated_med": float(np.median(we))}


def calibration_cell(task):
    d_known, cv = task
    rng = np.random.default_rng(7000 + int(d_known * 100) + int(cv * 1000))
    f0 = 3.0 * GRID ** (-1.0 / d_known)
    ci = {lv: 0 for lv in LEVELS}
    ce = {lv: 0 for lv in LEVELS}
    for t in range(TRIALS):
        law = profile(rng, f0, cv, t)
        t_int, t_ext = 3.0 * 1000.0 ** (-1 / d_known), 3.0 * 40000.0 ** (-1 / d_known)
        for lv in LEVELS:
            a = law.required_n_interval(float(t_int), level=lv, seed=t)
            b = law.required_n_interval(float(t_ext), level=lv, seed=t)
            ci[lv] += int(a["n_lo"] <= 1000.0 <= a["n_hi"])
            ce[lv] += int(b["n_lo"] <= 40000.0 <= b["n_hi"])
    return {"d_known": d_known, "replicate_cv": cv,
            "delivered_interior": {str(lv): ci[lv] / TRIALS for lv in LEVELS},
            "delivered_extrapolated": {str(lv): ce[lv] / TRIALS for lv in LEVELS}}


def misspecified_cell(task):
    median_se, c0 = task
    rng = np.random.default_rng([4242, int(median_se * 1000), c0])
    truth = lambda n: n ** -0.5 + 0.35 * n ** -0.125   # noqa: E731
    cv = median_se * np.sqrt(N_REP) / np.sqrt(np.pi / 2.0)
    out = {"passed": 0, "trials": 0, "cover": {10000: 0, 40000: 0},
           "cover_env": {10000: 0, 40000: 0}, "ratio": {10000: [], 40000: []}}
    for t in range(c0, c0 + 50):
        law = profile(rng, truth(GRID), cv, t, drift_boot=400)
        out["trials"] += 1
        if not law.single_exponent_ok:
            continue
        out["passed"] += 1
        sv = law.severity(drift_boot=200, trials=100, seed=t)
        d50 = sv.get("drift_50", float("nan"))
        for nt in (10000, 40000):
            target = truth(float(nt))
            iv = law.required_n_interval(float(target), level=LEVEL, seed=t, calibrate=True)
            ive = law.required_n_interval(float(target), level=LEVEL, seed=t, calibrate=True,
                                          specification_drift=d50 if np.isfinite(d50) else 3.0)
            out["cover"][nt] += int(iv["n_lo"] <= nt <= iv["n_hi"])
            out["cover_env"][nt] += int(ive["n_lo"] <= nt <= ive["n_hi"])
            out["ratio"][nt].append(float(iv["n_point"] / nt))
    return {"median_se": median_se, **out}


def benchmark_intervals():
    src = art.load("benchmark_floor_laws.json")
    n_rep = int(src["_config"]["n_rep"])
    qual = set(src["summary"]["qualifying"])
    rows = []
    for rec in src["records"]:
        law = law_from_record(rec, n_rep, drift_boot=int(src["_config"]["drift_boot"]))
        top = max(rec["n_grid"])
        row = {"dataset": rec["dataset"], "qualifies": rec["dataset"] in qual,
               "grid_max": top, "targets": {}}
        for f in (2.5, 10.0):
            t = law.floor_at(f * top)
            iv = law.required_n_interval(float(t), level=LEVEL, seed=5)
            row["targets"][f"{f:g}x"] = {"target_floor": float(t), "n_point": iv["n_point"],
                                         "n_lo": iv["n_lo"], "n_hi": iv["n_hi"],
                                         "width_ratio": iv["n_hi"] / max(iv["n_lo"], 1e-9)}
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--real-only", action="store_true")
    a = ap.parse_args(argv)
    if a.real_only:
        out = art.load("interval_coverage.json")
    else:
        out = {"_definition": ("coverage of FloorLaw.required_n_interval on exact power "
                               "laws (implementation check), its level calibration, its "
                               "coverage under a misspecified two-scale floor conditional "
                               "on admissibility, and its width on benchmark cells"),
               "trials": TRIALS, "n_rep": N_REP, "level": LEVEL}
        cells = [(d, cv) for d in (4.0, 5.0, 6.0, 8.0) for cv in (0.03, 0.08, 0.13)]
        out["cells"] = run_tasks(coverage_cell, cells, workers=a.workers)
        cal = run_tasks(calibration_cell, [c for c in cells if c[0] <= 6.0], workers=a.workers)
        agg = {}
        for lv in LEVELS:
            pooled = [0.5 * (c["delivered_interior"][str(lv)]
                             + c["delivered_extrapolated"][str(lv)]) for c in cal]
            agg[str(lv)] = {"min": round(float(np.min(pooled)), 3),
                            "median": round(float(np.median(pooled)), 3),
                            "max": round(float(np.max(pooled)), 3)}
        y = np.maximum.accumulate(np.array([agg[str(lv)]["median"] for lv in LEVELS]))
        inverse = {str(dt): round(float(np.interp(dt, y, np.array(LEVELS))), 4)
                   for dt in (0.80, 0.85, 0.90, 0.95)}
        out["level_calibration"] = {"levels": list(LEVELS), "delivered_by_level": agg,
                                    "inverse_map_requested_to_nominal": inverse, "cells": cal,
                                    "regime": ("d in {4,5,6}, replicate CV in {0.03,0.08,"
                                               "0.13}, 6-point grid [125,4000], n_rep=20, "
                                               "200 trials per cell, targets n=1000 and "
                                               "n=40000")}
        mis = run_tasks(misspecified_cell, [(se, c) for se in (0.01, 0.03, 0.05)
                                            for c in range(0, MIS_TRIALS, 50)],
                        workers=a.workers)
        rows = []
        for se in (0.01, 0.03, 0.05):
            ps = [m for m in mis if m["median_se"] == se]
            tr, pa = sum(p["trials"] for p in ps), sum(p["passed"] for p in ps)
            row = {"median_se": se, "trials": tr, "passed": pa, "pass_rate": pa / tr}
            for nt in (10000, 40000):
                row[f"coverage_{nt}"] = sum(p["cover"][nt] for p in ps) / max(pa, 1)
                row[f"coverage_envelope_{nt}"] = sum(p["cover_env"][nt] for p in ps) / max(pa, 1)
                rr = [x for p in ps for x in p["ratio"][nt]]
                row[f"point_over_truth_median_{nt}"] = float(np.median(rr)) if rr else float("nan")
            rows.append(row)
            print(f"  misspecified SE={se}: pass {row['pass_rate']:.2f} cover "
                  f"{row['coverage_10000']:.2f}/{row['coverage_40000']:.2f} envelope "
                  f"{row['coverage_envelope_10000']:.2f}/{row['coverage_envelope_40000']:.2f}",
                  flush=True)
        out["misspecified"] = {"truth": "n^-1/2 + 0.35 n^-1/8", "trials": MIS_TRIALS,
                               "rows": rows}
    if art.exists("benchmark_floor_laws.json") and "summary" in art.load("benchmark_floor_laws.json"):
        out["real_table_source"] = "benchmark_floor_laws.json"
        out["real_tables"] = benchmark_intervals()
    art.save("interval_coverage.json", out, indent=2)


if __name__ == "__main__":
    main()
