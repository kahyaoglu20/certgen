"""Sensitivity of the benchmark floor laws to their weights and to the level
statistic (Section 3.7, Appendix B.9; release 5.1.0).

Definition 2 fits log f(n) on log n by weighted least squares with weights
f(n)^2 / s(n)^2, where f(n) is the median and s(n) the standard deviation of
the re-split distances at n. Given the pool the re-splits are independent, so
these weights are inverse Monte Carlo variances given the pool; near n = N/2
the re-splits share most rows and s(n) is reduced by the finite-pool factor,
which raises the weight of the largest sizes. This analysis refits every cell
of the benchmark study from its stored profile (results/benchmark_floor_laws
.json; no distance is recomputed) and reports how far the exponent and the
qualification of a cell move under three changes:

  equal      equal weights on the six sizes (ordinary least squares);
  no top     the published weights without the largest size N/2;
  mean       the mean of the re-split distances instead of their median,
             with the bootstrap standard error of the log-mean.

The published fit is first reproduced from the stored profile, which checks
that the refits differ only in the change made. A cell qualifies when its
floor decreases, the quadratic test does not reject at 5% and it is not
tail-dominated (Section 7.1). Also reported: the ratio of the median to the
mean of the replicates at every size.

    python experiments/floor_law_sensitivity.py

Writes results/floor_law_sensitivity.json (seconds).
"""
from __future__ import annotations

import numpy as np

import _artifacts as art

SEED, DRIFT_BOOT, N_REP = 0, 2000, 20


def refit(n_grid, floors, stds, se_log, n_obs):
    import certgen as cg
    L = cg.floor_law_from_profile(np.asarray(n_grid, float), np.asarray(floors, float),
                                  np.asarray(stds, float), se_log=np.asarray(se_log, float),
                                  n_rep=N_REP, metric="w2", seed=SEED,
                                  drift_boot=DRIFT_BOOT, spec_test="quadratic",
                                  n_obs=n_obs)
    dec = bool(np.all(np.diff(np.asarray(floors, float)) < 0))
    return {"d_eff": float(L.d_eff), "quad_p": float(L.quad_p_value), "decreasing": dec,
            "admissible": bool(dec and np.isfinite(L.quad_p_value) and L.quad_p_value >= 0.05)}


def boot_se_log_mean(v, rng):
    idx = rng.integers(0, len(v), size=(2000, len(v)))
    return max(float(np.std(np.log(v[idx].mean(1)), ddof=1)), 1e-12)


def main():
    import json
    recs = json.load(open(art.path("benchmark_floor_laws.json")))["records"]
    rng = np.random.default_rng(2026)
    cells, ratios = [], []
    for r in recs:
        g = np.asarray(r["n_grid"], float)
        f, s, se = (np.asarray(r[k], float) for k in ("floors", "floor_stds", "floor_se_log"))
        reps = [np.asarray(r["replicates"][str(int(n))], float) for n in g]
        ratios += [float(np.median(v) / v.mean()) for v in reps]
        base = refit(g, f, s, se, r["n"])
        assert abs(base["d_eff"] - r["d_eff"]) <= 1e-9 * max(1.0, abs(r["d_eff"])) or \
            (np.isinf(base["d_eff"]) and np.isinf(r["d_eff"])), r["dataset"]
        assert (np.isnan(base["quad_p"]) and np.isnan(r["quad_p"])) or \
            abs(base["quad_p"] - r["quad_p"]) < 1e-12, r["dataset"]
        means = np.array([v.mean() for v in reps])
        variants = {
            "published": base,
            "equal": refit(g, f, f, se, r["n"]),                       # w = (f / f)^2 = 1
            "no top": refit(g[:-1], f[:-1], s[:-1], se[:-1], r["n"]),
            "mean": refit(g, means, s, [boot_se_log_mean(v, rng) for v in reps], r["n"]),
        }
        for v in variants.values():
            v["qualifies"] = bool(v["admissible"] and not r["tail_dominated"])
        cells.append({"cell": r["dataset"], "tail_dominated": r["tail_dominated"],
                      "qualifies_published": r["qualifies"], "variants": variants})

    def log_change(name, only_qualifying=True):
        out = []
        for c in cells:
            if only_qualifying and not c["qualifies_published"]:
                continue
            a, b = c["variants"]["published"]["d_eff"], c["variants"][name]["d_eff"]
            if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0:
                out.append(abs(np.log(b / a)))
        return out

    summary = {}
    for name in ("equal", "no top", "mean"):
        ch = log_change(name)
        flips = [c["cell"] for c in cells
                 if c["variants"][name]["qualifies"] != c["qualifies_published"]]
        summary[name] = {
            "qualifying_cells": len(ch),
            "median_abs_rel_change": float(np.expm1(np.median(ch))),
            "max_abs_rel_change": float(np.expm1(np.max(ch))),
            "qualification_changes": flips,
            "qualifying_after": int(sum(c["variants"][name]["qualifies"] for c in cells))}
        print(f"  {name:<7} median |change| {summary[name]['median_abs_rel_change']:.3f}, "
              f"max {summary[name]['max_abs_rel_change']:.3f}; qualification changes: "
              f"{flips}", flush=True)
    summary["median_over_mean"] = {"min": float(min(ratios)), "max": float(max(ratios))}
    print(f"  median / mean of the replicates: {min(ratios):.3f} to {max(ratios):.3f}")
    art.save("floor_law_sensitivity.json", {
        "_definition": ("refits of the benchmark floor laws from their stored profiles with "
                        "equal weights, without the largest size, and with the mean instead "
                        "of the median of the re-split distances"),
        "seed": SEED, "drift_boot": DRIFT_BOOT, "cells": cells, "summary": summary},
        indent=2)


if __name__ == "__main__":
    main()
