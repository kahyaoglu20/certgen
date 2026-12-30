"""How many rows, how many training runs, and how many comparisons (Sections
5.2, 7.3 and 8.2): the answers of the design rules, from stored measurements.

rows   For every cell of the resolution atlas, the real rows per side that
       resolve a difference of f times the debiased squared distance of the
       independent-columns reference T1, f in FRACTIONS, at two-sided level
       0.05 with power 0.80. By the rule of Proposition 10 the resolution
       ratio rho^2(n) = MDD(n) / delta^2(P, T1) decays as n^{-1/2}, so
       n*(f) = (k / f)^2 with k the geometric mean of rho^2(n) n^{1/2} over
       the sizes of the atlas. `size_spread` is the ratio of the largest to
       the smallest n* that single sizes give. As a check, k from the sizes
       up to 1000 predicts rho^2(4000). Undefined where the debiased distance
       of T1 is not positive at some size.
runs   For every pair of generator classes of the trained-generator study, the
       training runs per procedure that resolve the observed difference at
       n = 4000 when every run is evaluated once,
       R = (z_{0.975} + z_{0.80})^2 (v_train,A + v_train,B + Var) / Delta^2,
       Var the sampling variance of the paired difference; and the same with
       unlimited rows (Var = 0). `runs_t` counts the runs with t quantiles on
       R - 1 degrees of freedom (certgen.required_runs), which the normal ones
       understate when R is small. Both need a fresh reference per run;
       `runs_one_reference` evaluates all runs on one, whose part of Var, the
       share of the reference in the potentials, does not average out (none when
       no number of runs suffices). The observed difference stands for the target
       difference, so the numbers illustrate the rule.
pairs  The factor by which the rows grow when all K (K - 1) / 2 comparisons of
       K generators are made at family-wise level 0.05 by Bonferroni's
       correction with the power 0.80 of a single comparison kept.

Reads results/resolution_atlas.json, results/benchmark_floor_laws.json (for the
qualifying cells) and results/trained_generators.json. Writes
results/rows_needed.json. Seconds.
"""
from __future__ import annotations

import _artifacts as art
import numpy as np
from scipy.stats import norm

import certgen as cg

FRACTIONS = (0.5, 0.25, 0.1)
ALPHA, POWER = 0.05, 0.80
Z_B = float(norm.ppf(POWER))
MULT = float(norm.ppf(1 - ALPHA / 2)) + Z_B
GENERATORS = (4, 10)


def rows_section():
    atlas = art.load("resolution_atlas.json")["cells"]
    tags = []
    for c in atlas:
        if c["table"] not in tags:
            tags.append(c["table"])
    out = []
    for tag in tags:
        cs = sorted((c for c in atlas if c["table"] == tag), key=lambda c: c["n_per_side"])
        n = np.array([c["n_per_side"] for c in cs], float)
        r = np.array([c["rho2"] if c["rho2"] is not None else np.nan for c in cs], float)
        if not (np.isfinite(r).all() and (r > 0).all()):
            out.append({"cell": tag, "defined": False})
            continue
        ks = r * np.sqrt(n)
        k = float(np.exp(np.log(ks).mean()))
        row = {"cell": tag, "defined": True, "k": k,
               "rows": {str(f): float((k / f) ** 2) for f in FRACTIONS},
               "size_spread": float((ks.max() / ks.min()) ** 2)}
        if n.max() == 4000:
            low = float(np.exp(np.log(ks[n <= 1000]).mean()))
            row["check_4000"] = float(r[n == 4000][0] / (low / np.sqrt(4000.0)))
        out.append(row)
    return out


def runs_section():
    t = art.load("trained_generators.json")
    top = str(max(t["protocol"]["n_grid"]))
    out = []
    for tag in t["protocol"]["cells"]:
        for c in t["cells"][tag]["class_comparisons"]:
            b, d = c["by_n"][top], c["delta_debiased_at_top"]
            v_tr, v_s = b["var_training_pair"], b["var_sampling_pair"]
            seeds = [m["gen"] for m in t["cells"][tag]["models"]]
            share = float(np.mean([p["reference_share"] for p in t["cells"][tag]["pairs"]
                                   if p["n"] == int(top)
                                   and {seeds[p["a"]], seeds[p["b"]]} == set(c["classes"])]))
            one = cg.required_runs(d, v_tr + (1 - share) * v_s, ALPHA, POWER,
                                   reference_variance=share * v_s)
            out.append({"cell": tag, "classes": c["classes"], "delta": d,
                        "resolved_by_single_runs": b["resolvable_single_run"],
                        "runs": float(MULT ** 2 * (v_tr + v_s) / d ** 2),
                        "runs_unlimited_rows": float(MULT ** 2 * v_tr / d ** 2),
                        # with t quantiles on R - 1 degrees of freedom, the R
                        # paired differences being what the variance is
                        # estimated from; and with one reference for all runs
                        "runs_t": cg.required_runs(d, v_tr + v_s, ALPHA, POWER),
                        "runs_t_unlimited_rows": cg.required_runs(d, v_tr, ALPHA, POWER)
                        if v_tr > 0 else 2,
                        "reference_share": share, "runs_one_reference": one
                        if np.isfinite(one) else None})
    return out


def pairs_section():
    out = []
    for K in GENERATORS:
        m = K * (K - 1) // 2
        z = float(norm.ppf(1 - ALPHA / (2 * m)))
        out.append({"generators": K, "comparisons": m,
                    "rows_factor": ((z + Z_B) / MULT) ** 2})
    return out


def main():
    res = {"_definition": "rows, training runs and multiplicity by the design rules, from "
                          "the stored measurements of the atlas and of the trained generators",
           "protocol": {"fractions": FRACTIONS, "alpha": ALPHA, "power": POWER},
           "rows": rows_section(), "runs": runs_section(), "pairs": pairs_section()}
    art.save("rows_needed.json", res)
    for r in res["rows"]:
        if r["defined"]:
            print(f"{r['cell']:22s}", {f: round(v) for f, v in r["rows"].items()},
                  f"spread {r['size_spread']:.1f} check {r.get('check_4000', float('nan')):.2f}")
        else:
            print(f"{r['cell']:22s} undefined")
    for r in res["runs"]:
        print(r["cell"], r["classes"], r["resolved_by_single_runs"], f"{r['runs']:.1f}",
              f"{r['runs_unlimited_rows']:.1f}")
    print(res["pairs"])


if __name__ == "__main__":
    main()
