"""What the sampler of the diffusion models contributes to their fit (Section 8.2, B.8).

Both studies of trained generators sample the diffusion models with 100
respaced ancestral steps, each with the variance of the forward posterior, the
smaller of the two choices of Ho et al. (2020). That variance is optimal for
data concentrated in one point and too small for all other data, so a respaced
sampler loses spread that the network has learned. Two parts:

  exact     one Gaussian direction of variance s^2 with the exact noise
            predictor: the variance of the output over s^2, by the recursion of
            the steps, for both variances and for 100 and 1000 steps. No network
            and no sampling is involved, so the loss is that of the sampler;
  trained   the fifteen diffusion models of trained_generators.py, sampled as
            in the study ("posterior", 100 steps), with the variance of the
            forward step ("forward", 100 steps), and with all 1000 steps of the
            schedule ("posterior", 1000 steps): the scale ratio from 20000 rows,
            and at n = 4000 the debiased distance on the first ten references
            of the study, with the floor of the sampler from five pairs.

Every variant uses the random streams of the study (trained_generators.py), so
that the differences between variants are paired, and the study's own setting
must reproduce the stored distances (`max_rel_diff_to_study`). The other
classes enter with their stored distances on the same references.

    python experiments/sampler_variance.py [--workers K]

Reads results/trained_generators.json, results/trained_generators_raw.json and
the stored models. Writes results/sampler_variance.json (about 9 CPU hours).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import trained_generators as TG
import _artifacts as art
import _benchmarks as B
import _generators as G
from _parallel import run_tasks

N, REFS, PAIRS = 4000, 10, 5
VARIANTS = {"study": ("posterior", 100), "forward": ("forward", 100),
            "all_steps": ("posterior", 1000)}
S2 = (3.0, 1.0, 0.5, 0.2, 0.05)
DDPM_MODELS = [j for j, (g, _) in enumerate(TG.MODELS) if g == "ddpm"]


def exact_ratio(s2, variance, steps):
    """Variance of the sampler's output over s2 for data N(0, s2) and the exact
    noise predictor eps(x) = sqrt(1 - abar) x / (abar s2 + 1 - abar)."""
    abar = G._schedule()
    S = np.unique(np.round(np.linspace(0, G.DDPM["T"] - 1, steps)).astype(int))
    ab = abar[S]
    prev = np.concatenate([[1.0], ab[:-1]])
    beta = 1.0 - ab / prev
    v = 1.0
    for i in range(len(S) - 1, -1, -1):
        gain = np.sqrt(1.0 - ab[i]) / (ab[i] * s2 + 1.0 - ab[i])
        c = (1.0 - beta[i] / np.sqrt(1.0 - ab[i]) * gain) / np.sqrt(1.0 - beta[i])
        step = beta[i] if variance == "forward" else beta[i] * (1.0 - prev[i]) / (1.0 - ab[i])
        v = c * c * v + (step if i else 0.0)
    return float(v / s2)


def draw(tag, j, variant, n, rng):
    m = TG.models(tag)[j]
    variance, steps = VARIANTS[variant]
    return G.inverse_scores(G._sample_ddpm(m, n, rng, variance, steps), m["sorted_cols"])


def task(t):
    kind, tag, j, variant, k = t
    import certgen as cg
    if kind == "scale":
        Y = draw(tag, j, variant, TG.SCALE_ROWS, np.random.default_rng([1822, TG.crc(tag), j]))
        value = cg.total_variance(Y)
    elif kind == "pair":
        rng = np.random.default_rng([1819, TG.crc(tag), j, N, k])
        value = cg.w2_squared(draw(tag, j, variant, N, rng), draw(tag, j, variant, N, rng))
    else:
        P = B.pool(tag)
        rng = np.random.default_rng([1820, TG.crc(tag), N, k])
        X = P[rng.choice(len(P), N, replace=False)]
        Y = draw(tag, j, variant, N, np.random.default_rng([1821, TG.crc(tag), N, k, j]))
        value = cg.w2_squared(X, Y)
    return {"kind": kind, "tag": tag, "model": j, "variant": variant, "k": k,
            "value": float(value)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    import certgen as cg
    study, raw = art.load(TG.OUT), art.load(TG.RAW)
    cells = raw["cells"]
    new = [v for v in VARIANTS if v != "study"]
    tasks = [(kind, t, j, v, k) for v in reversed(new) for t in cells for j in DDPM_MODELS
             for kind, reps in (("scale", 1), ("pair", PAIRS), ("ref", REFS))
             for k in range(reps)]
    # the study's own setting, on one reference and one pair of every model
    tasks += [(kind, t, j, "study", 0) for t in cells for j in DDPM_MODELS
              for kind in ("scale", "pair", "ref")]
    val = {(r["kind"], r["tag"], r["model"], r["variant"], r["k"]): r["value"]
           for r in run_tasks(task, tasks, workers=a.workers, label="sampler",
                              progress_every=30)}
    reps = {(r["tag"], r["rep"]): r["d2"] for r in raw["reps"] if r["n"] == N}
    pairs = {(r["tag"], r["model"]): r["d2"] for r in raw["self"] if r["n"] == N}
    tau2 = {(r["tag"], r["model"]): r["tau2"] for r in raw["scale"]}
    phi2 = {r["tag"]: r["phi2"] for r in raw["design"] if r["kind"] == "floor" and r["n"] == N}
    off = [abs(val["ref", t, j, "study", 0] / reps[t, 0][j] - 1) for t in cells for j in DDPM_MODELS]
    off += [abs(val["pair", t, j, "study", 0] / pairs[t, j][0] - 1) for t in cells for j in DDPM_MODELS]
    off += [abs(val["scale", t, j, "study", 0] / tau2[t, j] - 1) for t in cells for j in DDPM_MODELS]
    out = {"_definition": ("diffusion models of trained_generators.json sampled with other "
                           "reverse variances and numbers of steps; and the exact variance "
                           "ratio of the sampler for a Gaussian direction"),
           "n": N, "references": REFS, "floor_pairs": PAIRS, "scale_rows": TG.SCALE_ROWS,
           "variants": {v: {"variance": x[0], "steps": x[1]} for v, x in VARIANTS.items()},
           "max_rel_diff_to_study": float(max(off)),
           "exact": [{"s2": s2, **{v: exact_ratio(s2, *VARIANTS[v]) for v in VARIANTS},
                      "forward_all_steps": exact_ratio(s2, "forward", 1000)} for s2 in S2],
           "cells": {}}
    for t in cells:
        tp = cg.total_variance(B.pool(t))
        deb, cell = {}, {"classes": {}, "variants": {}, "against": []}

        def debiased(D, floor2):
            return np.asarray(D) - np.sqrt(phi2[t] * floor2)
        for g in G.GENERATORS:                      # stored distances, same references
            idx = [j for j, (gg, _) in enumerate(TG.MODELS) if gg == g]
            deb[g] = np.array([[debiased(reps[t, k][j], np.mean(pairs[t, j])) for j in idx]
                               for k in range(REFS)])
            if g != "ddpm":
                cell["classes"][g] = float(deb[g].mean())
        for v in VARIANTS:
            if v == "study":
                sc = [tau2[t, j] / tp for j in DDPM_MODELS]
                fl = [np.mean(pairs[t, j][:PAIRS]) for j in DDPM_MODELS]
                D = [[reps[t, k][j] for j in DDPM_MODELS] for k in range(REFS)]
            else:
                sc = [val["scale", t, j, v, 0] / tp for j in DDPM_MODELS]
                fl = [np.mean([val["pair", t, j, v, k] for k in range(PAIRS)]) for j in DDPM_MODELS]
                D = [[val["ref", t, j, v, k] for j in DDPM_MODELS] for k in range(REFS)]
            deb[v] = debiased(D, np.array(fl))
            diff = (deb[v] - deb["study"]).mean(1)
            cell["variants"][v] = {
                "scale_ratio": float(np.mean(sc)), "scale_ratio_by_seed": [float(x) for x in sc],
                "relative_floor": float(np.mean(fl) / phi2[t]), "d2": float(np.mean(D)),
                "debiased": float(deb[v].mean()),
                "debiased_by_seed": [float(x) for x in deb[v].mean(0)],
                "change": float(diff.mean()),
                "change_se": float(diff.std(ddof=1) / np.sqrt(REFS))}
        for r in study["cells"][t]["class_comparisons"]:
            if "ddpm" in r["classes"]:
                o = [g for g in r["classes"] if g != "ddpm"][0]
                q = r["by_n"][str(N)]
                gap = {v: float(deb[v].mean() - deb[o].mean()) for v in VARIANTS}
                cell["against"].append({
                    "other": o, "mdd_single_run": q["mdd_single_run"],
                    "resolvable_in_study": q["resolvable_single_run"], "difference": gap,
                    "resolvable": {v: bool(abs(gap[v]) >= q["mdd_single_run"]) for v in VARIANTS},
                    "same_sign": bool(len({gap[v] > 0 for v in VARIANTS}) == 1)})
        out["cells"][t] = cell
        for v, x in cell["variants"].items():
            print(f"  {t:<18} {v:<10} scale {x['scale_ratio']:.3f} floor {x['relative_floor']:.3f} "
                  f"debiased {x['debiased']:+.3f} change {x['change']:+.3f} ({x['change_se']:.3f})")
        for x in cell["against"]:
            print("     against", x["other"], {v: round(d, 3) for v, d in x["difference"].items()},
                  "MDD", round(x["mdd_single_run"], 3), x["resolvable"], flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    print("largest relative difference to the stored study:", out["max_rel_diff_to_study"])
    art.save("sampler_variance.json", out)


if __name__ == "__main__":
    main()
