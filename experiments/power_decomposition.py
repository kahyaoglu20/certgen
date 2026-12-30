"""Where the power near the threshold is lost, and what the corrections leave
(Sections 5.1, 5.2 and 8.3, Appendix B.9).

No distance is recomputed: everything is read from the stored replicates of the
two studies of trained generators. The sixteen cells are taken at the sizes
500, 1000 and 2000, as in Table 7.

near   The half-evaluations of Table 7 whose mean difference on one half of the
       replicates lies in [0.8, 1.25) MDD(n). For each, with s(n) the spread
       predicted from the pilot, sd the observed standard deviation of its
       pair, se the per-study standard error (root mean square over the replicates)
       and m the mean difference on the first half, the power is computed under
       a normal law
         predicted    with the spread s(n) and the standard error s(n);
         pair spread  with sd in both places: the error of the spread of this
                      very pair;
         per study    with the spread sd and the standard error se: what the
                      test does when its standard error is not the spread;
       and compared with the rejection rate on the other half. What remains
       between the last two is the normal law and the mean of the other half.
       The ratio sd / s(n) is given for these pairs beside the median over the
       cell.
correction  The delta-method standard error of the estimated correction of a
       paired difference (certgen.paired_correction_se) over the per-study
       standard error, for all pairs and sizes; and the level on identical
       copies and the power near the threshold when it is added in quadrature.
gap    The projected gap W2^2 - theta_n of every model at the largest size N of
       its study (4000 or 2000) from the sizes N/4 and N, as
       certgen.CorrectedProfile.projected_gap; for every pair the difference of
       the two gaps in units of MDD(N); and, of the pairs declared
       resolvable at N, how many differ by more than that difference, so that
       the sign of the comparison would survive it.
steps  Whether the assumption behind the projection holds. On the three cells
       with four sizes the squared distance is projected twice, from (500, 2000)
       and from (1000, 4000). With a constant ratio of bias to correction the two
       agree. Reported: by how much the second exceeds the first, per class, and
       by how much the projected difference of a pair changes, in units of
       MDD(4000).
pilot  The rows that a study needs when it is sized for the pair with the
       largest spread of the pilot on the trained models instead of the median
       pair: the squared ratio of the two spreads, per cell.

    python experiments/power_decomposition.py

Writes results/power_decomposition.json (seconds).
"""
from __future__ import annotations

import itertools

import _artifacts as art
import numpy as np
from scipy.stats import norm

import certgen as cg

GENERATORS, SEEDS = ("copula", "gmm", "vae", "ddpm"), 5
MODELS = [(g, s) for g in GENERATORS for s in range(SEEDS)]
PAIRS = np.array(list(itertools.combinations(range(len(MODELS)), 2)))
IDENT = np.array([MODELS[a][0] == MODELS[b][0] == "copula" for a, b in PAIRS])
SIZES, N0, NEAR, MIN_HALVES = (500, 1000, 2000), 500, (0.8, 1.25), 20
Z = float(norm.ppf(0.975))
MULT = Z + float(norm.ppf(0.80))


def load_cell(raw, tag, n):
    reps = sorted((r for r in raw["reps"] if r["tag"] == tag and r["n"] == n),
                  key=lambda r: r["rep"])
    d2, vv, vu = (np.array([r[k] for r in reps]) for k in ("d2", "var_v", "var_udiff"))
    des = {(r["kind"], r["n"]): r for r in raw["design"] if r["tag"] == tag}
    selfs = {r["model"]: np.array(r["d2"]) for r in raw["self"]
             if r["tag"] == tag and r["n"] == n}
    # the copula's copies are one model, whose self-pairs are pooled
    q = [np.concatenate([selfs[k] for k in range(SEEDS)]) if j < SEEDS else selfs[j]
         for j in range(len(MODELS))]
    a, b = PAIRS.T
    phi_p, se_p = des[("floor", n)]["phi2"], des[("floor", n)]["se_phi2"]
    phi_q = np.array([x.mean() for x in q])
    se_q = np.array([x.std(ddof=1) / np.sqrt(x.size) for x in q])
    corr = np.sqrt(phi_p * phi_q)
    return {"d2": d2.mean(0), "corr": corr,
            "e": d2[:, a] - d2[:, b] - (corr[a] - corr[b]),
            "se": np.sqrt((vu + vv[:, a] + vv[:, b]) / n),
            "se_corr": np.array([cg.paired_correction_se(phi_p, se_p, phi_q[i], se_q[i],
                                                         phi_q[j], se_q[j]) for i, j in PAIRS]),
            "s_pred": des[("T1-T1", N0)]["sd_pair"] * np.sqrt(N0 / n)}


def power(m, sd, se):
    return norm.cdf((m - Z * se) / sd) + norm.cdf((-m - Z * se) / sd)


def analyse(raw, tag, top):
    near, ratio, ident, spread = [], [], np.zeros(3), []
    for n in SIZES:
        c = load_cell(raw, tag, n)
        e, se, s = c["e"], c["se"], c["s_pred"]
        rej = np.abs(e) > Z * se
        rej_c = np.abs(e) > Z * np.sqrt(se ** 2 + c["se_corr"] ** 2)
        ident += [rej[:, IDENT].sum(), rej_c[:, IDENT].sum(), rej[:, IDENT].size]
        sd, rms = e.std(0, ddof=1), np.sqrt((se ** 2).mean(0))
        ratio += (c["se_corr"] / rms)[~IDENT].tolist()
        spread += (sd / s)[~IDENT].tolist()
        for h in (0, 1):
            fit = np.arange(len(e)) % 2 == h
            m = np.abs(e[fit].mean(0))
            for k in np.flatnonzero(~IDENT & (m / (MULT * s) >= NEAR[0]) & (m / (MULT * s) < NEAR[1])):
                near.append((sd[k] / s, rms[k] / sd[k], power(m[k], s, s), power(m[k], sd[k], sd[k]),
                             power(m[k], sd[k], rms[k]), rej[~fit, k].mean(), rej_c[~fit, k].mean()))
    out = {"cell": tag, "spread_cell_median": float(np.median(spread)),
           "near_half_evaluations": len(near), "correction": {
               "se_over_per_study_median": float(np.median(ratio)),
               "se_over_per_study_q90": float(np.quantile(ratio, 0.9)),
               "se_over_per_study_max": float(np.max(ratio)),
               "level_identical": float(ident[0] / ident[2]),
               "level_identical_with_correction": float(ident[1] / ident[2])}}
    if len(near) >= MIN_HALVES:
        x = np.array(near)
        out["near"] = {"spread_median": float(np.median(x[:, 0])),
                       "spread_q10": float(np.quantile(x[:, 0], 0.1)),
                       "spread_q90": float(np.quantile(x[:, 0], 0.9)),
                       "se_over_sd_median": float(np.median(x[:, 1])),
                       "power_predicted": float(x[:, 2].mean()),
                       "power_pair_spread": float(x[:, 3].mean()),
                       "power_per_study": float(x[:, 4].mean()),
                       "power_observed": float(x[:, 5].mean()),
                       "power_observed_with_correction": float(x[:, 6].mean())}
    # the projected gap at the largest size
    lo, hi = load_cell(raw, tag, top // 4), load_cell(raw, tag, top)
    theta = hi["d2"] - hi["corr"]
    fell = lo["corr"] > hi["corr"]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.where(fell, (theta - lo["d2"] + lo["corr"]) * hi["corr"] / (lo["corr"] - hi["corr"]),
                       np.nan)
    a, b = PAIRS[~IDENT].T
    d, g, mdd = theta[a] - theta[b], gap[a] - gap[b], MULT * hi["s_pred"]
    ok = np.isfinite(g)
    dec = (np.abs(d) >= mdd) & ok
    out["gap"] = {"n": top, "models_with_falling_correction": int(fell.sum()),
                  "gap_over_theta_median": float(np.nanmedian(gap / theta)),
                  "pair_gap_over_mdd_median": float(np.median(np.abs(g[ok])) / mdd) if ok.any() else None,
                  "pair_gap_over_mdd_max": float(np.abs(g[ok]).max() / mdd) if ok.any() else None,
                  "declared": int(dec.sum()), "declared_exceeding_gap": int(
                      (dec & (np.abs(d) > np.abs(g))).sum())}
    if top == 4000:
        proj = []
        for m, n in ((500, 2000), (1000, 4000)):
            p, q = load_cell(raw, tag, m), load_cell(raw, tag, n)
            th = q["d2"] - q["corr"]
            proj.append(th + (th - p["d2"] + p["corr"]) * q["corr"] / (p["corr"] - q["corr"]))
        rise = proj[1] - proj[0]
        out["steps"] = {"rise_over_mdd_by_class": {
            g: float(np.mean([rise[j] for j, (x, _) in enumerate(MODELS) if x == g]) / mdd)
            for g in GENERATORS},
            "pair_change_over_mdd_median": float(np.median(np.abs(rise[a] - rise[b])) / mdd),
            "pair_change_over_mdd_max": float(np.abs(rise[a] - rise[b]).max() / mdd),
            "projected": {g: [float(np.mean([v[j] for j, (x, _) in enumerate(MODELS) if x == g]))
                              for v in proj] for g in GENERATORS}}
    reps = sorted((r for r in raw["reps"] if r["tag"] == tag and r["n"] == N0),
                  key=lambda r: r["rep"])[:10]
    vv, vu = (np.mean([r[k] for r in reps], axis=0) for k in ("var_v", "var_udiff"))
    w = (vu + vv[PAIRS[:, 0]] + vv[PAIRS[:, 1]])[~IDENT]
    out["pilot"] = {"rows_largest_over_median": float(w.max() / np.median(w))}
    return out


def main():
    old, new = art.load("trained_generators_raw.json"), art.load("trained_generators_more_raw.json")
    more = [r["cell"] for r in art.load("trained_generators_more.json")["outcomes"]
            if r["group"] != "original"]
    cells = [analyse(old, t, 4000) for t in old["cells"]] + [analyse(new, t, 2000) for t in more]
    for c in cells:
        n, k, g = c.get("near"), c["correction"], c["gap"]
        if n:
            print(f"{c['cell']:22s} spread {c['spread_cell_median']:.2f}, near {n['spread_median']:.2f}; "
                  f"se/sd {n['se_over_sd_median']:.2f}; power {n['power_predicted']:.2f} -> "
                  f"{n['power_pair_spread']:.2f} -> {n['power_per_study']:.2f}, observed "
                  f"{n['power_observed']:.2f} ({n['power_observed_with_correction']:.2f})")
        print(f"{c['cell']:22s} correction {k['se_over_per_study_median']:.2f} (max "
              f"{k['se_over_per_study_max']:.2f}); gap / MDD {g['pair_gap_over_mdd_median']:.2f} (max "
              f"{g['pair_gap_over_mdd_max']:.2f}); {g['declared_exceeding_gap']} of {g['declared']}; "
              f"falling {g['models_with_falling_correction']}; rows for the largest spread "
              f"{c['pilot']['rows_largest_over_median']:.1f} times")
        if "steps" in c:
            print(" " * 22, c["steps"])
    art.save("power_decomposition.json", {
        "_definition": ("the power of the comparisons near the minimum detectable difference, "
                        "decomposed; the error of the estimated correction; and the projected gap "
                        "between the target of a comparison and the difference of the squared "
                        "distances, on the cells of the two studies of trained generators"),
        "sizes": list(SIZES), "near": list(NEAR), "min_half_evaluations": MIN_HALVES,
        "cells": cells})


if __name__ == "__main__":
    main()
