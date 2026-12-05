"""The finite-sample upper confidence bound of Proposition 9 (iii) against the
asymptotic one of Proposition 9 (i), on the trained generators of Section 8
(Appendix B.14; release 5.1.0).

For laws on a set of diameter R, (D^2 + R^2 (log(1/alpha)/n)^{1/2})^{1/2} is
an upper confidence bound for W2(P, Q) with coverage at least 1 - alpha for
every n; the asymptotic bound is (D^2 + z_{1-alpha} sd)^{1/2}. The trained
generators return values observed in their training split, and every
reference is a row of the analysis pool, so both laws live in the box spanned
by the pool and the training rows; R is the diameter of that box in the
coordinates of the cell (the squared diameter is the sum of the squared
column ranges). For each cell and each of the 20 models at n = 4000, from
the stored mean and spread of D^2 over the 40 replicates
(results/trained_generators.json; no distance is recomputed), this reports
the two margins, the two bounds, and the size at which the finite-sample
margin would fall to the asymptotic margin at n = 4000.

    python experiments/bounded_bound.py

Writes results/bounded_bound.json (seconds).
"""
from __future__ import annotations

import numpy as np

import _artifacts as art
import _benchmarks as B

N, ALPHA = 4000, 0.05


def box_diameter(tag):
    """Diameter of the box spanned by the pool and the training rows."""
    import trained_generators as T
    Z = np.vstack([B.pool(tag), T.training_rows(tag)])
    ranges = Z.max(0) - Z.min(0)
    return float(np.sqrt((ranges ** 2).sum())), int(Z.shape[1]), ranges


def main():
    import certgen as cg
    from scipy.stats import norm
    tg = art.load("trained_generators.json")
    z = float(norm.ppf(1 - ALPHA))
    out = {}
    for tag, cell in tg["cells"].items():
        R, d, ranges = box_diameter(tag)
        m_bnd = cg.bounded_margin(N, R, ALPHA)
        rows = []
        for mod in cell["models"]:
            r = mod["by_n"][str(N)]
            d2, sd = float(r["d2_mean"]), float(r["d2_sd"])
            m_asy = z * sd
            ub_asy = cg.plugin_upper_bound(d2, sd, ALPHA)
            ub_bnd = cg.bounded_upper_bound(d2, N, R, ALPHA)
            rows.append({"gen": mod["gen"], "seed": mod["seed"], "d2": d2, "sd": sd,
                         "margin_asymptotic": m_asy, "margin_bounded": m_bnd,
                         "margin_ratio": m_bnd / m_asy,
                         "ucb_asymptotic": ub_asy, "ucb_bounded": ub_bnd,
                         "ucb_ratio": ub_bnd / ub_asy,
                         "n_equal_margin": float(N * (m_bnd / m_asy) ** 2)})
        mr = np.array([x["margin_ratio"] for x in rows])
        ur = np.array([x["ucb_ratio"] for x in rows])
        ne = np.array([x["n_equal_margin"] for x in rows])
        out[tag] = {"columns": d, "diameter": R, "diameter_sq": R ** 2,
                    "column_range_max": float(ranges.max()),
                    "margin_bounded": m_bnd, "models": rows,
                    "summary": {"margin_ratio_median": float(np.median(mr)),
                                "margin_ratio_range": [float(mr.min()), float(mr.max())],
                                "ucb_ratio_median": float(np.median(ur)),
                                "ucb_ratio_range": [float(ur.min()), float(ur.max())],
                                "n_equal_margin_median": float(np.median(ne))}}
        s = out[tag]["summary"]
        print(f"  {tag:<18} d={d:2d} R^2={R ** 2:10.1f} bounded margin {m_bnd:9.3f}; "
              f"margin ratio median {s['margin_ratio_median']:8.1f}; bound ratio median "
              f"{s['ucb_ratio_median']:.2f} [{s['ucb_ratio_range'][0]:.2f}, "
              f"{s['ucb_ratio_range'][1]:.2f}]; equal margins at n = "
              f"{s['n_equal_margin_median']:.3g}", flush=True)
    art.save("bounded_bound.json", {
        "_definition": ("the finite-sample upper confidence bound for laws on a bounded set "
                        "(Proposition 9 (iii)) against the asymptotic one (Proposition 9 (i)) "
                        "on the trained generators at n = 4000, from the stored D^2"),
        "n": N, "alpha": ALPHA, "z": z, "cells": out}, indent=2)


if __name__ == "__main__":
    main()
