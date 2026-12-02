"""The scalar-affine identity and the exact moments it implies (Section 3.3, Appendix B.1).

For three laws in d = 6 (a correlated Gaussian, the Gaussian copula of
certgen.data, and independent Student-t(5) marginals) and n in {100, 400,
1600}, 600 independent pairs (X, Y) of samples of the law and 600 further
pairs for the same-law floor are drawn. For every pair the statistics of the
scalar-affine identity are stored, so that D^2(X, m + v + lam (Y - m)) is
obtained exactly for every (v, lam) without another transport problem.

  identity   on 20 pairs, the transport problem is also solved directly for
             several (v, lam, centre): identical assignments and the largest
             discrepancy with the identity;
  bias       E D^2 - W2^2 against lam phi2(n) for lam in {0.5, 0.8, 0.9, 1,
             1.2} (W2^2 = |v|^2 + (1 - lam)^2 tau^2 with the law's own mean and
             tau^2 from 400000 draws);
  variance   Var D_v^2 for translations against Var D0^2 + 8 v' Sigma v / n,
             and the correlation of D0^2 with the cross term;
  optimum    the dilation factor with the smallest mean D^2 against
             lam* = 1 - phi2 / (2 tau^2);
  debiasing  the error of the arithmetic and geometric corrections against
             -(1 - lam)^2 phi2 / 2 and 0.

    python experiments/affine_moments.py [--workers K]

Writes results/affine_moments.json (about 10 CPU minutes).
"""
from __future__ import annotations

import argparse
import functools
import time

import numpy as np

import _artifacts as art
from _parallel import run_tasks

D = 6
N_GRID = (100, 400, 1600)
PAIRS = 600
LAWS = ("corr_gaussian", "copula", "t5")
LAMS = (0.5, 0.8, 0.9, 1.0, 1.2)


def draw(law, m, rng):
    import certgen as cg
    if law == "corr_gaussian":
        C = 0.6 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))
        return rng.normal(size=(m, D)) @ np.linalg.cholesky(C).T
    if law == "copula":
        return cg.data.gaussian_copula(m, D, seed=int(rng.integers(0, 2 ** 31 - 1)))
    if law == "t5":
        return rng.standard_t(5, size=(m, D))
    raise ValueError(law)


@functools.lru_cache(maxsize=None)
def law_constants(law):
    rng = np.random.default_rng([5, LAWS.index(law)])
    Z = draw(law, 400000, rng)
    return Z.mean(0), np.cov(Z, rowvar=False)


def pairs(task):
    law, n, c0, c1 = task
    import certgen as cg
    m, _ = law_constants(law)
    out = []
    for k in range(c0, c1):
        rng = np.random.default_rng([11, LAWS.index(law), n, k])
        X, Y, X2, Y2 = (draw(law, n, rng) for _ in range(4))
        s = cg.affine_statistics(X, Y, m)
        s["self"] = cg.w2_squared(X2, Y2)
        out.append({"d2": s["d2"], "A": s["A"], "B": s["B"],
                    "xbar": s["xbar"].tolist(), "ybar": s["ybar"].tolist(),
                    "self": s["self"]})
    return out


def identity_check(law):
    """Direct solves against the identity on 20 pairs of n = 200."""
    import certgen as cg
    from certgen.discrepancy import w2_assignment
    m, _ = law_constants(law)
    worst, same = 0.0, True
    rng = np.random.default_rng([3, LAWS.index(law)])
    for _ in range(20):
        X, Y = draw(law, 200, rng), draw(law, 200, rng)
        _, base = w2_assignment(X, Y)
        for lam in (0.3, 0.9, 1.7):
            for c in (m, np.zeros(D), rng.normal(size=D)):
                v = rng.normal(size=D) * 0.5
                d1, cols = w2_assignment(X, c + v + lam * (Y - c))
                same &= bool(np.array_equal(base, cols))
                pred = cg.affine_d2(cg.affine_statistics(X, Y, c), v, lam)[0]
                worst = max(worst, abs(d1 - pred) / max(d1, 1e-12))
    return {"law": law, "assignments_identical": bool(same),
            "max_rel_error": float(worst)}


def analyse(law, n, recs, m, S):
    d2 = np.array([r["d2"] for r in recs])
    A = np.array([r["A"] for r in recs])
    Bv = np.array([r["B"] for r in recs])
    xb = np.array([r["xbar"] for r in recs])
    yb = np.array([r["ybar"] for r in recs])
    selfd = np.array([r["self"] for r in recs])
    tau2 = float(np.trace(S))
    phi2 = float(0.5 * (d2.mean() + selfd.mean()))
    lam_max_vec = np.linalg.eigh(S)[1][:, -1]
    rows = []
    for lam in LAMS:
        for vn in (0.0, 0.3):
            v = vn * lam_max_vec
            Dv = lam * d2 + (1 - lam) * A + lam * (lam - 1) * Bv + v @ v - 2 * (xb - lam * yb) @ v
            w2sq = float(v @ v + (1 - lam) ** 2 * tau2)
            dyy = lam ** 2 * selfd
            arith = Dv.mean() - 0.5 * selfd.mean() - 0.5 * dyy.mean()
            geo = Dv.mean() - np.sqrt(selfd.mean() * dyy.mean())
            rows.append({"lam": lam, "v_norm": vn, "w2sq": w2sq,
                         "mean_d2": float(Dv.mean()),
                         "bias": float(Dv.mean() - w2sq), "bias_pred": lam * phi2,
                         "bias_se": float(Dv.std(ddof=1) / np.sqrt(len(Dv))),
                         "arith_error": float(arith - w2sq),
                         "arith_error_pred": -0.5 * (1 - lam) ** 2 * phi2,
                         "geo_error": float(geo - w2sq)})
    var_rows = []
    for name, u in (("top eigenvector", lam_max_vec), ("first coordinate", np.eye(D)[0]),
                    ("diagonal", np.ones(D) / np.sqrt(D))):
        for vn in (0.3, 0.6):
            v = vn * u
            cross = (xb - yb) @ v
            Dv = d2 + v @ v - 2 * cross
            pred = d2.var(ddof=1) + 8 * float(v @ S @ v) / n
            bs = np.random.default_rng(1).integers(0, len(Dv), size=(2000, len(Dv)))
            se = float(np.std(Dv[bs].var(axis=1, ddof=1)))
            var_rows.append({"direction": name, "v_norm": vn,
                             "var": float(Dv.var(ddof=1)), "var_pred": pred,
                             "var_se": se, "z": float((Dv.var(ddof=1) - pred) / se),
                             "corr_null_cross": float(np.corrcoef(d2, cross)[0, 1])})
    lams = np.linspace(0.4, 1.2, 801)
    ed2 = [float((l * d2 + (1 - l) * A + l * (l - 1) * Bv).mean()) for l in lams]
    return {"law": law, "n": n, "pairs": len(recs), "phi2": phi2, "tau2": tau2,
            "r2": phi2 / tau2, "rows": rows, "variance": var_rows,
            "lam_star_measured": float(lams[int(np.argmin(ed2))]),
            "lam_star_pred": 1 - phi2 / (2 * tau2),
            "mean_d2_at_lam_star": float(min(ed2)), "mean_d2_honest": float(d2.mean()),
            "relative_gain_at_lam_star": float(1 - min(ed2) / d2.mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(law, n, c, c + 100) for law in LAWS for n in N_GRID
             for c in range(0, PAIRS, 100)]
    parts = run_tasks(pairs, tasks, workers=a.workers)
    ident = run_tasks(identity_check, list(LAWS), workers=a.workers)
    cells = []
    for law in LAWS:
        m, S = law_constants(law)
        for n in N_GRID:
            recs = [r for (lw, nn, _, _), part in zip(tasks, parts)
                    if lw == law and nn == n for r in part]
            c = analyse(law, n, recs, m, S)
            cells.append(c)
            print(f"  {law:<14} n={n:>5} phi2={c['phi2']:.4f} lam* {c['lam_star_measured']:.3f}"
                  f" (pred {c['lam_star_pred']:.3f}) gain {c['relative_gain_at_lam_star']:.3f}",
                  flush=True)
    bias_z = [abs(r["bias"] - r["bias_pred"]) / r["bias_se"] for c in cells for r in c["rows"]]
    var_z = [abs(v["z"]) for c in cells for v in c["variance"]]
    art.save("affine_moments.json", {
        "_definition": ("checks of the scalar-affine identity and of the exact moments "
                        "it implies, from stored statistics of independent pairs"),
        "d": D, "pairs": PAIRS, "identity": ident, "cells": cells,
        "max_abs_z_bias": float(max(bias_z)), "max_abs_z_var": float(max(var_z)),
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
