"""What the fitted exponent identifies (Section 3.7, Appendix B.8).

Laws with N = 16000 rows (the size of the benchmark pools), standardised, and
the default grid N/64, ..., N/2 with n_rep = 20, as in the benchmark study:

  discrete   three binary columns (8 atoms); four five-level integer-coded
             columns (625 atoms); eight binary columns (256 atoms); six
             ten-level columns (10^6 atoms);
  mixed      three binary and two Gaussian columns; two binary and three
             Gaussian columns; three binary and six Gaussian columns;
  clustered  two clusters in one and in two dimensions; five clusters in two
             and eight in three dimensions;
  regular    standard Gaussians in d = 2, 3, 4, 6, and the uniform law on the
             cube in d = 3.

For each: d_eff with its 90% interval and whether the interval contains 4
(the exponent of a law on finitely many points), the drift and quadratic
p-values, admissibility, the tie fraction, and the two-term fit
phi2(n) = a n^{-1/2} + b n^{-2/d} to the squared floors.

    python experiments/regime_laws.py [--workers K]

Writes results/regime_laws.json (about 2 CPU hours).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
from _parallel import run_tasks

N = 16000
LAWS = ("3 binary", "4 five-level", "8 binary", "6 ten-level",
        "3 binary + 2 Gaussian", "2 binary + 3 Gaussian", "3 binary + 6 Gaussian",
        "1-D two clusters", "2-D two clusters", "2-D five clusters", "3-D eight clusters",
        "Gaussian d=2", "Gaussian d=3", "Gaussian d=4", "Gaussian d=6", "uniform cube d=3")


def make(name, rng):
    if name == "3 binary":
        return rng.integers(0, 2, (N, 3)).astype(float)
    if name == "4 five-level":
        return rng.integers(0, 5, (N, 4)).astype(float)
    if name == "8 binary":
        return rng.integers(0, 2, (N, 8)).astype(float)
    if name == "6 ten-level":
        return rng.integers(0, 10, (N, 6)).astype(float)
    if "binary +" in name:
        b, g = int(name[0]), int(name.split("+ ")[1][0])
        return np.column_stack([rng.integers(0, 2, (N, b)).astype(float),
                                rng.normal(size=(N, g))])
    if name == "1-D two clusters":
        return (rng.normal(size=(N, 1)) + 6.0 * (rng.integers(0, 2, (N, 1)) - 0.5))
    if name == "2-D two clusters":
        Z = rng.normal(size=(N, 2))
        Z[:, 0] += 6.0 * (rng.integers(0, 2, N) - 0.5)
        return Z
    if name in ("2-D five clusters", "3-D eight clusters"):
        k, dim = (5, 2) if name.startswith("2-D") else (8, 3)
        centres = np.random.default_rng(17).normal(size=(k, dim)) * 3.0
        return centres[rng.integers(0, k, N)] + 0.3 * rng.normal(size=(N, dim))
    if name.startswith("Gaussian"):
        return rng.normal(size=(N, int(name.split("=")[1])))
    if name == "uniform cube d=3":
        return rng.random((N, 3))
    raise ValueError(name)


def fit(name):
    import certgen as cg
    t0 = time.time()
    rng = np.random.default_rng([7, LAWS.index(name)])
    X = cg.Standardizer().fit_transform(make(name, rng))
    law = cg.fit_floor_law(X, n_rep=20, seed=0, drift_boot=2000)
    lo, hi = law.d_eff_ci()
    f2 = np.array([np.mean(np.square(law.replicates[int(n)])) for n in law.n_grid])
    se2 = np.array([np.std(np.square(law.replicates[int(n)]), ddof=1)
                    / np.sqrt(len(law.replicates[int(n)])) for n in law.n_grid])
    tt = cg.two_term_fit(law.n_grid, f2, se2)
    return {"law": name, "d_eff": law.d_eff, "d_eff_ci90": [lo, hi],
            "ci_contains_4": bool(lo <= 4 <= hi), "r2": law.r2,
            "drift_p": law.drift_p_value, "quad_p": law.quad_p_value,
            "decreasing": bool(law.decreasing), "admissible": bool(law.single_exponent_ok),
            "tie_fraction": float(cg.tie_fraction(X)),
            "floors": [float(v) for v in law.floors],
            "n_grid": [int(v) for v in law.n_grid], "two_term": tt,
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    rows = run_tasks(fit, list(LAWS), workers=a.workers)
    for r in rows:
        print(f"  {r['law']:<24} d_eff {r['d_eff']:6.2f} [{r['d_eff_ci90'][0]:.2f}, "
              f"{r['d_eff_ci90'][1]:.2f}] p {r['drift_p']:.3f}/{r['quad_p']:.3f} "
              f"adm {r['admissible']} ties {r['tie_fraction']:.2f}", flush=True)
    art.save("regime_laws.json", {
        "_definition": ("floor laws of discrete, mixed, clustered and regular laws at "
                        "N = 16000 with the protocol of the benchmark study"),
        "N": N, "n_rep": 20, "drift_boot": 2000, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
