"""Operating characteristics of the leakage test (Section 4.4, Appendix B.5).

The real sample has 3000 rows (reference half 1500, held-out half 1500) and
the generated sample 800 rows; every rate is over 300 independent data sets
with the global rank test and the cell-stratified version (20 k-means cells),
999 permutations, at alpha = 0.05.

  size           generators that draw fresh samples from the data law: the
                 six-dimensional Gaussian copula of certgen.data, a correlated
                 Gaussian (d = 8), and discrete and mixed laws (categorical
                 columns, with and without Gaussian columns, supports of 16 to
                 15625 points);
  copying        a share f in {0.01, 0.02, 0.05, 0.1, 0.25, 1} of the generated
                 rows copied from the real rows (which the test splits itself
                 into reference and held-out halves), the rest fresh;
  perturbation   every generated row a copied real row plus Gaussian noise
                 of scale s times the median nearest-neighbour distance of the
                 real rows, s in {0, 0.1, 0.25, 0.5, 1};
  concentration  fresh generators contracted towards the mean,
                 m + lam (Y - m), lam in {0.98, 0.95, 0.9, 0.8, 0.7, 0.6},
                 which are closer to every reference row without copying any;
  overdensity    a share q in {0.25, 0.5} of fresh rows contracted by 0.5
                 towards the mean, the rest fresh: local over-density without
                 copying;
  peaked         generators that draw every categorical column of a discrete or
                 mixed law from floor(L U^2), U uniform, instead of uniformly
                 over its L levels: they repeat frequent rows without copying.

For every configuration the near-duplicate ratio (share of generated rows
closer to the reference than the 1% quantile of held-out distances, over 1%)
is reported as a median. Copying raises it; so can concentration and
over-density, which is why it describes a flag rather than classifies it.
Since release 5.3.2 the share of trials with each reading of
certgen.leakage.READINGS is recorded too, with the global test as in
certgen.evaluate: "verbatim copies" is the only one that makes a report
invalid.

    python experiments/leakage_test.py [--workers K]

Writes results/leakage_test.json (about 1.5 CPU hours).
"""
from __future__ import annotations

import argparse
import dataclasses
import time
import zlib

import numpy as np

import _artifacts as art
from _parallel import run_tasks
from certgen.leakage import READINGS

N_REAL, N_GEN, TRIALS, CHUNK, CELLS = 3000, 800, 300, 50, 20
SIZE_LAWS = ("copula_d6", "corr_gaussian_d8", "cat4x2", "cat6x3", "cat6x5",
             "cat3x4_num3", "cat5x4_num1")


def law(name, m, rng):
    import certgen as cg
    if name == "copula_d6":
        return cg.data.gaussian_copula(m, 6, seed=int(rng.integers(0, 2 ** 31 - 1)))
    if name == "corr_gaussian_d8":
        C = 0.6 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
        return rng.normal(size=(m, 8)) @ np.linalg.cholesky(C).T
    if name.startswith("cat"):
        spec = name[3:].split("_num")
        cols, lv = (int(x) for x in spec[0].split("x"))
        c = rng.integers(0, lv, size=(m, cols)).astype(float)
        if len(spec) == 2:
            return np.column_stack([c, rng.normal(size=(m, int(spec[1])))])
        return c
    raise ValueError(name)


def peaked(name, m, rng):
    """The law `name` with its categorical columns drawn from floor(L U^2)."""
    spec = name[3:].split("_num")
    cols, lv = (int(x) for x in spec[0].split("x"))
    c = np.floor(lv * rng.random(size=(m, cols)) ** 2)
    if len(spec) == 2:
        return np.column_stack([c, rng.normal(size=(m, int(spec[1])))])
    return c


def block(task):
    kind, name, value, c0 = task
    import certgen as cg
    from scipy.spatial import cKDTree
    hits_g = hits_c = 0
    dup, readings = [], dict.fromkeys(READINGS, 0)
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([91, zlib.crc32(kind.encode()), zlib.crc32(name.encode()),
                                     int(1000 * value), t])
        X = law(name, N_REAL, rng)
        st = cg.Standardizer().fit(X)
        Xs = st.transform(X)
        G = st.transform(law(name, N_GEN, rng))
        if kind == "copying":            # copies of real rows, as a copier of
            k = int(round(value * N_GEN))     # its training rows would emit
            G[:k] = Xs[rng.integers(0, N_REAL, k)]
        elif kind == "perturbation":
            med_nn = float(np.median(cKDTree(Xs).query(Xs, k=2)[0][:, 1]))
            src = Xs[rng.integers(0, N_REAL, N_GEN)]
            G = src + rng.normal(size=src.shape) * value * med_nn
        elif kind == "concentration":
            mu = Xs.mean(0)
            G = mu + value * (G - mu)
        elif kind == "overdensity":      # a share of the rows pulled towards
            mu = Xs.mean(0)              # the mean: no copying
            k = int(round(value * N_GEN))
            G[:k] = mu + 0.5 * (G[:k] - mu)
        elif kind == "peaked":
            G = st.transform(peaked(name, N_GEN, rng))
        r = cg.leakage_test(Xs, G, seed=int(t), cells=CELLS, n_perm=999)
        hits_g += int(r.p_value_global <= 0.05)
        hits_c += int(np.isfinite(r.p_value_cells) and r.p_value_cells <= 0.05)
        dup.append(r.dcr_frac_ratio)
        g = dataclasses.replace(r, suspected=bool(r.p_value_global <= 0.05))
        readings[g.reading] += 1
    return {"kind": kind, "law": name, "value": value, "trials": CHUNK,
            "global": int(hits_g), "cells": int(hits_c), "near_dup": dup,
            "readings": readings}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    configs = ([("size", nm, 0.0) for nm in SIZE_LAWS]
               + [("copying", "copula_d6", f) for f in (0.01, 0.02, 0.05, 0.1, 0.25, 1.0)]
               + [("perturbation", "copula_d6", s) for s in (0.0, 0.1, 0.25, 0.5, 1.0)]
               + [("concentration", nm, lam) for nm in ("copula_d6", "corr_gaussian_d8")
                  for lam in (0.98, 0.95, 0.9, 0.8, 0.7, 0.6)]
               + [("overdensity", nm, q) for nm in ("copula_d6", "corr_gaussian_d8")
                  for q in (0.25, 0.5)]
               + [("peaked", nm, 2.0) for nm in ("cat4x2", "cat6x3", "cat6x5", "cat3x4_num3")])
    tasks = [(k, nm, v, c) for k, nm, v in configs for c in range(0, TRIALS, CHUNK)]
    parts = run_tasks(block, tasks, workers=a.workers, label="leakage", progress_every=20)
    rows = []
    for k, nm, v in configs:
        ps = [p for p in parts if (p["kind"], p["law"], p["value"]) == (k, nm, v)]
        tr = sum(p["trials"] for p in ps)
        dup = np.array([x for p in ps for x in p["near_dup"]], float)
        rows.append({"kind": k, "law": nm, "value": v, "trials": int(tr),
                     "rate_global": sum(p["global"] for p in ps) / tr,
                     "rate_cells": sum(p["cells"] for p in ps) / tr,
                     "near_dup_median": float(np.nanmedian(dup)),
                     "near_dup_q90": float(np.nanquantile(dup, 0.9)),
                     "readings": {q: sum(p["readings"][q] for p in ps) / tr
                                  for q in READINGS if q != "not tested"}})
        r = rows[-1]
        print(f"  {k:<13} {nm:<17} {v:>5}: global {r['rate_global']:.3f} cells "
              f"{r['rate_cells']:.3f} near-dup {r['near_dup_median']:.2f}", flush=True)
    art.save("leakage_test.json", {
        "_definition": ("rejection rates of the global and cell-stratified leakage "
                        "rank tests at alpha = 0.05 under fresh, copying, perturbed "
                        "concentrated, over-dense and peaked generators, with the "
                        "near-duplicate ratio and the share of trials with each reading"),
        "n_real": N_REAL, "n_gen": N_GEN, "trials": TRIALS, "cells": CELLS,
        "mc_se_at_005": float(np.sqrt(0.05 * 0.95 / TRIALS)), "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
