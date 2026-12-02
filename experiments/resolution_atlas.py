"""The resolution atlas (Section 7.3), on the squared scale.

For every candidate cell (pool of up to 16000 rows, experiments/_benchmarks.py)
and per-side size n in {250, 500, 1000, 2000, 4000} with 4n <= N:

  floor        phi2_P, the mean of D^2 over disjoint blocks of the pool
               (certgen.null_moments, 40 draws), with its unconditional
               spread;
  pairs        R = 30 replicates; in each, a fresh reference X of n rows and
               two independent samples A, B of the independent-variables
               reference T1 drawn from the remaining rows; D^2(X, A),
               D^2(X, B) and D^2(A, B), the last a same-law distance of T1;
  range        delta^2(P, T1) = mean D^2(X, T1) - sqrt(phi2_P phi2_T1), the
               geometrically debiased squared distance of T1 (exact in
               expectation on the scalar-affine family);
  sd_pair      sd over the replicates of D^2(X, A) - D^2(X, B);
  rho2         (z_0.975 + z_0.80) sd_pair / delta^2(P, T1): the smallest
               resolvable difference in squared-scale skill relative to T1,
               with a 90% interval from a joint bootstrap over replicates and
               floor draws (2000 resamples);
  D scale      the release-3.3 quantity, recomputed with all 60 T1 distances
               and one location functional (means), and whether the D-scale
               range lies within one standard deviation of D_T1.

    python experiments/resolution_atlas.py [--only=letter:E1,...] [--workers K]

Reads the tables from OpenML through scikit-learn (cached). Cells are
checkpointed, so an interrupted run resumes. Writes
results/resolution_atlas.json (about 3 CPU hours).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import norm

import _artifacts as art
import _benchmarks as B
from _parallel import run_tasks

N_GRID = (250, 500, 1000, 2000, 4000)
R_PAIR = 30
FLOOR_DRAWS = 40
N_BOOT = 2000
SEED = 0
Z = float(norm.ppf(0.975) + norm.ppf(0.80))
NAME = "resolution_atlas.json"


def _w2sq(A, Bm):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    C = cdist(A, Bm, "sqeuclidean")
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


def measure(task) -> dict:
    tag, n = task
    import certgen as cg
    t0 = time.time()
    X = B.pool(tag)
    blocks = B.column_blocks(tag)
    N = len(X)
    mom = cg.null_moments(X, n, n_draws=FLOOR_DRAWS, seed=SEED + 7 * n)
    da, db, dab = np.empty(R_PAIR), np.empty(R_PAIR), np.empty(R_PAIR)
    for k in range(R_PAIR):
        g = np.random.default_rng([SEED, 48, n, k])
        perm = g.permutation(N)
        Xr, src = X[perm[:n]], X[perm[n:]]
        A = B.t1_blocks(src, n, g, blocks)
        Bm = B.t1_blocks(src, n, g, blocks)
        da[k], db[k], dab[k] = _w2sq(Xr, A), _w2sq(Xr, Bm), _w2sq(A, Bm)
    d2_t1 = np.concatenate([da, db])
    f2p, f2t = mom.phi2, float(dab.mean())
    rng_ = float(d2_t1.mean() - np.sqrt(f2p * f2t))
    diffs = da - db
    sd_pair = float(diffs.std(ddof=1))
    rho2 = Z * sd_pair / rng_ if rng_ > 0 else float("nan")
    # joint bootstrap over replicates and floor draws
    g = np.random.default_rng([SEED, 99, n])
    fv = mom.values
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = g.integers(0, R_PAIR, R_PAIR)
        j = g.integers(0, len(fv), len(fv))
        r_b = (np.concatenate([da[i], db[i]]).mean()
               - np.sqrt(fv[j].mean() * dab[i].mean()))
        s_b = diffs[i].std(ddof=1)
        boot[b] = Z * s_b / r_b if r_b > 0 else np.inf
    # D scale, release-3.3 quantity with 60 draws and means throughout
    D_t1 = np.sqrt(d2_t1)
    floor_d = float(np.sqrt(fv).mean())
    span_d = float(D_t1.mean() - floor_d)
    sd_pair_d = float((np.sqrt(da) - np.sqrt(db)).std(ddof=1))
    return {"table": tag, "n_per_side": int(n), "rows": int(N),
            "floor2": f2p, "floor2_sd": mom.sd_d2, "floor2_t1": f2t,
            "d2_t1_mean": float(d2_t1.mean()), "d2_t1_sd": float(d2_t1.std(ddof=1)),
            "range2": rng_, "sd_pair2": sd_pair,
            "sd_pair2_ci90": [float(sd_pair * np.sqrt((R_PAIR - 1) / _chi2(0.95))),
                              float(sd_pair * np.sqrt((R_PAIR - 1) / _chi2(0.05)))],
            "mdd2": Z * sd_pair, "rho2": rho2,
            "rho2_ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
            "diff_mean": float(diffs.mean()),
            "floor_d": floor_d, "D_t1_mean": float(D_t1.mean()),
            "D_t1_sd": float(D_t1.std(ddof=1)), "span_d": span_d,
            "sd_pair_d": sd_pair_d,
            "rho_d": Z * sd_pair_d / span_d if span_d > 0 else float("nan"),
            "span_d_within_one_sd": bool(span_d < float(D_t1.std(ddof=1))),
            "lam_max": mom.lam_max, "tau2": mom.tau2,
            "seconds": round(time.time() - t0, 1)}


def _chi2(q):
    from scipy.stats import chi2
    return float(chi2.ppf(q, R_PAIR - 1))


def summarise(state: dict) -> dict:
    fl = art.load("benchmark_floor_laws.json") if art.exists("benchmark_floor_laws.json") else None
    qual = set(fl["summary"]["qualifying"]) if fl and "summary" in fl else set()
    cells = state["cells"]
    sel = [c for c in cells if c["table"] in qual]

    def agg(cs, key):
        v = np.array([c[key] for c in cs if np.isfinite(c.get(key, np.nan))], float)
        if v.size == 0:
            return {}
        return {"cells": int(v.size), "min": float(v.min()),
                "median": float(np.median(v)), "max": float(v.max()),
                "frac_ge_1": float(np.mean(v >= 1.0))}
    state["summary"] = {
        "qualifying_tables": sorted(qual),
        "rho2_qualifying": agg(sel, "rho2"),
        "rho2_all": agg(cells, "rho2"),
        "rho_d_qualifying": agg(sel, "rho_d"),
        "span_within_one_sd": [(c["table"], c["n_per_side"]) for c in cells
                               if c["span_d_within_one_sd"]],
    }
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--summarise", action="store_true",
                    help="only recompute the summary from the stored cells")
    a = ap.parse_args(argv)
    state = art.load(NAME) if art.exists(NAME) else {"cells": []}
    if not a.summarise:
        tags = [t for t, _, _ in B.cells()]
        if a.only:
            tags = [t for t in tags if t in set(a.only.split(","))]
        for t in tags:                      # block structures, once per cell
            B.column_blocks(t)
        done = {(c["table"], c["n_per_side"]) for c in state["cells"]}
        tasks = [(t, n) for t in tags for n in N_GRID
                 if (t, n) not in done and 4 * n <= len(B.pool(t))]
        tasks.sort(key=lambda tn: -tn[1])
        print(f"{len(tasks)} atlas cells to measure", flush=True)
        batch = 24
        for i in range(0, len(tasks), batch):
            for rec in run_tasks(measure, tasks[i:i + batch], workers=a.workers):
                state["cells"].append(rec)
            state["cells"].sort(key=lambda c: (c["table"], c["n_per_side"]))
            art.save(NAME, state, quiet=True)
            print(f"  {min(i + batch, len(tasks))}/{len(tasks)} done", flush=True)
    state.update({
        "_definition": ("per cell (table, n): squared floor, T1 distances against "
                        "fresh references, the geometrically debiased squared "
                        "range of T1, the paired spread and rho2 = (z_0.975 + "
                        "z_0.80) sd_pair / range2 with a joint bootstrap interval; "
                        "the release-3.3 D-scale quantity recomputed with 60 draws"),
        "n_grid": list(N_GRID), "r_pair": R_PAIR, "floor_draws": FLOOR_DRAWS,
        "n_boot": N_BOOT, "seed": SEED, "z": Z})
    art.save(NAME, summarise(state))


if __name__ == "__main__":
    main()
