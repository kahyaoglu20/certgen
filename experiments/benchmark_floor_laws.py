"""Floor laws, screening statistics and same-law moments of every candidate
benchmark cell (Section 7.2), under the protocol of experiments/_benchmarks.py.

For each of the 32 candidate cells (12 tables, encodings E1, E1r, E2, E2oh)
on its analysis pool of up to 16000 rows:

  floor law        certgen.fit_floor_law on the grid N/64, ..., N/2,
                   n_rep = 20, drift_boot = 2000; drift and quadratic
                   specification p-values; d_eff with its 90% interval;
                   the replicate values of every grid point;
  dimension        certgen.intrinsic_dimension (eight re-splits, six-fold
                   half-sample bootstrap);
  screening        the largest top-row variance share, the tie fraction,
                   monotonicity of the floor, whether the d_eff interval
                   contains 4;
  moments          certgen.null_moments at n = 250, 500, 1000, 2000 (disjoint
                   blocks, 64 draws): phi2, its unconditional spread, tau^2,
                   lambda_max, and the minimum detectable shift and the
                   smallest establishable margins at alpha = 0.05, power 0.8.

    python experiments/benchmark_floor_laws.py [--only=adult:E1,...] [--workers K]

Reads the tables from OpenML through scikit-learn (cached after the first
download). Writes results/benchmark_floor_laws.json (about 6 CPU hours;
cells run in parallel).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import _artifacts as art
import _benchmarks as B
from _parallel import iter_tasks

N_REP, SEED, DRIFT_BOOT, N_BOOT, DATA_BOOT = 20, 0, 2000, 8, 6
MOMENT_N = (250, 500, 1000, 2000)
NAME = "benchmark_floor_laws.json"


def measure(tag: str) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    import certgen as cg
    t0 = time.time()
    X = B.pool(tag)
    law = cg.fit_floor_law(X, metric="w2", n_rep=N_REP, seed=SEED,
                           drift_boot=DRIFT_BOOT)
    lo, hi = law.d_eff_ci(0.90)
    dim = cg.intrinsic_dimension(X, n_boot=N_BOOT, seed=SEED,
                                 data_bootstrap=DATA_BOOT)
    share = cg.top_row_variance_share(X)
    tau2 = float(((X - X.mean(0)) ** 2).sum(1).mean())
    mom = {}
    for n in MOMENT_N:
        if 4 * n > len(X):
            continue
        m = cg.null_moments(X, n, n_draws=64, seed=SEED + n)
        mom[str(n)] = {
            "phi2": m.phi2, "phi": m.phi, "sd_d2": m.sd_d2, "sd_d": m.sd_d,
            "se_phi2": m.se_phi2, "blocks_per_round": m.blocks_per_round,
            "lam_max": m.lam_max, "tau2": m.tau2, "r": m.r, "lam_star": m.lam_star,
            "mds": cg.minimum_detectable_shift(m),
            "mds_cantelli": cg.minimum_detectable_shift(m, method="cantelli"),
            "margin_free": cg.minimum_establishable_margin(m, mode="free"),
            "margin_debiased": cg.minimum_establishable_margin(m, mode="debiased")}
    reps = {str(k): [float(x) for x in v] for k, v in law.replicates.items()}
    return {
        "dataset": tag, "source": tag.split(":")[0], "encoding": tag.split(":")[1],
        "n": int(len(X)), "d_ambient": int(X.shape[1]), "tau2": tau2,
        "C": law.C, "d_eff": law.d_eff, "d_eff_ci90": [lo, hi],
        "d_eff_low": law.d_eff_low, "d_eff_high": law.d_eff_high, "r2": law.r2,
        "drift": law.exponent_drift, "drift_p": law.drift_p_value,
        "quad_p": law.quad_p_value, "decreasing": bool(law.decreasing),
        "n_grid": [int(v) for v in law.n_grid],
        "floors": [float(v) for v in law.floors],
        "floor_stds": [float(v) for v in law.stds],
        "floor_cv": [float(a / b) for a, b in zip(law.stds, law.floors)],
        "floor_se_log": [float(v) for v in law.se_log],
        "floor_rms": [float(np.sqrt(np.mean(np.square(reps[str(int(k))]))))
                      for k in law.n_grid],
        "replicates": reps,
        "warnings": law.warnings,
        "d_wasserstein": dim.wasserstein, "d_W_sd": dim.wasserstein_sd,
        "d_W_sd_subsample": dim.wasserstein_sd_subsample,
        "d_W_sd_subsample_scaled": dim.wasserstein_sd_subsample_scaled,
        "d_W_failures": dim.wasserstein_failures,
        "d_twonn": dim.twonn, "d_mle": dim.mle, "spread": dim.spread,
        "tie_fraction": dim.tie_fraction, "tail_index": dim.tail_index,
        "estimators_consistent": bool(dim.estimators_consistent),
        "top_row_share_max": float(share.max()),
        "top_row_share_column": int(np.argmax(share)),
        "tail_dominated": bool(share.max() > 0.5),
        "d_eff_ci_contains_4": bool(lo <= 4.0 <= hi),
        "moments": mom,
        "wall_s": round(time.time() - t0, 1),
    }


def holm(pvals: dict) -> dict:
    """Holm-adjusted p-values of a dict {key: p} (nan entries kept as nan)."""
    keys = [k for k, p in pvals.items() if np.isfinite(p)]
    order = sorted(keys, key=lambda k: pvals[k])
    m, out, running = len(order), {k: float("nan") for k in pvals}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def summarise(state: dict, spec_test: str) -> dict:
    recs = state["records"]
    key = "drift_p" if spec_test == "drift" else "quad_p"
    for r in recs:
        p = r[key]
        r["spec_test"] = spec_test
        r["spec_p"] = p
        r["admissible"] = bool(r["decreasing"] and np.isfinite(p) and p >= 0.05)
        r["qualifies"] = bool(r["admissible"] and not r["tail_dominated"])
    adj = holm({r["dataset"]: r["spec_p"] for r in recs})
    for r in recs:
        r["spec_p_holm"] = adj[r["dataset"]]
    state["summary"] = {
        "spec_test": spec_test,
        "candidates": len(recs),
        "admissible": [r["dataset"] for r in recs if r["admissible"]],
        "tail_dominated": [r["dataset"] for r in recs if r["tail_dominated"]],
        "not_decreasing": [r["dataset"] for r in recs if not r["decreasing"]],
        "qualifying": [r["dataset"] for r in recs if r["qualifies"]],
        "d_eff_ci_contains_4": [r["dataset"] for r in recs if r["d_eff_ci_contains_4"]],
        "rejected_at_005": [r["dataset"] for r in recs
                            if np.isfinite(r["spec_p"]) and r["spec_p"] < 0.05],
        "rejected_after_holm": [r["dataset"] for r in recs
                                if np.isfinite(r["spec_p_holm"]) and r["spec_p_holm"] < 0.05],
    }
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--spec-test", default="quadratic", choices=("drift", "quadratic"))
    a = ap.parse_args(argv)
    tags = [t for t, _, _ in B.cells()]
    if a.only:
        tags = [t for t in tags if t in set(a.only.split(","))]
    state = art.load(NAME) if art.exists(NAME) else {"records": []}
    done = {r["dataset"] for r in state["records"]}
    todo = [t for t in tags if t not in done]
    B.prepare_cache(sources=sorted({t.split(":")[0] for t in todo}), verbose=False) \
        if todo else None
    print(f"{len(todo)} cells to measure", flush=True)
    # largest pools first, so that long tasks do not finish last
    todo.sort(key=lambda t: -B.pool(t).shape[1])
    for _, rec in iter_tasks(measure, todo, workers=a.workers, label="cells",
                             progress_every=1):
        state["records"] = [r for r in state["records"]
                            if r["dataset"] != rec["dataset"]] + [rec]
        art.save(NAME, state, quiet=True)          # resumable after any failure
        print(f"  {rec['dataset']:<22} d_eff={rec['d_eff']:.2f} "
              f"p={rec['drift_p']:.3f}/{rec['quad_p']:.3f} ({rec['wall_s']}s)", flush=True)
    order = {t: i for i, (t, _, _) in enumerate(B.cells())}
    state["records"].sort(key=lambda r: order.get(r["dataset"], 999))
    state.update({"_definition": ("floor laws, screening statistics and same-law "
                                  "moments of every candidate benchmark cell under "
                                  "the protocol of experiments/_benchmarks.py"),
                  "_config": {"pool_rows": B.POOL_ROWS, "pool_seed": B.POOL_SEED,
                              "n_rep": N_REP, "seed": SEED, "drift_boot": DRIFT_BOOT,
                              "n_boot": N_BOOT, "data_bootstrap": DATA_BOOT,
                              "moment_n": list(MOMENT_N), "metric": "w2"}})
    art.save(NAME, summarise(state, a.spec_test), indent=1)


if __name__ == "__main__":
    main()
