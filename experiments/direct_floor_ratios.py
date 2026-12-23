"""Direct floor ratios of the benchmark cells (Appendix D.2).

The statistical term S = W2(P, P_N) of a certificate built from N
observations satisfies E S^2 <= E D^2(X_N, X'_N) (convexity), so the direct
ratio

    r(N) = sqrt(mean of D^2 over the floor replicates at n = N) / tau,

tau the root-mean-square distance of the pool's rows from their mean, is an
upper bound for E S / tau up to sampling error, and r < 1 shows that the
statistical term does not prevent a certificate better than the best
constant generator T0. It needs no dimension estimate, no isotropy and no
tail correction. For every candidate cell of results/benchmark_floor_laws.json
and every grid size N the direct ratio is reported with a bootstrap interval
over the replicates (conditional on the pool, see certgen.floor), together
with the isotropic reference-table route: the table of certgen.latent
evaluated at the cell's slope estimate d_hat, and the residual
r_direct / r_table - 1, positive when the table understates the ratio. The floor law gives the ratio at sizes not yet
collected, r(N) = C N^{-1/d_eff} / tau, reported at N = 16384 and 32768.

    python experiments/direct_floor_ratios.py

Reads results/benchmark_floor_laws.json. Writes
results/direct_floor_ratios.json (seconds).
"""
from __future__ import annotations

import numpy as np

import _artifacts as art
import certgen as cg


def main():
    src = art.load("benchmark_floor_laws.json")
    qual = set(src["summary"]["qualifying"])
    rng = np.random.default_rng(31)
    rows = []
    for rec in src["records"]:
        tau = float(np.sqrt(rec["tau2"]))
        per_n = []
        for n in rec["n_grid"]:
            v = np.asarray(rec["replicates"][str(n)], float)
            rms = float(np.sqrt(np.mean(v ** 2)))
            boot = [np.sqrt(np.mean(v[rng.integers(0, len(v), len(v))] ** 2)) / tau
                    for _ in range(2000)]
            table = float(cg.floor_ratio_measured(rec["d_wasserstein"], int(n)))
            per_n.append({"N": int(n), "r_direct": rms / tau,
                          "r_direct_ci90": [float(np.quantile(boot, 0.05)),
                                            float(np.quantile(boot, 0.95))],
                          "r_table_at_dhat": table,
                          "table_residual": float((rms / tau) / table - 1.0)})
        top = per_n[-1]
        law_r = {str(N): float(rec["C"] * N ** (-1.0 / rec["d_eff"]) / tau)
                 if np.isfinite(rec["d_eff"]) else float("nan") for N in (16384, 32768)}
        rows.append({"dataset": rec["dataset"], "qualifies": rec["dataset"] in qual,
                     "tau": tau, "d_hat": rec["d_wasserstein"], "per_n": per_n,
                     "r_direct_top": top["r_direct"], "N_top": top["N"],
                     "margin_top": 1.0 / top["r_direct"],
                     "table_residual_top": top["table_residual"],
                     "r_floor_law": law_r})
        print(f"{rec['dataset']:<22} N={top['N']:>5} r={top['r_direct']:.3f} "
              f"(table {top['r_table_at_dhat']:.3f}, residual {top['table_residual']:+.1%})",
              flush=True)
    q = [r for r in rows if r["qualifies"]]
    art.save("direct_floor_ratios.json", {
        "_definition": ("direct floor ratio r = RMS floor / tau at every grid size of "
                        "every candidate cell, with a replicate bootstrap interval, the "
                        "isotropic reference table at the measured d_hat, and the "
                        "floor-law extrapolation"),
        "rows": rows,
        "summary": {"qualifying": len(q),
                    "max_r_qualifying": float(max(r["r_direct_top"] for r in q)) if q else None,
                    "min_r_qualifying": float(min(r["r_direct_top"] for r in q)) if q else None,
                    "table_residual_range_qualifying":
                        [float(min(r["table_residual_top"] for r in q)),
                         float(max(r["table_residual_top"] for r in q))] if q else None,
                    "all_below_one": bool(all(r["r_direct_top"] < 1 for r in q))}},
        indent=1)


if __name__ == "__main__":
    main()
