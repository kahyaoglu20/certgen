"""Diagnostics of the benchmark data quoted in the text (Section 7).

  correlations  pairwise absolute correlations of the numeric columns of every
                table's pool (E1): largest and median, which show how much
                dependence the independent-variables reference T1 removes;
  integers      the share of numeric columns whose values are integers in the
                pool, and the median number of distinct values per column,
                which bear on the atom-free assumption.

    python experiments/benchmark_diagnostics.py

Reads the cached pools. Writes results/benchmark_diagnostics.json (seconds).
"""
from __future__ import annotations

import numpy as np

import _artifacts as art
import _benchmarks as B


def main():
    rows = []
    for s in B.TABLES:
        t = B.Table(s)
        raw = t.num[t.pool]
        X = B.pool(f"{s}:E1")
        C = np.abs(np.corrcoef(X, rowvar=False))
        tri = C[np.triu_indices_from(C, k=1)]
        tri = tri[np.isfinite(tri)]
        ints = [bool(np.all(np.equal(np.mod(raw[:, j], 1), 0))) for j in range(raw.shape[1])]
        distinct = [int(len(np.unique(raw[:, j]))) for j in range(raw.shape[1])]
        rows.append({"table": s, "numeric_columns": int(raw.shape[1]),
                     "max_pairwise_abs_corr": float(tri.max()) if tri.size else float("nan"),
                     "median_pairwise_abs_corr": float(np.median(tri)) if tri.size else float("nan"),
                     "integer_columns_share": float(np.mean(ints)),
                     "median_distinct_values": float(np.median(distinct))})
        r = rows[-1]
        print(f"{s:<16} |corr| max {r['max_pairwise_abs_corr']:.3f} median "
              f"{r['median_pairwise_abs_corr']:.3f}  integer share {r['integer_columns_share']:.2f}",
              flush=True)
    art.save("benchmark_diagnostics.json", {
        "_definition": ("dependence and integer structure of the numeric columns of every "
                        "table's analysis pool"), "tables": rows}, indent=2)


if __name__ == "__main__":
    main()
