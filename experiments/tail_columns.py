"""The tail diagnostic with the indicators of categories set apart (Sections 5.2, 7.1
and 8.3).

Up to release 5.3.2 `certgen.tail_diagnostic` judged every column alike, and the
protocols of the benchmark study and of the second study of trained generators fixed
that definition in advance. The indicator of a rare category carries its variance in a
few rows by construction although all its moments exist, so such cells were flagged for
rare categories and not for tails. Here every candidate cell and the four cells E2roh
are judged with both definitions: over all columns, and over the numeric columns only,
where a column with two values is an indicator and the integer codes of E2 are left out
by their position. For each cell: the Hill index and the largest share of a column's
variance in its 0.1% most extreme rows under both, the flags, and the number of
indicators of categories below 0.1%.

    python experiments/tail_columns.py

Reads the cached pools and results/benchmark_floor_laws.json. Writes
results/tail_columns.json (a minute).
"""
from __future__ import annotations

import _artifacts as art
import _benchmarks as B
import certgen as cg
import numpy as np
from trained_generators_more import CELLS

FIRST = ("letter:E1", "census-income:E1", "adult:E1")


def main():
    laws = {r["dataset"]: r for r in art.load("benchmark_floor_laws.json")["records"]}
    tags = [t for t, _, _ in B.cells()]
    rows = []
    for tag in tags + [c for c in CELLS if c not in tags]:
        X, numeric = B.pool(tag), None
        if tag.endswith(":E2"):
            numeric = np.arange(B.pool(tag.replace(":E2", ":E1")).shape[1])
        old, new = cg.tail_diagnostic(X, numeric="all"), cg.tail_diagnostic(X, numeric=numeric)
        rows.append({
            "cell": tag, "trained": tag in FIRST or tag in CELLS,
            "columns": int(X.shape[1]), "numeric_columns": new["numeric_columns"],
            "rare_categories": new["rare_categories"],
            "hill_all": old["hill_index"], "hill_numeric": new["hill_index"],
            "share_all": old["max_top_share"], "share_numeric": new["max_top_share"],
            "flagged_all": bool(old["flags"]), "flagged_numeric": bool(new["flags"]),
            "tail_dominated_all": bool(old["max_top_share"] > 0.5),
            "tail_dominated_numeric": bool(new["max_top_share"] > 0.5),
            "admissible": bool(laws[tag]["admissible"]) if tag in laws else None})
        r = rows[-1]
        print(f"{tag:<24} {r['numeric_columns']:>3}/{r['columns']:<3} hill {r['hill_all']:.2f} -> "
              f"{r['hill_numeric']:.2f}  share {r['share_all']:.2f} -> {r['share_numeric']:.2f}  "
              f"flag {r['flagged_all']} -> {r['flagged_numeric']}  rare {r['rare_categories']} "
              f"admissible {r['admissible']}", flush=True)
    bench = [r for r in rows if r["admissible"] is not None]
    art.save("tail_columns.json", {
        "_definition": ("the tail diagnostic of every cell over all columns and over the numeric "
                        "columns only"),
        "rows": rows,
        "summary": {
            "flagged_by_indicators_only": [r["cell"] for r in rows if r["trained"]
                                           and r["flagged_all"] and not r["flagged_numeric"]],
            "tail_dominated_by_indicators_only": [
                r["cell"] for r in bench
                if r["tail_dominated_all"] and not r["tail_dominated_numeric"]],
            "qualifying_changes": [
                r["cell"] for r in bench if r["admissible"]
                and r["tail_dominated_all"] != r["tail_dominated_numeric"]]}})


if __name__ == "__main__":
    main()
