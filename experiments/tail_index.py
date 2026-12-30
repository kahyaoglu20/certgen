"""Tail diagnostics of the benchmark cells and of reference laws (Sections 5.2
and 7.1).

For every candidate cell (pool of experiments/_benchmarks.py): the Hill
estimate of the tail index of |x - median| (certgen.tail_index_hill, largest
5%), the largest standardised value, and the moment diagnostic of
certgen.tail_diagnostic used by the variance-based sample-size rule (index
below 4 or a column whose 0.1% most extreme rows carry more than half of its
variance). The Hill estimate is also computed for four reference laws of the
transfer studies (four seeds each, 8000 rows).

    python experiments/tail_index.py

Reads the cached pools. Writes results/tail_index.json (a minute).
"""
from __future__ import annotations

import numpy as np

import _artifacts as art
import _benchmarks as B
import certgen as cg
from transfer_probe import RotLaplace, StudentT
from transfer_smooth_laws import AnisotropicGaussian


def main():
    rows = []
    for tag, _, enc in B.cells():
        X = B.pool(tag)
        td = cg.tail_diagnostic(X, numeric="all")
        rows.append({"table": tag, "rows": int(len(X)),
                     "tail_index_hill": td["hill_index"],
                     "max_abs_value": float(np.abs(X).max()),
                     "max_top_share": td["max_top_share"],
                     "fourth_moments_plausible": bool(td["fourth_moments_plausible"]),
                     "below_heavy_tail_threshold": bool(td["hill_index"] < cg.HEAVY_TAIL_INDEX)})
        print(f"{tag:<22} hill {td['hill_index']:6.2f}  share {td['max_top_share']:.3f}", flush=True)
    refs = []
    for name, law in (("student_t_nu3", StudentT(3.0, law_seed=3)),
                      ("student_t_nu5", StudentT(5.0, law_seed=5)),
                      ("laplace_rot", RotLaplace(law_seed=1)),
                      ("aniso_gaussian_0.90", AnisotropicGaussian(64, 0.9, 1))):
        v = [cg.tail_index_hill(law(8000, s)) for s in range(4)]
        refs.append({"law": name, "tail_index_hill": v, "median": float(np.median(v))})
    t = [r["tail_index_hill"] for r in rows]
    art.save("tail_index.json", {
        "_definition": ("Hill estimate (largest 5%) of the tail index of ||x - median|| "
                        "and the moment diagnostic of the variance rule on every "
                        "candidate pool, and the Hill estimate on reference laws"),
        "threshold": cg.HEAVY_TAIL_INDEX, "tables": rows, "reference_laws": refs,
        "summary": {"min": float(min(t)), "max": float(max(t)),
                    "below_threshold": [r["table"] for r in rows
                                        if r["below_heavy_tail_threshold"]],
                    "moments_doubtful": [r["table"] for r in rows
                                         if not r["fourth_moments_plausible"]]}})


if __name__ == "__main__":
    main()
