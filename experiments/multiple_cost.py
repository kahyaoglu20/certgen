"""What K generated rows per real row cost in computation (Section 5.3).

Four generated rows per real row cut the real rows that a comparison needs by the median
factor S(4) of `unbalanced_design.py`, but the assignment then has K rows per side for
every real row. For the comparison that n real rows resolve with one generated row each,
this experiment times one exact distance with n rows per side against one with n / S(4)
real rows and four times as many generated ones, which resolves the same difference, for
one trained model of each class on the three tables of the first study and n in {500, 1000,
2000}. Each time is the median of five runs of `certgen.w2_squared` and of
`certgen.w2_squared_multiple` in turn, on one thread. The predicted ratio takes the
exponent of the solver from ot_cost.json.

    python experiments/multiple_cost.py

Records wall times: run it on an otherwise idle machine. Reads
results/unbalanced_design.json, results/ot_cost.json and the trained models. Writes
results/multiple_cost.json (5 minutes).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import time  # noqa: E402

import _artifacts as art  # noqa: E402
import _benchmarks as B  # noqa: E402
import _generators as G  # noqa: E402
import certgen as cg  # noqa: E402
import numpy as np  # noqa: E402
import trained_generators as T  # noqa: E402

CELLS, NS, K, RUNS = ("letter:E1", "census-income:E1", "adult:E1"), (500, 1000, 2000), 4, 5


def seconds(f, *args):
    t = time.perf_counter()
    f(*args)
    return time.perf_counter() - t


def main():
    saving = art.load("unbalanced_design.json")["stored_saving_quantiles_10_50_90"][str(K)][1]
    slopes = list(art.load("ot_cost.json")["time_exponent_in_n_(n>=1024)"].values())
    side = K / saving
    rows = []
    for tag in CELLS:
        P, models = B.pool(tag), T.models(tag)
        for g in G.GENERATORS:
            m = models[T.MODELS.index((g, 0))]
            for n in NS:
                fewer = int(np.ceil(n / saving))
                rng, a, b = np.random.default_rng([2160, T.crc(tag), n]), [], []
                for _ in range(RUNS):
                    X = P[rng.choice(len(P), n, replace=False)]
                    a.append(seconds(cg.w2_squared, X, G.sample(m, n, rng)))
                    b.append(seconds(cg.w2_squared_multiple, X[:fewer], G.sample(m, K * fewer, rng)))
                rows.append({"cell": tag, "gen": g, "n": n, "real_rows": fewer,
                             "rows_per_side": K * fewer, "seconds_equal": float(np.median(a)),
                             "seconds_multiple": float(np.median(b)),
                             "time_ratio": float(np.median(b) / np.median(a))})
                print("  {cell:<17} {gen:<7} n={n:<5} {seconds_equal:.3f} s -> {seconds_multiple:.3f} s "
                      "({time_ratio:.1f})".format(**rows[-1]), flush=True)
    r = [x["time_ratio"] for x in rows]
    art.save("multiple_cost.json", {
        "_definition": ("wall time of one exact distance with n / S(K) real and K n / S(K) generated "
                        "rows over one with n rows of each, which resolve the same difference"),
        "k": K, "saving": float(saving), "rows_per_side_ratio": float(side),
        "memory_ratio": float(side ** 2), "solver_exponents": slopes,
        "predicted_time_ratio": [float(side ** min(slopes)), float(side ** max(slopes))],
        "runs": RUNS, "cpu": art.processor_name(), "rows": rows,
        "time_ratio_summary": {"median": float(np.median(r)), "min": float(min(r)), "max": float(max(r))}})


if __name__ == "__main__":
    main()
