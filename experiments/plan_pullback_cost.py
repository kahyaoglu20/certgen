"""Cost of the plan-pullback bound against the exact output-space distance
(Section 9.3, Appendix B.13).

Two fixed random decoders map a latent space of dimension k = 16 to outputs
of dimension m in {1024, 4096, 16384} (the size of a 32 x 32 RGB image is
3072, of a 128 x 128 grey image 16384):

  tanh    g(z) = W2 tanh(W1 z + b1) + b2 through 256 hidden units, which
          saturates;
  linear  g(z) = A z + b, under which every output distance is a quadratic
          form in the latent difference.

Two latent samples of size N in {1024, 2048, 4096, 8192}, one from N(0, I)
and one from N(0.05, 1.21 I), are decoded, and the following steps are timed
separately, each as the shortest of three runs:

  decode        both samples through g (shared by both routes);
  cost_output   the N x N matrix of squared output-space distances, one
                product of an N x m by an m x N matrix;
  assign_output the optimal assignment on it, giving the exact W2 between
                the decoded samples;
  cost_latent   the N x N matrix of squared latent distances;
  assign_latent the optimal assignment on it;
  pair          the N output-space distances along the latent assignment,
                giving the plan-pullback bound.

The steps are those of certgen.plan_pullback (scipy's cdist for the latent
matrix, one matrix product for the output matrix, scipy's
linear_sum_assignment for both assignments). The review's claim is a factor
of about m / k in the cost-matrix step; the assignments are of the same size
on both routes, but their time depends on the structure of the costs, which
is why the two decoders are compared. Linear algebra runs on four threads;
the times describe the processor recorded in the artifact, on an otherwise
idle machine.

    python experiments/plan_pullback_cost.py

Writes results/plan_pullback_cost.json (about 25 minutes).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "4"

import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

import _artifacts as art  # noqa: E402

K, H = 16, 256
M_GRID = (1024, 4096, 16384)
N_GRID = (1024, 2048, 4096, 8192)
DECODERS = ("tanh", "linear")
REPEATS = 3


def decoder(kind, m, seed=0):
    if kind == "tanh":
        g = np.random.default_rng([77, m, seed])
        W1 = g.normal(size=(K, H)) / np.sqrt(K)
        b1 = g.normal(size=H) * 0.1
        W2 = g.normal(size=(H, m)) / np.sqrt(H)
        b2 = g.normal(size=m) * 0.1
        return lambda Z: np.tanh(Z @ W1 + b1) @ W2 + b2
    g = np.random.default_rng([78, m, seed])
    A = g.normal(size=(K, m)) / np.sqrt(K)
    b = g.normal(size=m) * 0.1
    return lambda Z: Z @ A + b


def output_cost(U, V):
    # as in certgen.plan_pullback: one product, no N x N x m array
    G = U @ V.T
    return np.sum(U ** 2, 1)[:, None] + np.sum(V ** 2, 1)[None, :] - 2.0 * G


def timed(f):
    """Shortest of REPEATS runs of f, and the value of the last run."""
    best = np.inf
    for _ in range(REPEATS):
        s = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - s)
    return best, out


def run(kind, m, N):
    g = decoder(kind, m)
    rng = np.random.default_rng([5, m, N])
    Za = rng.normal(size=(N, K))
    Zb = rng.normal(size=(N, K)) * 1.1 + 0.05
    t = {}
    t["decode"], (U, V) = timed(lambda: (g(Za), g(Zb)))
    t["cost_output"], Co = timed(lambda: output_cost(U, V))
    t["assign_output"], (i, j) = timed(lambda: linear_sum_assignment(Co))
    exact = float(np.sqrt(np.maximum(Co[i, j], 0.0).mean()))
    Co = None  # release the matrix before the latent route
    t["cost_latent"], Cl = timed(lambda: cdist(Za, Zb, "sqeuclidean"))
    t["assign_latent"], (i, j) = timed(lambda: linear_sum_assignment(Cl))
    Cl = None
    t["pair"], bound = timed(lambda: float(np.sqrt(np.sum((U[i] - V[j]) ** 2, 1).mean())))
    t_exact = t["decode"] + t["cost_output"] + t["assign_output"]
    t_bound = t["decode"] + t["cost_latent"] + t["assign_latent"] + t["pair"]
    return {"decoder": kind, "m": m, "N": N, "exact": exact, "bound": bound,
            "bound_over_exact": bound / exact,
            "seconds": {k: round(v, 4) for k, v in t.items()},
            "seconds_exact": round(t_exact, 3), "seconds_bound": round(t_bound, 3),
            "speedup_total": t_exact / t_bound,
            "speedup_cost_step": t["cost_output"] / (t["cost_latent"] + t["pair"]),
            "assignment_ratio": t["assign_latent"] / t["assign_output"],
            "assignment_share_exact": t["assign_output"] / t_exact,
            "cost_matrix_GB": 8.0 * N * N / 1e9,
            "decoded_samples_GB": 2 * 8.0 * N * m / 1e9}


def main():
    t0 = time.time()
    rows = []
    for kind in DECODERS:
        for m in M_GRID:
            for N in N_GRID:
                r = run(kind, m, N)
                rows.append(r)
                sec = r["seconds"]
                print(f"  {kind:<6} m={m:>6} N={N:>5}: cost {sec['cost_output']:7.2f}s vs "
                      f"{sec['cost_latent'] + sec['pair']:5.2f}s "
                      f"(x{r['speedup_cost_step']:.1f}); assign {sec['assign_output']:6.2f}s "
                      f"vs {sec['assign_latent']:6.2f}s; total x{r['speedup_total']:.2f}; "
                      f"bound/exact {r['bound_over_exact']:.3f}", flush=True)
    art.save("plan_pullback_cost.json", {
        "_definition": ("wall time of each step of the exact output-space W2 between "
                        "decoded samples and of the plan-pullback bound (the shortest of "
                        f"{REPEATS} runs), and their ratios, for two fixed random decoders "
                        "with latent dimension 16"),
        "latent_dim": K, "hidden": H, "threads": 4, "repeats": REPEATS,
        "cpu": art.processor_name(), "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
