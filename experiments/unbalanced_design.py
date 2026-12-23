"""More generated rows than real rows (Theorem 2, Section 5.3).

A generator can be sampled at will; real rows cannot. With n real and m = K n
generated rows the plug-in distance is the transport cost between empirical
measures of different sizes, computed exactly as an assignment problem on the
real rows repeated K times. For the seed-0 model of each of the four classes
of the trained-generator study, on its three cells, REPS replicates of: a
reference of n = N_REAL pool rows shared by the models, and max(KS) n rows of
each model, of which D^2 uses the first K n (nested sizes).

Reported per cell and pair of models: the standard deviation of the paired
difference D^2_A - D^2_B at every K, over its value at K = 1; the prediction

    ((Var(u_A - u_B) + (Var v_A + Var v_B) / K)
      / (Var(u_A - u_B) + Var v_A + Var v_B))^{1/2}

from the potentials at K = 1 (means over the replicates); the mean of every
D^2 at each K, which falls with K for every generator; and, from the stored
measurements of the trained-generator study, the factor by which the real
rows needed for a given minimum detectable difference fall, over all pairs of
distinct models at n = 4000.

Reads results/trained_generators_raw.json and the models and pools of
experiments/_cache (tools/reproduce.py --network builds them). Writes
results/unbalanced_design.json. About three minutes on 20 processes.
"""
from __future__ import annotations

import argparse
import time

import _artifacts as art
import _benchmarks as B
import _generators as G
import numpy as np
import trained_generators as T
from _parallel import run_tasks

N_REAL = 500
KS = (1, 2, 4)
KS_PREDICTED = (2, 4, 8)          # for the stored measurements
REPS = 100
MODELS = [(g, 0) for g in G.GENERATORS]
PAIRS = [(i, j) for i in range(len(MODELS)) for j in range(i + 1, len(MODELS))]
CELLS = ("letter:E1", "census-income:E1", "adult:E1")


def rep_task(task):
    tag, r = task
    import certgen as cg
    P = B.pool(tag)
    rng = np.random.default_rng([2010, T.crc(tag), r])
    X = P[rng.choice(len(P), N_REAL, replace=False)]
    d2, var_v, U = [], [], []
    for j, (g, s) in enumerate(MODELS):
        m = G.load(T.model_path(tag, g, s))
        Y = G.sample(m, max(KS) * N_REAL, np.random.default_rng([2011, T.crc(tag), r, j]))
        res = cg.w2_duals(X, Y[:N_REAL])
        row = [res.d2]
        for K in KS[1:]:
            row.append(cg.w2_squared(np.repeat(X, K, axis=0), Y[:K * N_REAL]))
        d2.append([float(f"{x:.10g}") for x in row])
        var_v.append(float(f"{res.v.var(ddof=1):.10g}"))
        U.append(res.u)
    return {"tag": tag, "rep": r, "d2": d2, "var_v": var_v,
            "var_udiff": [float(f"{(U[i] - U[j]).var(ddof=1):.10g}") for i, j in PAIRS]}


def saving(ref, gen, K):
    """Real rows at K = 1 over real rows at K for one minimum detectable
    difference: the ratio of the asymptotic variances (Theorem 2 (iii))."""
    return (ref + gen) / (ref + gen / K)


def stored_savings():
    """The predicted saving for every pair of distinct models of the study."""
    raw = art.load("trained_generators_raw.json")
    iu = np.triu_indices(len(T.MODELS), 1)
    out = []
    for tag in CELLS:
        reps = [x for x in raw["reps"] if x["tag"] == tag and x["n"] == max(T.N_GRID)]
        vv = np.mean([x["var_v"] for x in reps], 0)
        vu = np.mean([x["var_udiff"] for x in reps], 0)
        for k, (i, j) in enumerate(zip(*iu)):
            if T.MODELS[i][0] == T.MODELS[j][0] == "copula":
                continue            # one model
            out.append((vu[k], vv[i] + vv[j]))
    return np.array(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = [(tag, r) for tag in CELLS for r in range(a.reps)]
    raw = run_tasks(rep_task, tasks, a.workers, "unbalanced", 25)
    cells = []
    for tag in CELLS:
        rows = [x for x in raw if x["tag"] == tag]
        D = np.array([x["d2"] for x in rows])               # replicate, model, K
        vv = np.mean([x["var_v"] for x in rows], 0)
        vu = np.mean([x["var_udiff"] for x in rows], 0)
        pairs = []
        for k, (i, j) in enumerate(PAIRS):
            sd = (D[:, i] - D[:, j]).std(0, ddof=1)
            gen = vv[i] + vv[j]
            pairs.append({
                "pair": [MODELS[i][0], MODELS[j][0]], "sd": sd.tolist(),
                "sd_over_k1": (sd / sd[0]).tolist(),
                "predicted": [float(saving(vu[k], gen, K) ** -0.5) for K in KS],
                "reference_share": float(vu[k] / (vu[k] + gen))})
        cells.append({"tag": tag, "models": [m[0] for m in MODELS],
                      "mean_d2": D.mean(0).tolist(),
                      "se_d2": (D.std(0, ddof=1) / np.sqrt(len(D))).tolist(),
                      "share_of_replicates_not_above_k1":
                          (D[:, :, 1:] <= D[:, :, :1]).mean(0).tolist(),
                      "pairs": pairs})
    S = stored_savings()
    fac = {str(K): np.quantile(saving(S[:, 0], S[:, 1], K), [0.1, 0.5, 0.9]).tolist()
           for K in KS_PREDICTED}
    fac["limit"] = np.quantile((S[:, 0] + S[:, 1]) / S[:, 0], [0.1, 0.5, 0.9]).tolist()
    ratio = np.array([[p["sd_over_k1"][k] / p["predicted"][k] for k in range(1, len(KS))]
                      for c in cells for p in c["pairs"]])
    art.save("unbalanced_design.json", {
        "_definition": "spread of the paired difference and level of the distance with "
                       "m = K n generated rows against n real rows",
        "protocol": {"n_real": N_REAL, "ks": KS, "replicates": a.reps, "cells": CELLS,
                     "models": MODELS},
        "cells": cells,
        "observed_over_predicted": {str(K): {"median": float(np.median(ratio[:, k])),
                                             "min": float(ratio[:, k].min()),
                                             "max": float(ratio[:, k].max())}
                                    for k, K in enumerate(KS[1:])},
        "stored_saving_quantiles_10_50_90": fac, "stored_pairs": len(S),
        "elapsed_s": round(time.time() - t0, 1)})
    for c in cells:
        print(c["tag"], "mean D2 by K:", [[round(x, 3) for x in m] for m in c["mean_d2"]])
        for p in c["pairs"]:
            print("  ", p["pair"], "obs", np.round(p["sd_over_k1"], 2), "pred",
                  np.round(p["predicted"], 2), "ref share %.2f" % p["reference_share"])
    print("saving 10/50/90:", fac)


if __name__ == "__main__":
    main()
