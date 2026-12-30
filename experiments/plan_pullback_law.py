"""The plan-pullback bound for the law of the decoder (Appendix D.3).

The bound of `certgen.plan_pullback_direct` compares N observations with M = K N decoded
draws. W2^2 is convex, so the mean over the draws of the squared distance to their
empirical measure, and with it the mean of the squared bound, is an upper bound on
W2^2(Ups_N, g#Sigma), the distance to the law of the decoder itself: no sampling term is
left, and no Lipschitz constant is needed. This experiment measures the price. For the
six autoencoders of plan_pullback_vae.py (trained again in the same way), 400 held-out
images and K in {1, 2, 4}, 20 independent sets of K N prior draws give the mean of the
squared bound and of the squared exact distance. Reported: the square roots of both means;
the bound over the exact distance; the standard error of the mean of the squared bound,
relative to it; and the bound over the best value available for the distance to the law,
the exact mean at K = 4.

    python experiments/plan_pullback_law.py

Needs torch (CPU). Writes results/plan_pullback_law.json (about 10 minutes).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import time  # noqa: E402

import _artifacts as art  # noqa: E402
import certgen as cg  # noqa: E402
import numpy as np  # noqa: E402
from plan_pullback_vae import ARCHS, N_EVAL, TRAIN_SEEDS, load_digits_std, train_vae  # noqa: E402

KS, DRAWS = (1, 2, 4), 20


def main():
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    Xtr, Xte = load_digits_std()
    cells = []
    for arch, (d_lat, hidden) in ARCHS.items():
        for ts in TRAIN_SEEDS:
            enc, dec, _ = train_vae(torch, Xtr, d_lat, hidden, ts)

            def decode(Z, dec=dec):
                with torch.no_grad():
                    return dec(torch.tensor(Z, dtype=torch.float32)).numpy().astype(float)
            with torch.no_grad():
                Z = enc(torch.tensor(Xte, dtype=torch.float32))[:, :d_lat].numpy().astype(float)
            rng = np.random.default_rng([2150, ts, d_lat])
            pick = rng.choice(len(Z), N_EVAL, replace=False)
            rec = {"arch": arch, "train_seed": ts, "by_k": {}}
            for K in KS:
                v = []
                for _ in range(DRAWS):
                    r = cg.plan_pullback_direct(Xte[pick], Z[pick],
                                                rng.normal(size=(K * N_EVAL, d_lat)), decode)
                    assert r.ppc_bound >= r.exact_w2_output - 1e-9
                    v.append((r.ppc_bound ** 2, r.exact_w2_output ** 2))
                v = np.array(v)
                m = v.mean(0)
                rec["by_k"][str(K)] = {
                    "bound": float(np.sqrt(m[0])), "exact": float(np.sqrt(m[1])),
                    "bound_over_exact": float(np.sqrt(m[0] / m[1])),
                    "relative_se_of_squared_bound": float(v[:, 0].std(ddof=1) / np.sqrt(DRAWS) / m[0])}
            best = rec["by_k"][str(KS[-1])]["exact"]
            for K in KS:
                rec["by_k"][str(K)]["bound_over_best"] = rec["by_k"][str(K)]["bound"] / best
            cells.append(rec)
            print(f"  {arch:<16} {ts} " + "  ".join(
                f"K={k}: {x['bound']:.3f} / {x['exact']:.3f} = {x['bound_over_exact']:.3f}, over best "
                f"{x['bound_over_best']:.3f}, rel se {x['relative_se_of_squared_bound']:.4f}"
                for k, x in rec["by_k"].items()), flush=True)
    art.save("plan_pullback_law.json", {
        "_definition": ("the plan-pullback bound averaged over independent prior draws, an upper "
                        "bound on the distance between the observations and the law of the decoder"),
        "n": N_EVAL, "k": list(KS), "draws": DRAWS, "cells": cells,
        "torch": torch.__version__, "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
