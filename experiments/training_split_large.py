"""Training variance with the training rows resampled, at n = 4000 (Section 8.2,
Appendix B.8).

training_split.py measures the variance between training splits at n = 1000. The
sampling variance falls with n and the training variance does not, so the ratio at the
size of the study is larger. For the two classes in which the split adds to the seed,
the mixture and the diffusion model, the twenty models of training_split.py on
census-income:E1 and on adult:E1 are compared here with the same 20 references of
n = 4000 pool rows, each with a fresh sample, and the variance components of the
debiased distance are computed as there, with the floor of every model from five pairs
of its samples. A reference takes a quarter of the pool, which lowers the reference part
of the sampling variance by the factor 1 - n / N; the ratios are also given with that part
restored, from the two-way decomposition of the same distances.

    python experiments/training_split_large.py [--workers K]

Reads the cached tables and the models of experiments/_cache/trained_splits (run
training_split.py first). Writes results/training_split_large.json (about 3 processor
hours).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import time  # noqa: E402

import _artifacts as art  # noqa: E402
import _benchmarks as B  # noqa: E402
import _fast_duals as F  # noqa: E402
import _generators as G  # noqa: E402
import numpy as np  # noqa: E402
from _parallel import run_tasks  # noqa: E402
from trained_generators import anova_two_way, crc  # noqa: E402
from training_split import CELLS, SEEDS, SPLITS, components, corrections, model_path  # noqa: E402

GENS, N_EVAL, REPS, CHUNK, SELF_PAIRS, BOOT = ("gmm", "ddpm"), 4000, 20, 2, 5, 4000
MODELS = [(g, k, s) for g in GENS for k in range(SPLITS) for s in range(SEEDS)]


def rep_task(task):
    tag, j, c0 = task
    m, P, out = G.load(model_path(tag, *MODELS[j])), B.pool(tag), []
    for r in range(c0, c0 + CHUNK):
        X = P[np.random.default_rng([2130, crc(tag), r]).choice(len(P), N_EVAL, replace=False)]
        out.append(F.fast_d2(X, G.sample(m, N_EVAL, np.random.default_rng([2131, crc(tag), r, j]))))
    return out


def self_task(task):
    tag, j, k = task
    m, rng = G.load(model_path(tag, *MODELS[j])), np.random.default_rng([2132, crc(task[0]), j, k])
    return F.fast_d2(G.sample(m, N_EVAL, rng), G.sample(m, N_EVAL, rng))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    for t in CELLS:
        for m in MODELS:
            if not os.path.exists(model_path(t, *m)):
                raise SystemExit("run experiments/training_split.py first: it trains the models")
    nj = len(MODELS)
    tr = [(t, j, c) for c in range(0, REPS, CHUNK) for t in CELLS for j in range(nj)]
    res = run_tasks(rep_task, tr, workers=a.workers, label="evaluate", progress_every=100)
    D = {t: np.zeros((nj, REPS)) for t in CELLS}
    for (t, j, c), v in zip(tr, res):
        D[t][j, c:c + CHUNK] = v
    st = [(t, j, k) for t in CELLS for j in range(nj) for k in range(SELF_PAIRS)]
    sp = np.array(run_tasks(self_task, st, workers=a.workers, label="floors", progress_every=100)
                  ).reshape(len(CELLS), nj, SELF_PAIRS)
    phi = {(d["tag"], d["n"]): d["phi2"] for d in art.load("trained_generators_raw.json")["design"]
           if d["kind"] == "floor"}
    rng, rows, f = np.random.default_rng(2133), [], N_EVAL / B.POOL_ROWS
    for i, t in enumerate(CELLS):
        corr, nv = corrections(phi[t, N_EVAL], sp[i])
        Y = D[t] - corr[:, None]
        for g in GENS:
            js = [j for j, m in enumerate(MODELS) if m[0] == g]
            y, noise = Y[js].reshape(SPLITS, SEEDS, REPS), float(nv[js].mean())
            split, seed, _ = components(y, noise)
            samp = float(Y[js].var(1, ddof=1).mean())
            two = anova_two_way(D[t][js].T)
            whole = two["var_ref"] / (1 - f) + two["var_err"]
            b = np.array([sum(components(y[rng.integers(0, SPLITS, SPLITS)], noise)[:2])
                          for _ in range(BOOT)]) / samp
            rows.append({"cell": t, "gen": g, "var_split": float(split), "var_seed": float(seed),
                         "var_sampling": samp, "split_over_sampling": float(split / samp),
                         "seed_over_sampling": float(seed / samp),
                         "training_over_sampling": float((split + seed) / samp),
                         "training_over_sampling_ci90": [float(q) for q in np.quantile(b, (.05, .95))],
                         "restored_over_observed": float((two["var_ref"] + two["var_err"]) / whole),
                         "mean_debiased": float(Y[js].mean()), "floor_noise": noise})
            print("  {cell:<17} {gen:<5} split {split_over_sampling:.3f} seed {seed_over_sampling:.3f} "
                  "both {training_over_sampling:.3f} {training_over_sampling_ci90} pool factor "
                  "{restored_over_observed:.3f}".format(**rows[-1]), flush=True)
    art.save("training_split_large.json", {
        "_definition": ("variance of the debiased distance between training splits and between seeds "
                        "at n = 4000, against the sampling variance"),
        "splits": SPLITS, "seeds": SEEDS, "n": N_EVAL, "replicates": REPS, "self_pairs": SELF_PAIRS,
        "rows": rows, "distances": {t: np.round(D[t], 6).tolist() for t in CELLS},
        "elapsed_s": round(time.time() - t0, 1)}, indent=None)


if __name__ == "__main__":
    main()
