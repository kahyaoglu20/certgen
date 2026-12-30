"""Training variance with the training rows resampled (Section 8.2, Appendix B.8).

The five seeds of each class of experiments/trained_generators.py share one
training split, so the training variance of that study is that of the seed
alone. Here the split varies as well: on census-income:E1 and adult:E1 (letter
has no rows for a second split) each class is trained on ten splits of 4000 rows
drawn at random from the rows outside the analysis pool, with two seeds per
split (one for the copula, whose fit is deterministic). Every model is compared
with the same 40 references of n = 1000 pool rows, with a fresh sample of 1000 rows
each. The variance is that of the debiased distance: the correction of every
model comes from its own floor, from ten pairs of its samples, and the noise of
the estimated floors is taken out (as in trained_generators.py).

With Y[k, s, r] the squared distance of seed s on split k in replicate r, the
expected mean squares of the nested design give the variance between splits, the
variance between seeds within a split, and their sum, the variance of training
once on a new sample; its ratio to the variance between seeds has a 90%
bootstrap interval over the splits.

more seeds  The two largest training variances of the first study on numeric
columns, those of the autoencoder on letter:E1 and adult:E1, rest on five seeds.
Ten further seeds are trained on the same split, and all fifteen are compared
with the same references: the variance between the first five and between the ten
others, and between the first five without the seed farthest from their median.

    python experiments/training_split.py [--workers K]

Needs torch (CPU). Reads the cached tables; keeps the models in
experiments/_cache/trained_splits. Writes results/training_split.json (about 3
processor hours).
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
from trained_generators import N_TRAIN, crc, training_rows  # noqa: E402

CELLS = ("census-income:E1", "adult:E1")
SPLITS, SEEDS, N_EVAL, REPS, CHUNK, BOOT = 10, 2, 1000, 40, 5, 4000
SELF_PAIRS = 10
MODELS = [(g, k, s) for g in G.GENERATORS for k in range(SPLITS)
          for s in range(1 if g == "copula" else SEEDS)]
MORE, MORE_SEEDS = ("letter:E1", "adult:E1"), 15       # the autoencoder, one split
DIR = os.path.join(B.CACHE, "trained_splits")


def model_path(tag, g, k, s):
    return os.path.join(DIR, tag.replace(":", "_"), f"{g}-{k}-{s}.npz")


def train_task(task):
    tag, g, k, s = task
    p = model_path(tag, g, k, s)
    if not os.path.exists(p):
        O = B.outside(tag)
        rows = np.random.default_rng([1823, crc(tag), k]).choice(len(O), N_TRAIN, replace=False)
        G.save(p, G.fit(g, O[rows], 100 * k + s))
    return True


def rep_task(task):
    tag, j, c0 = task
    m = G.load(model_path(tag, *MODELS[j]))
    P, out = B.pool(tag), []
    for r in range(c0, c0 + CHUNK):
        X = P[np.random.default_rng([1824, crc(tag), r]).choice(len(P), N_EVAL, replace=False)]
        out.append(F.fast_d2(X, G.sample(m, N_EVAL, np.random.default_rng([1825, crc(tag), r, j]))))
    return out


def more_path(tag, s):
    return os.path.join(DIR, tag.replace(":", "_"), f"vae-original-{s}.npz")


def more_train(task):
    tag, s = task
    if not os.path.exists(more_path(tag, s)):
        G.save(more_path(tag, s), G.fit("vae", training_rows(tag), s))
    return True


def more_rep(task):
    tag, s, c0 = task
    m, P, out = G.load(more_path(tag, s)), B.pool(tag), []
    for r in range(c0, c0 + CHUNK):
        X = P[np.random.default_rng([1824, crc(tag), r]).choice(len(P), N_EVAL, replace=False)]
        out.append(F.fast_d2(X, G.sample(m, N_EVAL, np.random.default_rng([1827, crc(tag), r, s]))))
    return out


def more_seeds(workers, phi_p):
    run_tasks(more_train, [(t, s) for t in MORE for s in range(MORE_SEEDS)], workers=workers,
              label="more seeds", progress_every=10)
    tasks = [(t, s, c) for t in MORE for s in range(MORE_SEEDS) for c in range(0, REPS, CHUNK)]
    res = run_tasks(more_rep, tasks, workers=workers)
    sp = run_tasks(self_task, [("more", t, s) for t in MORE for s in range(MORE_SEEDS)],
                   workers=workers)
    out = []
    for i, t in enumerate(MORE):
        corr, nv = corrections(phi_p[t], sp[i * MORE_SEEDS:(i + 1) * MORE_SEEDS])
        Y = np.array([[x for k, v in zip(tasks, res) if k[:2] == (t, s) for x in v]
                      for s in range(MORE_SEEDS)]) - corr[:, None]

        def var(rows):                                # between seeds, noise removed
            return components(Y[rows][:, None, :], nv[rows].mean())[0]
        m = Y.mean(1)
        far = int(np.argmax(np.abs(m[:5] - np.median(m[:5]))))
        samp = float(Y.var(1, ddof=1).mean())
        out.append({"cell": t, "gen": "vae", "means": np.round(m, 5).tolist(), "farthest": far,
                    "first_five": float(var(np.arange(5)) / samp),
                    "without_farthest": float(var(np.delete(np.arange(5), far)) / samp),
                    "ten_further": float(var(np.arange(5, MORE_SEEDS)) / samp),
                    "all": float(var(np.arange(MORE_SEEDS)) / samp)})
        print({k: v for k, v in out[-1].items() if k != "means"}, np.round(m, 3), flush=True)
    return out


def self_task(task):
    kind, tag, *m = task
    m = G.load(model_path(tag, *m) if kind == "split" else more_path(tag, *m))
    key = [1828, crc(tag), crc(repr(task))]
    v = []
    for k in range(SELF_PAIRS):
        rng = np.random.default_rng(key + [k])
        v.append(F.fast_d2(G.sample(m, N_EVAL, rng), G.sample(m, N_EVAL, rng)))
    return v


def corrections(phi_p, pairs):
    """Correction of every model and the variance of its estimate."""
    v = np.array(pairs)
    phi = v.mean(1)
    return np.sqrt(phi_p * phi), phi_p / (4 * phi) * v.var(1, ddof=1) / v.shape[1]


def components(Y, noise=0.0):
    """Variance between splits and between seeds within a split, Y[k, s, r];
    `noise` is the variance that the estimated corrections add to a model."""
    K, S, R = Y.shape
    m = Y.reshape(K * S, R)
    e = m - m.mean(1, keepdims=True) - m.mean(0) + m.mean()
    err = (e ** 2).sum() / ((K * S - 1) * (R - 1)) / R + noise  # of a model's mean
    mk = Y.mean(2)
    seed = mk.var(1, ddof=1).mean() if S > 1 else 0.0        # E = v_seed + err
    split = mk.mean(1).var(ddof=1)                           # E = v_split + (v_seed + err) / S
    v_seed = max(seed - err, 0.0) if S > 1 else 0.0
    v_split = max(split - (seed if S > 1 else err) / S, 0.0)
    return v_split, v_seed, err * R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    for t in set(CELLS + MORE):
        os.makedirs(os.path.join(DIR, t.replace(":", "_")), exist_ok=True)
        B.outside(t)
    tt = sorted(((t, *m) for t in CELLS for m in MODELS), key=lambda x: -G.GENERATORS.index(x[1]))
    run_tasks(train_task, tt, workers=a.workers, label="train", progress_every=20)
    tr = [(t, j, c) for t in CELLS for j in range(len(MODELS)) for c in range(0, REPS, CHUNK)]
    res = run_tasks(rep_task, tr, workers=a.workers, label="evaluate", progress_every=200)
    D = {t: np.zeros((len(MODELS), REPS)) for t in CELLS}
    for (t, j, c), v in zip(tr, res):
        D[t][j, c:c + CHUNK] = v
    rng, rows = np.random.default_rng(1826), []
    import certgen as cg
    phi_p = {t: cg.null_moments(B.pool(t), N_EVAL, n_draws=40, seed=crc(t)).phi2
             for t in dict.fromkeys(CELLS + MORE)}
    more = more_seeds(a.workers, phi_p)
    st = [("split", t, *m) for t in CELLS for m in MODELS]
    sp = run_tasks(self_task, st, workers=a.workers, label="floors", progress_every=70)
    noise = {}
    for i, t in enumerate(CELLS):
        corr, nv = corrections(phi_p[t], sp[i * len(MODELS):(i + 1) * len(MODELS)])
        D[t] = D[t] - corr[:, None]
        noise[t] = nv
    for t in CELLS:
        O = len(B.outside(t))
        for g in G.GENERATORS:
            S = 1 if g == "copula" else SEEDS
            js = [j for j, m in enumerate(MODELS) if m[0] == g]
            Y, nv = D[t][js].reshape(SPLITS, S, REPS), float(noise[t][js].mean())
            sp, se, _ = components(Y, nv)
            samp = float(Y.reshape(SPLITS * S, REPS).var(1, ddof=1).mean())
            row = {"cell": t, "gen": g, "var_split": float(sp), "var_seed": float(se),
                   "var_sampling": samp, "training_over_sampling": float((sp + se) / samp),
                   "seed_over_sampling": float(se / samp), "rows_outside": int(O),
                   "mean_debiased": float(Y.mean()), "floor_noise": nv}
            if S > 1 and se > 0:
                b = [components(Y[rng.integers(0, SPLITS, SPLITS)], nv) for _ in range(BOOT)]
                q = np.array([(x[0] + x[1]) / x[1] if x[1] > 0 else np.inf for x in b])
                row["total_over_seed"] = float((sp + se) / se)
                row["total_over_seed_ci90"] = [float(np.quantile(q, p, method="higher"))
                                               for p in (0.05, 0.95)]
            rows.append(row)
            print(f"  {t:<17} {g:<7} split {sp:.4g} seed {se:.4g} sampling {samp:.4g}  training/"
                  f"sampling {row['training_over_sampling']:.2f} (seed alone "
                  f"{row['seed_over_sampling']:.2f}) total/seed {row.get('total_over_seed')} "
                  f"{row.get('total_over_seed_ci90')}", flush=True)
    art.save("training_split.json", {
        "_definition": ("variance of the debiased distance of a trained generator between training "
                        "splits and between seeds within a split, against the sampling variance"),
        "splits": SPLITS, "seeds": SEEDS, "n_train": N_TRAIN, "n": N_EVAL, "replicates": REPS,
        "rows": rows, "more_seeds": more, "distances": {t: np.round(D[t], 6).tolist() for t in CELLS},
        "elapsed_s": round(time.time() - t0, 1)}, indent=None)


if __name__ == "__main__":
    main()
