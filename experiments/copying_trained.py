"""The copying test on the training rows of the trained generators, and the test
against held-out rows (Sections 4.4, 8.2 and 8.3, Appendices B.5 and B.9).

The two studies of trained generators ran the copying test against rows that no
generator saw, as a negative control. The procedure of the manuscript asks for the
training rows. Here every trained generator of the sixteen cells is tested on them:

  reading    `certgen.leakage_test` with the 4000 training rows of the model and
             1000 generated rows, as the procedure prescribes;
  control    the same test on the same generated rows with 4000 rows of the
             evaluation pool, which the model never saw, in place of the training
             rows; a model that is flagged on both is close to the data and not to
             its training rows;
  held-out   `certgen.holdout_test`: the share of 4000 generated rows whose nearest
             row among the training rows and the same 4000 unseen rows is a training
             row, with its exact permutation p-value.

The operating characteristics of the held-out test are measured where the truth is
known, on the laws and the generators of leakage_test.py: 1500 training rows, 1500
held-out rows and 800 generated rows, at level 0.05 over 400 trials, beside
`leakage_test` on the same rows. Generators that copy nothing: fresh samples, samples
contracted towards the mean by 0.9 and 0.6, and samples of which half is contracted by
0.5. Copiers: a share of 2, 5, 10 or 25% of the rows copied from the training rows, or
every row a training row plus Gaussian noise of 0.25 or 0.5 times the median
nearest-neighbour distance; the 5% copier also with 4000 generated rows.

    python experiments/copying_trained.py [--workers K]

Reads the cached tables and the trained models of experiments/_cache/trained.
Writes results/copying_trained.json (about 1.5 processor hours).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import time  # noqa: E402

import _artifacts as art  # noqa: E402
import _benchmarks as B  # noqa: E402
import _generators as G  # noqa: E402
import _generators_mixed as GM  # noqa: E402
import numpy as np  # noqa: E402
import trained_generators as T  # noqa: E402
import trained_generators_more as TM  # noqa: E402
from _parallel import run_tasks  # noqa: E402
from leakage_test import law  # noqa: E402

FIRST = ("letter:E1", "census-income:E1", "adult:E1")
UNITS = list(FIRST) + list(TM.UNITS)
N_GEN, N_READ = 4000, 1000
TRAIN, HOLD, GEN, TRIALS, CHUNK = 1500, 1500, 800, 400, 50
SIM_LAWS = ("copula_d6", "corr_gaussian_d8", "cat6x5", "cat3x4_num3")
SCENARIOS = ([("fresh", 0.0), ("contracted", 0.9), ("contracted", 0.6), ("half", 0.5)]
             + [("copies", f) for f in (0.02, 0.05, 0.1, 0.25)]
             + [("perturbed", s) for s in (0.25, 0.5)] + [("copies, 4000 rows", 0.05)])


def training(unit):
    """{cell: the 4000 training rows} in every encoding of the unit."""
    if unit.endswith(":E1"):
        return {unit: T.training_rows(unit)}
    f, src = TM._train_file(unit), unit.split(":")[0]
    hot = GM.one_hot(f["codes"], list(f["levels"])) / np.sqrt(2.0)
    out = {}
    for e in TM.MIXED_ENC:          # the encodings share the ranks of every column
        num = np.column_stack([
            f[f"sorted_{e}"][np.searchsorted(f["sorted_E2oh"][:, j], f["num"][:, j]), j]
            for j in range(f["num"].shape[1])])
        out[f"{src}:{e}"] = np.column_stack([num, hot])
    assert np.array_equal(out[f"{src}:E2oh"][:, :f["num"].shape[1]], f["num"])
    return out


def generated(unit, j, rng):
    if unit in FIRST:
        return {unit: G.sample(T.models(unit)[j], N_GEN, rng)}
    return TM.sample(unit, j, N_GEN, rng)


def model_task(task):
    unit, j = task
    import certgen as cg
    A = training(unit)
    rng = np.random.default_rng([2120, T.crc(unit), j])
    rows = rng.choice(len(B.pool(next(iter(A)))), T.N_TRAIN, replace=False)
    out = []
    for c, Y in generated(unit, j, rng).items():
        U = B.pool(c)[rows]
        rec = {"cell": c, "gen": T.MODELS[j][0], "seed": T.MODELS[j][1]}
        for k, R in (("training", A[c]), ("unseen", U)):
            r = cg.leakage_test(R, Y[:N_READ], seed=j)
            rec[k] = {"reading": r.reading, "p_value": r.p_value,
                      "near_dup": r.dcr_frac_ratio, "overlap_gen": r.overlap_gen,
                      "overlap_held": r.overlap_null}
        rec["holdout"] = cg.holdout_test(A[c], U, Y, seed=j).to_dict()
        out.append(rec)
    return out


def sim_task(task):
    name, kind, value, c0 = task
    import certgen as cg
    from scipy.spatial import cKDTree
    out = []
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([2121, T.crc(name), T.crc(kind), int(1000 * value), t])
        X = law(name, TRAIN + HOLD, rng)
        st = cg.Standardizer().fit(X)
        X = st.transform(X)
        A, H = X[:TRAIN], X[TRAIN:]
        m = 4000 if kind == "copies, 4000 rows" else GEN
        Y = st.transform(law(name, m, rng))
        if kind == "contracted":
            Y = X.mean(0) + value * (Y - X.mean(0))
        elif kind == "half":
            Y[:m // 2] = X.mean(0) + value * (Y[:m // 2] - X.mean(0))
        elif kind.startswith("copies"):
            k = int(round(value * m))
            Y[:k] = A[rng.integers(0, TRAIN, k)]
        elif kind == "perturbed":
            nn = float(np.median(cKDTree(A).query(A, k=2)[0][:, 1]))
            Y = A[rng.integers(0, TRAIN, m)] + rng.normal(size=Y.shape) * value * nn
        h = cg.holdout_test(A, H, Y, seed=t)
        r = cg.leakage_test(A, Y, seed=t)
        out.append([h.p_value <= 0.05, r.p_value <= 0.05, h.copied_equivalent, h.share])
    return np.array(out, float).tolist()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    scen = [(w, *s) for w in SIM_LAWS for s in SCENARIOS]
    tasks = [(*s, c) for s in scen for c in range(0, TRIALS, CHUNK)]
    res = run_tasks(sim_task, tasks, workers=a.workers, label="simulation", progress_every=100)
    sim = []
    for s in scen:
        x = np.array([v for t, r in zip(tasks, res) if t[:3] == s for v in r])
        sim.append({"law": s[0], "kind": s[1], "value": s[2], "holdout_rate": float(x[:, 0].mean()),
                    "leakage_rate": float(x[:, 1].mean()),
                    "copied_equivalent_median": float(np.median(x[:, 2])),
                    "share_mean": float(x[:, 3].mean())})
        print("  {law:<17} {kind:<18} {value:<5} held-out {holdout_rate:.3f} leakage "
              "{leakage_rate:.3f} equivalent {copied_equivalent_median:.3f}".format(**sim[-1]),
              flush=True)
    mt = [(u, j) for u in sorted(UNITS, key=lambda u: "census" not in u)
          for j in range(len(T.MODELS))]
    rows = [r for o in run_tasks(model_task, mt, workers=a.workers, label="models",
                                 progress_every=40) for r in o]
    order = [c for u in UNITS for c in TM.cells_of(u)]
    rows.sort(key=lambda r: (order.index(r["cell"]), G.GENERATORS.index(r["gen"]), r["seed"]))
    for c in order:
        for g in G.GENERATORS:
            v = [r for r in rows if (r["cell"], r["gen"]) == (c, g)]
            h = [r["holdout"] for r in v]
            print(f"  {c:<22} {g:<7} {[r['training']['reading'] for r in v]} "
                  f"share {min(x['share'] for x in h):.3f}-{max(x['share'] for x in h):.3f} "
                  f"p<=.05: {sum(x['p_value'] <= 0.05 for x in h)}", flush=True)
    art.save("copying_trained.json", {
        "_definition": ("the copying test on the training rows of every trained generator, the same "
                        "test on unseen rows, and the exact test of training against held-out rows"),
        "n_train": T.N_TRAIN, "n_generated": N_GEN, "n_reading": N_READ, "models": rows,
        "simulation": {"n_train": TRAIN, "n_holdout": HOLD, "n_generated": GEN, "trials": TRIALS,
                       "rows": sim},
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
