"""Does the per-study standard error depend on which optimal potentials it uses?
(Section 5.2, Appendix B.9)

On finitely many points the optimal potentials need not be unique. The limit of
a paired difference is then not normal (Lemma 1 (iii)), and the variance that
certgen reads off one pair of potentials is one of several. This experiment
measures the second effect. Among the optimal potentials with v <= 0 there is a
greatest one, which `certgen.w2_duals(X, Y)` returns (up to a constant); with the
roles of the two samples exchanged it returns the one with the greatest u, at
the opposite end of the set. For every pair of distinct trained models of the sixteen cells of the two
studies, the per-study standard error is computed with both, on the same samples,
at n in {500, 1000, 2000} (6, 4 and 2 replicates). Reported per cell and size:
the median and the largest ratio of the larger to the smaller of the two, and the
median ratio of the end with the greatest u to the one in use.

    python experiments/potential_choice.py [--workers K]

Reads the cached tables and the trained models of experiments/_cache/trained.
Writes results/potential_choice.json (about 40 processor minutes).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import time  # noqa: E402

import _artifacts as art  # noqa: E402
import _benchmarks as B  # noqa: E402
import _fast_duals as F  # noqa: E402
import numpy as np  # noqa: E402
import trained_generators as T  # noqa: E402
import trained_generators_more as TM  # noqa: E402
from _parallel import run_tasks  # noqa: E402
from power_decomposition import IDENT, MODELS, PAIRS  # noqa: E402

PLAN = {500: 6, 1000: 4, 2000: 2}
UNITS = ["letter:E1", "census-income:E1", "adult:E1"] + list(TM.UNITS)


def block(task):
    """Standard errors of all pairs with both ends, for one unit, size and replicate."""
    unit, n, r = task
    rng = np.random.default_rng([1830, T.crc(unit), n, r])
    tags = TM.cells_of(unit)
    rows = rng.choice(len(B.pool(tags[0])), n, replace=False)
    out = {t: {"u": [], "v": [], "u2": [], "v2": []} for t in tags}
    for j in range(len(MODELS)):
        if unit in ("letter:E1", "census-income:E1", "adult:E1"):
            Y = {unit: T.G.sample(T.models(unit)[j], n, rng)}
        else:
            Y = TM.sample(unit, j, n, rng)
        for t in tags:
            X = B.pool(t)[rows]
            _, u, v = F.fast_duals(X, Y[t])
            _, v2, u2 = F.fast_duals(Y[t], X)
            for k, w in (("u", u), ("v", v), ("u2", u2), ("v2", v2)):
                out[t][k].append(w)
    a, b = PAIRS[~IDENT].T
    res = {}
    for t in tags:
        d = {k: np.array(w) for k, w in out[t].items()}
        se = [np.sqrt(((d[u][a] - d[u][b]).var(1, ddof=1) + d[v].var(1, ddof=1)[a]
                       + d[v].var(1, ddof=1)[b]) / n) for u, v in (("u", "v"), ("u2", "v2"))]
        res[t] = (se[1] / se[0]).tolist()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = sorted(((u, n, r) for u in UNITS for n, k in PLAN.items() for r in range(k)),
                   key=lambda t: -t[1])
    res = run_tasks(block, tasks, workers=a.workers, label="potentials", progress_every=30)
    rows = []
    for u in UNITS:
        for c in TM.cells_of(u):
            row = {"cell": c, "by_n": {}}
            for n in PLAN:
                q = np.array([x for t, o in zip(tasks, res) if t[:2] == (u, n) for x in o[c]])
                w = np.maximum(q, 1 / q)
                row["by_n"][str(n)] = {"median": float(np.median(w)), "max": float(w.max()),
                                       "median_signed": float(np.median(q)), "pairs": len(q)}
            rows.append(row)
            print(f"  {c:<22}", "  ".join(f"{n}: {v['median']:.4f} (max {v['max']:.3f})"
                                          for n, v in row["by_n"].items()), flush=True)
    art.save("potential_choice.json", {
        "_definition": ("ratio of the per-study standard errors of a paired difference computed "
                        "from optimal potentials at the two ends of their set, on the same samples"),
        "plan": {str(k): v for k, v in PLAN.items()}, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
