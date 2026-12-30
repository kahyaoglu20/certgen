"""The study of trained generators on thirteen further cells (Section 8.3).

trained_generators.py validates the design step on three tables and on numeric
columns only. This study repeats it on the other tables that its selection
rule found eligible and on tables with categorical columns. The protocol below
was fixed, and its digest recorded, before any generator of the study was
trained.

Cells     numeric: covertype:E1, electricity:E1, higgs:E1, MiniBooNE:E1 and
          shuttle:E1, the eligible cells of trained_generators.py that it did
          not use. Mixed: the four tables with categorical columns (adult,
          bank-marketing, census-income, electricity), all columns, each read
          in two encodings: E2oh of the benchmark study (standardised numeric
          columns and scaled one-hot indicators) and E2roh, the same with the
          numeric columns in normal scores. The generators work on ranks and
          codes, so one set of trained models serves both encodings, and the
          two readings of a table differ in the tails of the numeric columns
          and in nothing else.
Models    numeric cells: the four generators of _generators.py; mixed tables:
          their counterparts of _generators_mixed.py. Seeds 0-4; 4000 training
          rows outside the analysis pool; the copula's copies are one model.
Design    as in trained_generators.py: the spread of two T1 samples at n0 = 500
          (40 replicates), extrapolated by n^{-1/2}.
Study     n in {500, 1000, 2000}, 40 replicates, a fresh reference of n pool rows
          shared by the 20 models of a table and, in the mixed tables, by both
          encodings. The size 4000 of trained_generators.py is left out: an
          exact distance there takes 5 to 25 seconds, and the sizes kept test
          the same extrapolation over a factor of four.
Outcomes  (A) Primary, for every cell: the mean observed power of the
          half-evaluations whose mean difference lies in [0.8, 1.25) MDD(n),
          against the 0.80 of the design. The rule is called calibrated on a
          cell when it lies in [0.70, 0.90], and the cell is called undecided
          with fewer than 20 such half-evaluations. Expected: calibration
          mostly on the cells that certgen.tail_diagnostic does not flag.
          (B) Whether categorical columns matter by themselves: outcome (A) on
          the E2roh cells, whose numeric columns have no heavy tails.
          (C) Confirmatory, for the exploratory finding of
          trained_generators.py: sizing from the potentials of the trained
          models, averaged over ten replicates at n0, gives a smaller mean
          absolute error of the predicted power than the T1 pilot, over all
          cells together and in more than half of them.
          (D) Reported: the spread against its prediction, the level on
          identical copies, training against sampling variance, the
          permutation test (n = 1000, 99 permutations) and the copying test
          against rows no generator saw.
          The three cells of trained_generators.py are re-analysed at the same
          three sizes from their stored measurements for comparison. Every cell
          is reported, whatever the outcome.

    python experiments/trained_generators_more.py [--workers K] [--analyse]

Added after the outcomes were seen, and exploratory: `decomposition` separates
the error of the design into that of the T1 proxy at n0 (the spread of the
trained pairs at 500 over the pilot's) and that of the extrapolation (their
spread at 2000 over half their spread at 500), and gives outcome (A) with the
threshold set by the potentials of the trained models, averaged over ten
replicates at n0, for the sizes above n0.

Reads the OpenML tables through scikit-learn's cache, results/
trained_generators.json (the eligible cells) and trained_generators_raw.json.
Writes models to experiments/_cache/trained, the raw measurements to
results/trained_generators_more_raw.json (resumable) and the analysis to
results/trained_generators_more.json. About 15 processor hours with the
compiled solver of _fast_duals.py (numba).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import _artifacts as art  # noqa: E402
import _benchmarks as B  # noqa: E402
import _fast_duals as F  # noqa: E402
import _generators as G  # noqa: E402
import _generators_mixed as GM  # noqa: E402
import numpy as np  # noqa: E402
import trained_generators as T  # noqa: E402
from _parallel import iter_tasks  # noqa: E402

NUMERIC = ("covertype", "electricity", "higgs", "MiniBooNE", "shuttle")
MIXED = ("adult", "bank-marketing", "census-income", "electricity")
MIXED_ENC = ("E2oh", "E2roh")
UNITS = [f"{s}:E1" for s in NUMERIC] + [f"{s}:mixed" for s in MIXED]
N_GRID = (500, 1000, 2000)
MODELS, REPS, N0 = T.MODELS, T.REPS, T.N0
RAW, OUT = "trained_generators_more_raw.json", "trained_generators_more.json"
PARTIAL = os.path.join(B.CACHE, "trained_generators_more_partial.json")
EVAL_N, EVAL_PERM = T.EVAL_N, T.EVAL_PERM
CALIBRATED, MIN_HALVES = (0.70, 0.90), 20


def cells_of(unit):
    s, e = unit.split(":")
    return [unit] if e == "E1" else [f"{s}:{x}" for x in MIXED_ENC]


CELLS = [c for u in UNITS for c in cells_of(u)]


def protocol_digest():
    """Digest of the protocol: the text above, up to the usage, and the settings
    it names. The title recorded before the run miscounted the thirteen cells
    as twelve; the digest is that of the recorded wording."""
    text = __doc__.split("    python experiments/")[0].replace(
        "thirteen further cells", "twelve further cells") + repr((UNITS, N_GRID, MODELS, REPS, N0, EVAL_N, EVAL_PERM, CALIBRATED,
                           MIN_HALVES, T.NEAR, G.VAE, G.DDPM, G.GMM_COMPONENTS, GM.PSEUDO))
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------ caches

def prepare():
    """Pools, column blocks and training rows of the mixed cells."""
    import certgen as cg
    for s in MIXED:
        train = os.path.join(B.CACHE, f"{s}_mixed.train.npz")
        if os.path.exists(train):
            continue
        t = B.Table(s)
        k = len(t.num_cols)
        rng = np.random.default_rng([1817, T.crc(f"{s}:mixed")])
        rows = rng.choice(t.outside, T.N_TRAIN, replace=False)
        codes = np.column_stack(t.codes).astype(int)
        tr = {"E2oh": cg.Standardizer().fit(t.num[t.pool]).transform(t.num[rows]),
              "E2roh": cg.NormalScoreTransformer().fit(t.num[t.pool]).transform(t.num[rows])}
        hot = GM.one_hot(codes[t.pool], t.levels) / np.sqrt(2.0)
        off = GM._offsets(t.levels)
        blocks = [[j] for j in range(k)] + [list(range(k + a, k + b))
                                            for a, b in zip(off[:-1], off[1:])]
        num = {"E2oh": cg.Standardizer().fit_transform(t.num[t.pool]),
               "E2roh": cg.NormalScoreTransformer().fit_transform(t.num[t.pool])}
        for e in MIXED_ENC:
            tag = f"{s}:{e}"
            P = np.column_stack([num[e], hot])
            if e == "E2oh" and os.path.exists(B._path(tag, "pool")):
                assert np.array_equal(np.load(B._path(tag, "pool")), P)
            np.save(B._path(tag, "pool"), P)
            with open(os.path.join(B.CACHE, f"{tag.replace(':', '_')}.blocks.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(blocks, fh)
        np.savez(train, num=tr["E2oh"], codes=codes[rows], levels=np.array(t.levels),
                 **{f"sorted_{e}": np.sort(tr[e], axis=0) for e in MIXED_ENC})


def _train_file(unit):
    return np.load(os.path.join(B.CACHE, unit.replace(":", "_") + ".train.npz"))


def model_path(unit, g, s):
    return T.model_path(unit, g, s)


_LOADED, _SORTED = {}, {}


def models(unit):
    if unit not in _LOADED:
        _LOADED[unit] = [G.load(model_path(unit, g, s)) for g, s in MODELS]
        if unit.endswith(":mixed"):
            f = _train_file(unit)
            _SORTED[unit] = {e: f[f"sorted_{e}"] for e in MIXED_ENC}
    return _LOADED[unit]


def sample(unit, j, n, rng):
    """{cell: n rows of model j} in every encoding of the unit."""
    m = models(unit)[j]
    if unit.endswith(":E1"):
        return {unit: G.sample(m, n, rng)}
    idx, codes = GM.sample(m, n, rng)
    hot = GM.one_hot(codes, m["levels"]) / np.sqrt(2.0)
    src = unit.split(":")[0]
    return {f"{src}:{e}": np.column_stack([np.take_along_axis(_SORTED[unit][e], idx, 0), hot])
            for e in MIXED_ENC}


# ------------------------------------------------------------------- tasks

def train_task(task):
    unit, g, s = task
    path = model_path(unit, g, s)
    if not os.path.exists(path):
        if unit.endswith(":E1"):
            m = G.fit(g, T.training_rows(unit), s)
        else:
            f = _train_file(unit)
            m = GM.fit(g, f["num"], f["codes"], f["levels"], s)
        G.save(path, m)
    m = G.load(path)
    return [{"tag": c, "gen": g, "seed": s, "train_seconds": float(m["train_seconds"]),
             "final_loss": float(m["final_loss"]) if "final_loss" in m else None,
             "converged": bool(m["converged"]) if "converged" in m else None}
            for c in cells_of(unit)]


def design_task(task):
    tag, kind, n = task
    import certgen as cg
    P = B.pool(tag)
    if kind == "floor":
        nm = cg.null_moments(P, n, n_draws=40, seed=T.crc(tag) + n)
        return [{"tag": tag, "kind": kind, "n": n, "phi2": nm.phi2, "sd_d2": nm.sd_d2,
                 "se_phi2": nm.se_phi2}]
    blocks = B.column_blocks(tag)
    mu, S = P.mean(0), np.cov(P, rowvar=False)
    rng = np.random.default_rng([1818, T.crc(tag), n, T.crc(kind)])
    diffs = []
    for _ in range(T.PILOT_REPS):
        X = P[rng.choice(len(P), n, replace=False)]
        A = B.t1_blocks(P, n, rng, blocks)
        Q = (B.t1_blocks(P, n, rng, blocks) if kind == "T1-T1"
             else rng.multivariate_normal(mu, S, size=n))
        diffs.append(F.fast_d2(X, A) - F.fast_d2(X, Q))
    return [{"tag": tag, "kind": kind, "n": n, "sd_pair": float(np.std(diffs, ddof=1)),
             "mean_diff": float(np.mean(diffs))}]


def self_task(task):
    unit, j, n = task
    vals = {c: [] for c in cells_of(unit)}
    for k in range(T.SELF_PAIRS):
        rng = np.random.default_rng([1819, T.crc(unit), j, n, k])
        a, b = sample(unit, j, n, rng), sample(unit, j, n, rng)
        for c in vals:
            vals[c].append(F.fast_d2(a[c], b[c]))
    return [{"tag": c, "model": j, "n": n, "d2": v} for c, v in vals.items()]


def scale_task(task):
    unit, j = task
    import certgen as cg
    Y = sample(unit, j, T.SCALE_ROWS, np.random.default_rng([1822, T.crc(unit), j]))
    return [{"tag": c, "model": j, "tau2": cg.total_variance(y)} for c, y in Y.items()]


def rep_task(task):
    unit, n, r = task
    tags = cells_of(unit)
    rng = np.random.default_rng([1820, T.crc(unit), n, r])
    rows = rng.choice(len(B.pool(tags[0])), n, replace=False)
    X = {c: B.pool(c)[rows] for c in tags}
    d2, vv, U = ({c: [] for c in tags} for _ in range(3))
    for j in range(len(MODELS)):
        Y = sample(unit, j, n, np.random.default_rng([1821, T.crc(unit), n, r, j]))
        for c in tags:
            d, u, v = F.fast_duals(X[c], Y[c])
            d2[c].append(d)
            vv[c].append(float(np.var(v)))
            U[c].append(u - u.mean())
    out = []
    iu = np.triu_indices(len(MODELS), 1)
    for c in tags:
        A = np.array(U[c])
        C = A @ A.T / n
        vu = np.diag(C)[iu[0]] + np.diag(C)[iu[1]] - 2 * C[iu]
        out.append({"tag": c, "n": n, "rep": r, "d2": T._compact(d2[c]),
                    "var_v": T._compact(vv[c]), "var_udiff": T._compact(vu)})
    return out


def eval_task(task):
    unit, j = task
    import certgen as cg
    from scipy.spatial.distance import cdist
    n = EVAL_N
    rng = np.random.default_rng([1824, T.crc(unit), j])
    tags = cells_of(unit)
    rows = rng.choice(len(B.pool(tags[0])), n, replace=False)
    perms = [rng.permutation(2 * n) for _ in range(EVAL_PERM)]
    out = []
    for c, Y in sample(unit, j, n, rng).items():
        P = B.pool(c)
        Z = np.vstack([P[rows], Y])
        C = cdist(Z, Z, "sqeuclidean")

        def stat(p):
            D = C[np.ix_(p[:n], p[n:])]
            x, _ = F.fast_assignment(D)
            return float(D[np.arange(n), x].mean())
        obs = stat(np.arange(2 * n))
        null = np.array([stat(p) for p in perms])
        leak = cg.leakage_test(P, Y, seed=j)
        out.append({"tag": c, "model": j, "gen": MODELS[j][0], "seed": MODELS[j][1], "report": {
            "p_hi": float((1 + (null >= obs).sum()) / (EVAL_PERM + 1)),
            "p_lo": float((1 + (null <= obs).sum()) / (EVAL_PERM + 1)),
            "leakage": {"suspected": bool(leak.suspected), "p_value": float(leak.p_value),
                        "dcr_frac_ratio": float(leak.dcr_frac_ratio)}}})
    return out


STAGES = [
    ("train", train_task, [(u, g, s) for g in reversed(G.GENERATORS) for u in reversed(UNITS)
                           for s in T.SEEDS]),
    ("design", design_task, [(c, k, n) for n in reversed(N_GRID) for c in CELLS
                             for k in ("T1-T1", "T1-T2", "floor")]),
    ("self", self_task, [(u, j, n) for n in reversed(N_GRID)
                         for j in reversed(range(len(MODELS))) for u in reversed(UNITS)]),
    ("reps", rep_task, [(u, n, r) for n in reversed(N_GRID) for u in reversed(UNITS)
                        for r in range(REPS)]),
    ("scale", scale_task, [(u, j) for j in reversed(range(len(MODELS))) for u in UNITS]),
    ("evaluate", eval_task, [(u, j) for u in reversed(UNITS) for j in range(len(MODELS))]),
]


def run_stage(name, fn, tasks, raw, workers):
    """Resumable: finished tasks are kept in a partial file in the cache."""
    part = {}
    if os.path.exists(PARTIAL):
        with open(PARTIAL, encoding="utf-8") as fh:
            part = json.load(fh)
    done = part.setdefault(name, {})
    todo = [t for t in tasks if json.dumps(t) not in done]
    print(f"stage {name}: {len(todo)} of {len(tasks)} tasks", flush=True)
    last = time.time()

    def store():
        with open(PARTIAL + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(part, fh)
        os.replace(PARTIAL + ".tmp", PARTIAL)
    for i, res in iter_tasks(fn, todo, workers, name, progress_every=max(1, len(todo) // 8)):
        done[json.dumps(todo[i])] = res
        if time.time() - last > 60:
            store()
            last = time.time()
    store()
    raw[name] = [x for t in tasks for x in done[json.dumps(t)]]


# ---------------------------------------------------------------- analysis

def analyse_cells(raw, cells):
    """trained_generators.analyse at the sizes of this study, with the primary
    outcome and the second-stage errors of every cell."""
    T.N_GRID = N_GRID
    raw = {k: ([r for r in v if r["tag"] in cells] if isinstance(v, list) and v
               and isinstance(v[0], dict) else v) for k, v in raw.items()}
    out = T.analyse(raw, list(cells), None)
    for c in cells:
        s = T.second_stage(raw, [c], out)["mean_abs_power_error"]
        out["cells"][c]["second_stage"] = s
    return out


def decomposition(raw, group, cells):
    """Exploratory; see the end of the docstring."""
    import itertools
    allp = list(itertools.combinations(range(len(MODELS)), 2))
    keep = [k for k, (a, b) in enumerate(allp)
            if not MODELS[a][0] == MODELS[b][0] == "copula"]
    a, b = np.array([allp[k] for k in keep]).T
    out = {}
    for c in cells:
        D = {}
        for n in N_GRID:
            rs = sorted((r for r in raw["reps"] if r["tag"] == c and r["n"] == n),
                        key=lambda r: r["rep"])
            D[n] = [np.array([r[k] for r in rs]) for k in ("d2", "var_v", "var_udiff")]
        E = {n: D[n][0][:, a] - D[n][0][:, b] for n in N_GRID}
        W = {n: D[n][2][:, keep] + D[n][1][:, a] + D[n][1][:, b] for n in N_GRID}
        sd = {n: E[n].std(0, ddof=1) for n in N_GRID}
        top = N_GRID[-1]
        w0 = W[N0][:10].mean(0)
        power = []
        for n in N_GRID[1:]:
            rej = np.abs(E[n]) > T.Z_A * np.sqrt(W[n] / n)
            for h in (0, 1):
                fit = np.arange(REPS) % 2 == h
                q = np.abs(E[n][fit].mean(0)) / (T.MULT * np.sqrt(w0 / n))
                power += rej[~fit].mean(0)[(q >= T.NEAR[0]) & (q < T.NEAR[1])].tolist()
        out[c] = {
            "proxy": float(np.median(sd[N0]) / group["cells"][c]["design"][str(N0)]["s_pred"]),
            "extrapolation": float(np.median(sd[top] / (sd[N0] * np.sqrt(N0 / top)))),
            "models_pilot": float(np.median(sd[top] / np.sqrt(w0 / top))),
            "near_half_evaluations": len(power),
            "near_observed": float(np.mean(power)) if power else None}
    return out


def outcomes(group, cells):
    import certgen as cg
    near = group["summary"]["near_threshold"]["by_cell"]
    rows = []
    for c in cells:
        k, w = near[c]["half_evaluations"], near[c]
        td = cg.tail_diagnostic(B.pool(c), numeric="all")
        P = [p for p in group["cells"][c]["pairs"] if p["type"] != "identical"]
        ident = [p for p in group["cells"][c]["pairs"] if p["type"] == "identical"]
        M = T.MULT
        s = {str(n): group["cells"][c]["design"][str(n)]["s_pred"] for n in N_GRID}
        near_pairs = {(p["a"], p["b"]) for p in P
                      if T.NEAR[0] <= abs(p["mean"]) / (M * s[str(p["n"])]) < T.NEAR[1]}
        rows.append({
            "cell": c, "tail_flagged": bool(td["flags"]), "hill": td["hill_index"],
            "top_share": td["max_top_share"], "half_evaluations": k, "pairs": len(near_pairs),
            "predicted": w["mean_predicted_power"] if k else None,
            "observed": w["mean_observed_power"] if k else None,
            "verdict": ("undecided" if k < MIN_HALVES else "calibrated"
                        if CALIBRATED[0] <= w["mean_observed_power"] <= CALIBRATED[1]
                        else "low" if w["mean_observed_power"] < CALIBRATED[0] else "high"),
            "sd_obs_over_pred_median": float(np.median([p["sd_obs_over_pred"] for p in P])),
            "size_identical": sum(p["rejections"] for p in ident) / (len(ident) * REPS),
            "power_error": group["cells"][c]["second_stage"],
            "sign_flips": group["cells"][c]["corrected"]["sign_stability"]["flips_between_two_sizes"],
            "distinguished": int(sum(e["report"]["p_hi"] <= 0.05
                                     for e in group["cells"][c]["evaluate"]))})
    return rows


def analyse(raw):
    res = {}
    for u in UNITS:
        for c in cells_of(u):
            T._LOADED[c] = models(u)
    old = art.load("trained_generators_raw.json")
    old = {k: ([r for r in v if r.get("n") in (None, *N_GRID)] if isinstance(v, list)
               and v and isinstance(v[0], dict) else v) for k, v in old.items()}
    groups = {"original": (old, old["cells"]),
              "numeric": (raw, [f"{s}:E1" for s in NUMERIC]),
              "mixed_E2oh": (raw, [f"{s}:E2oh" for s in MIXED]),
              "mixed_E2roh": (raw, [f"{s}:E2roh" for s in MIXED])}
    rows = []
    for g, (r, cells) in groups.items():
        a = analyse_cells(r, cells)
        o = outcomes(a, cells)
        dec = decomposition(r, a, cells)
        for x in o:
            x["decomposition"] = dec[x["cell"]]
        rows += [{"group": g, **x} for x in o]
        slim = {c: {"design": a["cells"][c]["design"], "classes": {
            k: v[str(N_GRID[-1])] for k, v in a["cells"][c]["classes"].items()},
            "debiased": a["cells"][c]["corrected"]["classes"],
            "class_comparisons": a["cells"][c]["class_comparisons"]} for c in cells}
        res[g] = {"cells": slim, "summary": a["summary"]}
    new = [r for r in rows if r["group"] != "original"]
    err = {k: float(np.mean([r["power_error"][k] for r in new])) for k in new[0]["power_error"]}
    better = [r["cell"] for r in new
              if r["power_error"]["potentials_10"] < r["power_error"]["pilot_T1"]]

    def tally(sel):
        v = [r["verdict"] for r in sel]
        return {k: v.count(k) for k in ("calibrated", "low", "high", "undecided")}
    return {"outcomes": rows, "groups": res,
            "A_by_tail": {"flagged": tally([r for r in new if r["tail_flagged"]]),
                          "unflagged": tally([r for r in new if not r["tail_flagged"]])},
            "B_mixed_normal_scores": tally([r for r in new if r["group"] == "mixed_E2roh"]),
            "C_second_stage": {"mean_abs_power_error": err, "cells_improved": better,
                               "cells": len(new), "confirmed": bool(
                                   err["potentials_10"] < err["pilot_T1"]
                                   and 2 * len(better) > len(new))}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--analyse", action="store_true", help="only re-run the analysis")
    ap.add_argument("--stages", default=None, help="comma-separated subset of the stages")
    a = ap.parse_args(argv)
    t0 = time.time()
    eligible = art.load("trained_generators.json")["protocol"]["selection"]["eligible"]
    assert sorted(f"{s}:E1" for s in NUMERIC) == sorted(set(eligible) - {"census-income:E1"})
    raw = art.load(RAW) if art.exists(RAW) else {"protocol_sha256": protocol_digest()}
    assert raw["protocol_sha256"] == protocol_digest(), "the protocol has changed"
    prepare()
    for name, fn, tasks in STAGES:
        if a.analyse or name in raw or (a.stages and name not in a.stages.split(",")):
            continue
        run_stage(name, fn, tasks, raw, a.workers)
        art.save(RAW, raw, indent=None, quiet=True)
    if any(name not in raw for name, _, _ in STAGES):
        print("stages missing; no analysis")
        return
    out = {"_definition": "validation of the design step on trained generators: five further "
                          "tables with numeric columns, and four tables with their categorical "
                          "columns in two encodings",
           "protocol": {"cells": CELLS, "n_grid": N_GRID, "replicates": REPS, "n0": N0,
                        "near": T.NEAR, "calibrated": CALIBRATED, "min_halves": MIN_HALVES,
                        "sha256": raw["protocol_sha256"], "levels": {
                            s: _train_file(f"{s}:mixed")["levels"].tolist() for s in MIXED},
                        "numeric_columns": {
                            s: int(_train_file(f"{s}:mixed")["num"].shape[1]) for s in MIXED}},
           **analyse(raw)}
    out["training"] = raw["train"]
    out["elapsed_s"] = round(time.time() - t0, 1)
    art.save(OUT, out)
    for r in out["outcomes"]:
        print(f"{r['group']:12s}{r['cell']:22s} tails {'flag' if r['tail_flagged'] else 'ok  '} "
              f"near {r['half_evaluations']:4d} ({r['pairs']} pairs) "
              f"pred {r['predicted'] or float('nan'):.2f} obs {r['observed'] or float('nan'):.2f} "
              f"{r['verdict']:10s} sd ratio {r['sd_obs_over_pred_median']:.2f} size "
              f"{r['size_identical']:.3f} err pilot {r['power_error']['pilot_T1']:.3f} "
              f"pot10 {r['power_error']['potentials_10']:.3f}")
    print(out["A_by_tail"], out["B_mixed_normal_scores"], out["C_second_stage"])


if __name__ == "__main__":
    main()
