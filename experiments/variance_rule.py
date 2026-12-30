"""The variance-based sample-size rule (Section 5.2).

  atlas    from results/resolution_atlas.json: for every cell, the slope in
           log n of the paired standard deviation of D^2 (T1 against T1 with a
           shared fresh reference) and of the squared floor, over
           n = 250 ... 4000; and the prediction of the paired spread at
           n = 2000 and 4000 from n <= 1000 under the parametric rate n^{-1/2}
           and under the floor-law scaling n^{-2/d_eff} (the constant
           coefficient of variation of release 3.3, on the squared scale);
  beyond   on the large tables, references drawn outside the pool and two
           generator pairs (T1 against T1, and T1 against a Gaussian with the
           pool's mean and covariance): the paired spread at
           n in {500, 1000, 2000, 4000, 8000} (30 replicates, 20 at 8000) and
           the accuracy of the rule n^{-1/2} from the pilot n = 1000, against
           the moment diagnostic of certgen.tail_diagnostic.

    python experiments/variance_rule.py [--workers K]

Reads results/resolution_atlas.json, results/benchmark_floor_laws.json and
the cached tables. Writes results/variance_rule.json (about 2 CPU hours).
"""
from __future__ import annotations

import argparse
import time
import zlib

import numpy as np

import _artifacts as art
import _benchmarks as B
from _parallel import run_tasks

BEYOND = ("census-income:E1", "census-income:E1r", "covertype:E1", "higgs:E1",
          "MiniBooNE:E1", "MiniBooNE:E1r")
N_BEYOND = {500: 30, 1000: 30, 2000: 30, 4000: 30, 8000: 20}
PAIRS = ("T1-T1", "T1-T2")


def atlas_analysis():
    atlas = art.load("resolution_atlas.json")
    fl = {r["dataset"]: r for r in art.load("benchmark_floor_laws.json")["records"]}
    by = {}
    for c in atlas["cells"]:
        by.setdefault(c["table"], []).append(c)
    rows, err_par, err_floor = [], [], []
    for t, cs in by.items():
        cs = sorted(cs, key=lambda c: c["n_per_side"])
        n = np.array([c["n_per_side"] for c in cs], float)
        sd = np.array([c["sd_pair2"] for c in cs], float)
        f2 = np.array([c["floor2"] for c in cs], float)
        ok = sd > 0
        b_sd = float(np.polyfit(np.log(n[ok]), np.log(sd[ok]), 1)[0]) if ok.sum() > 2 else float("nan")
        b_f = float(np.polyfit(np.log(n), np.log(f2), 1)[0])
        deff = fl.get(t, {}).get("d_eff", float("nan"))
        pred = {}
        pilot = n <= 1000
        for name, expo in (("parametric", 0.5),
                           ("floor_law", 2.0 / deff if np.isfinite(deff) else np.nan)):
            if not np.isfinite(expo) or pilot.sum() < 2:
                continue
            a = np.mean(np.log(sd[pilot]) + expo * np.log(n[pilot]))
            for nn in (2000, 4000):
                j = np.where(n == nn)[0]
                if len(j):
                    ratio = float(sd[j[0]] / np.exp(a - expo * np.log(nn)))
                    pred[f"{name}_{nn}"] = ratio
                    (err_par if name == "parametric" else err_floor).append(ratio)
        rows.append({"table": t, "d_eff": deff, "slope_sd_pair2": b_sd,
                     "slope_floor2": b_f, "measured_over_predicted": pred})

    def summ(e):
        e = np.asarray(e, float)
        return {"n": int(e.size), "median": float(np.median(e)),
                "within_1.3": int(np.sum(np.abs(np.log(e)) < np.log(1.3))),
                "min": float(e.min()), "max": float(e.max())}
    return {"rows": rows, "parametric": summ(err_par), "floor_law": summ(err_floor)}


def beyond_block(task):
    tag, pair, n, k0, k1 = task
    import certgen as cg
    P, O = B.pool(tag), B.outside(tag)
    blocks = B.column_blocks(tag)
    mu, S = P.mean(0), np.cov(P, rowvar=False)
    out = []
    for k in range(k0, k1):
        rng = np.random.default_rng([4096, zlib.crc32(tag.encode()), n, k,
                                     PAIRS.index(pair)])
        Xr = O[rng.choice(len(O), n, replace=False)]
        A = B.t1_blocks(P, n, rng, blocks)
        Bg = (B.t1_blocks(P, n, rng, blocks) if pair == "T1-T1"
              else rng.multivariate_normal(mu, S, size=n))
        out.append(cg.w2_squared(Xr, A) - cg.w2_squared(Xr, Bg))
    return {"tag": tag, "pair": pair, "n": n, "diffs": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = {"_definition": ("scaling of the paired spread of D^2 with n on the benchmark "
                           "tables, and the accuracy of the n^{-1/2} rule"),
           "atlas": atlas_analysis()}
    tasks = []
    for tag in BEYOND:
        B.column_blocks(tag)
        for pair in PAIRS:
            for n, R in N_BEYOND.items():
                step = 5 if n >= 4000 else 10
                tasks += [(tag, pair, n, k, min(k + step, R)) for k in range(0, R, step)]
    tasks.sort(key=lambda t: -t[2])
    parts = run_tasks(beyond_block, tasks, workers=a.workers, label="beyond", progress_every=20)
    import certgen as cg
    rows = []
    for tag in BEYOND:
        td = cg.tail_diagnostic(B.pool(tag), numeric="all")
        for pair in PAIRS:
            sd = {}
            for n in N_BEYOND:
                d = np.array([x for p in parts if (p["tag"], p["pair"], p["n"]) == (tag, pair, n)
                              for x in p["diffs"]])
                sd[n] = float(d.std(ddof=1))
            ns = np.array(sorted(sd), float)
            v = np.array([sd[int(n)] for n in ns])
            slope = float(np.polyfit(np.log(ns), np.log(v), 1)[0])
            pred8000 = sd[1000] * np.sqrt(1000 / 8000)
            rows.append({"table": tag, "pair": pair, "sd_pair2": {str(k): x for k, x in sd.items()},
                         "slope": slope, "pred_8000_from_1000": float(pred8000),
                         "measured_over_predicted_8000": float(sd[8000] / pred8000),
                         "fourth_moments_plausible": bool(td["fourth_moments_plausible"]),
                         "hill_index": td["hill_index"]})
            print(f"  {tag:<20} {pair}: slope {slope:+.3f}, measured/predicted at 8000 "
                  f"{rows[-1]['measured_over_predicted_8000']:.2f}", flush=True)
    out["beyond"] = {"plan": {str(k): v for k, v in N_BEYOND.items()}, "rows": rows}
    out["elapsed_s"] = round(time.time() - t0, 1)
    art.save("variance_rule.json", out, indent=1)


if __name__ == "__main__":
    main()
