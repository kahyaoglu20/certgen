"""Centred and hedged plug-in estimators against the geometric correction, where
the truth is known (Section 3.5, Appendix B.2; release 5.1.0).

Papp and Sherlock (arXiv:2203.11627v2, 2025) centre the plug-in estimator with
a shared sample: with X, X~ samples of the data law P and Y, Y~ samples of
the generator's law Q, all of size n,

  U_P = D^2(X~, Y) - D^2(X~, X)          (centred on the data law),
  U_Q = D^2(Y~, X) - D^2(Y~, Y)          (centred on the generator's law),
  V   = max(U_P, U_Q)                    (hedged, an intended upper bound),
  L_P = sgn(l) l^2, l = D(X~, Y) - D(X~, X), and L_Q likewise,
  hedged L = max(L_P, L_Q)               (an intended lower bound).

U_P is conservative when Q is contractively transported to P (their
Theorem 1), an overdispersion condition. On the scalar-affine family
Corollary 1 gives the exact biases: (lam - 1) phi2_P for U_P and
lam (1 - lam) phi2_P for U_Q, so their larger one is never below zero.

From the same four distances per replicate this experiment also forms the
plug-in D^2(X~, Y), the geometric correction D^2(X~, Y) - (D^2(X~, X)
D^2(Y~, Y))^{1/2} of this paper and the arithmetic one, on the four
Gaussian cases of experiments/debiasing_known_truth.py (dimension 8, W2^2
exact by the Bures formula), for n in {250, 500, 1000, 2000, 4000} with 100
replicates. Reported per case, size and estimator: the mean error in percent
of W2^2 with its Monte Carlo standard error, the standard deviation in
percent of W2^2, and the share of replicates at or above W2^2 (for the
lower bounds: at or below).

    python experiments/centred_estimators.py [--workers K]

Writes results/centred_estimators.json (about 12 processor hours; the two
assignments between samples of different laws in every replicate dominate).
"""
from __future__ import annotations

import argparse
import time
import zlib

import numpy as np

import _artifacts as art
from _gaussian import bures
from _parallel import run_tasks
from debiasing_known_truth import CASES, N_GRID, PAIRS, draw, laws

REPS = 100
CHUNK = 10
ESTIMATORS = ("plug-in", "geometric", "arithmetic", "U_P", "U_Q", "V",
              "L_P", "L_Q", "hedged L")
LOWER = ("L_P", "L_Q", "hedged L")


def task(t):
    """CHUNK replicates of the four distances of one case and size."""
    case, n, c0 = t
    import certgen as cg
    covs, _ = laws()
    pa, pb = PAIRS[case]
    out = []
    for r in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([5151, zlib.crc32(case.encode()), n, r])
        X, Xt = draw(covs[pa], n, rng), draw(covs[pa], n, rng)
        Y, Yt = draw(covs[pb], n, rng), draw(covs[pb], n, rng)
        out.append([cg.w2_squared(Xt, Y), cg.w2_squared(Yt, X),
                    cg.w2_squared(Xt, X), cg.w2_squared(Yt, Y)])
    return {"case": case, "n": n, "c0": c0, "d2": out}


def estimators(v):
    """Rows of v: D^2(X~, Y), D^2(Y~, X), D^2(X~, X), D^2(Y~, Y)."""
    c1, c2, fp, fq = v.T
    u_p, u_q = c1 - fp, c2 - fq
    l_p = np.sqrt(c1) - np.sqrt(fp)
    l_q = np.sqrt(c2) - np.sqrt(fq)
    L_p, L_q = np.sign(l_p) * l_p ** 2, np.sign(l_q) * l_q ** 2
    return {"plug-in": c1, "geometric": c1 - np.sqrt(fp * fq),
            "arithmetic": c1 - 0.5 * (fp + fq), "U_P": u_p, "U_Q": u_q,
            "V": np.maximum(u_p, u_q), "L_P": L_p, "L_Q": L_q,
            "hedged L": np.maximum(L_p, L_q)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    covs, lam = laws()
    tasks = [(c, n, k) for c in CASES for n in N_GRID for k in range(0, REPS, CHUNK)]
    tasks.sort(key=lambda t: -t[1])                 # largest sizes first
    parts = run_tasks(task, tasks, workers=a.workers, label="centred", progress_every=20)
    vals = {}
    for p in sorted(parts, key=lambda p: p["c0"]):
        vals.setdefault((p["case"], p["n"]), []).extend(p["d2"])
    cases = []
    for c in CASES:
        pa, pb = PAIRS[c]
        w2 = float(bures(covs[pa], covs[pb]))
        rows = []
        for n in N_GRID:
            v = np.array(vals[(c, n)], float)
            est = estimators(v)
            row = {"n": n, "replicates": int(len(v)),
                   "phi2_P": float(v[:, 2].mean()), "phi2_Q": float(v[:, 3].mean()),
                   "d2_mean": float(v[:, 0].mean()), "estimators": {}}
            for k, x in est.items():
                err = 100.0 * (x - w2) / w2
                share = float(np.mean(x <= w2) if k in LOWER else np.mean(x >= w2))
                row["estimators"][k] = {
                    "error_pct": float(err.mean()),
                    "error_pct_se": float(err.std(ddof=1) / np.sqrt(len(err))),
                    "sd_pct": float(err.std(ddof=1)), "share_bound_holds": share}
            # Corollary 1 on the family: E U_P - W2^2 = (lam - 1) phi2_P and
            # E U_Q - W2^2 = lam (1 - lam) phi2_P, checked from the same draws
            if c == "dilation":
                u_p, u_q = est["U_P"] - w2, est["U_Q"] - w2
                row["family_check"] = {
                    "U_P_bias": float(u_p.mean()), "U_P_bias_se": float(u_p.std(ddof=1) / np.sqrt(len(u_p))),
                    "U_P_predicted": float((lam - 1) * v[:, 2].mean()),
                    "U_Q_bias": float(u_q.mean()), "U_Q_bias_se": float(u_q.std(ddof=1) / np.sqrt(len(u_q))),
                    "U_Q_predicted": float(lam * (1 - lam) * v[:, 2].mean())}
            rows.append(row)
        cases.append({"case": c, "data_law": pa, "generator_law": pb, "w2sq": w2,
                      "rows": rows, "values": vals_compact(vals, c)})
        print(f"  {c:<12} W2^2={w2:.4f} " + " ".join(
            f"n={r['n']}: geo={r['estimators']['geometric']['error_pct']:+.1f}% "
            f"V={r['estimators']['V']['error_pct']:+.1f}%" for r in rows), flush=True)
    art.save("centred_estimators.json", {
        "_definition": ("centred and hedged plug-in estimators of Papp and Sherlock "
                        "against the geometric and arithmetic corrections, from the same "
                        "draws, on Gaussian laws with exact W2^2"),
        "d": int(covs["corr"].shape[0]), "lam_dilation": lam, "n_grid": list(N_GRID),
        "replicates": REPS, "estimators": list(ESTIMATORS), "cases": cases,
        "elapsed_s": round(time.time() - t0, 1)})


def vals_compact(vals, c):
    """The four distances of every replicate, ten significant digits."""
    return {str(n): [[float(f"{x:.10g}") for x in r] for r in vals[(c, n)]] for n in N_GRID}


if __name__ == "__main__":
    main()
