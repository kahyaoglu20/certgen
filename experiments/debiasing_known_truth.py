"""The corrected distance off the scalar-affine family, where the truth is known (Section 3.5, Appendix B.2).

On the scalar-affine family the geometric correction (phi2_P phi2_Q)^{1/2}
is the bias of D^2 exactly (Corollary 1). Off it, the corrected distance
estimates theta_n = E D^2 - (phi2_P phi2_Q)^{1/2}, which differs from
W2^2(P, Q) by b_n - g_n, with b_n = E D^2 - W2^2 >= 0 the bias of the plug-in
distance and g_n the correction. This experiment measures b_n, g_n and
theta_n - W2^2 on Gaussian laws in d = 8, where W2^2 is exact (Bures formula):

  independent  P = N(0, R) with R the correlation 0.9^|i-j|; Q = N(0, I), its
               independent-columns version: the same scale (trace 8), a larger
               floor, the reference generator T1 of a strongly dependent law.
  reverse      P = N(0, I), Q = N(0, R): the generator is the less complex law.
  dilation     P = N(0, R), Q = N(0, lam^2 R), the expansion with lam > 1 for
               which W2^2(P, Q) equals that of `independent`: on the family,
               the control. Its floor is larger by lam^2 for a reason of scale
               alone, and theta_n = W2^2 at every n (Corollary 1).
  low rank     P = N(0, 4 (e1 e1' + e2 e2')), a law on a plane with trace 8;
               Q = N(0, I): floors that decay at different rates.

For n in {250, 500, 1000, 2000, 4000}: 100 replicates of D^2(X, Y) per case,
and 100 independent pairs per law for its squared floor. Reported per case
and n: the mean of D^2, the floors, b_n, g_n, theta_n - W2^2 for the geometric
and the arithmetic corrections with standard errors, the ratios b_n / g_n and
b_n / min(phi2_P, phi2_Q), the relative floor and the scale ratio; per case,
the slope of mean D^2 on g_n across the sizes.

    python experiments/debiasing_known_truth.py [--workers K]

Writes results/debiasing_known_truth.json (about 11 processor hours: 33 minutes on
20 workers; the assignments between samples of two different laws dominate).
"""
from __future__ import annotations

import argparse
import time
import zlib

import numpy as np

import _artifacts as art
from _gaussian import bures
from _parallel import run_tasks

D = 8
RHO = 0.9
N_GRID = (250, 500, 1000, 2000, 4000)
REPS = 100
CHUNK = 10
CASES = ("independent", "reverse", "dilation", "low rank")


def corr():
    return RHO ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))


def laws():
    """Covariances of the laws (all centred) and the dilation factor."""
    R, I = corr(), np.eye(D)
    w2_ind = bures(R, I)
    lam = 1.0 + np.sqrt(w2_ind / np.trace(R))
    L = np.zeros((D, D))
    L[0, 0] = L[1, 1] = D / 2.0
    return {"corr": R, "iso": I, "corr_dil": lam ** 2 * R, "plane": L}, float(lam)


PAIRS = {"independent": ("corr", "iso"), "reverse": ("iso", "corr"),
         "dilation": ("corr", "corr_dil"), "low rank": ("plane", "iso")}


def draw(S, n, rng):
    w, U = np.linalg.eigh(S)
    A = U * np.sqrt(np.clip(w, 0.0, None))
    return rng.normal(size=(n, D)) @ A.T


def task(t):
    """CHUNK values of D^2: kind 'case' (data against generator) or 'floor'
    (two independent samples of one law)."""
    kind, name, n, c0 = t
    import certgen as cg
    covs, _ = laws()
    out = []
    for r in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([3031, zlib.crc32(kind.encode()),
                                     zlib.crc32(name.encode()), n, r])
        if kind == "case":
            a, b = PAIRS[name]
            out.append(cg.w2_squared(draw(covs[a], n, rng), draw(covs[b], n, rng)))
        else:
            out.append(cg.w2_squared(draw(covs[name], n, rng), draw(covs[name], n, rng)))
    return {"kind": kind, "name": name, "n": n, "c0": c0, "d2": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    covs, lam = laws()
    tasks = [("case", c, n, k) for c in CASES for n in N_GRID for k in range(0, REPS, CHUNK)]
    tasks += [("floor", law, n, k) for law in covs for n in N_GRID
              for k in range(0, REPS, CHUNK)]
    tasks.sort(key=lambda t: -t[2])                 # largest sizes first
    parts = run_tasks(task, tasks, workers=a.workers, label="d2", progress_every=50)
    vals = {}
    for p in parts:
        vals.setdefault((p["kind"], p["name"], p["n"]), []).extend(p["d2"])
    cases = []
    for c in CASES:
        pa, pb = PAIRS[c]
        w2 = bures(covs[pa], covs[pb])
        rows = []
        for n in N_GRID:
            d2 = np.array(vals[("case", c, n)])
            fa, fb = np.array(vals[("floor", pa, n)]), np.array(vals[("floor", pb, n)])
            m, A, B = float(d2.mean()), float(fa.mean()), float(fb.mean())
            vm, vA, vB = (float(x.var(ddof=1) / len(x)) for x in (d2, fa, fb))
            g = float(np.sqrt(A * B))
            ga, gb = 0.5 * np.sqrt(B / A), 0.5 * np.sqrt(A / B)
            se_geo = float(np.sqrt(vm + ga ** 2 * vA + gb ** 2 * vB))
            ar = 0.5 * (A + B)
            se_ar = float(np.sqrt(vm + 0.25 * vA + 0.25 * vB))
            b = m - w2
            rows.append({
                "n": n, "replicates": int(d2.size), "d2_mean": m, "d2_se": float(np.sqrt(vm)),
                "d2_sd": float(d2.std(ddof=1)),
                "phi2_P": A, "phi2_P_se": float(np.sqrt(vA)),
                "phi2_Q": B, "phi2_Q_se": float(np.sqrt(vB)),
                "bias": b, "correction": g,
                "theta_minus_w2": m - g - w2, "theta_minus_w2_se": se_geo,
                "theta_rel_error": (m - g - w2) / w2,
                "arith_minus_w2": m - ar - w2, "arith_minus_w2_se": se_ar,
                "bias_over_correction": b / g,
                "bias_over_min_floor": b / min(A, B),
                "relative_floor": B / A,
                "min_over_max_floor": min(A, B) / max(A, B)})
        g_n = np.array([r["correction"] for r in rows])
        m_n = np.array([r["d2_mean"] for r in rows])
        slope, intercept = np.polyfit(g_n, m_n, 1)
        cases.append({
            "case": c, "data_law": pa, "generator_law": pb, "w2sq": float(w2),
            "scale_ratio": float(np.trace(covs[pb]) / np.trace(covs[pa])),
            "slope_d2_on_correction": float(slope),
            "intercept_d2_on_correction": float(intercept),
            "rows": rows})
        print(f"  {c:<12} W2^2={w2:.4f} slope={slope:.3f} " + " ".join(
            f"n={r['n']}: th-W2={r['theta_minus_w2']:+.4f}({r['theta_minus_w2_se']:.4f})"
            for r in rows), flush=True)
    art.save("debiasing_known_truth.json", {
        "_definition": ("bias of D^2, the geometric correction and the error of the "
                        "corrected distance against the exact W2^2 on Gaussian laws "
                        "on and off the scalar-affine family"),
        "d": D, "rho": RHO, "lam_dilation": lam, "n_grid": list(N_GRID),
        "replicates": REPS, "cases": cases, "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
