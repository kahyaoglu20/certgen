"""The variance bound of Theorem 1 and the order of the null variance (Section 3.9).

For independent samples X of P and Y of Q of size n, optimal potentials
(u, v) of the empirical problem, extended to every point by the c-transform,
and one further draw x' of P and y' of Q,

    Var D^2(X, Y) <= (1/n) E[ mean_i (u(x_i) - u(x'))_+^2
                              + mean_j (v(y_j) - v(y'))_+^2 ],

at every n and for all laws with finite fourth moments. Two measurements:

bound   for every case and n in BOUND_NS, BOUND_REPS replicates of D^2, of
        V = the bracket above with the mean over n fresh rows of each law,
        divided by n, and of the plug-in variance (Var u + Var v) / n of the
        central limit theorem. Reported: mean V over Var D^2, with its Monte
        Carlo standard error, the same ratio of the plug-in variance, and the
        rate at which D^2 + q V^{1/2} falls below E D^2 for q the normal
        quantile z_{0.95} and the Cantelli factor (0.95 / 0.05)^{1/2}.
order   for the same-law cases, the slope of log sd(D^2) on log n over
        ORDER_NS with ORDER_REPS replicates, against the exponent
        -min(1, 1/2 + 1/d) of Theorem 1 (iii), an upper bound on the order (in
        dimension one the squared floor, of order 1/n, dominates the bound).

Laws: the uniform law on the unit cube (the setting of part (iii)), a
Gaussian law (unbounded support) and four fair bits (atoms), each against
itself; and three pairs of different laws. Every task has its own seed.
Writes results/variance_bound.json. About two minutes on 20 processes.
"""
from __future__ import annotations

import argparse
import time

import _artifacts as art
import numpy as np
from _parallel import run_tasks
from scipy.spatial.distance import cdist
from scipy.stats import norm

CASES = {
    "cube1": ("cube", 1, "cube"), "cube2": ("cube", 2, "cube"),
    "cube3": ("cube", 3, "cube"), "cube5": ("cube", 5, "cube"),
    "cube8": ("cube", 8, "cube"), "gauss5": ("gauss", 5, "gauss"),
    "bits4": ("bits", 4, "bits"),
    "cube3_shift": ("cube", 3, "cube_shift"), "gauss5_scale": ("gauss", 5, "gauss_scale"),
    "bits4_bias": ("bits", 4, "bits_bias"),
}
BOUND_NS = (64, 128, 256, 512)
BOUND_REPS = 400
ORDER_NS = (64, 128, 256, 512, 1024)
ORDER_REPS = 2000
CHUNK = 20
ALPHA = 0.05
Z = float(norm.ppf(1 - ALPHA))
CANTELLI = float(np.sqrt((1 - ALPHA) / ALPHA))


def draw(kind, d, n, rng):
    if kind == "cube":
        return rng.random((n, d))
    if kind == "cube_shift":
        return rng.random((n, d)) + 0.5
    if kind == "gauss":
        return rng.standard_normal((n, d))
    if kind == "gauss_scale":
        return 1.5 * rng.standard_normal((n, d))
    if kind == "bits":
        return (rng.random((n, d)) < 0.5).astype(float)
    if kind == "bits_bias":
        return (rng.random((n, d)) < 0.3).astype(float)
    raise ValueError(kind)


def bound_task(task):
    case, n, chunk = task
    import certgen as cg
    p, d, q = CASES[case]
    out = []
    for r in range(CHUNK):
        rng = np.random.default_rng([2001, list(CASES).index(case), n, chunk, r])
        X, Y = draw(p, d, n, rng), draw(q, d, n, rng)
        res = cg.w2_duals(X, Y)
        u_new = (cdist(draw(p, d, n, rng), Y, "sqeuclidean") - res.v).min(1)
        v_new = (cdist(draw(q, d, n, rng), X, "sqeuclidean") - res.u).min(1)
        V = ((np.maximum(res.u[:, None] - u_new, 0) ** 2).mean()
             + (np.maximum(res.v[:, None] - v_new, 0) ** 2).mean()) / n
        out.append((res.d2, V, (res.u.var(ddof=1) + res.v.var(ddof=1)) / n))
    return out


def order_task(task):
    case, n, chunk = task
    import certgen as cg
    p, d, q = CASES[case]
    out = []
    for r in range(CHUNK):
        rng = np.random.default_rng([2002, list(CASES).index(case), n, chunk, r])
        out.append(cg.w2_squared(draw(p, d, n, rng), draw(q, d, n, rng)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tb = [(c, n, k) for n in sorted(BOUND_NS, reverse=True) for c in CASES
          for k in range(BOUND_REPS // CHUNK)]
    same = [c for c, (p, _, q) in CASES.items() if p == q]
    to = [(c, n, k) for n in sorted(ORDER_NS, reverse=True) for c in same
          for k in range(ORDER_REPS // CHUNK)]
    rb = run_tasks(bound_task, tb, a.workers, "bound", 200)
    ro = run_tasks(order_task, to, a.workers, "order", 500)
    order_d2 = {}
    for (c, n, _), v in zip(to, ro):
        order_d2.setdefault((c, n), []).extend(v)
    bound = []
    for c in CASES:
        for n in BOUND_NS:
            M = np.array([x for t, v in zip(tb, rb) if t[:2] == (c, n) for x in v])
            d2, V, plug = M.T
            var, R = float(d2.var(ddof=1)), len(d2)
            # delta method for mean(V) / var(D^2); the variance of a sample
            # variance from the fourth central moment
            c4 = float(((d2 - d2.mean()) ** 4).mean())
            rel = np.sqrt((c4 / var ** 2 - 1) / R + V.var(ddof=1) / (R * V.mean() ** 2))
            bound.append({
                "case": c, "n": n, "replicates": R, "mean_d2": float(d2.mean()),
                "var_d2": var, "bound_over_var": float(V.mean() / var),
                "bound_over_var_se": float(rel * V.mean() / var),
                "plugin_over_var": float(plug.mean() / var),
                "miss_normal": float((d2 + Z * np.sqrt(V) < d2.mean()).mean()),
                "miss_cantelli": float((d2 + CANTELLI * np.sqrt(V) < d2.mean()).mean())})
    order = []
    for c in same:
        d = CASES[c][1]
        sds = np.array([np.std(order_d2[(c, n)], ddof=1) for n in ORDER_NS])
        lx = np.log(ORDER_NS)
        w = lx - lx.mean()
        order.append({"case": c, "d": d, "sd": sds.tolist(),
                      "slope": float(w @ np.log(sds) / (w @ w)),
                      # sd of log sd is about (2 (R - 1))^{-1/2} per size
                      "slope_se": float(np.sqrt(1 / (2 * (ORDER_REPS - 1)) / (w @ w))),
                      "theorem_exponent": -min(1.0, 0.5 + 1 / d) if CASES[c][0] == "cube" else None})
    art.save("variance_bound.json", {
        "_definition": "variance bound of Theorem 1 over the variance of D^2, and the "
                       "order of the null standard deviation in n",
        "protocol": {"cases": {c: list(v) for c, v in CASES.items()},
                     "bound_ns": BOUND_NS, "bound_replicates": BOUND_REPS,
                     "order_ns": ORDER_NS, "order_replicates": ORDER_REPS,
                     "alpha": ALPHA, "z": Z, "cantelli": CANTELLI},
        "bound": bound, "order": order, "elapsed_s": round(time.time() - t0, 1)})
    for b in bound:
        print(f"{b['case']:13s} n={b['n']:4d} bound/var {b['bound_over_var']:.2f} "
              f"({b['bound_over_var_se']:.2f}) plugin/var {b['plugin_over_var']:.2f} "
              f"miss z {b['miss_normal']:.3f} cantelli {b['miss_cantelli']:.3f}")
    for o in order:
        print(o["case"], f"slope {o['slope']:.3f} ({o['slope_se']:.3f})", o["theorem_exponent"])


if __name__ == "__main__":
    main()
