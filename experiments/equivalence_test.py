"""Equivalence tests on the scale of the laws, at true boundary laws
(Section 4.3).

P is a centred Gaussian in d = 8 with correlation 0.6^|i-j|, so that W2(P, Q)
is known in closed form for every Gaussian Q (the Bures formula). For n = 500
per side and margins delta0 in {0.5, 1, 1.5} times the floor sqrt(phi2(n)),
generators are placed exactly on the boundary W2(P, Q) = delta0 in five
families: a translation along the top eigenvector of Cov P, a contraction and
an expansion m + lam (Y - m), a shrinkage of the correlation towards the
identity, and an anisotropic scaling of the first coordinate; and at Q = P
and at interior points W2 = delta0 / 2.

For each of 400 trials the statistic D^2(X, Y) is computed with three
corrections (none: the assumption-free test; geometric and arithmetic: the
debiased tests, with phi2_Q estimated from four pairs of generator samples)
and three standard deviations (boundary: sqrt(s0^2 + 8 delta0^2 lam_max / n);
observed: sqrt(clt + s0^2) from optimal potentials; clt alone). Reported:
the probability of declaring equivalence at alpha = 0.05, and the coverage of
the plug-in upper bound sqrt(D^2 + z sd) for W2(P, Q).

The release-3.3 test, which shifted the floor replicates by a margin on the
scale of the statistic, is evaluated at a true boundary as well: the
six-dimensional copula of that release (N = 2400, n = 600, 20 replicates,
margin a quarter of the floor) with generators translated so that E D equals
the floor plus the margin, 1000 trials per direction.

    python experiments/equivalence_test.py [--workers K]

Writes results/equivalence_test.json (about 40 CPU minutes).
"""
from __future__ import annotations

import argparse
import functools
import time
import zlib

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

import _artifacts as art
from _gaussian import bures
from _parallel import run_tasks

D, N_SIDE, TRIALS, CHUNK = 8, 500, 400, 100
MARGINS = (0.5, 1.0, 1.5)
FAMILIES = ("translation", "contraction", "expansion", "shrinkage", "anisotropic")
Z95 = float(norm.ppf(0.95))


def sigma():
    return 0.6 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))


@functools.lru_cache(maxsize=None)
def null_constants():
    """phi2, sd(D0^2) from 800 independent pairs; lam_max, tau2."""
    import certgen as cg
    S = sigma()
    L = np.linalg.cholesky(S)
    rng = np.random.default_rng(404)
    d2 = np.array([cg.w2_squared(rng.normal(size=(N_SIDE, D)) @ L.T,
                                 rng.normal(size=(N_SIDE, D)) @ L.T) for _ in range(800)])
    w, U = np.linalg.eigh(S)
    return float(d2.mean()), float(d2.std(ddof=1)), float(w[-1]), float(np.trace(S)), U[:, -1]


def generator(family, w2):
    """(mean, covariance) of the Gaussian generator of `family` at W2 = w2."""
    S = sigma()
    _, _, lam_max, tau2, top = null_constants()
    if w2 == 0:
        return np.zeros(D), S
    if family == "translation":
        return w2 * top, S
    if family in ("contraction", "expansion"):
        lam = 1 - w2 / np.sqrt(tau2) if family == "contraction" else 1 + w2 / np.sqrt(tau2)
        return np.zeros(D), lam ** 2 * S
    if family == "shrinkage":
        if w2 > np.sqrt(bures(S, np.eye(D))):
            return None                      # beyond the reach of the family
        t = brentq(lambda t: np.sqrt(bures(S, (1 - t) * S + t * np.eye(D))) - w2, 1e-9, 1.0)
        return np.zeros(D), (1 - t) * S + t * np.eye(D)
    if family == "anisotropic":
        def cov(s):
            Dm = np.eye(D)
            Dm[0, 0] = 1 + s
            return Dm @ S @ Dm
        s = brentq(lambda s: np.sqrt(bures(S, cov(s))) - w2, 1e-9, 20.0)
        return np.zeros(D), cov(s)
    raise ValueError(family)


def trials(task):
    family, margin, location, c0 = task
    import certgen as cg
    phi2, s0, lam_max, tau2, _ = null_constants()
    f = np.sqrt(phi2)
    delta0 = margin * f
    w2 = {"boundary": delta0, "interior": 0.5 * delta0, "null": 0.0}[location]
    gen = generator(family, w2)
    if gen is None:
        return {"family": family, "margin": margin, "location": location,
                "true_w2": float("nan"), "trials": 0, "equivalent": {},
                "ucb_cover": {}, "unreachable": True}
    mu, SQ = gen
    true_w2 = np.sqrt(bures(sigma(), SQ, mu))
    LP, LQ = np.linalg.cholesky(sigma()), np.linalg.cholesky(SQ)
    tests = [(c, s) for c in ("none", "geometric", "arithmetic")
             for s in ("boundary", "observed", "clt")]
    eq = {f"{c}|{s}": 0 for c, s in tests}
    cover = {s: 0 for s in ("boundary", "observed", "clt")}
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([55, zlib.crc32(family.encode()), int(100 * margin),
                                     zlib.crc32(location.encode()), t])
        X = rng.normal(size=(N_SIDE, D)) @ LP.T
        Y = mu + rng.normal(size=(N_SIDE, D)) @ LQ.T
        d2 = cg.w2_squared(X, Y)
        f2q = float(np.mean([cg.w2_squared(mu + rng.normal(size=(N_SIDE, D)) @ LQ.T,
                                           mu + rng.normal(size=(N_SIDE, D)) @ LQ.T)
                             for _ in range(4)]))
        clt = cg.clt_variance(X, Y)
        sds = {"boundary": np.sqrt(s0 ** 2 + 8 * delta0 ** 2 * lam_max / N_SIDE),
               "observed": np.sqrt(clt + s0 ** 2), "clt": np.sqrt(clt)}
        corr = {"none": 0.0, "geometric": np.sqrt(phi2 * f2q),
                "arithmetic": 0.5 * (phi2 + f2q)}
        for c, s in tests:
            eq[f"{c}|{s}"] += int(cg.equivalence_test(d2, delta0, sds[s],
                                                      correction=corr[c])["equivalent"])
        for s in cover:
            cover[s] += int(true_w2 <= cg.plugin_upper_bound(d2, sds[s]))
    return {"family": family, "margin": margin, "location": location,
            "true_w2": float(true_w2), "trials": CHUNK, "equivalent": eq,
            "ucb_cover": cover}


def legacy(direction_index):
    """The release-3.3 statistic-space test at a true boundary law."""
    import certgen as cg
    d, N, n = 6, 2400, 600
    X = cg.data.gaussian_copula(N, d, seed=3)
    fl = cg.resolution_floor(X, n, n_rep=20, seed=11)
    v = np.asarray(fl.values, float)
    fmed, eta = fl.median, 0.25 * fl.median
    u = [np.eye(d)[0], np.eye(d)[1], np.ones(d) / np.sqrt(d)][direction_index]
    ref = X[:n]
    st = []
    for t in range(1000):
        G = cg.data.gaussian_copula(n, d, seed=9000 + 7 * t)
        st.append(cg.affine_statistics(ref, G, ref.mean(0)))

    def dvals(a):
        return np.sqrt(np.maximum(cg.affine_d2(st, a * u, 1.0), 0))
    lo, hi = 0.0, 5.0 * fmed
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dvals(mid).mean() < fmed + eta else (lo, mid)
    Dv = dvals(0.5 * (lo + hi))
    pA = (np.array([(v <= x - eta).sum() for x in Dv]) + 1) / (len(v) + 1)
    pB = (np.array([(v >= x + eta).sum() for x in Dv]) + 1) / (len(v) + 1)
    rate = float(np.mean((pA <= 0.05) & (pB <= 0.05)))
    return {"direction": ["first coordinate", "second coordinate", "diagonal"][direction_index],
            "shift_norm": float(0.5 * (lo + hi)), "mean_D": float(Dv.mean()),
            "target": float(fmed + eta), "sd_D": float(Dv.std(ddof=1)),
            "floor_sd": float(v.std(ddof=1)),
            "sd_ratio": float(Dv.std(ddof=1) / v.std(ddof=1)),
            "p_declare_equivalent": rate, "trials": 1000}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    tasks = []
    for m in MARGINS:
        tasks += [(fam, m, "boundary", c) for fam in FAMILIES for c in range(0, TRIALS, CHUNK)]
        tasks += [("translation", m, "null", c) for c in range(0, TRIALS, CHUNK)]
        tasks += [(fam, m, "interior", c) for fam in ("translation", "contraction")
                  for c in range(0, TRIALS, CHUNK)]
    parts = run_tasks(trials, tasks, workers=a.workers, label="equivalence",
                      progress_every=20)
    phi2, s0, lam_max, tau2, _ = null_constants()
    rows = []
    for key in sorted({(p["family"], p["margin"], p["location"]) for p in parts}):
        ps = [p for p in parts if (p["family"], p["margin"], p["location"]) == key]
        k = sum(p["trials"] for p in ps)
        if k == 0:
            rows.append({"family": key[0], "margin_over_floor": key[1],
                         "location": key[2], "unreachable": True})
            continue
        row = {"family": key[0], "margin_over_floor": key[1], "location": key[2],
               "delta0": float(key[1] * np.sqrt(phi2)), "true_w2": ps[0]["true_w2"],
               "trials": int(k)}
        for t in ps[0]["equivalent"]:
            row["p_equiv|" + t] = sum(p["equivalent"][t] for p in ps) / k
        for s in ps[0]["ucb_cover"]:
            row["ucb_cover|" + s] = sum(p["ucb_cover"][s] for p in ps) / k
        rows.append(row)
    leg = run_tasks(legacy, [0, 1, 2], workers=a.workers)

    class M:
        pass
    mo = M()
    mo.sd_d2, mo.n, mo.spreads_available, mo.lam_max, mo.phi2 = s0, N_SIDE, True, lam_max, phi2
    import certgen as cg
    margins = {m: cg.minimum_establishable_margin(mo, mode=m) for m in ("free", "debiased")}
    art.save("equivalence_test.json", {
        "_definition": ("probability of declaring equivalence and coverage of the "
                        "plug-in upper bound at true boundary laws, at Q = P and at "
                        "interior laws; and the release-3.3 statistic-space test at a "
                        "true boundary"),
        "d": D, "n_per_side": N_SIDE, "trials": TRIALS, "alpha": 0.05,
        "null": {"phi2": phi2, "floor": float(np.sqrt(phi2)), "sd_d2": s0,
                 "lam_max": lam_max, "tau2": tau2},
        "minimum_establishable_margin": margins, "rows": rows, "legacy": leg,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)
    for r in rows:
        if r.get("unreachable"):
            continue
        print(f"  {r['family']:<12} {r['margin_over_floor']:.1f} {r['location']:<9} "
              f"free/obs {r['p_equiv|none|observed']:.3f} geo/obs "
              f"{r['p_equiv|geometric|observed']:.3f} geo/bnd {r['p_equiv|geometric|boundary']:.3f}"
              f"  ucb obs {r['ucb_cover|observed']:.3f}", flush=True)


if __name__ == "__main__":
    main()
