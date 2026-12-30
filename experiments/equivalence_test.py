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

Two further boundary laws lie where the geometric correction exceeds the bias
(Section 3.5). A collapse removes the trailing principal directions of P, the
smallest variance first, until W2(P, Q) = delta0, the last one only in part:
of the eight directions Q keeps six at the margin 0.5, three at 1 and one at 1.5
(the law of that rank nearest to P when no direction is cut in part). And the
low-rank case of experiments/debiasing_known_truth.py: P = N(0, I) in d = 8, Q a
Gaussian on a plane with the same total variance, at the margin delta0 =
W2(P, Q). For every law the rule by which the report flags a generator off the
family is applied in each trial (the relative floor and the scale ratio differ by
more than certgen.COMPLEXITY_FLAG), and the level of the guarded test, which
uses the plug-in statistic when the flag is raised and the debiased one
otherwise, is reported beside the others. Whether the drift check raises a flag
is measured apart, over 200 data sets per law: certgen.corrected_distance_profile
with its defaults on 4n real rows, that is eight replicates at n/4 and at n, for
the four laws and, as a control, the contraction at the margin 1.

Three further records of every trial (release 5.3.1). The computable form of
Theorem 1 (ii): the bound of certgen.cantelli_upper_bound with the estimate of
V from the same evaluation and 500 fresh rows of each law, its coverage and how
often it falls below the margin. The standard error of the tests against what
it estimates: the root mean square of (clt + s0^2)^{1/2}, and of its first term
alone, over the standard deviation of D^2 across the trials. And the smallest
margins of certgen.minimum_establishable_margin: the power of both tests at
these margins when Q = P, nominal 0.80.

For each of 400 trials the statistic D^2(X, Y) is computed with three
corrections (none: the plug-in test; geometric and arithmetic: the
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
PLANE = "low rank"
Z95 = float(norm.ppf(0.95))


def sigma():
    return 0.6 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))


def data_cov(family):
    return np.eye(D) if family == PLANE else sigma()


def root(C):
    """A square root L with L L' = C, for a covariance of any rank."""
    w, U = np.linalg.eigh(C)
    return U * np.sqrt(np.maximum(w, 0.0))


@functools.lru_cache(maxsize=None)
def null_constants(plane=False):
    """phi2, sd(D0^2) from 800 independent pairs; lam_max, tau2."""
    import certgen as cg
    S = np.eye(D) if plane else sigma()
    L = np.linalg.cholesky(S)
    rng = np.random.default_rng(405 if plane else 404)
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
    if family == "collapse":
        w, U = np.linalg.eigh(S)                 # ascending
        left, keep = w2 ** 2, np.sqrt(w)
        for j in range(D):                       # W2^2 = sum_j (sqrt(w_j) - keep_j)^2
            cut = min(keep[j], np.sqrt(left))
            keep[j] -= cut
            left -= cut ** 2
            if left <= 1e-12:
                break
        return np.zeros(D), (U * keep ** 2) @ U.T
    raise ValueError(family)


def trials(task):
    family, margin, location, c0 = task
    import certgen as cg
    phi2, s0, lam_max, tau2, _ = null_constants(family == PLANE)
    f = np.sqrt(phi2)
    delta0 = margin * f
    w2 = {"boundary": delta0, "interior": 0.5 * delta0, "null": 0.0}[location]
    if family == PLANE:
        gen = np.zeros(D), np.diag([D / 2.0] * 2 + [0.0] * (D - 2))
        w2 = delta0 = float(np.sqrt(bures(np.eye(D), gen[1])))
    else:
        gen = generator(family, w2)
    if gen is None:
        return {"family": family, "margin": margin, "location": location,
                "true_w2": float("nan"), "trials": 0, "equivalent": {},
                "ucb_cover": {}, "unreachable": True}
    mu, SQ = gen
    SP = data_cov(family)
    true_w2 = np.sqrt(bures(SP, SQ, mu))
    singular = family in (PLANE, "collapse")
    LP, LQ = np.linalg.cholesky(SP), root(SQ) if singular else np.linalg.cholesky(SQ)
    tests = [(c, s) for c in ("none", "geometric", "arithmetic")
             for s in ("boundary", "observed", "clt")]
    eq = {f"{c}|{s}": 0 for c, s in tests}
    cover = {s: 0 for s in ("boundary", "observed", "clt")}
    flags, guarded, stat, relf = 0, 0, [], []
    raw, hyb, lim, ct_cover, ct_eq = [], [], [], 0, 0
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
        rel, scale = f2q / phi2, cg.total_variance(Y) / cg.total_variance(X)
        flag = abs(np.log(rel / scale)) > np.log(cg.COMPLEXITY_FLAG)
        flags += int(flag)
        guarded += int(cg.equivalence_test(d2, delta0, sds["observed"], correction=0.0 if flag
                                           else corr["geometric"])["equivalent"])
        stat.append(d2 - corr["geometric"])
        raw.append(d2)
        hyb.append(clt + s0 ** 2)
        lim.append(clt)
        V = cg.potential_variance_bound(X, Y, rng.normal(size=(N_SIDE, D)) @ LP.T,
                                        mu + rng.normal(size=(N_SIDE, D)) @ LQ.T)
        ub = cg.cantelli_upper_bound(d2, V)
        ct_cover += int(true_w2 <= ub)
        ct_eq += int(ub <= delta0)
        relf.append(rel)
        for s in cover:
            cover[s] += int(true_w2 <= cg.plugin_upper_bound(d2, sds[s]))
    return {"family": family, "margin": margin, "location": location,
            "true_w2": float(true_w2), "trials": CHUNK, "equivalent": eq,
            "ucb_cover": cover, "flagged": flags, "guarded": guarded, "stat": stat,
            "relative_floor": relf, "scale_ratio": float(np.trace(SQ) / np.trace(SP)),
            "rank": int(np.linalg.matrix_rank(SQ, tol=1e-9)), "phi2": phi2,
            "delta0": float(delta0), "d2": raw, "hybrid": hyb, "limit": lim,
            "cantelli_cover": ct_cover, "cantelli_equiv": ct_eq}


def drift_check(task):
    """How often the drift between n / 4 and n exceeds twice its standard error."""
    family, margin, c0 = task
    import certgen as cg
    phi2 = null_constants(family == PLANE)[0]
    SP = data_cov(family)
    SQ = (np.diag([D / 2.0] * 2 + [0.0] * (D - 2)) if family == PLANE
          else generator(family, margin * np.sqrt(phi2))[1])
    LP, LQ = np.linalg.cholesky(SP), root(SQ)
    hits = 0
    for t in range(c0, c0 + 25):
        rng = np.random.default_rng([56, zlib.crc32(family.encode()), int(100 * margin), t])
        prof = cg.corrected_distance_profile(
            rng.normal(size=(4 * N_SIDE, D)) @ LP.T,
            lambda n, g: g.normal(size=(n, D)) @ LQ.T, standardize=False, seed=t)
        hits += int(prof.drifting)
    return hits


def margin_power(task):
    """Power at the minimum establishable margins when Q = P."""
    c0 = task
    import certgen as cg
    phi2, s0, lam_max, _, _ = null_constants()
    m = {k: v for k, v in _margins().items()}
    L, hits = np.linalg.cholesky(sigma()), {"free": 0, "debiased": 0}
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([57, t])
        X, Y = (rng.normal(size=(N_SIDE, D)) @ L.T for _ in range(2))
        f2q = float(np.mean([cg.w2_squared(rng.normal(size=(N_SIDE, D)) @ L.T,
                                           rng.normal(size=(N_SIDE, D)) @ L.T)
                             for _ in range(4)]))
        d2, sd = cg.w2_squared(X, Y), float(np.sqrt(cg.clt_variance(X, Y) + s0 ** 2))
        for k, c in (("free", 0.0), ("debiased", float(np.sqrt(phi2 * f2q)))):
            hits[k] += int(cg.equivalence_test(d2, m[k], sd, correction=c)["equivalent"])
    return hits


def _margins():
    import certgen as cg
    phi2, s0, lam_max, _, _ = null_constants()

    class M:
        n, spreads_available = N_SIDE, True
    mo = M()
    mo.sd_d2, mo.lam_max, mo.phi2 = s0, lam_max, phi2
    return {m: cg.minimum_establishable_margin(mo, mode=m) for m in ("free", "debiased")}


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
        tasks += [("collapse", m, "boundary", c) for c in range(0, TRIALS, CHUNK)]
    tasks += [(PLANE, 0.0, "boundary", c) for c in range(0, TRIALS, CHUNK)]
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
        st = np.concatenate([p["stat"] for p in ps])
        row = {"family": key[0],
               "margin_over_floor": float(ps[0]["delta0"] / np.sqrt(ps[0]["phi2"]))
               if key[0] == PLANE else key[1], "location": key[2],
               "delta0": ps[0]["delta0"], "true_w2": ps[0]["true_w2"],
               "trials": int(k), "rank": ps[0]["rank"], "scale_ratio": ps[0]["scale_ratio"],
               "relative_floor_median": float(np.median(
                   np.concatenate([p["relative_floor"] for p in ps]))),
               "theta_rel_error": float(st.mean() / ps[0]["true_w2"] ** 2 - 1)
               if ps[0]["true_w2"] > 0 else None,
               "flagged": sum(p["flagged"] for p in ps) / k,
               "p_equiv|guarded": sum(p["guarded"] for p in ps) / k,
               "cantelli_cover": sum(p["cantelli_cover"] for p in ps) / k,
               "p_equiv|cantelli": sum(p["cantelli_equiv"] for p in ps) / k}
        sd = float(np.std(np.concatenate([p["d2"] for p in ps]), ddof=1))
        for key2 in ("hybrid", "limit"):
            row[f"{key2}_sd_ratio"] = float(np.sqrt(np.mean(np.concatenate(
                [p[key2] for p in ps]))) / sd)
        for t in ps[0]["equivalent"]:
            row["p_equiv|" + t] = sum(p["equivalent"][t] for p in ps) / k
        for s in ps[0]["ucb_cover"]:
            row["ucb_cover|" + s] = sum(p["ucb_cover"][s] for p in ps) / k
        rows.append(row)
    leg = run_tasks(legacy, [0, 1, 2], workers=a.workers)
    laws = [("collapse", m) for m in MARGINS] + [(PLANE, 0.0), ("contraction", 1.0)]
    dt = [(f, m, c) for f, m in laws for c in range(0, 200, 25)]
    hits = run_tasks(drift_check, dt, workers=a.workers, label="drift", progress_every=20)
    drift = [{"family": f, "margin_over_floor": m, "trials": 200, "raised": sum(
        h for t, h in zip(dt, hits) if t[:2] == (f, m)) / 200} for f, m in laws]
    print("  drift check raised:", drift)
    margins = _margins()
    mp = run_tasks(margin_power, list(range(0, 10 * CHUNK, CHUNK)), workers=a.workers)
    mpower = {k: sum(h[k] for h in mp) / (10 * CHUNK) for k in margins}
    print("  margins", margins, "power at Q = P", mpower)
    art.save("equivalence_test.json", {
        "_definition": ("probability of declaring equivalence and coverage of the "
                        "plug-in upper bound at true boundary laws, at Q = P and at "
                        "interior laws; and the release-3.3 statistic-space test at a "
                        "true boundary"),
        "d": D, "n_per_side": N_SIDE, "trials": TRIALS, "alpha": 0.05,
        "null": {"phi2": phi2, "floor": float(np.sqrt(phi2)), "sd_d2": s0,
                 "lam_max": lam_max, "tau2": tau2},
        "minimum_establishable_margin": margins,
        "power_at_minimum_margin": mpower, "rows": rows, "legacy": leg,
        "drift_check": drift,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)
    for r in rows:
        if r.get("unreachable"):
            continue
        print(f"  {r['family']:<12} {r['margin_over_floor']:.1f} {r['location']:<9} "
              f"free/obs {r['p_equiv|none|observed']:.3f} geo/obs "
              f"{r['p_equiv|geometric|observed']:.3f} geo/bnd {r['p_equiv|geometric|boundary']:.3f}"
              f"  ucb obs {r['ucb_cover|observed']:.3f} flagged {r['flagged']:.3f} guarded "
              f"{r['p_equiv|guarded']:.3f} cantelli {r['cantelli_cover']:.3f}/"
              f"{r['p_equiv|cantelli']:.3f} se/sd {r['hybrid_sd_ratio']:.2f} "
              f"{r['limit_sd_ratio']:.2f}", flush=True)


if __name__ == "__main__":
    main()
