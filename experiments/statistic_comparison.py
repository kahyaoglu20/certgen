"""Resolution of W2 against other two-sample statistics (Section 4.5, Appendix B.6).

Every statistic is calibrated by the same pooled permutation test (19
permutations, alpha = 0.05), so the comparison is one of power at equal size.
Statistics: the exact squared W2; the unbiased energy distance; the unbiased
MMD^2 with a Gaussian kernel of fixed bandwidth (the median pairwise distance
of the data law); sliced W2 over 512 directions; the Sinkhorn divergence
with eps = 0.05 times the mean squared distance over distinct pairs of the
2n pooled rows, held fixed across permutations. That value is the same for
every relabelling of the pooled rows, so every test is exact by Proposition 7
(certgen.pooled_sinkhorn_eps; up to release 5.0.0 the mean over the cross
block of the observed split was used, which depends on the labels).

  synthetic  P is a centred Gaussian in d = 8 with correlation 0.6^|i-j| and
             n = 500. Alternatives in three families -- a translation along
             the top eigenvector, a contraction m + lam (Y - m), a shrinkage
             of the correlation towards the identity -- at population
             distances W2(P, Q) of 0.5, 1 and 1.5 times the minimum
             detectable shift of W2 (exact, Bures formula), and the null;
             150 trials each.
  tables     the pools of MagicTelescope:E1r and letter:E1r: the reference
             generators T1 (independent variables) and T2 (a Gaussian with the
             pool's mean and covariance) against real references, at
             n in {250, 500}; 150 trials each.

    python experiments/statistic_comparison.py [--workers K]

Writes results/statistic_comparison.json (about 3 CPU hours).
"""
from __future__ import annotations

import argparse
import functools
import time
import zlib

import numpy as np
from scipy.optimize import brentq

import _artifacts as art
from _gaussian import bures
import _benchmarks as B
from _parallel import run_tasks

D, N_SIDE, TRIALS, CHUNK, N_PERM = 8, 500, 150, 25, 19
STATS = ("w2sq", "energy_u", "mmd2_u", "sliced_w2", "sinkhorn")
FACTORS = (0.5, 1.0, 1.5)
TABLE_CELLS = ("MagicTelescope:E1r", "letter:E1r")


def sigma():
    return 0.6 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))


@functools.lru_cache(maxsize=None)
def reference():
    """MDS of W2 at n (from 600 null pairs), bandwidth, top eigenvector."""
    import certgen as cg
    S = sigma()
    L = np.linalg.cholesky(S)
    rng = np.random.default_rng(808)
    d2 = np.array([cg.w2_squared(rng.normal(size=(N_SIDE, D)) @ L.T,
                                 rng.normal(size=(N_SIDE, D)) @ L.T) for _ in range(600)])
    w, U = np.linalg.eigh(S)

    class M:
        pass
    mo = M()
    mo.sd_d2, mo.n, mo.spreads_available, mo.lam_max = float(d2.std(ddof=1)), N_SIDE, True, float(w[-1])
    mds = cg.minimum_detectable_shift(mo)
    Z = rng.normal(size=(500, D)) @ L.T
    from scipy.spatial.distance import pdist
    bw = float(np.median(pdist(Z)))
    return mds, bw, U[:, -1], float(np.trace(S))


def alternative(family, w2):
    S = sigma()
    _, _, top, tau2 = reference()
    if family == "null" or w2 == 0:
        return np.zeros(D), S
    if family == "translation":
        return w2 * top, S
    if family == "contraction":
        return np.zeros(D), (1 - w2 / np.sqrt(tau2)) ** 2 * S
    if family == "shrinkage":
        t = brentq(lambda t: np.sqrt(bures(S, (1 - t) * S + t * np.eye(D))) - w2, 1e-9, 1.0)
        return np.zeros(D), (1 - t) * S + t * np.eye(D)
    raise ValueError(family)


def power_block(task):
    kind, name, value, c0 = task
    import certgen as cg
    rej = {s: 0 for s in STATS}
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([12, zlib.crc32(kind.encode()), zlib.crc32(name.encode()),
                                     int(1000 * value), t])
        if kind == "synthetic":
            mds, bw, _, _ = reference()
            mu, SQ = alternative(name, value * mds)
            X = rng.normal(size=(N_SIDE, D)) @ np.linalg.cholesky(sigma()).T
            Y = mu + rng.normal(size=(N_SIDE, D)) @ np.linalg.cholesky(SQ).T
        else:
            tag, gen = name.split("|")
            n = int(value)
            P = B.pool(tag)
            perm = rng.permutation(len(P))
            X, src = P[perm[:n]], P[perm[n:]]
            if gen == "T1":
                Y = B.t1_blocks(src, n, rng, B.column_blocks(tag))
            else:
                Y = rng.multivariate_normal(src.mean(0), np.cov(src, rowvar=False), size=n)
            from scipy.spatial.distance import pdist
            bw = float(np.median(pdist(src[:500])))
        for s in STATS:
            kw = {}
            if s == "mmd2_u":
                kw = {"bandwidth": bw}
            elif s == "sinkhorn":
                kw = {"eps": cg.pooled_sinkhorn_eps(X, Y, 0.05)}
            elif s == "sliced_w2":
                kw = {"seed": int(t)}
            r = cg.permutation_test(X, Y, n_perm=N_PERM, statistic=s, seed=t,
                                    stat_kwargs=kw)
            rej[s] += int(r.p_hi <= 0.05)
    return {"kind": kind, "name": name, "value": value, "trials": CHUNK, "rejections": rej}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    mds, bw, _, tau2 = reference()
    configs = [("synthetic", "null", 0.0)]
    configs += [("synthetic", fam, f) for fam in ("translation", "contraction", "shrinkage")
                for f in FACTORS]
    for tag in TABLE_CELLS:
        B.column_blocks(tag)
        configs += [("table", f"{tag}|{g}", float(n)) for g in ("T1", "T2") for n in (250, 500)]
    tasks = [(k, nm, v, c) for k, nm, v in configs for c in range(0, TRIALS, CHUNK)]
    parts = run_tasks(power_block, tasks, workers=a.workers, label="power", progress_every=20)
    rows = []
    for k, nm, v in configs:
        ps = [p for p in parts if (p["kind"], p["name"], p["value"]) == (k, nm, v)]
        tr = sum(p["trials"] for p in ps)
        row = {"kind": k, "name": nm, "value": v, "trials": int(tr),
               "power": {s: sum(p["rejections"][s] for p in ps) / tr for s in STATS}}
        if k == "synthetic":
            row["w2_population"] = float(v * mds)
        rows.append(row)
        print(f"  {k:<9} {nm:<26} {v:>6}: " + " ".join(
            f"{s}={row['power'][s]:.2f}" for s in STATS), flush=True)
    art.save("statistic_comparison.json", {
        "_definition": ("power at alpha = 0.05 of the pooled permutation test with five "
                        "statistics, at matched population W2 on a Gaussian law and "
                        "against the reference generators on two benchmark pools"),
        "n_synthetic": N_SIDE, "d": D, "n_perm": N_PERM, "trials": TRIALS,
        "mds_w2": mds, "bandwidth": bw, "tau2": tau2, "rows": rows,
        "elapsed_s": round(time.time() - t0, 1)}, indent=2)


if __name__ == "__main__":
    main()
