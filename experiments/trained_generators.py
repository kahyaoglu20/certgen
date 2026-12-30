"""Validation of the design step on trained generators (Section 8, Appendix B.8).

The design step states, before any model is trained, which differences
between two generators a comparison with n rows per side resolves. This study
tests that statement on trained tabular generators. The protocol below was
fixed before any generator was trained.

Cells     letter:E1 and adult:E1, the two ends proposed by the review, and a
          middle cell chosen by rule: among the E1 cells with at least 4000
          rows outside the analysis pool, the one whose atlas ratio rho^2 at
          n = 1000 (results/resolution_atlas.json) is closest on the log scale
          to the geometric mean of the ratios of the two ends.
Split     the generators are trained on 4000 rows outside the pool (all of
          letter's), in the pool's coordinates. Every evaluation reference is
          drawn from the pool of 16000 rows, which no generator sees.
Models    four standard generators (experiments/_generators.py): a Gaussian
          copula, a 16-component Gaussian mixture, a variational autoencoder
          and a denoising diffusion model, each trained with seeds 0-4. The
          copula's fit is deterministic, so its five copies are one model;
          they are a control, since pairs among them have no difference.
Design    from the pool alone: the squared floor phi2_P(n) at every n, and
          paired pilots at n0 = 500 (40 replicates) of two independent samples
          of the independent-columns reference T1 (primary) and of T1 against
          the Gaussian T2 with the pool's mean and covariance (secondary). The
          predicted paired spread is s(n) = s(n0) (n0 / n)^{1/2} and the
          minimum detectable difference MDD(n) = (z_{0.975} + z_{0.80}) s(n).
          The pilots are also run at every n, to separate the transfer of the
          spread from its extrapolation in n.
Study     for n in {500, 1000, 2000, 4000}, 40 replicates: a fresh reference of
          n pool rows shared by all 20 models, a fresh sample of n rows from
          each, D^2 and its optimal potentials; ten generator self-pairs per
          model and n give phi2_Q (pooled over identical models).
Analysis  (1) Pairs of trained models (190 per cell): the paired difference
          e = D^2_A - D^2_B - sqrt(phi2_P) (sqrt(phi2_QA) - sqrt(phi2_QB)) of
          the geometric-debiased distances; its spread over replicates
          against s(n); the per-study standard error from the potentials,
          sqrt((Var(u_A - u_B) + Var v_A + Var v_B) / n), against that
          spread; and, with two-fold cross-fitting over the replicates, the
          predicted power Phi(|m|/s(n) - z) + Phi(-|m|/s(n) - z), m the mean
          of e on one half, against the rejection rate of the per-study test
          |e| > z_{0.975} se on the other half. Pairs within the copula give
          the size of that test.
          (2) Generator classes: the two-way decomposition of D^2 over seeds
          and replicates into training, reference and residual variance at
          every n, with the F test of no training variance, and the
          inflation of the minimum detectable difference for a comparison of
          two training procedures from one training run each.
          (3) The full report of certgen.evaluate at n = 1000 for every model.
          (4) The corrected distance across sizes (added in release 5.0.0):
          for every model the corrected distance at every n with its standard
          error (delta method), its drift from n = 500 to 4000 in units of
          MDD(4000), the slope of the mean of D^2 on the geometric correction
          sqrt(phi2_P phi2_Q) across the four sizes (one on the scalar-affine
          family), the relative floor phi2_Q / phi2_P and the scale ratio
          tau2_Q / tau2_P (total variances; tau2_Q from 20000 rows of the
          model, stage `scale`); and the sign stability of the pairs declared
          resolvable at 500 or at 4000.
          (5) Added in release 5.1.0, from the same raw measurements: the
          cross-fitted classification (declared resolvable from the mean of
          one half, power on the other half, both halves in turn); a
          bootstrap interval for the size over the replicate blocks,
          stratified by cell and size; the paired spread with the
          finite-population loss of its reference component added back,
          (sd_obs^2 + (n/N) Var(u_A - u_B)/n)^{1/2}; intervals for the
          training-to-sampling ratios on the scale of the total sampling
          variance; and the pilot's spread against the observed one by cell
          and pair of classes. Every field of release 5.0.0 is unchanged.
          (6) Changed in release 5.3.1: the training variance is that of the
          debiased distance, which a comparison uses, and no longer that of
          D^2, whose level also moves with the floor of each model; the noise
          of the floors is taken out, and the old values are kept as `raw`.

    python experiments/trained_generators.py [--workers K] [--analyse]

Reads results/resolution_atlas.json and the cached tables. Writes the trained
models to experiments/_cache/trained, the raw measurements to
results/trained_generators_raw.json (resumable by stage) and the analysis to
results/trained_generators.json (about 12 CPU hours).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import itertools  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402
from scipy.stats import f as f_dist  # noqa: E402
from scipy.stats import norm  # noqa: E402

import _artifacts as art  # noqa: E402
import _benchmarks as B  # noqa: E402
import _generators as G  # noqa: E402
from _parallel import run_tasks  # noqa: E402

ENDS = ("letter:E1", "adult:E1")
N_TRAIN = 4000
SEEDS = tuple(range(5))
N_GRID = (500, 1000, 2000, 4000)
REPS = 40
N0 = 500
PILOT_REPS = 40
SELF_PAIRS = 10
SCALE_ROWS = 20000
EVAL_N = 1000
EVAL_PERM = 99
BOOT_DRAWS = 20000              # cluster bootstrap of the size (release 5.1.0)
NEAR = (0.8, 1.25)              # window about the MDD (release 5.2.0)
ALPHA, POWER = 0.05, 0.80
Z_A = float(norm.ppf(1 - ALPHA / 2))
MULT = float(Z_A + norm.ppf(POWER))
RAW = "trained_generators_raw.json"
OUT = "trained_generators.json"
MODEL_DIR = os.path.join(B.CACHE, "trained")
MODELS = [(g, s) for g in G.GENERATORS for s in SEEDS]
# Longest tasks first, so that the pool of workers drains evenly.
COST = {"train": lambda t: -G.GENERATORS.index(t[1]),
        "design": lambda t: -t[2],
        "self": lambda t: -t[2],
        "reps": lambda t: -t[1],
        "scale": lambda t: -G.GENERATORS.index(MODELS[t[1]][0]),
        "evaluate": lambda t: -t[1]}


def crc(s: str) -> int:
    return zlib.crc32(s.encode())


# ------------------------------------------------------------------- cells

def rows_outside(tag):
    """Rows outside the pool in the cache (0 when the pool is the whole table)."""
    p = B._path(tag, "outside")
    return int(np.load(p, mmap_mode="r").shape[0]) if os.path.exists(p) else 0


def choose_cells():
    """The two ends and the middle cell of the pre-specified rule."""
    atlas = art.load("resolution_atlas.json")
    rho = {c["table"]: c["rho2"] for c in atlas["cells"] if c["n_per_side"] == 1000}
    target = 0.5 * (np.log(rho[ENDS[0]]) + np.log(rho[ENDS[1]]))
    eligible = [t for t, _, e in B.cells() if e == "E1" and t not in ENDS
                and rows_outside(t) >= N_TRAIN and t in rho and rho[t] > 0]
    middle = min(eligible, key=lambda t: abs(np.log(rho[t]) - target))
    return [ENDS[0], middle, ENDS[1]], {
        "rho2_at_1000": {t: rho[t] for t in [ENDS[0], ENDS[1]] + eligible},
        "eligible": eligible, "log_target": float(target), "middle": middle}


def training_rows(tag):
    O = B.outside(tag)
    rng = np.random.default_rng([1817, crc(tag)])
    return O[rng.choice(len(O), N_TRAIN, replace=False)] if len(O) > N_TRAIN else O


def model_path(tag, g, s):
    return os.path.join(MODEL_DIR, tag.replace(":", "_"), f"{g}-{s}.npz")


_LOADED = {}


def models(tag):
    if tag not in _LOADED:
        _LOADED[tag] = [G.load(model_path(tag, g, s)) for g, s in MODELS]
    return _LOADED[tag]


def identity_groups(ms):
    """Indices of models with identical parameters (the copula's copies)."""
    keys = []
    for m in ms:
        h = zlib.crc32(b"".join(np.ascontiguousarray(m[k]).tobytes() for k in sorted(m)
                                if k not in ("seed", "train_seconds")))
        keys.append(h)
    return [[j for j, k in enumerate(keys) if k == key] for key in keys]


# ------------------------------------------------------------------- tasks

def train_task(task):
    tag, g, s = task
    path = model_path(tag, g, s)
    if not os.path.exists(path):
        G.save(path, G.fit(g, training_rows(tag), s))
    m = G.load(path)
    return {"tag": tag, "gen": g, "seed": s, "train_seconds": float(m["train_seconds"]),
            "final_loss": float(m["final_loss"]) if "final_loss" in m else None,
            "converged": bool(m["converged"]) if "converged" in m else None}


def design_task(task):
    tag, kind, n = task
    import certgen as cg
    P = B.pool(tag)
    if kind == "floor":
        nm = cg.null_moments(P, n, n_draws=40, seed=crc(tag) + n)
        return {"tag": tag, "kind": kind, "n": n, "phi2": nm.phi2, "sd_d2": nm.sd_d2,
                "se_phi2": nm.se_phi2}
    blocks = B.column_blocks(tag)
    mu, S = P.mean(0), np.cov(P, rowvar=False)
    rng = np.random.default_rng([1818, crc(tag), n, crc(kind)])
    diffs = []
    for _ in range(PILOT_REPS):
        X = P[rng.choice(len(P), n, replace=False)]
        A = B.t1_blocks(P, n, rng, blocks)
        Bg = (B.t1_blocks(P, n, rng, blocks) if kind == "T1-T1"
              else rng.multivariate_normal(mu, S, size=n))
        diffs.append(cg.w2_squared(X, A) - cg.w2_squared(X, Bg))
    return {"tag": tag, "kind": kind, "n": n, "sd_pair": float(np.std(diffs, ddof=1)),
            "mean_diff": float(np.mean(diffs))}


def self_task(task):
    tag, j, n = task
    import certgen as cg
    m = models(tag)[j]
    vals = []
    for k in range(SELF_PAIRS):
        rng = np.random.default_rng([1819, crc(tag), j, n, k])
        vals.append(cg.w2_squared(G.sample(m, n, rng), G.sample(m, n, rng)))
    return {"tag": tag, "model": j, "n": n, "d2": vals}


def scale_task(task):
    """Total variance of SCALE_ROWS rows of one model (release 5.0.0)."""
    tag, j = task
    import certgen as cg
    m = models(tag)[j]
    Y = G.sample(m, SCALE_ROWS, np.random.default_rng([1822, crc(tag), j]))
    return {"tag": tag, "model": j, "tau2": cg.total_variance(Y)}


def rep_task(task):
    tag, n, r = task
    import certgen as cg
    P = B.pool(tag)
    rng = np.random.default_rng([1820, crc(tag), n, r])
    X = P[rng.choice(len(P), n, replace=False)]
    d2, var_v, U = [], [], []
    for j, m in enumerate(models(tag)):
        Y = G.sample(m, n, np.random.default_rng([1821, crc(tag), n, r, j]))
        res = cg.w2_duals(X, Y)
        d2.append(res.d2)
        var_v.append(float(np.var(res.v)))
        U.append(res.u - res.u.mean())
    U = np.array(U)
    C = U @ U.T / n
    iu = np.triu_indices(len(MODELS), 1)
    var_udiff = np.diag(C)[iu[0]] + np.diag(C)[iu[1]] - 2 * C[iu]
    return {"tag": tag, "n": n, "rep": r, "d2": _compact(d2), "var_v": _compact(var_v),
            "var_udiff": _compact(var_udiff)}


def _compact(v):
    """Ten significant digits, enough for every statistic computed from them."""
    return [float(f"{x:.10g}") for x in np.asarray(v, float)]


def eval_task(task):
    tag, j = task
    import certgen as cg
    m = models(tag)[j]
    rep = cg.evaluate(B.pool(tag), G.sampler(m), n_per_side=EVAL_N, n_perm=EVAL_PERM,
                      seed=crc(tag) + j)
    d = rep.to_dict()
    return {"tag": tag, "model": j, "gen": MODELS[j][0], "seed": MODELS[j][1], "report": d}


# ---------------------------------------------------------------- analysis

def clopper_pearson(k, n, level=0.95):
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def anova_two_way(Y):
    """Random-effects decomposition of Y[r, s] (replicates x seeds): seed
    (training), replicate (shared reference) and residual components."""
    R, S = Y.shape
    gm = Y.mean()
    ms_seed = R * np.sum((Y.mean(0) - gm) ** 2) / (S - 1)
    ms_rep = S * np.sum((Y.mean(1) - gm) ** 2) / (R - 1)
    res = Y - Y.mean(0)[None, :] - Y.mean(1)[:, None] + gm
    ms_err = np.sum(res ** 2) / ((S - 1) * (R - 1))
    var_train = max((ms_seed - ms_err) / R, 0.0)
    var_ref = max((ms_rep - ms_err) / S, 0.0)
    F = ms_seed / ms_err
    df1, df2 = S - 1, (S - 1) * (R - 1)
    # interval for theta = var_train / var_err from F / (1 + R theta) ~ F(df1, df2)
    lo = max((F / f_dist.ppf(0.95, df1, df2) - 1) / R, 0.0)
    hi = max((F / f_dist.ppf(0.05, df1, df2) - 1) / R, 0.0)
    # release 5.1.0: the same interval on the scale of train_over_sampling,
    # whose denominator is the total sampling variance var_ref + var_err of
    # one evaluation; the factor var_err / (var_ref + var_err) rests on 39 and
    # 156 degrees of freedom and is treated as known
    k_tot = ms_err / (var_ref + ms_err)
    return {"var_train": float(var_train), "var_ref": float(var_ref), "var_err": float(ms_err),
            "train_over_sampling": float(var_train / (var_ref + ms_err)),
            "train_over_err_ci90": [float(lo), float(hi)],
            "train_over_sampling_ci90": [float(lo * k_tot), float(hi * k_tot)],
            "df_seed": int(df1), "df_err": int(df2),
            "F": float(F), "p_no_training_variance": float(f_dist.sf(F, df1, df2))}


def anova_debiased(Y, corr, corr_se):
    """anova_two_way on the scale of a comparison, the debiased distance
    (release 5.3.1): the correction of every model, sqrt(phi2_P phi2_Q), is
    subtracted, and the variance that the estimated floors add between the seeds
    is taken out of the training variance and of its interval. The result for
    the raw distance is kept under `raw`."""
    raw = anova_two_way(Y)
    R, S = Y.shape
    err, samp = raw["var_err"], raw["var_ref"] + raw["var_err"]
    noise = float(np.mean(np.square(corr_se)))
    ms_seed = R * float(np.var(Y.mean(0) - corr, ddof=1))
    df1, df2 = S - 1, (S - 1) * (R - 1)
    F = ms_seed / err
    var_train = max((ms_seed - err) / R - noise, 0.0)

    def bound(p):
        return max((F / f_dist.ppf(p, df1, df2) - 1) / R * err - noise, 0.0) / samp
    return {"var_train": float(var_train), "var_ref": raw["var_ref"], "var_err": err,
            "train_over_sampling": float(var_train / samp),
            "train_over_sampling_ci90": [float(bound(0.95)), float(bound(0.05))],
            "floor_noise": noise, "df_seed": int(df1), "df_err": int(df2),
            "raw": {k: raw[k] for k in ("var_train", "train_over_sampling",
                                        "train_over_sampling_ci90")}}


def analyse(raw, cells, selection):
    out = {"_definition": ("validation of the design step on trained tabular generators: "
                           "predicted against observed spread, size and power of paired "
                           "comparisons, and the decomposition of training and sampling "
                           "variance"),
           "protocol": {"cells": cells, "selection": selection, "n_train": N_TRAIN,
                        "seeds": list(SEEDS), "n_grid": list(N_GRID), "replicates": REPS,
                        "n0": N0, "pilot_replicates": PILOT_REPS, "self_pairs": SELF_PAIRS,
                        "alpha": ALPHA, "power": POWER, "multiplier": MULT,
                        "generators": {"list": list(G.GENERATORS), "gmm_components":
                                       G.GMM_COMPONENTS, "vae": G.VAE, "ddpm": G.DDPM},
                        "eval_n": EVAL_N, "eval_perm": EVAL_PERM},
           "training": sorted(raw["train"], key=lambda r: (cells.index(r["tag"]),
                                                           G.GENERATORS.index(r["gen"]), r["seed"])),
           "cells": {}}
    pairs = list(itertools.combinations(range(len(MODELS)), 2))
    pool_rows = {"size": [], "calib": [], "ratio": [], "ratio_t2": [], "ratio_at_n": [],
                 "clt": [], "declared": [], "undeclared": [],
                 # release 5.1.0: cross-fitted classification, replicate blocks
                 # of the size test, finite-pool corrected spreads
                 "declared_cf": [], "undeclared_cf": [], "size_blocks": [],
                 "ratio_fpc": [], "clt_fpc": [], "ref_share": [], "by_class_pair": {},
                 # release 5.2.0: (cell, |mean| / MDD, predicted, observed power)
                 # of every half-evaluation
                 "halves": []}
    for tag in cells:
        ms_groups = identity_groups(models(tag))
        cell = {"design": {}, "models": [], "pairs": [], "classes": {}, "evaluate": []}
        floor = {r["n"]: r for r in raw["design"] if r["tag"] == tag and r["kind"] == "floor"}
        pil = {(r["kind"], r["n"]): r for r in raw["design"] if r["tag"] == tag
               and r["kind"] != "floor"}
        for n in N_GRID:
            s_pred = pil[("T1-T1", N0)]["sd_pair"] * np.sqrt(N0 / n)
            s_pred2 = pil[("T1-T2", N0)]["sd_pair"] * np.sqrt(N0 / n)
            cell["design"][str(n)] = {
                "phi2_P": floor[n]["phi2"], "s_pred": float(s_pred), "s_pred_T1T2": float(s_pred2),
                "s_pilot_at_n": pil[("T1-T1", n)]["sd_pair"],
                "s_pilot_T1T2_at_n": pil[("T1-T2", n)]["sd_pair"],
                "mdd": float(MULT * s_pred)}
        for n in N_GRID:
            dz = cell["design"][str(n)]
            phi2P, s_pred = dz["phi2_P"], dz["s_pred"]
            reps = sorted([r for r in raw["reps"] if r["tag"] == tag and r["n"] == n],
                          key=lambda r: r["rep"])
            D2 = np.array([r["d2"] for r in reps])                 # R x M
            Vv = np.array([r["var_v"] for r in reps])
            Vud = np.array([r["var_udiff"] for r in reps])         # R x pairs
            selfv = {r["model"]: r["d2"] for r in raw["self"] if r["tag"] == tag and r["n"] == n}
            selfq = [np.array([x for k in ms_groups[j] for x in selfv[k]])
                     for j in range(len(MODELS))]
            phi2Q = np.array([v.mean() for v in selfq])
            corr = np.sqrt(phi2P * phi2Q)
            se_P = floor[n]["se_phi2"]
            corr_se = np.array([0.5 * np.sqrt(phi2P / phi2Q[j])
                                * selfq[j].std(ddof=1) / np.sqrt(selfq[j].size)
                                for j in range(len(MODELS))])
            for j, (g, s) in enumerate(MODELS):
                if n == N_GRID[0]:
                    cell["models"].append({"gen": g, "seed": s, "by_n": {}})
                # standard error of the corrected distance (delta method; the
                # reference sample of the floor and of D^2 are independent)
                se_Q = float(selfq[j].std(ddof=1) / np.sqrt(selfq[j].size))
                se_deb = np.sqrt(D2[:, j].var(ddof=1) / REPS
                                 + 0.25 * phi2Q[j] / phi2P * se_P ** 2
                                 + 0.25 * phi2P / phi2Q[j] * se_Q ** 2)
                cell["models"][j]["by_n"][str(n)] = {
                    "d2_mean": float(D2[:, j].mean()), "d2_sd": float(D2[:, j].std(ddof=1)),
                    "phi2_Q": float(phi2Q[j]), "relative_floor": float(phi2Q[j] / phi2P),
                    "debiased_mean": float(D2[:, j].mean() - corr[j]),
                    "debiased_se": float(se_deb)}
            half = [np.arange(REPS) % 2 == 0, np.arange(REPS) % 2 == 1]
            # the reference of every replicate is drawn without replacement
            # from the pool, so across replicates the reference component
            # Var(u_A - u_B) / n of the paired variance is reduced by the
            # finite-population factor 1 - n / N
            f_pool = n / B.POOL_ROWS
            rej_ident = np.zeros(REPS, int)
            for p, (a, b) in enumerate(pairs):
                e = D2[:, a] - D2[:, b] - (corr[a] - corr[b])
                se = np.sqrt((Vud[:, p] + Vv[:, a] + Vv[:, b]) / n)
                rej = np.abs(e) > Z_A * se
                pred, obs, decl = [], [], []
                for h in (0, 1):
                    mu = e[half[h]].mean()
                    q = abs(mu) / s_pred
                    pred.append(norm.cdf(q - Z_A) + norm.cdf(-q - Z_A))
                    obs.append(rej[half[1 - h]].mean())
                    decl.append(bool(abs(mu) >= MULT * s_pred))
                sd_obs = float(e.std(ddof=1))
                ref_var = float(Vud[:, p].mean() / n)
                gen_var = float((Vv[:, a] + Vv[:, b]).mean() / n)
                sd_fpc = float(np.sqrt(sd_obs ** 2 + f_pool * ref_var))
                same = ms_groups[a] == ms_groups[b]
                kind = ("identical" if same else
                        "within_class" if MODELS[a][0] == MODELS[b][0] else "between_class")
                row = {"n": n, "a": a, "b": b, "type": kind, "mean": float(e.mean()),
                       "sd_obs": sd_obs, "sd_obs_over_pred": sd_obs / s_pred,
                       "sd_obs_over_pred_T1T2": sd_obs / dz["s_pred_T1T2"],
                       "sd_obs_over_pilot_at_n": sd_obs / dz["s_pilot_at_n"],
                       "se_clt_over_sd_obs": float(se.mean() / sd_obs),
                       "pred_power": float(np.mean(pred)), "obs_power": float(np.mean(obs)),
                       "rejections": int(rej.sum()),
                       "declared_resolvable": bool(abs(e.mean()) >= MULT * s_pred),
                       "declared_by_half": decl, "obs_power_other_half": [float(x) for x in obs],
                       "sd_obs_fpc": sd_fpc, "reference_share": ref_var / (ref_var + gen_var)}
                cell["pairs"].append(row)
                if kind == "identical":
                    pool_rows["size"].append(int(rej.sum()))
                    rej_ident += rej
                else:
                    for h in (0, 1):
                        (pool_rows["declared_cf"] if decl[h]
                         else pool_rows["undeclared_cf"]).append(obs[h])
                        q = abs(e[half[h]].mean()) / (MULT * s_pred)
                        pool_rows["halves"].append((tag, float(q), float(pred[h]),
                                                    float(obs[h])))
                    pool_rows["ratio_fpc"].append(sd_fpc / s_pred)
                    pool_rows["clt_fpc"].append(float(se.mean() / sd_fpc))
                    pool_rows["ref_share"].append(row["reference_share"])
                    cp = (tag, "-".join(sorted((MODELS[a][0], MODELS[b][0]))))
                    pool_rows["by_class_pair"].setdefault(cp, []).append(sd_obs / s_pred)
                    pool_rows["calib"].append((row["pred_power"], row["obs_power"]))
                    pool_rows["ratio"].append(row["sd_obs_over_pred"])
                    pool_rows["ratio_t2"].append(row["sd_obs_over_pred_T1T2"])
                    pool_rows["ratio_at_n"].append(row["sd_obs_over_pilot_at_n"])
                    pool_rows["clt"].append(row["se_clt_over_sd_obs"])
                    (pool_rows["declared"] if row["declared_resolvable"]
                     else pool_rows["undeclared"]).append(row["obs_power"])
            pool_rows["size_blocks"] += [(tag, n, int(k)) for k in rej_ident]
            for g in G.GENERATORS:
                idx = [j for j, (gg, _) in enumerate(MODELS) if gg == g]
                cell["classes"].setdefault(g, {})[str(n)] = (
                    anova_debiased(D2[:, idx], corr[idx], corr_se[idx])
                    if len({ms_groups[j][0] for j in idx}) > 1 else
                    anova_debiased(D2[:, idx], corr[idx], 0.0 * corr_se[idx]))
        # class comparisons from one training run each
        top = str(N_GRID[-1])
        comp = []
        for g1, g2 in itertools.combinations(G.GENERATORS, 2):
            i1 = [j for j, (gg, _) in enumerate(MODELS) if gg == g1]
            i2 = [j for j, (gg, _) in enumerate(MODELS) if gg == g2]
            delta = float(np.mean([cell["models"][j]["by_n"][top]["debiased_mean"] for j in i1])
                          - np.mean([cell["models"][j]["by_n"][top]["debiased_mean"] for j in i2]))
            by_n = {}
            for n in N_GRID:
                v_tr = (cell["classes"][g1][str(n)]["var_train"]
                        + cell["classes"][g2][str(n)]["var_train"])
                sds = [r["sd_obs"] for r in cell["pairs"] if r["n"] == n
                       and {MODELS[r["a"]][0], MODELS[r["b"]][0]} == {g1, g2}]
                v_s = float(np.mean(np.square(sds)))
                by_n[str(n)] = {"var_sampling_pair": v_s, "var_training_pair": v_tr,
                                "mdd_single_run": float(MULT * np.sqrt(v_s + v_tr)),
                                "inflation": float(np.sqrt(1 + v_tr / v_s)),
                                "resolvable_single_run": bool(abs(delta) >= MULT * np.sqrt(v_s + v_tr))}
            v_tr_top = by_n[top]["var_training_pair"]
            comp.append({"classes": [g1, g2], "delta_debiased_at_top": delta,
                         "mdd_limit_single_run": float(MULT * np.sqrt(v_tr_top)),
                         "by_n": by_n})
        cell["class_comparisons"] = comp
        cell["corrected"] = corrected_across_sizes(raw, tag, cell)
        cell["evaluate"] = sorted([r for r in raw.get("evaluate", []) if r["tag"] == tag],
                                  key=lambda r: r["model"])
        out["cells"][tag] = cell

    def quant(v):
        v = np.asarray(v, float)
        return {"n": int(v.size), "median": float(np.median(v)),
                "q10": float(np.quantile(v, 0.10)), "q90": float(np.quantile(v, 0.90))}
    k, nn = int(np.sum(pool_rows["size"])), REPS * len(pool_rows["size"])
    cal = np.array(pool_rows["calib"])
    bins = np.linspace(0, 1, 6)
    calib = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (cal[:, 0] >= lo) & ((cal[:, 0] < hi) | (hi == 1.0))
        if sel.any():
            calib.append({"bin": [float(lo), float(hi)], "pairs": int(sel.sum()),
                          "mean_predicted": float(cal[sel, 0].mean()),
                          "mean_observed": float(cal[sel, 1].mean())})
    out["summary"] = {
        "size_identical_pairs": {"rejections": k, "tests": nn, "rate": k / nn if nn else None,
                                 "ci95": clopper_pearson(k, nn) if nn else None},
        "sd_obs_over_pred": quant(pool_rows["ratio"]),
        "sd_obs_over_pred_T1T2": quant(pool_rows["ratio_t2"]),
        "sd_obs_over_pilot_at_n": quant(pool_rows["ratio_at_n"]),
        "se_clt_over_sd_obs": quant(pool_rows["clt"]),
        "power_calibration": calib,
        "mean_abs_power_error": float(np.mean(np.abs(cal[:, 0] - cal[:, 1]))),
        "declared_resolvable": {"pairs": len(pool_rows["declared"]),
                                "mean_observed_power": float(np.mean(pool_rows["declared"]))
                                if pool_rows["declared"] else None},
        "declared_unresolvable": {"pairs": len(pool_rows["undeclared"]),
                                  "mean_observed_power": float(np.mean(pool_rows["undeclared"]))
                                  if pool_rows["undeclared"] else None},
        "sign_stability": {k: int(sum(out["cells"][t]["corrected"]["sign_stability"][k]
                                      for t in cells))
                           for k in ("pairs_resolvable_at_ends", "flips_between_ends",
                                     "pairs_resolvable_at_two_sizes",
                                     "flips_between_two_sizes")}}
    S = out["summary"]
    # release 5.1.0 (review of 5.0.0). (1) The classification above uses the
    # mean over all replicates and the rejection rate on the same replicates;
    # the cross-fitted version classifies on one half and measures the power
    # on the other, both halves in turn (2 x 2160 half-evaluations).
    cf, ucf = pool_rows["declared_cf"], pool_rows["undeclared_cf"]
    S["declared_resolvable_cross_fitted"] = {
        "half_evaluations": len(cf), "mean_observed_power": float(np.mean(cf)) if cf else None}
    S["declared_unresolvable_cross_fitted"] = {
        "half_evaluations": len(ucf), "mean_observed_power": float(np.mean(ucf)) if ucf else None}
    # (2) The tests on identical copies are dependent within a replicate (one
    # shared reference; each sample in several pairs): a bootstrap over the
    # replicate blocks, stratified by cell and size, replaces the binomial
    # interval. Blocks of one cell and size still share pool rows.
    blocks = pool_rows["size_blocks"]
    if blocks:
        per_block = nn // len(blocks)
        strata = {}
        for i, (tag, n, _) in enumerate(blocks):
            strata.setdefault((tag, n), []).append(i)
        kb = np.array([b[2] for b in blocks], float)
        brng = np.random.default_rng(1823)
        boot = np.array([sum(kb[brng.choice(ix, len(ix))].sum() for ix in strata.values())
                         for _ in range(BOOT_DRAWS)]) / nn
        rate = k / nn
        S["size_identical_pairs"].update({
            "blocks": len(blocks), "tests_per_block": int(per_block),
            "bootstrap_draws": BOOT_DRAWS,
            "ci95_cluster_bootstrap": [float(np.quantile(boot, 0.025)),
                                       float(np.quantile(boot, 0.975))],
            "design_effect": float(boot.var() / (rate * (1 - rate) / nn)) if 0 < rate < 1
            else None})
    # (3) The spread over replicates is conditional on the pool; adding back
    # the finite-population loss of the reference component gives the spread
    # of independent references.
    S["sd_obs_fpc_over_pred"] = quant(pool_rows["ratio_fpc"])
    S["se_clt_over_sd_obs_fpc"] = quant(pool_rows["clt_fpc"])
    S["reference_share"] = quant(pool_rows["ref_share"])
    # (4) The pilot's spread against the observed one, by cell and pair of classes
    S["sd_obs_over_pred_by_class_pair"] = [
        {"cell": tag, "classes": cp, "pairs": len(v), "median": float(np.median(v)),
         "q90": float(np.quantile(v, 0.9)), "max": float(np.max(v))}
        for (tag, cp), v in sorted(pool_rows["by_class_pair"].items())]
    # release 5.2.0. The mean power of the declared comparisons is dominated by
    # differences far above the MDD, whose power is one under any reasonable
    # rule. The rule is tested where |mean| is close to the MDD: predicted and
    # observed power there, over all cells and by cell.
    H = pool_rows["halves"]
    q, pw, ob = (np.array([h[k] for h in H], float) for k in (1, 2, 3))
    tg = np.array([h[0] for h in H])

    def window(sel):
        return {"half_evaluations": int(sel.sum()),
                "mean_predicted_power": float(pw[sel].mean()),
                "mean_observed_power": float(ob[sel].mean())}
    near = (q >= NEAR[0]) & (q < NEAR[1])
    S["near_threshold"] = {"window": list(NEAR), **window(near),
                           "by_cell": {t: window(near & (tg == t)) for t in cells}}
    S["declared_far"] = {"from_multiple": 2.0, **window(q >= 2.0),
                         "share_of_declared": float((q >= 2.0).sum() / (q >= 1.0).sum())}
    S["declared_predicted_power"] = float(pw[q >= 1.0].mean())
    S["second_stage"] = second_stage(raw, cells, out)
    return out


def second_stage(raw, cells, out):
    """Exploratory (release 5.2.0): the spread extrapolated from n0 = 500 by
    n^{-1/2}, taken from the trained models instead of the T1 pilot.

    Three variants, all reported: the potentials of the first replicate, the
    potentials averaged over the first ten, and the standard deviation of the
    paired difference over the first ten. Each gives a predicted power for
    every pair of distinct models at the larger sizes from the mean difference
    on one half of the replicates; the error is against the rejection rate on
    the other half. The replicates at n0 and at the larger sizes have
    independent seeds."""
    pairs = list(itertools.combinations(range(len(MODELS)), 2))
    err = {k: [] for k in ("pilot_T1", "potentials_1", "potentials_10", "sd_10")}
    for tag in cells:
        c = out["cells"][tag]
        same = {(p["a"], p["b"]) for p in c["pairs"] if p["type"] == "identical"}
        data = {}
        for n in N_GRID:
            reps = sorted([r for r in raw["reps"] if r["tag"] == tag and r["n"] == n],
                          key=lambda r: r["rep"])
            data[n] = [np.array([r[k] for r in reps]) for k in ("d2", "var_v", "var_udiff")]
        D0, V0, U0 = data[N0]
        for n in N_GRID[1:]:
            D2, Vv, Vud = data[n]
            dz = c["design"][str(n)]
            corr = np.sqrt(dz["phi2_P"] * np.array(
                [m["by_n"][str(n)]["phi2_Q"] for m in c["models"]]))
            for p, (a, b) in enumerate(pairs):
                if (a, b) in same:
                    continue
                e = D2[:, a] - D2[:, b] - (corr[a] - corr[b])
                rej = np.abs(e) > Z_A * np.sqrt((Vud[:, p] + Vv[:, a] + Vv[:, b]) / n)
                w = U0[:, p] + V0[:, a] + V0[:, b]
                s = {"pilot_T1": dz["s_pred"], "potentials_1": np.sqrt(w[0] / n),
                     "potentials_10": np.sqrt(w[:10].mean() / n),
                     "sd_10": (D0[:10, a] - D0[:10, b]).std(ddof=1) * np.sqrt(N0 / n)}
                for h in (0, 1):
                    fit = np.arange(REPS) % 2 == h
                    m = abs(e[fit].mean())
                    for k, sk in s.items():
                        pr = norm.cdf(m / sk - Z_A) + norm.cdf(-m / sk - Z_A)
                        err[k].append(abs(pr - rej[~fit].mean()))
    return {"sizes": list(N_GRID[1:]), "half_evaluations": len(err["sd_10"]),
            "mean_abs_power_error": {k: float(np.mean(v)) for k, v in err.items()}}


def corrected_across_sizes(raw, tag, cell):
    """(4) The corrected distance of every model across the sizes: drift,
    slope of D^2 on the correction, relative floor and scale ratio, and the
    sign stability of the pairs declared resolvable (release 5.0.0)."""
    tau2_P = float(B.pool(tag).var(axis=0, ddof=1).sum())
    tau2_Q = {r["model"]: r["tau2"] for r in raw["scale"] if r["tag"] == tag}
    lo, hi = str(N_GRID[0]), str(N_GRID[-1])
    mdd_top = cell["design"][hi]["mdd"]
    out = {"tau2_P": tau2_P, "mdd_top": mdd_top, "models": [], "classes": {}}
    for j, (g, s) in enumerate(MODELS):
        bn = cell["models"][j]["by_n"]
        x = np.array([np.sqrt(cell["design"][str(n)]["phi2_P"] * bn[str(n)]["phi2_Q"])
                      for n in N_GRID])
        y = np.array([bn[str(n)]["d2_mean"] for n in N_GRID])
        drift = bn[hi]["debiased_mean"] - bn[lo]["debiased_mean"]
        drift_se = float(np.hypot(bn[hi]["debiased_se"], bn[lo]["debiased_se"]))
        scale = float(tau2_Q[j] / tau2_P)
        cell["models"][j]["scale_ratio"] = scale
        out["models"].append({"gen": g, "seed": s, "slope": float(np.polyfit(x, y, 1)[0]),
                              "drift": float(drift), "drift_se": drift_se,
                              "drift_over_mdd": float(drift / mdd_top), "scale_ratio": scale})
    for g in G.GENERATORS:
        idx = [j for j, (gg, _) in enumerate(MODELS) if gg == g]
        ms = [out["models"][j] for j in idx]
        deb = {str(n): float(np.mean([cell["models"][j]["by_n"][str(n)]["debiased_mean"]
                                      for j in idx])) for n in N_GRID}
        relf = {str(n): float(np.mean([cell["models"][j]["by_n"][str(n)]["relative_floor"]
                                       for j in idx])) for n in N_GRID}
        out["classes"][g] = {
            "debiased_mean": deb, "relative_floor": relf,
            "drift": deb[hi] - deb[lo],
            "drift_relative": deb[hi] / deb[lo] - 1 if deb[lo] > 0 else None,
            "drift_over_mdd": (deb[hi] - deb[lo]) / mdd_top,
            "slope_min": min(m["slope"] for m in ms), "slope_max": max(m["slope"] for m in ms),
            "scale_ratio": float(np.mean([m["scale_ratio"] for m in ms])),
            "max_abs_drift_z": float(max(abs(m["drift"]) / m["drift_se"] for m in ms))}
    by_pair = {}
    for r in cell["pairs"]:
        by_pair.setdefault((r["a"], r["b"]), {})[r["n"]] = r
    ends = flips = two = flips_two = 0
    for v in by_pair.values():
        if v[N_GRID[0]]["type"] == "identical":
            continue
        a, b = v[N_GRID[0]], v[N_GRID[-1]]
        if a["declared_resolvable"] or b["declared_resolvable"]:
            ends += 1
            flips += int((a["mean"] > 0) != (b["mean"] > 0))
        for n1, n2 in itertools.combinations(N_GRID, 2):
            if v[n1]["declared_resolvable"] and v[n2]["declared_resolvable"]:
                two += 1
                flips_two += int((v[n1]["mean"] > 0) != (v[n2]["mean"] > 0))
    out["sign_stability"] = {"pairs_resolvable_at_ends": ends, "flips_between_ends": flips,
                             "pairs_resolvable_at_two_sizes": two,
                             "flips_between_two_sizes": flips_two}
    return out


# -------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--analyse", action="store_true", help="only re-run the analysis")
    a = ap.parse_args(argv)
    t0 = time.time()
    cells, selection = choose_cells()
    print("cells:", cells, flush=True)
    raw = art.load(RAW) if art.exists(RAW) else {}
    if raw.get("cells") not in (None, cells):
        raise SystemExit(f"{RAW} was measured on {raw['cells']}, not {cells}")
    raw["cells"] = cells
    stages = [
        ("train", train_task, [(t, g, s) for t in cells for g, s in MODELS]),
        ("design", design_task, [(t, k, n) for t in cells for k in ("T1-T1", "T1-T2")
                                 for n in sorted(set(N_GRID) | {N0})]
         + [(t, "floor", n) for t in cells for n in N_GRID]),
        ("self", self_task, [(t, j, n) for t in cells for j in range(len(MODELS))
                             for n in N_GRID]),
        ("reps", rep_task, [(t, n, r) for t in cells for n in N_GRID for r in range(REPS)]),
        ("scale", scale_task, [(t, j) for t in cells for j in range(len(MODELS))]),
        ("evaluate", eval_task, [(t, j) for t in cells for j in range(len(MODELS))]),
    ]
    for name, fn, tasks in stages:
        if a.analyse or name in raw:
            continue
        for t in cells:
            B.pool(t)
            B.column_blocks(t)
        tasks.sort(key=COST[name])
        print(f"stage {name}: {len(tasks)} tasks", flush=True)
        raw[name] = run_tasks(fn, tasks, workers=a.workers, label=name, progress_every=20)
        art.save(RAW, raw, indent=None, quiet=True)
    out = analyse(raw, cells, selection)
    if a.analyse and art.exists(OUT):
        # keep the time of the run that measured the raw data; record the
        # re-analysis separately
        out["elapsed_s"] = art.load(OUT).get("elapsed_s")
        out["analysis_elapsed_s"] = round(time.time() - t0, 1)
    else:
        out["elapsed_s"] = round(time.time() - t0, 1)
    art.save(OUT, out, indent=1)
    s = out["summary"]
    print(f"size on identical pairs {s['size_identical_pairs']['rate']:.3f} "
          f"{s['size_identical_pairs']['ci95']}; sd_obs/s_pred median "
          f"{s['sd_obs_over_pred']['median']:.2f}; |pred - obs power| "
          f"{s['mean_abs_power_error']:.3f}", flush=True)


if __name__ == "__main__":
    main()
