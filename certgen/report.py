"""
Reporting an evaluation of a generated sample.

`evaluate` compares a generated sample with real data at a per-side size n
and reports, on the squared scale on which floor and distance add:

  test         the exact pooled permutation test of "same law"
               (certgen.inference); p_hi small = distinguishable, p_lo small
               = closer to the reference than exchangeable splits are (shared
               rows).
  debiased     the corrected squared distance
                   delta^2 = D^2(X, Y) - c(phi2_P, phi2_Q),
               with phi2_P and phi2_Q the squared floors of the data and of
               the generator at n, and c their geometric mean (default; exact
               in expectation for every generator of the scalar-affine family
               m + v + lam (Y - m)) or their arithmetic mean. Its expectation,
               the target theta_n = E D^2 - c, equals W2^2(P, Q) on that
               family; off it theta_n depends on n, and when the two floors
               differ by more than a change of scale explains it lies below
               W2^2 (Section 3.5 of the paper). `corrected_distance_profile`
               measures its drift with n.
  skill        1 - delta^2(P, Q) / delta^2(P, B) against each reference
               generator B: T0 (the mean), T1 (independent columns, the
               `perm` reference of Yang et al., arXiv:2403.10424) and T2 (a
               Gaussian with the real mean and covariance).
  interval     an interval for W2(P, Q): the upper end from W2^2 <= E D^2
               (convexity), which needs no model of the bias, the lower end
               from the measurement bracket of certgen.moments, less z times
               the standard error of the two estimated floors; the sampling
               error of D^2 is sqrt(Var u / n + Var v / n + s0^2) from the
               optimal potentials and the same-law spread, and the coverage
               is asymptotic (manuscript Proposition 9).
  relative floor and scale ratio
               phi2_Q / phi2_P and tau2_Q / tau2_P, with tau2 the total
               variance; both equal lam^2 on the scalar-affine family. A scale
               ratio below SCALE_FLAG (lam < 0.9) flags a generator more
               concentrated than the data, which the raw distance and any
               score that subtracts the data floor alone reward. A relative
               floor that differs from the scale ratio by more than the factor
               COMPLEXITY_FLAG flags floors that differ for a reason other than
               scale (a difference of dependence or of intrinsic dimension),
               the case in which the geometric correction over-corrects.
  leakage      the exact rank test of certgen.leakage.

The columns are standardised with a transform fitted on the real rows outside
the reference, so the pooled rows of the test stay exchangeable. The reference
generators are fitted on the same rows. It does not test whether one model
beats another; that comparison is certgen.comparison.paired_pilot (design)
and, for a formal test, the relative-similarity test of Bounliphone et al.
(ICLR 2016).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.stats import norm

from .baselines import Standardizer, get_baseline
from .discrepancy import clt_variance, w2_squared
from .inference import PermutationResult, permutation_test
from .leakage import READINGS, LeakageReport, leakage_test
from .moments import measurement_bracket, same_law_blocks

__all__ = ["EvaluationReport", "evaluate", "DEFAULT_BASELINES", "debias",
           "leakage_reading", "total_variance", "CorrectedProfile",
           "corrected_distance_profile", "SCALE_FLAG", "COMPLEXITY_FLAG"]

DEFAULT_BASELINES = ("T0_mean", "T1_marginals", "T2_gaussian")
# a generator is flagged as more concentrated than the data when its scale
# ratio is below 0.81, a contraction by lam < 0.9 on the scalar-affine family
SCALE_FLAG = 0.81
# floors are flagged as differing for a reason other than scale when the
# relative floor and the scale ratio differ by more than this factor
COMPLEXITY_FLAG = 1.5


def total_variance(A: np.ndarray) -> float:
    """tau^2: the trace of the sample covariance of the rows of A."""
    A = np.asarray(A, float)
    return float(A.var(axis=0, ddof=1).sum())


def leakage_reading(near_duplicate_ratio: float, scale_ratio: float) -> str:
    """How a leakage flag of the rank test should be read.

    Copying raises the share of near-duplicates (generated rows closer to the
    reference than the 1% quantile of held-out distances); concentration and
    local over-density move it in either direction, depending on the law
    (results/leakage_test.json). An excess is therefore ambiguous, while its
    absence argues against copying. Concentration is read from the scale
    ratio tau2_Q / tau2_P.
    """
    dup, scale = float(near_duplicate_ratio), float(scale_ratio)
    conc = np.isfinite(scale) and scale < SCALE_FLAG
    if np.isfinite(dup) and dup > 1.0:
        return (f"Near-duplicates are {dup:.1f} times as frequent as among held-out "
                "rows. Copying produces such an excess, but so do "
                + (f"concentration (scale ratio {scale:.2f}) and " if conc else "")
                + "a generator that puts more mass than the data where the reference "
                "is dense; inspect the closest generated rows before concluding that "
                "rows were copied.")
    return (f"Near-duplicates are not in excess (ratio {dup:.1f}), whereas copying "
            "would put them in excess: the generated rows are closer at the scale of "
            "typical distances, not of copies, which "
            + (f"concentration (scale ratio {scale:.2f})" if conc else
               "a generator that puts more mass than the data where the reference is "
               "dense")
            + " produces.")


def debias(d2: float, phi2_p: float, phi2_q: float, score: str = "geometric") -> float:
    """D^2 minus the bias correction of `score` ('geometric', 'arithmetic' or
    'none')."""
    if score == "geometric":
        return float(d2 - np.sqrt(max(phi2_p, 0.0) * max(phi2_q, 0.0)))
    if score == "arithmetic":
        return float(d2 - 0.5 * (phi2_p + phi2_q))
    if score == "none":
        return float(d2)
    raise ValueError("score must be 'geometric', 'arithmetic' or 'none'")


@dataclass
class EvaluationReport:
    """Result of `evaluate`. Squared quantities are on the D^2 scale."""
    n_per_side: int
    d_ambient: int
    score: str
    d2: float
    test: PermutationResult
    floor2_real: float
    floor2_gen: float
    debiased_d2: float
    baselines: Dict[str, dict]
    skill: Dict[str, float]
    sd_d2: float
    w2_interval: tuple
    bracket: tuple
    relative_floor: float
    scale_ratio: float
    leakage: Optional[LeakageReport]
    alpha: float
    warnings: List[str] = field(default_factory=list)

    @property
    def distance(self) -> float:
        return float(np.sqrt(self.d2))

    @property
    def dispersion_ratio(self) -> float:
        """Deprecated (releases 4.x): sqrt(relative_floor). Use `relative_floor`
        and `scale_ratio`; the floor ratio mixes scale with complexity."""
        warnings.warn("EvaluationReport.dispersion_ratio is deprecated since 5.0.0; "
                      "use relative_floor (phi2_Q / phi2_P) and scale_ratio "
                      "(tau2_Q / tau2_P)", DeprecationWarning, stacklevel=2)
        return float(np.sqrt(self.relative_floor))

    @property
    def distinguishable(self) -> bool:
        return bool(self.test.p_hi <= self.alpha)

    @property
    def copying(self) -> str:
        """What the copying test establishes: a key of certgen.leakage.READINGS."""
        return self.leakage.reading if self.leakage is not None else "not tested"

    @property
    def valid(self) -> Optional[bool]:
        """Whether the scores can be read as fidelity statements.

        False: generated rows are verbatim copies of real rows, and the scores
        are not fidelity statements. None: undecided, because the copying test
        flags the sample with an excess of near-duplicates, or the sample is
        closer to the reference than exchangeable splits (p_lo <= alpha); shared
        rows produce both signs, but concentration produces the first and chance
        the second in a share alpha of the evaluations of a faultless generator,
        so the closest rows have to be inspected. True otherwise. A flag of the
        rank test alone never makes a report invalid (changed in release 5.3.2).
        """
        if self.copying == "verbatim copies":
            return False
        if self.copying == "undecided" or self.test.p_lo <= self.alpha:
            return None
        return True

    def to_dict(self) -> dict:
        return {"n_per_side": self.n_per_side, "d_ambient": self.d_ambient,
                "score": self.score, "d2": self.d2, "distance": self.distance,
                "p_hi": self.test.p_hi, "p_lo": self.test.p_lo,
                "n_perm": self.test.n_perm, "floor2_real": self.floor2_real,
                "floor2_gen": self.floor2_gen, "debiased_d2": self.debiased_d2,
                "baselines": self.baselines, "skill": self.skill,
                "sd_d2": self.sd_d2, "w2_interval": list(self.w2_interval),
                "bracket": list(self.bracket),
                "relative_floor": self.relative_floor,
                "scale_ratio": self.scale_ratio,
                "leakage": self.leakage.to_dict() if self.leakage else None,
                "copying": self.copying, "valid": self.valid, "alpha": self.alpha,
                "warnings": self.warnings}

    def summary(self) -> str:
        L = [f"n/side={self.n_per_side}  d={self.d_ambient}  score={self.score}",
             f"  D^2 = {self.d2:.6g}  (D = {self.distance:.6g}, sd(D^2) = {self.sd_d2:.3g})",
             f"  same-law permutation test: p_hi = {self.test.p_hi:.4f}  "
             f"p_lo = {self.test.p_lo:.4f}  (B = {self.test.n_perm})",
             f"  squared floors: real {self.floor2_real:.6g}, generator "
             f"{self.floor2_gen:.6g}  -> relative floor {self.relative_floor:.3f}, "
             f"scale ratio {self.scale_ratio:.3f}",
             f"  debiased D^2 = {self.debiased_d2:.6g}",
             f"  W2(P, Q) in [{self.w2_interval[0]:.4g}, {self.w2_interval[1]:.4g}]"
             f"  (two-sided {1 - self.alpha:.0%}, asymptotic)",
             "  ---- reference generators ----"]
        for b, rec in self.baselines.items():
            L.append(f"  {b:<14} D^2={rec['d2']:.6g}  debiased={rec['debiased_d2']:.6g}"
                     f"  skill={self.skill.get(b, float('nan')):+.3f}")
        if self.leakage is not None:
            L.append(f"  leakage test p = {self.leakage.p_value:.4f}")
        L.append(f"  copying: {self.copying} ({READINGS[self.copying]})")
        L.append("  scores readable as fidelity statements: "
                 + {True: "yes", False: "no", None: "undecided"}[self.valid])
        L += [f"  [!] {w}" for w in self.warnings]
        return "\n".join(L)


GenLike = Union[np.ndarray, Callable[[int, np.random.Generator], np.ndarray]]


def evaluate(X_real: np.ndarray, X_gen: GenLike, n_per_side: Optional[int] = None,
             n_perm: int = 99, n_self: int = 8, score: str = "geometric",
             baselines: Sequence[str] = DEFAULT_BASELINES,
             standardize: bool = True, alpha: float = 0.05, seed: int = 0,
             leakage: bool = True) -> EvaluationReport:
    """Evaluation of a generated sample against real data at size n.

    X_gen is an array of generated rows (at least 2n for the generator's own
    floor; with fewer the debiased quantities are not computed) or a sampler
    (n, rng) -> rows. n defaults to N // 2 limited by the generated rows.

    The leakage test asks whether generated rows lie closer to X_real than
    held-out real rows do. It speaks to copying only when X_real holds the
    generator's training rows; against rows the generator never saw, a flag
    can only reflect closeness without copying, and `leakage=False` is the
    honest setting (`--no-leakage` on the command line).
    """
    X_real = np.asarray(X_real, float)
    if X_real.ndim != 2:
        raise ValueError("expected a 2-D array (n_samples, n_features)")
    sampler = callable(X_gen)
    G = None if sampler else np.asarray(X_gen, float)
    if G is not None and (G.ndim != 2 or G.shape[1] != X_real.shape[1]):
        raise ValueError(f"column mismatch: real has {X_real.shape[1]} columns, "
                         f"generated has {None if G is None else G.shape[1]}")
    N = len(X_real)
    n = int(n_per_side or (N // 2 if sampler else min(N // 2, len(G))))
    if n < 2:
        raise ValueError(f"n_per_side={n} too small")
    if 2 * n > N:
        raise ValueError(f"need 2*n_per_side={2 * n} <= len(X_real)={N}: the "
                         "reference and the rows that fit the transform must be "
                         "disjoint; lower n_per_side")
    if G is not None and len(G) < n:
        raise ValueError(f"n_per_side={n} exceeds the generated sample ({len(G)} rows); "
                         "the generated sample and the reference must have equal size")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    ref, rest = perm[:n], perm[n:]
    st = Standardizer().fit(X_real[rest]) if standardize else None
    tf = (lambda A: st.transform(A)) if st is not None else (lambda A: np.asarray(A, float))
    Xs = tf(X_real)
    Xr, Xfit = Xs[ref], Xs[rest]
    warn: List[str] = []

    if sampler:
        Y = tf(X_gen(n, rng))
        gen_pairs = [(tf(X_gen(n, rng)), tf(X_gen(n, rng))) for _ in range(n_self)]
    else:
        Gs = tf(G)
        Y = Gs[rng.permutation(len(Gs))[:n]]
        gen_pairs = []
        if len(Gs) >= 2 * n:
            for _ in range(n_self):
                p = rng.permutation(len(Gs))[: 2 * n]
                gen_pairs.append((Gs[p[:n]], Gs[p[n:]]))
        else:
            warn.append(f"the generated sample has {len(Gs)} < 2n = {2 * n} rows, so "
                        "the generator's own floor and the debiased scores are not "
                        "computed; pass more rows or a sampler")

    d2 = w2_squared(Xr, Y)
    test = permutation_test(Xr, Y, n_perm=n_perm, seed=seed + 1)
    # the data's squared floor and same-law spread: disjoint blocks when the
    # real rows allow two or more per round (independent draws), otherwise
    # re-splits, whose mean is still unbiased but whose spread is conditional
    k = N // (2 * n)
    if k >= 2:
        vals, rid = same_law_blocks(Xs, n, rounds=max(2, int(np.ceil(n_self / k))),
                                    seed=int(rng.integers(0, 2 ** 31 - 1)))
        f2p = float(vals.mean())
        s0 = float(np.sqrt(np.mean([vals[rid == r].var(ddof=1)
                                    for r in np.unique(rid)])))
        # the rounds share the pool, so only the pairs of one round count as
        # independent draws of the floor
        se_p = s0 / np.sqrt(k)
    else:
        reps = []
        for _ in range(max(2, n_self)):
            p = rng.permutation(N)[: 2 * n]
            reps.append(w2_squared(Xs[p[:n]], Xs[p[n:]]))
        f2p = float(np.mean(reps))
        s0 = float(np.std(reps, ddof=1))
        se_p = s0
        warn.append(f"N = {N} < 4n: the same-law spread comes from re-splits of one "
                    "pool and is an underestimate; the interval for W2 is optimistic")
    selfs = np.array([w2_squared(a, b) for a, b in gen_pairs])
    f2q = float(np.mean(selfs)) if gen_pairs else float("nan")
    # pairs of a sampler are independent; re-splits of an array share its rows
    m_q = len(selfs) if sampler else (min(len(selfs), len(G) // (2 * n)) or 1)
    se_q = float(selfs.std(ddof=1) / np.sqrt(m_q)) if len(selfs) > 1 else 0.0
    deb = debias(d2, f2p, f2q, score) if np.isfinite(f2q) else float("nan")
    relf = float(f2q / f2p) if (np.isfinite(f2q) and f2p > 0) else float("nan")
    # scale ratio: total variance of every generated row drawn, over that of
    # every real row, both standardised (no random draw is added, so the rest
    # of the report is unchanged by it)
    gen_rows = (Gs if G is not None
                else np.vstack([Y] + [a for pair in gen_pairs for a in pair]))
    tau2_p = total_variance(Xs)
    scale = float(total_variance(gen_rows) / tau2_p) if tau2_p > 0 else float("nan")

    # sampling error of D^2: potentials of the observed pair plus the
    # same-law spread (exact sum for translations)
    sd = float(np.sqrt(clt_variance(Xr, Y) + s0 ** 2))
    za = float(norm.ppf(1 - alpha / 2))
    up = float(np.sqrt(max(d2 + za * sd, 0.0)))
    lo_core = float(np.sqrt(max(d2 - za * sd, 0.0)))
    # the lower end subtracts both floors, which are estimates: their standard
    # errors on the distance scale (delta method) lower it further
    if np.isfinite(f2q):
        se_f = np.sqrt((se_p ** 2 / f2p if f2p > 0 else 0.0)
                       + (se_q ** 2 / f2q if f2q > 0 else 0.0)) / 2.0
        lo = max(0.0, lo_core - np.sqrt(f2p) - np.sqrt(f2q) - za * se_f)
    else:
        lo = 0.0
    bracket = (measurement_bracket(d2, f2p, f2q) if np.isfinite(f2q)
               else (0.0, float(np.sqrt(d2))))

    base: Dict[str, dict] = {}
    skill: Dict[str, float] = {}
    for b in baselines:
        if b == "T0_mean":
            mu = Xfit.mean(0)
            d2b = float(((Xr - mu) ** 2).sum(1).mean())
            f2b = 0.0
        else:
            draw = get_baseline(b)
            sb = int(rng.integers(0, 2 ** 31 - 1))
            d2b = w2_squared(Xr, draw(Xfit, n, seed=sb))
            f2b = float(np.mean([w2_squared(draw(Xfit, n, seed=sb + 2 * k + 1),
                                            draw(Xfit, n, seed=sb + 2 * k + 2))
                                 for k in range(n_self)]))
        debb = debias(d2b, f2p, f2b, score)
        base[b] = {"d2": float(d2b), "floor2": float(f2b), "debiased_d2": float(debb)}
        if np.isfinite(deb) and debb > 0:
            skill[b] = float(1.0 - deb / debb)
        else:
            skill[b] = float("nan")
            if debb <= 0:
                warn.append(f"reference {b} is within the floor of the data at n={n} "
                            "(debiased distance <= 0): the skill against it is undefined")

    leak = (leakage_test(Xs, Gs if G is not None else Y, seed=seed + 2)
            if leakage else None)

    if test.p_hi <= alpha:
        warn.append(f"distinguishable from real data at n={n} (permutation p_hi = "
                    f"{test.p_hi:.4f})")
    else:
        warn.append(f"not distinguishable from real data at n={n} (p_hi = "
                    f"{test.p_hi:.4f}); see certgen.minimum_detectable_shift for what "
                    "this size can detect")
    if test.p_lo <= alpha:
        warn.append(f"closer to the reference than exchangeable splits of the pool "
                    f"(p_lo = {test.p_lo:.4f}): a sample that shares rows with the "
                    f"real data produces this, and chance does in {alpha:.0%} of the "
                    "evaluations of a faultless generator; inspect the closest rows "
                    "before reading the scores as fidelity statements")
    if leak is not None and leak.reading == "verbatim copies":
        warn.append(f"copies: {leak.overlap_gen:.1%} of the generated rows occur verbatim "
                    f"in the reference half of the real rows, against "
                    f"{leak.overlap_null:.1%} of held-out real rows; the scores are not "
                    "fidelity statements")
    elif leak is not None and leak.suspected:
        warn.append("leakage test: " + " ".join(leak.reasons) + " "
                    + leakage_reading(leak.dcr_frac_ratio, scale))
    if np.isfinite(scale) and scale < SCALE_FLAG:
        warn.append(f"the generator's total variance is {scale:.2f} x the data's (scale "
                    "ratio): it is more concentrated than the data, which the raw "
                    "distance and one-sided floor corrections reward; read the "
                    "debiased score")
    if (np.isfinite(relf) and np.isfinite(scale) and relf > 0 and scale > 0
            and abs(np.log(relf / scale)) > np.log(COMPLEXITY_FLAG)):
        warn.append(f"the generator's squared floor is {relf:.2f} x the data's but its "
                    f"scale ratio is {scale:.2f}: the floors differ by more than a "
                    "change of scale explains (a difference of dependence or of "
                    "intrinsic dimension), the case in which the geometric correction "
                    "over-corrects; read the debiased distance as the target theta_n "
                    "at this n, measure its drift with "
                    "certgen.corrected_distance_profile, and base a claim of "
                    "equivalence on the plug-in test (correction = 0), whose level "
                    "does not rest on the correction")
    if np.isfinite(deb) and deb < 0:
        warn.append("debiased distance below zero: within sampling error of a "
                    "generator that draws from the data law")
    return EvaluationReport(n, X_real.shape[1], score, float(d2), test, f2p, f2q,
                            float(deb), base, skill, sd, (float(lo), up),
                            (float(bracket[0]), float(bracket[1])), relf, scale,
                            leak, float(alpha), warn)


@dataclass
class CorrectedProfile:
    """The corrected squared distance at several sizes (`corrected_distance_profile`).

    Per size: the mean of D^2 over the replicates, the squared floors of the
    data and of the generator, the corrected distance delta^2 = mean D^2 -
    c(phi2_P, phi2_Q) and its standard error (delta method, replicates treated
    as independent). `drift` is delta^2 at the largest size minus delta^2 at
    the smallest, with its standard error; on the scalar-affine family its
    expectation is zero. `slope` is the least-squares slope of mean D^2 on the
    geometric correction (phi2_P phi2_Q)^{1/2} across the sizes: one on the
    family, below one when the correction over-corrects. With two sizes it is
    the ratio of differences and noisy.

    The drift is what the target has moved, not what is left. `projected_gap`
    estimates the rest, W2^2 - theta_n at the largest size, as the drift times
    c_n / (c_m - c_n), with c_m and c_n the corrections at the smallest and the
    largest size: the gap itself where the bias is a constant multiple of the
    correction. For squared floors of order n^{-2/d} and sizes n / 4 and n the
    factor is 1 / (4^{2/d} - 1), one at d = 4 and larger above.
    """
    sizes: List[int]
    replicates: int
    score: str
    d2_mean: List[float]
    phi2_p: List[float]
    phi2_q: List[float]
    debiased: List[float]
    debiased_se: List[float]
    drift: float
    drift_se: float
    slope: float

    @property
    def drifting(self) -> bool:
        """True when the drift exceeds twice its standard error: the corrected
        distance is still moving with n and estimates theta_n, not W2^2."""
        return bool(abs(self.drift) > 2.0 * self.drift_se)

    @property
    def _gap_factor(self) -> float:
        p, q = np.array(self.phi2_p, float), np.array(self.phi2_q, float)
        c = np.sqrt(p * q) if self.score == "geometric" else 0.5 * (p + q)
        return float(c[-1] / (c[0] - c[-1])) if c[0] > c[-1] else float("nan")

    @property
    def projected_gap(self) -> float:
        """Estimate of W2^2 - theta_n at the largest size, from the drift; nan
        when the correction did not fall between the sizes."""
        return self.drift * self._gap_factor

    @property
    def projected_gap_se(self) -> float:
        """Standard error of `projected_gap` from that of the drift."""
        return self.drift_se * self._gap_factor

    def to_dict(self) -> dict:
        return {"sizes": self.sizes, "replicates": self.replicates, "score": self.score,
                "d2_mean": self.d2_mean, "phi2_p": self.phi2_p, "phi2_q": self.phi2_q,
                "debiased": self.debiased, "debiased_se": self.debiased_se,
                "drift": self.drift, "drift_se": self.drift_se, "slope": self.slope,
                "drifting": self.drifting, "projected_gap": self.projected_gap,
                "projected_gap_se": self.projected_gap_se}

    def summary(self) -> str:
        L = [f"corrected distance ({self.score}) over n = {self.sizes}, "
             f"{self.replicates} replicates per size"]
        for k, n in enumerate(self.sizes):
            L.append(f"  n={n:<6d} D^2={self.d2_mean[k]:.5g}  phi2_P={self.phi2_p[k]:.5g}"
                     f"  phi2_Q={self.phi2_q[k]:.5g}  delta^2={self.debiased[k]:.5g}"
                     f" (se {self.debiased_se[k]:.2g})")
        L.append(f"  drift {self.drift:+.4g} (se {self.drift_se:.2g})"
                 + ("  -> still moving with n" if self.drifting else "")
                 + f";  slope of D^2 on the correction {self.slope:.3f};  projected gap to "
                 f"W2^2 {self.projected_gap:+.4g} (se {self.projected_gap_se:.2g})")
        return "\n".join(L)


def corrected_distance_profile(X_real: np.ndarray, X_gen: GenLike,
                               sizes: Optional[Sequence[int]] = None,
                               replicates: int = 8, score: str = "geometric",
                               standardize: bool = True,
                               seed: int = 0) -> CorrectedProfile:
    """The debiasing check: the corrected squared distance at several sizes.

    Off the scalar-affine family the corrected distance estimates a target
    theta_n that depends on n (Section 3.5 of the paper). Evaluating it at
    two or more sizes shows whether it is still moving: a drift beyond twice
    its standard error means that the value at the largest size estimates
    theta_n there, not W2^2(P, Q), and a slope of D^2 on the correction below
    one means that the correction over-corrects.

    sizes defaults to (n_max // 4, n_max), with n_max = len(X_real) // 4, the
    largest size of step 1 of the procedure (limited by half the generated
    rows for an array); sizes up to len(X_real) // 2 are accepted, but there
    every floor replicate is a re-split of the whole pool and the standard
    errors are too small (the finite-pool factor). At every size each
    replicate draws a reference of n real rows and n generated rows for D^2,
    two disjoint subsamples of the real rows for the data's floor, and two
    generated samples for the generator's floor. Subsamples of one finite
    pool are dependent, so the standard errors are approximate (they treat
    the replicates as independent). The columns are standardised with a
    transform fitted on all real rows.
    """
    X_real = np.asarray(X_real, float)
    if X_real.ndim != 2:
        raise ValueError("expected a 2-D array (n_samples, n_features)")
    sampler = callable(X_gen)
    G = None if sampler else np.asarray(X_gen, float)
    if G is not None and (G.ndim != 2 or G.shape[1] != X_real.shape[1]):
        raise ValueError("column mismatch between the real and the generated rows")
    N = len(X_real)
    n_max = N // 2 if sampler else min(N // 2, len(G) // 2)
    n_default = N // 4 if sampler else min(N // 4, len(G) // 2)
    sizes = sorted(int(s) for s in (sizes if sizes is not None
                                    else (max(2, n_default // 4), n_default)))
    if len(sizes) < 2 or len(set(sizes)) != len(sizes):
        raise ValueError("need at least two distinct sizes")
    if sizes[0] < 2 or sizes[-1] > n_max:
        raise ValueError(f"sizes must lie in [2, {n_max}] (two disjoint real samples, "
                         "and two generated samples for an array)")
    if replicates < 2:
        raise ValueError("need at least two replicates")
    if score not in ("geometric", "arithmetic"):
        raise ValueError("score must be 'geometric' or 'arithmetic'")
    st = Standardizer().fit(X_real) if standardize else None
    tf = (lambda A: st.transform(A)) if st is not None else (lambda A: np.asarray(A, float))
    Xs = tf(X_real)
    Gs = tf(G) if G is not None else None
    rng = np.random.default_rng(seed)

    def gen(n):
        if sampler:
            return tf(X_gen(n, rng))
        return Gs[rng.choice(len(Gs), n, replace=False)]

    def gen_pair(n):
        if sampler:
            return tf(X_gen(n, rng)), tf(X_gen(n, rng))
        p = rng.permutation(len(Gs))[: 2 * n]
        return Gs[p[:n]], Gs[p[n:]]

    d2m, fp, fq, deb, se = [], [], [], [], []
    for n in sizes:
        d2, sp, sq = [], [], []
        for _ in range(replicates):
            d2.append(w2_squared(Xs[rng.choice(N, n, replace=False)], gen(n)))
            p = rng.permutation(N)[: 2 * n]
            sp.append(w2_squared(Xs[p[:n]], Xs[p[n:]]))
            sp_q = gen_pair(n)
            sq.append(w2_squared(*sp_q))
        d2, sp, sq = np.array(d2), np.array(sp), np.array(sq)
        a, b = float(sp.mean()), float(sq.mean())
        R = float(replicates)
        if score == "geometric":
            corr = float(np.sqrt(max(a, 0.0) * max(b, 0.0)))
            ga = 0.5 * np.sqrt(b / a) if a > 0 else 0.0
            gb = 0.5 * np.sqrt(a / b) if b > 0 else 0.0
        else:
            corr, ga, gb = 0.5 * (a + b), 0.5, 0.5
        d2m.append(float(d2.mean()))
        fp.append(a)
        fq.append(b)
        deb.append(float(d2.mean() - corr))
        se.append(float(np.sqrt((d2.var(ddof=1) + ga ** 2 * sp.var(ddof=1)
                                 + gb ** 2 * sq.var(ddof=1)) / R)))
    g = (np.sqrt(np.array(fp) * np.array(fq)) if score == "geometric"
         else 0.5 * (np.array(fp) + np.array(fq)))
    slope = (float(np.polyfit(g, np.array(d2m), 1)[0]) if np.ptp(g) > 0
             else float("nan"))
    return CorrectedProfile(sizes, int(replicates), score, d2m, fp, fq, deb, se,
                            float(deb[-1] - deb[0]),
                            float(np.sqrt(se[-1] ** 2 + se[0] ** 2)), slope)
