"""
Reporting an evaluation of a generated sample.

`evaluate` compares a generated sample with real data at a per-side size n
and reports, on the squared scale on which floor and distance add:

  test         the exact pooled permutation test of "same law"
               (certgen.inference); p_hi small = distinguishable, p_lo small
               = closer to the reference than exchangeable splits are (shared
               rows).
  debiased     the debiased squared distance
                   delta^2 = D^2(X, Y) - c(phi2_P, phi2_Q),
               with phi2_P and phi2_Q the squared floors of the data and of
               the generator at n, and c their geometric mean (default; exact
               in expectation for every generator of the scalar-affine family
               m + v + lam (Y - m)) or their arithmetic mean.
  skill        1 - delta^2(P, Q) / delta^2(P, B) against each reference
               generator B: T0 (the mean), T1 (independent columns, the
               `perm` reference of Yang et al., arXiv:2403.10424) and T2 (a
               Gaussian with the real mean and covariance).
  interval     an assumption-free interval for W2(P, Q): from W2^2 <= E D^2
               (convexity) and the measurement bracket of certgen.moments,
               with the sampling error of D^2 from optimal potentials.
  dispersion   sqrt(phi2_Q / phi2_P): a value below one flags a generator
               more concentrated than the data, which the raw distance and
               any score that subtracts the data floor alone reward.
  leakage      the exact rank test of certgen.leakage.

The columns are standardised with a transform fitted on the real rows outside
the reference, so the pooled rows of the test stay exchangeable. The reference
generators are fitted on the same rows. It does not test whether one model
beats another; that comparison is certgen.comparison.paired_pilot (design)
and, for a formal test, the relative-similarity test of Bounliphone et al.
(ICLR 2016).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.stats import norm

from .baselines import Standardizer, get_baseline
from .discrepancy import clt_variance, w2_squared
from .inference import PermutationResult, permutation_test
from .leakage import LeakageReport, leakage_test
from .moments import measurement_bracket, same_law_blocks

__all__ = ["EvaluationReport", "evaluate", "DEFAULT_BASELINES", "debias",
           "leakage_reading"]

DEFAULT_BASELINES = ("T0_mean", "T1_marginals", "T2_gaussian")
DISPERSION_FLAG = 0.9


def leakage_reading(near_duplicate_ratio: float, dispersion_ratio: float) -> str:
    """How a leakage flag of the rank test should be read.

    Copying raises the share of near-duplicates (generated rows closer to the
    reference than the 1% quantile of held-out distances); concentration and
    local over-density move it in either direction, depending on the law
    (results/leakage_test.json). An excess is therefore ambiguous, while its
    absence argues against copying.
    """
    dup, disp = float(near_duplicate_ratio), float(dispersion_ratio)
    conc = np.isfinite(disp) and disp < DISPERSION_FLAG
    if np.isfinite(dup) and dup > 1.0:
        return (f"Near-duplicates are {dup:.1f} times as frequent as among held-out "
                "rows. Copying produces such an excess, but so do "
                + (f"concentration (dispersion ratio {disp:.2f}) and " if conc else "")
                + "a generator that puts more mass than the data where the reference "
                "is dense; inspect the closest generated rows before concluding that "
                "rows were copied.")
    return (f"Near-duplicates are not in excess (ratio {dup:.1f}), whereas copying "
            "would put them in excess: the generated rows are closer at the scale of "
            "typical distances, not of copies, which "
            + (f"concentration (dispersion ratio {disp:.2f})" if conc else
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
    dispersion_ratio: float
    leakage: Optional[LeakageReport]
    alpha: float
    warnings: List[str] = field(default_factory=list)

    @property
    def distance(self) -> float:
        return float(np.sqrt(self.d2))

    @property
    def distinguishable(self) -> bool:
        return bool(self.test.p_hi <= self.alpha)

    @property
    def valid(self) -> bool:
        """False when the sample appears to share rows with real data; the
        scores are then not fidelity statements."""
        leak = self.leakage.suspected if self.leakage is not None else False
        return not (leak or self.test.p_lo <= self.alpha)

    def to_dict(self) -> dict:
        return {"n_per_side": self.n_per_side, "d_ambient": self.d_ambient,
                "score": self.score, "d2": self.d2, "distance": self.distance,
                "p_hi": self.test.p_hi, "p_lo": self.test.p_lo,
                "n_perm": self.test.n_perm, "floor2_real": self.floor2_real,
                "floor2_gen": self.floor2_gen, "debiased_d2": self.debiased_d2,
                "baselines": self.baselines, "skill": self.skill,
                "sd_d2": self.sd_d2, "w2_interval": list(self.w2_interval),
                "bracket": list(self.bracket),
                "dispersion_ratio": self.dispersion_ratio,
                "leakage": self.leakage.to_dict() if self.leakage else None,
                "valid": self.valid, "alpha": self.alpha,
                "warnings": self.warnings}

    def summary(self) -> str:
        L = [f"n/side={self.n_per_side}  d={self.d_ambient}  score={self.score}",
             f"  D^2 = {self.d2:.6g}  (D = {self.distance:.6g}, sd(D^2) = {self.sd_d2:.3g})",
             f"  same-law permutation test: p_hi = {self.test.p_hi:.4f}  "
             f"p_lo = {self.test.p_lo:.4f}  (B = {self.test.n_perm})",
             f"  squared floors: real {self.floor2_real:.6g}, generator "
             f"{self.floor2_gen:.6g}  -> dispersion ratio {self.dispersion_ratio:.3f}",
             f"  debiased D^2 = {self.debiased_d2:.6g}",
             f"  W2(P, Q) in [{self.w2_interval[0]:.4g}, {self.w2_interval[1]:.4g}]"
             f"  (assumption-free, {1 - self.alpha:.0%})",
             "  ---- reference generators ----"]
        for b, rec in self.baselines.items():
            L.append(f"  {b:<14} D^2={rec['d2']:.6g}  debiased={rec['debiased_d2']:.6g}"
                     f"  skill={self.skill.get(b, float('nan')):+.3f}")
        if self.leakage is not None:
            L.append(f"  leakage test p = {self.leakage.p_value:.4f}")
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
    honest setting.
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
    else:
        reps = []
        for _ in range(max(2, n_self)):
            p = rng.permutation(N)[: 2 * n]
            reps.append(w2_squared(Xs[p[:n]], Xs[p[n:]]))
        f2p = float(np.mean(reps))
        s0 = float(np.std(reps, ddof=1))
        warn.append(f"N = {N} < 4n: the same-law spread comes from re-splits of one "
                    "pool and is an underestimate; the interval for W2 is optimistic")
    f2q = (float(np.mean([w2_squared(a, b) for a, b in gen_pairs]))
           if gen_pairs else float("nan"))
    deb = debias(d2, f2p, f2q, score) if np.isfinite(f2q) else float("nan")
    disp = float(np.sqrt(f2q / f2p)) if (np.isfinite(f2q) and f2p > 0) else float("nan")

    # sampling error of D^2: potentials of the observed pair plus the
    # same-law spread (exact sum for translations)
    sd = float(np.sqrt(clt_variance(Xr, Y) + s0 ** 2))
    za = float(norm.ppf(1 - alpha / 2))
    up = float(np.sqrt(max(d2 + za * sd, 0.0)))
    lo_core = float(np.sqrt(max(d2 - za * sd, 0.0)))
    lo = (max(0.0, lo_core - np.sqrt(f2p) - np.sqrt(f2q))
          if np.isfinite(f2q) else 0.0)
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
                    f"(p_lo = {test.p_lo:.4f}): the sample appears to share rows with "
                    "the real data; the scores are not fidelity statements")
    if leak is not None and leak.suspected:
        warn.append("leakage test: " + " ".join(leak.reasons) + " "
                    + leakage_reading(leak.dcr_frac_ratio, disp))
    if np.isfinite(disp) and disp < DISPERSION_FLAG:
        warn.append(f"the generator's own floor is {disp:.2f} x the data's: it is "
                    "more concentrated than the data, which the raw distance and "
                    "one-sided floor corrections reward; read the debiased score")
    if np.isfinite(deb) and deb < 0:
        warn.append("debiased distance below zero: within sampling error of a "
                    "generator that draws from the data law")
    return EvaluationReport(n, X_real.shape[1], score, float(d2), test, f2p, f2q,
                            float(deb), base, skill, sd, (float(lo), up),
                            (float(bracket[0]), float(bracket[1])), disp, leak,
                            float(alpha), warn)
