"""
Comparing two generators: the paired design and the variance-based
sample-size rule.

Two generators A and B are evaluated against one real reference X of n rows
and compared through

    Delta = D^2(X, Y_A) - D^2(X, Y_B).

For generators whose laws differ from the data law, the central limit theorem
of del Barrio and Loubes (2019) linearises each D^2 through optimal
potentials, so sd(Delta) = sigma_AB n^{-1/2} (1 + o(1)) whatever the
dimension: dimension enters the bias of D^2, not its leading fluctuation.
Their L2 linearisation (Theorem 3.3) holds when the data law and both
generators have moments of order 4 + delta and positive densities on the
interiors of their convex supports; on discrete and mixed tables the scaling
is an empirical finding. From a pilot at size n0 the minimum detectable
difference therefore scales as

    MDD(n) = MDD(n0) sqrt(n0 / n),     n*(Delta) = n0 (MDD(n0) / Delta)^2.

Delta is a difference in the target theta_n(A, B) = E of the paired
difference of corrected distances, which equals the difference of the
squared distances W2^2 only on the scalar-affine family; off it the target
carries residual biases that decay no faster than the floors. The precision
of the rule does not depend on the dimension; the target can.

The rule needs fourth moments; `tail_diagnostic` reports the evidence
against them (a small Hill index of the distances from the median, or a few
rows carrying a column's variance). Before any model exists, two independent
samples of the independent-columns reference T1 can serve as the pilot pair, for
an order of magnitude at best: over sixteen encoded tables the spread of trained
generators was 0.11 to 13.8 times that of this pilot, while the extrapolation in
n held on all of them (manuscript Section 8.3). Once the models are trained,
repeat the pilot on them: `paired_pilot(X, model_a, model_b, n=500, n_rep=10,
potentials=True)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

import numpy as np
from scipy.stats import norm

from .discrepancy import w2_duals, w2_squared
from .encoding import top_row_variance_share

__all__ = ["PairedPilot", "paired_pilot", "mdd_at", "required_n_for_difference",
           "real_rows_saving",
           "tail_diagnostic", "t1_sampler"]

Sampler = Union[np.ndarray, Callable[[int, np.random.Generator], np.ndarray]]


def _draw(s: Sampler, n: int, rng: np.random.Generator) -> np.ndarray:
    if callable(s):
        return np.asarray(s(n, rng), float)
    s = np.asarray(s, float)
    if len(s) < n:
        raise ValueError(f"a stored sample of {len(s)} rows cannot supply n={n}")
    return s[rng.choice(len(s), n, replace=False)]


def t1_sampler(X_source: np.ndarray) -> Callable[[int, np.random.Generator], np.ndarray]:
    """Sampler of the independent-columns reference T1 of `X_source`."""
    X_source = np.asarray(X_source, float)

    def draw(n, rng):
        return np.column_stack([rng.choice(X_source[:, j], n, replace=True)
                                for j in range(X_source.shape[1])])
    return draw


@dataclass
class PairedPilot:
    """Paired differences D^2(X, Y_A) - D^2(X, Y_B) over fresh references."""
    n: int
    n_rep: int
    diffs: np.ndarray
    d2_a: np.ndarray
    d2_b: np.ndarray
    alpha: float
    power: float
    warnings: List[str] = field(default_factory=list)
    sd_potentials: Optional[float] = None

    @property
    def sd_pair(self) -> float:
        """sd of the paired difference: from the potentials when the pilot
        computed them, otherwise over the replicates."""
        if self.sd_potentials is not None:
            return float(self.sd_potentials)
        return float(self.diffs.std(ddof=1))

    @property
    def mean_diff(self) -> float:
        return float(self.diffs.mean())

    @property
    def multiplier(self) -> float:
        return float(norm.ppf(1 - self.alpha / 2) + norm.ppf(self.power))

    @property
    def mdd(self) -> float:
        """Minimum detectable difference on the D^2 scale at size n."""
        return self.multiplier * self.sd_pair

    def sd_pair_ci90(self):
        """90% interval of the sd over the replicates from the chi-square law
        of a sample sd."""
        from scipy.stats import chi2
        k = self.n_rep - 1
        s = float(self.diffs.std(ddof=1))
        return (float(s * np.sqrt(k / chi2.ppf(0.95, k))),
                float(s * np.sqrt(k / chi2.ppf(0.05, k))))


def paired_pilot(X_real: np.ndarray, gen_a: Sampler, gen_b: Sampler, n: int,
                 n_rep: int = 30, alpha: float = 0.05, power: float = 0.80,
                 seed: int = 0, potentials: bool = False) -> PairedPilot:
    """Measure the paired spread at size n.

    In every replicate a fresh reference of n real rows is drawn and both
    generators are compared with it. Generators are callables (n, rng) ->
    samples, or stored arrays from which n rows are drawn without
    replacement.

    With `potentials`, the spread is ((Var(u_A - u_B) + Var v_A + Var v_B) / n)^{1/2}
    from the optimal potentials, the variances averaged over the replicates. It
    needs fewer replicates than a standard deviation of differences: with ten of
    each on trained generators it predicted the power of later comparisons
    better (manuscript Section 8.3).
    """
    X_real = np.asarray(X_real, float)
    if len(X_real) < n:
        raise ValueError("the real sample is smaller than n")
    rng = np.random.default_rng(seed)
    da, db, var = np.empty(n_rep), np.empty(n_rep), np.empty(n_rep)
    for k in range(n_rep):
        Xr = X_real[rng.choice(len(X_real), n, replace=False)]
        if potentials:
            a, b = w2_duals(Xr, _draw(gen_a, n, rng)), w2_duals(Xr, _draw(gen_b, n, rng))
            da[k], db[k] = a.d2, b.d2
            var[k] = ((a.u - b.u).var(ddof=1) + a.v.var(ddof=1) + b.v.var(ddof=1)) / n
        else:
            da[k] = w2_squared(Xr, _draw(gen_a, n, rng))
            db[k] = w2_squared(Xr, _draw(gen_b, n, rng))
    warn = []
    if 2 * n > len(X_real):
        warn.append("references overlap heavily (2n > N); the reference part of "
                    "the spread is conditional on the real sample")
    return PairedPilot(int(n), int(n_rep), da - db, da, db, float(alpha),
                       float(power), warn,
                       float(np.sqrt(var.mean())) if potentials else None)


def mdd_at(pilot: PairedPilot, n: float) -> float:
    """MDD extrapolated from the pilot by the parametric rate n^{-1/2}."""
    return float(pilot.mdd * np.sqrt(pilot.n / float(n)))


def required_n_for_difference(pilot: PairedPilot, delta: float) -> float:
    """Per-side size at which a difference `delta` in D^2 becomes detectable:
    n* = n0 (MDD(n0) / delta)^2."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    return float(pilot.n * (pilot.mdd / delta) ** 2)


def real_rows_saving(reference_variance: float, generated_variance: float,
                     multiple: float) -> float:
    """Factor by which the real rows of a comparison fall when every
    generator supplies `multiple` rows per real row (manuscript Theorem 2).

    reference_variance is Var(u_A - u_B) on the shared reference and
    generated_variance is Var v_A + Var v_B, from the optimal potentials
    (`w2_duals`) of the two comparisons at equal sizes. The factor is
    1 / (rho + (1 - rho) / K) with rho the share of the reference, and it
    cannot exceed 1 / rho: rows of the generators do not replace real rows.
    """
    r, g, K = float(reference_variance), float(generated_variance), float(multiple)
    if r < 0 or g < 0 or r + g <= 0 or K < 1:
        raise ValueError("need variances >= 0, not both zero, and multiple >= 1")
    return float((r + g) / (r + g / K))


def tail_diagnostic(X: np.ndarray) -> dict:
    """Evidence against the fourth moments that the variance rule needs.

    Reports the Hill estimate of the tail index of |x - median| (largest 5%),
    which estimates the number of finite moments of the radial law, and the
    largest share of a column's variance carried by its 0.1% most extreme
    rows. The rule is flagged when the index is below 4 or one column is
    dominated by its extreme rows (share above 1/2).
    """
    from .dimension import tail_index_hill
    X = np.asarray(X, float)
    hill = tail_index_hill(X)
    share = top_row_variance_share(X)
    j = int(np.argmax(share)) if share.size else -1
    flags = []
    if np.isfinite(hill) and hill < 4.0:
        flags.append(f"Hill tail index {hill:.2f} < 4: fourth moments are in doubt")
    if share.size and share[j] > 0.5:
        flags.append(f"column {j}: {share[j]:.0%} of its variance sits in its "
                     "0.1% most extreme rows")
    return {"hill_index": float(hill), "max_top_share": float(share[j]) if j >= 0
            else float("nan"), "max_top_share_column": j,
            "flags": flags, "fourth_moments_plausible": not flags}
