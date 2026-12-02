"""
The resolution floor: the distance between two disjoint real samples of the
same size.

Two independent samples of one law are at a strictly positive W2 distance.
The population floor phi(n) = E D(X_n, X'_n) and its squared counterpart
phi2(n) = E D^2(X_n, X'_n) are estimands; `resolution_floor` estimates them
from repeated disjoint splits of N real rows. Every split's two halves are
independent samples of the law, so the mean over splits is unbiased for the
population quantity whatever n / N.

The spread over splits is a different matter. All splits come from one pool
of N rows, and when 2n is a large share of N they share most of their rows:
their variance is the variance given the pool, which is much smaller than the
variance of D between two fresh samples (about a third of it at N = 2n in a
Gaussian example). The replicate p-values below therefore describe the pool
and are not calibrated tests for a freshly generated sample unless n << N;
the calibrated test is certgen.inference.permutation_test, and unconditional
spreads come from disjoint blocks (certgen.moments.null_moments).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .discrepancy import get_discrepancy

__all__ = ["FloorReport", "resolution_floor"]


@dataclass
class FloorReport:
    """Replicate distribution of the distance between two same-law samples."""
    values: np.ndarray
    n_per_side: int
    metric: str
    n_rep: int
    n_rows: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def median(self) -> float:
        return float(np.median(self.values))

    @property
    def mean(self) -> float:
        return float(self.values.mean())

    @property
    def mean_sq(self) -> float:
        """Mean of D^2 over the replicates: an unbiased estimate of phi2(n)."""
        return float(np.mean(np.square(self.values)))

    @property
    def std(self) -> float:
        """Standard deviation over the replicates, CONDITIONAL on the pool."""
        return float(self.values.std(ddof=1)) if len(self.values) > 1 else 0.0

    @property
    def pool_fraction(self) -> float:
        """2n / N, the share of the pool used by one replicate."""
        return float(2 * self.n_per_side / self.n_rows) if self.n_rows else float("nan")

    def quantile(self, q: float) -> float:
        return float(np.quantile(self.values, q))

    @property
    def q95(self) -> float:
        return self.quantile(0.95)

    @property
    def cv(self) -> float:
        """Coefficient of variation of the replicate distribution."""
        m = self.median
        return float(self.std / m) if m > 0 else float("nan")

    def p_value(self, observed: float) -> float:
        """Upper-tail replicate p-value (count + 1) / (n_rep + 1).

        Describes where `observed` falls among re-splits of this pool. It is
        not a calibrated test of a fresh generated sample unless n << N; use
        certgen.inference.permutation_test.
        """
        n = len(self.values)
        if n == 0:
            return float("nan")
        return float((int(np.sum(self.values >= observed)) + 1) / (n + 1))

    def p_value_low(self, observed: float) -> float:
        """Lower-tail replicate p-value; see `p_value` for its scope."""
        n = len(self.values)
        if n == 0:
            return float("nan")
        return float((int(np.sum(self.values <= observed)) + 1) / (n + 1))

    def proxy_sd_pair(self, level: float) -> float:
        """Floor proxy sqrt(2) CV(floor) level for the paired standard
        deviation of two generators near `level`. It ignores the correlation
        induced by a shared reference and overstates the paired spread (by
        factors up to about ten on the benchmark tables); measure the paired
        spread with certgen.comparison.paired_pilot instead."""
        lv = float(level)
        if not np.isfinite(lv) or lv <= 0:
            return float("nan")
        return float(np.sqrt(2.0) * self.cv * lv)

    # 3.x name
    sd_difference_at = proxy_sd_pair

    def summary(self) -> str:
        L = [f"floor[{self.metric}] n/side={self.n_per_side} reps={self.n_rep} "
             f"(pool fraction 2n/N = {self.pool_fraction:.3g})",
             f"  median={self.median:.6f}  mean={self.mean:.6f}  "
             f"mean D^2={self.mean_sq:.6f}",
             f"  sd over re-splits={self.std:.3g} (conditional on the pool)"]
        L += [f"  [!] {w}" for w in self.warnings]
        return "\n".join(L)


def resolution_floor(X: np.ndarray, n_per_side: Optional[int] = None,
                     metric: str = "w2", n_rep: int = 20, seed: int = 0,
                     **kw) -> FloorReport:
    """Replicate distribution of the distance between disjoint subsamples.

    Each replicate draws two disjoint subsamples of size `n_per_side`
    (default N // 2) from X. The subsamples must be disjoint: shared points
    pull the distance towards zero.
    """
    X = np.asarray(X, float)
    fn = get_discrepancy(metric)
    rng = np.random.default_rng(seed)
    N = len(X)
    n = int(n_per_side or N // 2)
    if n < 2:
        raise ValueError(f"n_per_side={n} too small")
    if 2 * n > N:
        raise ValueError(f"need 2*n_per_side={2*n} <= N={N}; lower n_per_side")
    vals = np.empty(n_rep)
    for r in range(n_rep):
        idx = rng.permutation(N)[: 2 * n]
        vals[r] = fn(X[idx[:n]], X[idx[n:]], seed=r, **kw)
    warn = []
    if 2 * n > N / 4:
        warn.append(f"2n/N = {2 * n / N:.2f}: replicates share most rows, so their "
                    "spread is conditional on this pool (use n <= N/8, or "
                    "certgen.null_moments, for an unconditional spread).")
    return FloorReport(vals, n, metric, n_rep, n_rows=N, warnings=warn)
