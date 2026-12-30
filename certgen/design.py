"""
The floor law: planning the level of the same-law bias.

The floor of the plug-in W2 statistic is fitted as a power law

    f(n) = C * n^(-1/d_eff)

on a geometric grid of per-side sizes from real data alone. The fitted law
describes the decay of the BIAS of the statistic: it answers at what size the
floor reaches a level phi (`required_n`, n* = (C / phi)^d_eff), which is the
resolution with which the distance itself can be known (the measurement
bracket of certgen.moments) and the radius below which no certificate passing
through the empirical measure can go. It is not the rule for comparing
generators, whose limiting quantity is the paired variance
(certgen.comparison), nor for detecting a departure from the data law
(certgen.inference.minimum_detectable_shift).

Extrapolating a fitted exponent is meaningful only where a single power law
describes the decay. Admissibility is "not contradicted at the available
precision": the floor decreases over the grid and the curvature test does not
reject a single exponent. The test compares the ratio of the exponents fitted
to the two halves of the grid with its distribution under the fitted law (a
parametric bootstrap); a test against a quadratic term in log n is computed
from the same bootstrap draws. A non-rejection by a test of limited power is
not evidence for a single exponent: `FloorLaw.severity` / `severity_panel`
state which departures it excludes (severity in the sense of Mayo and Spanos,
Br. J. Philos. Sci. 57, 2006), and `required_n_interval` can carry them into
the interval as a specification envelope.

The exponent is reported with an interval. An exponent of 4 is what a law on
finitely many points produces (E W2^2 ~ n^{-1/2}, Sommerfeld and Munk 2018),
and regular laws in d >= 3 dimensions give d (Goldman and Trevisan 2021), so
the value does not identify a regime by itself; `FloorLaw.d_eff_ci` and
`consistent_with_discrete_rate` say whether the data exclude the discrete
rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy import stats

from .discrepancy import DIMENSION_GOVERNED_RATE, FLOOR_IS_POSITIVE
from .floor import FloorReport, resolution_floor

__all__ = ["FloorLaw", "fit_floor_law", "floor_law_from_profile", "required_n",
           "required_n_sensitivity", "combine_severity", "two_term_fit",
           "GATE_SIZE_6PT", "GATE_REJECTION_ON_SMOOTH_LAWS", "GATE_POWER_GRID_6PT",
           "INTERVAL_LEVEL_CALIBRATION", "DISCRETE_RATE_EXPONENT"]

# Size at nominal 0.05 of the six-point specification tests on profiles of an
# exact power law with the noise of the benchmark regime.
# Source: results/curvature_test_power.json (six_point_mean_size).
GATE_SIZE_6PT = {"quadratic": 0.053, "drift": 0.043}

# Rejection rates at nominal 0.05 on smooth laws, end to end with the benchmark
# protocol at N = 8000. Their floors need not be single power laws over the
# grid: near the nominal level for isotropic Gaussians in dimensions 3 to 6,
# large in dimension 12 and with unequal variances, where the floor bends. The
# spread of the curvature coefficient across independent pools matched the
# bootstrap null for every law, so these rejections detect real departures.
# Source: results/curvature_test_size.json.
GATE_REJECTION_ON_SMOOTH_LAWS = {
    "gaussian_d3": {"d_eff": 3.29, "quadratic": 0.06, "drift": 0.05},
    "gaussian_d4": {"d_eff": 4.19, "quadratic": 0.06, "drift": 0.07},
    "gaussian_d6": {"d_eff": 6.01, "quadratic": 0.11, "drift": 0.07},
    "gaussian_d8": {"d_eff": 7.74, "quadratic": 0.28, "drift": 0.13},
    "gaussian_d12": {"d_eff": 10.92, "quadratic": 0.59, "drift": 0.38},
    "corr_gaussian_d8": {"d_eff": 7.33, "quadratic": 0.79, "drift": 0.5},
    "copula_d6": {"d_eff": 5.15, "quadratic": 0.79, "drift": 0.56},
}

_REMOVED = {
    "GATE_SIZE_BY_D_EFF": (
        "GATE_SIZE_BY_D_EFF was removed in 4.0.0: its rates were measured on smooth "
        "laws whose floors bend over the grid, so they are not sizes, and they do not "
        "depend on d_eff alone. Use GATE_SIZE_6PT (size on exact power laws) and "
        "GATE_REJECTION_ON_SMOOTH_LAWS (rejection rates by law)."),
}


def __getattr__(name):
    if name in _REMOVED:
        raise AttributeError(_REMOVED[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Power of the six-point specification test (quadratic term, chosen in
# results/curvature_test_power.json) over a 32-fold range against the
# two-scale floor n^(-1/2) + 0.35 n^(-1/8), keyed by the median standard
# error of log f.
GATE_POWER_GRID_6PT = {0.01: 0.88, 0.03: 0.195, 0.05: 0.09}

# Nominal level at which `required_n_interval` delivers the requested
# coverage on exact single power laws, as a median over the regime in which
# it was measured. Source: results/interval_coverage.json.
INTERVAL_LEVEL_CALIBRATION = {0.8: 0.8, 0.85: 0.8556, 0.9: 0.9109, 0.95: 0.9565}

# Measured delivered coverage of the uncalibrated interval at nominal 0.90.
INTERVAL_COVERAGE_AT_090 = {"min": 0.86, "max": 0.915, "median": 0.89}

# Exponent of the floor of a law on finitely many points (W2 ~ n^{-1/4}).
DISCRETE_RATE_EXPONENT = 4.0

_CALIBRATION_REGIME = ("6-point grid, n_rep in [8,24], d_eff in [3.5,7.0], "
                       "median replicate CV in [0.02,0.16]")
_Z90 = 1.6448536269514722


def combine_severity(thresholds, cis) -> dict:
    """Two-component 90% interval for a severity threshold.

    thresholds : per-seed interpolated thresholds t_s
    cis        : per-seed binomial 90% intervals [lo_s, hi_s]

        var_within  = mean_s(((hi_s - lo_s) / (2 z90))^2)
        var_between = sample variance of {t_s}   (ddof = 1)
        interval    = median(t_s) +/- z90 sqrt(var_within + var_between)
    """
    t = np.asarray([x for x in thresholds if np.isfinite(x)], float)
    if t.size == 0:
        nan = float("nan")
        return dict(median=nan, sd_within=nan, sd_between=nan, sd_total=nan,
                    lo=nan, hi=nan, width_binomial_only=nan,
                    width_combined=nan, inflation=nan, n_seeds=0)
    half = []
    for c in cis:
        if c and np.all(np.isfinite(c)):
            half.append((c[1] - c[0]) / (2.0 * _Z90))
    sd_within = float(np.sqrt(np.mean(np.square(half)))) if half else 0.0
    sd_between = float(np.std(t, ddof=1)) if t.size > 1 else 0.0
    sd_total = float(np.sqrt(sd_within ** 2 + sd_between ** 2))
    med = float(np.median(t))
    w_binom = 2.0 * _Z90 * sd_within
    w_comb = 2.0 * _Z90 * sd_total
    return dict(median=med, sd_within=sd_within, sd_between=sd_between,
                sd_total=sd_total, lo=med - _Z90 * sd_total,
                hi=med + _Z90 * sd_total, width_binomial_only=w_binom,
                width_combined=w_comb,
                inflation=(w_comb / w_binom) if w_binom > 0 else float("nan"),
                n_seeds=int(t.size))


def _power(base: float, exponent: float) -> float:
    """`base ** exponent` for `base > 0`, returning inf instead of raising
    OverflowError when the result exceeds the floating-point range.

    Every prescription has the form (C / target)^d. A fitted slope close to
    zero makes d, and with it the prescription, arbitrarily large; the honest
    value is then "unbounded at this precision", not an exception. Below the
    overflow the result is exactly `float(base) ** float(exponent)`.
    """
    try:
        return float(base) ** float(exponent)
    except OverflowError:
        return float("inf")


def _half_slices(k: int):
    """Index ranges of the lower and upper halves of a k-point grid."""
    if k >= 4:
        return slice(0, k // 2), slice(k - k // 2, k)
    return slice(0, 2), slice(k - 2, k)


def _wls_line(x, y, w=None):
    """(slope, intercept) of the line minimising sum_i w_i (y_i - a - b x_i)^2.

    numpy.polyfit applies its weights to the unsquared residuals, so the
    square roots of the weights are passed. Without valid weights the fit is
    unweighted.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if w is not None:
        w = np.asarray(w, float)
        if np.all(np.isfinite(w)) and np.all(w >= 0) and np.max(w) > 0:
            s, b = np.polyfit(x, y, 1, w=np.sqrt(w))
            return float(s), float(b)
    s, b = np.polyfit(x, y, 1)
    return float(s), float(b)


def _wls_quad(x, y, w):
    """Curvature coefficient of the weighted quadratic fit of y on x."""
    c = np.polyfit(np.asarray(x, float) - np.mean(x), np.asarray(y, float), 2,
                   w=np.sqrt(np.asarray(w, float)))
    return float(c[0])


def _exponent(ns, fs, ws) -> float:
    """Effective exponent -1/slope of a weighted log-log fit; inf when the
    floor does not decrease, nan with fewer than two points."""
    if len(ns) < 2:
        return float("nan")
    s, _ = _wls_line(np.log(ns), np.log(fs), ws)
    return float(-1.0 / s) if s < 0 else float("inf")


@dataclass
class FloorLaw:
    """Fitted law floor(n) = C * n^(-1/d_eff), with the sweep it came from."""
    C: float
    d_eff: float
    n_grid: np.ndarray
    floors: np.ndarray
    stds: np.ndarray
    metric: str
    r2: float
    warnings: List[str] = field(default_factory=list)
    d_eff_low: float = float("nan")
    d_eff_high: float = float("nan")
    drift_p_value: float = float("nan")
    n_rep: int = 0
    se_log: Optional[np.ndarray] = None
    quad_p_value: float = float("nan")
    spec_test: str = "quadratic"
    replicates: Optional[dict] = None

    @property
    def exponent_drift(self) -> float:
        """Ratio of the larger to the smaller half-grid exponent.

        Descriptive; the calibrated statistic is `drift_p_value`.
        """
        a, b = self.d_eff_low, self.d_eff_high
        if not (np.isfinite(a) and np.isfinite(b)) or min(a, b) <= 0:
            return float("nan")
        return float(max(a, b) / min(a, b))

    @property
    def decreasing(self) -> bool:
        """The measured floor decreases strictly over the grid."""
        return bool(np.all(np.diff(np.asarray(self.floors, float)) < 0))

    @property
    def spec_p_value(self) -> float:
        """p-value of the specification test in use (`spec_test`)."""
        if self.spec_test == "drift":
            return float(self.drift_p_value)
        if self.spec_test == "quadratic":
            return float(self.quad_p_value)
        if self.spec_test == "both":
            p = (self.drift_p_value, self.quad_p_value)
            return float(min(1.0, 2.0 * min(p))) if all(np.isfinite(p)) else float("nan")
        raise ValueError(f"unknown spec_test {self.spec_test!r}")

    @property
    def single_exponent_ok(self) -> bool:
        """Admissibility: the floor decreases over the grid and the
        specification test does not reject at 0.05 ("not contradicted at the
        available precision"). A missing p-value counts as a failure."""
        p = self.spec_p_value
        return bool(self.decreasing and np.isfinite(p) and p >= 0.05)

    def _wls_cov(self):
        logn = np.log(np.asarray(self.n_grid, float))
        logf = np.log(np.asarray(self.floors, float))
        w = (np.asarray(self.floors, float)
             / np.maximum(np.asarray(self.stds, float), 1e-15)) ** 2
        X = np.column_stack([logn, np.ones_like(logn)])
        WX = X * w[:, None]
        XtWX = X.T @ WX
        beta = np.linalg.solve(XtWX, WX.T @ logf)
        resid = logf - X @ beta
        dof = max(len(logn) - 2, 1)
        sigma2 = float((w * resid ** 2).sum() / dof)
        return beta, sigma2 * np.linalg.inv(XtWX), dof

    def d_eff_ci(self, level: float = 0.90) -> tuple:
        """Interval for d_eff from the t interval of the fitted slope
        (residual-based weighted least-squares covariance, k - 2 degrees of
        freedom); the upper end is inf when the slope interval reaches 0."""
        if len(self.n_grid) < 3:
            return (float("nan"), float("nan"))
        beta, cov, dof = self._wls_cov()
        s, se = float(beta[0]), float(np.sqrt(cov[0, 0]))
        t = float(stats.t.ppf(0.5 + level / 2, dof))
        lo_s, hi_s = s - t * se, s + t * se
        d_lo = -1.0 / lo_s if lo_s < 0 else float("inf")
        d_hi = -1.0 / hi_s if hi_s < 0 else float("inf")
        return (float(min(d_lo, d_hi)), float(max(d_lo, d_hi)))

    def consistent_with_discrete_rate(self, level: float = 0.90) -> bool:
        """True when the exponent interval contains 4, the rate of a law on
        finitely many points."""
        lo, hi = self.d_eff_ci(level)
        return bool(lo <= DISCRETE_RATE_EXPONENT <= hi)

    def required_n_range(self, target_floor: float) -> dict:
        """Invert the floor under the low-half, high-half and full fits.

        The half fits use the same weighted least squares as the full fit.
        Their disagreement shows how strongly a prescription depends on the
        part of the grid it extrapolates.
        """
        if target_floor <= 0:
            raise ValueError("target_floor must be positive")
        lo_idx, hi_idx = _half_slices(len(self.n_grid))

        def _fit_Cd(ns, fs, ws):
            ns = np.asarray(ns, float)
            fs = np.asarray(fs, float)
            if len(ns) < 2 or np.any(fs <= 0):
                return float("nan"), float("nan")
            slope, intercept = _wls_line(np.log(ns), np.log(fs), ws)
            if slope >= 0:
                return float("nan"), float("nan")
            return float(np.exp(intercept)), float(-1.0 / slope)

        def _invert(C, d):
            if not (np.isfinite(C) and np.isfinite(d) and d > 0 and C > 0):
                return float("nan")
            return _power(C / target_floor, d)

        wts = (self.floors / np.maximum(self.stds, 1e-15)) ** 2
        C_lo, d_lo = _fit_Cd(self.n_grid[lo_idx], self.floors[lo_idx], wts[lo_idx])
        C_hi, d_hi = _fit_Cd(self.n_grid[hi_idx], self.floors[hi_idx], wts[hi_idx])
        n_low = _invert(C_lo, d_lo)
        n_high = _invert(C_hi, d_hi)
        n_full = _invert(self.C, self.d_eff)
        # inf when exactly one half-fit prescription is unbounded (the fits
        # disagree without bound); nan when either is undefined or both are
        # unbounded
        pos = [x for x in (n_low, n_high) if x > 0]
        ratio = (float(max(pos) / min(pos)) if len(pos) == 2 and np.isfinite(min(pos))
                 else float("nan"))
        return {"n_low_fit": n_low, "n_high_fit": n_high, "n_full_fit": n_full,
                "ratio": ratio, "ok": bool(self.single_exponent_ok),
                "d_eff_low": float(self.d_eff_low),
                "d_eff_high": float(self.d_eff_high),
                "target_floor": float(target_floor)}

    def _envelope(self, target_floor: float, drift: float) -> tuple:
        """Prescriptions under the two piecewise alternatives of drift
        `drift` used by `severity` (exponents d sqrt(drift), d / sqrt(drift)
        on the two halves, and the reverse), continued beyond the grid with
        the exponent of the upper half."""
        logn = np.log(self.n_grid)
        n_mid = float(np.exp(logn.mean()))
        f_mid = float(self.C * n_mid ** (-1.0 / self.d_eff))
        out = []
        for dh in (self.d_eff / np.sqrt(drift), self.d_eff * np.sqrt(drift)):
            if target_floor >= f_mid:
                dl = self.d_eff * self.d_eff / dh
                out.append(n_mid * _power(f_mid / target_floor, dl))
            else:
                out.append(n_mid * _power(f_mid / target_floor, dh))
        return min(out), max(out)

    def required_n_interval(self, target_floor: float, level: float = 0.90,
                            n_mc: int = 4000, seed: int = 0,
                            calibrate: bool = False,
                            specification_drift: Optional[float] = None) -> dict:
        """Interval for the sample size at which the floor reaches a target.

        The weighted least-squares fit of log f on log n gives the covariance
        of (slope, intercept). Coefficient pairs are drawn from the
        multivariate t distribution with k - 2 degrees of freedom centred at
        the estimate, mapped to (C, d) = (e^intercept, -1/slope), and the
        prescription n = (C/t)^d is evaluated for each draw; the interval is
        a pair of quantiles. A draw whose slope is not negative describes a floor
        that never falls to the target, and counts as an unbounded size (up to
        release 5.3.0 such draws were left out, which could cut the upper end). This is the precision of the fit, not the
        accuracy of the extrapolation: it assumes the single power law. It is
        also the precision given the pool. The sizes of a grid split from one
        pool share its error, which the residuals of the fit do not show: over
        independent pools the calibrated 90% interval covered in 34 to 67% of
        trials on Gaussian laws and in 16 to 25% on a heavy-tailed one, against
        71 to 94% with independent samples (results/prescription_pools.json).
        Report it with the specification envelope, which covered in 97 to 100% of the
        same pools on four laws without heavy tails, but in 54 to 59% on the
        heavy-tailed one (results/envelope_pools.json): there neither is reliable.

        With `specification_drift` (for example the severity threshold
        drift_50 of `severity_panel`), the interval is widened to the
        prescriptions of the piecewise alternatives with that drift, which a
        non-rejection does not exclude (`specification_envelope`).
        """
        if target_floor <= 0:
            raise ValueError("target_floor must be positive")
        logn = np.log(np.asarray(self.n_grid, float))
        w = (np.asarray(self.floors, float)
             / np.maximum(np.asarray(self.stds, float), 1e-15)) ** 2
        if not (np.all(np.isfinite(w)) and np.max(w) > 0 and len(logn) >= 3):
            return {"n_point": float("nan"), "ok": False,
                    "note": "degenerate weights; interval undefined"}
        _, cov, nu = self._wls_cov()
        beta = np.array([-1.0 / self.d_eff, np.log(self.C)])
        rng = np.random.default_rng(seed + 77)
        L = np.linalg.cholesky(cov)
        z = rng.normal(size=(n_mc, 2))
        u = rng.chisquare(nu, size=n_mc)
        draws = beta + (z @ L.T) / np.sqrt(u / nu)[:, None]
        slopes, intercepts = draws[:, 0], draws[:, 1]
        ok_mask = slopes < 0
        d_draws = np.full(n_mc, np.inf)
        d_draws[ok_mask] = -1.0 / slopes[ok_mask]
        n_draws = np.full(n_mc, np.inf)
        with np.errstate(over="ignore", invalid="ignore"):
            n_draws[ok_mask] = np.power(np.exp(intercepts[ok_mask]) / target_floor,
                                        d_draws[ok_mask])
        n_draws = np.where(np.isfinite(n_draws), n_draws, np.inf)

        def quantile(x, p):
            # an order statistic where the interpolation would meet infinity
            top = float(np.quantile(x, p, method="higher"))
            return float(np.quantile(x, p)) if np.isfinite(top) else top

        level_requested = float(level)
        cvs = (np.asarray(self.stds, float)
               / np.maximum(np.asarray(self.floors, float), 1e-15))
        cv_med = float(np.median(cvs)) if cvs.size else float("nan")
        in_regime = bool(len(self.n_grid) == 6 and 8 <= int(self.n_rep) <= 24
                         and 3.5 <= float(self.d_eff) <= 7.0
                         and 0.02 <= cv_med <= 0.16)
        refused = None
        if calibrate and not in_regime:
            calibrate = False
            refused = ("law outside the measured calibration regime ("
                       + _CALIBRATION_REGIME + "); interval returned "
                       "uncalibrated at the requested nominal level")
        if calibrate:
            xs = sorted(INTERVAL_LEVEL_CALIBRATION)
            ys = [INTERVAL_LEVEL_CALIBRATION[k] for k in xs]
            level = float(np.clip(np.interp(level_requested, xs, ys), 0.5, 0.999))
        q = (1.0 - level) / 2.0
        out = {
            "n_point": required_n(self, target_floor),
            "n_lo": quantile(n_draws, q),
            "n_med": quantile(n_draws, 0.5),
            "n_hi": quantile(n_draws, 1.0 - q),
            "d_lo": quantile(d_draws, q),
            "d_hi": quantile(d_draws, 1.0 - q),
            "unbounded_fraction": float(1.0 - ok_mask.mean()),
            "ok": bool(self.single_exponent_ok),
            "target_floor": float(target_floor),
            "n_mc": int(n_mc), "level": float(level),
            "calibrated": bool(calibrate),
            "calibration_refused": refused,
            "requested_level": level_requested,
            "applied_level": float(level),
            "in_calibration_regime": in_regime,
            "calibration_regime": _CALIBRATION_REGIME,
            "observed_regime": {"n_points": int(len(self.n_grid)),
                                "n_rep": int(self.n_rep),
                                "d_eff": float(self.d_eff),
                                "cv_median": cv_med},
            "delivered_coverage_at_nominal_090": dict(INTERVAL_COVERAGE_AT_090),
            "specification_drift": specification_drift,
        }
        if specification_drift is not None and np.isfinite(specification_drift) \
                and specification_drift > 1.0:
            e_lo, e_hi = self._envelope(target_floor, float(specification_drift))
            out["specification_envelope"] = [e_lo, e_hi]
            out["n_lo"] = float(min(out["n_lo"], e_lo))
            out["n_hi"] = float(max(out["n_hi"], e_hi))
        return out

    def severity(self, drift_boot: int = 400, trials: int = 200,
                 seed: int = 0) -> dict:
        """Which departures from a single exponent the specification test
        detects (the test of `spec_test`: drift ratio or, by default, the
        quadratic term; the drift only parameterises the alternative).

        The alternative for a drift factor delta is a piecewise power law,
        continuous at the geometric midpoint of the grid, with exponents
        d_eff * sqrt(delta) on the lower half and d_eff / sqrt(delta) on the
        upper half, perturbed by the measured noise of the profile. The
        rejection rate is estimated on the grid delta in {1.1, 1.25, 1.5, 2, 3}
        and the thresholds `drift_50` and `drift_80`, at which it reaches 1/2
        and 0.8, are interpolated linearly in log delta. `drift_50_ci90` is
        the binomial Monte-Carlo interval at this seed; `severity_panel`
        adds the between-seed component.
        """
        if not np.isfinite(self.drift_p_value):
            return {"note": "no curvature p-value; severity undefined"}
        rng = np.random.default_rng(seed + 5150)
        k = len(self.n_grid)
        lo_idx, hi_idx = _half_slices(k)
        logn = np.log(self.n_grid)
        w = (self.floors / np.maximum(self.stds, 1e-15)) ** 2
        cv = self.stds / np.maximum(self.floors, 1e-15)
        se_log = (np.asarray(self.se_log, float)
                  if getattr(self, "se_log", None) is not None
                  and np.all(np.isfinite(np.asarray(self.se_log, float)))
                  else np.sqrt(np.pi / 2.0) * cv / np.sqrt(max(self.n_rep, 1)))
        base = np.log(self.C) - logn / self.d_eff

        use_quad = self.spec_test == "quadratic" and k >= 4

        def _drift(f):
            if use_quad:
                return abs(_wls_quad(logn, np.log(f), w))
            a = _exponent(self.n_grid[lo_idx], f[lo_idx], w[lo_idx])
            b = _exponent(self.n_grid[hi_idx], f[hi_idx], w[hi_idx])
            if not (np.isfinite(a) and np.isfinite(b) and min(a, b) > 0):
                return float("nan")
            return float(max(a, b) / min(a, b))

        null_drift = np.empty(drift_boot)
        for t in range(drift_boot):
            fb = np.exp(base + rng.normal(0.0, se_log))
            null_drift[t] = _drift(fb)
        null_drift = null_drift[np.isfinite(null_drift)]

        def _alt_floors(true_drift):
            d_lo = self.d_eff * np.sqrt(true_drift)
            d_hi = self.d_eff / np.sqrt(true_drift)
            n_mid = float(np.exp(logn.mean()))
            f_mid = float(self.C * np.power(n_mid, -1.0 / self.d_eff))
            return np.where(
                self.n_grid <= n_mid,
                f_mid * np.power(self.n_grid / n_mid, -1.0 / d_lo),
                f_mid * np.power(self.n_grid / n_mid, -1.0 / d_hi))

        def _reject_rate(true_drift):
            f_alt = _alt_floors(true_drift)
            rej = 0
            for _ in range(trials):
                f = np.exp(np.log(f_alt) + rng.normal(0.0, se_log))
                if np.any(f <= 0):
                    continue
                obs = _drift(f)
                if not np.isfinite(obs):
                    continue
                p = (np.sum(null_drift >= obs) + 1) / (len(null_drift) + 1)
                rej += int(p < 0.05)
            return rej / max(trials, 1)

        grid = [1.1, 1.25, 1.5, 2.0, 3.0]
        rates = [_reject_rate(g) for g in grid]
        mcse = float(np.sqrt(0.25 / max(trials, 1)))
        viol = sum(1 for i in range(len(rates) - 1)
                   if rates[i + 1] < rates[i] - 3 * mcse)

        def _cross(target, rr):
            rr = np.asarray(rr, float)
            lg = np.log(np.asarray(grid, float))
            if rr[-1] < target:
                return float("nan")
            if rr[0] >= target:
                return float(grid[0])
            j = int(np.argmax(rr >= target))
            r0, r1 = rr[j - 1], rr[j]
            if r1 <= r0:
                return float(grid[j])
            f = (target - r0) / (r1 - r0)
            return float(np.exp(lg[j - 1] + f * (lg[j] - lg[j - 1])))

        rng_ci = np.random.default_rng(seed + 991)
        se_vec = np.sqrt(np.clip(np.asarray(rates, float), 0, 1)
                         * (1 - np.clip(np.asarray(rates, float), 0, 1))
                         / max(trials, 1))
        boot50, boot80 = [], []
        for _ in range(600):
            pert = np.clip(np.asarray(rates, float)
                           + rng_ci.normal(0.0, np.maximum(se_vec, 1e-9)), 0, 1)
            pert = np.maximum.accumulate(pert)
            boot50.append(_cross(0.5, pert))
            boot80.append(_cross(0.8, pert))

        def _ci(v):
            v = np.asarray(v, float)
            f = v[np.isfinite(v)]
            if f.size < 30:
                return [float("nan"), float("nan")]
            return [float(np.quantile(f, 0.05)), float(np.quantile(f, 0.95))]

        return {"drift_observed": float(self.exponent_drift),
                "drift_grid": grid, "rejection_rate": rates,
                "rejection_rate_mcse": mcse, "monotone": bool(viol == 0),
                "drift_50": _cross(0.5, rates), "drift_80": _cross(0.8, rates),
                "drift_50_ci90": _ci(boot50), "drift_80_ci90": _ci(boot80),
                "power_at_observed": float(np.interp(
                    self.exponent_drift, grid, rates))
                if np.isfinite(self.exponent_drift) else float("nan"),
                "n_grid_points": int(k)}

    def severity_panel(self, seeds: Sequence[int] = tuple(range(8)),
                       drift_boot: int = 600, trials: int = 200) -> dict:
        """Severity threshold with its combined Monte-Carlo interval.

        Runs `severity(drift_boot, trials, seed=s)` for every seed and
        combines the per-seed thresholds with `combine_severity`, so that the
        interval contains both the binomial and the between-seed component.
        """
        ts, cis, obs = [], [], float("nan")
        for sd in seeds:
            sv = self.severity(drift_boot=drift_boot, trials=trials, seed=sd)
            ts.append(sv.get("drift_50", float("nan")))
            cis.append(sv.get("drift_50_ci90"))
            obs = sv.get("drift_observed", obs)
        comb = combine_severity(ts, cis)
        inside = bool(np.isfinite(comb["lo"]) and np.isfinite(obs)
                      and comb["lo"] <= obs <= comb["hi"])
        return {"drift_observed": float(obs),
                "drift_50": comb["median"],
                "drift_50_ci90": [comb["lo"], comb["hi"]],
                "drift_50_ci90_within": [comb["median"] - _Z90 * comb["sd_within"],
                                         comb["median"] + _Z90 * comb["sd_within"]],
                "sd_within": comb["sd_within"], "sd_between": comb["sd_between"],
                "sd_total": comb["sd_total"], "inflation": comb["inflation"],
                "per_seed_drift_50": [float(x) for x in ts],
                "per_seed_ci90": cis, "observed_inside_ci": inside,
                "n_seeds": comb["n_seeds"],
                "settings": {"seeds": list(seeds), "drift_boot": drift_boot,
                             "trials": trials}}

    def floor_at(self, n: float) -> float:
        return float(self.C * np.power(n, -1.0 / self.d_eff))

    def summary(self) -> str:
        lo, hi = self.d_eff_ci()
        L = [f"floor law [{self.metric}]:  floor(n) = {self.C:.4f} * "
             f"n^(-1/{self.d_eff:.2f})   d_eff 90% CI [{lo:.2f}, {hi:.2f}]   "
             f"R^2={self.r2:.4f}",
             f"  fitted on n = {[int(x) for x in self.n_grid]}",
             f"  half-grid exponents: {self.d_eff_low:.2f} (low n), "
             f"{self.d_eff_high:.2f} (high n); drift {self.exponent_drift:.2f}x, "
             f"curvature p = {self.drift_p_value:.3f}, quadratic p = "
             f"{self.quad_p_value:.3f}; admissible = {self.single_exponent_ok}"]
        L += [f"  [!] {w}" for w in self.warnings]
        return "\n".join(L)


def fit_floor_law(X: Optional[np.ndarray] = None,
                  n_grid: Optional[Sequence[int]] = None,
                  metric: str = "w2", n_rep: int = 20, seed: int = 0,
                  drift_boot: int = 2000, spec_test: str = "quadratic",
                  _replicates=None, **kw) -> FloorLaw:
    """Fit floor(n) = C n^(-1/d_eff) from repeated disjoint splits of X.

    The default grid has six sizes N/64, N/32, ..., N/2. At each size the
    floor is the median of `n_rep` replicates; the law is fitted by weighted
    least squares on log-log axes with weights (floor / sd)^2. The curvature
    test compares the ratio of the exponents fitted to the two halves of the
    grid with its distribution under the fitted law, simulated with the
    bootstrap standard error of each log-median.

    `_replicates`, a dict {n: replicate values}, replaces the sweep on X and
    runs every later step unchanged. It exists to measure the size and power
    of the test through this function, and is not meant for real data.
    """
    if _replicates is None and X is None:
        raise ValueError("either X or _replicates must be provided")
    if _replicates is not None:
        X = None
    X = None if X is None else np.asarray(X, float)
    N = len(X) if X is not None else 2 * max(int(k) for k in _replicates)

    if not FLOOR_IS_POSITIVE.get(metric, True):
        raise ValueError(
            f"metric={metric!r} has no resolution floor: it is an unbiased "
            "statistic whose same-law expectation is zero, so log(floor) is "
            "undefined. For such statistics the design quantity is the null "
            "variance (a classical two-sample power analysis). Use metric='w2'.")
    import warnings as _w
    if not DIMENSION_GOVERNED_RATE.get(metric, False):
        _w.warn(f"metric={metric!r} does not have a dimension-governed floor rate; "
                "d_eff is a descriptive exponent.", RuntimeWarning, stacklevel=2)

    if n_grid is None:
        top = N // 2
        n_grid = [max(16, int(top / f)) for f in (32, 16, 8, 4, 2, 1)]
        n_grid = sorted(set(n for n in n_grid if 2 * n <= N))
    n_grid = np.asarray(sorted(set(int(n) for n in n_grid)), dtype=float)
    if len(n_grid) < 3:
        raise ValueError(f"need >=3 distinct sizes with 2n<=N={N}; got {n_grid}")

    floors, stds, se_boot, reps = [], [], [], {}
    _srng = np.random.default_rng(seed + 13)
    for n in n_grid:
        if _replicates is not None and int(n) in _replicates:
            fr = FloorReport(values=np.asarray(_replicates[int(n)], float),
                             n_per_side=int(n), metric=metric,
                             n_rep=len(_replicates[int(n)]))
        elif _replicates is not None:
            raise KeyError(f"_replicates has no entry for grid point n={int(n)}; "
                           f"provided: {sorted(int(k) for k in _replicates)}")
        else:
            fr = resolution_floor(X, int(n), metric=metric, n_rep=n_rep,
                                  seed=seed, **kw)
        floors.append(fr.median)
        stds.append(max(fr.std, 1e-12))
        v = np.asarray(fr.values, float)
        reps[int(n)] = v
        if len(v) >= 3 and fr.median > 0:
            bidx = _srng.integers(0, len(v), size=(2000, len(v)))
            bmed = np.median(v[bidx], axis=1)
            se_boot.append(max(float(np.std(np.log(np.maximum(bmed, 1e-300)),
                                            ddof=1)), 1e-12))
        else:
            se_boot.append(float("nan"))
    law = floor_law_from_profile(
        n_grid, np.asarray(floors, float), np.asarray(stds, float),
        se_log=np.asarray(se_boot, float), n_rep=n_rep, metric=metric,
        seed=seed, drift_boot=drift_boot, spec_test=spec_test,
        n_obs=len(X) if X is not None else None)
    law.replicates = reps
    return law


def floor_law_from_profile(n_grid: Sequence[float], floors: Sequence[float],
                           stds: Sequence[float],
                           se_log: Optional[Sequence[float]] = None,
                           n_rep: int = 20, metric: str = "w2", seed: int = 0,
                           drift_boot: int = 2000, spec_test: str = "quadratic",
                           n_obs: Optional[int] = None) -> FloorLaw:
    """Fit the floor law to a measured profile and run the specification tests.

    n_grid, floors and stds are the grid of per-side sizes, the floor (median
    of the replicates) and the standard deviation of the replicates at each
    size; se_log is the standard error of each log-median (by default
    sqrt(pi/2) CV / sqrt(n_rep), the large-sample value for a median).

    The law is fitted by weighted least squares of log f on log n with
    weights (f / s)^2. The curvature (drift) p-value compares the ratio of the
    half-grid exponents with its distribution over `drift_boot` profiles drawn
    from the fitted law with independent normal errors of standard deviation
    se_log on the log scale; the quadratic p-value compares the curvature
    coefficient of a weighted quadratic fit in log n with its distribution
    over the same draws.
    """
    n_grid = np.asarray(n_grid, float)
    floors = np.asarray(floors, float)
    stds = np.maximum(np.asarray(stds, float), 1e-12)
    if np.any(floors <= 0):
        bad = [int(n) for n, f in zip(n_grid, floors) if f <= 0]
        raise ValueError(f"the measured floor is non-positive at n = {bad} with "
                         f"metric={metric!r}; log(floor) is undefined. Check for "
                         "duplicated rows or a degenerate column.")
    cv_grid = stds / floors
    default_se = np.sqrt(np.pi / 2.0) * cv_grid / np.sqrt(max(int(n_rep), 1))
    if se_log is None:
        se_log = default_se
    else:
        se_log = np.asarray(se_log, float)
        se_log = np.where(np.isfinite(se_log), se_log, default_se)

    logn, logf = np.log(n_grid), np.log(floors)
    w = (floors / stds) ** 2
    slope, intercept = _wls_line(logn, logf, w)
    pred = intercept + slope * logn
    ybar = float(np.average(logf, weights=w))
    ss_res = float((w * (logf - pred) ** 2).sum())
    ss_tot = float((w * (logf - ybar) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    lo_idx, hi_idx = _half_slices(len(n_grid))
    d_low = _exponent(n_grid[lo_idx], floors[lo_idx], w[lo_idx])
    d_high = _exponent(n_grid[hi_idx], floors[hi_idx], w[hi_idx])
    drift = (max(d_low, d_high) / min(d_low, d_high)
             if np.isfinite(d_low) and np.isfinite(d_high)
             and min(d_low, d_high) > 0 else float("nan"))

    drift_p = quad_p = float("nan")
    if np.isfinite(drift) and np.all(np.isfinite(se_log)) and np.all(se_log > 0):
        brng = np.random.default_rng(seed + 991)
        null = np.empty(drift_boot)
        qnull = np.empty(drift_boot)
        q_obs = abs(_wls_quad(logn, logf, w)) if len(n_grid) >= 4 else float("nan")
        for t in range(drift_boot):
            lfb = pred + brng.normal(0.0, se_log)
            fb = np.exp(lfb)
            a = _exponent(n_grid[lo_idx], fb[lo_idx], w[lo_idx])
            b = _exponent(n_grid[hi_idx], fb[hi_idx], w[hi_idx])
            null[t] = (max(a, b) / min(a, b)
                       if np.isfinite(a) and np.isfinite(b) and min(a, b) > 0
                       else np.inf)
            if np.isfinite(q_obs):
                qnull[t] = abs(_wls_quad(logn, lfb, w))
        drift_p = float((np.sum(null >= drift) + 1) / (drift_boot + 1))
        if np.isfinite(q_obs):
            quad_p = float((np.sum(qnull >= q_obs) + 1) / (drift_boot + 1))

    warn: List[str] = []
    if not np.isfinite(drift_p):
        warn.append("the curvature test produced no p-value (undefined drift or "
                    "degenerate standard errors); the profile is not admissible.")
    if not np.all(np.diff(floors) < 0):
        warn.append("the measured floor is not decreasing over the grid; no single "
                    "power law describes it and the profile is not admissible.")
    spec_p = quad_p if spec_test == "quadratic" else drift_p
    if np.isfinite(spec_p) and spec_p < 0.05:
        warn.append(f"the specification test rejects a single power law ({spec_test} "
                    f"p = {spec_p:.3f}; half-grid exponents {d_low:.2f} at low n and "
                    f"{d_high:.2f} at high n). Report the half-fit range instead of a "
                    "prescription.")
    if slope >= 0:
        warn.append("the floor does not decrease with n; the fit is meaningless.")
        d_eff = float("inf")
    else:
        d_eff = float(-1.0 / slope)
    if np.isfinite(spec_p) and spec_p >= 0.05:
        warn.append(f"a single exponent is not contradicted at this precision "
                    f"({spec_test} p = {spec_p:.3f}). The test has limited power; "
                    "FloorLaw.severity() states which departures this non-rejection "
                    "excludes.")
    if n_obs is not None and n_obs < 2048:
        warn.append(f"N={n_obs}: the grid is short and d_eff is poorly determined.")
    law = FloorLaw(float(np.exp(intercept)), d_eff, n_grid, floors, stds, metric,
                   r2, warn, d_eff_low=d_low, d_eff_high=d_high,
                   drift_p_value=drift_p, n_rep=int(n_rep),
                   se_log=np.asarray(se_log, float), quad_p_value=quad_p,
                   spec_test=spec_test)
    if np.isfinite(d_eff) and len(n_grid) >= 3:
        lo, hi = law.d_eff_ci()
        if lo <= DISCRETE_RATE_EXPONENT <= hi:
            law.warnings.append(
                f"the 90% interval of d_eff [{lo:.2f}, {hi:.2f}] contains 4, the "
                "exponent of a law on finitely many points: the decay is "
                "consistent with an atom-dominated law and d_eff is not a "
                "dimension here.")
    return law


def two_term_fit(n_grid: Sequence[float], floors2: Sequence[float],
                 se2: Optional[Sequence[float]] = None,
                 d_grid: Sequence[float] = tuple(np.linspace(2.5, 40.0, 376))) -> dict:
    """Fit phi2(n) = a n^{-1/2} + b n^{-2/d} with a, b >= 0 to squared floors.

    The two terms are the structure of the general rate bounds for W2^2
    (Fournier and Guillin 2015): a finite-support part decays as n^{-1/2} and
    a d-dimensional part as n^{-2/d}. For each d on `d_grid` the
    nonnegative least-squares coefficients are found in closed form on the
    relative scale, and the best d is returned with the residual sum of
    squares of the fit and of the single power law b n^{-2/d}.
    """
    from scipy.optimize import nnls
    n = np.asarray(n_grid, float)
    y = np.asarray(floors2, float)
    s = np.asarray(se2, float) if se2 is not None else 0.05 * y
    wts = 1.0 / np.maximum(s, 1e-15)
    best = None
    for d in d_grid:
        A = np.column_stack([n ** -0.5, n ** (-2.0 / d)]) * wts[:, None]
        coef, rn = nnls(A, y * wts)
        if best is None or rn < best[2]:
            best = (float(d), coef, float(rn))
    d, coef, rn = best
    lg = np.polyfit(np.log(n), np.log(y), 1, w=y * wts)
    single = np.exp(np.polyval(lg, np.log(n)))
    rs = float(np.sqrt((((single - y) * wts) ** 2).sum()))
    return {"d": d, "a": float(coef[0]), "b": float(coef[1]),
            "share_parametric_at_grid_max": float(coef[0] * n[-1] ** -0.5
                                                  / (coef[0] * n[-1] ** -0.5
                                                     + coef[1] * n[-1] ** (-2 / d))),
            "rss_two_term": float(rn ** 2), "rss_single": float(rs ** 2),
            "single_exponent_d": float(-2.0 / lg[0]) if lg[0] < 0 else float("inf")}


def _sizing_admissible(law: FloorLaw) -> bool:
    """A single exponent is not contradicted and the fit decreases."""
    return bool(law.single_exponent_ok and np.isfinite(law.d_eff) and law.d_eff > 0)


def required_n(law: FloorLaw, target_floor: float) -> float:
    """Per-side size at which the floor reaches `target_floor`.

    Inverts floor(n) = C n^(-1/d_eff). Returns nan when the profile is not
    admissible; use `law.required_n_range` there. The prescription grows like
    (C / target)^d_eff, so the same relative error in the exponent costs more
    the further the target lies beyond the grid.
    """
    if target_floor <= 0:
        raise ValueError("target_floor must be positive")
    if not _sizing_admissible(law):
        return float("nan")
    return _power(law.C / target_floor, law.d_eff)


def required_n_sensitivity(law: FloorLaw, target_floor: float,
                           rel_d_err: float = 0.05) -> dict:
    """Range of `required_n` under a relative exponent error of `rel_d_err`."""
    n0 = required_n(law, target_floor)
    if np.isnan(n0):
        return {"n": float("nan"), "note": "single exponent not identified"}
    lo = _power(law.C / target_floor, law.d_eff * (1 - rel_d_err))
    hi = _power(law.C / target_floor, law.d_eff * (1 + rel_d_err))
    return {"n": n0, "n_low": lo, "n_high": hi,
            "ratio": float(hi / lo) if 0 < lo < float("inf") else float("nan"),
            "rel_d_err": rel_d_err, "d_eff": float(law.d_eff),
            "C_over_target": float(law.C / target_floor)}


def resolvable_effect(*args, **kwargs):
    """Removed in 4.0.0.

    It extrapolated the floor's spread along the floor law at a constant
    coefficient of variation; on the benchmark tables the paired spread falls
    at close to n^{-1/2} instead. Use certgen.paired_pilot and
    certgen.required_n_for_difference to size a comparison of generators, and
    certgen.minimum_detectable_shift for detection against the data.
    """
    raise NotImplementedError(resolvable_effect.__doc__)


def power_curve(*args, **kwargs):
    """Removed in 4.0.0; see `resolvable_effect`."""
    raise NotImplementedError(resolvable_effect.__doc__)
