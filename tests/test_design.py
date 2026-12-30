"""Floor laws, the specification tests, the prescription interval and severity."""
import numpy as np
import pytest
from scipy import stats

import certgen as cg
from certgen.design import INTERVAL_LEVEL_CALIBRATION
from conftest import artifact

GRID = np.array([125.0, 250, 500, 1000, 2000, 4000])


def _profile(f, cv=0.03, spec_test="quadratic", seed=0):
    """A floor profile with replicate CV `cv` and no departure from `f`."""
    return cg.floor_law_from_profile(GRID, f, cv * f, n_rep=20, seed=seed,
                                     spec_test=spec_test)


def test_floor_law_on_a_copula(law6):
    assert law6.r2 > 0.90
    assert 0 < law6.d_eff < 100
    assert len(law6.n_grid) >= 6 and law6.decreasing
    assert law6.floor_at(4000) < law6.floor_at(400)
    for p in (law6.drift_p_value, law6.quad_p_value):
        assert 0.0 < p <= 1.0


@pytest.mark.parametrize("spec_test", ["quadratic", "drift"])
def test_admissibility_rule(spec_test):
    law = _profile(2.0 * GRID ** (-1 / 5), spec_test=spec_test)
    p = law.spec_p_value
    assert law.single_exponent_ok == (law.decreasing and np.isfinite(p) and p >= 0.05)


def test_an_exact_power_law_is_admissible():
    law = _profile(2.0 * GRID ** (-1 / 5), cv=0.01)
    assert law.single_exponent_ok and law.d_eff == pytest.approx(5.0, rel=1e-9)


def test_the_quadratic_test_detects_a_two_scale_floor():
    f = GRID ** (-1 / 2) + 0.35 * GRID ** (-1 / 8)
    law = _profile(f, cv=0.005)
    assert law.quad_p_value < 0.05 and not law.single_exponent_ok


def test_an_increasing_profile_is_not_admissible():
    law = _profile(0.1 * GRID ** 0.05)
    assert not law.decreasing and not law.single_exponent_ok


def test_sizing_needs_an_admissible_profile():
    law = _profile(2.0 * GRID ** (-1 / 5), cv=0.01)
    target = law.floor_at(16000)
    assert cg.required_n(law, target) == pytest.approx(16000, rel=1e-9)
    bad = _profile(GRID ** (-1 / 2) + 0.35 * GRID ** (-1 / 8), cv=0.005)
    assert not np.isfinite(cg.required_n(bad, bad.floor_at(16000)))
    rng = bad.required_n_range(bad.floor_at(16000))
    assert np.isfinite(rng["n_full_fit"]) and rng["ok"] is False


def test_unbounded_prescriptions_are_inf_not_errors():
    """A nearly flat upper half gives an exponent near 1e5, and (C/t)^d
    exceeds the floating-point range. The prescription is then inf
    (unbounded at this precision) and the half-fit ratio inf; before 4.0.0
    this raised OverflowError (half_fit_ranges on the benchmark cells)."""
    from certgen.design import _power
    f = 2.0 * GRID ** (-1 / 5)
    f[3:] = f[2] * (GRID[3:] / GRID[2]) ** (-1e-5)
    r = _profile(f).required_n_range(0.9 * float(f[-1]))
    assert r["n_high_fit"] == float("inf")
    assert np.isfinite(r["n_low_fit"]) and r["n_low_fit"] > 0
    assert r["ratio"] == float("inf")
    assert _power(10.0, 400.0) == float("inf")
    assert _power(1.7, 6.3) == 1.7 ** 6.3      # exact below the overflow


def test_removed_sizing_functions_point_to_their_replacements():
    for fn in (cg.resolvable_effect, cg.power_curve):
        with pytest.raises(NotImplementedError, match="paired_pilot"):
            fn(None, 1000)
    with pytest.raises(AttributeError, match="GATE_REJECTION_ON_SMOOTH_LAWS"):
        cg.GATE_SIZE_BY_D_EFF


def test_exponent_interval_and_the_discrete_rate():
    """The interval comes from the residuals of the fit, so the profiles
    carry measurement noise."""
    noise = np.exp(np.random.default_rng(11).normal(0.0, 0.01, GRID.size))
    four = _profile(1.5 * GRID ** (-1 / 4) * noise, cv=0.02)
    lo, hi = four.d_eff_ci(0.90)
    assert lo < four.d_eff < hi
    assert lo < 4.0 < hi and four.consistent_with_discrete_rate()
    eight = _profile(1.5 * GRID ** (-1 / 8) * noise, cv=0.02)
    assert not eight.consistent_with_discrete_rate()


def test_two_term_fit_recovers_its_parameters():
    n = np.array([62.0, 125, 250, 500, 1000, 2000, 4000, 8000])
    f2 = 0.8 * n ** -0.5 + 1.5 * n ** (-2 / 8)
    fit = cg.two_term_fit(n, f2)
    assert fit["d"] == pytest.approx(8.0, abs=0.3)
    assert fit["a"] == pytest.approx(0.8, rel=0.15) and fit["b"] == pytest.approx(1.5, rel=0.1)


def test_weighted_fit_uses_inverse_variance_weights():
    """The weights multiply the squared residuals, as in the manuscript."""
    from certgen.design import _wls_line
    rng = np.random.default_rng(3)
    x = np.log(GRID)
    y = 1.2 - x / 5 + rng.normal(0.0, 0.02, x.size)
    w = rng.uniform(1.0, 50.0, x.size)
    X = np.column_stack([x, np.ones_like(x)])
    slope, intercept = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    assert _wls_line(x, y, w) == pytest.approx((slope, intercept), rel=1e-10)


def test_profile_fit_reproduces_the_fit_on_data(law6):
    law = cg.floor_law_from_profile(law6.n_grid, law6.floors, law6.stds,
                                    se_log=law6.se_log, n_rep=law6.n_rep)
    for a in ("C", "d_eff", "r2", "d_eff_low", "d_eff_high", "drift_p_value",
              "quad_p_value"):
        assert getattr(law, a) == pytest.approx(getattr(law6, a), rel=1e-12)


def test_interval_brackets_the_prescription(gaussian_law):
    iv = gaussian_law.required_n_interval(gaussian_law.floor_at(4000), level=0.90, seed=0)
    assert iv["n_lo"] <= iv["n_point"] <= iv["n_hi"]
    assert 0.0 <= iv["unbounded_fraction"] <= 1.0


def test_interval_uses_the_t_scale_of_the_fit(gaussian_law):
    """The exponent interval matches the textbook t interval of the WLS fit."""
    law = gaussian_law
    iv = law.required_n_interval(law.floor_at(4000), level=0.90, seed=0)
    logn, logf = np.log(law.n_grid), np.log(law.floors)
    w = (law.floors / law.stds) ** 2
    X = np.column_stack([logn, np.ones_like(logn)])
    XtWX = X.T @ (X * w[:, None])
    beta = np.linalg.solve(XtWX, (X * w[:, None]).T @ logf)
    nu = len(logn) - 2
    s2 = float((w * (logf - X @ beta) ** 2).sum() / nu)
    se = float(np.sqrt((s2 * np.linalg.inv(XtWX))[0, 0]))
    t = stats.t.ppf(0.95, nu)
    lo, hi = sorted([-1.0 / (beta[0] - t * se), -1.0 / (beta[0] + t * se)])
    assert 0.75 <= (iv["d_hi"] - iv["d_lo"]) / (hi - lo) <= 1.35


def test_specification_envelope_widens_the_interval(gaussian_law):
    law = gaussian_law
    plain = law.required_n_interval(law.floor_at(8000), level=0.90, seed=0)
    env = law.required_n_interval(law.floor_at(8000), level=0.90, seed=0,
                                  specification_drift=1.3)
    lo, hi = env["specification_envelope"]
    assert lo < plain["n_point"] < hi
    assert env["n_lo"] <= plain["n_lo"] and env["n_hi"] >= plain["n_hi"]


def test_level_calibration(gaussian_law):
    law = gaussian_law
    keys = sorted(INTERVAL_LEVEL_CALIBRATION)
    assert all(INTERVAL_LEVEL_CALIBRATION[k] >= k for k in keys)
    plain = law.required_n_interval(law.floor_at(4000), level=0.90, seed=0)
    cal = law.required_n_interval(law.floor_at(4000), level=0.90, seed=0, calibrate=True)
    if cal["in_calibration_regime"]:
        assert cal["calibrated"]
        assert cal["applied_level"] == pytest.approx(
            np.interp(0.90, keys, [INTERVAL_LEVEL_CALIBRATION[k] for k in keys]))
        assert cal["n_lo"] <= plain["n_lo"] and cal["n_hi"] >= plain["n_hi"]


def test_severity_thresholds_are_interpolated_with_an_interval():
    X = cg.Standardizer().fit_transform(np.random.default_rng(7).normal(size=(2048, 5)))
    law = cg.fit_floor_law(X, n_rep=12, seed=0)
    sv = [law.severity(seed=s) for s in (0, 1, 2)]
    d50 = [v["drift_50"] for v in sv]
    assert all(np.isfinite(d50))
    lo, hi = sv[0]["drift_50_ci90"]
    assert lo <= sv[0]["drift_50"] <= hi
    assert max(d50) - min(d50) < 0.5


def test_severity_panel_reproduces_the_stored_benchmark_result():
    from severity import law_from
    stored = artifact("severity.json")["tables"][0]
    rec = next(r for r in artifact("benchmark_floor_laws.json")["records"]
               if r["dataset"] == stored["dataset"])
    panel = law_from(rec).severity_panel()
    assert panel["drift_50"] == pytest.approx(stored["drift_50_median"], rel=1e-9)
    assert panel["drift_50_ci90"] == pytest.approx(stored["drift_50_ci90_combined"], rel=1e-9)


def test_library_constants_equal_their_artifacts():
    rates = {c["law"]: {"d_eff": round(c["d_eff_median"], 2),
                        "quadratic": round(c["reject_quadratic"], 3),
                        "drift": round(c["reject_drift"], 3)}
             for c in artifact("curvature_test_size.json")["cells"]}
    assert rates == cg.GATE_REJECTION_ON_SMOOTH_LAWS
    size = artifact("curvature_test_power.json")["six_point_mean_size"]
    assert {k: round(size[k], 3) for k in ("quadratic", "drift")} == cg.GATE_SIZE_6PT
    power = {c["median_se"]: c["power_quadratic"]
             for c in artifact("curvature_test_power.json")["cells"]
             if c["grid_kind"] == "densified" and c["n_points"] == 6}
    assert {k: round(v, 3) for k, v in power.items()} == pytest.approx(
        cg.GATE_POWER_GRID_6PT, abs=5e-3)
    cov = artifact("interval_coverage.json")
    inverse = cov["level_calibration"]["inverse_map_requested_to_nominal"]
    assert {float(k): v for k, v in inverse.items()} == INTERVAL_LEVEL_CALIBRATION
    at090 = cov["level_calibration"]["delivered_by_level"]["0.9"]
    assert cg.design.INTERVAL_COVERAGE_AT_090 == pytest.approx(
        {k: at090[k] for k in ("min", "max", "median")}, abs=5e-4)


def test_flat_fits_give_an_unbounded_prescription():
    # a floor that hardly falls: many draws of the slope are not negative, and a
    # target below the grid is then reached at no size
    rng = np.random.default_rng(0)
    grid = [100, 200, 400, 800, 1600, 3200]
    reps = {n: np.exp(rng.normal(-0.02 * np.log(n), 0.15, 20)) for n in grid}
    law = cg.fit_floor_law(_replicates=reps, n_grid=grid, metric="w2", n_rep=20, seed=0,
                           drift_boot=50)
    if np.isfinite(law.d_eff):
        iv = law.required_n_interval(float(min(law.floors)) * 0.5, level=0.90)
        assert iv["unbounded_fraction"] > 0.05 and iv["n_hi"] == float("inf")
        assert iv["n_lo"] <= iv["n_hi"]
