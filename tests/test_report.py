"""The evaluation report: permutation test, debiased scores and leakage."""
import numpy as np
import pytest

import certgen as cg


@pytest.fixture(scope="module")
def data():
    return cg.data.gaussian_copula(3000, 6, seed=2)


@pytest.fixture(scope="module")
def reports(data):
    X = data
    m = X.mean(0)
    fresh = cg.data.gaussian_copula(1200, 6, seed=99)
    contracted = m + 0.75 * (cg.data.gaussian_copula(1200, 6, seed=98) - m)
    kw = dict(n_per_side=300, n_perm=19, n_self=4, seed=0)
    return {"fresh": cg.evaluate(X, fresh, **kw),
            "contracted": cg.evaluate(X, contracted, **kw),
            "copy": cg.evaluate(X, X[:1200].copy(), **kw)}


def test_debias_variants():
    assert cg.debias(1.0, 0.25, 0.64, "geometric") == pytest.approx(1.0 - 0.4)
    assert cg.debias(1.0, 0.25, 0.64, "arithmetic") == pytest.approx(1.0 - 0.445)
    assert cg.debias(1.0, 0.25, 0.64, "none") == 1.0
    with pytest.raises(ValueError):
        cg.debias(1.0, 0.25, 0.64, "other")


def test_a_fresh_sample_is_not_distinguished(reports):
    r = reports["fresh"]
    assert r.test.p_hi > 0.05 and r.valid
    assert abs(r.debiased_d2) < 0.25 * r.floor2_real
    assert r.skill["T1_marginals"] > 0.6


def test_reference_generators_are_ordered(reports):
    b = reports["fresh"].baselines
    assert b["T0_mean"]["debiased_d2"] > b["T1_marginals"]["debiased_d2"] > 0
    assert b["T0_mean"]["floor2"] == 0.0


def test_a_contracted_generator_is_flagged_by_its_scale_ratio(reports):
    """On the scalar-affine family the relative floor and the scale ratio are
    both lam^2; the scale ratio flags the concentration, and the two agree, so
    no difference of complexity is flagged."""
    r = reports["contracted"]
    assert r.scale_ratio == pytest.approx(0.75 ** 2, abs=0.04)
    assert r.relative_floor == pytest.approx(0.75 ** 2, abs=0.1)
    assert any("more concentrated" in w for w in r.warnings)
    assert not any("over-corrects" in w for w in r.warnings)


def test_a_fresh_sample_has_unit_ratios(reports):
    r = reports["fresh"]
    assert r.scale_ratio == pytest.approx(1.0, abs=0.08)
    assert r.relative_floor == pytest.approx(1.0, abs=0.15)
    assert not any("more concentrated" in w or "over-corrects" in w for w in r.warnings)


def test_the_dispersion_ratio_of_release_4_is_deprecated(reports):
    r = reports["contracted"]
    with pytest.warns(DeprecationWarning, match="relative_floor"):
        old = r.dispersion_ratio
    assert old == pytest.approx(r.relative_floor ** 0.5)
    assert "dispersion_ratio" not in r.to_dict()
    assert {"relative_floor", "scale_ratio"} <= set(r.to_dict())


def test_floors_that_differ_beyond_scale_are_flagged():
    """Independent columns of a strongly correlated Gaussian law have the data's
    scale but a larger floor: the report flags the over-correction."""
    X = cg.data.correlated_gaussian(3000, 8, rho=0.9, seed=4)
    Y = cg.data.correlated_gaussian(1200, 8, rho=0.0, seed=5)
    r = cg.evaluate(X, Y, n_per_side=300, n_perm=9, n_self=4, seed=1, leakage=False)
    assert r.scale_ratio == pytest.approx(1.0, abs=0.1)
    assert r.relative_floor > cg.COMPLEXITY_FLAG * r.scale_ratio
    assert any("over-corrects" in w for w in r.warnings)


def test_total_variance_is_the_trace_of_the_covariance():
    A = cg.data.correlated_gaussian(500, 5, seed=3)
    assert cg.total_variance(A) == pytest.approx(float(np.trace(np.cov(A, rowvar=False))))


def test_the_profile_of_a_dilation_does_not_drift():
    """On the scalar-affine family the geometric correction is exact at every
    n: the corrected distance does not drift and the slope of D^2 on the
    correction is one."""
    X = cg.data.correlated_gaussian(4000, 6, rho=0.6, seed=6)

    def dilation(n, rng):
        return 0.7 * cg.data.correlated_gaussian(n, 6, rho=0.6,
                                                 seed=int(rng.integers(2 ** 31)))
    prof = cg.corrected_distance_profile(X, dilation, sizes=(100, 300, 900),
                                         replicates=12, seed=2)
    assert not prof.drifting
    assert prof.slope == pytest.approx(1.0, abs=0.2)
    assert prof.phi2_q[0] / prof.phi2_p[0] == pytest.approx(0.49, abs=0.08)
    assert "drift" in prof.summary() and prof.to_dict()["sizes"] == [100, 300, 900]


def test_the_profile_checks_its_sizes():
    X = cg.data.correlated_gaussian(400, 3, seed=7)
    with pytest.raises(ValueError, match="sizes"):
        cg.corrected_distance_profile(X, X[:300], sizes=(50, 250))
    with pytest.raises(ValueError, match="two distinct"):
        cg.corrected_distance_profile(X, X, sizes=(50, 50))


def test_the_default_profile_stays_within_a_quarter_of_the_pool():
    X = cg.data.correlated_gaussian(400, 3, seed=8)
    prof = cg.corrected_distance_profile(X, 0.9 * X[:300], replicates=2)
    assert prof.sizes == [25, 100]


def test_an_exact_copy_is_invalid(reports):
    r = reports["copy"]
    assert not r.valid
    assert r.test.p_lo <= 0.05 or (r.leakage is not None and r.leakage.suspected)


def test_a_leakage_flag_is_not_read_as_copying_by_itself():
    """An excess of near-duplicates is ambiguous (concentration produces one
    too); its absence argues against copying. On trained generators that never
    saw the reference, the rank test flags models whose near-duplicate ratio
    is below one (results/trained_generators.json)."""
    none = cg.leakage_reading(0.6, 1.0)
    assert "not in excess" in none and "not of copies" in none
    assert "concentration" not in none
    excess = cg.leakage_reading(3.5, 0.6)
    assert "3.5 times as frequent" in excess
    assert "concentration (scale ratio 0.60)" in excess
    assert "inspect the closest generated rows" in excess
    assert "concentration" not in cg.leakage_reading(3.5, 1.0)


def test_interval_is_ordered_and_brackets_the_estimate(reports):
    for r in reports.values():
        lo, hi = r.w2_interval
        assert 0.0 <= lo <= hi
        assert hi >= r.distance


def test_report_serialises(reports):
    d = reports["fresh"].to_dict()
    assert {"p_hi", "p_lo", "debiased_d2", "skill", "w2_interval", "valid"} <= set(d)
    assert "D^2" in reports["fresh"].summary()


def test_column_mismatch_raises(data):
    with pytest.raises(ValueError):
        cg.evaluate(data, data[:, :4])


def test_reference_and_fit_rows_must_be_disjoint(data):
    with pytest.raises(ValueError, match="disjoint"):
        cg.evaluate(data[:500], data[500:1000], n_per_side=300)


def test_generated_sample_must_cover_the_reference(data):
    with pytest.raises(ValueError, match="generated sample"):
        cg.evaluate(data, data[:100], n_per_side=300)
