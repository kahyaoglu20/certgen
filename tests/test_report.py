"""The evaluation report: permutation test, debiased scores and leakage."""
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


def test_a_contracted_generator_is_flagged_by_its_dispersion(reports):
    r = reports["contracted"]
    assert r.dispersion_ratio == pytest.approx(0.75, abs=0.08)
    assert any("dispersion" in w or "under-dispersed" in w for w in r.warnings)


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
    assert "concentration (dispersion ratio 0.60)" in excess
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
