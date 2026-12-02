"""Null moments from disjoint blocks and the scalar-affine identity."""
import numpy as np
import pytest

import certgen as cg
from certgen.moments import same_law_blocks


def test_blocks_are_disjoint_within_a_round():
    X = np.arange(1000, dtype=float).reshape(-1, 1)
    vals, rid = same_law_blocks(X, n=100, rounds=3, seed=0)
    assert len(vals) == 3 * 5 and set(rid) == {0, 1, 2}
    assert np.all(vals > 0)


def test_spreads_need_four_times_n_rows():
    X = np.random.default_rng(0).normal(size=(700, 3))
    m = cg.null_moments(X, 200, n_draws=8, seed=0)
    assert not m.spreads_available and np.isnan(m.sd_d2)
    assert m.warnings
    m2 = cg.null_moments(X, 80, n_draws=16, seed=0)
    assert m2.spreads_available and m2.sd_d2 > 0


def test_scalar_affine_identity_is_exact():
    g = np.random.default_rng(1)
    X, Y = g.normal(size=(150, 4)), g.normal(size=(150, 4)) * 1.3 + 0.2
    c = g.normal(size=4)
    st = cg.affine_statistics(X, Y, c)
    for lam, v in ((0.6, np.array([0.3, -0.1, 0.0, 0.2])), (1.0, np.ones(4) * 0.5),
                   (1.7, np.zeros(4))):
        TY = c + v + lam * (Y - c)
        assert cg.affine_d2(st, v, lam)[0] == pytest.approx(cg.w2_squared(X, TY), rel=1e-10)


def test_affine_identity_keeps_the_assignment():
    from certgen.discrepancy import w2_assignment
    g = np.random.default_rng(2)
    X, Y = g.normal(size=(120, 3)), g.normal(size=(120, 3))
    _, cols = w2_assignment(X, Y)
    _, cols2 = w2_assignment(X, 0.5 + 0.4 * (Y - 1.0))
    assert np.array_equal(cols, cols2)


def test_affine_identity_needs_a_positive_factor():
    st = cg.affine_statistics(np.zeros((3, 2)), np.ones((3, 2)), np.zeros(2))
    with pytest.raises(ValueError):
        cg.affine_d2(st, np.zeros(2), 0.0)


def test_population_distance_and_optimal_dilation():
    assert cg.affine_w2sq(np.array([3.0, 4.0]), 0.5, 8.0) == pytest.approx(25 + 0.25 * 8)
    assert cg.dilation_optimum(0.4, 2.0) == pytest.approx(0.9)


def test_measurement_bracket_is_ordered_and_clipped():
    lo, hi = cg.measurement_bracket(4.0, 0.25, 0.25)
    assert (lo, hi) == pytest.approx((1.0, 2.0))
    assert cg.measurement_bracket(0.1, 1.0, 1.0)[0] == 0.0


def test_translation_prediction_adds_the_cross_term():
    X = np.random.default_rng(3).normal(size=(4000, 3))
    m = cg.null_moments(X, 200, n_draws=16, seed=0)
    v = np.array([0.5, 0.0, 0.0])
    p = m.predict(v)
    assert p["mean_d2"] == pytest.approx(m.phi2 + 0.25)
    assert p["var_d2"] == pytest.approx(m.sd_d2 ** 2 + 8 * float(v @ m.sigma @ v) / 200)
    assert np.isnan(m.predict(v, lam=0.8)["var_d2"])
    assert m.predict(lam=0.8)["bias"] == pytest.approx(0.8 * m.phi2)
