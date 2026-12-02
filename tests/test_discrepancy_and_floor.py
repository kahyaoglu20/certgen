"""Two-sample discrepancies, dual potentials and the resolution floor."""
import itertools

import numpy as np
import pytest

import certgen as cg

RNG = np.random.default_rng(0)
A, B = RNG.normal(size=(300, 5)), RNG.normal(size=(300, 5))
C = RNG.normal(size=(300, 5)) + 2.0


@pytest.mark.parametrize("metric", ["w2", "w2sq", "energy", "mmd", "sliced_w2", "sinkhorn"])
def test_same_law_closer_than_shifted(metric):
    f = cg.get_discrepancy(metric)
    assert f(A, B, seed=1) < f(A, C, seed=1)


def test_w2_self_distance_is_zero():
    assert cg.w2_exact(A, A.copy()) < 1e-9
    assert cg.w2_squared(A, A[::-1].copy()) < 1e-12


def test_w2_squared_is_the_minimum_over_permutations():
    X, Y = RNG.normal(size=(6, 3)), RNG.normal(size=(6, 3))
    brute = min(np.mean(((X - Y[list(p)]) ** 2).sum(1))
                for p in itertools.permutations(range(6)))
    assert cg.w2_squared(X, Y) == pytest.approx(brute, rel=1e-12)
    assert cg.w2_exact(X, Y) == pytest.approx(np.sqrt(brute), rel=1e-12)


def test_unknown_metric_raises():
    with pytest.raises(KeyError):
        cg.get_discrepancy("nope")


def test_w2_warns_when_inputs_are_subsampled():
    X = RNG.normal(size=(60, 2))
    with pytest.warns(RuntimeWarning):
        cg.w2_exact(X, X[::-1], max_n=40)


def test_dual_potentials_are_feasible_and_tight():
    X, Y = RNG.normal(size=(200, 4)), RNG.normal(size=(200, 4)) + 0.3
    r = cg.w2_duals(X, Y)
    Cm = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    assert r.converged
    assert r.d2 == pytest.approx(cg.w2_squared(X, Y), rel=1e-12)
    assert r.u.mean() + r.v.mean() == pytest.approx(r.d2, abs=1e-12)
    assert (Cm - r.u[:, None] - r.v[None, :]).min() > -1e-9
    assert np.abs(r.u + r.v[r.cols] - Cm[np.arange(200), r.cols]).max() < 1e-9


def test_dual_potentials_converge_on_tied_data():
    """Integer-valued columns have many optimal assignments; the relaxations
    must stop at the rounding level instead of running to the cap."""
    g = np.random.default_rng(3)
    X = g.integers(0, 4, size=(600, 5)).astype(float)
    Y = g.integers(0, 4, size=(600, 5)).astype(float)
    r = cg.w2_duals(X, Y)
    assert r.converged and r.iterations < 4 * 600
    assert r.max_violation < 1e-9


def test_clt_variance_of_a_translation():
    """For Q = P(. - v) the limit variance is 8 v' Sigma v / n."""
    g = np.random.default_rng(5)
    v = np.array([0.8, 0.0, 0.0])
    vals = [cg.clt_variance(g.normal(size=(400, 3)), g.normal(size=(400, 3)) + v)
            for _ in range(8)]
    assert np.median(vals) == pytest.approx(8 * 0.64 / 400, rel=0.35)


def test_unbiased_entries_are_not_clipped():
    vals = [cg.get_discrepancy("energy_u")(RNG.normal(size=(80, 3)), RNG.normal(size=(80, 3)))
            for _ in range(20)]
    assert min(vals) < 0 < max(vals)
    assert cg.get_discrepancy("energy")(A, B) >= 0


def test_sinkhorn_divergence_vanishes_on_identical_samples():
    far = cg.sinkhorn_divergence(A, C)
    # zero up to the convergence tolerance of the scaling iterations
    assert abs(cg.sinkhorn_divergence(A, A.copy())) < 1e-5 * far
    assert far > cg.sinkhorn_divergence(A, B) > 0


def test_floor_is_positive_and_decreases_with_n():
    X = cg.data.gaussian_copula(2400, 8, seed=1)
    small = cg.resolution_floor(X, 300, "w2", n_rep=12)
    large = cg.resolution_floor(X, 900, "w2", n_rep=8)
    assert small.median > 0
    assert large.median < small.median


def test_floor_is_computed_at_the_size_it_records():
    """Release 3.3's registry subsampled every split above 4000 rows per side
    to 4000 (with only a warning), so a floor recorded at n = 8000 was the
    floor at 4000. The registry's w2 is now exact at the full size."""
    import warnings
    assert cg.get_discrepancy("w2") is cg.w2_distance
    X = np.random.default_rng(9).normal(size=(8200, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fl = cg.resolution_floor(X, 4100, n_rep=1, seed=0)
    idx = np.random.default_rng(0).permutation(8200)[:8200]
    assert fl.values[0] == pytest.approx(
        np.sqrt(cg.w2_squared(X[idx[:4100]], X[idx[4100:]])), rel=1e-12)


def test_floor_needs_disjoint_splits():
    X = cg.data.gaussian_copula(100, 3, seed=1)
    with pytest.raises(ValueError):
        cg.resolution_floor(X, 60)


def test_floor_warns_that_large_splits_are_conditional_on_the_pool():
    X = cg.data.gaussian_copula(1000, 3, seed=1)
    assert any("conditional" in w for w in cg.resolution_floor(X, 400, n_rep=4).warnings)
    assert not cg.resolution_floor(X, 100, n_rep=4).warnings


def test_monte_carlo_p_values_are_never_zero():
    fl = cg.resolution_floor(cg.data.gaussian_copula(800, 4, seed=3), 200, "w2", n_rep=20)
    assert fl.p_value(1e9) == pytest.approx(1.0 / (fl.n_rep + 1))
    assert fl.p_value_low(-1.0) == pytest.approx(1.0 / (fl.n_rep + 1))
    assert 0.0 < fl.p_value(fl.median) <= 1.0


def test_unbiased_statistics_have_no_floor_law():
    X = cg.data.gaussian_copula(800, 4, seed=2)
    with pytest.raises(ValueError):
        cg.fit_floor_law(X, metric="mmd", n_rep=4)
