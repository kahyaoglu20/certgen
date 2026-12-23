"""The permutation test, the minimum detectable shift and equivalence."""
import numpy as np
import pytest
from scipy.stats import norm

import certgen as cg


def test_permutation_test_detects_a_shift():
    g = np.random.default_rng(0)
    X, Y = g.normal(size=(150, 3)), g.normal(size=(150, 3)) + 0.6
    r = cg.permutation_test(X, Y, n_perm=49, seed=1)
    assert r.p_hi == pytest.approx(1 / 50) and r.p_lo > 0.5


def test_an_exact_copy_sits_in_the_lower_tail():
    X = np.random.default_rng(1).normal(size=(100, 3))
    r = cg.permutation_test(X, X.copy(), n_perm=19, seed=0)
    assert r.observed == pytest.approx(0.0, abs=1e-12)
    assert r.p_lo == pytest.approx(1 / 20)


def test_p_values_never_fall_below_one_over_b_plus_one():
    g = np.random.default_rng(2)
    r = cg.permutation_test(g.normal(size=(60, 2)), g.normal(size=(60, 2)) + 5, n_perm=19)
    assert r.p_hi >= 1 / 20 and r.p_lo >= 1 / 20


def test_permutation_test_holds_its_level():
    rej = 0
    for t in range(200):
        g = np.random.default_rng([7, t])
        r = cg.permutation_test(g.normal(size=(30, 2)), g.normal(size=(30, 2)),
                                n_perm=19, seed=t)
        rej += r.p_hi <= 0.05
    # level 0.05; binomial 99.9% upper limit for 200 trials is about 0.105
    assert rej / 200 <= 0.105


def test_same_law_test_fits_the_standardiser_off_the_reference():
    g = np.random.default_rng(3)
    real = g.normal(size=(800, 3)) * [1, 5, 10]
    gen = g.normal(size=(800, 3)) * [1, 5, 10]
    r = cg.same_law_test(real, gen, n=200, n_perm=19, seed=0)
    assert r.n == 200 and 0 < r.p_hi <= 1


def _moments(n=200, N=4000, d=3, seed=4):
    X = np.random.default_rng(seed).normal(size=(N, d))
    return cg.null_moments(X, n, n_draws=16, seed=0)


def test_minimum_detectable_shift_solves_its_equation():
    m = _moments()
    d = cg.minimum_detectable_shift(m)
    ka, kb = norm.ppf(0.95), norm.ppf(0.80)
    lhs = d ** 2
    rhs = ka * m.sd_d2 + kb * np.sqrt(m.sd_d2 ** 2 + 8 * d ** 2 * m.lam_max / m.n)
    assert lhs == pytest.approx(rhs, rel=1e-9)
    assert cg.minimum_detectable_shift(m, method="cantelli") > d


def test_minimum_detectable_shift_needs_the_unconditional_spread():
    with pytest.raises(ValueError):
        cg.minimum_detectable_shift(_moments(n=300, N=1000))


def test_establishable_margins_are_dual_to_detection():
    m = _moments()
    free = cg.minimum_establishable_margin(m, mode="free")
    deb = cg.minimum_establishable_margin(m, mode="debiased")
    assert free > np.sqrt(m.phi2) > deb > 0


def test_equivalence_decision_rule_and_upper_bound():
    r = cg.equivalence_test(0.5, 1.0, 0.2)
    assert r["p_value"] == pytest.approx(norm.cdf((0.5 - 1.0) / 0.2))
    assert r["equivalent"]
    assert not cg.equivalence_test(0.95, 1.0, 0.2)["equivalent"]
    assert cg.equivalence_test(0.95, 1.0, 0.2, correction=0.5)["equivalent"]
    ub = cg.plugin_upper_bound(0.5, 0.2)
    assert ub == pytest.approx(np.sqrt(0.5 + norm.ppf(0.95) * 0.2))
    with pytest.raises(ValueError):
        cg.equivalence_test(0.5, 1.0, 0.0)


# ---- release 5.1.0 ---------------------------------------------------------

def test_pooled_sinkhorn_eps_ignores_the_labels():
    from scipy.spatial.distance import pdist
    g = np.random.default_rng(3)
    X, Y = g.normal(size=(40, 3)), g.normal(size=(40, 3)) + 0.5
    Z = np.vstack([X, Y])
    eps = cg.pooled_sinkhorn_eps(X, Y)
    assert eps == pytest.approx(0.05 * np.mean(pdist(Z, "sqeuclidean")), rel=1e-12)
    for s in range(5):
        p = np.random.default_rng(s).permutation(len(Z))
        assert cg.pooled_sinkhorn_eps(Z[p[:40]], Z[p[40:]]) == pytest.approx(eps, rel=1e-12)


def test_permutation_test_holds_the_pooled_sinkhorn_eps_fixed():
    g = np.random.default_rng(4)
    X, Y = g.normal(size=(30, 2)), g.normal(size=(30, 2))
    r = cg.permutation_test(X, Y, n_perm=4, statistic="sinkhorn", seed=0)
    eps = cg.pooled_sinkhorn_eps(X, Y)
    assert r.observed == pytest.approx(cg.sinkhorn_divergence(X, Y, eps=eps), rel=1e-9)


def test_margin_mode_plugin_is_the_former_free_mode():
    X = np.random.default_rng(5).normal(size=(2000, 3))
    m = cg.null_moments(X, 100, n_draws=10, seed=0)
    assert cg.minimum_establishable_margin(m, mode="plugin") == \
        cg.minimum_establishable_margin(m, mode="free")


def test_correction_se_is_added_in_quadrature():
    a = cg.equivalence_test(1.0, 1.2, 0.3, correction=0.1)
    b = cg.equivalence_test(1.0, 1.2, 0.3, correction=0.1, correction_se=0.4)
    assert b["sd"] == pytest.approx(0.5) and a["sd"] == pytest.approx(0.3)
    assert cg.correction_se_geometric(1.0, 0.2, 4.0, 0.0) == pytest.approx(0.2)


def test_bounded_equivalence_rule_matches_its_p_value():
    for d2 in np.linspace(0.0, 2.0, 41):
        r = cg.bounded_equivalence_test(d2, n=400, delta0=1.2, diameter=1.5)
        assert r["equivalent"] == (r["p_value"] <= 0.05 + 1e-12)
    assert cg.bounded_margin(400, 1.5) == pytest.approx(1.5 ** 2 * np.sqrt(np.log(20) / 400))


def test_bounded_upper_bound_covers_at_every_n():
    # uniform law on the unit square against its translate by v: W2 = |v|,
    # both on a set of diameter |(1, 1) + v|; the bound must cover always
    g = np.random.default_rng(6)
    v = np.array([0.3, 0.0])
    R = float(np.linalg.norm(np.array([1.0, 1.0]) + v))
    for n in (5, 20, 60):
        cover = [np.linalg.norm(v) <= cg.bounded_upper_bound(
                 cg.w2_squared(g.random((n, 2)), g.random((n, 2)) + v), n, R)
                 for _ in range(200)]
        assert np.mean(cover) >= 0.95


def test_cantelli_upper_bound():
    """Release 5.2.0 (Theorem 1 (ii)): the formula, its order against the other
    bounds, and Cantelli's inequality on a skewed statistic."""
    assert cg.cantelli_upper_bound(1.0, 0.04, 0.05) == pytest.approx(
        np.sqrt(1.0 + np.sqrt(19) * 0.2))
    assert cg.cantelli_upper_bound(1.0, 0.0) == 1.0
    assert cg.cantelli_upper_bound(1.0, 0.04) > cg.plugin_upper_bound(1.0, 0.2)
    rng = np.random.default_rng(5)
    x = -rng.exponential(size=200000) + 5.0              # long lower tail
    miss = np.mean(x + np.sqrt(19.0 * 1.0) < 4.0)
    assert miss <= 0.05
    with pytest.raises(ValueError):
        cg.cantelli_upper_bound(1.0, -1.0)
