"""The paired design, the variance-based rule, leakage and encodings."""
import numpy as np
import pytest

import certgen as cg


def test_paired_pilot_and_the_variance_rule():
    X = cg.data.gaussian_copula(3000, 4, seed=1)
    t1 = cg.t1_sampler(X)
    p = cg.paired_pilot(X, t1, t1, n=150, n_rep=10, seed=0)
    assert p.mdd == pytest.approx(p.multiplier * p.sd_pair)
    assert cg.mdd_at(p, 600) == pytest.approx(p.mdd / 2)
    delta = cg.mdd_at(p, 600)
    assert cg.required_n_for_difference(p, delta) == pytest.approx(600)
    lo, hi = p.sd_pair_ci90()
    assert lo < p.sd_pair < hi
    with pytest.raises(ValueError):
        cg.required_n_for_difference(p, 0.0)


def test_independent_columns_sampler_keeps_the_marginals():
    X = np.column_stack([np.arange(500.0), np.arange(500.0) ** 2])
    Y = cg.t1_sampler(X)(400, np.random.default_rng(0))
    assert set(Y[:, 0]) <= set(X[:, 0]) and set(Y[:, 1]) <= set(X[:, 1])


def test_tail_diagnostic_flags_missing_fourth_moments():
    g = np.random.default_rng(2)
    heavy = cg.tail_diagnostic(g.standard_t(2, size=(4000, 3)))
    light = cg.tail_diagnostic(g.normal(size=(4000, 3)))
    assert not heavy["fourth_moments_plausible"]
    assert light["fourth_moments_plausible"]


def test_leakage_test_flags_copies_but_not_fresh_draws():
    g = np.random.default_rng(3)
    real = g.normal(size=(2000, 4))
    fresh = cg.leakage_test(real, g.normal(size=(500, 4)), seed=0, n_perm=199)
    copied = cg.leakage_test(real, real[g.choice(2000, 500, replace=False)], seed=0,
                             n_perm=199)
    assert not fresh.suspected and fresh.p_value > 0.05
    assert copied.suspected and copied.p_value <= 1 / 200 + 1e-12
    assert copied.dcr_frac_ratio > fresh.dcr_frac_ratio
    assert set(copied.to_dict()) >= {"p_value", "dcr_frac_ratio", "suspected"}


def test_normal_scores_keep_ties_and_order():
    X = np.array([[0.0], [0.0], [1.0], [2.0], [2.0], [5.0]])
    Z = cg.NormalScoreTransformer().fit_transform(X)[:, 0]
    assert Z[0] == Z[1] and Z[3] == Z[4]
    assert np.all(np.diff(Z[[0, 2, 3, 5]]) > 0)
    z = cg.NormalScoreTransformer().fit_transform(
        np.random.default_rng(0).exponential(size=(5000, 1)))[:, 0]
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05


def test_top_row_variance_share():
    x = np.zeros((10000, 2))
    x[:, 1] = np.random.default_rng(0).normal(size=10000)
    x[0, 0] = 100.0
    share = cg.top_row_variance_share(x)
    assert share[0] > 0.999 and share[1] < 0.05
