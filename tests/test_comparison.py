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


def test_tail_diagnostic_sets_the_indicators_of_rare_categories_apart():
    g = np.random.default_rng(4)
    rare = np.zeros(8000)
    rare[:3] = 1.0
    X = np.column_stack([g.normal(size=(8000, 3)), rare, g.integers(0, 2, 8000)])
    d = cg.tail_diagnostic(X)
    assert d["fourth_moments_plausible"] and d["rare_categories"] == 1
    assert (d["numeric_columns"], d["other_columns"]) == (3, 2)
    assert not cg.tail_diagnostic(X, numeric="all")["fourth_moments_plausible"]
    # a heavy numeric column is found beside indicators, by its index in X
    X[:, 1] = g.standard_t(1.2, size=8000)
    d = cg.tail_diagnostic(X, numeric=[1, 2])
    assert not d["fourth_moments_plausible"] and d["max_top_share_column"] == 1
    # integer codes are numbers unless the mask says otherwise
    codes = np.column_stack([g.normal(size=(8000, 2)), np.r_[np.zeros(7990), np.ones(8), 40, 40]])
    assert not cg.tail_diagnostic(codes)["fourth_moments_plausible"]
    assert cg.tail_diagnostic(codes, numeric=[True, True, False])["fourth_moments_plausible"]
    only = cg.tail_diagnostic(X[:, 3:])
    assert only["numeric_columns"] == 0 and only["fourth_moments_plausible"]


def test_holdout_test_ignores_concentration_and_finds_copies():
    g = np.random.default_rng(5)
    train, hold = g.normal(size=(1000, 5)), g.normal(size=(1000, 5))
    p = [cg.holdout_test(g.normal(size=(300, 5)), g.normal(size=(300, 5)),
                         0.6 * g.normal(size=(300, 5)), seed=s, n_perm=99).p_value
         for s in range(120)]
    assert np.mean(np.array(p) <= 0.05) < 0.12              # exact at 5%, 120 trials
    shrunk = 0.6 * g.normal(size=(600, 5))
    assert cg.leakage_test(train, shrunk, seed=0, n_perm=199).suspected
    mixed = np.vstack([g.normal(size=(450, 5)), train[g.choice(1000, 150)]])
    r = cg.holdout_test(train, hold, mixed, seed=0)
    assert r.p_value < 0.01 and 0.12 < r.copied_equivalent < 0.38
    assert r.expected == 0.5 and r.to_dict()["n_generated"] == 600


def test_holdout_test_shares_ties_and_checks_its_input():
    g = np.random.default_rng(6)
    bits = [g.integers(0, 2, (400, 3)).astype(float) for _ in range(3)]
    r = cg.holdout_test(*bits, seed=0, n_perm=199)          # every row ties with many
    assert abs(r.share - 0.5) < 0.05 and r.p_value > 0.01
    uneven = cg.holdout_test(g.normal(size=(300, 2)), g.normal(size=(100, 2)),
                             g.normal(size=(2000, 2)), n_perm=99)
    assert uneven.expected == 0.75
    with pytest.raises(ValueError):
        cg.holdout_test(bits[0][:10], bits[1], bits[2])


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


def test_real_rows_saving():
    """Release 5.2.0 (Theorem 2 (iii))."""
    assert cg.real_rows_saving(1.0, 1.0, 1) == 1.0
    assert cg.real_rows_saving(1.0, 1.0, 4) == pytest.approx(2 / 1.25)
    assert cg.real_rows_saving(1.0, 1.0, 1e9) == pytest.approx(2.0)
    assert cg.real_rows_saving(0.0, 2.0, 8) == pytest.approx(8.0)
    with pytest.raises(ValueError):
        cg.real_rows_saving(0.0, 0.0, 2)


def test_pilot_from_the_potentials():
    """Release 5.2.0: the spread from the potentials agrees with the spread over
    many replicates, from the same draws of the distances."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3))

    def shifted(n, g):
        return g.normal(size=(n, 3)) + np.array([1.0, 0.0, 0.0])

    def scaled(n, g):
        return 1.6 * g.normal(size=(n, 3))
    plain = cg.paired_pilot(X, shifted, scaled, n=120, n_rep=120, seed=1)
    pot = cg.paired_pilot(X, shifted, scaled, n=120, n_rep=120, seed=1, potentials=True)
    assert plain.sd_potentials is None
    assert np.allclose(plain.diffs, pot.diffs)
    assert pot.sd_pair == pot.sd_potentials
    assert 0.75 < pot.sd_pair / plain.sd_pair < 1.35
    assert pot.mdd == pytest.approx(pot.multiplier * pot.sd_potentials)
    assert pot.sd_pair_ci90() == plain.sd_pair_ci90()
    # ten replicates of the potentials are steadier than ten differences
    few = [cg.paired_pilot(X, shifted, scaled, n=120, n_rep=10, seed=s, potentials=True)
           for s in range(12)]
    assert np.std([p.sd_potentials for p in few]) < np.std([p.diffs.std(ddof=1) for p in few])


def test_paired_correction_se_is_the_delta_method():
    phi, se = np.array([2.0, 3.0, 1.5]), np.array([0.05, 0.02, 0.03])

    def c(p):
        return np.sqrt(p[0]) * (np.sqrt(p[1]) - np.sqrt(p[2]))
    h = 1e-6
    grad = np.array([(c(phi + h * e) - c(phi - h * e)) / (2 * h) for e in np.eye(3)])
    got = cg.paired_correction_se(phi[0], se[0], phi[1], se[1], phi[2], se[2])
    assert got == pytest.approx(np.sqrt(((grad * se) ** 2).sum()), rel=1e-6)
    # equal floors of the generators: the data's own floor drops out
    assert (cg.paired_correction_se(2.0, 9.0, 3.0, 0.1, 3.0, 0.1)
            == pytest.approx(cg.paired_correction_se(2.0, 0.0, 3.0, 0.1, 3.0, 0.1)))
    with pytest.raises(ValueError):
        cg.paired_correction_se(0.0, 0.1, 1.0, 0.1, 1.0, 0.1)


def test_required_runs_reaches_the_power_with_t_quantiles():
    from scipy.stats import t
    R = cg.required_runs(1.0, 1.0)
    assert R > cg.required_runs(1.0, 1.0, quantiles="normal")
    assert cg.required_runs(0.05, 1.0) > 3000
    # far above the noise two runs do, also where a noncentral t routine fails
    assert cg.required_runs(40.0, 1.0) == cg.required_runs(4000.0, 1.0) == 2
    g = np.random.default_rng(0)           # R paired differences with variance one

    def power(k):
        d = g.normal(1.0, 1.0, size=(20000, k))
        return (np.abs(d.mean(1) / d.std(1, ddof=1)) * np.sqrt(k) > t.ppf(0.975, k - 1)).mean()
    assert power(R) > 0.79 and power(R - 1) < 0.80
    with pytest.raises(ValueError):
        cg.required_runs(0.0, 1.0)


def test_runs_on_one_reference_cannot_average_the_reference_out():
    shared = dict(variance=0.5, reference_variance=0.1)
    assert cg.required_runs(1.5, **shared) >= cg.required_runs(1.5, 0.5)
    k = 2.8015852                               # z_{0.975} + z_{0.80}
    limit = k * np.sqrt(0.1)
    assert cg.required_runs(0.99 * limit, **shared) == float("inf")
    assert np.isfinite(cg.required_runs(1.05 * limit, quantiles="normal", **shared))


def test_a_study_is_sized_for_its_widest_comparison():
    X = cg.data.gaussian_copula(2000, 4, seed=1)
    t1 = cg.t1_sampler(X)
    near = cg.paired_pilot(X, t1, t1, n=100, n_rep=4, seed=0, potentials=True)
    far = cg.paired_pilot(X, t1, lambda n, r: 5 + t1(n, r), n=100, n_rep=4, seed=0,
                          potentials=True)
    assert far.sd_pair > near.sd_pair
    one = cg.required_n_for_study([near, far], 0.5, adjust=False)
    assert one == pytest.approx(cg.required_n_for_difference(far, 0.5))
    assert cg.required_n_for_study([near, far], 0.5) > one
    with pytest.raises(ValueError):
        cg.required_n_for_study([], 0.5)
