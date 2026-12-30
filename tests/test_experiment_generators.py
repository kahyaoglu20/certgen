"""The mixed-type generators and the compiled solver of the experiments."""
import os
import sys

import numpy as np
import pytest

import certgen as cg

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import _fast_duals as F  # noqa: E402
import _generators as G  # noqa: E402
import _generators_mixed as M  # noqa: E402
import sampler_variance as SV  # noqa: E402


def test_multinomial_reverse_steps_recover_the_law():
    """With the exact posterior of the clean category in place of a network,
    the respaced reverse chain ends in the data law."""
    pi = [np.array([0.7, 0.2, 0.1]), np.array([0.05, 0.05, 0.1, 0.8])]
    levels = np.array([3, 4])
    off = M._offsets(levels)
    n, rng = 40000, np.random.default_rng(0)
    S = np.unique(np.round(np.linspace(0, 999, 100)).astype(int))
    ab = G._schedule()[S]
    prev = np.concatenate([[1.0], ab[:-1]])
    y = np.column_stack([rng.integers(0, L, n) for L in levels])
    for i in range(len(S) - 1, -1, -1):
        p0 = np.empty((n, off[-1]))
        for j, L in enumerate(levels):
            lik = np.full((n, L), (1 - ab[i]) / L)
            lik[np.arange(n), y[:, j]] += ab[i]
            q = pi[j] * lik
            p0[:, off[j]:off[j + 1]] = q / q.sum(1, keepdims=True)
        y = M.categorical_step(p0, y, ab[i] / prev[i], ab[i], prev[i], off, rng)
    for j, L in enumerate(levels):
        f = np.bincount(y[:, j], minlength=L) / n
        assert np.abs(f - pi[j]).max() < 4 * 0.5 / np.sqrt(n)


@pytest.mark.parametrize("kind", ["copula", "gmm"])
def test_mixed_generators_keep_the_marginals(kind):
    rng = np.random.default_rng(1)
    c = rng.choice(3, 3000, p=[0.6, 0.3, 0.1])
    X = np.column_stack([c + rng.normal(size=3000), rng.exponential(size=3000)])
    codes = np.column_stack([c, (rng.random(3000) < 0.2 + 0.2 * c).astype(int)])
    m = M.fit(kind, X, codes, [3, 2], 0)
    idx, y = M.sample(m, 3000, np.random.default_rng(2))
    assert idx.min() >= 0 and idx.max() < 3000 and y.min() == 0
    for j, L in enumerate((3, 2)):
        a = np.bincount(y[:, j], minlength=L) / 3000
        b = np.bincount(codes[:, j], minlength=L) / 3000
        assert np.abs(a - b).max() < 0.05
    # the dependence between a numeric and a categorical column survives
    g = np.sort(X, axis=0)[idx[:, 0], 0]
    assert g[y[:, 0] == 2].mean() - g[y[:, 0] == 0].mean() > 1.0


@pytest.mark.parametrize("law", ["continuous", "tied", "heavy", "same"])
def test_fast_duals_are_those_of_the_library(law):
    rng = np.random.default_rng(3)
    n = 150
    X = rng.normal(size=(n, 3))
    Y = {"continuous": 1.4 * rng.normal(size=(n, 3)) + 0.3,
         "tied": rng.integers(0, 3, (n, 3)).astype(float),
         "heavy": rng.standard_t(1.5, (n, 3)), "same": X[::-1].copy()}[law]
    if law == "tied":
        X = rng.integers(0, 3, (n, 3)).astype(float)
    r = cg.w2_duals(X, Y)
    d2, u, v = F.fast_duals(X, Y)
    scale = max(1.0, np.abs(r.u).max())
    assert d2 == pytest.approx(r.d2, rel=1e-12, abs=1e-12)
    assert F.fast_d2(X, Y) == pytest.approx(r.d2, rel=1e-12, abs=1e-12)
    assert np.abs(u - r.u).max() < 1e-9 * scale and np.abs(v - r.v).max() < 1e-9 * scale


def test_the_variance_of_the_diffusion_sampler():
    """For one Gaussian direction and the exact noise predictor: the variance of
    the forward step preserves a unit variance at any number of steps, that of the
    posterior loses spread, more with fewer steps and in narrower directions."""
    for steps in (100, 1000):
        assert SV.exact_ratio(1.0, "forward", steps) == pytest.approx(1.0, abs=2e-4)
    loss = {(s2, k): 1 - SV.exact_ratio(s2, "posterior", k) for s2 in (1.0, 0.2) for k in (100, 1000)}
    assert all(v > 0 for v in loss.values())
    assert loss[1.0, 100] > loss[1.0, 1000] and loss[0.2, 100] > loss[1.0, 100]


def test_the_sampler_of_the_studies_is_the_default():
    rng = np.random.default_rng(4)
    h, e = G.DDPM["hidden"], G.DDPM["embed"]
    m = {"kind": np.array("ddpm"), "sorted_cols": np.sort(rng.normal(size=(50, 2)), axis=0)}
    for name, (a, b) in {"temb": (e, h), "inp": (2, h), "l1": (h, h), "l2": (h, h),
                         "out": (h, 2)}.items():
        m[f"{name}_W"], m[f"{name}_b"] = 0.05 * rng.normal(size=(a, b)), np.zeros(b)
    draw = [G._sample_ddpm(m, 20, np.random.default_rng(5), *x)
            for x in ((), ("posterior", 100), ("forward", 100))]
    assert np.array_equal(draw[0], draw[1]) and not np.array_equal(draw[0], draw[2])
    with pytest.raises(ValueError, match="variance"):
        G._sample_ddpm(m, 5, np.random.default_rng(5), "other")
