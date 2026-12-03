"""Worked examples on synthetic Gaussian copulas (Sections 2 and 4.5, Appendix B.9).

floor_law            floor law of a six-dimensional copula (N = 4000, seed 6,
                     n_rep = 20): C, d_eff and its interval, R^2 and both
                     specification p-values (Section 2, Appendix B.9);
sliced_exponent      the effective exponent of sliced W2 on the same data
                     (Section 2);
unbiased_statistics  fraction of the null replicates of the energy distance
                     and of the MMD that are zero after clipping, on a
                     standardised eight-dimensional copula (N = 4000,
                     n in {125, 500, 2000}, 100 replicates; Section 4.5);
sliced_same_law      ratio of sliced W2 to exact W2 between two independent
                     samples of 1000 standard normal points in dimension 64:
                     both estimate zero, and the comparison that decides
                     between the statistics is one of power
                     (experiments/statistic_comparison.py).

    python experiments/copula_examples.py

Writes results/copula_examples.json (about 5 minutes).
"""
from __future__ import annotations

import time
import warnings

import numpy as np

import _artifacts as art
import certgen as cg
from certgen.data import gaussian_copula
from certgen.discrepancy import sliced_w2, w2_exact

warnings.filterwarnings("ignore")


def floor_law_example():
    X = gaussian_copula(4000, d=6, rho=0.8, seed=6)
    law = cg.fit_floor_law(X, n_rep=20, seed=0)
    lo, hi = law.d_eff_ci()
    sliced = cg.fit_floor_law(X, metric="sliced_w2", n_rep=20, seed=0)
    return ({"law": {"C": float(law.C), "d_eff": float(law.d_eff),
                     "d_eff_ci90": [lo, hi], "r2": float(law.r2),
                     "drift_p": float(law.drift_p_value),
                     "quad_p": float(law.quad_p_value),
                     "admissible": bool(law.single_exponent_ok)}},
            {"d_eff_sliced": float(sliced.d_eff), "r2_sliced": float(sliced.r2),
             "d_eff_exact": float(law.d_eff)})


def unbiased_statistics():
    X = cg.Standardizer().fit_transform(gaussian_copula(4000, d=8, rho=0.8, seed=8))
    out = {}
    for metric in ("energy", "mmd"):
        out[metric] = {}
        for n in (125, 500, 2000):
            fr = cg.resolution_floor(X, n, metric=metric, n_rep=100, seed=0)
            out[metric][str(n)] = {
                "fraction_zero": float(np.mean(fr.values <= 0.0)),
                "median": fr.median}
    fr_all = [v["fraction_zero"] for m in out.values() for v in m.values()]
    out["range_energy"] = [min(v["fraction_zero"] for v in out["energy"].values()),
                           max(v["fraction_zero"] for v in out["energy"].values())]
    out["range_mmd"] = [min(v["fraction_zero"] for v in out["mmd"].values()),
                        max(v["fraction_zero"] for v in out["mmd"].values())]
    out["range_all"] = [min(fr_all), max(fr_all)]
    return out


def sliced_same_law():
    ratios = []
    for s in range(5):
        g = np.random.default_rng(640 + s)
        X, Y = g.normal(size=(1000, 64)), g.normal(size=(1000, 64))
        ratios.append(sliced_w2(X, Y, seed=s) / w2_exact(X, Y, seed=s))
    return {"d": 64, "n": 1000, "seeds": 5,
            "ratio_mean": float(np.mean(ratios)),
            "smaller_by": float(1.0 - np.mean(ratios))}


def main():
    t0 = time.time()
    out = {"_definition": ("worked examples on synthetic Gaussian copulas "
                           "quoted in Sections 2 and 4.5 and Appendix B.9")}
    print("floor law and sliced exponent")
    out["floor_law"], out["sliced_exponent"] = floor_law_example()
    print("unbiased statistics")
    out["unbiased_statistics"] = unbiased_statistics()
    print("sliced W2 on the same law")
    out["sliced_same_law"] = sliced_same_law()
    out["elapsed_s"] = round(time.time() - t0, 1)
    art.save("copula_examples.json", out, indent=2)


if __name__ == "__main__":
    main()
