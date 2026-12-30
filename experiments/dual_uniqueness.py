"""The per-study standard error where optimal potentials are not unique (Section 5.2).

On finitely many points the optimal potentials of the population problem need not be
unique, and the limit of a paired difference is then a difference of two maxima of
Gaussian linear forms (Lemma 1 (iii)). The empirical potentials converge to those that
attain the maxima, so the mean of n times the squared standard error tends to the
mean of sigma^2_AB over the maximisers, which by the Gaussian Poincare inequality is at
least the variance of the limit: the standard error errs on the safe side. This
experiment measures by how much, and what is left of the level of the test, on laws with
finite support:

  lattice           four columns of five levels, translated by A and contracted by B: every
                    atom is matched with one atom, the potentials are far from unique;
  two components    two groups of five atoms at distance 4, with the masses 1/2 and 1/2,
                    moved inside their groups by A and by B in opposite directions;
  three components  three groups with the masses 0.2, 0.3 and 0.5, moved in the same way;
  four bits         four fair bits, translated by A and contracted by B;
  generic masses    a control with unique potentials: four atoms whose masses differ between
                    the data law and each generator, chosen so that the optimal plan of each
                    pair has the seven positive cells of a full basis, none below 0.10.

For n in {250, 1000} and 2000 trials: the standard deviation of the paired difference,
the root mean square of the standard errors from the potentials in use and from those at
the other end of the optimal set of the sample, the rejection rate at the nominal 5% of
the test centred at the mean over the trials, the skewness and the kurtosis, and the
median over the trials of the ratio of the two standard errors.

    python experiments/dual_uniqueness.py [--workers K]

Writes results/dual_uniqueness.json (about 1 processor hour).
"""
from __future__ import annotations

import argparse
import time

import _artifacts as art
import _fast_duals as F
import numpy as np
from _parallel import run_tasks

NS, TRIALS, CHUNK, Z = (250, 1000), 2000, 50, 1.959963984540054
LAWS = ("lattice", "two components", "three components", "four bits", "generic masses")
UNIQUE = ("generic masses",)
ATOMS = np.array([[0.0, 0.0], [1.0, 0.3], [0.4, 1.7], [1.9, 1.2]])
MOVED = {"P": (0.0, 0.0), "A": (0.25, 0.1), "B": (-0.2, 0.15)}
MASSES = {"P": (0.33, 0.36, 0.19, 0.12), "A": (0.19, 0.12, 0.47, 0.22),
          "B": (0.13, 0.14, 0.51, 0.22)}


def draw(law, who, n, rng):
    """n rows of the data law ("P") or of a generator ("A", "B")."""
    if law == "generic masses":
        return ATOMS[rng.choice(len(ATOMS), n, p=MASSES[who])] + np.array(MOVED[who])
    if law == "lattice":
        X = (rng.integers(0, 5, (n, 4)) - 2.0) / np.sqrt(2.0)
        return X + 0.25 if who == "A" else 0.75 * X if who == "B" else X
    if law == "four bits":
        X = 2.0 * rng.integers(0, 2, (n, 4)) - 1.0
        return X + 0.2 if who == "A" else 0.8 * X if who == "B" else X
    p = (0.5, 0.5) if law == "two components" else (0.2, 0.3, 0.5)
    X = np.column_stack([4.0 * rng.choice(len(p), n, p=p), 0.5 * rng.integers(-2, 3, n)])
    X[:, 1] += {"P": 0.0, "A": 0.5, "B": -0.5}[who]
    return X


def smallest_cell(who):
    """(positive cells, smallest of them) of the optimal plan between the control's data
    law and a generator; 2 * 4 - 1 = 7 positive cells make the potentials unique."""
    from scipy.optimize import linprog
    k = len(ATOMS)
    C = ((ATOMS[:, None] - ATOMS[None] - np.array(MOVED[who])) ** 2).sum(-1)
    E = np.vstack([np.kron(np.eye(k), np.ones(k)), np.kron(np.ones(k), np.eye(k))])
    x = linprog(C.ravel(), A_eq=E[:-1], b_eq=(MASSES["P"] + MASSES[who])[:-1],
                method="highs-ds").x
    return int((x > 1e-9).sum()), float(x[x > 1e-9].min())


def block(task):
    law, n, c0 = task
    out = []
    for t in range(c0, c0 + CHUNK):
        rng = np.random.default_rng([2140, LAWS.index(law), n, t])
        X, A, Bg = (draw(law, w, n, rng) for w in "PAB")
        da, ua, va = F.fast_duals(X, A)
        db, ub, vb = F.fast_duals(X, Bg)
        _, va2, ua2 = F.fast_duals(A, X)
        _, vb2, ub2 = F.fast_duals(Bg, X)
        se = [np.sqrt(((p - q).var(ddof=1) + r.var(ddof=1) + s.var(ddof=1)) / n)
              for p, q, r, s in ((ua, ub, va, vb), (ua2, ub2, va2, vb2))]
        out.append([da - db, *map(float, se)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    control = [smallest_cell(w) for w in "AB"]
    assert all(c[0] == 2 * len(ATOMS) - 1 for c in control)
    tasks = [(w, n, c) for n in reversed(NS) for w in LAWS for c in range(0, TRIALS, CHUNK)]
    res = run_tasks(block, tasks, workers=a.workers, label="trials", progress_every=100)
    rows = []
    for w in LAWS:
        for n in NS:
            x = np.array([v for t, r in zip(tasks, res) if t[:2] == (w, n) for v in r])
            e, s1, s2 = x[:, 0] - x[:, 0].mean(), x[:, 1], x[:, 2]
            sd = float(e.std(ddof=1))
            rows.append({
                "law": w, "n": n, "unique_potentials": w in UNIQUE, "sd": sd,
                "se_over_sd": float(np.sqrt((s1 ** 2).mean()) / sd),
                "se_other_end_over_sd": float(np.sqrt((s2 ** 2).mean()) / sd),
                "level": float((np.abs(e) > Z * s1).mean()),
                "level_other_end": float((np.abs(e) > Z * s2).mean()),
                "normal_quantile_level": float((np.abs(e) > Z * sd).mean()),
                "median_ratio_of_ends": float(np.median(np.maximum(s1 / s2, s2 / s1))),
                "skewness": float((e ** 3).mean() / e.std() ** 3),
                "kurtosis": float((e ** 4).mean() / e.var() ** 2)})
            print("  {law:<17} n={n:<5} se/sd {se_over_sd:.3f} other {se_other_end_over_sd:.3f}  level "
                  "{level:.4f}  with the true sd {normal_quantile_level:.4f}  ends "
                  "{median_ratio_of_ends:.3f}  skew {skewness:+.2f} kurt {kurtosis:.2f}"
                  .format(**rows[-1]), flush=True)
    art.save("dual_uniqueness.json", {
        "_definition": ("standard error and level of the paired test on laws with finite support "
                        "whose optimal potentials are not unique, and on a control"),
        "trials": TRIALS, "control_smallest_cell": min(c[1] for c in control), "rows": rows, "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
