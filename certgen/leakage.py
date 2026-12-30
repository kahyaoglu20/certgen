"""Leakage test: is a generated sample closer to real rows than fresh data is?

The design is the three-sample design of Meehan, Chaudhuri and Dasgupta
(AISTATS 2020). The real rows that the generator could have copied are split
into a reference half A and a held-out half B. For every generated row and
every row of B the distance to its closest record in A (DCR) is computed. If
the generator draws fresh samples from the data law, independently of A,
then given A the generated DCRs and the held-out DCRs are independent draws
from one distribution, so the pooled DCRs are exchangeable and the rank-sum
statistic of the generated DCRs has a known permutation distribution. The
one-sided p-value (small when generated rows are closer) is computed from
random label permutations and is exact, with ties (common on discrete data,
where real rows coincide) handled by mid-ranks.

Excess closeness is a consequence of copying, but also of concentration: a
generator more concentrated than the data (a contraction m + lam (Y - m),
lam < 1) is closer to every reference row, also within the cells of a
partition, so no distance-based test separates the two by significance. They
separate by effect size: copying creates near-duplicates. The report gives
the near-duplicate ratio (the share of generated rows closer to A than the 1%
quantile of the held-out DCRs, over 1%) and the verbatim overlap, which
certgen.evaluate reads together with the generator's scale ratio.
`LeakageReport.reading` states what these numbers establish: a flag alone
never means copying, and only verbatim copies in a table whose held-out real
rows hardly repeat are taken for proof of it.

`holdout_test` removes the confound where as many real rows that the generator
never saw are at hand. It counts the generated rows whose nearest real row is a
training row. A generator that learned nothing from its particular training rows
is as close to one set as to the other whatever its law, concentrated or not, so
the labels of the real rows can be permuted and the test is exact.

Two limits apply to any test of this kind: a copier that perturbs every
copied record by a large enough amount escapes it, and when the sample
covers a finite support densely, copying cannot be distinguished from fresh
sampling by any test (formal/CertgenFormal/Probability.lean,
no_detector_separates).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

__all__ = ["HoldoutReport", "LeakageReport", "holdout_test", "leakage_check",
           "leakage_test", "DCR_QUANTILE", "MIN_NULL_N", "READINGS", "VERBATIM_SHARE"]

DCR_QUANTILE = 0.01      # near-duplicate = below this quantile of the held-out DCR
MIN_NULL_N = 32          # below this the held-out half is too small to compare
VERBATIM_SHARE = 0.01    # share of verbatim rows that separates copies from repeats

READINGS = {
    "not tested": "the copying test was not run",
    "no sign": "neither a flag of the rank test nor verbatim copies",
    "close, not copied": "flagged, but near-duplicates are not in excess, which copying "
                         "would produce",
    "undecided": "flagged with an excess of near-duplicates, which copying produces and "
                 "concentration can produce too; inspect the closest rows",
    "verbatim copies": "generated rows repeat reference rows, which held-out real rows "
                       "hardly do",
}


@dataclass
class LeakageReport:
    """Result of `leakage_test`.

    `p_value` is the exact one-sided permutation p-value of the rank-sum of
    the generated DCRs; `suspected` is p_value <= alpha: the generated rows are
    closer to the reference than held-out rows are, which copying and
    concentration both produce. `reading` says what the report establishes.
    """
    suspected: bool
    p_value: float = float("nan")
    alpha: float = 0.05
    n_perm: int = 0
    p_value_global: float = float("nan")
    p_value_cells: float = float("nan")
    n_cells: int = 0
    median_dcr_gen: float = float("nan")
    median_dcr_null: float = float("nan")
    dcr_median_ratio: float = float("nan")
    frac_close_gen: float = float("nan")
    frac_close_null: float = float("nan")
    dcr_frac_ratio: float = float("nan")
    overlap_gen: float = float("nan")
    overlap_null: float = float("nan")
    overlap_ratio: float = float("nan")
    n_reference: int = 0
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def reading(self) -> str:
        """What the report establishes: one of the keys of READINGS.

        Verbatim copies are proof only where real rows do not repeat by
        themselves, so they count when at least VERBATIM_SHARE of the generated
        rows occur in the reference while at most that share of the held-out rows
        does, and at least ten times as often. Otherwise a flag is `undecided`
        when near-duplicates are in excess, and `close, not copied` when they are
        not.
        """
        if self.n_reference == 0:
            return "not tested"
        og, on = self.overlap_gen, self.overlap_null
        if (np.isfinite(og) and np.isfinite(on) and on <= VERBATIM_SHARE
                and og >= max(VERBATIM_SHARE, 10.0 * on)):
            return "verbatim copies"
        if not self.suspected:
            return "no sign"
        return "undecided" if self.dcr_frac_ratio > 1.0 else "close, not copied"

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("reading", "suspected", "p_value", "alpha", "n_perm", "p_value_global",
                 "p_value_cells", "n_cells", "median_dcr_gen",
                 "median_dcr_null", "dcr_median_ratio", "frac_close_gen",
                 "frac_close_null", "dcr_frac_ratio", "overlap_gen",
                 "overlap_null", "overlap_ratio", "n_reference", "reasons",
                 "warnings")}

    def summary(self) -> str:
        L = [f"leakage test: p = {self.p_value:.4f} (alpha {self.alpha:g}), "
             f"suspected = {self.suspected}  (reference n={self.n_reference}, "
             f"{self.n_perm} permutations)",
             f"  median DCR  gen={self.median_dcr_gen:.6g}  "
             f"held-out={self.median_dcr_null:.6g}  ratio={self.dcr_median_ratio:.3f}",
             f"  frac close  gen={self.frac_close_gen:.3%}  "
             f"held-out={self.frac_close_null:.3%}",
             f"  verbatim    gen={self.overlap_gen:.3%}  "
             f"held-out={self.overlap_null:.3%}",
             f"  reading     {self.reading}: {READINGS[self.reading]}"]
        L += [f"  [!] {r}" for r in self.reasons]
        L += [f"  [?] {w}" for w in self.warnings]
        return "\n".join(L)


def _row_overlap(A: np.ndarray, B: np.ndarray) -> float:
    """Fraction of rows of B that appear verbatim in A."""
    try:
        va = np.ascontiguousarray(A).view([("", A.dtype)] * A.shape[1]).ravel()
        vb = np.ascontiguousarray(B).view([("", B.dtype)] * B.shape[1]).ravel()
        return float(np.isin(vb, va).mean())
    except Exception:
        return float("nan")


def _rank_sum_pvalue(gen: np.ndarray, null: np.ndarray, n_perm: int,
                     rng: np.random.Generator) -> float:
    """Exact one-sided permutation p-value for 'gen is stochastically
    smaller than null', from the rank sum of gen in the pooled sample."""
    pooled = np.concatenate([gen, null])
    ranks = rankdata(pooled)                    # mid-ranks for ties
    m = len(gen)
    obs = ranks[:m].sum()
    cnt = 0
    for _ in range(n_perm):
        cnt += int(rng.permutation(ranks)[:m].sum() <= obs)
    return float((1 + cnt) / (n_perm + 1))


def _kmeans(A: np.ndarray, k: int, rng: np.random.Generator, iters: int = 25):
    """Centroids of k-means (Lloyd's algorithm) on the reference rows."""
    k = int(min(k, len(A)))
    C = A[rng.choice(len(A), k, replace=False)].copy()
    for _ in range(iters):
        lab = cKDTree(C).query(A, k=1)[1]
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = A[m].mean(0)
    return C


def _stratified_pvalue(dg, dn, cg_, cn, n_perm, rng, min_count=2) -> tuple:
    """Exact one-sided permutation p-value of a stratified rank-sum statistic.

    In every cell holding at least `min_count` generated and held-out rows
    the rank sum of the generated DCRs among the cell's pooled DCRs is
    standardised under within-cell permutation (mid-ranks, tie-corrected
    variance); the statistic is the sum of the standardised cell statistics
    weighted by the held-out mass of the cell. Labels are permuted within
    cells, so the test is exact under exchangeability given the reference,
    as in the cell-wise design of Meehan et al. (2020).
    """
    cells = []
    for c in np.unique(np.concatenate([cg_, cn])):
        g, h = dg[cg_ == c], dn[cn == c]
        if len(g) >= min_count and len(h) >= min_count:
            r = rankdata(np.concatenate([g, h]))
            m, N = len(g), len(g) + len(h)
            mu = m * (N + 1) / 2.0
            var = m * (N - m) / (N * (N - 1)) * float(((r - r.mean()) ** 2).sum())
            if var > 0:
                cells.append((r, m, mu, np.sqrt(var), len(h)))
    if not cells:
        return float("nan"), 0
    w = np.array([c[4] for c in cells], float)
    w = w / w.sum()

    def stat(perm):
        tot = 0.0
        for (r, m, mu, sd, _), wi in zip(cells, w):
            rr = r if perm is None else perm.permutation(r)
            tot += wi * (rr[:m].sum() - mu) / sd
        return tot
    obs = stat(None)
    cnt = sum(int(stat(rng) <= obs) for _ in range(n_perm))
    return float((1 + cnt) / (n_perm + 1)), len(cells)


def leakage_test(X_reference_pool: np.ndarray, X_gen: np.ndarray, seed: int = 0,
                 n_reference: Optional[int] = None, n_perm: int = 999,
                 alpha: float = 0.05, cells: Optional[int] = None) -> LeakageReport:
    """Exact rank test of whether generated rows are closer to real rows than
    held-out real rows are.

    X_reference_pool holds the real rows that could have been copied (the
    training rows, or the evaluation rows when the question is whether they
    leaked into training). It is split into a reference half A and a
    held-out half B; the generated DCRs to A are compared with B's DCRs.

    With `cells`, the comparison is also made within the cells of a k-means
    partition of A (the stratified test decides): a generator that is merely
    more concentrated than the data is closer to the reference globally, and
    stratification removes the part of that effect due to where its rows
    lie.
    """
    X = np.asarray(X_reference_pool, float)
    G = np.asarray(X_gen, float)
    rng = np.random.default_rng(seed)
    n_r = len(X)
    if n_r < 2 * MIN_NULL_N or len(G) < 1:
        return LeakageReport(False, n_reference=0, warnings=[
            f"real sample has {n_r} rows; at least {2 * MIN_NULL_N} are needed "
            "for a held-out comparison. Leakage was NOT tested."])
    perm = rng.permutation(n_r)
    half = n_r // 2
    if n_reference is not None:
        half = int(min(max(n_reference, MIN_NULL_N), n_r - MIN_NULL_N))
    A, B = X[perm[:half]], X[perm[half:]]
    tree = cKDTree(A)
    dg = tree.query(G, k=1)[0]
    dn = tree.query(B, k=1)[0]
    p_glob = _rank_sum_pvalue(dg, dn, n_perm, rng)
    p_cell, k_used = float("nan"), 0
    if cells:
        cent = _kmeans(A, int(cells), rng)
        ctree = cKDTree(cent)
        p_cell, k_used = _stratified_pvalue(dg, dn, ctree.query(G, k=1)[1],
                                            ctree.query(B, k=1)[1], n_perm, rng)
    p = p_cell if (cells and np.isfinite(p_cell)) else p_glob
    med_g, med_n = float(np.median(dg)), float(np.median(dn))
    thr = float(np.quantile(dn, DCR_QUANTILE))
    fg, fn = float((dg <= thr).mean()), float((dn <= thr).mean())
    og, on = _row_overlap(A, G), _row_overlap(A, B)
    warn: List[str] = []
    reasons: List[str] = []
    if p <= alpha:
        reasons.append(f"generated rows are closer to the reference than held-out "
                       f"real rows are (rank test p = {p:.4f}; near-duplicate ratio "
                       f"{(fg / fn if fn > 0 else float('inf')):.1f}, verbatim "
                       f"overlap {og:.1%}).")
    if len(B) < 128:
        warn.append(f"held-out half has only {len(B)} rows; power is low.")
    if np.isfinite(on) and on > 0.5:
        warn.append(f"{on:.0%} of held-out real rows already appear verbatim in "
                    "the reference: the support is finite and densely sampled, "
                    "so copying cannot be distinguished from fresh sampling by "
                    "this or any other test. Use a training split disjoint from "
                    "the evaluation data.")
    return LeakageReport(
        suspected=bool(p <= alpha), p_value=p, alpha=float(alpha), n_perm=int(n_perm),
        p_value_global=p_glob, p_value_cells=p_cell, n_cells=int(k_used),
        median_dcr_gen=med_g, median_dcr_null=med_n,
        dcr_median_ratio=med_g / med_n if med_n > 0 else float("nan"),
        frac_close_gen=fg, frac_close_null=fn,
        dcr_frac_ratio=fg / fn if fn > 0 else float("nan"),
        overlap_gen=og, overlap_null=on,
        overlap_ratio=og / on if (np.isfinite(on) and on > 0) else float("nan"),
        n_reference=int(len(A)), reasons=reasons, warnings=warn)


@dataclass
class HoldoutReport:
    """Result of `holdout_test`.

    `share` is the share of generated rows whose nearest real row is a training
    row, `expected` its mean when the generator learned nothing from the
    particular rows, and `p_value` the exact one-sided permutation p-value.
    `copied_equivalent` is the share of exact copies that would give this value
    if the other rows were independent of the training rows.
    """
    share: float
    expected: float
    p_value: float
    copied_equivalent: float
    n_train: int
    n_holdout: int
    n_generated: int
    n_perm: int

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def holdout_test(X_train: np.ndarray, X_holdout: np.ndarray, X_gen: np.ndarray,
                 seed: int = 0, n_perm: int = 999) -> HoldoutReport:
    """Exact test of whether generated rows lie closer to the training rows than
    to real rows that the generator never saw.

    The statistic is the share of generated rows whose nearest row in the union
    of both real sets is a training row; a row at the same distance from several
    counts in equal parts. Under the hypothesis that, given the generated rows,
    the training and the held-out rows are exchangeable, every relabelling of the
    real rows is equally likely, which gives the p-value. The hypothesis says that
    the generator does not depend on which rows it was trained on. It holds for
    every law of the generated rows, so that concentration, which `leakage_test`
    flags as well, does not matter here. Any fitted generator depends on its rows
    a little, and with enough generated rows the test sees it: read
    `copied_equivalent` with the p-value.

    Both real sets must come from one law, and no row of X_holdout may have been
    used in training.
    """
    A, H, G = (np.asarray(v, float) for v in (X_train, X_holdout, X_gen))
    if min(len(A), len(H)) < MIN_NULL_N or len(G) < 1:
        raise ValueError(f"need at least {MIN_NULL_N} training and held-out rows, "
                         f"and a generated row (got {len(A)}, {len(H)}, {len(G)})")
    tree = cKDTree(np.vstack([A, H]))
    d = tree.query(G, k=1)[0]
    weight = np.zeros(len(A) + len(H))
    for near in tree.query_ball_point(G, d * (1.0 + 1e-9) + 1e-12):
        weight[near] += 1.0 / len(near)
    rng = np.random.default_rng(seed)
    n, m = len(A), len(G)
    obs = weight[:n].sum()
    null = np.array([rng.permutation(weight)[:n].sum() for _ in range(n_perm)])
    share, expected = float(obs / m), float(n / len(weight))
    return HoldoutReport(
        share=share, expected=expected,
        p_value=float((1 + (null >= obs - 1e-9 * m).sum()) / (n_perm + 1)),
        copied_equivalent=float(max((share - expected) / (1.0 - expected), 0.0)),
        n_train=n, n_holdout=len(H), n_generated=m, n_perm=int(n_perm))


def leakage_check(X_real: np.ndarray, X_gen: np.ndarray, seed: int = 0,
                  n_reference: Optional[int] = None) -> LeakageReport:
    """Alias of `leakage_test` with its defaults (kept from 3.x)."""
    return leakage_test(X_real, X_gen, seed=seed, n_reference=n_reference)
