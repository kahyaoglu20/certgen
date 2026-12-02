"""The public tabular benchmarks of Section 7: candidates, encodings, analysis
pools and screening statistics.

Protocol of the benchmark study, fixed before any benchmark computation of
release 4.0 and applied identically to every candidate:

1. Candidates. Twelve tables: adult, bank-marketing, census-income,
   covertype, electricity, eeg-eye-state, higgs, MagicTelescope, MiniBooNE,
   letter, pendigits and shuttle (the nine tables analysed in release 3.3 and
   the three it set aside).
2. Rows. A row enters if it is complete in every encoding of its table. The
   analysis pool of a table is a uniform random subset of POOL_ROWS = 16000
   complete rows (seed 0), or all of them when there are fewer. Every
   analysis of a table uses this pool; out-of-sample validation uses only
   rows outside it, transformed with the transforms fitted on the pool.
3. Encodings. E1: the numeric columns, standardised. E1r: the numeric
   columns, each replaced by its normal score (certgen.NormalScoreTransformer).
   E2: E1 with the categorical columns added as integer codes in sorted order,
   all standardised. E2oh: E1 with every categorical column added as one-hot
   indicators scaled by 1/sqrt(2), so that two different categories are at
   squared distance 1. E2 and E2oh exist for tables with categorical columns.
   Every transform is fitted on the pool.
4. Floor laws: certgen.fit_floor_law on the default grid N/64, ..., N/2 with
   n_rep = 20 and drift_boot = 2000.
5. Screening statistics, reported for every cell: (a) the largest share of a
   column's variance carried by its 0.1% most extreme rows, the cell being
   tail-dominated above 1/2; (b) the tie fraction; (c) whether the floor
   decreases over the grid; (d) whether the 90% interval of d_eff contains 4.
6. Admissibility: a decreasing floor and a specification-test p-value of at
   least 0.05. The specification test is chosen on simulated profiles before
   the benchmark profiles are examined (experiments/curvature_test_power.py).
7. Summaries are taken over the cells that are admissible and not
   tail-dominated; the other cells are reported. Specification p-values are
   reported with the Holm adjustment over all candidate cells.

Tables are read from OpenML (covertype through scikit-learn) and cached by
scikit-learn; the encoded pools are cached in experiments/_cache, which is
derived data and not part of the repository.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(ROOT, "experiments", "_cache")

POOL_ROWS = 16000
POOL_SEED = 0

TABLES = ("adult", "bank-marketing", "census-income", "covertype", "electricity",
          "eeg-eye-state", "higgs", "MagicTelescope", "MiniBooNE", "letter",
          "pendigits", "shuttle")
ENCODINGS = ("E1", "E1r", "E2", "E2oh")

# OpenML identification of every source table except covertype
OPENML = {
    "adult": {"name": "adult", "version": 2},
    "census-income": {"name": "census-income", "version": 1},
    "bank-marketing": {"name": "bank-marketing", "version": 1},
    "higgs": {"data_id": 23512},
    "MagicTelescope": {"name": "MagicTelescope", "version": 1},
    "pendigits": {"data_id": 32},
    "letter": {"name": "letter", "version": 1},
    "shuttle": {"name": "shuttle", "version": 1},
    "electricity": {"data_id": 151},
    "eeg-eye-state": {"name": "eeg-eye-state", "version": 1},
    "MiniBooNE": {"data_id": 41150},
}

# release 3.3 cells and screened-out candidates, kept for the record
CELLS_33 = ("adult:E1", "adult:E2", "covertype:E1", "census-income:E1",
            "bank-marketing:E1", "bank-marketing:E2", "higgs:E1",
            "MagicTelescope:E1", "pendigits:E1", "letter:E1", "shuttle:E1")
EXCLUDED_33 = ("electricity:E1", "eeg-eye-state:E1", "MiniBooNE:E1")


def _openml(source: str) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml
    return fetch_openml(**OPENML[source], as_frame=True, parser="auto").data


def _covertype() -> pd.DataFrame:
    from sklearn.datasets import fetch_covtype
    return pd.DataFrame(np.asarray(fetch_covtype(download_if_missing=True).data))


LOADERS = {source: (lambda s=source: _openml(s)) for source in OPENML}
LOADERS["covertype"] = _covertype


def numeric_mask(df: pd.DataFrame) -> pd.Series:
    out = []
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(s):
            out.append(False)
        else:
            out.append(pd.api.types.is_numeric_dtype(s))
    return pd.Series(out, index=df.columns)


class Table:
    """One source table with its complete rows, pool and encodings."""

    def __init__(self, source: str, frame: pd.DataFrame = None):
        self.source = source
        df = LOADERS[source]() if frame is None else frame
        df = df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame(np.asarray(df))
        mask = numeric_mask(df)
        self.num_cols = [c for c in df.columns if mask[c]]
        self.cat_cols = [c for c in df.columns if not mask[c]]
        num = df[self.num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ok = np.isfinite(num).all(axis=1)
        self.codes, self.levels = [], []
        for c in self.cat_cols:
            codes, uniq = pd.factorize(df[c], sort=True)
            self.codes.append(codes.astype(float))
            self.levels.append(len(uniq))
            ok &= codes >= 0
        self.num = num
        self.complete = np.flatnonzero(ok)
        g = np.random.default_rng(POOL_SEED)
        k = min(POOL_ROWS, len(self.complete))
        self.pool = np.sort(g.choice(self.complete, k, replace=False))
        inside = np.zeros(len(df), bool)
        inside[self.pool] = True
        self.outside = self.complete[~inside[self.complete]]
        self.n_rows = len(df)

    @property
    def encodings(self):
        return ENCODINGS if self.cat_cols else ("E1", "E1r")

    def _parts(self, rows):
        num = self.num[rows]
        cats = (np.column_stack([c[rows] for c in self.codes])
                if self.cat_cols else np.empty((len(rows), 0)))
        return num, cats

    def encode(self, enc: str, rows: np.ndarray) -> np.ndarray:
        """Rows `rows` of the table in encoding `enc`, with every transform
        fitted on the pool."""
        import certgen as cg
        num_p, cat_p = self._parts(self.pool)
        num, cat = self._parts(rows)
        if enc == "E1":
            return cg.Standardizer().fit(num_p).transform(num)
        if enc == "E1r":
            return cg.NormalScoreTransformer().fit(num_p).transform(num)
        if enc == "E2":
            both_p, both = np.column_stack([num_p, cat_p]), np.column_stack([num, cat])
            return cg.Standardizer().fit(both_p).transform(both)
        if enc == "E2oh":
            parts = [cg.Standardizer().fit(num_p).transform(num)]
            for j, L in enumerate(self.levels):
                oh = np.zeros((len(rows), L))
                oh[np.arange(len(rows)), cat[:, j].astype(int)] = 1.0 / np.sqrt(2.0)
                parts.append(oh)
            return np.column_stack(parts)
        raise ValueError(enc)


def cells():
    """(tag, source, encoding) of every candidate cell, in a fixed order."""
    out = []
    for s in TABLES:
        encs = ENCODINGS if _has_categorical(s) else ("E1", "E1r")
        out += [(f"{s}:{e}", s, e) for e in encs]
    return out


_CATEGORICAL = {"adult", "bank-marketing", "census-income", "electricity"}


def _has_categorical(source: str) -> bool:
    return source in _CATEGORICAL


def _path(tag: str, part: str) -> str:
    safe = tag.replace(":", "_")
    return os.path.join(CACHE, f"{safe}.{part}.npy")


def prepare_cache(sources=TABLES, outside_for=("E1", "E1r"), verbose=True):
    """Write every candidate pool (and, for the encodings in `outside_for`,
    the rows outside the pool) to experiments/_cache. Returns
    {tag: metadata} with row counts and digests."""
    os.makedirs(CACHE, exist_ok=True)
    meta = {}
    for s in sources:
        t = Table(s)
        for e in t.encodings:
            tag = f"{s}:{e}"
            P = t.encode(e, t.pool)
            np.save(_path(tag, "pool"), P)
            rec = {"source": s, "encoding": e, "rows_table": int(t.n_rows),
                   "rows_complete": int(len(t.complete)), "pool_rows": int(len(P)),
                   "columns": int(P.shape[1]),
                   "pool_sha256": hashlib.sha256(np.ascontiguousarray(P, "<f8").tobytes()).hexdigest()}
            if e in outside_for and len(t.outside):
                O = t.encode(e, t.outside)
                np.save(_path(tag, "outside"), O)
                rec["outside_rows"] = int(len(O))
            meta[tag] = rec
            if verbose:
                print(f"  cached {tag:<22} pool {P.shape}  outside "
                      f"{rec.get('outside_rows', 0)}", flush=True)
    return meta


def pool(tag: str) -> np.ndarray:
    """The encoded analysis pool of a cell (from the cache)."""
    p = _path(tag, "pool")
    if not os.path.exists(p):
        prepare_cache(sources=(tag.split(":")[0],), verbose=False)
    return np.load(p)


def outside_rows(tag: str) -> int:
    """Number of cached rows outside the pool: 0 when the pool is the whole
    table, for which prepare_cache writes no outside file. Only the encodings
    in prepare_cache's `outside_for` have their outside rows cached."""
    if not os.path.exists(_path(tag, "pool")):
        prepare_cache(sources=(tag.split(":")[0],), verbose=False)
    p = _path(tag, "outside")
    return int(np.load(p, mmap_mode="r").shape[0]) if os.path.exists(p) else 0


def outside(tag: str) -> np.ndarray:
    """The encoded rows outside the pool (from the cache)."""
    p = _path(tag, "outside")
    if not os.path.exists(p):
        prepare_cache(sources=(tag.split(":")[0],), verbose=False)
    return np.load(p)


def column_blocks(tag: str):
    """Column groups that form one variable of the cell: single columns, except
    in E2oh, where the indicators of one categorical variable form a block.
    Cached as experiments/_cache/<tag>.blocks.json."""
    import json
    src, enc = tag.split(":")
    path = os.path.join(CACHE, f"{tag.replace(':', '_')}.blocks.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return [list(b) for b in json.load(fh)]
    p = pool(tag).shape[1]
    if enc != "E2oh":
        blocks = [[j] for j in range(p)]
    else:
        t = Table(src)
        k = len(t.num_cols)
        blocks = [[j] for j in range(k)]
        for L in t.levels:
            blocks.append(list(range(k, k + L)))
            k += L
        assert k == p, (tag, k, p)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(blocks, fh)
    return blocks


def t1_blocks(X_source: np.ndarray, n: int, rng: np.random.Generator, blocks) -> np.ndarray:
    """The independent-variables reference T1: every variable (column block)
    resampled independently from the source rows."""
    out = np.empty((n, X_source.shape[1]))
    for b in blocks:
        idx = rng.integers(0, len(X_source), n)
        out[:, b] = X_source[idx][:, b]
    return out


def law_from_record(rec: dict, n_rep: int, seed: int = 0, drift_boot: int = 2000,
                    spec_test: str = "quadratic"):
    """The FloorLaw of a stored benchmark profile, rebuilt by
    certgen.floor_law_from_profile with the settings of the study."""
    from certgen.design import floor_law_from_profile
    se = rec.get("floor_se_log")
    return floor_law_from_profile(
        rec["n_grid"], rec["floors"], rec["floor_stds"],
        se_log=None if se is None else np.asarray(se, float),
        n_rep=n_rep, metric="w2", seed=seed, drift_boot=drift_boot,
        spec_test=spec_test)
