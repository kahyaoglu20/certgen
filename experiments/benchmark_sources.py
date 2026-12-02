"""Provenance of the benchmark tables and pools (Section 7.1).

For every candidate table of experiments/_benchmarks.py: the OpenML data id,
name and version, the MD5 checksum OpenML publishes for the file, the
licence and the shape of the table as downloaded (covertype comes from the
UCI copy distributed through scikit-learn), and the number of complete rows.
For every candidate cell: the shape of the encoded analysis pool and the
SHA-256 digest of the encoded pool (float64, little-endian, row-major), so
that a later download and encoding can be checked against the data analysed
here.

    python experiments/benchmark_sources.py

Reads the tables from OpenML through scikit-learn (cached). Writes
results/benchmark_sources.json (about a minute once the tables are cached).
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

import _artifacts as art
import _benchmarks as B


def digest(X: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(X, dtype="<f8").tobytes()).hexdigest()


def source_record(source: str, table) -> dict:
    rec = {"rows": int(table.n_rows), "complete_rows": int(len(table.complete)),
           "numeric_columns": len(table.num_cols),
           "categorical_columns": len(table.cat_cols),
           "categorical_levels": [int(x) for x in table.levels],
           "pool_rows": int(len(table.pool))}
    if source in B.OPENML:
        from sklearn.datasets import fetch_openml
        d = fetch_openml(**B.OPENML[source], as_frame=True, parser="auto").details
        rec.update({"repository": "OpenML", "data_id": int(d["id"]), "name": d["name"],
                    "version": int(d["version"]), "md5_checksum": d.get("md5_checksum"),
                    "licence": d.get("licence"),
                    "original_data_url": d.get("original_data_url")})
    else:
        rec.update({"repository": "UCI Machine Learning Repository, through "
                                  "sklearn.datasets.fetch_covtype"})
    return rec


def main():
    t0 = time.time()
    sources, cells = {}, []
    for s in B.TABLES:
        t = B.Table(s)
        sources[s] = source_record(s, t)
        for e in t.encodings:
            P = t.encode(e, t.pool)
            cells.append({"cell": f"{s}:{e}", "source": s, "encoding": e,
                          "rows": int(P.shape[0]), "columns": int(P.shape[1]),
                          "sha256": digest(P)})
            print(f"{s}:{e:<5} {P.shape[0]:>6} x {P.shape[1]:<4} {cells[-1]['sha256'][:16]}",
                  flush=True)
    art.save("benchmark_sources.json", {
        "_definition": ("source tables of the benchmark study, their complete rows and "
                        "pools, and digests of the encoded pools"),
        "pool_rows": B.POOL_ROWS, "pool_seed": B.POOL_SEED,
        "sources": sources, "cells": cells, "elapsed_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
