"""Exact assignment and the library's dual potentials, compiled (numba).

`fast_duals(X, Y)` returns the squared distance and the potentials (u, v) of
`certgen.w2_duals`, for the studies that need thousands of solves at n = 4000.
It is a faster route to the same numbers, not an approximation:

1. an optimal assignment and one pair of optimal potentials by the algorithm
   of Jonker and Volgenant (1987): column reduction, reduction transfer, two
   passes of augmenting row reduction, then shortest augmenting paths;
2. the potentials of the library. `certgen.w2_duals` returns the greatest
   optimal v with v <= 0 (the shortest-path distances of its difference
   constraints), shifted so that u and v have equal means. That element does
   not depend on which optimal assignment is used, because every optimal
   assignment has the same set of optimal potentials. With the reduced costs
   of step 1, which are non-negative, one dense Dijkstra pass finds it, in
   place of the library's Bellman-Ford sweeps.

Without numba the library's function is used. tests/test_experiment_solver.py
compares the two on continuous, tied and heavy-tailed samples.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None


def _define():
    @njit(cache=True, nogil=True)
    def lapjv(C):
        n = C.shape[0]
        x = np.full(n, -1, np.int64)
        y = np.full(n, -1, np.int64)
        v = np.empty(n)
        arg = np.zeros(n, np.int64)
        for j in range(n):
            v[j] = C[0, j]
        for i in range(1, n):
            row = C[i]
            for j in range(n):
                if row[j] < v[j]:
                    v[j] = row[j]
                    arg[j] = i
        matches = np.zeros(n, np.int64)
        for j in range(n - 1, -1, -1):
            i = arg[j]
            matches[i] += 1
            if matches[i] == 1:
                x[i] = j
                y[j] = i
        free = np.empty(n, np.int64)
        nf = 0
        for i in range(n):
            if matches[i] == 0:
                free[nf] = i
                nf += 1
            elif matches[i] == 1:
                j1 = x[i]
                m = np.inf
                row = C[i]
                for j in range(n):
                    if j != j1:
                        h = row[j] - v[j]
                        if h < m:
                            m = h
                if m < np.inf:
                    v[j1] -= m
        for _ in range(2):
            k, prev = 0, nf
            nf = 0
            budget = 20 * n                      # guards against tied costs
            while k < prev:
                i = free[k]
                k += 1
                row = C[i]
                u1, u2, j1, j2 = np.inf, np.inf, -1, -1
                for j in range(n):
                    h = row[j] - v[j]
                    if h < u2:
                        if h >= u1:
                            u2, j2 = h, j
                        else:
                            u2, j2 = u1, j1
                            u1, j1 = h, j
                i0 = y[j1]
                lowered = u1 < u2 and v[j1] - (u2 - u1) < v[j1]
                if lowered:
                    v[j1] -= u2 - u1
                elif i0 >= 0 and j2 >= 0:
                    j1 = j2
                    i0 = y[j1]
                x[i] = j1
                y[j1] = i
                if i0 >= 0:
                    x[i0] = -1
                    budget -= 1
                    if lowered and budget > 0:
                        k -= 1
                        free[k] = i0
                    else:
                        free[nf] = i0
                        nf += 1
        d = np.empty(n)
        pred = np.empty(n, np.int64)
        cols = np.empty(n, np.int64)
        for f in range(nf):
            i1 = free[f]
            row = C[i1]
            for j in range(n):
                d[j] = row[j] - v[j]
                pred[j] = i1
                cols[j] = j
            low = up = last = 0
            end = -1
            m = 0.0
            while end < 0:
                if low == up:
                    last = low
                    m = d[cols[up]]
                    up += 1
                    for k in range(up, n):
                        j = cols[k]
                        h = d[j]
                        if h <= m:
                            if h < m:
                                up = low
                                m = h
                            cols[k] = cols[up]
                            cols[up] = j
                            up += 1
                    for k in range(low, up):
                        if y[cols[k]] < 0:
                            end = cols[k]
                            break
                if end < 0:
                    j1 = cols[low]
                    low += 1
                    i = y[j1]
                    row = C[i]
                    h0 = row[j1] - v[j1] - m
                    for k in range(up, n):
                        j = cols[k]
                        h = row[j] - v[j] - h0
                        if h < d[j]:
                            pred[j] = i
                            d[j] = h
                            if h <= m:
                                if y[j] < 0:
                                    end = j
                                    break
                                cols[k] = cols[up]
                                cols[up] = j
                                up += 1
            for k in range(last):
                j = cols[k]
                v[j] += d[j] - m
            i = -1
            while i != i1:
                i = pred[end]
                y[end] = i
                j1 = end
                end = x[i]
                x[i] = j1
        return x, y, v

    @njit(cache=True, nogil=True)
    def greatest(C, x, y, p):
        """Greatest w <= 0 with w_j - w_k <= C[y_k, j] - C[y_k, k]: distances
        from a source joined to every column by an edge of length zero. With
        potential p the edge k -> j has the non-negative length
        C[y_k, j] - C[y_k, k] - p_j + p_k, and the source edge to j the length
        max(p) - p_j."""
        n = C.shape[0]
        top = p.max()
        d = np.empty(n)
        done = np.zeros(n, np.bool_)
        for j in range(n):
            d[j] = top - p[j]
        for _ in range(n):
            k, m = -1, np.inf
            for j in range(n):
                if not done[j] and d[j] < m:
                    m, k = d[j], j
            done[k] = True
            row = C[y[k]]
            base = m - row[k] + p[k]
            for j in range(n):
                if not done[j]:
                    h = base + row[j] - p[j]
                    if h < d[j]:
                        d[j] = h if h > m else m
        for j in range(n):
            d[j] += p[j] - top
        return d

    return lapjv, greatest


if njit is not None:
    _LAPJV, _GREATEST = _define()


def fast_assignment(C: np.ndarray):
    """(row -> column, optimal v) of the assignment problem with costs C."""
    x, _, v = _LAPJV(np.ascontiguousarray(C, float))
    return x, v


def fast_d2(X: np.ndarray, Y: np.ndarray) -> float:
    """`certgen.w2_squared` for samples of one size."""
    if njit is None:
        import certgen as cg
        return cg.w2_squared(X, Y)
    C = cdist(X, Y, "sqeuclidean")
    x, _, _ = _LAPJV(C)
    return float(C[np.arange(len(C)), x].mean())


def fast_duals(X: np.ndarray, Y: np.ndarray):
    """(d2, u, v) of `certgen.w2_duals`."""
    if njit is None:
        import certgen as cg
        r = cg.w2_duals(X, Y)
        return r.d2, r.u, r.v
    C = cdist(X, Y, "sqeuclidean")
    n = len(C)
    x, y, p = _LAPJV(C)
    v = _GREATEST(C, x, y, p)
    m = C[np.arange(n), x]
    u = m - v[x]
    shift = 0.5 * (u.mean() - v.mean())
    return float(m.mean()), u - shift, v + shift
