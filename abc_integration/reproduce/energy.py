"""Exact Energy Score decomposition of probability mixtures (frozen S4 Phase 1 definition).

For candidates m with empirical path sets X_m (rows = paths, columns = representation coordinates) and an
observed vector y:

    a_m  = E||X_m - y||                      (observed term)
    D_mn = E||X_m - X_n'||  over all ordered pairs, diagonal zero distances included
    ES(w) = a'w - 0.5 w'Dw   for mixture weights w on the simplex.

Representations: five-day daily-return vector (S4_5) and the thirty-day cumulative grid, i.e. cumulative
log returns at days 5, 10, ..., 30 (S4_30). The frozen research values used ``math.fsum`` over SciPy ``cdist``
row sums; this NumPy implementation uses the same summation order per row and may differ only by
floating-point roundoff. Cost is O(N^2) per pair (10,000 paths: 1e8 distances per pair).
"""
import math

import numpy as np

BLOCK = 100


def five_day_vector(daily):
    x = np.asarray(daily, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 5:
        raise ValueError('Five-day representation needs [N,5] daily returns')
    return np.ascontiguousarray(x)


def cumulative_grid(daily):
    x = np.asarray(daily, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 30:
        raise ValueError('Thirty-day representation needs [N,30] daily returns')
    return np.ascontiguousarray(np.cumsum(x, axis=1)[:, 4::5])


def observed_term(paths, y):
    norms = np.linalg.norm(np.asarray(paths, dtype=np.float64) - np.asarray(y, dtype=np.float64), axis=1)
    return math.fsum(norms) / len(norms)


def pair_mean(first, second, block=BLOCK):
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    sums = []
    for s in range(0, len(first), block):
        diff = first[s:s + block, None, :] - second[None, :, :]
        sums.append(np.sqrt((diff * diff).sum(axis=2)).sum(axis=1))
    return math.fsum(np.concatenate(sums)) / (len(first) * len(second))


def components(candidate_paths, y):
    """(a [3], D [3,3]) for one matched group; candidate_paths ordered (A, B, C)."""
    if len(candidate_paths) != 3:
        raise ValueError('Three candidates (A, B, C) are required')
    a = np.array([observed_term(x, y) for x in candidate_paths])
    D = np.empty((3, 3))
    for j in range(3):
        D[j, j] = pair_mean(candidate_paths[j], candidate_paths[j])
        for k in range(j + 1, 3):
            D[j, k] = D[k, j] = pair_mean(candidate_paths[j], candidate_paths[k])
    return a, D


def mixture_energy(a, D, w):
    w = np.asarray(w, dtype=np.float64)
    return float(a @ w - 0.5 * w @ D @ w)


def window_average(component_list):
    """Average (a, D) over the 20 history forecasts with correctly rounded sums (frozen rule)."""
    n = len(component_list)
    a = np.array([math.fsum(c[0][j] for c in component_list) / n for j in range(3)])
    D = np.array([[math.fsum(c[1][j, k] for c in component_list) / n for k in range(3)] for j in range(3)])
    return a, D
