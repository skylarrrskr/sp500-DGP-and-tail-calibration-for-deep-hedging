"""Direct simplex minimization of J(w) = a'w - 0.5 w'Dw (frozen S4 Phase 2 objective).

The global minimum over the probability simplex is found by enumerating every face: the three vertices,
the strictly interior stationary point of each edge (when its curvature is positive) and the strictly
interior stationary point of the simplex (when the reduced Hessian is positive definite). Ties within a
relative objective tolerance are broken toward the smallest support. ``kkt`` reports first-order optimality.
"""
import numpy as np

U = np.array([[1 / np.sqrt(2), 1 / np.sqrt(6)],
              [-1 / np.sqrt(2), 1 / np.sqrt(6)],
              [0.0, -2 / np.sqrt(6)]])
EQUAL = np.full(3, 1 / 3)


def objective(a, D, w):
    w = np.asarray(w, dtype=np.float64)
    return float(a @ w - 0.5 * w @ D @ w)


def gradient(a, D, w):
    return a - D @ np.asarray(w, dtype=np.float64)


def tolerances(a, D):
    s_a, s_D = float(np.max(np.abs(a))), float(np.max(np.abs(D)))
    return dict(lam=1e-12 * s_D, g=1e-11 * s_a, J=1e-13 * s_a)


def _check(a, D):
    a, D = np.asarray(a, dtype=np.float64), np.asarray(D, dtype=np.float64)
    if a.shape != (3,) or D.shape != (3, 3) or not np.isfinite(a).all() or not np.isfinite(D).all():
        raise ValueError('Need finite a[3] and D[3,3]')
    if not np.array_equal(D, D.T):
        raise ValueError('D must be exactly symmetric')
    return a, D


def faces(a, D):
    a, D = _check(a, D)
    tol = tolerances(a, D)
    found = []
    for m in range(3):
        w = np.zeros(3)
        w[m] = 1.0
        found.append(((m,), w))
    for m, n in ((0, 1), (0, 2), (1, 2)):
        curvature = 2 * D[m, n] - D[m, m] - D[n, n]
        if curvature > tol['lam']:
            s = -(a[n] - a[m] + D[m, m] - D[m, n]) / curvature
            if 0 < s < 1:
                w = np.zeros(3)
                w[m], w[n] = 1 - s, s
                found.append(((m, n), w))
    H = -U.T @ D @ U
    values = np.linalg.eigvalsh(H)
    if values[0] > tol['lam']:
        z = np.linalg.solve(H, -U.T @ gradient(a, D, EQUAL))
        w = EQUAL + U @ z
        if (w > 0).all():
            found.append(((0, 1, 2), w))
    return [(face, w, objective(a, D, w)) for face, w in found], tol, values


def solve(a, D):
    """Global minimizer on the simplex and a verification record."""
    found, tol, values = faces(a, D)
    best = min(J for *_, J in found)
    ties = sorted([c for c in found if c[2] <= best + tol['J']], key=lambda c: (len(c[0]), c[0]))
    face, w, J = ties[0]
    return w, dict(objective=J, support=''.join('ABC'[m] for m in face), reduced_hessian_min=float(values[0]),
                   candidates=len(found), **kkt(a, D, w, tol))


def kkt(a, D, w, tol=None):
    a, D = _check(a, D)
    tol = tol or tolerances(a, D)
    g = gradient(a, D, w)
    active = w > 0
    mu = float(g[active].mean())
    stationarity = float(np.max(np.abs(g[active] - mu)))
    inactive = g[~active] - mu
    margin = float(inactive.min()) if inactive.size else float('inf')
    return dict(stationarity=stationarity, dual_margin=margin,
                kkt_pass=bool(stationarity <= tol['g'] and margin >= -tol['g']))


def total_variation(u, v):
    return 0.5 * float(np.abs(np.asarray(u) - np.asarray(v)).sum())
