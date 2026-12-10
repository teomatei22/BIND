"""Interpolation and DP5 step for Numba mode solvers"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _locate(xs, tau):
    n = xs.shape[0]
    if tau <= xs[0]:
        return 0
    if tau >= xs[n - 1]:
        return n - 2
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= tau:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True)
def _H_eps(tau, xs, c):
    """Geometry's cubic spline of ln H and epsilon_H"""
    i = _locate(xs, tau)
    dx = tau - xs[i]
    lnH = ((c[0, i] * dx + c[1, i]) * dx + c[2, i]) * dx + c[3, i]
    d1 = (3.0 * c[0, i] * dx + 2.0 * c[1, i]) * dx + c[2, i]
    return np.exp(lnH), -d1


def _pack_grids(grids):
    n_nodes = np.array([len(g) for g in grids], dtype=np.int64)
    tau_s = np.empty((len(grids), int(n_nodes.max())), dtype=np.float64)
    for i, grid in enumerate(grids):
        tau_s[i, :len(grid)] = grid
        tau_s[i, len(grid):] = grid[-1]
    return tau_s, n_nodes


# DP5(4) step, rhs(t, y, params, out) is Numba compiled
@njit
def _step(rhs, params, t, y, h, k1, ynew, work, rtol, atol):
    K2, K3, K4, K5, K6, yt = work[0], work[1], work[2], work[3], work[4], work[5]
    n_state = y.shape[0]
    for j in range(n_state):
        yt[j] = y[j] + h * (1.0 / 5.0) * k1[j]
    rhs(t + 0.2 * h, yt, params, K2)
    for j in range(n_state):
        yt[j] = y[j] + h * ((3.0 / 40.0) * k1[j] + (9.0 / 40.0) * K2[j])
    rhs(t + 0.3 * h, yt, params, K3)
    for j in range(n_state):
        yt[j] = y[j] + h * ((44.0 / 45.0) * k1[j] - (56.0 / 15.0) * K2[j] + (32.0 / 9.0) * K3[j])
    rhs(t + 0.8 * h, yt, params, K4)
    for j in range(n_state):
        yt[j] = y[j] + h * (
            (19372.0 / 6561.0) * k1[j] - (25360.0 / 2187.0) * K2[j]
            + (64448.0 / 6561.0) * K3[j] - (212.0 / 729.0) * K4[j])
    rhs(t + h * (8.0 / 9.0), yt, params, K5)
    for j in range(n_state):
        yt[j] = y[j] + h * (
            (9017.0 / 3168.0) * k1[j] - (355.0 / 33.0) * K2[j]
            + (46732.0 / 5247.0) * K3[j] + (49.0 / 176.0) * K4[j]
            - (5103.0 / 18656.0) * K5[j])
    rhs(t + h, yt, params, K6)
    for j in range(n_state):
        ynew[j] = y[j] + h * (
            (35.0 / 384.0) * k1[j] + (500.0 / 1113.0) * K3[j]
            + (125.0 / 192.0) * K4[j] - (2187.0 / 6784.0) * K5[j]
            + (11.0 / 84.0) * K6[j])
    rhs(t + h, ynew, params, yt)
    err = 0.0
    for j in range(n_state):
        e = h * (
            (71.0 / 57600.0) * k1[j] - (71.0 / 16695.0) * K3[j]
            + (71.0 / 1920.0) * K4[j] - (17253.0 / 339200.0) * K5[j]
            + (22.0 / 525.0) * K6[j] - (1.0 / 40.0) * yt[j])
        sc = atol + rtol * max(abs(y[j]), abs(ynew[j]))
        err += (e / sc) * (e / sc)
    return np.sqrt(err / n_state), yt

