"""Proca dark photon"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from ..geo import Error, Geometry
from .numba_helpers import _H_eps, _step

THREADS = 8
POLS = ("T", "L")


@njit(cache=True)
def _omega2_lambda(pol, k, mass, tau, H, eps):
    """lambda 0 transverse, 1 longitudinal"""
    am2 = np.exp(2.0 * tau) * mass * mass
    omega_k2 = k * k + am2
    if pol == 0:
        return omega_k2
    k2_aH2 = k * k * np.exp(2.0 * tau) * H * H
    return (omega_k2 - k2_aH2 * (2.0 - eps) / omega_k2
            + 3.0 * k2_aH2 * am2 / (omega_k2 * omega_k2))


@njit(cache=True)
def _omega2_lambda_tau(pol, k, mass, tau, H, eps, eps_tau):
    """omega2 and its d/dtau, with tau=ln(a/a_exit)"""
    am2 = np.exp(2.0 * tau) * mass * mass
    omega_k2 = k * k + am2
    if pol == 0:
        return omega_k2, 2.0 * am2
    k2_aH2 = k * k * np.exp(2.0 * tau) * H * H
    omega2 = _omega2_lambda(pol, k, mass, tau, H, eps)
    omega2_tau = (2.0 * am2
                  - k2_aH2 * (2.0 * (1.0 - eps) * (2.0 - eps) - eps_tau
                              - 2.0 * am2 * (2.0 - eps) / omega_k2) / omega_k2
                  + 3.0 * k2_aH2 * am2 / (omega_k2 * omega_k2)
                  * (4.0 - 2.0 * eps - 4.0 * am2 / omega_k2))
    return omega2, omega2_tau


@njit(cache=True)
def _canonical_state_tau(pol, k, mass, tau, H, eps, y, out):

    aH = np.exp(tau) * H
    omega2 = _omega2_lambda(pol, k, mass, tau, H, eps)
    # U = sqrt(2k) A_k; P := U'/k = sqrt(2/k) A_k'
    # y = (Re U, Im U, Re P, Im P), out = dy/dtau 
    # A_k'' + omega2*A_k = 0 and d/dtau = (aH)^-1 d/deta 
    # dU/dtau = k*P/(aH), dP/dtau = -omega2*U/(k*aH).
    out[0] = k / aH * y[2]
    out[1] = k / aH * y[3]
    out[2] = -omega2 / (k * aH) * y[0]
    out[3] = -omega2 / (k * aH) * y[1]


@njit(cache=True)
def _omega2_array(pol, k, mass, tau, H, eps, out):
    for i in range(tau.shape[0]):
        out[i] = _omega2_lambda(pol, k, mass, tau[i], H[i], eps[i])


@njit(cache=True)
def _omega2_tau_array(pol, k, mass, tau, H, eps, eps_tau, omega2, omega2_tau):
    for i in range(tau.shape[0]):
        omega2[i], omega2_tau[i] = _omega2_lambda_tau(
            pol, k, mass, tau[i], H[i], eps[i], eps_tau[i])


@dataclass(frozen=True)
class ParticleSpec:

    mass: float
    k_grid: np.ndarray | None = None


def _grid(k):
    if k is None:
        return None
    k = np.asarray(k, dtype=float)
    if (k.ndim != 1 or k.size < 4 or not np.all(np.isfinite(k))
            or np.any(k <= 0) or np.any(np.diff(k) <= 0)):
        raise Error("bad k_grid")
    return k


class DarkPhoton:
    def __init__(self, spec: ParticleSpec):
        mass = float(spec.mass)
        if not np.isfinite(mass) or mass <= 0:
            raise Error("bad mass")
        self.mass = mass
        self.k = _grid(spec.k_grid)

    def omega2(self, pol: str, k: float, tau: float, H: float, eps: float, eps_tau: float | None = None):
        if pol not in ("T", "L"):
            raise Error(f"unknown polarization {pol!r}")
        ip = 0 if pol == "T" else 1
        tau_shape, H_shape, eps_shape = np.broadcast_arrays(np.asarray(tau, float), np.asarray(H, float), np.asarray(eps, float))
        shape = tau_shape.shape
        tau_flat, H_flat, eps_flat = (np.ascontiguousarray(values.reshape(-1)) for values in (tau_shape, H_shape, eps_shape))
        if eps_tau is None:
            out = np.empty(tau_flat.size)
            _omega2_array(ip, float(k), self.mass, tau_flat, H_flat, eps_flat, out)
            return float(out[0]) if shape == () else out.reshape(shape)
        eps_tau_flat = np.ascontiguousarray(np.broadcast_to(np.asarray(eps_tau, float), shape).reshape(-1))
        omega2, omega2_tau = np.empty(tau_flat.size), np.empty(tau_flat.size)
        _omega2_tau_array(ip, float(k), self.mass, tau_flat, H_flat, eps_flat,
                          eps_tau_flat, omega2, omega2_tau)
        if shape == ():
            return float(omega2[0]), float(omega2_tau[0])
        return omega2.reshape(shape), omega2_tau.reshape(shape)

    def rhs(self, pol: str, k: float, geometry: Geometry) -> Callable:
        if pol not in ("T", "L"):
            raise Error(f"unknown polarization {pol!r}")
        ip = 0 if pol == "T" else 1
        mass = self.mass

        def f(tau: float, y: np.ndarray):
            H, eps = geometry.H_eps(float(tau))
            out = np.empty(4)
            _canonical_state_tau(ip, float(k), mass, float(tau), float(H), float(eps), np.asarray(y, float), out)
            return out
        return f

    def integrate_compiled(self, geometry, pols, ks, y0, tau_s, n_nodes, rtol, atol):
        spl = geometry._s
        xs = np.ascontiguousarray(spl.x, dtype=np.float64)
        c = np.ascontiguousarray(spl.c, dtype=np.float64)
        y_s = np.empty((len(pols), 4, tau_s.shape[1]), dtype=np.float64)
        ok = np.zeros(len(pols), dtype=np.int64)
        set_num_threads(min(THREADS, get_num_threads()))
        _batch(pols, ks, y0, tau_s, y_s, n_nodes, xs, c,
               self.mass, float(rtol), float(atol), ok)
        return y_s, ok

    def cache_key(self):
        return (type(self), self.mass)


def particle(obj):
    """Accept a Proca spec or a T/L mode provider with mass, k, omega2, rhs."""
    if isinstance(obj, ParticleSpec):
        return DarkPhoton(obj)
    if not all(hasattr(obj, n) for n in ("mass", "k", "omega2", "rhs")):
        raise Error(f"bad particle {type(obj)!r}")
    mass = float(obj.mass)
    if not np.isfinite(mass) or mass <= 0:
        raise Error("bad mass")
    _grid(obj.k)
    return obj


@njit(cache=True)
def _rhs(tau, y, params, out):
    pol, k, mass, xs, c = params
    H, eps = _H_eps(tau, xs, c)
    _canonical_state_tau(pol, k, mass, tau, H, eps, y, out)


# solve ODE for one mode
@njit
def _one(pol, k, mass, y0, tau_s, y_s, n_nodes, xs, c, rtol, atol):
    y = np.empty(4)
    ynew = np.empty(4)
    k1 = np.empty(4)
    k1_saved = np.empty(4)
    work = np.empty((6, 4))
    for j in range(4):
        y[j] = y0[j]
        y_s[j, 0] = y0[j]
    params = (pol, k, mass, xs, c)
    _rhs(tau_s[0], y, params, k1)
    H, eps = _H_eps(tau_s[0], xs, c)
    freq = np.sqrt(abs(_omega2_lambda(pol, k, mass, tau_s[0], H, eps))) / (np.exp(tau_s[0]) * H)
    h = min(0.05 / max(freq, 1.0), 0.05)
    t = tau_s[0]
    i_node = 1
    steps = 0
    while i_node < n_nodes and steps < 2000000:
        h_try = min(h, max(tau_s[i_node] - t, 1e-16))
        for j in range(4):
            k1_saved[j] = k1[j]
        err, k7 = _step(_rhs, params, t, y, h_try, k1, ynew, work, rtol, atol)
        if err <= 1.0:
            for j in range(4):
                y[j] = ynew[j]
                k1[j] = k7[j]
            t += h_try
            while i_node < n_nodes and t + 1e-12 >= tau_s[i_node]:
                for j in range(4):
                    y_s[j, i_node] = y[j]
                i_node += 1
            fac = 5.0 if err < 1e-12 else min(5.0, max(0.2, 0.9 * err ** (-0.2)))
            h = min(max(h_try * fac, 1e-14), 0.05)
        else:
            if h_try <= 1e-14:
                return False
            for j in range(4):
                k1[j] = k1_saved[j]
            h = max(h_try * max(0.2, 0.9 * err ** (-0.25)), 1e-14)
        steps += 1
    return i_node == n_nodes

# solve ODE for multiple modes in parallel
@njit(parallel=True)
def _batch(pols, ks, y0, tau_s, y_s, n_nodes, xs, c, mass, rtol, atol, ok):
    for i in prange(pols.shape[0]):
        ok[i] = _one(pols[i], ks[i], mass, y0[i], tau_s[i], y_s[i], n_nodes[i], xs, c, rtol, atol)
