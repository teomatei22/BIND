"""Dark photon, Proca vector on FLRW"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from ..geo import Error
from .numba_helpers import _H_eps, _step

THREADS = 8
POLS = ("T", "L")


@runtime_checkable
class Coupling(Protocol):
    """Gravitational coupling of the Proca field"""

    mass: float

    def omega2(self, pol: str, k, tau, H, eps, eps_tau=None): ...

    def cache_key(self) -> tuple: ...


def _map_omega2(fn, pol, k, mass, tau, H, eps, eps_tau=None):
    ip = 0 if pol == "T" else 1
    mass, kk = float(mass), float(k)
    tau_a, H_a, eps_a = np.broadcast_arrays(
        np.asarray(tau, float), np.asarray(H, float), np.asarray(eps, float))
    shape = tau_a.shape
    t = np.ascontiguousarray(tau_a.reshape(-1))
    Hh = np.ascontiguousarray(H_a.reshape(-1))
    ee = np.ascontiguousarray(eps_a.reshape(-1))
    if eps_tau is None:
        out = np.empty(t.size)
        for i in range(t.size):
            out[i] = fn(ip, kk, mass, t[i], Hh[i], ee[i])
        return float(out[0]) if shape == () else out.reshape(shape)
    et = np.ascontiguousarray(
        np.broadcast_to(np.asarray(eps_tau, float), shape).reshape(-1))
    w2, w2t = np.empty(t.size), np.empty(t.size)
    for i in range(t.size):
        w2[i], w2t[i] = fn(ip, kk, mass, t[i], Hh[i], ee[i], et[i])
    if shape == ():
        return float(w2[0]), float(w2t[0])
    return w2.reshape(shape), w2t.reshape(shape)


@njit(cache=True)
def _omega2(pol, k, mass, tau, H, eps):
    a2 = np.exp(2.0 * tau)
    am2 = a2 * mass * mass
    w_k2 = k * k + am2
    if pol == 0:
        return w_k2
    # FLRW kinematics assumed
    S = a2 * H * H
    return w_k2 - (k * k) * S * (2.0 - eps) / w_k2 + 3.0 * (k * k) * S * am2 / (w_k2 * w_k2)


# TODO: will have other forms in non-minimal coupling 

@njit(cache=True)
def _omega2_tau(pol, k, mass, tau, H, eps, eps_tau):
    a2 = np.exp(2.0 * tau)
    am2 = a2 * mass * mass
    w_k2 = k * k + am2
    if pol == 0:
        return w_k2, 2.0 * am2
    S = a2 * H * H
    adda = S * (2.0 - eps)
    S_tau = S * (2.0 - 2.0 * eps)
    adda_tau = S * (2.0 * (2.0 - eps) - 2.0 * eps * (2.0 - eps) - eps_tau)
    am2_tau = 2.0 * am2
    w2 = w_k2 - (k * k) * adda / w_k2 + 3.0 * (k * k) * S * am2 / (w_k2 * w_k2)
    w2_tau = (am2_tau
              - (k * k) * (adda_tau * w_k2 - adda * am2_tau) / (w_k2 * w_k2)
              + 3.0 * (k * k) * (
                  (S_tau * am2 + S * am2_tau) * (w_k2 * w_k2)
                  - S * am2 * 2.0 * w_k2 * am2_tau
              ) / (w_k2 * w_k2 * w_k2 * w_k2))
    return w2, w2_tau


@dataclass(frozen=True)
class MinimalProca:
    """minimally coupled Proca field"""
    mass: float

    def omega2(self, pol: str, k, tau, H, eps, eps_tau=None):
        if eps_tau is None:
            return _map_omega2(_omega2, pol, k, self.mass, tau, H, eps)
        return _map_omega2(_omega2_tau, pol, k, self.mass, tau, H, eps, eps_tau)

    def cache_key(self):
        return (type(self).__name__, float(self.mass))


@njit(cache=True)
def _state_dot(k, aH, omega2, y, out):
    # U = sqrt(2k) A_k; P := U'/k = sqrt(2/k) A_k'
    # y = (Re U, Im U, Re P, Im P), out = dy/dtau 
    # A_k'' + omega2*A_k = 0 and d/dtau = (aH)^-1 d/deta 
    # dU/dtau = k*P/(aH), dP/dtau = -omega2*U/(k*aH)
    out[0] = k / aH * y[2]
    out[1] = k / aH * y[3]
    out[2] = -omega2 / (k * aH) * y[0]
    out[3] = -omega2 / (k * aH) * y[1]


@njit(cache=True)
def _rhs(tau, y, params, out):
    pol, k, mass, xs, c = params
    H, eps = _H_eps(tau, xs, c)
    _state_dot(k, np.exp(tau) * H, _omega2(pol, k, mass, tau, H, eps), y, out)


@njit
def _one(pol, k, mass, y0, tau_s, y_s, n_nodes, xs, c, rtol, atol):
    # DP5 along tau_s, record y at each node
    y = np.empty(4)
    ynew = np.empty(4)
    k1 = np.empty(4)
    work = np.empty((6, 4))
    for j in range(4):
        y[j] = y0[j]
        y_s[j, 0] = y0[j]
    params = (pol, k, mass, xs, c)
    _rhs(tau_s[0], y, params, k1)
    H, eps = _H_eps(tau_s[0], xs, c)
    aH = np.exp(tau_s[0]) * H
    freq = np.sqrt(abs(_omega2(pol, k, mass, tau_s[0], H, eps))) / aH
    h = 0.05 / max(freq, 1.0)
    t = tau_s[0]
    inode = 1
    for _ in range(2000000):
        if inode >= n_nodes:
            return True
        ht = min(h, tau_s[inode] - t)
        if ht < 1e-14:
            return False
        err, k7 = _step(_rhs, params, t, y, ht, k1, ynew, work, rtol, atol)
        if err > 1.0:
            h = 0.5 * ht
            continue
        for j in range(4):
            y[j] = ynew[j]
            k1[j] = k7[j]
        t += ht
        while inode < n_nodes and t + 1e-12 >= tau_s[inode]:
            for j in range(4):
                y_s[j, inode] = y[j]
            inode += 1
        h = min(0.05, ht * min(5.0, 0.9 * max(err, 1e-16) ** (-0.2)))
    return False


@njit(parallel=True)
def _batch(pols, ks, y0, tau_s, y_s, n_nodes, xs, c, mass, rtol, atol, ok):
    for i in prange(pols.shape[0]):
        ok[i] = _one(pols[i], ks[i], mass, y0[i], tau_s[i], y_s[i],
                     n_nodes[i], xs, c, rtol, atol)



@dataclass(frozen=True)
class ParticleSpec:
    coupling: Coupling
    k_grid: np.ndarray | None = None


class DarkPhoton:
    """Proca dark photon on Geometry"""

    def __init__(self, spec: ParticleSpec):
        self.coupling = spec.coupling
        self.mass = float(spec.coupling.mass)
        self.k = spec.k_grid

    def omega2(self, pol: str, k, tau, H, eps, eps_tau=None):
        return self.coupling.omega2(pol, k, tau, H, eps, eps_tau)

    def integrate(self, geometry, pols, ks, y0, tau_s, n_nodes, rtol, atol):
        """Numba DP5 batch for all (pol, k)"""
        if not isinstance(self.coupling, MinimalProca):
            raise Error(f"no Numba integrator for {type(self.coupling).__name__}")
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
        return (type(self), self.coupling.cache_key())


def particle(obj):
    if isinstance(obj, ParticleSpec):
        return DarkPhoton(obj)
    if not all(hasattr(obj, n) for n in ("mass", "k", "omega2", "integrate")):
        raise Error(f"bad particle {type(obj)!r}")
    return obj
