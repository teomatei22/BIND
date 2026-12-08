"""FLRW Geometry for modes, theory-independent"""
from __future__ import annotations

import hashlib
import json
import logging
import math

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

from primat.constants import CONST

_G_MeV2 = 6.67430e-11 * CONST.GN_SI_to_MeV2
Mpl = 1.0 / math.sqrt(8.0 * math.pi * _G_MeV2) / 1000.0

log = logging.getLogger("primat.cgpp")

class Error(RuntimeError):
    pass


def digest(*objs):
    h = hashlib.sha256()
    for o in objs:
        if isinstance(o, np.ndarray):
            h.update(np.ascontiguousarray(o, dtype=float).tobytes())
        else:
            h.update(json.dumps(o, sort_keys=True, default=repr).encode())
    return h.hexdigest()[:16]


def trapz(y, tau, axis=-1):
    return simpson(y, x=tau, axis=axis)

# TODO: geometry interface for modified gravity, cgpp will instantiate a subclass warm or cold
# TODO: warm and cold are needed in CGPP, in midifierd gravity it will be a different class
# TODO: gravity/modified_gr..., cgpp instantiates through geo the GR geometry and the warm or cold background

class Geometry:

    def __init__(self, tau, H, *, tau_exit=None, tau_rd=None, source=None):
        self.tau = np.asarray(tau, dtype=float)
        self.H = np.asarray(H, dtype=float)
        if not np.all(np.isfinite(self.tau)) or not np.all(np.isfinite(self.H)):
            raise Error("tau, H not finite")
        if self.tau.ndim != 1 or self.H.ndim != 1 or self.tau.size != self.H.size:
            raise Error("tau, H bad shape")
        if np.any(np.diff(self.tau) <= 0) or np.any(self.H <= 0):
            raise Error("tau not increasing or H <= 0")

        self.lnH = np.log(self.H)
        self.a = np.exp(self.tau)
        self._s = CubicSpline(self.tau, self.lnH)
        self._d1 = self._s.derivative()
        self._d2 = self._s.derivative(2)

        self.tau_exit = None if tau_exit is None else float(tau_exit)
        self.tau_rd = None if tau_rd is None else float(tau_rd)
        if self.tau_exit is not None and not (self.tau[0] <= self.tau_exit <= self.tau[-1]):
            raise Error("tau_exit out of range")
        if self.tau_rd is not None and not (self.tau[0] <= self.tau_rd <= self.tau[-1]):
            raise Error("tau_rd out of range")

        self.tau_start = float(self.tau[0])
        self.tau_final = float(self.tau[-1])
        self.has_inflation = self.tau_exit is not None
        self.Mpl = Mpl
        self.H_unit = 1.0  # GeV per unit H 
        self.source = source
        self.hash = digest(self.tau, self.lnH)
        self.eps = np.asarray(-self._d1(self.tau), dtype=float)

    @property
    def H_exit(self) -> float:
        if self.tau_exit is None:
            raise Error("H_exit requires tau_exit")
        return self.H_eps(self.tau_exit)[0]

    def in_H_exit_units(self) -> Geometry:
        """H_exit=1, a_exit=1 (tau_exit=0)"""
        He = float(self.H_exit)
        if not np.isfinite(He) or He <= 0:
            raise Error("bad H_exit")
        shift = float(self.tau_exit)
        out = Geometry(
            self.tau - shift, self.H / He, tau_exit=0.0,
            tau_rd=None if self.tau_rd is None else self.tau_rd - shift,
            source=self.source)
        out.Mpl = self.Mpl / He
        out.H_unit = self.H_unit * He
        return out

    def N_exit(self, k: float) -> float | None:
        """N=-tau at horizon exit k=aH"""
        k = float(k)
        if self.tau_exit is None:
            return None
        sel = self.tau <= self.tau_exit
        tau, aH = self.tau[sel], self.a[sel] * self.H[sel]
        d = aH - k
        for i in range(len(d) - 1):
            if d[i] == 0.0:
                return float(-tau[i])
            if d[i] * d[i + 1] < 0.0:
                w = abs(d[i]) / (abs(d[i]) + abs(d[i + 1]))
                return float(-(tau[i] + w * (tau[i + 1] - tau[i])))
        return None

    def H_eps(self, tau: float):
        tau = float(tau)
        return math.exp(float(self._s(tau))), float(-self._d1(tau))

    def eval(self, tau):
        tau = np.asarray(tau, dtype=float)
        return np.exp(self._s(tau)), -self._d1(tau), -self._d2(tau)

    def curvature(self, tau):
        H, eps, _ = self.eval(tau)
        a = np.exp(np.asarray(tau, dtype=float))
        return a * a * H * H * (2.0 - eps)
