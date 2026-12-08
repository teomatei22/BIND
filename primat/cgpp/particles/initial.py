"""Vacuum start and adiabatic out region"""
from __future__ import annotations

import numpy as np

from ..geo import Geometry
from ..config import numerics
def adiabaticity(dp, pol, k, tau, H, eps, eps_tau):
    custom = getattr(dp, "adiabaticity", None)
    if callable(custom):
        return custom(pol, k, tau, H, eps, eps_tau)
    omega2, omega2_tau = dp.omega2(pol, k, tau, H, eps, eps_tau)
    aH = np.exp(tau) * H
    with np.errstate(invalid="ignore", divide="ignore"):
        value = aH * np.abs(omega2_tau) / (2 * np.maximum(omega2, 0) ** 1.5)
        return np.where(omega2 > 0, value, np.inf)


def start(dp, pol: str, k: float, geometry: Geometry,
          opts: dict | None = None):
    """latest Bunch-Davies start"""
    num = numerics(opts)
    custom = getattr(dp, "vacuum_start", None)
    if callable(custom):
        return custom(pol, k, geometry, num)
    vac = float(num["vacuum_tol"])
    g = geometry
    tau = g.tau[g.tau <= g.tau_exit] if g.has_inflation else g.tau
    H, eps, eps_tau = g.eval(tau)
    a = np.exp(tau)
    aH = a * H
    am = a * float(dp.mass)
    omega2, omega2_tau = dp.omega2(pol, k, tau, H, eps, eps_tau)
    with np.errstate(invalid="ignore", divide="ignore"):
        A_ad = adiabaticity(dp, pol, k, tau, H, eps, eps_tau)
        ok = ((A_ad <= vac) & ((aH / k) ** 2 <= vac) & ((am / k) ** 2 <= vac)
              & (np.abs(omega2 / (k * k) - 1.0) <= vac))
    if not ok[0]:
        return None, "unresolved_start"
    bad = np.flatnonzero(~ok)
    i = bad[0] - 1 if bad.size else len(tau) - 1
    return float(tau[i]), "ok"


def initial_state(dp, pol: str, k: float, tau0: float, geometry: Geometry):
    """normalized state at tau0"""
    custom = getattr(dp, "vacuum_state", None)
    if callable(custom):
        return custom(pol, k, tau0, geometry)
    H, eps, eps_tau = geometry.eval(np.array([tau0]))
    omega2, omega2_tau = dp.omega2(pol, k, tau0, H[0], eps[0], eps_tau[0])
    omega = float(np.sqrt(omega2))
    aH_0 = float(np.exp(tau0) * H[0])
    omega_wkb = aH_0 * float(omega2_tau) / (4.0 * omega * omega)

    U = np.sqrt(k / omega)
    P = complex(-omega_wkb, -omega) / np.sqrt(k * omega)

    return np.array([U, 0.0, P.real, P.imag], dtype=float)


def find_out(dp, pol: str, k: float, geometry: Geometry, tau0: float, opts: dict | None = None):
    """earliest tau >= tau0 that stays adiabatic after"""
    num = numerics(opts)
    custom = getattr(dp, "adiabatic_out", None)
    if callable(custom):
        return custom(pol, k, geometry, tau0, num)
    tol = float(num["adiabatic_tol"])
    g = geometry
    H, eps, eps_tau = g.eval(g.tau)
    A_ad = adiabaticity(dp, pol, k, g.tau, H, eps, eps_tau)
    future_max = np.maximum.accumulate(A_ad[::-1])[::-1]
    cand = np.flatnonzero((future_max <= tol) & (g.tau >= tau0))

    if cand.size == 0:
        return None, "unresolved_out"
    return float(g.tau[cand[0]]), "ok"
