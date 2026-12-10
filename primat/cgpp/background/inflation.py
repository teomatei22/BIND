"""General inflationary background API -> Geometry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from ..geo import Mpl as MPL, Error, Geometry
from ..config import defaults, numerics
from .cosmology import FriedmannLaw, FriedmannModified, GeneralRelativity
from .rad_thermo import RadiationEOS, StandardModelEOS

T_PRIMAT = defaults["handoff_T_MeV"] * 1e-3     # 10 MeV * 1e-3 = 0.01 GeV
HBAR_GEV_S = 6.582119569e-25


@runtime_checkable
class InflationPhysics(Protocol):
    """Potential (+ optional dissipation) for an inflationary model."""
    phi_i: float | None

    def V(self, phi): ...
    def dV(self, phi): ...
    def Gamma(self, phi, T, H): ...


@dataclass
class InflationBackground:
    """Inflationary solution, a=1 at exit; tau_rd only if RD exists."""
    tau: np.ndarray
    phi: np.ndarray
    phi_dot: np.ndarray
    T: np.ndarray
    H: np.ndarray
    epsilon_H: np.ndarray
    rho_phi: np.ndarray
    rho_R: np.ndarray
    Q: np.ndarray
    tau_exit: float
    tau_rd: float | None
    stop: str
    time_s: np.ndarray
    phi_i: float # expose if some phi_0 form in slowroll exists
    tau_source_free: float | None = None
    eos: RadiationEOS | None = None

    @property
    def entropy_density(self):
        eos = self.eos if self.eos is not None else StandardModelEOS()
        return eos.s(self.T)


def T_of_rho(eos: RadiationEOS, rho: float) -> float:
    """invert eos.rho(T) = rho"""
    rho = float(rho)
    if not np.isfinite(rho) or rho <= 0:
        raise Error("reheating density must be positive")
    rho_lo = float(eos.rho(eos.T_min))
    rho_hi = float(eos.rho(eos.T_max))
    if rho < rho_lo or rho > rho_hi:
        raise Error("reheating density outside radiation eos table")

    def f(logT):
        return float(eos.rho(float(np.exp(logT))) - rho)

    lo = np.log(eos.T_min) + 1e-12
    hi = np.log(eos.T_max) - 1e-12
    return float(np.exp(brentq(f, lo, hi)))


@runtime_checkable
class InflationSolver(Protocol):
    """Background engine chosen in runfiles."""
    spec: Any
    num: dict

    def resolve_phi_i(self, phi_i=None) -> float: ...
    def evolve(self, *, phi_i=None) -> tuple[Geometry, Any]: ...
    def extend_background(self, bg: dict, k, dp, num) -> dict: ...
    def after_relic(self, geometry: Geometry, relic): ...
    def primat_handoff(self, geometry, raw, relic, relativity) -> dict | None: ...


class Inflation:
    """Base inflationary solver: shared setup and pipeline hooks."""

    def __init__(self, spec: InflationPhysics, opts: dict | None = None,
                 cosmology: FriedmannLaw | None = None,
                 eos: RadiationEOS | None = None):
        self.spec = spec
        self.num = numerics(opts)
        self.cosmology = GeneralRelativity() if cosmology is None else cosmology
        self.eos = StandardModelEOS() if eos is None else eos

    def resolve_phi_i(self, phi_i=None) -> float:
        if phi_i is None:
            phi_i = self.spec.phi_i
        if phi_i is None:
            return self.find_phi_i()
        phi_i = float(phi_i)
        if not np.isfinite(phi_i) or phi_i == 0.0:
            raise Error("phi_i must be finite and nonzero")
        V_i = float(self.spec.V(phi_i))
        if not np.isfinite(V_i) or V_i < 0.0:
            raise Error("invalid initial potential")
        if V_i ** 0.25 >= 1e-3 * MPL:
            raise Error("phi_i super plankian")
        return phi_i

    def _attractor_dN_dphi(self, phi: float) -> float | None:
        """dN/dphi along the attractor (N = -tau from start to exit)."""
        try:
            st = self.attractor_at(float(phi))
        except Error:
            return None
        H, phidot = float(st["H"]), float(st["phi_dot"])
        if not (np.isfinite(H) and np.isfinite(phidot) and H > 0.0 and phidot < 0.0):
            return None
        return float(-H / phidot)

    def _efolds_attractor(self, phi_end: float, phi_i: float, *, n: int = 64) -> float:
        phi_end, phi_i = float(phi_end), float(phi_i)
        if not (np.isfinite(phi_end) and np.isfinite(phi_i)) or phi_i <= phi_end:
            return 0.0
        if phi_end <= 0.0 or phi_i <= 0.0:
            raise Error("attractor e-fold integral needs positive phi")
        phis = np.geomspace(phi_end, phi_i, int(n))
        vals, good = [], []
        for p in phis:
            dN = self._attractor_dN_dphi(float(p))
            if dN is None:
                continue
            good.append(float(p))
            vals.append(dN)
        if len(good) < 2:
            raise Error("attractor e-fold integral failed")
        return float(np.trapezoid(vals, good))

    def find_phi_i(self) -> float:
        """phi_i giving n_efolds on the attractor"""
        target = float(self.num["n_efolds"])
        phis, epsm1, dNdphi = [], [], []
        for r in np.geomspace(1e-8, 10, 128):
            phi = float(r * MPL)
            with np.errstate(over="ignore", invalid="ignore"):
                try:
                    st = self.attractor_at(phi)
                except Error:
                    continue
            eps = float(st["eps"])
            H, phidot = float(st["H"]), float(st["phi_dot"])
            if not (np.isfinite(eps) and np.isfinite(H) and np.isfinite(phidot)):
                continue
            if H <= 0.0 or phidot >= 0.0:
                continue
            phis.append(phi)
            epsm1.append(eps - 1.0)
            dNdphi.append(-H / phidot)
        if not phis:
            raise Error("no inflationary attractor")

        phi_lo = None
        for i in range(len(phis) - 1):
            p0, e0 = phis[i], epsm1[i]
            p1, e1 = phis[i + 1], epsm1[i + 1]
            if e0 == 0.0:
                phi_lo = float(p0)
                break
            if e0 * e1 < 0.0:
                try:
                    phi_lo = float(brentq(
                        lambda p: float(self.attractor_at(p)["eps"]) - 1.0, p0, p1))
                except ValueError:
                    phi_lo = float(p0 if e0 < 0.0 else p1)
                break
        if phi_lo is None:
            accelerating = [p for p, e in zip(phis, epsm1) if e < 0.0]
            if not accelerating:
                raise Error("no accelerating attractor")
            phi_lo = float(accelerating[0])

        d0 = self._attractor_dN_dphi(phi_lo)
        if d0 is None:
            raise Error("no attractor at exit")
        p_arr = [phi_lo]
        d_arr = [d0]
        for p, dN in zip(phis, dNdphi):
            if p > phi_lo:
                p_arr.append(p)
                d_arr.append(dN)
        p_arr = np.asarray(p_arr, dtype=float)
        d_arr = np.asarray(d_arr, dtype=float)
        Ncum = np.concatenate([[0.0], cumulative_trapezoid(d_arr, p_arr)])

        phi_hi = float(p_arr[-1])
        N_hi = float(Ncum[-1])
        for _ in range(40):
            if N_hi >= target:
                break
            phi_prev = phi_hi
            phi_hi *= 2.0
            try:
                dN = self._efolds_attractor(phi_prev, phi_hi, n=32)
            except Error:
                continue
            N_hi += dN
            p_arr = np.append(p_arr, phi_hi)
            Ncum = np.append(Ncum, N_hi)
        else:
            if N_hi < target:
                raise Error("no phi_i gives enough inflation")

        lo, hi = float(phi_lo), float(phi_hi)
        for p, N in zip(p_arr, Ncum):
            if N < target:
                lo = float(p)
            else:
                hi = float(p)
                break

        def residual(phi):
            return self._efolds_attractor(phi_lo, float(phi), n=24) - target

        f_lo, f_hi = residual(lo), residual(hi)
        if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
            raise Error("no phi_i gives enough inflation")
        if f_hi < 0.0:
            raise Error("no phi_i gives enough inflation")
        if f_lo >= 0.0:
            return lo
        return float(brentq(residual, lo, hi, xtol=1e-4 * max(lo, MPL * 1e-8)))

    def extend_background(self, bg: dict, k, dp, num) -> dict:
        from ..particles.dark_photon import POLS
        from ..particles.initial import start

        phi = float(bg["phi_i"])
        for _ in range(16):
            phi *= 2.0
            try:
                geo2, raw2 = self.evolve(phi_i=phi)
            except Error:
                continue
            geo2 = geo2.in_H_exit_units()
            if all(start(dp, pol, float(kk), geo2, num)[0] is not None
                   for pol in POLS for kk in k):
                return dict(bg, geometry=geo2, background=raw2, phi_i=phi)
        raise Error("vacuum start unresolved after extending background")

    def after_relic(self, geometry: Geometry, relic):
        return rd_backreaction(geometry, relic, cosmology=self.cosmology)

    def primat_handoff(self, geometry: Geometry, raw: InflationBackground,
                       relic, relativity: dict) -> dict | None:
        if raw.stop != "PRIMAT":
            return None
        from ..particles.relic import densities

        a_bbn = float(np.exp(geometry.tau_final))
        T = float(raw.T[-1])
        ideal_rho = np.pi ** 2 / 30.0 * 10.75 * T ** 4
        d_bbn = densities(a_bbn, relic.occupations.mass, relic.occupations)
        return dict(
            T_MeV=1000.0 * T, time_s=float(raw.time_s[-1]),
            primat_overrides={"T_start_cosmo_MeV": 1000.0 * T},
            a_over_a_exit=a_bbn,
            H_GeV=float(raw.H[-1]), rho_R_GeV4=float(raw.rho_R[-1]),
            rho_X_GeV4=float(d_bbn["rho_X"][0] * geometry.H_unit ** 4),
            Y=relic.Y,
            freeze_T_GeV=float(np.interp(np.log(relic.a_i), geometry.tau, raw.T)),
            rho_ratio_to_ideal_10p75=float(raw.rho_R[-1] / ideal_rho),
            relativity=relativity,
        )


def rd_backreaction(geometry: Geometry, relic, *, cosmology: FriedmannLaw | None = None) -> tuple[Geometry, InflationBackground]:
    """after RD and mode freeze, H, eps from FriedmannModified + rho_X"""
    raw = geometry.source
    if raw.tau_rd is None:
        return geometry, raw

    base = GeneralRelativity() if cosmology is None else cosmology
    mod = FriedmannModified(base=base.base if isinstance(base, FriedmannModified) else base)

    from ..particles.relic import densities

    tau = np.asarray(raw.tau, dtype=float)
    tau0 = max(float(raw.tau_rd), float(np.log(relic.a_i)))
    after = tau >= tau0
    if not np.any(after):
        return geometry, raw

    a = np.exp(tau[after])
    d = densities(a, relic.occupations.mass, relic.occupations)
    scale = float(geometry.H_unit) ** 4
    rho_X = d["rho_X"] * scale
    p_X = d["P_X"] * scale

    H = np.array(raw.H, dtype=float, copy=True)
    eps = np.array(raw.epsilon_H, dtype=float, copy=True)
    eos = raw.eos if raw.eos is not None else StandardModelEOS()
    for j, i in enumerate(np.flatnonzero(after)):
        mod.rho_extra = float(rho_X[j])
        mod.p_extra = float(p_X[j])
        rho_bg = float(raw.rho_phi[i] + raw.rho_R[i])
        Ts = float(raw.T[i] * eos.s(raw.T[i]))
        H[i] = float(mod.H(rho_bg))
        eps[i] = float(mod.epsilon(raw.phi_dot[i], Ts, rho_bg))

    out = InflationBackground(
        tau=tau, phi=raw.phi, phi_dot=raw.phi_dot, T=raw.T, H=H, epsilon_H=eps,
        rho_phi=raw.rho_phi, rho_R=raw.rho_R, Q=raw.Q, tau_exit=raw.tau_exit,
        tau_rd=raw.tau_rd, stop=raw.stop,
        time_s=HBAR_GEV_S * cumulative_trapezoid(1.0 / H, tau, initial=0.0),
        phi_i=raw.phi_i, tau_source_free=raw.tau_source_free, eos=raw.eos,
    )
    geo = Geometry(tau, H, tau_exit=raw.tau_exit, tau_rd=raw.tau_rd, source=out)
    geo.Mpl = geometry.Mpl
    geo.H_unit = geometry.H_unit
    return geo, out
