"""Warm inflation (GR) -> Geometry (T > SM)"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ..geo import Mpl as MPL, Error, Geometry
from ..config import numerics

G_STAR = 106.75
C_R = (np.pi ** 2 / 30.0) * G_STAR
T_MIN_UR = 200.0   # GeV
T_MAX_UR = 1e16    # GeV


@runtime_checkable
class WarmPhysics(Protocol):
    """potential and dissipation from warm inflation model"""
    phi_i: float | None

    def V(self, phi): ...
    def dV(self, phi): ...
    def Gamma(self, phi, T): ...


def require_ur(T: float) -> float:
    T = float(T)
    if not (T_MIN_UR <= T <= T_MAX_UR):
        raise Error(f"T={T:g} out of UR range")
    return T


def rho_R(T):
    return C_R * np.asarray(T, dtype=float) ** 4


@dataclass
class WarmBackground:
    """GR warm solution, a=1 at exit, tau_rd only if RD exists"""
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

    @property
    def entropy_density(self):
        return 4.0 * C_R * self.T ** 3 / 3.0


class WarmSolver:
    def __init__(self, spec: WarmPhysics, opts: dict | None = None):
        self.spec = spec
        self.num = numerics(opts)

    def state(self, phi, phidot, T) -> dict:
        """Friedmann state"""
        phi = np.asarray(phi, dtype=float)
        phidot = np.asarray(phidot, dtype=float)
        T = np.asarray(T, dtype=float)
        V, Vp = self.spec.V(phi), self.spec.dV(phi)
        Gam = self.spec.Gamma(phi, T)
        rhoR = rho_R(T)
        rphi = 0.5 * phidot * phidot + V
        total = rphi + rhoR 
        H = np.sqrt(total / (3.0 * MPL ** 2))
        return dict(
            V=V, Vp=Vp, Gam=Gam, rho_R=rhoR, rho_phi=rphi, H=H,
            eps=(3.0 * phidot * phidot + 4.0 * rhoR) / (2.0 * total),
            Q=Gam / (3.0 * H),
        )

    @staticmethod
    def _attractor_H(Vp: float, Gam: float, rhoR: float) -> float | None:
    
        S = 4.0 * rhoR / 3.0
        target = Gam * Vp * Vp

        def f(H: float) -> float:
            return 3.0 * S * H * (3.0 * H + Gam) ** 2 - target

        hi = (target / (27.0 * S)) ** (1.0 / 3.0)
        if not np.isfinite(hi) or hi <= 0.0:
            hi = abs(Vp) / max(Gam, 1.0)
        for _ in range(80):
            if f(hi) > 0.0:
                break
            hi *= 2.0
        else:
            return None
        return brentq(f, 0.0, hi, xtol=np.nextafter(0.0, 1.0))

    def attractor_at(self, phi: float) -> dict:

        phi = float(phi)
        V, Vp = float(self.spec.V(phi)), float(self.spec.dV(phi))

        def friedmann_res(logT: float) -> float:
            T = np.exp(logT)
            try:
                Gam = float(self.spec.Gamma(phi, T))
                rhoR = rho_R(T)
                H = self._attractor_H(Vp, Gam, rhoR)
                if H is None or H <= 0:
                    return np.nan
                phidot = Vp / (3.0 * H + Gam)
                return (3.0 * MPL ** 2 * H ** 2 - 0.5 * phidot ** 2 - V - rhoR) / V
            except (Error, ValueError, OverflowError, FloatingPointError):
                return np.nan

        lo, hi = np.log(T_MIN_UR), np.log(T_MAX_UR)
        f_lo, f_hi = friedmann_res(lo), friedmann_res(hi)
        if not (np.isfinite(f_lo) and np.isfinite(f_hi)) or f_lo * f_hi > 0:
            raise Error("attractor T bracket")
        T = require_ur(float(np.exp(brentq(friedmann_res, lo, hi))))
        Gam = float(self.spec.Gamma(phi, T))
        H = self._attractor_H(Vp, Gam, rho_R(T))
        phidot = -Vp / (3.0 * H + Gam)
        st = self.state(phi, phidot, T)
        return dict(phi=phi, phi_dot=phidot, T=T, **st)

    def ics(self, phi_i=None) -> dict:
        """warm slow-roll at phi_i"""
        phi_i = self.spec.phi_i if phi_i is None else phi_i
        if phi_i is None:
            raise Error("phi_i undefined")
        if not np.isfinite(phi_i) or float(phi_i) <= 0.0:
            raise Error("phi_i must be positive and finite")
        V_i = float(self.spec.V(float(phi_i)))
        if not np.isfinite(V_i) or V_i < 0.0:
            raise Error("invalid initial potential")
        if V_i ** 0.25 >= 1e-3 * MPL:
            raise Error("phi_i super plankian")
        state = self.attractor_at(float(phi_i))
        if state["eps"] >= 1.0:
            raise Error("eps >= 1 (need accelerating start)")
        return dict(phi=state["phi"], phi_dot=state["phi_dot"], T=state["T"])

    def find_phi_i(self, ready=None) -> float:
        """smallest positive start with inflation in [n_efolds_min, n_efolds_max]"""
        n_min = float(self.num["n_efolds_min"])
        n_max = float(self.num["n_efolds_max"])
        samples = []
        for r in np.geomspace(1e-6, 10, 2400):
            phi = float(r * MPL)
            with np.errstate(over="ignore", invalid="ignore"):
                try:
                    eps = float(self.attractor_at(phi)["eps"])
                except Error:
                    continue
            if np.isfinite(eps):
                samples.append((phi, eps - 1.0))  # eps - 1 => epsilon_H = 1
        phi_exit = None
        for (p0, e0), (p1, e1) in zip(samples, samples[1:]):
            if e0 == 0.0:
                phi_exit = float(p0)
                break
            if e0 * e1 < 0:
                phi_exit = float(brentq(
                    lambda phi: float(self.attractor_at(phi)["eps"]) - 1.0,
                    p0, p1))
                break
        if phi_exit is None:
            raise Error("phi_exit: no epsilon_H=1 root")

        def trajectory(phi):  # log-linear search for phi trajectory
            try:
                geo, _ = self.evolve(phi_i=phi, through_exit=True)
            except Error as exc:
                if "no exit in tau_max" in str(exc) or str(exc) == "phi_i super plankian":
                    return float("inf"), None
                raise
            geo = geo.in_H_exit_units()
            return -geo.tau_start, geo

        def in_window(duration):
            return n_min <= duration <= n_max

        upper = max(MPL, 2.0 * phi_exit)
        for _ in range(32):
            max_duration, max_geo = trajectory(upper)
            if max_duration >= n_min:
                break
            upper *= 2.0
        else:
            raise Error("no phi_i > 0 gives inflation")

        bracket_high, bracket_geo = upper, max_geo
        lower = phi_exit
        upper_geo = max_geo
        for _ in range(22):
            middle = float(np.sqrt(lower * upper))
            duration, geo = trajectory(middle)
            if duration >= n_min:
                upper, upper_geo = middle, geo
            else:
                lower = middle
        if upper_geo is None:
            if float(self.spec.V(upper)) ** 0.25 >= MPL:
                raise Error("phi_i super plankian")
            raise Error("no exit in tau_max")
        duration0 = -upper_geo.tau_start
        if duration0 > n_max:
            raise Error(f"shortest start exceeds n_efolds_max={n_max:g}")
        if ready is None or ready(upper_geo):
            return upper

        lower = upper
        highest, highest_geo = bracket_high, bracket_geo
        if highest_geo is not None and not ready(highest_geo):
            for _ in range(32):
                highest *= 2.0
                duration, highest_geo = trajectory(highest)
                if highest_geo is None or ready(highest_geo):
                    if highest_geo is not None and duration > n_max:
                        raise Error(
                            f"vacuum start needs N={duration:.3g} > n_efolds_max={n_max:g}")
                    break
            else:
                raise Error("no phi_i > 0 gives vacuum start")

        if highest_geo is None:
            left, right = lower, highest
            highest_geo = upper_geo
            for _ in range(22):
                middle = float(np.sqrt(left * right))
                _, geo = trajectory(middle)
                if geo is None:
                    right = middle
                else:
                    left, highest_geo = middle, geo
            highest = left
        if not ready(highest_geo):
            if float(self.spec.V(highest)) ** 0.25 >= MPL:
                raise Error("phi_i super plankian")
            raise Error("no phi_i > 0 gives vacuum start")
        duration_hi = -highest_geo.tau_start
        if not in_window(duration_hi):
            raise Error(
                f"vacuum start N={duration_hi:.3g} outside "
                f"[{n_min:g}, {n_max:g}]")
        for _ in range(14):
            middle = float(np.sqrt(lower * highest))
            duration, geo = trajectory(middle)
            if geo is not None and ready(geo) and duration >= n_min:
                highest = middle
            else:
                lower = middle
        return highest

    @staticmethod
    def _find_rd(tau, rhoR, rphi, Gam, phidot, H, tau0, rd_hold, inj_tol):
        """RD fraction and entropy injection dln(s_R a^3)/dln a <= inj_tol"""
        # d ln(s_R a^3) / d ln a = 3 Gamma phidot^2 / (4 H rho_R)
        inj = 3.0 * Gam * phidot**2 / (4.0 * H * rhoR)
        valid = (rhoR >= rphi) & (inj <= inj_tol)

        for i in np.flatnonzero(valid & (tau >= tau0)):
            j = np.searchsorted(tau, tau[i] + rd_hold)
            if tau[i] + rd_hold <= tau[-1] and np.all(valid[i:j + 1]):
                return float(tau[i])

        return None

    @staticmethod
    def _sample(segments, tau):
        y = np.full((3, len(tau)), np.nan)

        for lo, hi, sol in segments:
            m = (tau >= lo) & (tau <= hi)
            if np.any(m):
                y[:, m] = sol.sol(tau[m])

        if not np.all(np.isfinite(y)):
            raise Error("bad sample")

        return y

    def _rhs(self, _tau, y):
        state = self.state(*y)
        phidot, T = float(y[1]), float(y[2])
        H, Gam, Vp = state["H"], state["Gam"], state["Vp"]
        return [phidot / H,
                -(3.0 + Gam / H) * phidot - Vp / H,
                -T + Gam * phidot ** 2 / (4.0 * H * C_R * T ** 3)]

    def _solve_epoch(self, span, y0, events):
        num = self.num
        sol = solve_ivp(self._rhs, span, y0, method=num["ode_method"],
                        rtol=num["ode_rtol"], atol=num["ode_atol"],
                        max_step=num["ode_max_step"], dense_output=True,
                        events=events)
        if not sol.success or sol.sol is None:
            raise Error(f"ODE failed: {sol.message}")
        return sol

    def evolve(self, *, phi_i=None, through_exit=False) -> tuple[Geometry, WarmBackground]:
        num = self.num
        ic = self.ics(phi_i)

        tau_max = float(num["tau_max"])
        singular_at_zero = getattr(self.spec, "singular_at_zero", False) # for models with 1/phi: phi = 0
        y0 = np.array([ic["phi"], ic["phi_dot"], ic["T"]], dtype=float)
        def ev_exit(_tau, y):
            return self.state(*y)["eps"] - 1.0 # epsilon_H = 1
        ev_exit.terminal = True
        ev_exit.direction = 1

        def ev_Tlo(_tau, y):
            return y[2] - T_MIN_UR # T < T_MIN_UR
        ev_Tlo.terminal = True
        ev_Tlo.direction = -1

        def ev_Thi(_tau, y):
            return y[2] - T_MAX_UR # T > T_MAX_UR
        ev_Thi.terminal = True
        ev_Thi.direction = 1

        events = [ev_exit, ev_Tlo, ev_Thi]
        if singular_at_zero:
            def ev_phi0(_tau, y):
                return y[0]
            ev_phi0.terminal = True
            ev_phi0.direction = -1 if y0[0] > 0 else 1
            events.append(ev_phi0)

        # accelerated epoch
        sol1 = self._solve_epoch((0.0, tau_max), y0, events)
        if singular_at_zero and sol1.t_events[3].size:
            raise Error("phi=0 before exit")
        if sol1.t_events[1].size:
            raise Error("T_min before exit")
        if sol1.t_events[2].size:
            raise Error("T_max before exit")
        if not sol1.t_events[0].size:
            raise Error(f"no exit in tau_max={tau_max:g}")

        tau_exit_raw = float(sol1.t_events[0][0])
        y_exit = sol1.y_events[0][0]

        tau_hi = tau_exit_raw
        segments = [(0.0, tau_exit_raw, sol1)]
        stop = "exit"
        if not through_exit:
            # continue while the thermal background valid
            ev2 = [ev_Tlo, ev_Thi]
            if singular_at_zero:
                ev2.append(ev_phi0)
            sol2 = self._solve_epoch((tau_exit_raw, tau_exit_raw + tau_max), y_exit, ev2)
            if singular_at_zero and sol2.t_events[2].size:
                raise Error("phi=0 after exit")
            tau_hi = float(sol2.t[-1])
            segments.append((tau_exit_raw, tau_hi, sol2))
            if sol2.t_events[0].size:
                stop = "T_min"
            elif sol2.t_events[1].size:
                stop = "T_max"
            else:
                stop = "tau_max"

        # post-exit sampling
        n_samp = int(num["n_sample"])
        post = np.linspace(tau_exit_raw, tau_hi, max(n_samp // 2, 64))
        tau_raw = np.unique(np.concatenate([np.linspace(0.0, tau_hi, n_samp),
                                            post, np.array([tau_exit_raw])]))
        phi, phidot, T = self._sample(segments, tau_raw)
        inflating = tau_raw <= tau_exit_raw
        if np.any(phi[inflating] <= 0.0):
            raise Error("inflationary phi must stay positive")
        if stop == "T_min":
            T[-1] = T_MIN_UR
        elif stop == "T_max":
            T[-1] = T_MAX_UR
        if np.any(T < T_MIN_UR) or np.any(T > T_MAX_UR) or np.any(~np.isfinite(T)):
            raise Error("T out of range")
        s = self.state(phi, phidot, T)

        H, eps, rhoR, rphi, Q, Gam = (s["H"], s["eps"], s["rho_R"], s["rho_phi"], s["Q"], s["Gam"])

        if np.any(T[tau_raw <= tau_exit_raw] <= H[tau_raw <= tau_exit_raw]):
            raise Error("T <= H no thermal bath")

        tau_rd_raw = self._find_rd(
            tau_raw, rhoR, rphi, Gam, phidot, H, tau0 = tau_exit_raw,
            rd_hold=float(num["rd_hold"]),
            inj_tol=float(num["injection_tol"]),
        )

        tau = tau_raw - tau_exit_raw
        tau_rd = (tau_rd_raw - tau_exit_raw) if tau_rd_raw is not None else None
        raw = WarmBackground(
            tau=tau, phi=phi, phi_dot=phidot, T=T, H=H, epsilon_H=eps,
            rho_phi=rphi, rho_R=rhoR, Q=Q, tau_exit=0.0, tau_rd=tau_rd, stop=stop,
        )
        return Geometry(tau, H, tau_exit=0.0, tau_rd=tau_rd, source=raw), raw
