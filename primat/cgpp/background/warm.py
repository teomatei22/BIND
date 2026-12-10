"""Warm inflation + SM radiation"""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import brentq

from ..geo import Mpl as MPL, Error, Geometry
from .inflation import HBAR_GEV_S, Inflation, InflationBackground


class WarmInflation(Inflation):

    def state(self, phi, phidot, T) -> dict:
        phi = np.asarray(phi, dtype=float)
        phidot = np.asarray(phidot, dtype=float)
        T = np.asarray(T, dtype=float)
        V, Vp = self.spec.V(phi), self.spec.dV(phi)
        rhoR = self.eos.rho(T)
        rphi = 0.5 * phidot * phidot + V
        total = rphi + rhoR
        H = self.cosmology.H(total)
        Gam = self.spec.Gamma(phi, T, H)
        Ts = T * self.eos.s(T)
        return dict(
            V=V, Vp=Vp, Gam=Gam, rho_R=rhoR, rho_phi=rphi, H=H,
            eps=self.cosmology.epsilon(phidot, Ts, total),
            Q=Gam / (3.0 * H),
        )

    def attractor_at(self, phi: float) -> dict:
        phi = float(phi)
        V, Vp = float(self.spec.V(phi)), float(self.spec.dV(phi))
        eos = self.eos

        def at_T(T: float):
            T = float(T)
            rhoR = float(eos.rho(T))

            def h_residual(H):
                H = float(H)
                Gam = float(self.spec.Gamma(phi, T, H))
                phidot = -Vp / (3.0 * H + Gam)
                return H - float(self.cosmology.H(V + rhoR + 0.5 * phidot ** 2))

            H0 = float(self.cosmology.H(max(V + rhoR, 0.0)))
            if not np.isfinite(H0) or H0 <= 0.0:
                raise Error("attractor H undefined")
            lo_H, hi_H = 0.25 * H0, 4.0 * H0
            f_lo, f_hi = h_residual(lo_H), h_residual(hi_H)
            for _ in range(24):
                if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi <= 0.0:
                    break
                lo_H *= 0.5
                hi_H *= 2.0
                f_lo, f_hi = h_residual(lo_H), h_residual(hi_H)
            else:
                raise Error("attractor H bracket")
            H = float(brentq(h_residual, lo_H, hi_H, xtol=np.nextafter(0.0, 1.0)))
            Gam = float(self.spec.Gamma(phi, T, H))
            phidot = -Vp / (3.0 * H + Gam)
            balance = Gam * phidot ** 2 / (3.0 * H * T * float(eos.s(T))) - 1.0
            return balance, phidot, T

        def scan(logTs):
            samples = []
            for logT in logTs:
                with np.errstate(over="ignore", invalid="ignore"):
                    try:
                        bal = at_T(float(np.exp(logT)))[0]
                    except Error:
                        continue
                if np.isfinite(bal):
                    samples.append((float(logT), float(bal)))
            for (x0, b0), (x1, b1) in zip(samples, samples[1:]):
                if b0 == 0.0:
                    return (x0, x0)
                if b0 * b1 < 0.0:
                    return (x0, x1)
            return None

        log_min, log_max = np.log(eos.T_min), np.log(eos.T_max)
        bracket = None
        T_guess = getattr(self, "_attractor_T", None)
        if T_guess is not None and eos.T_min < T_guess < eos.T_max:
            log0 = np.log(float(T_guess))
            # expanding window around the previous T (ordered phi scans reuse this)
            for half in (0.05, 0.2, 0.8, 2.0):
                lo = max(log_min, log0 - half)
                hi = min(log_max, log0 + half)
                if hi <= lo:
                    continue
                bracket = scan(np.linspace(lo, hi, 17))
                if bracket is not None:
                    break
        if bracket is None:
            bracket = scan(np.linspace(log_min, log_max, 32))
        if bracket is None:
            raise Error("no thermal attractor")
        if bracket[0] == bracket[1]:
            _, phidot, T = at_T(float(np.exp(bracket[0])))
        else:
            logT = float(brentq(lambda x: at_T(float(np.exp(x)))[0], *bracket))
            _, phidot, T = at_T(float(np.exp(logT)))
        self._attractor_T = float(T)
        st = self.state(phi, phidot, T)
        return dict(phi=phi, phi_dot=phidot, T=T, **st)

    def ics(self, phi_i=None) -> dict:
        phi_i = self.resolve_phi_i(phi_i)
        state = self.attractor_at(phi_i)
        return dict(phi=state["phi"], phi_dot=state["phi_dot"], T=state["T"])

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
                (-3.0 * T * self.eos.s(T) + Gam * phidot ** 2 / H) / self.eos.drho_dT(T)]

    def _solve_epoch(self, span, y0, events):
        num = self.num
        sol = solve_ivp(self._rhs, span, y0, method="LSODA",
                        rtol=num["ode_rtol"], atol=num["ode_atol"],
                        max_step=num["ode_max_step"], dense_output=True,
                        events=events)
        if not sol.success or sol.sol is None:
            raise Error(f"ODE failed: {sol.message}")
        return sol

    def evolve(self, *, phi_i=None, through_exit=False) -> tuple[Geometry, InflationBackground]:
        num = self.num
        T_handoff = float(num["handoff_T_MeV"]) * 1e-3
        phi_i = self.resolve_phi_i(phi_i)
        ic = self.ics(phi_i)

        tau_max = float(num["tau_max"])
        y0 = np.array([ic["phi"], ic["phi_dot"], ic["T"]], dtype=float)

        def ev_exit(_tau, y):
            return self.state(*y)["eps"] - 1.0
        ev_exit.terminal = True
        ev_exit.direction = 1

        def ev_handoff(_tau, y):
            return y[2] - T_handoff
        ev_handoff.terminal = True
        ev_handoff.direction = -1

        sol1 = self._solve_epoch((0.0, tau_max), y0, [ev_exit, ev_handoff])
        if sol1.t_events[1].size:
            raise Error("temperature reached PRIMAT handoff before inflationary exit")
        if not sol1.t_events[0].size:
            raise Error(f"no exit in tau_max={tau_max:g}")

        tau_exit_raw = float(sol1.t_events[0][0])
        y_exit = sol1.y_events[0][0]
        tau_hi = tau_exit_raw
        segments = [(0.0, tau_exit_raw, sol1)]
        stop = "exit"
        rd_state = None
        t_match = None

        if not through_exit:
            y = y_exit
            end = tau_exit_raw + tau_max
            chunk = min(0.25, float(num["ode_max_step"]))
            match_tol = 1e-3
            phi_tol = 1e-5 * MPL
            while tau_hi < end - 1e-12:
                t_next = min(tau_hi + chunk, end)
                sol2 = self._solve_epoch((tau_hi, t_next), y, [ev_handoff])
                t_prev, tau_hi = tau_hi, float(sol2.t[-1])
                segments.append((t_prev, tau_hi, sol2))
                y = sol2.y[:, -1]
                if sol2.t_events[0].size:
                    stop = "before_RD"
                    break
                st = self.state(*y)
                if abs(float(y[0])) <= phi_tol and st["rho_phi"] / st["rho_R"] <= match_tol:
                    rd_state = y.copy()
                    t_match = tau_hi
                    tau_hi += np.log(float(self.eos.s(y[2])) / float(self.eos.s(T_handoff))) / 3.0
                    stop = "PRIMAT"
                    break
            else:
                stop = "tau_max"
            if stop != "PRIMAT":
                raise Error("inflaton not suppressed in RD before PRIMAT")

        n_samp = int(num["n_sample"])
        nodes = [tau_exit_raw, tau_hi]
        if t_match is not None:
            nodes.append(t_match)
        tau_raw = np.unique(np.concatenate([np.linspace(0.0, tau_hi, n_samp), nodes]))

        if rd_state is None:
            phi, phidot, T = self._sample(segments, tau_raw)
        else:
            numeric = tau_raw <= t_match
            phi = np.zeros_like(tau_raw)
            phidot = np.zeros_like(tau_raw)
            T = np.empty_like(tau_raw)
            phi[numeric], phidot[numeric], T[numeric] = self._sample(segments, tau_raw[numeric])
            T[~numeric] = self.eos.temperature_at_entropy(
                self.eos.s(rd_state[2]) * np.exp(-3.0 * (tau_raw[~numeric] - t_match)))

        inflating = tau_raw <= tau_exit_raw
        if np.any(phi[inflating] <= 0.0):
            raise Error("inflationary phi must stay positive")
        if stop == "PRIMAT":
            T[-1] = T_handoff
        if np.any(T < T_handoff) or np.any(~np.isfinite(T)):
            raise Error("T out of range")

        H, eps, rhoR, rphi, Q, Gam = [np.empty_like(T) for _ in range(6)]
        numeric = tau_raw <= segments[-1][1]
        st = self.state(phi[numeric], phidot[numeric], T[numeric])
        for dest, key in zip((H, eps, rhoR, rphi, Q, Gam),
                             ("H", "eps", "rho_R", "rho_phi", "Q", "Gam")):
            dest[numeric] = st[key]
        if rd_state is not None:
            late = ~numeric
            rhoR[late] = self.eos.rho(T[late])
            rphi[late] = 0.0
            H[late] = self.cosmology.H(rhoR[late])
            eps[late] = self.cosmology.epsilon(0.0, T[late] * self.eos.s(T[late]), rhoR[late])
            Q[late] = Gam[late] = 0.0

        if np.any(T[tau_raw <= tau_exit_raw] <= H[tau_raw <= tau_exit_raw]):
            raise Error("T <= H no thermal bath")

        rd = np.flatnonzero((tau_raw >= tau_exit_raw) & (rhoR >= rphi))
        tau_rd_raw = float(tau_raw[rd[0]]) if rd.size else None
        tau = tau_raw - tau_exit_raw
        tau_rd = (tau_rd_raw - tau_exit_raw) if tau_rd_raw is not None else None
        raw = InflationBackground(
            tau=tau, phi=phi, phi_dot=phidot, T=T, H=H, epsilon_H=eps,
            rho_phi=rphi, rho_R=rhoR, Q=Q, tau_exit=0.0, tau_rd=tau_rd, stop=stop,
            time_s=HBAR_GEV_S * cumulative_trapezoid(1.0 / H, tau, initial=0.0),
            phi_i=phi_i,
            tau_source_free=None if t_match is None else t_match - tau_exit_raw,
            eos=self.eos,
        )
        return Geometry(tau, H, tau_exit=0.0, tau_rd=tau_rd, source=raw), raw
