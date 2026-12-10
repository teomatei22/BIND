"""Cold inflation + SM radiation."""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import brentq

from ..geo import Error, Geometry
from .inflation import (HBAR_GEV_S, Inflation, InflationBackground, T_of_rho)


class ColdInflation(Inflation):

    def state(self, phi, phidot) -> dict:
        phi = np.asarray(phi, dtype=float)
        phidot = np.asarray(phidot, dtype=float)
        V, Vp = self.spec.V(phi), self.spec.dV(phi)
        rphi = 0.5 * phidot * phidot + V
        H = self.cosmology.H(rphi)
        return dict(
            V=V, Vp=Vp, Gam=0.0, rho_R=0.0, rho_phi=rphi, H=H,
            eps=self.cosmology.epsilon(phidot, 0.0, rphi), Q=0.0,
        )

    def attractor_at(self, phi: float) -> dict:
        phi = float(phi)
        V, Vp = float(self.spec.V(phi)), float(self.spec.dV(phi))
        if not np.isfinite(V) or not np.isfinite(Vp) or V <= 0.0:
            raise Error("invalid potential at phi")

        def h_residual(H):
            H = float(H)
            phidot = -Vp / (3.0 * H)
            return H - float(self.cosmology.H(V + 0.5 * phidot ** 2))

        H0 = float(self.cosmology.H(V))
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
        phidot = -Vp / (3.0 * H)
        st = self.state(phi, phidot)
        return dict(phi=phi, phi_dot=phidot, T=0.0, **st)

    def ics(self, phi_i=None) -> dict:
        phi_i = self.resolve_phi_i(phi_i)
        state = self.attractor_at(phi_i)
        return dict(phi=state["phi"], phi_dot=state["phi_dot"])

    def _rhs(self, _tau, y):
        st = self.state(float(y[0]), float(y[1]))
        H, Vp = st["H"], st["Vp"]
        phidot = float(y[1])
        return [phidot / H, -3.0 * phidot - Vp / H]

    def _solve_epoch(self, span, y0, events):
        sol = solve_ivp(self._rhs, span, y0, method="LSODA",
                        rtol=self.num["ode_rtol"], atol=self.num["ode_atol"],
                        max_step=self.num["ode_max_step"], dense_output=True,
                        events=events)
        if not sol.success or sol.sol is None:
            raise Error(f"ODE failed: {sol.message}")
        return sol

    @staticmethod
    def _sample(segments, tau):
        y = np.full((2, len(tau)), np.nan)
        for lo, hi, sol in segments:
            m = (tau >= lo) & (tau <= hi)
            if np.any(m):
                y[:, m] = sol.sol(tau[m])
        if not np.all(np.isfinite(y)):
            raise Error("bad sample")
        return y

    def evolve(self, *, phi_i=None, through_exit=False) -> tuple[Geometry, InflationBackground]:
        num = self.num
        T_handoff = float(num["handoff_T_MeV"]) * 1e-3
        phi_i = self.resolve_phi_i(phi_i)
        ic = self.ics(phi_i)
        tau_max = float(num["tau_max"])
        y0 = np.array([ic["phi"], ic["phi_dot"]], dtype=float)

        def ev_exit(_tau, y):
            return self.state(float(y[0]), float(y[1]))["eps"] - 1.0
        ev_exit.terminal = True
        ev_exit.direction = 1

        sol1 = self._solve_epoch((0.0, tau_max), y0, [ev_exit])
        if not sol1.t_events[0].size:
            raise Error(f"no exit in tau_max={tau_max:g}")
        tau_exit_raw = float(sol1.t_events[0][0])
        y_exit = sol1.y_events[0][0]
        segments = [(0.0, tau_exit_raw, sol1)]
        if through_exit:
            tau_hi = tau_exit_raw
            stop = "exit"
            t_match = None
            T_reh = T_handoff
            rho_reh = float(self.eos.rho(T_handoff))
        else:
            st_exit = self.state(float(y_exit[0]), float(y_exit[1]))
            rho_reh = float(st_exit["rho_phi"])
            T_reh = T_of_rho(self.eos, rho_reh)
            if T_reh < T_handoff:
                raise Error("reheating below PRIMAT handoff temperature")
            t_match = tau_exit_raw
            tau_hi = tau_exit_raw + np.log(float(self.eos.s(T_reh)) / float(self.eos.s(T_handoff))) / 3.0
            stop = "PRIMAT"

        n_samp = int(num["n_sample"])
        nodes = [tau_exit_raw, tau_hi]
        if t_match is not None:
            nodes.append(t_match)
        tau_raw = np.unique(np.concatenate([np.linspace(0.0, tau_hi, n_samp), nodes]))

        inflating = tau_raw <= tau_exit_raw
        phi = np.zeros_like(tau_raw)
        phidot = np.zeros_like(tau_raw)
        T = np.full_like(tau_raw, T_handoff)
        H = np.empty_like(tau_raw)
        eps = np.empty_like(tau_raw)
        rhoR = np.zeros_like(tau_raw)
        rphi = np.zeros_like(tau_raw)
        Q = np.zeros_like(tau_raw)

        if np.any(inflating):
            phi[inflating], phidot[inflating] = self._sample(segments, tau_raw[inflating])
            if np.any(phi[inflating] <= 0.0):
                raise Error("inflationary phi must stay positive")
            st = self.state(phi[inflating], phidot[inflating])
            H[inflating] = st["H"]
            eps[inflating] = st["eps"]
            rphi[inflating] = st["rho_phi"]

        if stop == "PRIMAT":
            late = ~inflating
            T[late] = self.eos.temperature_at_entropy(
                self.eos.s(T_reh) * np.exp(-3.0 * (tau_raw[late] - t_match)))
            T[-1] = T_handoff
            rhoR[late] = self.eos.rho(T[late])
            H[late] = self.cosmology.H(rhoR[late])
            eps[late] = self.cosmology.epsilon(0.0, T[late] * self.eos.s(T[late]), rhoR[late])
            rhoR[np.argmin(np.abs(tau_raw - tau_exit_raw))] = rho_reh

        if np.any(T < T_handoff) or np.any(~np.isfinite(T)):
            raise Error("T out of range")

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
