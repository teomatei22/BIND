"""Collisionless relic"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geo import Error, Geometry, log, trapz
from .dark_photon import POLS
from ..config import numerics
from .modes import Spectra, tails_check


def check_spectrum(spectra: Spectra, opts: dict | None = None) -> dict:
    """resolved modes and converged momentum integrals"""
    tol = float(numerics(opts)["spectral_tol"])
    errors, report = [], {}
    for pol in POLS:
        status = spectra.diagnostics[f"status_{pol}"]
        bad = status != "ok"
        wrmax = float(np.nanmax(spectra.diagnostics[f"wronskian_res_{pol}"]))
        report[f"max_wronskian_res_{pol}"] = wrmax
        if np.any(bad):
            errors.append(f"{pol}: {int(bad.sum())} unresolved {sorted(set(status[bad]))} "
                          f"max wronskian {wrmax:.3e}")
    if not errors:
        for name, tail in tails_check(spectra).items():
            report[name] = tail
            if tail["uv_noise"]:
                errors.append(f"{name}: UV edge noise")
            elif max(tail["ir_missing"], tail["uv_missing"], tail["resolution"]) > tol:
                errors.append(f"{name} IR/UV/res {tail['ir_missing']:.2e}/"
                              f"{tail['uv_missing']:.2e}/{tail['resolution']:.2e}")
    spectra.convergence = report
    if errors:
        raise Error("; ".join(errors))
    return report


def densities(a, mass: float, spectra: Spectra) -> dict:
    """observables from spectra"""
    a = np.atleast_1d(np.asarray(a, dtype=float))
    if np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise Error("bad a")
    if not spectra.all_resolved():
        raise Error("unresolved spectra")

    f_T, f_L = spectra.f_T, spectra.f_L
    if any(not np.all(np.isfinite(f)) or np.any(f < 0) for f in (f_T, f_L)):
        raise Error("bad f")

    k, lnk = spectra.k, np.log(spectra.k)
    p = k[None, :] / a[:, None]
    E = np.sqrt(p * p + mass * mass)
    w = (2 * f_T + f_L) * k ** 3
    pref = 1 / (2 * np.pi ** 2 * a ** 3)

    n = pref * trapz(w, lnk)
    rho = pref * trapz(w[None, :] * E, lnk, axis=1)
    P = pref * trapz(w[None, :] * p * p / (3.0 * E), lnk, axis=1)
    if np.any(rho <= 0):
        raise Error("rho <= 0")
    return dict(a=a, n_X=n, rho_X=rho, P_X=P, w_X=P / rho)


@dataclass
class Relic:
    tau: np.ndarray  
    rho_X: np.ndarray
    P_X: np.ndarray
    w_X: np.ndarray
    n_X: np.ndarray
    a_i: float
    occupations: Spectra
    Y: float | None = None
    spectator: dict | None = None
    entropy_ok: bool = False
    comoving_n_ok: bool = False
    energy_ok: bool = False

    def rho_at(self, a) -> np.ndarray:
        a = np.atleast_1d(np.asarray(a, dtype=float))
        if np.any(a < self.a_i * (1.0 - 1e-12)):
            raise Error("a < a_i")
        return densities(np.maximum(a, self.a_i), self.occupations.mass, self.occupations)["rho_X"]


def history(spectra: Spectra, geometry: Geometry, opts: dict | None = None) -> Relic:
    """relic history from spectra"""
    num = numerics(opts)
    check_spectrum(spectra, num)

    tau_freeze = np.concatenate([spectra.diagnostics[f"tau_freeze_{p}"] for p in POLS])
    if not np.all(np.isfinite(tau_freeze)):
        raise Error("bad tau_freeze")
    tau_i = float(np.nanmax(tau_freeze))
    a_i = float(np.exp(tau_i))

    a = np.exp(geometry.tau[geometry.tau >= tau_i])
    if a.size == 0:
        raise Error("no samples after freeze")

    d = densities(a, spectra.mass, spectra)
    n_com = d["n_X"] * a ** 3
    comoving_n_ok = bool(np.max(np.abs(n_com / n_com[0] - 1.0))
                         < 10.0 * float(num["spectral_tol"]))
    # free-streaming: rho should not increase after freeze
    energy_ok = bool(a.size < 2 or np.all(np.diff(d["rho_X"])
                     <= 1e-6 * np.maximum(d["rho_X"][:-1], 1e-300)))

    entropy_ok = True
    src = geometry.source
    if src is not None and hasattr(src, "Q") and hasattr(src, "rho_R") and hasattr(src, "phi_dot"):
        sel = geometry.tau >= tau_i
        Gam = np.asarray(src.Q[sel], float) * 3.0 * geometry.H[sel]
        phidot = np.asarray(src.phi_dot[sel], float)
        rhoR = np.asarray(src.rho_R[sel], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            inj = 3.0 * Gam * phidot ** 2 / (4.0 * geometry.H[sel] * rhoR)
        if not np.all(np.isfinite(inj)) or np.any(inj < 0):
            raise Error("invalid entropy injection history")
        rem = float(trapz(inj, geometry.tau[sel]))
        entropy_ok = rem <= float(num["injection_tol"]) * max(
            float(geometry.tau_final - tau_i), 1e-12)

    Y = None
    if geometry.tau_rd is not None and entropy_ok and src is not None:
        entropy = getattr(src, "entropy_density", None)
        if entropy is not None:
            s_final = float(np.ravel(entropy)[-1])
            if not np.isfinite(s_final) or s_final <= 0:
                raise Error("invalid entropy density")
            Y = float(d["n_X"][-1] * geometry.H_unit ** 3 / s_final)

    relic = Relic(
        tau=a_i / a, rho_X=d["rho_X"], P_X=d["P_X"], w_X=d["w_X"], n_X=d["n_X"],
        a_i=a_i, occupations=spectra, Y=Y, entropy_ok=entropy_ok,
        comoving_n_ok=comoving_n_ok, energy_ok=energy_ok)
    if not comoving_n_ok:
        raise Error("a^3 n_X not conserved after freeze")
    return relic


def moments(relic: Relic, k_star: float) -> dict:
    """zeta_lambda, <q>, <q^2>, r_b, A=m n_i"""
    sp, m = relic.occupations, relic.occupations.mass
    k, lnk = sp.k, np.log(sp.k)
    g = dict(T=2.0, L=1.0)
    N = {p: g[p] * trapz(k ** 3 * getattr(sp, f"f_{p}"), lnk) for p in POLS}
    out = dict(k_star=k_star, r_b=k_star / (relic.a_i * m),
               A=m * relic.n_X[0])
    for p in POLS:
        f = getattr(sp, f"f_{p}")
        out[f"zeta_{p}"] = N[p] / sum(N.values())
        for s in (1, 2):
            out[f"q{s}_{p}"] = trapz(k ** (3 + s) * f, lnk) / (k_star ** s * trapz(k ** 3 * f, lnk))
    return out


def check_spectator(relic: Relic, geometry: Geometry, opts: dict | None = None) -> dict:
    """spectator after freeze"""
    num = numerics(opts)
    sp = relic.occupations
    starts = np.concatenate([sp.diagnostics[f"tau_start_{p}"] for p in POLS])
    tau0 = float(np.nanmin(starts))
    tau_i = float(np.log(relic.a_i))

    sel = geometry.tau >= tau_i
    if not np.any(sel):
        raise Error("no out region")
    tau = geometry.tau[sel]
    ratio = relic.rho_at(np.exp(tau)) / (3.0 * geometry.Mpl ** 2 * geometry.H[sel] ** 2)
    i = int(np.argmax(ratio))
    result = dict(max_ratio=float(ratio[i]), tau_at_max=float(tau[i]),
                  ratio_final=float(ratio[-1]), max_ratio_prod=0.0)

    prod_m = (geometry.tau >= tau0) & (geometry.tau <= tau_i)
    if np.any(prod_m):
        a = np.exp(geometry.tau[prod_m])
        rho_env = float(sp.mass) * float(relic.n_X[0]) * (relic.a_i / a) ** 3
        rat = rho_env / (3.0 * geometry.Mpl ** 2 * geometry.H[prod_m] ** 2)
        result["max_ratio_prod"] = float(np.max(rat))

    relic.spectator = result
    # hard fail on post-freeze energy
    if result["max_ratio"] > num["spectator_tol"]:
        raise Error("spectator bound exceeded")
    if result["max_ratio_prod"] > num["spectator_tol"]:
        log.warning("rho_env/rho_crit spectator %.3e > tol", result["max_ratio_prod"])
    return result
