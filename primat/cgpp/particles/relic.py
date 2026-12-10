"""Collisionless relic"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from ..geo import Error, Geometry, trapz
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
            if max(tail["ir_missing"], tail["uv_missing"], tail["resolution"]) > tol:
                errors.append(f"{name} IR/UV/res {tail['ir_missing']:.2e}/"
                              f"{tail['uv_missing']:.2e}/{tail['resolution']:.2e}")
    spectra.convergence = report
    if errors:
        raise Error("; ".join(errors))
    return report


def densities(a, mass: float, spectra: Spectra) -> dict:
    """observables from spectra"""
    a = np.atleast_1d(np.asarray(a, dtype=float))
    if not spectra.all_resolved():
        raise Error("unresolved spectra")
    f_T, f_L = spectra.f_T, spectra.f_L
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
    relativistic: dict | None = None
    entropy_ok: bool = False
    comoving_n_ok: bool = False
    energy_ok: bool = False

    def rho_at(self, a) -> np.ndarray:
        a = np.atleast_1d(np.asarray(a, dtype=float))
        return densities(np.maximum(a, self.a_i), self.occupations.mass, self.occupations)["rho_X"]

    def densities_at(self, a) -> dict:
        a = np.atleast_1d(np.asarray(a, dtype=float))
        return densities(np.maximum(a, self.a_i), self.occupations.mass, self.occupations)


def history(spectra: Spectra, geometry: Geometry, opts: dict | None = None) -> Relic:
    """relic history from spectra"""
    num = numerics(opts)
    check_spectrum(spectra, num)

    tau_freeze = np.concatenate([spectra.diagnostics[f"tau_freeze_{p}"] for p in POLS])
    tau_i = float(np.nanmax(tau_freeze))
    src = geometry.source
    source_free = getattr(src, "tau_source_free", None)
    if source_free is not None:
        tau_i = max(tau_i, float(source_free))
    a_i = float(np.exp(tau_i))

    a = np.exp(geometry.tau[geometry.tau >= tau_i])
    if a.size == 0:
        raise Error("no samples after freeze")

    d = densities(a, spectra.mass, spectra)
    n_com = d["n_X"] * a ** 3
    comoving_n_ok = bool(np.max(np.abs(n_com / n_com[0] - 1.0)) < 10.0 * float(num["spectral_tol"]))
    energy_ok = bool(a.size < 2 or np.all(np.diff(d["rho_X"]) <= 1e-6 * np.maximum(d["rho_X"][:-1], 1e-300)))

    entropy_ok = False
    entropy = getattr(src, "entropy_density", None)
    if entropy is not None:
        s = np.broadcast_to(np.asarray(entropy, float), geometry.tau.shape)
        conserved = s[geometry.tau >= tau_i] * a**3
        entropy_ok = bool(np.all(np.isfinite(conserved)) and
                          np.allclose(conserved / conserved[0], 1.0, rtol=1e-3))
    Y = None
    if geometry.tau_rd is not None and entropy_ok:
        Y = float(d["n_X"][-1] * geometry.H_unit ** 3 / s[-1])

    relic = Relic(
        tau=a_i / a, rho_X=d["rho_X"], P_X=d["P_X"], w_X=d["w_X"], n_X=d["n_X"],
        a_i=a_i, occupations=spectra, Y=Y, entropy_ok=entropy_ok,
        comoving_n_ok=comoving_n_ok, energy_ok=energy_ok)
    if not comoving_n_ok:
        raise Error("a^3 n_X not conserved after freeze")
    return relic


def moments(relic: Relic) -> dict:
    """zeta_lambda, <q>, <q^2>, A = m n_i"""
    sp, m = relic.occupations, relic.occupations.mass
    k, lnk = sp.k, np.log(sp.k)
    g = dict(T=2.0, L=1.0)
    w = 2.0 * sp.f_T + sp.f_L
    n_tot = float(trapz(k ** 3 * w, lnk))
    if not np.isfinite(n_tot) or n_tot <= 0.0:
        raise Error("spectrum number moment invalid")
    k_peak = float(k[np.argmax(k ** 3 * w)])
    k_mean = float(trapz(k ** 4 * w, lnk) / n_tot)
    N = {p: g[p] * trapz(k ** 3 * getattr(sp, f"f_{p}"), lnk) for p in POLS}
    out = dict(k_peak=k_peak, k_mean=k_mean, A=m * relic.n_X[0])
    for p in POLS:
        f = getattr(sp, f"f_{p}")
        out[f"zeta_{p}"] = N[p] / sum(N.values())
        for s in (1, 2):
            out[f"q{s}_{p}"] = trapz(k ** (3 + s) * f, lnk) / (k_peak ** s * trapz(k ** 3 * f, lnk))
    return out


def check_spectator(relic: Relic, geometry: Geometry, opts: dict | None = None) -> dict:
    """spectator after freeze"""
    num = numerics(opts)
    tau_i = float(np.log(relic.a_i))

    sel = geometry.tau >= tau_i
    if not np.any(sel):
        raise Error("no out region")
    tau = geometry.tau[sel]
    src = geometry.source
    # same rho in cosmology.H for warm solve
    rho_bg = np.interp(tau, np.asarray(src.tau, float),
                       np.asarray(src.rho_phi, float) + np.asarray(src.rho_R, float)) / float(geometry.H_unit) ** 4
    ratio = relic.rho_at(np.exp(tau)) / rho_bg
    i = int(np.argmax(ratio))
    result = dict(max_ratio=float(ratio[i]), tau_at_max=float(tau[i]),
                  ratio_final=float(ratio[-1]))

    relic.spectator = result
    if result["max_ratio"] > num["spectator_tol"]:
        raise Error("spectator bound exceeded")
    return result


def check_relativity(relic: Relic, a_bbn: float, opts: dict | None = None) -> dict:
    """rho_X at a_BBN from frozen spectrum"""
    num = numerics(opts)
    a = float(a_bbn)
    sp = relic.occupations
    m = float(sp.mass)
    d = densities(a, m, sp)
    rho = float(d["rho_X"][0])
    P = float(d["P_X"][0])
    w = float(d["w_X"][0])
    n = float(d["n_X"][0])

    k, lnk = sp.k, np.log(sp.k)
    occ = (2.0 * sp.f_T + sp.f_L) * k ** 3
    x = k / (a * m)   # relativistic at x >> 1
    E = m * np.sqrt(x * x + 1.0)
    d_rho = occ * E

    cut = float(num["rel_p_over_m"])
    frac_need = float(num["rel_energy_frac"])
    I = float(trapz(d_rho, lnk))
    if not np.isfinite(I) or I <= 0:
        raise Error("rho_X invalid at a_BBN")

    frac_rel = float(trapz(np.where(x >= cut, d_rho, 0.0), lnk) / I)
    frac_nr = float(trapz(np.where(x <= 1.0 / cut, d_rho, 0.0), lnk) / I)
    frac_trans = float(max(0.0, 1.0 - frac_rel - frac_nr))
    x_energy = float(trapz(d_rho * x, lnk) / I)
    # median of x from cumulative occupation weight
    n_weight = occ
    cdf = cumulative_trapezoid(n_weight, lnk, initial=0.0)
    if cdf[-1] <= 0:
        raise Error("occupation weight invalid at a_BBN")
    cdf /= cdf[-1]
    x_med = float(np.interp(0.5, cdf, x))

    if frac_rel >= frac_need: # 90 % R, 10 % NR
        state = "relativistic"
    elif frac_nr >= frac_need: # 10 % R, 90 % NR
        state = "nonrelativistic"
    else:
        state = "mixed"

    result = dict(
        state=state, a_BBN=a, mass=m, rho_X=rho, P_X=P, w_X=w, n_X=n,
        x_energy=x_energy, x_median=x_med, frac_rel=frac_rel, frac_nr=frac_nr,
        frac_trans=frac_trans, p_over_m_cut=cut, k_transition=float(a * m),
    )
    relic.relativistic = result
    return result
