"""Mode evolution -> Spectra"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geo import Error, Geometry, digest, log, trapz
from ..config import numerics
from . import initial as ini
from .dark_photon import POLS, particle
from .numba_helpers import _pack_grids


def bogoliubov(U: complex, P: complex,
              k: float, omega: float, omega_prime: float):
    A = U / np.sqrt(2 * k)
    A_prime = P * np.sqrt(k / 2)
    out_amplitude = 1 / np.sqrt(2 * omega)
    omega_wkb = omega_prime / (2 * omega)

    alpha = -1j * out_amplitude * (A * (-omega_wkb + 1j * omega) - A_prime)
    beta = -1j * out_amplitude * (A_prime + (omega_wkb + 1j * omega) * A)
    return alpha, beta

@dataclass
class ModeResult:
    pol: str
    k: float
    status: str
    f: float = float("nan")
    alpha: complex = complex("nan")
    beta: complex = complex("nan")
    tau_start: float = float("nan")
    tau1: float = float("nan")
    tau_freeze: float = float("nan")
    wronskian_res: float = float("nan")
    output_nodes: int = 0


def evolve_modes(geometry, part, pols, ks, y0, *, grids, rtol=1e-10, atol=1e-13):
    dp = particle(part)
    tau_s, n_nodes = _pack_grids(grids)
    pols = np.asarray(pols, dtype=np.int64)
    ks = np.asarray(ks, dtype=np.float64)
    y0 = np.asarray(y0, dtype=np.float64)
    y_s, ok = dp.integrate(geometry, pols, ks, y0, tau_s, n_nodes, rtol, atol)
    return tau_s, y_s, ok


def _solve_jobs(dp, geometry, num, jobs, out, *, retry_unstable=False):
    if not jobs:
        return []
    tau_s, y_s, ok = evolve_modes(
        geometry, dp, [job["ip"] for job in jobs],
        [job["k"] for job in jobs], [job["y0"] for job in jobs],
        grids=[job["grid"] for job in jobs],
        rtol=num["mode_rtol"], atol=num["mode_atol"])
    retry = []
    for i, job in enumerate(jobs):
        pol, k = job["pol"], job["k"]
        if not ok[i]:
            result = ModeResult(pol, k, "integration_failed",
                                tau_start=job["tau0"], tau1=job["tau1"])
        else:
            n = len(job["grid"])
            times = tau_s[i, :n]
            selected = times + 1e-12 >= job["tau1"]
            result = conclude(pol, k, dp, geometry, num, times[selected],
                              y_s[i, :, :n][:, selected], job["tau0"], job["tau1"])
            result.output_nodes = n
            if (retry_unstable and result.status == "out_not_stable"
                    and job["tend"] < geometry.tau_final - 1e-12):
                grid = geometry.tau[geometry.tau >= job["tau0"]]
                retry.append({**job, "grid": grid, "tend": geometry.tau_final})
        out[job["key"]][pol] = result
    return retry


def integrate(dp, geometry, num, items):
    out = {key: {} for key, _ in items}
    jobs = []
    nplat = int(num["plateau_samples"])
    for key, kk in items:
        for ip, pol in enumerate(POLS):
            tau0, st = ini.start(dp, pol, kk, geometry, num)
            if tau0 is None:
                out[key][pol] = ModeResult(pol, kk, st)
                continue
            tau1, ost = ini.find_out(dp, pol, kk, geometry, tau0, num)
            if tau1 is None:
                out[key][pol] = ModeResult(pol, kk, ost, tau_start=tau0)
                continue
            after = geometry.tau[geometry.tau + 1e-12 >= float(tau1)]
            if after.size < nplat:
                out[key][pol] = ModeResult(
                    pol, kk, "short_plateau", tau_start=tau0, tau1=tau1)
                continue
            # try early plateau, extend to tau_final if unstable
            tend = float(after[min(2 * nplat, after.size) - 1])
            grid = geometry.tau[(geometry.tau >= tau0) & (geometry.tau <= tend)]
            jobs.append(dict(
                key=key, pol=pol, ip=ip, k=float(kk), tau0=float(tau0),
                tau1=float(tau1), grid=grid, tend=tend,
                y0=ini.initial_state(dp, pol, float(kk), float(tau0), geometry)))
    retry = _solve_jobs(dp, geometry, num, jobs, out, retry_unstable=True)
    _solve_jobs(dp, geometry, num, retry, out)
    return out


def mode(pol: str, k: float, geometry: Geometry, part, opts: dict | None = None) -> ModeResult:
    dp = particle(part)
    num = numerics(opts)
    return integrate(dp, geometry, num, [(0, float(k))])[0][pol]


def conclude(pol, k, dp, geometry, num, tau, y, tau0, tau1):
    """occupation from resolved plateau"""
    tau = np.asarray(tau, float)
    y = np.asarray(y, float)
    nplat = int(num["plateau_samples"])
    if tau.size < nplat or float(tau[-1]) <= float(tau0):
        return ModeResult(pol, k, "short_plateau", tau_start=tau0, tau1=tau1)
    U = y[0] + 1j * y[1]
    P = y[2] + 1j * y[3]
    H, eps, eps_tau = geometry.eval(tau)
    omega2, omega2_tau = dp.omega2(pol, k, tau, H, eps, eps_tau)
    if np.any(omega2 <= 0) or not np.all(np.isfinite(omega2)):
        return ModeResult(pol, k, "invalid_out_freq", tau_start=tau0, tau1=tau1)
    omega = np.sqrt(omega2)
    omega_prime = np.exp(tau) * H * omega2_tau / (2 * omega)
    alpha, beta = bogoliubov(U, P, k, omega, omega_prime)
    f_lambda = np.abs(beta) ** 2
    # W[u,u*]=i => |alpha|^2-|beta|^2=1.
    wr_can = np.abs(U * np.conj(P) - P * np.conj(U) - 2j) / 2.0
    scale = np.maximum(1.0, np.abs(U) * np.abs(P))
    atol = float(num["plateau_atol"])
    rtol = float(num["plateau_rtol"])

    # earliest nplat with stable f_lambda
    i_end = None
    for j in range(nplat - 1, tau.size):
        i0 = j - nplat + 1
        fwin = f_lambda[i0:j + 1]
        fref = float(fwin[-1])
        budget = atol + rtol * fref
        if float(np.max(np.abs(fwin - fref))) <= budget:
            i_end = j
            break
    if i_end is None:
        i0 = tau.size - nplat
        wr = float(np.max(wr_can[i0:]))
        return ModeResult(
            pol, k, "out_not_stable", f=float(f_lambda[-1]),
            alpha=complex(alpha[-1]), beta=complex(beta[-1]),
            tau_start=tau0, tau1=tau1, tau_freeze=float(tau[-1]),
            wronskian_res=wr)

    i0 = i_end - nplat + 1
    sl = slice(i0, i_end + 1)
    wr = float(np.max(wr_can[sl]))
    wr_rel = float(np.max(wr_can[sl] / scale[sl]))
    f = float(f_lambda[i_end])
    # beta smaller than mode solver relative error is unresolved
    if f <= float(num["mode_rtol"]) ** 2:
        f = 0.0
    result = ModeResult(
        pol, k, "ok", f=f, alpha=complex(alpha[i_end]), beta=complex(beta[i_end]),
        tau_start=tau0, tau1=tau1, tau_freeze=float(tau[i_end]),
        wronskian_res=wr)
    if wr_rel > 1e-6:
        result.status = "wronskian_violation"
    return result


@dataclass
class Spectra:
    k: np.ndarray
    f_T: np.ndarray
    f_L: np.ndarray
    alpha_T: np.ndarray
    beta_T: np.ndarray
    alpha_L: np.ndarray
    beta_L: np.ndarray
    diagnostics: dict
    mass: float = float("nan")
    convergence: dict | None = None

    def all_resolved(self) -> bool:
        return all(np.all(self.diagnostics[f"status_{p}"] == "ok") for p in POLS)


def assemble(k, results: dict, mass: float) -> Spectra:
    """{pol: [ModeResult]} on k -> Spectra"""
    def arr(pol, attr, dtype=float):
        return np.array([getattr(r, attr) for r in results[pol]], dtype=dtype)

    diag = {}
    for pol in POLS:
        for attr in ("tau_start", "tau1", "tau_freeze", "wronskian_res", "output_nodes"):
            diag[f"{attr}_{pol}"] = arr(pol, attr, int if attr == "output_nodes" else float)
        diag[f"status_{pol}"] = arr(pol, "status", str)
    return Spectra(
        k=np.array(k, dtype=float),
        f_T=arr("T", "f"), f_L=arr("L", "f"),
        alpha_T=arr("T", "alpha", complex), beta_T=arr("T", "beta", complex),
        alpha_L=arr("L", "alpha", complex), beta_L=arr("L", "beta", complex),
        diagnostics=diag, mass=mass,
    )


def spectrum(geometry: Geometry, part, opts: dict | None = None, *, cache: dict | None = None) -> Spectra:
    dp = particle(part)
    num = numerics(opts)
    k = dp.k
    
    cache_key = getattr(dp, "cache_key", None)
    key = None
    if cache is not None and callable(cache_key):
        mode_keys = ("mode_rtol", "mode_atol", "inout_tol",
                     "plateau_samples", "plateau_atol", "plateau_rtol")
        key = ("spectrum", geometry.hash, type(dp), cache_key(), digest(k),
               tuple(num[name] for name in mode_keys))
    if key is not None and key in cache:
        return cache[key]

    got = integrate(dp, geometry, num, [(i, float(kk)) for i, kk in enumerate(k)])
    results = {pol: [got[i][pol] for i in range(len(k))] for pol in POLS}
    spectra = assemble(k, results, dp.mass)
    if key is not None:
        cache[key] = spectra

    return spectra


def tails_check(spectra: Spectra) -> dict:
    """IR/UV for each polarization's number and first two momentum moments"""
    k = spectra.k
    lnk = np.log(k)  # dlnk for k^3, k^4, k^5 moments
    out = {}
    for pol in POLS:
        f = getattr(spectra, f"f_{pol}")
        f = np.where(np.isfinite(f) & (f >= 0), f, 0.0)
        for name, p in (("number", 3), ("energy_rel", 4), ("energy_nr", 5)):
            y = k ** p * f
            total = float(trapz(y, lnk))
            tc = dict(total=total, ir_missing=np.inf, uv_missing=np.inf,
                      ir_slope=0.0, uv_slope=0.0, resolution=np.inf, uv_noise=False)
            out[f"{pol}_{name}"] = tc
            if not np.any(y):
                tc.update(ir_missing=0.0, uv_missing=0.0, resolution=0.0)
                continue
            if total <= 0:
                continue
            tc["resolution"] = abs(float(np.trapezoid(y, lnk)) - total) / total
            n = min(4, len(y) // 2)
            positive = np.flatnonzero(np.isfinite(y) & (y > 0))
            for side in ("ir", "uv"):
                idx = positive[:n] if side == "ir" else positive[-n:]
                if len(idx) < 2:
                    continue
                x, yy = lnk[idx], y[idx]
                slope = float(np.polyfit(x, np.log(yy), 1)[0])
                tc[f"{side}_slope"] = slope
                if side == "uv" and idx[-1] < len(y) - 2:
                    # occupations below precision
                    tc["uv_missing"] = 0.0
                    continue
                edge = yy[0] if side == "ir" else yy[-1]
                tc[f"{side}_missing"] = 0.0 if edge <= 0 else float(edge / abs(slope) / total)
    return out

def k_needs(spectra: Spectra, tol: float) -> tuple[bool, bool, bool]:
    """decides which edges need more ln k interval"""
    tails = tails_check(spectra).values()
    need_ir = need_uv = refine = False
    for tail in tails:
        need_ir |= tail["ir_missing"] > tol
        need_uv |= tail["uv_missing"] > tol
        refine |= tail["resolution"] > tol
    return need_ir, need_uv, refine and not (need_ir or need_uv)


def moment_totals(spectra: Spectra) -> dict:
    """integrate k^3, k^4, k^5 for 2f_T+f_L resolved modes"""
    lnk = np.log(spectra.k)
    ok = np.ones(len(spectra.k), dtype=bool)
    for pol in POLS:
        ok &= spectra.diagnostics[f"status_{pol}"] == "ok"
    if not np.any(ok):
        return {n: 0.0 for n in ("number", "energy_rel", "energy_nr")}
    k, w = spectra.k[ok], (2 * spectra.f_T + spectra.f_L)[ok]
    lnk = np.log(k)
    return {
        "number": float(trapz(k ** 3 * w, lnk)),
        "energy_rel": float(trapz(k ** 4 * w, lnk)),
        "energy_nr": float(trapz(k ** 5 * w, lnk)),
    }
