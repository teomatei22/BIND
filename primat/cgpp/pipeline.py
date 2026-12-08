"""Geometry build and full CGPP run"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, is_dataclass
from typing import Callable

import numpy as np

from .background.expansion import ExpansionSpec, from_table
from .background.warm import WarmPhysics, WarmSolver
from .geo import Error, Geometry, Mpl, digest, log
from .config import numerics
from .convergence import seed_k_grid
from .particles.dark_photon import POLS, particle
from .particles.initial import start
from .particles.modes import (
    assemble, integrate, k_needs, moment_totals, spectrum,
)
from .particles.relic import check_spectator, history, moments


def k_mass(geo, m: float) -> float | None:
    """first decreasing H=m crossing after exit"""
    sel = geo.tau >= (geo.tau_exit if geo.tau_exit is not None else geo.tau_start)
    tau, lnH = geo.tau[sel], geo.lnH[sel]
    target = math.log(m)
    for i in range(len(tau) - 1):
        if lnH[i] >= target >= lnH[i + 1] and lnH[i] != lnH[i + 1]:
            crossing = tau[i] + (target - lnH[i]) * (tau[i + 1] - tau[i]) / (lnH[i + 1] - lnH[i])
            return float(math.exp(crossing) * m)
    return None


def _reference_k(dp, geo):
    if dp is None:
        return None
    reference = getattr(dp, "reference_k", None)
    value = reference(geo) if callable(reference) else k_mass(geo, dp.mass)
    if value is not None and (not np.isfinite(value) or value <= 0):
        raise Error("reference momentum must be positive and finite")
    return value


def _ready(dp, k, g, num) -> bool:
    return all(start(dp, pol, float(kk), g, num)[0] is not None
               for pol in POLS for kk in k)


def build(background, opts=None, *, part=None, cache=None, verbose=True, required_k=None):
    """Geometry from table, model, or geometry provider"""
    num = numerics(opts)
    dp = particle(part) if part is not None else None
    if isinstance(background, (Geometry, ExpansionSpec)) or callable(getattr(background, "to_geometry", None)):
        if isinstance(background, Geometry):
            geo = background
            raw = background.source if background.source is not None else background
        elif isinstance(background, ExpansionSpec):
            geo, raw = from_table(background, num)
        else:
            extend = getattr(background, "extend_geometry", None)
            if required_k is not None and callable(extend):
                geo, raw = extend(num, required_k, dp)
            else:
                geo, raw = background.to_geometry(num)
        if geo.source is None and raw is not geo:
            geo.source = raw
        geo = geo.in_H_exit_units() if geo.has_inflation else geo
        k_star = _reference_k(dp, geo)
        N_star = geo.N_exit(k_star) if k_star is not None else None
        return dict(geometry=geo, background=raw, model=None, phi_i=None, N_star=N_star,
                    k_star=k_star, opts=num)

    t0 = time.time()
    w = WarmSolver(background, num)

    phi_i = background.phi_i
    auto_start = phi_i is None
    if phi_i is None:
        trial_phi = w.find_phi_i()
        geo_trial = w.evolve(phi_i=trial_phi)[0].in_H_exit_units()
        k_star = _reference_k(dp, geo_trial)
        if k_star is None:
            raise Error("H = m not on Geometry for k_*")
        k = required_k if required_k is not None else (dp.k if dp.k is not None else seed_k_grid(k_star, num))
        phi_i = w.find_phi_i(lambda g: _ready(dp, k, g, num))

    key = (("bg", digest(asdict(background)), float(phi_i), digest(num))
           if is_dataclass(background) else None)
    if cache is not None and key is not None and key in cache:
        geo, bg = cache[key]
    else:
        geo, bg = w.evolve(phi_i=phi_i)
        geo = geo.in_H_exit_units()
        if cache is not None and key is not None:
            cache[key] = (geo, bg)
    k_star = _reference_k(dp, geo)
    N_star = geo.N_exit(k_star) if k_star is not None else None
    if auto_start and N_star is None:
        raise Error("reference momentum has no inflationary horizon exit")
    (log.info if verbose else log.debug)(
             "background %s phi_i/Mpl=%.4g N*=%s H_exit=%.4g GeV tau_rd=%s stop=%s (%.1fs)",
             type(background).__name__, phi_i / Mpl,
             "-" if N_star is None else f"{N_star:.3f}", geo.H_unit,
             "-" if geo.tau_rd is None else f"{geo.tau_rd:.2f}", bg.stop, time.time() - t0)
    return dict(background=bg, geometry=geo, model=background, phi_i=phi_i,
                N_star=N_star, k_star=k_star, opts=num)


def _converge_k(background, dp, bg, num, cache, progress):
    """extend / refine ln k until IR/UV and successive-grid moments agree"""
    tol = float(num["spectral_tol"])
    if bg["k_star"] is None:
        raise Error("k-grid needs k_*")
    # successive densities: 2, 4, 8, 16 modes per e-fold
    dens = [float(num["k_per_efold"]) * (2 ** i) for i in range(4)]
    dens = sorted(set(max(2.0, d) for d in dens))
    prev_mom = None
    sp = None
    for dens_i in dens:
        n_per_efold = max(2, math.ceil(dens_i))
        h = 1.0 / n_per_efold
        l0 = math.log(bg["k_star"])
        lo, hi = -n_per_efold, n_per_efold
        memo, geo = {}, bg["geometry"]
        geo_hash = geo.hash
        for _ in range(70):
            lnk = l0 + h * np.arange(lo, hi + 1)
            k = np.exp(lnk)
            if not _ready(dp, k, geo, num):
                bg = build(background, num, part=dp, cache=cache,
                           verbose=False, required_k=k)
                geo = bg["geometry"]
                if not _ready(dp, k, geo, num):
                    raise Error("vacuum start unresolved after extending background")
                if geo.hash != geo_hash:
                    memo = {}
                    geo_hash = geo.hash
                    if bg["k_star"] is not None:
                        l0 = math.log(bg["k_star"])
                        lnk = l0 + h * np.arange(lo, hi + 1)
                        k = np.exp(lnk)
            missing = [(round(float(lnk[i]), 9), float(k[i]))
                       for i in range(len(k)) if round(float(lnk[i]), 9) not in memo]
            if missing:
                memo.update(integrate(dp, geo, num, missing))
                if progress is not None:
                    progress("k", len(memo), len(k))
            sp = assemble(k, {pol: [memo[round(float(l), 9)][pol] for l in lnk]
                              for pol in POLS}, dp.mass)
            if not sp.all_resolved():
                return sp, bg
            d_ir, d_uv, refine = k_needs(sp, tol)
            log.debug("k-grid dens=%.3g [%.3g, %.3g] n=%d +IR %.2f +UV %.2f refine=%s",
                      dens_i, k[0], k[-1], len(k), d_ir, d_uv, refine)
            if d_ir or d_uv or refine:
                if refine:
                    h, lo, hi = h / 2, 2 * lo, 2 * hi
                lo -= math.ceil(min(d_ir, 1.0) / h)
                hi += math.ceil(min(d_uv, 1.0) / h)
                continue
            # tails OK at this density, compare moments to previous density
            mom = moment_totals(sp)
            if prev_mom is not None:
                agree = True
                for name, val in mom.items():
                    ref = max(abs(prev_mom[name]), abs(val), 1e-300)
                    if abs(val - prev_mom[name]) / ref > tol:
                        agree = False
                        break
                if agree:
                    return sp, bg
            prev_mom = mom
            break
        else:
            raise Error("no IR/UV convergence")
    if sp is None:
        raise Error("k-grid empty")
    return sp, bg


def run(background, part, *, opts=None, cache=None, progress: Callable | None = None):
    from .convergence import check_initialization

    dp = particle(part)
    bg = build(background, opts, part=dp, cache=cache)
    geo, num = bg["geometry"], bg["opts"]
    initialization = check_initialization(background, dp, built=bg)
    log.info("initialization %d modes k=[%.3g, %.3g] latest out=%.3g",
             initialization["modes"], initialization["k_min"],
             initialization["k_max"], initialization["latest_out"])

    t0 = time.time()
    if dp.k is None:
        spectra, bg = _converge_k(background, dp, bg, num, cache, progress)
        geo = bg["geometry"]
        if bg.get("k_star") is not None:
            bg["N_star"] = geo.N_exit(bg["k_star"])
    else:
        spectra = spectrum(geo, dp, num, cache=cache)
    relic = history(spectra, geo, num)
    conv = spectra.convergence
    tail = max(max(v["ir_missing"], v["uv_missing"])
               for k, v in conv.items() if k.endswith("_number") and isinstance(v, dict))
    output_nodes = np.concatenate([spectra.diagnostics[f"output_nodes_{pol}"] for pol in POLS])
    log.info("spectrum k=[%.3g, %.3g] n=%d; geometry nodes=%d; "
             "mode output nodes=%d-%d per mode, %d total; max tail %.1e (%.1fs)",
             spectra.k[0], spectra.k[-1], len(spectra.k), len(geo.tau),
             output_nodes.min(), output_nodes.max(), output_nodes.sum(),
             tail, time.time() - t0)

    spect = check_spectator(relic, geo, num)
    mom = moments(relic, bg["k_star"]) if bg["k_star"] is not None else {}
    Y = relic.Y
    if Y is None:
        log.info("yield unavailable: no conserved entropy density")
    log.info("relic a_i=%.4g w_X=%.3g zeta_L=%s r_b=%s Y=%s spectator=%.2e",
             relic.a_i, relic.w_X[-1],
             "-" if "zeta_L" not in mom else f"{mom['zeta_L']:.4f}",
             "-" if "r_b" not in mom else f"{mom['r_b']:.3g}",
             "-" if Y is None else f"{Y:.3e}", spect["max_ratio"])
    return {**bg, "occupations": spectra, "relic": relic, "particle": dp,
            "spectator": spect, "moments": mom, "Y": Y,
            "initialization": initialization}
