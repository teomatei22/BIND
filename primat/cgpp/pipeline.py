"""Geometry build and full CGPP run"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, is_dataclass
from typing import Callable

import numpy as np

from .background.expansion import ExpansionSpec, from_table
from .background.inflation import InflationSolver
from .geo import Error, Geometry, Mpl, digest, log
from .config import numerics
from .convergence import seed_k_pivot
from .particles.dark_photon import POLS, particle
from .particles.initial import start
from .particles.modes import assemble, integrate, k_needs, spectrum
from .particles.relic import check_relativity, check_spectator, history, moments


def _ready(dp, k, g, num) -> bool:
    return all(start(dp, pol, float(kk), g, num)[0] is not None
               for pol in POLS for kk in k)


def build(source, opts=None, *, part=None, cache=None, verbose=True, required_k=None):
    """Geometry from InflationSolver, Geometry, ExpansionSpec, or to_geometry provider"""
    num = numerics(opts)
    dp = particle(part) if part is not None else None

    if isinstance(source, Geometry):
        raw = source.source if source.source is not None else source
        geo = source.in_H_exit_units() if source.has_inflation else source
        return dict(geometry=geo, background=raw, model=None, phi_i=None,
                    opts=num, solver=None)

    if isinstance(source, ExpansionSpec):
        geo, raw = from_table(source, num)
        if geo.source is None:
            geo.source = raw
        geo = geo.in_H_exit_units() if geo.has_inflation else geo
        return dict(geometry=geo, background=raw, model=None, phi_i=None,
                    opts=num, solver=None)

    if callable(getattr(source, "to_geometry", None)):
        extend = getattr(source, "extend_geometry", None)
        if required_k is not None and callable(extend):
            geo, raw = extend(num, required_k, dp)
        else:
            geo, raw = source.to_geometry(num)
        if geo.source is None and raw is not geo:
            geo.source = raw
        geo = geo.in_H_exit_units() if geo.has_inflation else geo
        return dict(geometry=geo, background=raw, model=None, phi_i=None,
                    opts=num, solver=None)

    solver: InflationSolver = source
    if opts is not None:
        solver.num = num
    t0 = time.time()
    auto_start = solver.spec.phi_i is None
    phi_i = solver.resolve_phi_i(solver.spec.phi_i)

    key = (("bg", type(solver).__name__, digest(asdict(solver.spec)), float(phi_i), digest(num))
           if is_dataclass(solver.spec) else None)
    if cache is not None and key is not None and key in cache:
        geo, bg = cache[key]
    else:
        geo, bg = solver.evolve(phi_i=phi_i)
        geo = geo.in_H_exit_units()
        if cache is not None and key is not None:
            cache[key] = (geo, bg)
    if auto_start and not geo.has_inflation:
        raise Error("auto phi_i requires inflationary exit")
    (log.info if verbose else log.debug)(
             "background %s/%s phi_i/Mpl=%.4g H_exit=%.4g GeV tau_rd=%s stop=%s (%.1fs)",
             type(solver).__name__, type(solver.spec).__name__, phi_i / Mpl, geo.H_unit,
             "-" if geo.tau_rd is None else f"{geo.tau_rd:.2f}", bg.stop, time.time() - t0)
    return dict(background=bg, geometry=geo, model=solver.spec, phi_i=phi_i,
                opts=num, solver=solver)


def converge_k(solver: InflationSolver, dp, bg, num, progress):
    """extend and refine ln k until frozen-spectrum moments converge"""
    tol = float(num["spectral_tol"])
    geo = bg["geometry"]
    k0 = seed_k_pivot(geo, dp.mass)
    n_per_efold = max(2, math.ceil(float(num["k_per_efold"])))
    h = 1.0 / n_per_efold
    l0 = math.log(k0)
    lo, hi = -n_per_efold, n_per_efold
    memo, geo_hash = {}, geo.hash
    for _ in range(70):
        lnk = l0 + h * np.arange(lo, hi + 1)
        k = np.exp(lnk)
        if not _ready(dp, k, geo, num):
            bg = solver.extend_background(bg, k, dp, num)
            geo = bg["geometry"]
            if geo.hash != geo_hash:
                memo = {}
                geo_hash = geo.hash
                k0 = seed_k_pivot(geo, dp.mass)
                l0 = math.log(k0)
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
            status = {str(s) for pol in POLS for s in sp.diagnostics[f"status_{pol}"]}
            if status & {"unresolved_out", "short_plateau"}:
                raise Error(f"modes have not frozen by {float(geo.source.T[-1]) * 1e3:g} MeV")
            if status & {"integration_failed"}:
                raise Error(f"mode integration failed on k in [{k[0]:.3g}, {k[-1]:.3g}]")
            return sp, bg
        need_ir, need_uv, refine = k_needs(sp, tol)
        log.debug("k-grid [%.3g, %.3g] n=%d IR=%s UV=%s refine=%s",
                  k[0], k[-1], len(k), need_ir, need_uv, refine)
        if not (need_ir or need_uv or refine):
            return sp, bg
        if refine:
            h, lo, hi = h / 2, 2 * lo, 2 * hi
        if need_ir:
            lo -= math.ceil(1.0 / h)
        if need_uv:
            hi += math.ceil(1.0 / h)
    raise Error("no IR/UV convergence")


def run(source, part, *, opts=None, cache=None, progress: Callable | None = None):
    from .convergence import check_initialization

    dp = particle(part)
    bg = build(source, opts, part=dp, cache=cache)
    solver = bg["solver"]
    geo, num = bg["geometry"], bg["opts"]
    initialization = check_initialization(source, dp, built=bg)
    log.info("initialization %d modes k=[%.3g, %.3g] latest out=%.3g",
             initialization["modes"], initialization["k_min"],
             initialization["k_max"], initialization["latest_out"])

    t0 = time.time()
    if dp.k is None:
        spectra, bg = converge_k(solver, dp, bg, num, progress)
        geo = bg["geometry"]
        solver = bg["solver"]
    else:
        spectra = spectrum(geo, dp, num, cache=cache)
    relic = history(spectra, geo, num)

    raw = bg["background"]
    if solver is not None:
        geo, raw = solver.after_relic(geo, relic)
        bg = dict(bg, geometry=geo, background=raw)

    conv = spectra.convergence
    tail = max(max(v["ir_missing"], v["uv_missing"])
               for k, v in conv.items() if k.endswith("_number") and isinstance(v, dict))
    node_keys = [f"output_nodes_{pol}" for pol in POLS]
    if all(k in spectra.diagnostics for k in node_keys):
        output_nodes = np.concatenate([spectra.diagnostics[k] for k in node_keys])
        log.info("spectrum k=[%.3g, %.3g] n=%d; geometry nodes=%d; "
                 "mode output nodes=%d-%d per mode, %d total; max tail %.1e (%.1fs)",
                 spectra.k[0], spectra.k[-1], len(spectra.k), len(geo.tau),
                 output_nodes.min(), output_nodes.max(), output_nodes.sum(),
                 tail, time.time() - t0)
    else:
        log.info("spectrum k=[%.3g, %.3g] n=%d; geometry nodes=%d; max tail %.1e (%.1fs)",
                 spectra.k[0], spectra.k[-1], len(spectra.k), len(geo.tau),
                 tail, time.time() - t0)

    spect = check_spectator(relic, geo, num)
    mom = moments(relic)
    Y = relic.Y
    if Y is None:
        log.info("yield unavailable: no conserved entropy density")
    a_bbn = float(np.exp(geo.tau_final))
    rel = check_relativity(relic, a_bbn, num)

    handoff = None
    if solver is not None:
        handoff = solver.primat_handoff(geo, raw, relic, rel)

    log.info("relic a_i=%.4g w_X=%.3g state=%s <p>/m=%.3g k_peak=%.3g "
             "zeta_L=%s Y=%s spectator=%.2e",
             relic.a_i, rel["w_X"], rel["state"], rel["x_energy"], mom["k_peak"],
             "-" if "zeta_L" not in mom else f"{mom['zeta_L']:.4f}",
             "-" if Y is None else f"{Y:.3e}", spect["max_ratio"])
    return {**bg, "occupations": spectra, "relic": relic, "particle": dp,
            "spectator": spect, "moments": mom, "Y": Y, "relativity": rel,
            "initialization": initialization, "handoff": handoff}
