"""Initialization and numerical convergence checks for CGPP runs"""
from __future__ import annotations

import math
import numpy as np

from .config import numerics
from .geo import Error, Geometry, trapz
from .background.expansion import ExpansionSpec
from .particles.dark_photon import POLS, particle
from .particles.initial import find_out, start
from .particles.modes import integrate, moment_totals


def seed_k_grid(k_star, num):
    """one e-fold on either side of k_star at the requested log-k density"""
    n = max(2, math.ceil(float(num["k_per_efold"])))
    return float(k_star) * np.exp(np.arange(-n, n + 1) / n)


def check_initialization(background, part, opts=None, *, built=None):
    """vacuum starts and adiabatic out regions"""
    from .pipeline import build

    dp = particle(part)
    bg = build(background, opts, part=dp, verbose=False) if built is None else built
    geo, num = bg["geometry"], bg["opts"]
    if dp.k is None:
        k_star = bg["k_star"]
        if k_star is None:
            raise Error("initialization needs a momentum grid")
        k = seed_k_grid(k_star, num)
    else:
        k = dp.k
    starts, ends = [], []
    for kk in k:
        for pol in POLS:
            tau0, status = start(dp, pol, float(kk), geo, num)
            if tau0 is None:
                raise Error(f"{pol} k={kk:.3g}: {status}")
            tau_out, status = find_out(dp, pol, float(kk), geo, tau0, num)
            if tau_out is None:
                raise Error(f"{pol} k={kk:.3g}: {status}")
            starts.append(tau0)
            ends.append(tau_out)
    return dict(k_min=float(k[0]), k_max=float(k[-1]), modes=len(starts),
                earliest_start=min(starts), latest_out=max(ends))


def check_mode_sampling(built, part, *, tol=0.01):
    """compare each polarization moments on k grid"""
    dp = particle(part)
    geo, num = built["geometry"], built["opts"]
    coarse = dp.k if dp.k is not None else seed_k_grid(built["k_star"], num)
    fine = np.empty(2 * len(coarse) - 1)
    fine[::2] = coarse
    fine[1::2] = np.exp((np.log(coarse[:-1]) + np.log(coarse[1:])) / 2)
    results = integrate(dp, geo, num, [(i, float(k)) for i, k in enumerate(fine)])
    if any(results[i][pol].status != "ok" for i in range(len(fine)) for pol in POLS):
        raise Error("momentum sampling has unresolved modes")
    delta = 0.0
    for pol in POLS:
        f = np.array([results[i][pol].f for i in range(len(fine))])
        for power in (3, 4, 5):
            coarse_moment = float(trapz(coarse ** power * f[::2], np.log(coarse)))
            fine_moment = float(trapz(fine ** power * f, np.log(fine)))
            scale = max(abs(coarse_moment), abs(fine_moment), 1e-300)
            delta = max(delta, abs(coarse_moment - fine_moment) / scale)
    if delta > tol:
        raise Error(f"mode sampling changes moments by {delta:.2%}")
    return delta


def check_defaults(background, part, opts=None, *, background_tol=0.05, momentum_tol=0.01):
    """observables with finer background and k sampling"""
    from .pipeline import run

    dp = particle(part)
    num = numerics(opts)
    base = run(background, dp, opts=num)
    base_mom = moment_totals(base["occupations"])
    report = {"mode_sampling": check_mode_sampling(base, dp, tol=momentum_tol)}
    if isinstance(background, (Geometry, ExpansionSpec)):
        report["background"] = None  # supplied tables cannot be resampled
    else:
        finer = dict(num)
        finer["n_sample"] *= 2
        finer_run = run(background, dp, opts=finer)
        if finer_run["geometry"].hash == base["geometry"].hash:
            report["background"] = None
        else:
            other = moment_totals(finer_run["occupations"])
            delta = max(abs(other[name] - value) / max(abs(other[name]), abs(value), 1e-300)
                        for name, value in base_mom.items())
            report["background"] = delta
            if delta > background_tol:
                raise Error(f"background sampling changes moments by {delta:.2%}")
    return report
