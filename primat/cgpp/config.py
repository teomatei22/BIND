"""Numerical settings shared"""
from __future__ import annotations

import numpy as np

from .geo import Error


defaults = dict(
    # background
    tau_max=70.0,
    n_sample=512,
    n_efolds=60.0,
    ode_rtol=1e-8,
    ode_atol=1e-10,
    ode_max_step=0.1,
    handoff_T_MeV=10.0,
    # modes
    mode_rtol=1e-10,
    mode_atol=1e-13,
    k_per_efold=2.0,
    inout_tol=1e-3,
    # relics
    plateau_samples=8,
    plateau_atol=1e-6,
    plateau_rtol=1e-3,
    spectral_tol=1e-2,
    spectator_tol=1e-3,
    # x >= 3 R, x <= 1/3 NR
    rel_p_over_m=3.0,
    rel_energy_frac=0.9,
)


def numerics(kw=None):
    out = dict(defaults)
    if kw:
        bad = set(kw) - set(defaults)
        if bad:
            raise Error(f"unknown opts {sorted(bad)}")
        out.update(kw)
    for name in ("tau_max", "n_efolds", "ode_rtol", "ode_atol", "ode_max_step",
                 "mode_rtol", "mode_atol", "k_per_efold", "inout_tol",
                 "plateau_rtol", "spectral_tol", "spectator_tol",
                 "handoff_T_MeV", "rel_p_over_m", "rel_energy_frac"):
        value = out[name]
        if not np.isfinite(value) or value <= 0:
            raise Error(f"{name} must be positive and finite")
    for name, minimum in (("n_sample", 8), ("plateau_samples", 2)):
        value = out[name]
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise Error(f"{name} must be an integer >= {minimum}")
    return out
