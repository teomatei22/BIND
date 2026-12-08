"""Numerical settings shared"""
from __future__ import annotations

import numpy as np

from .geo import Error


defaults = dict(
    # background
    tau_max=70.0,
    n_sample=1500,
    n_efolds_min=50.0,
    n_efolds_max=60.0,
    ode_method="LSODA",
    ode_rtol=1e-8,
    ode_atol=1e-10,
    ode_max_step=0.1,
    rd_hold=1.0,
    injection_tol=1e-3,
    # modes
    mode_rtol=1e-10,
    mode_atol=1e-13,
    k_per_efold=4.0,
    vacuum_tol=1e-6,
    adiabatic_tol=3e-4,
    # relics
    plateau_samples=8,
    plateau_atol=1e-8,
    plateau_rtol=1e-4,
    spectral_tol=1e-4,
    spectator_tol=1e-4,
)


def numerics(kw=None):
    out = dict(defaults)
    if kw:
        bad = set(kw) - set(defaults)
        if bad:
            raise Error(f"unknown opts {sorted(bad)}")
        out.update(kw)
    for name in ("tau_max", "n_efolds_min", "n_efolds_max", "ode_rtol", "ode_atol",
                 "ode_max_step", "mode_rtol", "mode_atol", "k_per_efold", "vacuum_tol",
                 "adiabatic_tol", "plateau_rtol", "spectral_tol", "spectator_tol",
                 "injection_tol"):
        value = out[name]
        if not np.isfinite(value) or value <= 0:
            raise Error(f"{name} must be positive and finite")
    if not (out["n_efolds_min"] < out["n_efolds_max"] < out["tau_max"]):
        raise Error("need n_efolds_min < n_efolds_max < tau_max")
    for name, minimum in (("n_sample", 8), ("plateau_samples", 2)):
        value = out[name]
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise Error(f"{name} must be an integer >= {minimum}")
    if not np.isfinite(out["plateau_atol"]) or out["plateau_atol"] < 0:
        raise Error("plateau_atol must be nonnegative and finite")
    if not np.isfinite(out["rd_hold"]) or out["rd_hold"] < 0:
        raise Error("bad radiation-era thresholds")
    return out
