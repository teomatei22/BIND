"""Radiation equation of state"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..geo import Error


@runtime_checkable
class RadiationEOS(Protocol):
    """thermal bath: rho(T), s(T), T(s) [GeV]"""

    @property
    def T_min(self) -> float: ...

    @property
    def T_max(self) -> float: ...

    def rho(self, T): ...

    def s(self, T): ...

    def drho_dT(self, T): ...

    def temperature_at_entropy(self, s): ...


class StandardModelEOS:
    """SM g_rho(T), g_s(T) from standardmodel2018.dat [GeV]"""

    def __init__(self, path: Path | None = None):
        table = np.loadtxt(
            path or Path(__file__).parents[2] / "data" / "cgpp" / "standardmodel2018.dat")
        self._T_min = float(table[0, 0])
        self._T_max = float(table[-1, 0])
        logT = np.log(table[:, 0])
        self._log_g_rho = PchipInterpolator(logT, np.log(table[:, 1]), extrapolate=False)
        self._log_g_s = PchipInterpolator(logT, np.log(table[:, 3]), extrapolate=False)
        self._log_s = np.log(2 * np.pi ** 2 / 45) + np.log(table[:, 3]) + 3 * logT
        self._logT_of_logs = PchipInterpolator(self._log_s, logT, extrapolate=False)

    @property
    def T_min(self) -> float:
        return self._T_min

    @property
    def T_max(self) -> float:
        return self._T_max

    def _temperature(self, T):
        T = np.asarray(T, float)
        if np.any(~np.isfinite(T)) or np.any((T < self._T_min) | (T > self._T_max)):
            raise Error(f"radiation eos needs {self._T_min:g} <= T <= {self._T_max:g} [GeV]")
        return T

    def rho(self, T):
        T = self._temperature(T)
        return np.pi ** 2 / 30 * np.exp(self._log_g_rho(np.log(T))) * T ** 4

    def s(self, T):
        T = self._temperature(T)
        return 2 * np.pi ** 2 / 45 * np.exp(self._log_g_s(np.log(T))) * T ** 3

    def drho_dT(self, T):
        T = self._temperature(T)
        x = np.log(T)
        return self.rho(T) * (4 + self._log_g_rho.derivative()(x)) / T

    def temperature_at_entropy(self, s):
        s = np.asarray(s, float)
        if np.any(~np.isfinite(s)) or np.any(s <= 0):
            raise Error("entropy must be positive and finite")
        target = np.log(s)
        if np.any((target < self._log_s[0]) | (target > self._log_s[-1])):
            raise Error("entropy outside radiation eos table")
        x = self._logT_of_logs(target)
        for _ in range(2):
            value = np.log(2 * np.pi ** 2 / 45) + self._log_g_s(x) + 3 * x
            x += (target - value) / (3 + self._log_g_s.derivative()(x))
        return np.exp(x)
