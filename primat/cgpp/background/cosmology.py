"""Friedmann / expansion law used by inflationary backgrounds"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..geo import Mpl as MPL


@runtime_checkable
class FriedmannLaw(Protocol):

    def H(self, rho) -> np.ndarray | float: ...

    def epsilon(self, phidot, Ts, rho) -> np.ndarray | float: ...


@dataclass(frozen=True)
class GeneralRelativity:
    """Standard GR: 3 Mpl^2 H^2 = rho, epsilon_H = 3(phidot^2 + Ts)/(2rho)"""
    mpl: float = MPL

    def H(self, rho):
        rho = np.asarray(rho, dtype=float)
        return np.sqrt(np.maximum(rho, 0.0) / (3.0 * self.mpl ** 2))

    def epsilon(self, phidot, Ts, rho):
        rho = np.asarray(rho, dtype=float)
        return 3.0 * (np.asarray(phidot, dtype=float) ** 2
                      + np.asarray(Ts, dtype=float)) / (2.0 * rho)


@dataclass
class FriedmannModified:
    """base Friedmann with mutable rho_extra (and p_extra)"""
    base: FriedmannLaw = field(default_factory=GeneralRelativity)
    rho_extra: float = 0.0
    p_extra: float = 0.0

    def H(self, rho):
        return self.base.H(np.asarray(rho, dtype=float) + self.rho_extra)

    def epsilon(self, phidot, Ts, rho):
        rho = np.asarray(rho, dtype=float)
        # Ts = (rho+P) add (rho+P)_extra
        return self.base.epsilon(
            phidot,
            np.asarray(Ts, dtype=float) + self.rho_extra + self.p_extra,
            rho + self.rho_extra,
        )
