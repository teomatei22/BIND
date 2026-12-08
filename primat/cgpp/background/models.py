"""Warm inflation models"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..geo import Mpl, Error


@dataclass(frozen=True)
class QuarticLinear:
    lam: float
    C1: float
    phi_i: float | None = None
    singular_at_zero: ClassVar[bool] = False

    def V(self, phi):
        return 0.25 * self.lam * np.asarray(phi) ** 4

    def dV(self, phi):
        return self.lam * np.asarray(phi) ** 3

    def Gamma(self, phi, T):
        return self.C1 * np.asarray(T)


@dataclass(frozen=True)
class QuarticCubic:
    lam: float
    C2: float
    phi_i: float | None = None
    singular_at_zero: ClassVar[bool] = True

    def V(self, phi):
        return 0.25 * self.lam * np.asarray(phi) ** 4

    def dV(self, phi):
        return self.lam * np.asarray(phi) ** 3

    def Gamma(self, phi, T):
        phi = np.asarray(phi)
        if np.any(phi == 0):
            raise Error("Gamma at phi=0")
        return self.C2 * np.asarray(T) ** 3 / phi ** 2


@dataclass(frozen=True)
class AlphaLinear:
    V0: float
    alpha: float
    C1: float
    phi_i: float | None = None
    singular_at_zero: ClassVar[bool] = False

    def V(self, phi):
        x = np.sqrt(2.0 / (3.0 * self.alpha)) * np.asarray(phi) / Mpl
        return self.V0 * (1.0 - np.exp(-x)) ** 2

    def dV(self, phi):
        kappa = np.sqrt(2.0 / (3.0 * self.alpha)) / Mpl
        e = np.exp(-kappa * np.asarray(phi))
        return 2.0 * self.V0 * (1.0 - e) * kappa * e

    def Gamma(self, phi, T):
        return self.C1 * np.asarray(T)


def Model(model, *, phi_i=None, **parameters):
    return model(phi_i=phi_i, **parameters)
