"""Warm inflation potentials and dissipation laws"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.special import lambertw

from ..geo import Error, Mpl


class Dissipation(Protocol):
    def Gamma(self, phi, T, H): ...


@dataclass(frozen=True)
class LinearDissipation:
    C1: float

    def Gamma(self, phi, T, H):
        return self.C1 * np.asarray(T)


@dataclass(frozen=True)
class SMDissipation:
    f_a: float  # GeV, axion decay constant

    def Gamma(self, phi, T, H):
        T, H = np.asarray(T), np.asarray(H)
        Nc, Nf, Nf_eff = 3, 6, 5
        inverse_alpha = (1.0 / 0.1172 + (11 * Nc - 2 * Nf) / (6 * np.pi)
                         * np.log(T / 91.188))
        if np.any(inverse_alpha <= 0):
            raise Error("SM dissipation coupling undefined at this temperature")
        alpha = 1.0 / inverse_alpha
        kappa = (1.26 * (Nc ** 2 - 1) / ((2 * Nc + Nf) * Nc)
                 * lambertw(np.exp(3.041) / Nc * np.sqrt(2 * np.pi * (2 * Nc + Nf) / (3 * alpha))).real)
        sph = kappa * (alpha * Nc) ** 5 * T ** 3 / (2 * self.f_a ** 2)
        return sph / (1 + 4 * Nf_eff * self.f_a ** 2 * sph / (H * Nc * T ** 2))


@dataclass(frozen=True)
class Quartic:
    lam: float
    dissipation: Dissipation
    phi_i: float | None = None

    def V(self, phi):
        return 0.25 * self.lam * np.asarray(phi) ** 4

    def dV(self, phi):
        return self.lam * np.asarray(phi) ** 3

    def Gamma(self, phi, T, H):
        return self.dissipation.Gamma(phi, T, H)


@dataclass(frozen=True)
class Starobinsky:
    M: float
    dissipation: Dissipation
    phi_i: float | None = None

    def V(self, phi):
        x = np.sqrt(2.0 / 3.0) * np.asarray(phi) / Mpl
        return 0.75 * self.M ** 2 * Mpl ** 2 * (1.0 - np.exp(-x)) ** 2

    def dV(self, phi):
        kappa = np.sqrt(2.0 / 3.0) / Mpl
        e = np.exp(-kappa * np.asarray(phi))
        return 1.5 * self.M ** 2 * Mpl ** 2 * (1.0 - e) * kappa * e

    def Gamma(self, phi, T, H):
        return self.dissipation.Gamma(phi, T, H)


def Model(potential, dissipation, *, phi_i=None, **parameters):
    return potential(dissipation=dissipation, phi_i=phi_i, **parameters)
