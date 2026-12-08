"""Tabulated FLRW H(tau) -> Geometry"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geo import Error, Geometry
from ..config import numerics


@dataclass(frozen=True)
class ExpansionSpec:
    """external expansion: tau=ln(a/a_i), H>0 + optional events"""
    tau: np.ndarray 
    H: np.ndarray
    tau_exit: float | None = None
    tau_rd: float | None = None


@dataclass
class ExpansionBackground:
    """raw table in Geometry coordinates"""
    tau: np.ndarray
    H: np.ndarray
    tau_exit: float | None
    tau_rd: float | None

    @property
    def has_inflation(self) -> bool:
        return self.tau_exit is not None


def from_table(spec: ExpansionSpec, opts: dict | None = None
               ) -> tuple[Geometry, ExpansionBackground]:
    """build Geometry from H(tau)"""
    numerics(opts)
    tau_in = np.asarray(spec.tau, dtype=float)
    H_in = np.asarray(spec.H, dtype=float)
    if tau_in.ndim != 1 or H_in.ndim != 1 or tau_in.size != H_in.size or tau_in.size < 8:
        raise Error("bad tau, H")
    if np.any(np.diff(tau_in) <= 0) or np.any(H_in <= 0):
        raise Error("tau not increasing or H <= 0")
    if spec.tau_exit is not None and not (tau_in[0] <= spec.tau_exit <= tau_in[-1]):
        raise Error("tau_exit out of range")
    if spec.tau_rd is not None and not (tau_in[0] <= spec.tau_rd <= tau_in[-1]):
        raise Error("tau_rd out of range")

    tau_i = float(spec.tau_exit) if spec.tau_exit is not None else float(tau_in[0])
    tau = tau_in - tau_i
    tau_exit = 0.0 if spec.tau_exit is not None else None
    tau_rd = (float(spec.tau_rd) - tau_i) if spec.tau_rd is not None else None
    raw = ExpansionBackground(tau=tau, H=H_in.copy(), tau_exit=tau_exit, tau_rd=tau_rd)
    return Geometry(tau, H_in, tau_exit=tau_exit, tau_rd=tau_rd, source=raw), raw
