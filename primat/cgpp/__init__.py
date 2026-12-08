"""CGPP: background geometry -> canonical vector modes -> relic observables"""
from .geo import Error, Geometry, Mpl
from .config import defaults, numerics
from .background.expansion import ExpansionSpec
from .background.warm import WarmPhysics, WarmSolver
from .background.models import (
    Model, QuarticLinear, QuarticCubic, StarobinskyCubic, StarobinskyLinear,
)
from .particles.dark_photon import DarkPhoton, ParticleSpec, POLS
from .particles.modes import mode, spectrum
from .particles.relic import Relic, history
from .pipeline import build, run
from .convergence import check_initialization, check_mode_sampling, check_defaults

__all__ = [
    "Error", "Geometry", "Mpl", "defaults", "POLS", "numerics",
    "ExpansionSpec", "Model", "QuarticLinear", "QuarticCubic", "StarobinskyCubic", "StarobinskyLinear",
    "WarmPhysics", "WarmSolver", "build", "run", "check_initialization",
    "check_mode_sampling", "check_defaults",
    "ParticleSpec", "DarkPhoton", "spectrum", "mode", "history", "Relic",
]
