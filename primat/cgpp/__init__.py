"""CGPP: background geometry -> canonical vector modes -> relic observables"""
from .geo import Error, Geometry, Mpl
from .config import defaults, numerics
from .background.cosmology import FriedmannLaw, FriedmannModified, GeneralRelativity
from .background.expansion import ExpansionSpec
from .background.rad_thermo import RadiationEOS, StandardModelEOS
from .background.inflation import (
    Inflation, InflationPhysics, InflationBackground, InflationSolver, rd_backreaction,
)
from .background.warm import WarmInflation
from .background.cold import ColdInflation
from .background.models import (Model, Quartic, Starobinsky, LinearDissipation, SMDissipation)
from .particles.dark_photon import (DarkPhoton, ParticleSpec, MinimalProca, POLS)
from .particles.modes import mode, spectrum
from .particles.relic import Relic, history
from .pipeline import build, run
from .convergence import (check_initialization, check_mode_sampling, check_defaults,
                          seed_k_grid, seed_k_pivot, k_bbn_transition)

__all__ = [
    "Error", "Geometry", "Mpl", "defaults", "POLS", "numerics",
    "ExpansionSpec", "FriedmannLaw", "FriedmannModified", "GeneralRelativity",
    "RadiationEOS", "StandardModelEOS",
    "Model", "Quartic", "Starobinsky", "LinearDissipation", "SMDissipation",
    "Inflation", "InflationPhysics", "InflationBackground", "InflationSolver",
    "WarmInflation", "ColdInflation", "rd_backreaction",
    "build", "run", "check_initialization",
    "check_mode_sampling", "check_defaults",
    "seed_k_grid", "seed_k_pivot", "k_bbn_transition",
    "ParticleSpec", "DarkPhoton", "MinimalProca",
    "spectrum", "mode",
    "history", "Relic",
]
