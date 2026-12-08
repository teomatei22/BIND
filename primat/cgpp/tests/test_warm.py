"""Warm initial-field and potential-scale checks."""

import numpy as np
import pytest

from primat import cgpp
from primat.cgpp.background.warm import WarmSolver


@pytest.mark.parametrize("model,below_mpl", [
    (cgpp.QuarticLinear(lam=1e-16, C1=0.2), True),
    (cgpp.QuarticCubic(lam=1e-14, C2=1e8), False),
    (cgpp.AlphaLinear(V0=1e-15 * cgpp.Mpl ** 4, alpha=10.0, C1=0.01), False),
])
def test_positive_sixty_efold_start_reports_planck_regime(model, below_mpl):
    solver = WarmSolver(model)
    phi_i = solver.find_phi_i()
    geometry, background = solver.evolve(phi_i=phi_i, through_exit=True)
    assert phi_i > 0.0
    assert (phi_i < cgpp.Mpl) is below_mpl
    assert 0.0 < background.phi.min() <= background.phi.max()
    assert solver.num["n_efolds_min"] <= -geometry.tau_start <= solver.num["n_efolds_max"]
    assert float(model.V(phi_i)) ** 0.25 < cgpp.Mpl


@pytest.mark.parametrize("phi_i", [-1.0, 0.0, np.inf, np.nan])
def test_invalid_initial_field_rejected(phi_i):
    solver = WarmSolver(cgpp.QuarticLinear(lam=1e-16, C1=0.2))
    with pytest.raises(cgpp.Error, match="positive and finite"):
        solver.ics(phi_i)


def test_superplanckian_field_allowed_when_potential_scale_is_lower():
    solver = WarmSolver(cgpp.QuarticLinear(lam=1e-16, C1=0.2))
    assert solver.ics(2.0 * cgpp.Mpl)["phi"] == 2.0 * cgpp.Mpl


@pytest.mark.parametrize("lam", [4.0, 8.0])
def test_superplanckian_potential_scale_rejected_before_solving(lam):
    solver = WarmSolver(cgpp.QuarticLinear(lam=lam, C1=0.2))
    with pytest.raises(cgpp.Error, match="phi_i super plankian"):
        solver.ics(cgpp.Mpl)
