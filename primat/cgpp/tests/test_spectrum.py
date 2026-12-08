"""Spectrum-tail convergence checks."""

import numpy as np

from primat.cgpp.particles.modes import Spectra, tails_check


def test_numerically_unresolved_uv_tail_stops_extending():
    k = np.geomspace(0.1, 100.0, 25)
    f = np.exp(-k)
    f[-4:] = 0.0
    spectra = Spectra(k, f, f, None, None, None, None, {})
    tails = tails_check(spectra)
    assert tails["T_energy_nr"]["uv_missing"] == 0.0
    assert not tails["T_energy_nr"]["uv_noise"]
