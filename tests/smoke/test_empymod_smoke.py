"""Smoke test: empymod runs for an HED above a grounded dielectric slab.

Geometry (empymod default: z positive downwards):
    z < 0        air,        eps_r = 1,    rho = 1e20 Ohm m
    0 < z < h    substrate,  eps_r = 3.66, rho = 1e20 Ohm m (lossless), h = 0.508 mm
    z > h        "ground",   copper-like half-space, rho = 1.7e-8 Ohm m

Source and receiver are placed exactly on the air/substrate interface z = 0.
empymod assigns points on an interface to the upper layer, so both sit in the
air layer, at its lower boundary (i.e. on the interface, seen from above).
x-directed electric source, x-directed electric receiver (ab=11), f = 5 GHz.

This only checks that empymod runs and returns finite values. It is not an
accuracy test.
"""

import numpy as np

import empymod

H = 0.508e-3
FREQ = 5e9


def test_empymod_hed_grounded_slab_runs_and_is_finite():
    offsets = np.array([1e-3, 2e-3, 5e-3, 10e-3, 20e-3, 50e-3])
    ex = empymod.dipole(
        src=[0.0, 0.0, 0.0],
        rec=[offsets, np.zeros_like(offsets), 0.0],
        depth=[0.0, H],
        res=[1e20, 1e20, 1.7e-8],
        epermH=[1.0, 3.66, 1.0],
        freqtime=FREQ,
        ab=11,
        xdirect=True,
        verb=0,
    )
    ex = np.asarray(ex)
    assert ex.shape == offsets.shape
    assert np.iscomplexobj(ex)
    assert np.all(np.isfinite(ex))
