"""The empymod wrapper of the rung 5 external test (WP-05b Sec. 4); test code only, not a test
module.

Two sides that share no pymom object (WP-05b Sec. 4):

- `empymod_ex`: E_x of an x-directed electric point dipole (1 A m) from `empymod.dipole`
  (empymod 2.6.1), with the mapping of spec/conventions.md Sec. 8 in this one place: e^{jwt}
  in both codes (j = i, no conjugation); z_emp = -z; the layer list reversed (top layer first);
  `depth` = the interface heights mapped to z_emp; rho_n = 1/(omega eps0 eps_r,n tan d_n) with
  eps0 = `tl.EPS_0` (WP-05b Sec. 4, writer's choice); epermH = epermV = eps_r,n,
  mpermH = mpermV = 1. The stack is a plain description, not a `pymom.tl.Stack`.
- `pymom_ex`: the same field assembled from pymom's G^A_xx and K^Phi (WP-05a) through (58)
  (AA-058; sommerfeld-driver.md Sec. 8.4, D31):
      E_x = -j omega mu0 G^A_xx + (1/(j omega eps0)) d^2 K^Phi / d rho^2
  on the line y = y', the second derivative by the five-point difference of
  `second_derivative`, with the h against h/2 gate.

Constants: pymom's are CODATA (`tl.MU_0`, `tl.EPS_0`), empymod's own are mu0 = 4 pi 1e-7 and
c = 299792458 (docs/empymod-conventions.md Sec. 5); the difference (about 5e-10 relative)
is far below the 1e-4 tolerance and is not corrected (WP-05b Sec. 4).
"""

import cmath
import math

import empymod
import numpy as np

from pymom import greens, tl

FD_STEP = 0.05
"""Step factor of the five-point difference: h = FD_STEP min(rho, 1/|k|_max)
(sommerfeld-driver.md Sec. 8.4; WP-05b Sec. 5).

Decision: D31
"""


def stack_layers_from_spec(stack_spec):
    """The plain stack description used by both sides: (layers, interfaces), layers a tuple of
    (eps_r, tan_d) bottom first, interfaces the N - 1 heights in pymom's z (ascending, m).

    Serves `empymod_ex` and the tests (which build the `pymom.tl.Stack` of `pymom_ex` from it).
    """
    layers, interfaces = stack_spec
    layers = tuple((float(e), float(t)) for e, t in layers)
    interfaces = tuple(float(z) for z in interfaces)
    assert len(interfaces) == len(layers) - 1, stack_spec
    assert all(a < b for a, b in zip(interfaces, interfaces[1:])), stack_spec
    return layers, interfaces


def pymom_stack(stack_spec):
    """The `pymom.tl.Stack` of a plain description: pymom eps_n = eps_r,n (1 - j tan d_n),
    mu_n = 1, half-space at both ends (WP-05b Sec. 4).

    Serves the tests of tests/rung5/test_empymod.py (input of `pymom_ex`).
    """
    layers, interfaces = stack_layers_from_spec(stack_spec)
    tl_layers = []
    for eps_r, tan_d in layers:
        eps = complex(eps_r, -eps_r * tan_d)
        tl_layers.append(tl.Layer(eps, eps, 1.0, 1.0))
    return tl.Stack(tl_layers, interfaces, "halfspace", "halfspace")


def empymod_ex(stack_spec, f, z_src, z_rec, offsets, ht, xdirect=True):
    """E_x in V/m per 1 A m of an x-directed electric dipole from `empymod.dipole`.

    stack_spec : plain description (`stack_layers_from_spec`), not a `pymom.tl.Stack`
    f          : frequency, Hz
    z_src      : source height z', pymom's z (up), m
    z_rec      : receiver height z, pymom's z (up), m
    offsets    : receiver offsets along x, m (y = y' = 0)
    ht         : 'dlf' or 'qwe' (empymod defaults otherwise)
    xdirect    : passed to empymod (True in the tests, False only in calibration (i))
    Returns a numpy array of complex E_x, one per offset.
    """
    assert ht in ("dlf", "qwe"), ht
    layers, interfaces = stack_layers_from_spec(stack_spec)
    omega = 2.0 * math.pi * f
    top_first = list(reversed(layers))
    depth = [-z for z in reversed(interfaces)]
    res = [1.0 / (omega * tl.EPS_0 * eps_r * tan_d) for eps_r, tan_d in top_first]
    eperm = [eps_r for eps_r, _ in top_first]
    mperm = [1.0 for _ in top_first]
    offsets = np.asarray(offsets, dtype=float)
    ex = empymod.dipole(
        src=[0.0, 0.0, -z_src],
        rec=[offsets, np.zeros_like(offsets), -z_rec],
        depth=depth,
        res=res,
        freqtime=f,
        aniso=None,
        epermH=eperm,
        epermV=eperm,
        mpermH=mperm,
        mpermV=mperm,
        ab=11,
        xdirect=xdirect,
        ht=ht,
        verb=0,
    )
    return np.atleast_1d(np.asarray(ex, dtype=complex))


def second_derivative(K, rho, h):
    """Five-point central difference of K at rho with step h (sommerfeld-driver.md Sec. 8.4,
    [P]):
        (-K(rho - 2h) + 16 K(rho - h) - 30 K(rho) + 16 K(rho + h) - K(rho + 2h)) / (12 h^2)

    K : callable rho -> complex (in `pymom_ex`: K^Phi at fixed z, z', cached)
    Serves `pymom_ex`, which calls it with h and h/2 and forms the gate on E_x.
    """
    return (-K(rho - 2.0 * h) + 16.0 * K(rho - h) - 30.0 * K(rho) + 16.0 * K(rho + h)
            - K(rho + 2.0 * h)) / (12.0 * h * h)


def k_max(stack, omega):
    """|k|_max = max over the layers of k0 |sqrt(eps_n mu_n)|, k0 = omega sqrt(mu0 eps0) with
    `tl.MU_0`, `tl.EPS_0` (WP-05b Sec. 4). Serves `pymom_ex` (the step h)."""
    k0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    return max(k0 * abs(cmath.sqrt(layer.eps_t * layer.mu_t)) for layer in stack.layers)


def pymom_ex(stack, f, z_src, z_rec, offset):
    """E_x in V/m per 1 A m at (offset, 0, z_rec) of an x-directed dipole at (0, 0, z_src),
    assembled from pymom's kernels at default settings (AA-058, D31):

        E_x = -j omega mu0 G^A_xx + (1/(j omega eps0)) d^2 K^Phi / d rho^2

    with `greens.g_a_xx` and `greens.k_phi` (z = z_rec, z' = z_src), mu0, eps0 = `tl.MU_0`,
    `tl.EPS_0`. The second derivative by `second_derivative` with h = FD_STEP min(rho,
    1/|k|_max) and with h/2; E_x(h/2) is the value used.

    Returns (E_x(h/2), gate, h) with gate = |E_x(h) - E_x(h/2)| / |E_x(h/2)|.
    """
    omega = 2.0 * math.pi * f
    rho = float(offset)
    h = FD_STEP * min(rho, 1.0 / k_max(stack, omega))
    cache = {}

    def K(r):
        if r not in cache:
            cache[r] = greens.k_phi(stack, omega, r, z_rec, z_src).value
        return cache[r]

    g = greens.g_a_xx(stack, omega, rho, z_rec, z_src).value
    a_term = -1j * omega * tl.MU_0 * g
    ex_h = a_term + second_derivative(K, rho, h) / (1j * omega * tl.EPS_0)
    ex_h2 = a_term + second_derivative(K, rho, h / 2.0) / (1j * omega * tl.EPS_0)
    gate = abs(ex_h - ex_h2) / abs(ex_h2)
    return ex_h2, gate, h
