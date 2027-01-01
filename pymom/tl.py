"""Transmission-line building blocks of a layer stack (ladder rungs 1 and 2).

Conventions (spec/conventions.md Sec. 1, 2, 3, 5, 6): time dependence e^{j omega t},
SI units, media parameters relative to free space, p = e (TM to z) or p = h (TE to z).
The vacuum constants EPS_0, MU_0 are the fixed CODATA 2022 numbers of
spec/conventions.md Sec. 2 (D69), not values read from a library.

Rung 1 (WP-01): `kz`, `z_char`, `gamma_interface` take scalars and return a scalar.
Rung 2 (WP-02a): `Layer`, `Stack` describe the stack; `layer_constants`, `gamma_left`,
`gamma_right` return lists over the layers of a stack, for one (omega, k_rho, p);
`d_resonant`, `r_coeffs`, `path_lengths` work on one layer and return a scalar or a tuple.
Rung 2 (WP-02b, rung complete): `t_section`, `tau_left`, `v_i_same_layer` work on one layer;
`transfer_below` carries V_i into a layer below the source; `v_i` is the TLGF V_i^p(z|z') of a
stack for any z, z' (spec/algorithms/tlgf.md Sec. 4 steps 1-8).
Since WP-10d-1 `v_i` is formed from the impedances seen from the source (AA-062a, D171). The
functions of the reflection form (`layer_constants`, `gamma_left`, ..., `transfer_below`; tlgf.md
Sec. 4a) stay as the check of it: no computation of pymom calls them.
Rung 2 (WP-12b): `Ground`, the metal of a ground plane with loss, given to `Stack` with the bottom
"metal"; `ground_impedance`, its surface impedance, ends the transmission lines (AA-061a).
Rung 7 (WP-13a): `v_v`, `i_v`, `i_i`, the functions of vertical currents
(spec/algorithms/vertical-kernels.md Sec. 4, AA-062b), from the same impedances.
Lists over layers follow the index rule stated once in the docstring of `Stack` (D3).
Everything is evaluated sequentially for scalar k_rho; no arrays in k_rho.
"""

import cmath
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from pymom import _checks

# Vacuum constants in SI units, fixed numbers (CODATA 2022), as printed in
# spec/conventions.md Sec. 2, row "vacuum constants" (rev. 4).
EPS_0 = 8.8541878188e-12  # F/m
"""Vacuum permittivity in F/m, fixed CODATA 2022 number of spec/conventions.md Sec. 2.

Decision: D69
"""
MU_0 = 1.25663706127e-6  # H/m
"""Vacuum permeability in H/m, fixed CODATA 2022 number of spec/conventions.md Sec. 2.

Decision: D69
"""


def kz(kt2, nu, krho):
    """Vertical wavenumber k_z^p of one layer on the branch -pi < arg k_z^p <= 0.

    Implements: AA-017

    Procedure: spec/algorithms/kz-branch.md Sec. 4, steps 1-3.

    kt2  : k_t^2 = k_0^2 mu_t eps_t of the layer, complex, rad^2/m^2
    nu   : anisotropy ratio nu^p (nu^e = eps_t/eps_z, nu^h = mu_t/mu_z), complex
    krho : spectral variable k_rho, complex, rad/m
    Returns k_z^p in rad/m, complex.
    """
    # Step 1: radicand of AA-017.
    w = complex(kt2) - complex(nu) * complex(krho) ** 2
    # Step 2: principal square root (Re r >= 0).
    r = complex(np.sqrt(w))
    # Step 3: choose the root with Im k_z <= 0.
    if r.imag > 0:
        return -r
    return r


def z_char(mode, kz, omega, eps_t, mu_t):
    """Characteristic impedance Z^p of the TM (p = e) or TE (p = h) transmission line.

    Implements: AA-018

    mode  : "e" (Z^e = k_z^e / (omega eps_0 eps_t)) or "h" (Z^h = omega mu_0 mu_t / k_z^h)
    kz    : k_z^p of the layer from `kz`, rad/m
    omega : angular frequency, rad/s, > 0
    eps_t : relative transverse permittivity, complex
    mu_t  : relative transverse permeability, complex
    Returns Z^p in ohm, complex.

    Raises ValueError for any other `mode`.
    """
    if mode == "e":
        return kz / (omega * EPS_0 * eps_t)
    if mode == "h":
        return omega * MU_0 * mu_t / kz
    raise ValueError(f"mode must be 'e' or 'h', got {mode!r}")


def gamma_interface(z_i, z_j):
    """Voltage reflection coefficient Gamma_ij^p = (Z_i^p - Z_j^p) / (Z_i^p + Z_j^p).

    Implements: AA-061

    Index order (AA-061 source.note): the first index is the section looked into,
    i.e. Gamma_ij is seen from section j looking into section i.

    z_i, z_j : characteristic impedances of the same mode p, ohm
    Returns Gamma_ij^p, dimensionless.
    """
    return (z_i - z_j) / (z_i + z_j)


# ---------------------------------------------------------------- rung 2: ground plane with loss


@dataclass(frozen=True)
class Ground:
    """The metal of the ground plane, given to `Stack` with bottom == "metal".

    Implements: AS-072a
    Decision: D160

    metal-loss.md Sec. 9. One solid plane under the whole circuit. Not the metal of the strips:
    that is `pymom.metal.Metal`, given in the argument `z_s` of a fill, a sweep or a calibration.

    sigma     : conductivity, S/m, > 0 (copper: 5.8e7)
    t         : thickness of the plane, m, > 0
    roughness : factor on Z_s for rough metal, >= 1, the same at all frequencies: pymom has no model
                of the roughness, the number is the user's

    Two of equal values are equal. No permeability: magnetic metal is not supported.

    Limits of the model (metal-loss.md Sec. 9), whose current flows on the upper face only, with no
    field behind the plane:
    - Low frequency: the field passes through the plane, and the loss comes out too large. The error
      follows omega mu_0 sigma t h, h the height of the strip above the plane: about 30 % at 0.7,
      10 % at 2, 1 % at 6 and above. For 18 um of copper 10 % is reached at about 0.3 MHz for
      h = 0.762 mm and at about 2.5 MHz for 0.1 mm. Not reported.
    - Levels close to the plane: a level must lie several skin depths delta above it (error of Z_s
      about (k_rho delta)^2/4; 1 % for 10 um at 1 GHz).
    Not covered: slots and gaps in the plane, its edge, the resistance where a port meets it.

    Raises ValueError for: sigma, t not a finite real number > 0; roughness not a finite real
    number >= 1.
    """

    sigma: float
    t: float
    roughness: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "sigma", _checks.positive("sigma", self.sigma))
        object.__setattr__(self, "t", _checks.positive("t", self.t))
        roughness = _checks.real("roughness", self.roughness)
        if not roughness >= 1.0:
            raise ValueError(f"roughness must be a finite real number >= 1, got "
                             f"{self.roughness!r}")
        object.__setattr__(self, "roughness", roughness)


def _ground_z_s(ground, omega):
    """Z_s of `ground_impedance` for checked arguments (no check per call: it runs once per k_rho).
    Serves `ground_impedance` and, through `_bottom_z_s`, `v_i` and the port kernel of
    `pymom.ports`."""
    delta = math.sqrt(2.0 / (omega * MU_0 * ground.sigma))
    smooth = (1 + 1j) / (ground.sigma * delta) / cmath.tanh((1 + 1j) * ground.t / delta)
    return ground.roughness * smooth


def ground_impedance(ground, omega):
    """The surface impedance Z_s of a ground plane, with the roughness factor.

    Implements: AS-072a
    Decision: D160

    metal-loss.md Sec. 9: Z_s = (1 + j)/(sigma delta) coth((1 + j) t/delta), delta =
    sqrt(2/(omega mu_0 sigma)), current on the upper face only (1/tanh, which does not overflow);
    then times `ground.roughness`. For t much below delta 1/(sigma t), for t much above it (1 + j)/
    (sigma delta). Twice the impedance of a strip of thickness 2 t (`pymom.metal.surface_impedance`,
    AS-072), not that of a strip of thickness t.

    ground : `Ground`
    omega  : angular frequency, rad/s, > 0
    Returns Z_s, complex, Ohm per square.

    Raises ValueError for ground not a `Ground`; omega not a finite real number > 0.
    """
    if not isinstance(ground, Ground):
        raise ValueError(f"ground must be a pymom.tl.Ground, got {ground!r}")
    return _ground_z_s(ground, _checks.positive("omega", omega))


# ---------------------------------------------------------------- rung 2: layer stack

_TOPS = ("halfspace", "pec")
"""The terminations of the top of a stack. Serves `Stack`, `gamma_right`."""
_BOTTOMS = ("halfspace", "pec", "metal")
"""The terminations of the bottom of a stack. Serves `Stack`, `gamma_left`."""


@dataclass(frozen=True)
class Layer:
    """Media parameters of one layer, relative to free space, complex.

    Implements: AA-059a
    Decision: D3, D4, D65, D66

    eps_t, eps_z : relative transverse / vertical permittivity
    mu_t, mu_z   : relative transverse / vertical permeability
    Conductivity enters through complex eps (spec/conventions.md Sec. 2).
    Each parameter is checked once at construction by `pymom._checks.medium` (Q148 (iv)) and
    stored as `complex`: ValueError for nan, inf, 0, a bool, a string, None or a non-number;
    active media (Im eps > 0) are accepted.
    """

    eps_t: complex
    eps_z: complex
    mu_t: complex
    mu_z: complex

    def __post_init__(self):
        for name in ("eps_t", "eps_z", "mu_t", "mu_z"):
            object.__setattr__(self, name, _checks.medium(name, getattr(self, name)))


class Stack:
    """Layer stack: N >= 1 layers numbered upward, half-space or pec ends, or a metal bottom.

    Implements: AA-059a
    Decision: D3, D4, D65, D66

    Index rule (D3; the one place that states it): the spec and the register number the
    layers n = 1 (bottom) ... N (top) and the heights z_1 ... z_{N+1}. In code, layer n is
    stored at index n-1 of `layers` and of every list over layers returned by this module
    (`layer_constants`, `gamma_left`, `gamma_right`). `heights` holds z_1 ... z_{N+1}, so
    z_n is `heights[n-1]` and layer n lies between `heights[n-1]` and `heights[n]`.
    Methods taking or returning a layer number (`thickness`, `layer_of`) use the 1-based n.

    layers     : sequence of N >= 1 `Layer`, bottom first (D66)
    interfaces : the N-1 interface heights z_2 < ... < z_N, m
    bottom     : "halfspace", "pec" or "metal" (a ground plane with loss, WP-12b)
    top        : "halfspace" or "pec"
    z_bottom   : z_1 in m, required iff bottom is "pec" or "metal" (the upper face of the
                 metal), else must be None
    z_top      : z_{N+1} in m, required iff top == "pec", else must be None
    ground     : the `Ground` of the plane, required iff bottom == "metal", else must be None
                 (keyword only). Its surface impedance ends the transmission lines (AA-061a), so
                 every kernel, fill, port and calibration on this stack contains its loss

    Attributes: `layers` (tuple of Layer), `bottom`, `top`, `n_layers` (N), `heights`
    (tuple z_1 ... z_{N+1}; -inf / +inf for a half-space end), `ground` (the `Ground` or None).

    Raises ValueError for: no layers or a non-Layer entry; wrong number of interfaces;
    unknown termination, "metal" at the top included; missing or superfluous height of a plane;
    a metal bottom without a `Ground`, a ground without a metal bottom; non-finite heights;
    heights (including the planes) not strictly increasing.
    """

    def __init__(self, layers, interfaces, bottom="halfspace", top="halfspace",
                 z_bottom=None, z_top=None, *, ground=None):
        layers = tuple(layers)
        if len(layers) < 1:
            raise ValueError("a stack needs at least one layer (D66)")
        for layer in layers:
            if not isinstance(layer, Layer):
                raise ValueError(f"layers must be Layer instances, got {layer!r}")
        interfaces = tuple(float(z) for z in interfaces)
        if len(interfaces) != len(layers) - 1:
            raise ValueError(
                f"{len(layers)} layers need {len(layers) - 1} interface heights, "
                f"got {len(interfaces)}")
        if bottom not in _BOTTOMS:
            raise ValueError(f"bottom must be 'halfspace', 'pec' or 'metal', got {bottom!r}")
        if top not in _TOPS:
            raise ValueError(f"top must be 'halfspace' or 'pec', got {top!r}")
        if bottom == "metal":
            if not isinstance(ground, Ground):
                raise ValueError("bottom == 'metal' needs ground, the pymom.tl.Ground of the "
                                 f"plane, got {ground!r}")
        elif ground is not None:
            raise ValueError(f"ground given for a bottom that is not 'metal' but {bottom!r}")
        if bottom != "halfspace":
            if z_bottom is None:
                raise ValueError(f"bottom == {bottom!r} needs z_bottom")
            z_1 = float(z_bottom)
        else:
            if z_bottom is not None:
                raise ValueError("z_bottom given for a half-space bottom")
            z_1 = -math.inf
        if top == "pec":
            if z_top is None:
                raise ValueError("top == 'pec' needs z_top")
            z_last = float(z_top)
        else:
            if z_top is not None:
                raise ValueError("z_top given for a half-space top")
            z_last = math.inf
        for z in interfaces + ((z_1,) if bottom != "halfspace" else ()) + (
                (z_last,) if top == "pec" else ()):
            if not math.isfinite(z):
                raise ValueError(f"heights must be finite, got {z!r}")
        heights = (z_1,) + interfaces + (z_last,)
        for n in range(len(heights) - 1):
            if not heights[n] < heights[n + 1]:
                raise ValueError(f"heights must be strictly increasing, got {heights!r}")
        self.layers = layers
        self.bottom = bottom
        self.top = top
        self.ground = ground
        self.n_layers = len(layers)
        self.heights = heights

    def _check_n(self, n):
        if not (isinstance(n, int) and 1 <= n <= self.n_layers):
            raise ValueError(f"layer number must be 1 ... {self.n_layers}, got {n!r}")

    def thickness(self, n):
        """d_n = z_{n+1} - z_n in m for a finite layer n (1-based), None for a half-space layer."""
        self._check_n(n)
        z_lo = self.heights[n - 1]
        z_hi = self.heights[n]
        if math.isinf(z_lo) or math.isinf(z_hi):
            return None
        return z_hi - z_lo

    def layer_of(self, z):
        """Layer number n (1-based) containing height z, in m.

        Half-open rule z_n <= z < z_{n+1} (D4). A point on a pec end plane belongs to the
        adjacent layer: z = z_1 gives 1 (the half-open rule), z = z_{N+1} on a top pec
        plane gives N (D65); on a metal bottom as on a pec one. Raises ValueError for z beyond a
        plane, or NaN.
        """
        z = float(z)
        if math.isnan(z):
            raise ValueError("z is NaN")
        if self.bottom != "halfspace" and z < self.heights[0]:
            raise ValueError(f"z = {z!r} is below the bottom {self.bottom} plane")
        if self.top == "pec":
            if z > self.heights[-1]:
                raise ValueError(f"z = {z!r} is above the top pec plane")
            if z == self.heights[-1]:
                return self.n_layers
        n = 1
        for k in range(2, self.n_layers + 1):
            if self.heights[k - 1] <= z:
                n = k
            else:
                break
        return n


def _plane_at(stack, z):
    """The end plane of the stack that the height z (a float) lies on, by ==: "pec", "metal" or
    None. Serves the levels refused there: `pymom.mom` and `pymom.ports` (their `_check_level`,
    `_check_not_pec`) and the static parts of `pymom.greens` (`_static_constant`);
    and `pymom.kernels.c_phi_spectral`, `k_phi_average`, `c_phi_average`."""
    if stack.bottom != "halfspace" and z == stack.heights[0]:
        return stack.bottom
    if stack.top != "halfspace" and z == stack.heights[-1]:
        return stack.top
    return None


def _bottom_z_s(stack, omega):
    """The load of the bottom of this stack: Z_s of its ground at omega for a metal bottom, None for
    any other (also the argument `z_s` of `gamma_left`). Serves `v_i`,
    `pymom.kernels.k_phi_spectral` and `pymom.ports.voltage_kernel_spectral`; and the users of
    `_Line`."""
    if stack.bottom != "metal":
        return None
    return _ground_z_s(stack.ground, omega)


def layer_constants(mode, stack, omega, krho):
    """Per-layer constants k_zn, Z_n, t_n of a stack for one (omega, k_rho, p).

    Implements: AA-059b
    Decision: D3, D66, D67

    Procedure: spec/algorithms/tlgf.md Sec. 4 step 1. k_0 = omega sqrt(mu0 eps0),
    k_t^2 = k_0^2 mu_t eps_t, nu^e = eps_t/eps_z, nu^h = mu_t/mu_z (conventions.md Sec. 2);
    k_zn from `kz` (AA-017), Z_n from `z_char` (AA-018), t_n = exp(-j 2 k_zn d_n).

    mode  : "e" or "h"
    stack : `Stack`
    omega : angular frequency, rad/s, > 0 (D67)
    krho  : spectral variable k_rho, complex, rad/m
    Returns (kz_list, z_list, t_list), each of length N, layer n at index n-1 (see `Stack`):
    k_zn in rad/m, Z_n in ohm, t_n dimensionless; t_n is None for a half-space layer
    (never formed, tlgf.md Sec. 6).

    Raises ValueError for any other `mode`.
    """
    if mode not in ("e", "h"):
        raise ValueError(f"mode must be 'e' or 'h', got {mode!r}")
    k0 = omega * math.sqrt(MU_0 * EPS_0)
    kz_list = []
    z_list = []
    t_list = []
    for n in range(1, stack.n_layers + 1):
        layer = stack.layers[n - 1]
        kt2 = k0**2 * layer.mu_t * layer.eps_t
        if mode == "e":
            nu = layer.eps_t / layer.eps_z
        else:
            nu = layer.mu_t / layer.mu_z
        kz_n = kz(kt2, nu, krho)
        z_n = z_char(mode, kz_n, omega, layer.eps_t, layer.mu_t)
        d_n = stack.thickness(n)
        if d_n is None:
            t_n = None
        else:
            t_n = cmath.exp(-2j * kz_n * d_n)
        kz_list.append(kz_n)
        z_list.append(z_n)
        t_list.append(t_n)
    return kz_list, z_list, t_list


def _check_lists(zc, t, end, allowed):
    if end not in allowed:
        raise ValueError(f"termination must be one of {allowed!r}, got {end!r}")
    if len(zc) < 1 or len(zc) != len(t):
        raise ValueError("zc and t must be lists over the same N >= 1 layers")


def gamma_left(zc, t, bottom, z_s=None):
    """Generalized reflection coefficients looking left (toward -z), Gamma-left_n, n = 1 ... N.

    Implements: AA-059, AA-061a
    Decision: D160

    Procedure: spec/algorithms/tlgf.md Sec. 4 steps 2, 3. Gamma-left_n is referred to z_n.
    Start value: bottom half-space Gamma-left_1 = 0, bottom pec Gamma-left_1 = -1, bottom metal
    Gamma-left_1 = (Z_s - Z_1)/(Z_s + Z_1), the same Z_s for both modes and all k_rho (AA-061a:
    `gamma_interface` with Z_s in place of the section looked into)
    (conventions.md Sec. 6). Upward recursion (59):
    Gamma-left_{n+1} = (Gamma_{n,n+1} + Gamma-left_n t_n) / (1 + Gamma_{n,n+1} Gamma-left_n t_n),
    with Gamma_{n,n+1} = gamma_interface(Z_n, Z_{n+1}) (index order: AA-061 source.note).
    For a half-space bottom the product Gamma-left_1 t_1 is taken as 0, not formed.
    No special handling of a vanishing denominator (tlgf.md Sec. 6).

    zc     : list of Z_n, ohm, as returned by `layer_constants` (index rule: `Stack`)
    t      : list of t_n, as returned by `layer_constants`
    bottom : "halfspace", "pec" or "metal"
    z_s    : surface impedance of the metal plane, Ohm per square (`ground_impedance` at the omega
             of zc and t); required for "metal", else must be None
    Returns the list of Gamma-left_n, layer n at index n-1.

    Raises ValueError for an unknown termination; lists of different length or empty; z_s missing
    for "metal" or given for another bottom.
    """
    _check_lists(zc, t, bottom, _BOTTOMS)
    if (z_s is None) == (bottom == "metal"):
        raise ValueError(f"z_s is needed for the bottom 'metal' and for no other, got bottom = "
                         f"{bottom!r}, z_s = {z_s!r}")
    n_layers = len(zc)
    g = [None] * n_layers
    if bottom == "metal":
        g[0] = gamma_interface(z_s, zc[0])
    else:
        g[0] = complex(0.0) if bottom == "halfspace" else complex(-1.0)
    for n in range(1, n_layers):  # computes Gamma-left_{n+1}, stored at index n
        g_int = gamma_interface(zc[n - 1], zc[n])
        if n == 1 and bottom == "halfspace":
            g[n] = g_int
        else:
            p = g[n - 1] * t[n - 1]
            g[n] = (g_int + p) / (1 + g_int * p)
    return g


def gamma_right(zc, t, top):
    """Generalized reflection coefficients looking right (toward +z), Gamma-right_n, n = 1 ... N.

    Implements: AA-060

    Procedure: spec/algorithms/tlgf.md Sec. 4 steps 2, 4. Gamma-right_n is referred to z_{n+1}.
    Start value: top half-space Gamma-right_N = 0, top pec Gamma-right_N = -1
    (conventions.md Sec. 6). Downward recursion (60):
    Gamma-right_{n-1} = (Gamma_{n,n-1} + Gamma-right_n t_n) / (1 + Gamma_{n,n-1} Gamma-right_n t_n),
    with Gamma_{n,n-1} = gamma_interface(Z_n, Z_{n-1}) (index order: AA-061 source.note).
    For a half-space top the product Gamma-right_N t_N is taken as 0, not formed.
    No special handling of a vanishing denominator (tlgf.md Sec. 6).

    zc  : list of Z_n, ohm, as returned by `layer_constants` (index rule: `Stack`)
    t   : list of t_n, as returned by `layer_constants`
    top : "halfspace" or "pec" (no metal top, WP-12b)
    Returns the list of Gamma-right_n, layer n at index n-1.
    """
    _check_lists(zc, t, top, _TOPS)
    n_layers = len(zc)
    g = [None] * n_layers
    g[n_layers - 1] = complex(0.0) if top == "halfspace" else complex(-1.0)
    for n in range(n_layers, 1, -1):  # layer n (1-based) gives Gamma-right_{n-1}
        g_int = gamma_interface(zc[n - 1], zc[n - 2])
        if n == n_layers and top == "halfspace":
            g[n - 2] = g_int
        else:
            p = g[n - 1] * t[n - 1]
            g[n - 2] = (g_int + p) / (1 + g_int * p)
    return g


def d_resonant(g_left, g_right, t):
    """Resonant denominator D_n = 1 - Gamma-left_n Gamma-right_n t_n of one layer.

    Implements: AA-063

    g_left, g_right : Gamma-left_n, Gamma-right_n of the layer
    t               : t_n of the layer; None for a half-space layer, which returns 1
                      without forming a product with t (AA-063 assumptions)
    Returns D_n, dimensionless, complex.
    """
    if t is None:
        return complex(1.0)
    return 1 - g_left * g_right * t


def r_coeffs(g_left, g_right):
    """Reflection factors of the four ray terms of (62), for one layer.

    Implements: AA-064

    R_n1 = Gamma-right_n, R_n2 = Gamma-left_n, R_n3 = R_n4 = Gamma-left_n Gamma-right_n.

    g_left, g_right : Gamma-left_n, Gamma-right_n of the layer
    Returns (R_n1, R_n2, R_n3, R_n4), dimensionless.
    """
    r3 = g_left * g_right
    return g_right, g_left, r3, r3


def path_lengths(z, zp, z_lo, z_hi):
    """Path lengths of the four ray terms of (62), for z, z' in one layer.

    Implements: AA-065

    gamma_n1 = 2 z_{n+1} - (z + z'),  gamma_n2 = (z + z') - 2 z_n,
    gamma_n3 = 2 d_n + (z - z'),      gamma_n4 = 2 d_n - (z - z'),  d_n = z_{n+1} - z_n.

    z, zp      : observation and source height, m, both in the layer [z_lo, z_hi)
                 (closed at z_hi when z_hi is a top pec plane, D65); not checked here
    z_lo, z_hi : z_n and z_{n+1} of the layer, m; -inf / +inf for a half-space end
    Returns (gamma_n1, gamma_n2, gamma_n3, gamma_n4) in m. A gamma_ns that would contain an
    infinite z_lo, z_hi or d_n is None and is not computed (tlgf.md Sec. 4 step 6, Sec. 6).
    """
    lo_finite = not math.isinf(z_lo)
    hi_finite = not math.isinf(z_hi)
    g1 = 2 * z_hi - (z + zp) if hi_finite else None
    g2 = (z + zp) - 2 * z_lo if lo_finite else None
    if lo_finite and hi_finite:
        d = z_hi - z_lo
        g3 = 2 * d + (z - zp)
        g4 = 2 * d - (z - zp)
    else:
        g3 = None
        g4 = None
    return g1, g2, g3, g4


# ------------------------------------------------- rung 2: V_i in the same and other layers


def t_section(g_left, t, theta):
    """Voltage transfer factor T-left_k = V(z_k) / V(z_{k+1}) across one source-free finite layer k.

    Implements: AA-068

    T-left_k = (1 + Gamma-left_k) theta_k / (1 + Gamma-left_k t_k)   (68)

    g_left : Gamma-left_k of the layer (from `gamma_left`)
    t      : t_k = exp(-j 2 k_zk d_k) of the layer (from `layer_constants`)
    theta  : theta_k = exp(-j k_zk d_k), formed by the caller from k_zk and d_k
             (never as a square root of t_k)
    Returns T-left_k, dimensionless, complex. No special handling of a vanishing
    denominator (tlgf.md Sec. 6).
    """
    return (1 + g_left) * theta / (1 + g_left * t)


def tau_left(g_left, kz, z, z_lo):
    """Voltage standing-wave factor tau-left_m(z) of the observation layer m (below the source).

    Implements: AA-069

    tau-left_m(z) = 1 + Gamma-left_m exp(-j 2 k_zm (z - z_m))   (69)

    g_left : Gamma-left_m of the layer (from `gamma_left`)
    kz     : k_zm of the layer, rad/m
    z      : observation height in layer m, m
    z_lo   : z_m in m; -inf for the bottom half-space, where Gamma-left_m = 0 and the
             function returns 1 without evaluating the exponential (tlgf.md Sec. 4 step 7.3)
    Returns tau-left_m(z), dimensionless, complex.
    """
    if math.isinf(z_lo):
        return complex(1.0)
    return 1 + g_left * cmath.exp(-2j * kz * (z - z_lo))


def v_i_same_layer(kz, zc, g_left, g_right, t, z, zp, z_lo, z_hi):
    """TLGF V_i^p(z|z') for observation z and source z' in the same layer n.

    Implements: AA-062

    Procedure: spec/algorithms/tlgf.md Sec. 4 step 6.
    V_i = (Z_n/2) [ exp(-j k_zn |z - z'|) + (1/D_n) sum_{s=1..4} R_ns exp(-j k_zn gamma_ns) ]   (62)
    with D_n from `d_resonant` (AA-063), R_ns from `r_coeffs` (AA-064), gamma_ns from
    `path_lengths` (AA-065). A term whose gamma_ns is None (it would contain an infinite
    length of a half-space layer; its R_ns is 0) is skipped, not evaluated. No special
    handling of D_n -> 0 or k_zn -> 0 (tlgf.md Sec. 6).

    kz, zc          : k_zn in rad/m, Z_n in ohm of the layer (from `layer_constants`)
    g_left, g_right : Gamma-left_n, Gamma-right_n of the layer (`gamma_left`, `gamma_right`)
    t               : t_n of the layer, None for a half-space layer
    z, zp           : observation and source height, m, both in [z_lo, z_hi) (closed at a
                      top pec plane, D65); not checked here, as in `path_lengths`
    z_lo, z_hi      : z_n and z_{n+1} of the layer, m; -inf / +inf for a half-space end
    Returns V_i^p(z|z') in ohm, complex.
    """
    d = d_resonant(g_left, g_right, t)
    r = r_coeffs(g_left, g_right)
    gam = path_lengths(z, zp, z_lo, z_hi)
    ray_sum = complex(0.0)
    for r_s, g_s in zip(r, gam):
        if g_s is None:
            continue
        ray_sum += r_s * cmath.exp(-1j * kz * g_s)
    return zc / 2 * (cmath.exp(-1j * kz * abs(z - zp)) + ray_sum / d)


def transfer_below(v_zn, m, n, z, kz, g_left, t, stack):
    """Voltage V^p(z) in observation layer m below the source layer n (m < n), voltage row of (67).

    Implements: AA-067

    Procedure: spec/algorithms/tlgf.md Sec. 4 step 7.
    V(z) = V(z_n) [prod_{k=m+1}^{n-1} T-left_k] / (1 + Gamma-left_m t_m)
           * tau-left_m(z) exp(-j k_zm (z_{m+1} - z))   (67)
    T-left_k from `t_section` (AA-068) with theta_k = exp(-j k_zk d_k); empty product = 1
    (AA-p515); tau-left_m from `tau_left` (AA-069). If layer m is the bottom half-space
    (m = 1, z_1 = -inf): Gamma-left_1 = 0, the denominator is 1, and no term with z_1 or t_1
    is formed (step 7.3).

    v_zn      : V_i(z_n|z') in ohm, from `v_i_same_layer` at the lower boundary z_n of layer n
    m, n      : observation and source layer, 1-based, 1 <= m < n <= N
    z         : observation height in m, z_m <= z <= z_{m+1} (the closed upper end is allowed)
    kz, g_left, t : lists over the layers of k_zn, Gamma-left_n, t_n (`layer_constants`,
                `gamma_left`; index rule: `Stack`)
    stack     : `Stack`
    Returns V^p(z) in ohm, complex.

    Raises ValueError unless 1 <= m < n <= N and z is in [z_m, z_{m+1}].
    """
    n_layers = stack.n_layers
    if not (isinstance(m, int) and isinstance(n, int) and 1 <= m < n <= n_layers):
        raise ValueError(f"need 1 <= m < n <= {n_layers}, got m = {m!r}, n = {n!r}")
    z = float(z)
    z_lo = stack.heights[m - 1]
    z_hi = stack.heights[m]
    if not (z_lo <= z <= z_hi):
        raise ValueError(f"z = {z!r} is not in layer {m} [{z_lo!r}, {z_hi!r}]")
    prod = complex(1.0)
    for k in range(m + 1, n):  # k = m+1 ... n-1, finite source-free layers
        theta = cmath.exp(-1j * kz[k - 1] * stack.thickness(k))
        prod *= t_section(g_left[k - 1], t[k - 1], theta)
    if math.isinf(z_lo):
        denom = complex(1.0)
    else:
        denom = 1 + g_left[m - 1] * t[m - 1]
    tau = tau_left(g_left[m - 1], kz[m - 1], z, z_lo)
    return v_zn * prod / denom * tau * cmath.exp(-1j * kz[m - 1] * (z_hi - z))


def _one_minus_exp(kz, h):
    """s = 1 - e^{-j 2 k_z h} for the distance h >= 0 in a layer with the wavenumber k_z (tlgf.md
    Sec. 4 step 3): -expm1(w), w = u + jv = -j 2 k_z h, by Re(e^w - 1) = expm1(u) cos v -
    2 sin^2(v/2), Im = e^u sin v. As 1 - exp a thin layer loses its digits. Serves `v_i`,
    `pymom.kernels.k_phi_spectral` and `pymom.ports.voltage_kernel_spectral`; and the users of
    `_Line`."""
    w = -2j * kz * h
    half = math.sin(w.imag / 2.0)
    return complex(2.0 * half * half - math.expm1(w.real) * math.cos(w.imag),
                   -math.exp(w.real) * math.sin(w.imag))


def _seen(z_load, zc, s):
    """L of tlgf.md Sec. 4 step 3 (AA-062a): the impedance at the distance h from the load z_load
    in a layer of impedance zc, s = `_one_minus_exp`(k_z, h), c = 2 - s. Serves `v_i`,
    `pymom.kernels.k_phi_spectral` and `pymom.ports.voltage_kernel_spectral`; and the users of
    `_Line`."""
    c = 2.0 - s
    return zc * (z_load * c + zc * s) / (zc * c + z_load * s)


def _carried(z_load, zc, kz, h, s):
    """T of tlgf.md Sec. 4 step 7 (AA-062a): the voltage at the load z_load over the voltage at the
    distance h from it, s = `_one_minus_exp`(kz, h). Serves `v_i`, `pymom.kernels.k_phi_spectral`
    and `pymom.ports.voltage_kernel_spectral`; and the users of
    `_Line`."""
    c = 2.0 - s
    return 2.0 * z_load * cmath.exp(-1j * kz * h) / (z_load * c + zc * s)


def _same_float(a, b):
    """True if the complex numbers a and b are the same float pair, the signs of zero included
    (math.copysign of both parts). Serves `pymom.kernels.k_phi_spectral` (through
    `_line_constants`)."""
    a = complex(a)
    b = complex(b)
    for x, y in ((a.real, b.real), (a.imag, b.imag)):
        if not (x == y and math.copysign(1.0, x) == math.copysign(1.0, y)):
            return False
    return True


def _line_constants(mode, stack, omega, krho, other=None):
    """(kz_list, z_list, s_list) of one mode, layer n at index n-1: k_zn and Z_n as
    `layer_constants` gives them, bit for bit, and s_n = `_one_minus_exp`(k_zn, d_n), None for a
    half-space (tlgf.md Sec. 4 step 1). other: None, or these lists of the other mode at the same
    arguments: k_zn and s_n are taken from it where nu^e and nu^h are `_same_float` ('Between the
    two modes'; D130). Serves `v_i`, `pymom.kernels.k_phi_spectral` and
    `pymom.ports.voltage_kernel_spectral`; and the users of
    `_Line`."""
    k0 = omega * math.sqrt(MU_0 * EPS_0)
    kz_list, z_list, s_list = [], [], []
    for n in range(1, stack.n_layers + 1):
        layer = stack.layers[n - 1]
        nu_e = layer.eps_t / layer.eps_z
        nu_h = layer.mu_t / layer.mu_z
        if other is not None and _same_float(nu_e, nu_h):
            kz_n = other[0][n - 1]
            s_n = other[2][n - 1]
        else:
            kz_n = kz(k0**2 * layer.mu_t * layer.eps_t, nu_e if mode == "e" else nu_h, krho)
            thickness = stack.thickness(n)
            s_n = None if thickness is None else _one_minus_exp(kz_n, thickness)
        kz_list.append(kz_n)
        z_list.append(z_char(mode, kz_n, omega, layer.eps_t, layer.mu_t))
        s_list.append(s_n)
    return kz_list, z_list, s_list


def _mode_constants(stack, omega, krho):
    """(constants e, constants h), each as `_line_constants` returns it for that mode alone, bit for
    bit; k_zn and s_n once per layer with the same nu in both modes (tlgf.md Sec. 4 'Between the two
    modes'; D130). Serves `pymom.kernels.spectral_kernels` and `k_phi_spectral` (through
    `_v_i_pair`), and `c_phi_spectral`, `k_phi_average`, `c_phi_average`."""
    constants_e = _line_constants("e", stack, omega, krho)
    return constants_e, _line_constants("h", stack, omega, krho, constants_e)


def _loads(stack, constants, z_s):
    """(down, up), tlgf.md Sec. 4 steps 2 to 4 (AA-062a), layer n at index n-1: the impedances Z<-_n
    and Z->_n seen at the lower and at the upper end of layer n, looking out of it. constants: of
    `_line_constants`; z_s: of `_bottom_z_s`. The ends: a half-space its own impedance, at every
    height in it; a `pec` plane 0; a metal bottom z_s, the same for both modes. Serves `v_i`,
    `pymom.kernels.k_phi_spectral` and `pymom.ports.voltage_kernel_spectral`; and the users of
    `_Line`."""
    _, zc, s = constants
    n_layers = stack.n_layers

    def through(load, n):
        """The impedance at the far end of layer n (1-based) whose near end has `load`."""
        return zc[n - 1] if s[n - 1] is None else _seen(load, zc[n - 1], s[n - 1])

    down = [{"halfspace": zc[0], "pec": 0j, "metal": z_s}[stack.bottom]]
    for n in range(1, n_layers):
        down.append(through(down[-1], n))  # Z<-_{n+1}
    up = [{"halfspace": zc[-1], "pec": 0j}[stack.top]]
    for n in range(n_layers, 1, -1):
        up.append(through(up[-1], n))  # Z->_{n-1}
    return down, up[::-1]


def _on_pec(stack, z, zp):
    """True if the height z or z' (floats) equals that of a `pec` end plane: V_i = 0 there (Q176).
    Serves `v_i`, `pymom.kernels.k_phi_spectral` and `pymom.ports.voltage_kernel_spectral`."""
    for end, height in (("bottom", stack.heights[0]), ("top", stack.heights[-1])):
        if getattr(stack, end) == "pec" and (z == height or zp == height):
            return True
    return False


def _v_i_with(stack, constants, loads, z, zp):
    """V_i(z|z') of the mode of `constants` (`_line_constants`) with `loads` (`_loads`): steps 5 to
    8 of tlgf.md Sec. 4 (AA-062a), 0j on a `pec` plane. Raises ValueError as `v_i` for z or z'
    outside the stack. Serves `v_i`, `pymom.kernels.k_phi_spectral` (through `_v_i_pair`) and
    `pymom.ports.voltage_kernel_spectral`."""
    m = stack.layer_of(z)  # step 5
    n = stack.layer_of(zp)
    z = float(z)
    zp = float(zp)
    if _on_pec(stack, z, zp):
        return 0j
    if z > zp:  # step 8
        z, zp = zp, z
        m, n = n, m
    kz_l, zc_l, s_l = constants
    down, up = loads
    # Step 6: in a half-space (h infinite) the impedance of the half-space on the open side.
    kz_n, zc_n = kz_l[n - 1], zc_l[n - 1]
    below = zp - stack.heights[n - 1]
    above = stack.heights[n] - zp
    s_below = None if math.isinf(below) else _one_minus_exp(kz_n, below)
    z_d = zc_n if math.isinf(below) else _seen(down[n - 1], zc_n, s_below)
    z_u = zc_n if math.isinf(above) else _seen(up[n - 1], zc_n, _one_minus_exp(kz_n, above))
    v = z_d * z_u / (z_d + z_u)
    if z == zp:
        return v
    # Step 7.1, 7.2: the part of the source layer below z', then every whole layer between.
    if m < n:
        v *= _carried(down[n - 1], zc_n, kz_n, below, s_below)
    for k in range(n - 1, m, -1):
        v *= _carried(down[k - 1], zc_l[k - 1], kz_l[k - 1], stack.thickness(k), s_l[k - 1])
    # Step 7.3: the layer of z, from its top (from z' if both heights share the layer) to z.
    kz_m, zc_m = kz_l[m - 1], zc_l[m - 1]
    from_z = zp if m == n else stack.heights[m]
    under = z - stack.heights[m - 1]
    load = zc_m if math.isinf(under) else _seen(down[m - 1], zc_m, _one_minus_exp(kz_m, under))
    return v * _carried(load, zc_m, kz_m, from_z - z, _one_minus_exp(kz_m, from_z - z))


def v_i(mode, stack, omega, krho, z, zp):
    """TLGF V_i^p(z|z') of a layer stack: voltage at z due to a 1-A shunt current source at z'.

    Implements: AA-022, AA-024, AA-062a
    Decision: D171

    Procedure: spec/algorithms/tlgf.md Sec. 4 steps 1-8, in impedances (AA-062a; derivation
    docs/derivations/layer-response.md). Steps 1-4 (recomputed on every call): k_z, Z and
    s = 1 - exp(-j 2 k_z d) of every layer, then the impedances seen downwards and upwards out of
    every layer. Step 5: `Stack.layer_of` for z and z' (half-open rule D4, pec end planes D65).
    Step 6: V_i(z'|z') = Z_d Z_u/(Z_d + Z_u) with the impedances seen from z' downwards and upwards.
    Step 7 (z < z'): the voltage carried down to z, layer by layer. Step 8 (z > z'): reciprocity
    V_i(z|z') = V_i(z'|z) (AA-024, first line): z and z' are exchanged and step 7 is used. No step
    subtracts two nearly equal numbers, also between two conductors at low frequency, where the
    reflection form (`v_i_same_layer`, `transfer_below`; tlgf.md Sec. 4a) loses digits.

    On a pec plane (Q176): if z or z' equals the height of a `pec` end plane (z_1 with
    bottom == "pec", z_{N+1} with top == "pec"), V_i = 0 by the boundary condition (the
    voltage vanishes on a perfect conductor; sommerfeld-driver.md Sec. 6, row "z or z' on a
    `pec` plane"), and exactly 0j is returned after the argument checks and before any other
    computation.
    On a metal plane V_i is not 0 and is computed as at any other height (tlgf.md Sec. 4).

    mode  : "e" or "h"
    stack : `Stack`
    omega : angular frequency, rad/s, > 0 (D67)
    krho  : spectral variable k_rho, complex, rad/m
    z, zp : observation and source height, m
    Returns V_i^p(z|z') in ohm, complex.

    Raises ValueError for an unknown `mode` and for z or z' outside the stack (beyond a pec or
    metal plane, D65) or NaN.
    """
    if mode not in ("e", "h"):  # the check of `layer_constants`, made before the pec rule
        raise ValueError(f"mode must be 'e' or 'h', got {mode!r}")
    stack.layer_of(z)
    stack.layer_of(zp)
    if _on_pec(stack, float(z), float(zp)):
        return 0j
    constants = _line_constants(mode, stack, omega, krho)
    loads = _loads(stack, constants, _bottom_z_s(stack, omega))
    return _v_i_with(stack, constants, loads, z, zp)


def _v_i_pair(stack, omega, krho, z, zp):
    """(V_i^h(z|z'), V_i^e(z|z')), equal bit for bit to (v_i("h", ...), v_i("e", ...)): z and z'
    located first (`Stack.layer_of`, the errors of `v_i`), then `_mode_constants`, the impedances
    per mode and `_v_i_with` per mode. Serves `pymom.kernels.spectral_kernels` and
    `k_phi_spectral`."""
    stack.layer_of(z)
    stack.layer_of(zp)
    constants_e, constants_h = _mode_constants(stack, omega, krho)
    z_s = _bottom_z_s(stack, omega)
    values = []
    for constants in (constants_h, constants_e):
        loads = _loads(stack, constants, z_s)
        values.append(_v_i_with(stack, constants, loads, z, zp))
    return values[0], values[1]


# ---------------------------------------------------------------- rung 7: vertical currents


class _Line(NamedTuple):
    """The transmission line of one mode at one (omega, k_rho): the stack, the lists of
    `_line_constants` (kz, zc, s) and of `_loads` (down, up), layer n at index n-1. Serves `v_v`,
    `i_v`, `i_i` and, with `pymom._segments`, the kernels of vertical currents of `pymom.kernels`."""

    stack: Stack
    kz: list
    zc: list
    s: list
    down: list
    up: list


def _line(stack, constants, z_s):
    """The `_Line` of `constants` (`_line_constants`), z_s of `_bottom_z_s`. Serves the
    users of `_Line`."""
    return _Line(stack, *constants, *_loads(stack, constants, z_s))


def _seen_down(line, n, z):
    """Z_d: the impedance seen downwards from the height z of layer n, 1-based, z_n <= z <= z_{n+1}
    (tlgf.md Sec. 4 step 6); in a half-space that of the half-space. Serves the users of
    `_Line`."""
    h = z - line.stack.heights[n - 1]
    kz_n, zc_n = line.kz[n - 1], line.zc[n - 1]
    return zc_n if math.isinf(h) else _seen(line.down[n - 1], zc_n, _one_minus_exp(kz_n, h))


def _seen_up(line, n, z):
    """Z_u: the same as `_seen_down`, upwards. Serves the users of `_Line`."""
    h = line.stack.heights[n] - z
    kz_n, zc_n = line.kz[n - 1], line.zc[n - 1]
    return zc_n if math.isinf(h) else _seen(line.up[n - 1], zc_n, _one_minus_exp(kz_n, h))


def _pieces(line, n, start, m, end):
    """The way from the height `start` of layer n to the height `end` of layer m, upwards or
    downwards, in the order of the way: (Z_L, Z, k_z, h, s) per piece of one layer, Z_L the
    impedance seen onwards at its far end, h > 0 its thickness, s = `_one_minus_exp`(k_z, h). Empty
    for start == end, whatever the layers. Serves the users of `_Line`."""
    heights = line.stack.heights
    upwards = end > start
    out = []
    for k in range(n, m + 1) if upwards else range(n, m - 1, -1):
        near, far = (heights[k - 1], heights[k]) if upwards else (heights[k], heights[k - 1])
        if k == n:
            near = start
        if k == m:
            far = end
        h = abs(far - near)
        if h == 0.0:  # the end of a segment on the boundary of its layer
            continue
        z_load = _seen_up(line, k, far) if upwards else _seen_down(line, k, far)
        whole = {near, far} == {heights[k - 1], heights[k]}
        s = line.s[k - 1] if whole else _one_minus_exp(line.kz[k - 1], h)
        out.append((z_load, line.zc[k - 1], line.kz[k - 1], h, s))
    return out


def _carried_current(z_load, zc, kz, h, s):
    """T_I of vertical-kernels.md Sec. 4 (AA-062b): the current at the load z_load over the current
    at the distance h from it, s = `_one_minus_exp`(kz, h); the voltage: `_carried`. Serves the
    users of `_Line`."""
    c = 2.0 - s
    return 2.0 * zc * cmath.exp(-1j * kz * h) / (z_load * s + zc * c)


def _missing_carried(missing, volts, z_load, zc, kz, h, s):
    """The voltage that `volts` V of a source below lack, carried upwards over a piece as `_carried`
    carries the voltage: volts less V at the load z_load, from `missing`, volts less V at the
    distance h below it (vertical-kernels.md Sec. 7: missing T + volts (1 - T), 1 - T formed without
    a difference). Serves `pymom.kernels.c_phi_spectral` and `c_phi_average`."""
    c = 2.0 - s
    lost = _one_minus_exp(kz, h / 2.0)  # 1 - e^{-j k_z h}
    return (missing * _carried(z_load, zc, kz, h, s)
            + volts * (z_load * lost**2 + zc * s) / (z_load * c + zc * s))


def _v_v_with(line, m, z, n, zp):
    """V_v(z|z') of one `_Line`, z in layer m, z' in layer n (vertical-kernels.md Sec. 4), at z = z'
    the value just above. Serves `v_v`, `i_i`."""
    z_d, z_u = _seen_down(line, n, zp), _seen_up(line, n, zp)
    v = (-z_d if z < zp else z_u) / (z_d + z_u)
    for piece in _pieces(line, n, zp, m, z):
        v *= _carried(*piece)
    return v


def _w_with(line, m, z, n, zp):
    """W(z|z') of one `_Line`: V_v less the 1 V of the source for z > z', V_v itself for z < z'
    (vertical-kernels.md Sec. 5, 7), without forming that difference; continuous at z = z'. Serves
    `pymom.kernels.c_phi_spectral`."""
    if z < zp:
        return _v_v_with(line, m, z, n, zp)
    z_d, z_u = _seen_down(line, n, zp), _seen_up(line, n, zp)
    missing = z_d / (z_d + z_u)
    for piece in _pieces(line, n, zp, m, z):
        missing = _missing_carried(missing, 1.0, *piece)
    return -missing


def _i_v_with(line, m, z, n, zp):
    """I_v(z|z') of one `_Line`, z in layer m, z' in layer n (vertical-kernels.md Sec. 4). Serves
    `i_v` and `pymom.kernels.g_a_zz_spectral`."""
    i = 1.0 / (_seen_down(line, n, zp) + _seen_up(line, n, zp))
    for piece in _pieces(line, n, zp, m, z):
        i *= _carried_current(*piece)
    return i


def _located_line(mode, stack, omega, krho, z, zp):
    """(`_Line`, m, z, n, z') after the checks of `v_i`: the mode, then z and z' in the stack; z and
    z' as floats. Serves `v_v`, `i_v`, `i_i`."""
    if mode not in ("e", "h"):
        raise ValueError(f"mode must be 'e' or 'h', got {mode!r}")
    m = stack.layer_of(z)
    n = stack.layer_of(zp)
    line = _line(stack, _line_constants(mode, stack, omega, krho), _bottom_z_s(stack, omega))
    return line, m, float(z), n, float(zp)


def v_v(mode, stack, omega, krho, z, zp):
    """TLGF V_v^p(z|z') of a layer stack: voltage at z due to a 1-V series voltage source at z'.

    Implements: AA-023, AA-024, AA-062b
    Decision: D175, D176

    Procedure: spec/algorithms/vertical-kernels.md Sec. 4. The source sees the impedances Z_d
    downwards and Z_u upwards in series: V_v = Z_u/(Z_d + Z_u) just above z' and -Z_d/(Z_d + Z_u)
    just below it, a step of 1; from there the voltage is carried to z, layer by layer.

    At z = z' the value just above the source (D176). On a `pec` plane V_v is exactly 0, except at
    z = z' = z_1, where it is 1 (the source stands on the plane, z just above it).

    mode  : "e" or "h"
    stack : `Stack`
    omega : angular frequency, rad/s, > 0 (D67)
    krho  : spectral variable k_rho, complex, rad/m
    z, zp : observation and source height, m
    Returns V_v^p(z|z'), complex, no unit.

    Raises ValueError as `v_i`.
    """
    return _v_v_with(*_located_line(mode, stack, omega, krho, z, zp))


def i_v(mode, stack, omega, krho, z, zp):
    """TLGF I_v^p(z|z') of a layer stack: current at z due to a 1-V series voltage source at z'.

    Implements: AA-023, AA-024, AA-062b
    Decision: D175

    Procedure: spec/algorithms/vertical-kernels.md Sec. 4. I_v(z'|z') = 1/(Z_d + Z_u), the
    impedances seen from z' downwards and upwards in series; from there the current is carried to
    z, layer by layer. Continuous at z = z', and not 0 on a `pec` plane.

    Arguments as `v_v`. Returns I_v^p(z|z') in S, complex, positive upwards.

    Raises ValueError as `v_i`.
    """
    return _i_v_with(*_located_line(mode, stack, omega, krho, z, zp))


def i_i(mode, stack, omega, krho, z, zp):
    """TLGF I_i^p(z|z') of a layer stack: current at z due to a 1-A shunt current source at z'.

    Implements: AA-022, AA-024, AA-062b
    Decision: D175, D176

    Procedure: spec/algorithms/vertical-kernels.md Sec. 4: I_i(z|z') = -V_v(z'|z) (AA-024, fourth
    line) for z != z'; at z = z' the value just above the source (D176), Z_d/(Z_d + Z_u), which this
    relation does not give (there -V_v(z'|z) is the value just below). The step is 1.

    Arguments as `v_v`. Returns I_i^p(z|z'), complex, no unit, positive upwards.

    Raises ValueError as `v_i`.
    """
    line, m, z, n, zp = _located_line(mode, stack, omega, krho, z, zp)
    if z == zp:
        z_d, z_u = _seen_down(line, n, zp), _seen_up(line, n, zp)
        return z_d / (z_d + z_u)
    return -_v_v_with(line, n, zp, m, z)
