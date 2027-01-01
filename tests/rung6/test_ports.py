"""Rung 6, WP-07a, WP-07a2, WP-08h: the port kernel P~^Phi (AA-028) and its kernel table
(AA-028a), piecewise Chebyshev since WP-08h (D134).

Oracles and tolerances: WP-07a Sec. 6,
WP-08h Sec. 6 and the register entries AA-028 (rel 1e-8) and AA-028a
(the stated accuracy of D132, the table's own (D134), asserted <= 1e-6 first on the benchmark
slab at rho_max = 2.2 mm; the D52 pointwise bound against the direct value). k0 = omega sqrt(mu0 eps0) with `tl.MU_0`,
`tl.EPS_0` in every closed-form oracle (`mom_refs.k0_of`).

Stacks (Sec. 6): SP, VAC and SP_RHO_MAX from tests/rung6/test_mom.py (imported); SP0 (SP
lossless); ML (`pec` | 2.2, 0.4 mm | 4.4, 0.4 mm | air); MLL (ML with loss tangent 0.02 in both
layers); MLU (ML with a uniaxial upper layer, eps_t = 4.4, eps_z = 3.3; spectral tests only);
STL (stripline, Q204: `pec` at 0 | 4.34 (1 - 0.02j), 0.8 mm | the same, 0.8 mm | `pec` at
1.6 mm, level 0.8 mm; spectral tests only); STL-A (asymmetric stripline, the table case that
replaces STL by the fix round, spec issue WP-07a-1: `pec` at 0 | 4.34 (1 - 0.02j), 0.8 mm |
2.2 (1 - 0.02j), 0.8 mm | `pec` at 1.6 mm, level 0.8 mm; P^Phi - K^Phi != 0 there).
Frequencies 1 GHz and 2.5 GHz.

Independence (declared, WP-07a Sec. 6):
- `_ode` is not fully independent: the ODE solution is scaled to `tl.v_i(z_p|z')`, the value
  the code also uses; it checks the z-integration, the factors, the interface values and the
  conversion of port-excitation.md Sec. 4.2 (spec issue G5). V_i^e itself is checked by
  `_homogeneous`, `_slab_closed_form`, `_near_zero` and by rung 2.
- `_homogeneous`, `_slab_closed_form`, `_near_zero` (mpmath, an impedance transformation
  written here, not the Gamma recursion of `tl`) and `_large_krho` are independent.
- `_slab` on SP: the difference D~ in closed form (port-excitation.md Sec. 4.2 "Properties",
  review F5) with `tl.v_i`, independent of the P~^Phi code. On STL-A: form B
  (`port_refs.form_b`, Sec. 4.2a), independent of the P~^Phi code, not of `tl`.
- WP-07a2 node tests (AA-028a oracle (ii), D105): form B (`port_refs.form_b`) shares `tl`
  with the code (declared); the mpmath subtraction (`port_refs.mp_difference`) is independent
  of `tl`; the WP-07a node (Q197 (a)) is **not independent** (the same spectral functions as
  F_P and F_K: a regression check against WP-07a); 0 on STL (one medium, Sec. 4.2a).
  Stacks also SP16 (SP with h = 1.6 mm, level 1.6 mm); frequencies FREQS13.
- `_other_level`, `_pointwise`: **not independent** of the spectral code (the table against
  the driver on the same function, as WP-06b's table tests); P~^Phi itself is tested by `_ode`.
- WP-08h: `_pieces`, `_acceptance`, `_report` replay the rules of mom-assembly.md Sec. 5.5
  steps 4-8 with the helpers of tests/rung6/test_tables.py (imported as `T_TABLES`), from the
  table's own node function.
- WP-08j-1: `_repeated` (AA-028a, AD-145c): the repeated integrals of the port tables against
  their definition on the table's own look-up (an identity).
Every accuracy check prints "R6LOG {json}" (run with -s).
"""

import collections
import copy
import dataclasses
import functools
import math
import os
import pickle
import random
import time
import types

import mom_refs as R
import mpmath
import numpy as np
import port_refs
import pytest
import test_mom as M
import test_tables as T_TABLES
from scipy.integrate import solve_ivp

from pymom import greens, kernels, mom, ports, sommerfeld, tables, tl

REL_028 = 1.0e-8
"""AA-028 tolerance."""
ACC_028A = 1.0e-6
"""AA-028a tolerance: the stated accuracy is asserted <= this first (D132, D134: the table's
own, max(tau_tab, floor), = tau_tab = 1e-6 on the slab tables)."""
SEED = 7028
"""Seed of the 40 random points of the table tests (a writer's choice)."""
N_POINTS = 40
ODE_RTOL = 1.0e-13
"""rtol of the DOP853 solution of the TL equations (WP-07a Sec. 6)."""
ODE_ATOL = 1.0e-30
"""atol of the ODE: negligible against every |V|, |I| of the samples (a writer's choice)."""
GL_POINTS = 40
"""Gauss-Legendre points per piece of the z-integration (WP-07a Sec. 6)."""
KZD_MAX = 30.0
"""Largest |k_z,n d_n| of an ODE sample (upward integration overflows beyond; Sec. 6)."""
MP_SLAB = 30
"""mpmath digits of the slab closed form (Sec. 6)."""
MP_NEAR = 50
"""mpmath digits of the near-zero references (Sec. 6)."""
NODE_TOL = 1.0e-10
"""AA-028a oracle (ii): |Delta - Delta_ref| <= NODE_TOL |F_P| (D105)."""
ACC_LOWF = 1.0e-4
"""AA-028a oracle (i) at 25 MHz: the stated accuracy is asserted <= this first (D134)."""
N_LOWF = 10
"""Points of the 25 MHz table test (AA-028a oracle (i))."""
SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"

MM = M.MM
OMEGA1 = M.OMEGA1
OMEGA25 = M.OMEGA25
OMEGAS = {"1GHz": OMEGA1, "2.5GHz": OMEGA25}
layer = M.layer
EPS_SP = 4.34 * (1 - 0.02j)
Z_SP = M.Z_SP
SP = M.SP
VAC = M.VAC
SP_RHO_MAX = M.SP_RHO_MAX
SP0 = tl.Stack([layer(4.34), layer(1.0)], [Z_SP], "pec", "halfspace", z_bottom=0.0)
ML = tl.Stack([layer(2.2), layer(4.4), layer(1.0)], [0.4 * MM, 0.8 * MM], "pec", "halfspace",
              z_bottom=0.0)
MLL = tl.Stack([layer(2.2 * (1 - 0.02j)), layer(4.4 * (1 - 0.02j)), layer(1.0)],
               [0.4 * MM, 0.8 * MM], "pec", "halfspace", z_bottom=0.0)
MLU = tl.Stack([layer(2.2), tl.Layer(4.4, 3.3, 1.0, 1.0), layer(1.0)], [0.4 * MM, 0.8 * MM],
               "pec", "halfspace", z_bottom=0.0)
STL = tl.Stack([layer(EPS_SP), layer(EPS_SP)], [0.8 * MM], "pec", "pec", z_bottom=0.0,
               z_top=1.6 * MM)
STLA = tl.Stack([layer(EPS_SP), layer(2.2 * (1 - 0.02j))], [0.8 * MM], "pec", "pec",
                z_bottom=0.0, z_top=1.6 * MM)
SP16 = tl.Stack([layer(EPS_SP), layer(1.0)], [1.6 * MM], "pec", "halfspace", z_bottom=0.0)
STACKS = {"SP": SP, "SP0": SP0, "ML": ML, "MLL": MLL, "MLU": MLU, "STL": STL, "STLA": STLA}

log = M.log


def rel(value, ref):
    return abs(value - ref) / abs(ref)


def samples(k0, h):
    """The sample k_rho of Sec. 6 (k_0 the vacuum wavenumber, h the span length)."""
    return [0.0, 0.5 * k0, 1.5 * k0, 3.0 * k0, (1.5 + 0.1j) * k0, 10.0 / h, 30.0 / h]


def gauss(a, b, n=GL_POINTS):
    """Gauss-Legendre nodes and weights on [a, b]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (a + b) / 2.0 + (b - a) / 2.0 * x, (b - a) / 2.0 * w


# ============================================================== AA-028: the ODE oracle


def layer_line(stack, omega, krho, n):
    """k_z^e and Z^e of layer n (AA-017 with nu^e, AA-018) by the rung 1 functions."""
    lay = stack.layers[n - 1]
    k0 = R.k0_of(omega)
    kz = tl.kz(k0**2 * lay.mu_t * lay.eps_t, lay.eps_t / lay.eps_z, krho)
    return kz, tl.z_char("e", kz, omega, lay.eps_t, lay.mu_t)


def ode_reference(stack, omega, krho, z_p, zp):
    """P~^Phi(k_rho; z_bottom, z_p | z') from the TL equations of AA-022 solved as an ODE
    (DOP853, rtol 1e-13) from V = 0, I = 1 at the bottom `pec` plane upward, V and I continuous
    at interfaces, scaled once so that V(z_p) = `tl.v_i("e", ...)`(z_p|z') (z' >= z_p: the
    span is below the source); the z u term of AA-028, E~_z = (k_rho/(omega eps_0 eps_z)) I_i^e
    per unit u.J~, integrated over the span by Gauss-Legendre per layer piece; then the
    conversion of Sec. 4.2, P~^Phi = -(omega eps_0/k_rho) (int E~_z dz)/(u.J~).
    Returns (P~^Phi, the largest |k_z d| of the pieces)."""
    z_g = stack.heights[0]
    cuts = [z_g] + [h for h in stack.heights[1:-1] if z_g < h < z_p] + [z_p]
    y = np.array([0j, 1.0 + 0j])
    pieces = []
    kzd = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        n = stack.layer_of(a)
        kz, zc = layer_line(stack, omega, krho, n)
        kzd = max(kzd, abs(kz * (b - a)))

        def rhs(_z, v, kz=kz, zc=zc):
            return [-1j * kz * zc * v[1], -1j * kz / zc * v[0]]

        sol = solve_ivp(rhs, (a, b), y, method="DOP853", rtol=ODE_RTOL, atol=ODE_ATOL,
                        dense_output=True)
        assert sol.success, sol.message
        y = sol.y[:, -1]
        pieces.append((a, b, n, sol.sol))
    scale = tl.v_i("e", stack, omega, krho, z_p, zp) / y[0]
    total = 0j
    for a, b, n, dense in pieces:
        eps_z = stack.layers[n - 1].eps_z
        x, w = gauss(a, b)
        current = dense(x)[1] * scale
        total += sum((krho / (omega * tl.EPS_0 * eps_z) * current * w).tolist(), 0j)
    return -(omega * tl.EPS_0 / krho) * total, kzd


ODE_CASES = [(name, f, Z_SP, Z_SP) for name in ("SP", "SP0", "ML", "MLL", "MLU", "STL")
             for f in OMEGAS] + [("ML", f, 0.4 * MM, 0.8 * MM) for f in OMEGAS]


@pytest.mark.parametrize("name,freq,z_p,zp", ODE_CASES,
                         ids=[f"{n}-{f}-zp{z_p / MM:g}-z{zp / MM:g}mm" for n, f, z_p, zp in ODE_CASES])
def test_AA_028_ode(name, freq, z_p, zp):
    """The register oracle (not fully independent: scaled to `tl.v_i(z_p|z')`, module
    docstring): the z u term of AA-028 integrated over the span from the `pec` plane, with I_i^e
    from the TL equations of AA-022 as an ODE, against `voltage_kernel_spectral` through the
    conversion of Sec. 4.2. Samples with |k_z,n d_n| <= 30, k_rho = 0 excluded."""
    stack = STACKS[name]
    omega = OMEGAS[freq]
    h = z_p - stack.heights[0]
    worst = 0.0
    used = 0
    for krho in samples(R.k0_of(omega), h)[1:]:
        ref, kzd = ode_reference(stack, omega, krho, z_p, zp)
        if kzd > KZD_MAX:
            continue
        got = ports.voltage_kernel_spectral(stack, omega, krho, 0.0, z_p, zp)
        err = rel(got, ref)
        worst = max(worst, err)
        used += 1
        assert err <= REL_028, (krho, got, ref, err)
    log("AA_028_ode", f"{name} {freq} z_p {z_p} z' {zp}", worst=worst, samples=used)
    assert used >= 5


# ======================================================== AA-028: homogeneous medium


def homogeneous_reference(omega, krho, z_g, z_p, zp):
    """P~^Phi in vacuum from V_i^e = (Z/2) e^{-j k_z |z - z'|} (ladder Rung 2) and AA-022's
    first equation, I_i^e = -(dV/dz)/(j k_z Z) = sign(z - z')/2 e^{-j k_z |z - z'|}; the z u
    term integrated by Gauss-Legendre (split at z' inside the span) and converted as in
    `ode_reference`."""
    k0 = R.k0_of(omega)
    kz = complex(np.sqrt(complex(k0 * k0 - krho * krho)))
    if kz.imag > 0:
        kz = -kz
    cuts = [z_g] + ([zp] if z_g < zp < z_p else []) + [z_p]
    total = 0j
    for a, b in zip(cuts[:-1], cuts[1:]):
        x, w = gauss(a, b)
        sign = np.where(x > zp, 1.0, -1.0)
        current = sign / 2.0 * np.exp(-1j * kz * np.abs(x - zp))
        total += sum((krho / (omega * tl.EPS_0) * current * w).tolist(), 0j)
    return -(omega * tl.EPS_0 / krho) * total


@pytest.mark.parametrize("freq", list(OMEGAS))
def test_AA_028_homogeneous(freq):
    """The register's second oracle: VAC, span -1 mm ... 0, z' = 0 (the top end), 0.5 mm
    (above), -0.4 mm (inside: the split of Sec. 4.2); k_rho = 0 excluded (the conversion)."""
    omega = OMEGAS[freq]
    z_g, z_p = -1.0 * MM, 0.0
    worst = 0.0
    for zp in (0.0, 0.5 * MM, -0.4 * MM):
        for krho in samples(R.k0_of(omega), z_p - z_g)[1:]:
            got = ports.voltage_kernel_spectral(VAC, omega, krho, z_g, z_p, zp)
            ref = homogeneous_reference(omega, krho, z_g, z_p, zp)
            err = rel(got, ref)
            worst = max(worst, err)
            assert err <= REL_028, (zp, krho, got, ref, err)
    log("AA_028_homogeneous", freq, worst=worst)


# ================================================= AA-028: single layer, closed form


def mp_kz(kt2, krho):
    """k_z = sqrt(k_t^2 - k_rho^2) with Im k_z <= 0 (AA-017, isotropic), in mpmath."""
    r = mpmath.sqrt(kt2 - krho**2)
    return -r if mpmath.im(r) > 0 else r


def slab_closed_form(eps_r, omega, krho, h):
    """Sec. 4.2 "Properties", first bullet: P~^Phi = u0 tanh(u h) / (u (eps_r u0 + u tanh(u h))),
    u = j k_z, on the grounded slab with the level on the interface under air (current mpmath
    precision)."""
    k0 = mpmath.mpf(omega) * mpmath.sqrt(mpmath.mpf(tl.MU_0) * mpmath.mpf(tl.EPS_0))
    eps_r = mpmath.mpc(eps_r)
    krho = mpmath.mpc(krho)
    h = mpmath.mpf(h)
    u = 1j * mp_kz(k0**2 * eps_r, krho)
    u0 = 1j * mp_kz(k0**2, krho)
    th = mpmath.tanh(u * h)
    return u0 * th / (u * (eps_r * u0 + u * th))


@pytest.mark.parametrize("name,eps_r", [("SP", EPS_SP), ("SP0", 4.34)])
def test_AA_028_slab_closed_form(name, eps_r):
    """SP, SP0: the single-layer closed form of Sec. 4.2 in mpmath at 30 digits, at every
    sample k_rho including 0, 1 and 2.5 GHz."""
    stack = STACKS[name]
    worst = 0.0
    with mpmath.workdps(MP_SLAB):
        for freq, omega in OMEGAS.items():
            for krho in samples(R.k0_of(omega), Z_SP):
                got = ports.voltage_kernel_spectral(stack, omega, krho, 0.0, Z_SP, Z_SP)
                ref = complex(slab_closed_form(eps_r, omega, krho, Z_SP))
                err = rel(got, ref)
                worst = max(worst, err)
                assert err <= REL_028, (freq, krho, got, ref, err)
    log("AA_028_slab_closed_form", name, worst=worst)


# ====================================================== AA-028: large k_rho, C_s/k_rho


LARGE_CASES = [("SP", 0.0, Z_SP, 1.0 / (EPS_SP + 1.0)),
               ("ML", 0.0, 0.8 * MM, 1.0 / (4.4 + 1.0)),
               ("STL", 0.0, 0.8 * MM, 1.0 / (2.0 * EPS_SP)),
               ("ML", 0.0, 0.6 * MM, 1.0 / (2.0 * 4.4))]
"""(stack, z_g, z_p = z', C_s of K^Phi at that level: 1/(eps_a + eps_b) on an interface,
1/(2 eps_r) inside a layer, as `greens.static_part_phi`)."""


@pytest.mark.parametrize("freq", list(OMEGAS))
def test_AA_028_large_krho(freq):
    """Sec. 4.2 "Properties", second bullet: k_rho P~^Phi -> C_s for z' = z_p at k_rho =
    1e6/h and 1e8/h; for z' above the span (ML, [0, 0.4 mm], z' = 0.8 mm) k_rho P~^Phi == 0 or
    |k_rho P~^Phi| <= 1e-12 |C_s(z')| at k_rho = 1e6/h."""
    omega = OMEGAS[freq]
    worst = 0.0
    for name, z_g, z_p, c_s in LARGE_CASES:
        h = z_p - z_g
        for krho in (1.0e6 / h, 1.0e8 / h):
            got = krho * ports.voltage_kernel_spectral(STACKS[name], omega, krho, z_g, z_p, z_p)
            err = rel(got, c_s)
            worst = max(worst, err)
            assert err <= REL_028, (name, z_p, krho, got, c_s, err)
    h = 0.4 * MM
    krho = 1.0e6 / h
    above = krho * ports.voltage_kernel_spectral(ML, omega, krho, 0.0, h, 0.8 * MM)
    assert above == 0 or abs(above) <= 1.0e-12 * abs(1.0 / (4.4 + 1.0)), above
    log("AA_028_large_krho", freq, worst=worst, above=abs(above))


# ========================================================= AA-028: the removable zero


def two_layer_reference(eps1, eps2, omega, krho, d1, d2):
    """P~^Phi(k_rho; 0, d1 + d2 | d1 + d2) on `pec` | eps1, d1 | eps2, d2 | air by an
    impedance transformation in mpmath (independent of the Gamma recursion of `tl`): Z_a =
    j Z_1 tan(k_z1 d1) (shorted line), Z_b = Z_2 (Z_a + j Z_2 tan(k_z2 d2))/(Z_2 + j Z_a
    tan(k_z2 d2)), V(top) = Z_b Z_0/(Z_b + Z_0) (1 A source), V(d1) = V(top)/(cos(k_z2 d2) +
    j (Z_2/Z_a) sin(k_z2 d2)), V(0) = 0; then the formula of Sec. 4.2 (isotropic layers)."""
    om = mpmath.mpf(omega)
    e0 = mpmath.mpf(tl.EPS_0)
    k0 = om * mpmath.sqrt(mpmath.mpf(tl.MU_0) * e0)
    krho = mpmath.mpc(krho)
    eps1 = mpmath.mpc(eps1)
    eps2 = mpmath.mpc(eps2)
    kz1 = mp_kz(k0**2 * eps1, krho)
    kz2 = mp_kz(k0**2 * eps2, krho)
    kz0 = mp_kz(k0**2, krho)
    z1 = kz1 / (om * e0 * eps1)
    z2 = kz2 / (om * e0 * eps2)
    z0 = kz0 / (om * e0)
    z_a = 1j * z1 * mpmath.tan(kz1 * d1)
    t2 = mpmath.tan(kz2 * d2)
    z_b = z2 * (z_a + 1j * z2 * t2) / (z2 + 1j * z_a * t2)
    v_top = z_b * z0 / (z_b + z0)
    v_mid = v_top / (mpmath.cos(kz2 * d2) + 1j * (z2 / z_a) * mpmath.sin(kz2 * d2))
    return -1j * om * e0 * (v_mid / kz1**2 + (v_top - v_mid) / kz2**2)


NEAR_KZD = (3.0e-2, 1.0e-2, 3.0e-3, 1.0e-3)
"""|k_z,n d_n| of the near-zero samples (Sec. 6)."""


def near_krhos(k_n, d_n):
    """k_rho = k_n (1 +- delta) with |k_z,n d_n| = t for t in NEAR_KZD: k_z^2 = k_n^2 (-+ 2 delta
    - delta^2). Below k_n, |k_z d_n| <= k_n d_n: a t beyond that has no sample there (ML at
    1 GHz, t = 3e-2 and 1e-2)."""
    out = []
    for t in NEAR_KZD:
        s = (t / (k_n * d_n)) ** 2
        out.append(k_n * (1.0 + (-1.0 + math.sqrt(1.0 + s))))
        if s < 1.0:
            out.append(k_n * (1.0 - (1.0 - math.sqrt(1.0 - s))))
    return out


@pytest.mark.parametrize("freq", list(OMEGAS))
def test_AA_028_near_zero(freq):
    """The removable zero (k_z,n^e)^2 -> 0 (Sec. 7 row "quotient"; G4: an mpmath reference at
    |k_z d| >= 1e-3 instead of the series): SP0 at k_rho -> k_1 against the slab closed form,
    ML at k_rho -> k_1, k_2 (the interior-layer bracket) against the two-layer impedance
    transformation, both at 50 digits."""
    omega = OMEGAS[freq]
    k0 = R.k0_of(omega)
    worst = 0.0
    d = 0.4 * MM
    used = 0
    with mpmath.workdps(MP_NEAR):
        for krho in near_krhos(k0 * math.sqrt(4.34), Z_SP):
            got = ports.voltage_kernel_spectral(SP0, omega, krho, 0.0, Z_SP, Z_SP)
            ref = complex(slab_closed_form(4.34, omega, krho, Z_SP))
            err = rel(got, ref)
            worst = max(worst, err)
            assert err <= REL_028, ("SP0", krho, got, ref, err)
        d2 = mpmath.mpf(0.8 * MM) - mpmath.mpf(d)
        for eps in (2.2, 4.4):
            for krho in near_krhos(k0 * math.sqrt(eps), d):
                got = ports.voltage_kernel_spectral(ML, omega, krho, 0.0, 0.8 * MM, 0.8 * MM)
                ref = complex(two_layer_reference(2.2, 4.4, omega, krho, mpmath.mpf(d), d2))
                err = rel(got, ref)
                worst = max(worst, err)
                assert err <= REL_028, ("ML", eps, krho, got, ref, err)
                used += 1
    log("AA_028_near_zero", freq, worst=worst, ml_samples=used)


def test_AA_028_zero_raises():
    """(k_z^e)^2 == 0 exactly (Q200): VAC (lossless, one layer) at k_rho = k_0, where
    k_t^2 - nu k_rho^2 is 0.0 in floating point (asserted first), raises ValueError naming
    the layer."""
    krho = R.k0_of(OMEGA1)
    assert tl.layer_constants("e", VAC, OMEGA1, krho)[0][0] == 0
    with pytest.raises(ValueError, match="layer 1"):
        ports.voltage_kernel_spectral(VAC, OMEGA1, krho, -1.0 * MM, 0.0, 0.0)


def test_AA_028_checks():
    """Each input error of Sec. 4.1 raises ValueError."""
    good = (SP, OMEGA1, 100.0, 0.0, Z_SP, Z_SP)
    assert math.isfinite(abs(ports.voltage_kernel_spectral(*good)))
    bad = [
        ("stack", "not a stack"), ("omega", 0.0), ("omega", -1.0), ("omega", math.nan),
        ("omega", True), ("krho", math.inf), ("krho", complex(1.0, math.inf)),
        ("krho", math.nan), ("krho", True), ("krho", "1"), ("z_g", Z_SP), ("z_g", 2.0 * MM),
        ("z_g", -1.0 * MM), ("z_g", math.nan), ("z_g", False), ("z_p", math.nan),
        ("zp", -1.0 * MM), ("zp", math.nan), ("zp", True),
    ]
    names = ("stack", "omega", "krho", "z_g", "z_p", "zp")
    for name, val in bad:
        args = list(good)
        args[names.index(name)] = val
        with pytest.raises(ValueError):
            ports.voltage_kernel_spectral(*args)
    with pytest.raises(ValueError):  # z_p beyond the top pec plane of STL
        ports.voltage_kernel_spectral(STL, OMEGA1, 100.0, 0.0, 1.7 * MM, Z_SP)


# ============================================================= AA-028a: the tables


def counting(monkeypatch, attempts=False):
    """A counting wrapper around `sommerfeld.s0` (monkeypatch); returns the list of calls,
    each (args, kwargs, result). With attempts=True every call is recorded when attempted,
    before the driver runs (result None), so a call that raises counts too."""
    calls = []
    real = sommerfeld.s0

    def wrapper(*args, **kwargs):
        if attempts:
            calls.append((args, kwargs, None))
            return real(*args, **kwargs)
        res = real(*args, **kwargs)
        calls.append((args, kwargs, res))
        return res

    monkeypatch.setattr(sommerfeld, "s0", wrapper)
    return calls


def build_k(stack, omega, rho_max=SP_RHO_MAX, **kw):
    t0 = time.process_time()
    k = tables.kernel_table("k_phi", stack, omega, Z_SP, Z_SP, rho_max, **kw)
    log("build", f"k_phi {kw}", cpu=time.process_time() - t0, nodes=k.nodes)
    return k


def build_p(stack, omega, z_g, z_p, z_level, rho_max=SP_RHO_MAX, **kw):
    t0 = time.process_time()
    p = ports.voltage_kernel_table(stack, omega, z_g, z_p, z_level, rho_max, **kw)
    log("build", f"p_phi z_level {z_level} {sorted(kw)}", cpu=time.process_time() - t0,
        nodes=p.nodes, calls=p.driver_calls, accuracy=p.accuracy, pieces=len(p.pieces),
        floor=p.floor_pieces, depth_limit=p.depth_limit_pieces, split=p.max_split_reached)
    return p


@functools.lru_cache(maxsize=None)
def cheap_k():
    """K^Phi table on SP, 2.5 GHz, tau_tab = 1e-4 (cheap; the settings and report tests)."""
    return build_k(SP, OMEGA25, tau_tab=1.0e-4)


@functools.lru_cache(maxsize=None)
def floor_k():
    """kq: the K^Phi table on SP, 2.5 GHz, tau_tab = 1e-5, c_N = 1e-4, c_h = 3 (non-default
    driver keyword); its port table has floor pieces (probe1: 3)."""
    return build_k(SP, OMEGA25, tau_tab=1.0e-5, c_n=1.0e-4, c_h=3.0)


SAME_CASES = {
    # name: (stack name, omega); z_g = 0, z_p = z_level = 0.8 mm, rho_max = 2.2 mm = k.rho_max
    "SP-1GHz": ("SP", OMEGA1), "SP-2.5GHz": ("SP", OMEGA25), "STLA-2.5GHz": ("STLA", OMEGA25),
    "cheap": ("SP", OMEGA25), "kq": ("SP", OMEGA25),
}
"""The same-level port tables of WP-08h Sec. 6.2: the slab tables (default settings), the
table on `cheap_k` and the table on `floor_k`."""


@functools.lru_cache(maxsize=None)
def k_of(name):
    """The K^Phi table of a case of SAME_CASES."""
    if name == "SP-2.5GHz":
        return M.sp_table("k_phi", Z_SP, Z_SP)
    if name == "cheap":
        return cheap_k()
    if name == "kq":
        return floor_k()
    stack_name, omega = SAME_CASES[name]
    return build_k(STACKS[stack_name], omega)


OTHER_LEVEL_CASES = {
    # name: (stack name, omega, tau_tab, z_g, z_p, z_level); rho_max = 2.2 mm
    "above": ("ML", OMEGA1, tables.TAU_TAB, 0.0, 0.4 * MM, 0.8 * MM),
    "below": ("ML", OMEGA1, tables.TAU_TAB, 0.4 * MM, 0.8 * MM, 0.2 * MM),
    "below-inside": ("SP", OMEGA1, 1.0e-4, 0.5 * MM, 0.8 * MM, 0.45 * MM),
}
"""The other-level cases (WP-08h Sec. 6.2; AA-028a oracle (i)): ML at 1 GHz with the level
above the span ("above") and below it in the lower layer ("below", z_g > 0, Q204), default
tau_tab; BELOW_INSIDE on SP at 1 GHz, tau_tab = 1e-4, the level 0.45 mm inside the substrate
below the span 0.5 | 0.8 mm (nearest end z_g; Q362 (a))."""
BELOW_INSIDE = "below-inside"

SAME_RAISED = "SP-2.5GHz-zg0.5"
"""A same-level case whose span does not start on the pec plane (WP-08h Sec. 6.2 c;
conformance review finding 1): SP at 2.5 GHz, z_g = 0.5 mm, z_p = z_level = 0.8 mm, on the
K^Phi table of (0.8 | 0.8) `cheap_k`; s = d(z_p) = 0.8 mm, not the span's 0.3 mm."""
SAME_RAISED_Z_G = 0.5 * MM


def zeta_of(name):
    """(zeta, z_e) of an other-level case, computed from its tuple: z_e the end of the span
    nearest z_level, zeta = |z_level - z_e| (Q199, Q362)."""
    _, _, _, z_g, z_p, z_level = OTHER_LEVEL_CASES[name]
    if z_level > z_p:
        return z_level - z_p, z_p
    return z_g - z_level, z_g


PCase = collections.namedtuple("PCase", "name p k calls stack omega")


@functools.lru_cache(maxsize=None)
def recorded(name):
    """The port table of a case of SAME_CASES or OTHER_LEVEL_CASES, built once per worker with
    the counting wrapper around `sommerfeld.s0` (the K^Phi table built before, not counted) and
    engine "python" (WP-10d-1): a `PCase` with the counted calls of the port table's build, in call
    order."""
    if name == SAME_RAISED:
        stack, omega, k = SP, OMEGA25, cheap_k()
        with pytest.MonkeyPatch.context() as mp:
            calls = counting(mp)
            p = build_p(stack, omega, SAME_RAISED_Z_G, Z_SP, Z_SP, k_table=k, engine="python")
    elif name in SAME_CASES:
        stack_name, omega = SAME_CASES[name]
        stack = STACKS[stack_name]
        k = k_of(name)
        with pytest.MonkeyPatch.context() as mp:
            calls = counting(mp)
            p = build_p(stack, omega, 0.0, Z_SP, Z_SP, k_table=k, engine="python")
    else:
        stack_name, omega, tau_tab, z_g, z_p, z_level = OTHER_LEVEL_CASES[name]
        stack = STACKS[stack_name]
        k = None
        kw = {} if tau_tab == tables.TAU_TAB else {"tau_tab": tau_tab}
        with pytest.MonkeyPatch.context() as mp:
            calls = counting(mp)
            p = build_p(stack, omega, z_g, z_p, z_level, engine="python", **kw)
    log("AA_028a_build", name, calls=p.driver_calls, pieces=len(p.pieces),
        n_max_used=max(pc[3] for pc in p.pieces), kept_max=max(len(pc[2]) for pc in p.pieces),
        accuracy=p.accuracy, k_calls=None if k is None else k.driver_calls)
    return PCase(name, p, k, tuple(calls), stack, omega)


SLAB_CASES = (("SP", "1GHz"), ("SP", "2.5GHz"), ("STLA", "2.5GHz"))


def slab_table(name, freq):
    """(k_table, port table) on SP or STL-A, z_g = 0, z_p = z_level = 0.8 mm, rho_max = 2.2 mm,
    default settings (tau_tab = 1e-6)."""
    r = recorded(f"{name}-{freq}")
    return r.k, r.p


def table_driver(k):
    """The driver keywords of a K^Phi table's settings (Q202), as the port table passes them."""
    return {key: val for key, val in k.settings.items() if key in tables._SAME_LEVEL_KEYWORDS}


def slab_difference(omega, krho):
    """D~ = P~^Phi - K~^Phi in closed form on the grounded slab SP (Sec. 4.2 "Properties",
    review F5): j omega eps_0 [V_i^e k_1^2/(k_rho^2 (k_rho^2 - k_1^2)) + V_i^h/k_rho^2], V_i^p
    at (z_p|z_p) by `tl.v_i`, k_1^2 = k_0^2 eps_r."""
    k1sq = R.k0_of(omega) ** 2 * EPS_SP
    v_e = tl.v_i("e", SP, omega, krho, Z_SP, Z_SP)
    v_h = tl.v_i("h", SP, omega, krho, Z_SP, Z_SP)
    krho2 = complex(krho) ** 2
    return 1j * (omega * tl.EPS_0) * (v_e * k1sq / (krho2 * (krho2 - k1sq)) + v_h / krho2)


@pytest.mark.parametrize("name,freq", SLAB_CASES, ids=["SP-1GHz", "SP-2.5GHz", "STLA-2.5GHz"])
def test_AA_028a_slab(name, freq):
    """The register oracle (i): `value` at 40 points (fixed seed) in (0, rho_max] against K_s +
    F_K + S_0{D~} (D~ in closed form on SP; on STL-A form B, Sec. 4.2a, independent of the
    P~^Phi code, not of `tl`; the asymmetric stripline replaces the symmetric STL, spec issue
    WP-07a-1), one driver call with zeta = 0, C_s = 0j; `regular(0.0)` against F_K(0) + D(0).
    Tolerance: the stated accuracy, asserted <= 1e-6 first (D132, D134: the table's own,
    tau_tab here)."""
    stack = STACKS[name]
    omega = OMEGAS[freq]
    k, p = slab_table(name, freq)
    assert p.same_level and p.kind == "p_phi"
    assert p.accuracy <= ACC_028A, p.accuracy
    tol = p.accuracy
    if name == "SP":
        def f(krho):
            return slab_difference(omega, krho)
    else:
        def f(krho):
            return port_refs.form_b(stack, omega, krho, 0.0, Z_SP)
    rng = random.Random(SEED)
    pts = [SP_RHO_MAX * (1.0 - rng.random()) for _ in range(N_POINTS)]
    worst = 0.0
    for rho in pts:
        ref = (greens.static_part_phi(stack, rho, Z_SP)
               + greens.regular_k_phi(stack, omega, rho, Z_SP).value
               + sommerfeld.s0(f, stack, omega, rho, 0.0, c_s=0j).value)
        err = rel(p.value(rho), ref)
        worst = max(worst, err)
        assert err <= tol, (rho, err, tol)
    ref0 = (greens.regular_k_phi(stack, omega, 0.0, Z_SP).value
            + sommerfeld.s0(f, stack, omega, 0.0, 0.0, c_s=0j).value)
    err0 = rel(p.regular(0.0), ref0)
    assert err0 <= tol, (err0, tol)
    log("AA_028a_slab", f"{name} {freq}", worst=worst, regular0=err0, accuracy=p.accuracy,
        nodes=p.nodes, calls=p.driver_calls, k_nodes=k.nodes)


def direct_value(r, rho):
    """The direct value of the port table of case r at rho through the public
    `voltage_kernel_spectral` and `sommerfeld.s0` (the node's code path): same level K_s(rho) +
    S_0{P~^Phi - C_s/k_rho} with zeta = 0, C_s = `greens._static_constant("phi", ...)` and the
    table's driver keywords (K_s = C_s/(2 pi rho)); other level S_0{P~^Phi} at z' = z_level with
    zeta to the nearest end of the span and retry set. Returns (P^Phi, the `S0Result`)."""
    p = r.p
    if p.same_level:
        c_s = greens._static_constant("phi", r.stack, p.z_p)

        def f(krho):
            return ports.voltage_kernel_spectral(r.stack, r.omega, krho, p.z_g, p.z_p, p.z_p)

        res = sommerfeld.s0(f, r.stack, r.omega, rho, 0.0, c_s=c_s, **table_driver(r.k))
        return c_s / (2.0 * math.pi * rho) + res.value, res
    zeta, _ = zeta_of(r.name)

    def f(krho):
        return ports.voltage_kernel_spectral(r.stack, r.omega, krho, p.z_g, p.z_p, p.z_level)

    res = sommerfeld.s0(f, r.stack, r.omega, rho, zeta, retry=True)
    return res.value, res


POINTWISE_CASES = list(SAME_CASES) + list(OTHER_LEVEL_CASES)
"""The cases of the pointwise test (WP-08h Sec. 6.2 b: all but the 25 MHz tables)."""


@pytest.mark.parametrize("name", POINTWISE_CASES)
def test_AA_028a_pointwise(name):
    """AA-028a oracle (i), pointwise (D52; WP-08h Sec. 6.1 (i), 6.2 b): `value` at rho > 0 (and
    `value(0)` for the other level) at N_POINTS random points (seed SEED, uniform in
    (0, rho_max]) plus 3 inside each piece (none a node) within max(tau_tab |P|, c_N N) + 2 E of
    the direct value (`direct_value`; N, E of the direct value). Not independent of the P~^Phi
    code (it tests pieces, estimate and chop). Logs the largest error / bound."""
    r = recorded(name)
    p = r.p
    rng = random.Random(SEED)
    pts = [p.rho_max * (1.0 - rng.random()) for _ in range(N_POINTS)]
    pts += T_TABLES.piece_points(p, rng, 3)
    if not p.same_level:
        pts.append(0.0)
    worst = 0.0
    for rho in pts:
        ref, res = direct_value(r, rho)
        err = abs(p.value(rho) - ref)
        bound = max(p.tau_tab * abs(ref), p.c_n * res.scale) + 2.0 * res.error
        worst = max(worst, err / bound)
        assert err <= bound, (name, rho, err, bound)
    log("AA_028a_pointwise", name, worst_err_bound=worst, points=len(pts),
        calls=p.driver_calls, pieces=len(p.pieces), tau_tab=p.tau_tab, accuracy=p.accuracy)


def check_rhos(p):
    """`rhos` of a port table = the Lobatto points of each piece at its n plus those of its
    ancestors at n_max that fall inside it (as AD-145a c, with the helpers of test_tables.py),
    and nothing else."""
    parents, _ = T_TABLES.halved(p.pieces)
    every = set()
    for rho_a, rho_b, _, n, depth, _, _ in p.pieces:
        own = set(T_TABLES.lobatto(rho_a, rho_b, n))
        above = set()
        for pa, pb in T_TABLES.ancestors(parents, rho_a, rho_b):
            above |= {rho for rho in T_TABLES.lobatto(pa, pb, p.n_max) if rho_a <= rho <= rho_b}
        assert len(T_TABLES.ancestors(parents, rho_a, rho_b)) == depth
        inside = {rho for rho in p.rhos if rho_a <= rho <= rho_b}
        assert inside == own | above, (rho_a, rho_b)
        every |= own | above
    assert every == set(p.rhos) and p.rhos == tuple(sorted(p.rhos))


@pytest.mark.parametrize("name", POINTWISE_CASES + [SAME_RAISED])
def test_AA_028a_pieces(name):
    """WP-08h Sec. 6.2 c (D97, D131 (ii), Q362 (a)): `scale` and `wavelength` recomputed by hand
    (the all-layers index): same level s = d(z_p) `==` the K^Phi table's scale, wavelength `==`
    its wavelength, also on SAME_RAISED (z_g = 0.5 mm: s = d(z_p) = 0.8 mm, not the span's
    min(d(z_g), d(z_p), z_p - z_g) = 0.3 mm); other level s = min(d(z_e), d(z_level), zeta) with z_e and zeta computed
    from the case tuple, on BELOW_INSIDE s = zeta = z_g - z_level (not d(z_p) and not
    |z_level - z_p|); the start pieces recomputed by step 4 `==` those rebuilt from `pieces`
    (`stored_starts`), for the same level (rho_max = k.rho_max) `==` those of the K^Phi table;
    `rhos` the Lobatto points of the pieces; driver_calls == len(rhos) == nodes == the counted
    `s0` calls, each rho once (rho = 0 included for the same level)."""
    r = recorded(name)
    p = r.p
    lam = T_TABLES.wavelength_of(r.stack, r.omega)
    assert p.wavelength == lam
    if p.same_level:
        s = T_TABLES.level_distance(r.stack, p.z_p)
        assert s == T_TABLES.scale_of(r.stack, p.z_p, p.z_p)
        assert p.scale == s == r.k.scale and p.wavelength == r.k.wavelength
        if name == SAME_RAISED:
            assert p.z_g == SAME_RAISED_Z_G and s == 0.8 * MM
            assert s != T_TABLES.scale_of(r.stack, p.z_g, p.z_p)
    else:
        zeta, z_e = zeta_of(name)
        s = min(T_TABLES.level_distance(r.stack, z_e),
                T_TABLES.level_distance(r.stack, p.z_level), zeta)
        assert p.scale == s, (name, p.scale, s)
        if name == BELOW_INSIDE:
            assert z_e == p.z_g and s == zeta == p.z_g - p.z_level
            assert s != T_TABLES.level_distance(r.stack, p.z_p)
            assert s != abs(p.z_level - p.z_p)
    _, starts = T_TABLES.start_pieces(p.rho_max, s, lam, p.c_lambda)
    assert T_TABLES.stored_starts(p) == starts
    if p.same_level:
        assert p.rho_max == r.k.rho_max
        assert T_TABLES.stored_starts(p) == T_TABLES.stored_starts(r.k)
    check_rhos(p)
    called = [args[3] for args, _, _ in r.calls]
    assert p.driver_calls == len(p.rhos) == p.nodes == len(r.calls) == len(set(called))
    assert set(called) == set(p.rhos)
    assert 0.0 in called
    log("AA_028a_pieces", name, scale=p.scale, wavelength=p.wavelength, starts=len(starts),
        pieces=len(p.pieces), calls=p.driver_calls)


def node_function(r):
    """The table's own node function for case r, each rho once (cached): same level
    `ports._same_level_value` with c_s = k.c_s and the driver keywords of k.settings; other
    level `ports._voltage_value` with zeta (to the nearest end) and the default driver."""
    p = r.p
    cache = {}
    if p.same_level:
        driver = table_driver(r.k)

        def fn(rho):
            return ports._same_level_value(r.stack, r.omega, rho, p.z_g, p.z_p, r.k.c_s, driver)
    else:
        zeta, _ = zeta_of(r.name)

        def fn(rho):
            return ports._voltage_value(r.stack, r.omega, rho, p.z_g, p.z_p, p.z_level, zeta,
                                        {})

    def direct(rho):
        if rho not in cache:
            cache[rho] = fn(rho)
        return cache[rho]

    return direct


def rule_settings(r):
    """The settings the node tolerance of case r must use: same level the K^Phi table's
    (c_s = k.c_s, tau_tab = k.tau_tab, not half of it; c_N = k.c_n), other level those of the
    case tuple (c_N = C_N). A record that `test_tables.sample_of` reads."""
    if r.p.same_level:
        return types.SimpleNamespace(same_level=True, c_s=r.k.c_s, tau_tab=r.k.tau_tab,
                                     c_n=r.k.c_n)
    return types.SimpleNamespace(same_level=False, c_s=0.0,
                                 tau_tab=OTHER_LEVEL_CASES[r.name][2], c_n=tables.C_N)


@pytest.mark.parametrize("name", ["SP-2.5GHz", "kq", "below", BELOW_INSIDE])
def test_AA_028a_acceptance(name):
    """WP-08h Sec. 6.2 d (D52, D131, D134 (ii), Q360 (a)): on every stored piece, from the
    table's own node function (`node_function`) and the rule's settings (`rule_settings`):
    the stored coefficients equal the kept first m coefficients of the test's DCT-I of h_j
    within 1e-13 max |h_j| (h_j = c + rho_j F_j for the same level, c = C_s/(2 pi); F_j for the
    other level); at the stored n est <= tol = min_j t_j with |P_j| = |C_s/(2 pi rho_j) + F_j|
    (times rho_j; tau_tab |c| at rho = 0) or |F_j|, at n/2 (n > n_start) the estimate fails, a
    halved parent fails at n_max, stored estimate and tolerance as replayed
    (`test_tables.replay`); the chop to the budget 1/2 min t'_j with the smallest kept count
    (`test_tables.check_chop`). No piece at the limit."""
    r = recorded(name)
    p = r.p
    direct = node_function(r)
    ref = rule_settings(r)

    def sample(rho):
        return T_TABLES.sample_of(ref, direct(rho), rho)

    worst_c = 0.0
    for rho_a, rho_b, coefficients, n, *_ in p.pieces:
        h = [sample(rho).h for rho in T_TABLES.lobatto(rho_a, rho_b, n)]
        h_max = max(abs(v) for v in h)
        mine = T_TABLES.dct_numpy(h)
        for i, c_i in enumerate(coefficients):
            worst_c = max(worst_c, abs(c_i - mine[i]) / h_max)
            assert abs(c_i - mine[i]) <= T_TABLES.REL_ROUND * h_max, (name, rho_a, i)
    at_limit, worst = T_TABLES.replay(name, p.pieces, sample, p.n_start, p.n_max)
    assert at_limit == 0 == p.depth_limit_pieces
    T_TABLES.check_chop(name, p, lambda nodes: [sample(rho) for rho in nodes])
    log("AA_028a_acceptance", name, worst_est_tol=worst, worst_coefficient=worst_c,
        pieces=len(p.pieces), degrees=[pc[3] for pc in p.pieces],
        kept=[len(pc[2]) for pc in p.pieces])


def test_AA_028a_interface():
    """Q198, WP-08h Sec. 6.2 e (D95, Q358 (a)): the same-level table passes `mom._check_kernel`
    and `cell_pair_integral` (same cell and an adjacent cell on SP, weights "1", "1"; the value
    differs from the K^Phi table's); `a_element` / `v_element` given it raise; it is not a
    `tables.KernelTable`; `c_s == k.c_s`; `regular(rho > 0) ==` (Clenshaw p - c)/rho with
    p = `tables._evaluate` and c = c_s/(2 pi); `value(rho) == c_s/(2 pi rho) + regular(rho)`;
    `regular(0.0) == f_zero ==` the node function at 0; `value(0.0)` raises; the arrays against
    the scalars within 1e-13 of the largest |h_j| of the table's samples (`regular` compared as
    rho |difference|, `==` f_zero at 0; D95 as amended); range errors; the table pickles and
    deep-copies to an equal table."""
    r = recorded("SP-2.5GHz")
    k, p = r.k, r.p
    a = 0.5 * MM
    p_cell = (0.0, 0.0, a, a, Z_SP)
    q_cell = (a, 0.0, 2.0 * a, a, Z_SP)
    mom._check_kernel(p, p_cell, q_cell)
    for q in (p_cell, q_cell):
        res = mom.cell_pair_integral(p, SP, p_cell, "1", q, "1")
        ref = mom.cell_pair_integral(k, SP, p_cell, "1", q, "1")
        assert math.isfinite(abs(res.value)) and res.value != ref.value
    mesh = M.grid_mesh(a, [(0, 0), (1, 0), (2, 0)], z=Z_SP)
    with pytest.raises(ValueError):
        mom.a_element(mesh, 0, 0, {("g_a_xx", Z_SP, Z_SP): p}, SP, OMEGA25)
    with pytest.raises(ValueError):
        mom.v_element(mesh, 0, 0, {("k_phi", Z_SP, Z_SP): p}, SP, OMEGA25)
    assert not isinstance(p, tables.KernelTable)
    assert p.c_s == k.c_s
    c = p.c_s / (2.0 * math.pi)
    zero = ports._same_level_value(SP, OMEGA25, 0.0, 0.0, Z_SP, k.c_s, table_driver(k))
    assert p.regular(0.0) == p.f_zero == zero.value
    ends = sorted({pc[0] for pc in p.pieces} | {p.rho_max})
    rhos = sorted(set(ends + [1.0e-5, 0.3 * MM, 1.1 * MM, SP_RHO_MAX]))
    for rho in rhos:
        if rho == 0.0:
            continue
        h = tables._evaluate(p.pieces, p.starts, rho)
        assert p.regular(rho) == (h - c) / rho
        assert p.value(rho) == p.c_s / (2.0 * math.pi * rho) + p.regular(rho)
    h_max = 0.0
    for args, _, res in r.calls:
        rho = args[3]
        h_max = max(h_max, abs(c if rho == 0.0 else c + rho * res.value))
    tol = 1.0e-13 * h_max
    arr = np.array(rhos)
    reg = p.regular_array(arr)
    positive = [rho for rho in rhos if rho > 0.0]
    val = p.value_array(np.array(positive))
    for i, rho in enumerate(rhos):
        if rho == 0.0:
            assert complex(reg[i]) == p.f_zero
            continue
        assert rho * abs(complex(reg[i]) - p.regular(rho)) <= tol, rho
    for i, rho in enumerate(positive):
        assert rho * abs(complex(val[i]) - p.value(rho)) <= tol, rho
    with pytest.raises(ValueError):
        p.value(0.0)
    with pytest.raises(ValueError):
        p.regular(SP_RHO_MAX * 1.01)
    with pytest.raises(ValueError):
        p.value_array(np.array([0.0, 1.0e-4]))
    with pytest.raises(ValueError):
        p.regular_array(np.array([0.0, SP_RHO_MAX * 1.01]))
    assert pickle.loads(pickle.dumps(p)) == p
    assert copy.deepcopy(p) == p
    log("AA_028a_interface", "SP 2.5GHz", h_max=h_max, points=len(rhos))


@pytest.mark.parametrize("name", ["cheap", "kq", SAME_RAISED, "above", BELOW_INSIDE])
def test_AA_028a_repeated(name):
    """AD-145c for both port tables (AA-028a; mom-assembly.md Sec. 5.5 step 9 "Also for the port
    tables"): same level (h = rho P^Phi = C_s/(2 pi) + rho F_P) and a level outside the span (h =
    rho times the tabulated P^Phi), as `test_tables.test_AD_145c_repeated`, within
    `test_tables.REL_REPEATED` of the largest |h|; and the refusals of `regular_array`."""
    p = recorded(name).p
    T_TABLES.check_repeated("AA_028a_repeated", name, p)
    for bad in ([math.nan], [-1.0e-9], [math.nextafter(p.rho_max, math.inf)], [[0.0]]):
        with pytest.raises(ValueError):
            p.repeated_integrals(np.array(bad))


def test_AA_028a_settings(monkeypatch):
    """Q202, Q359 (a), D50 (WP-08h Sec. 6.2 f): with k_table all its settings are used: on
    `cheap_k` tau_tab == k.tau_tab (1e-4, not half of it) and c_n, n_start, n_max, max_split,
    c_lambda == k's, settings == k.settings and the port table's own "engine" (`recorded`); on kq
    (c_N = 1e-4, c_h = 3) settings == the inherited ones and "engine", floor pieces > 0, every
    counted `s0` call carries c_h = 3.0, zeta = 0, C_s = kq.c_s and no retry keyword, one call per
    rho; a k_table with n_max = 32,
    n_start = 4, max_split = 10, c_lambda = 0.5 passes them on (fields, start pieces, settings). With k_table
    every keyword given raises before any driver call (each setting also at its default, the
    driver keywords, the keywords before WP-08h); so do the k_table and level errors, the
    guards of the other-level settings, the old keywords there (unknown driver keywords), more
    than MAX_START_PIECES start pieces, and a k_table altered to n_max = 12."""
    k = cheap_k()
    p = recorded("cheap").p
    assert p.tau_tab == k.tau_tab == 1.0e-4
    for name in ("c_n", "n_start", "n_max", "max_split", "c_lambda"):
        assert getattr(p, name) == getattr(k, name), name
    own = {"engine": "python"}
    assert k.settings == {"tau_tab": 1.0e-4} and p.settings == {**k.settings, **own}
    kq = floor_k()
    inherited = {"tau_tab": 1.0e-5, "c_n": 1.0e-4, "c_h": 3.0}
    assert kq.settings == inherited
    rq = recorded("kq")
    pq = rq.p
    assert pq.settings == {**inherited, **own} and pq.tau_tab == 1.0e-5 and pq.c_n == 1.0e-4
    assert pq.floor_pieces > 0
    assert len(rq.calls) == pq.driver_calls == len({args[3] for args, _, _ in rq.calls}) > 0
    for args, kwargs, _ in rq.calls:
        assert args[4] == 0.0 and kwargs["c_s"] == kq.c_s, (args[3:], kwargs)
        assert kwargs["c_h"] == 3.0 and "retry" not in kwargs, (args[3:], kwargs)
    kc = build_k(SP, OMEGA25, tau_tab=1.0e-4, n_start=4, n_max=32, max_split=10,
                 c_lambda=0.5)
    pc = build_p(SP, OMEGA25, 0.0, Z_SP, Z_SP, k_table=kc)
    for name in ("tau_tab", "c_n", "n_start", "n_max", "max_split", "c_lambda"):
        assert getattr(pc, name) == getattr(kc, name), name
    assert pc.n_start == 4 != tables.N_START
    assert pc.settings == kc.settings == {"tau_tab": 1.0e-4, "n_start": 4, "n_max": 32,
                                          "max_split": 10, "c_lambda": 0.5}
    assert T_TABLES.stored_starts(pc) == T_TABLES.stored_starts(kc)
    calls = counting(monkeypatch)
    args = (SP, OMEGA25, 0.0, Z_SP, Z_SP, SP_RHO_MAX)
    for kw in ({"tau_tab": 1.0e-4}, {"tau_tab": tables.TAU_TAB}, {"c_n": tables.C_N},
               {"c_n": 1.0e-4}, {"n_start": tables.N_START}, {"n_start": 4},
               {"n_max": tables.N_MAX}, {"n_max": 32}, {"max_split": tables.MAX_SPLIT},
               {"max_split": 3}, {"c_lambda": tables.C_LAMBDA}, {"c_lambda": 0.5},
               {"a": 100.0}, {"c_h": 1.0}, {"path_options": None}, {"tail_options": {}},
               {"difference_factor": 0.5}, {"max_depth": 16}, {"initial_intervals": 8}):
        with pytest.raises(ValueError):
            ports.voltage_kernel_table(*args, k_table=k, **kw)
    other = (ML, OMEGA25, 0.0, 0.4 * MM, 0.8 * MM, SP_RHO_MAX)
    wrong = [
        ((SP, OMEGA25, 0.0, Z_SP, Z_SP, SP_RHO_MAX), {}),  # k_table missing
        (other, {"k_table": k}),  # other level
        (args, {"k_table": dataclasses.replace(k, kind="g_a_xx")}),
        (args, {"k_table": dataclasses.replace(k, z_m=0.4 * MM, z_n=0.4 * MM)}),
        (args, {"k_table": dataclasses.replace(k, rho_max=SP_RHO_MAX / 2.0)}),
        (args, {"k_table": "not a table"}),
        (args, {"k_table": dataclasses.replace(k, n_max=12)}),  # an altered k_table
        ((ML, OMEGA25, 0.4 * MM, 0.8 * MM, 0.4 * MM, SP_RHO_MAX), {}),  # z_level == z_g
        ((ML, OMEGA25, 0.0, 0.8 * MM, 0.4 * MM, SP_RHO_MAX), {}),  # z_level inside the span
        ((SP, OMEGA25, Z_SP, 0.0, Z_SP, SP_RHO_MAX), {"k_table": k}),  # z_g > z_p
        ((SP, OMEGA25, 0.0, Z_SP, 0.0, SP_RHO_MAX), {}),  # z_level on the pec plane
        ((STL, OMEGA25, 0.0, 1.6 * MM, 1.6 * MM, SP_RHO_MAX), {}),  # z_p on the top pec
        ((tl.Stack([tl.Layer(4.4, 3.3, 1, 1), layer(1.0)], [Z_SP], "pec", "halfspace",
                   z_bottom=0.0), OMEGA25, 0.0, Z_SP, Z_SP, SP_RHO_MAX), {"k_table": k}),
        ((SP, 0.0, 0.0, Z_SP, Z_SP, SP_RHO_MAX), {"k_table": k}),
        ((SP, OMEGA25, 0.0, Z_SP, Z_SP, 0.0), {"k_table": k}),
        (other, {"max_depth": 21}),
        (other, {"initial_intervals": 0}),
        (other, {"zeta": 1.0}),
        (other, {"difference_factor": 0.5}),
        (other, {"max_depth": 16}),
        (other, {"initial_intervals": 8}),
        (other, {"n_max": 12}),
        (other, {"n_start": 1}),
        (other, {"max_split": 21}),
        (other, {"n_max": 2048}),
        (other, {"c_lambda": 0.0}),
        (other, {"c_n": -1.0}),
        (other, {"tau_tab": 0.0}),
    ]
    for pos, kw in wrong:
        with pytest.raises(ValueError):
            ports.voltage_kernel_table(*pos, **kw)
    with pytest.raises(ValueError, match="c_lambda"):
        ports.voltage_kernel_table(*other, c_lambda=1.0e-9)
    assert calls == []


def test_AA_028a_k_table_other_stack(monkeypatch):
    """WP-07b Sec. 4b item 1: a k_table whose C_s differs from the C_s of K^Phi at z_p of the
    stack passed (a k_table of SP given with SP0, the lossless SP) raises ValueError before any
    driver call; the same k_table with SP passes that check (`test_AA_028a_settings`). The
    match is on the guard's own message, and the driver calls are counted when attempted (WP-08h
    Sec. 6.3: without the guard the first `s0` call raises a "C_s" message of its own)."""
    k = cheap_k()
    calls = counting(monkeypatch, attempts=True)
    msg = "differs from the C_s of K\\^Phi at z_p"
    with pytest.raises(ValueError, match=msg):
        ports.voltage_kernel_table(SP0, OMEGA25, 0.0, Z_SP, Z_SP, SP_RHO_MAX, k_table=k)
    with pytest.raises(ValueError, match=msg):
        ports.voltage_kernel_table(SP16, OMEGA25, 0.0, Z_SP, Z_SP, SP_RHO_MAX, k_table=k)
    assert calls == []


def test_AA_028a_settings_other_level():
    """D50 for the other level (WP-08h Sec. 6.2 g): the table and driver keywords given with a
    non-default value are recorded as `kernel_table` records them, the defaults not; the
    fields are the settings used."""
    p = build_p(ML, OMEGA25, 0.0, 0.4 * MM, 0.8 * MM, tau_tab=1.0e-3, c_n=tables.C_N,
                c_retry=sommerfeld.C_RETRY, n_max=32)
    assert p.settings == {"tau_tab": 1.0e-3, "n_max": 32}
    assert p.tau_tab == 1.0e-3 and p.n_max == 32


def check_report(r):
    """The report of a port table recomputed (D132, D93; WP-08h Sec. 6.2 h): `driver_calls` ==
    the counted `s0` calls; `max_node_error` the largest E over the nodes of the accepted
    pieces and rho = 0 (same level), from the node function; `floor_pieces`,
    `max_floor_ratio`, `max_split_reached`, `depth_limit_pieces` recomputed from the pieces;
    `accuracy == max(tau_tab, the largest floor ratio of a floor piece)`. Returns that largest
    floor ratio."""
    p = r.p
    assert p.driver_calls == len(r.calls)
    direct = node_function(r)
    ref = rule_settings(r)
    nodes = {0.0} if p.same_level else set()
    floor_pieces = 0
    largest = 0.0
    for rho_a, rho_b, _, n, *_ in p.pieces:
        own = T_TABLES.lobatto(rho_a, rho_b, n)
        nodes |= set(own)
        ratios = [s.ratio for s in (T_TABLES.sample_of(ref, direct(rho), rho) for rho in own)
                  if s.ratio is not None]
        if ratios:
            floor_pieces += 1
            largest = max(largest, max(ratios))
    assert p.max_node_error == max(direct(rho).error for rho in nodes)
    assert p.max_split_reached == max(pc[4] for pc in p.pieces)
    assert p.depth_limit_pieces == 0
    assert p.floor_pieces == floor_pieces
    assert p.max_floor_ratio == largest / p.tau_tab
    assert p.accuracy == max(p.tau_tab, largest)
    return largest


def test_AA_028a_report():
    """D132, D93, D134 (v) (WP-08h Sec. 6.2 h): on the tables on `cheap_k` and kq the report is
    recomputed (`check_report`); kq's accuracy > tau_tab (the floor). The depth-limit case: a
    k_table at its limit (tau_tab 1e-8, n_max 8, max_split 0) gives a port table that inherits
    those settings, has pieces at the limit and accuracy inf (its own); the other level with
    the same settings (ML "above") likewise."""
    for name in ("cheap", "kq"):
        r = recorded(name)
        largest = check_report(r)
        log("AA_028a_report", name, accuracy=r.p.accuracy, floor=r.p.floor_pieces,
            largest_floor_ratio=largest, calls=r.p.driver_calls)
    assert recorded("cheap").p.accuracy == 1.0e-4
    pq = recorded("kq").p
    assert pq.accuracy > pq.tau_tab and pq.floor_pieces > 0
    k0 = build_k(SP, OMEGA25, tau_tab=1.0e-8, n_max=8, max_split=0)
    assert k0.depth_limit_pieces > 0 and k0.accuracy == math.inf
    p0 = build_p(SP, OMEGA25, 0.0, Z_SP, Z_SP, k_table=k0)
    assert (p0.tau_tab, p0.n_max, p0.max_split) == (1.0e-8, 8, 0)
    assert p0.settings == k0.settings
    assert p0.depth_limit_pieces > 0 and p0.accuracy == math.inf
    _, _, _, z_g, z_p, z_level = OTHER_LEVEL_CASES["above"]
    q0 = build_p(ML, OMEGA1, z_g, z_p, z_level, tau_tab=1.0e-8, n_max=8, max_split=0)
    assert q0.depth_limit_pieces > 0 and q0.accuracy == math.inf
    log("AA_028a_report", "limit", same=p0.depth_limit_pieces, other=q0.depth_limit_pieces)


@pytest.mark.parametrize("case", list(OTHER_LEVEL_CASES))
def test_AA_028a_other_level(case):
    """No singular part. ML, 1 GHz: "above": z_g = 0, z_p = 0.4 mm, z_level = 0.8 mm (Sec. 6);
    "below": z_g = 0.4 mm (z_g > 0 allowed, Q204), z_p = 0.8 mm, z_level = 0.2 mm inside the
    lower layer (spec note 4: the level below the span); BELOW_INSIDE: SP, 1 GHz, tau_tab
    1e-4, the span 0.5 | 0.8 mm, z_level = 0.45 mm (nearest end z_g). Every counted `s0` call
    of the table has zeta = the distance from z_level to the nearest end of the span (computed
    from the case tuple) and retry set (Q199). `value` at 40 points against `s0` on
    `voltage_kernel_spectral` with the same zeta and retry. Not independent of the spectral
    code (module docstring). Tolerance: the stated accuracy, asserted finite first."""
    r = recorded(case)
    p = r.p
    zeta, _ = zeta_of(case)
    if case != BELOW_INSIDE:
        assert zeta == pytest.approx({"above": 0.4, "below": 0.2}[case] * MM, rel=1e-12)
    assert p.same_level is False and p.c_s == 0 and p.f_zero is None
    assert math.isfinite(p.accuracy)
    assert len(r.calls) == p.driver_calls > 0
    for args, kwargs, _ in r.calls:
        assert args[4] == zeta and kwargs.get("retry") is True, (args[3:], kwargs)
    rng = random.Random(SEED)
    pts = [p.rho_max * (1.0 - rng.random()) for _ in range(N_POINTS)]
    worst = 0.0
    for rho in pts:
        ref, _ = direct_value(r, rho)
        err = rel(p.value(rho), ref)
        worst = max(worst, err)
        assert err <= p.accuracy, (rho, err, p.accuracy)
    log("AA_028a_other_level", case, worst=worst, accuracy=p.accuracy, nodes=p.nodes)


# ======================================== AA-028a (ii): node values (WP-07a2, D104; Q361 (a))

FREQS13 = (25e6, 50e6, 100e6, 150e6, 200e6, 300e6, 400e6, 500e6, 600e6, 1e9, 2.5e9, 5e9, 10e9)
"""The 13 frequencies of AA-028a (ii), Hz (WP-07a2 Sec. 6)."""
NODE_STACKS = {
    # name: (stack, z_p); z_g = 0 (the bottom pec plane)
    "SP": (SP, Z_SP), "SP0": (SP0, Z_SP), "SP16": (SP16, 1.6 * MM),
    "ML-0.4": (ML, 0.4 * MM), "ML-0.8": (ML, 0.8 * MM),
    "MLL-0.4": (MLL, 0.4 * MM), "MLL-0.8": (MLL, 0.8 * MM), "STLA": (STLA, Z_SP),
}
"""The 8 stacks of WP-07a2 Sec. 6."""


def omega_of(freq):
    return 2.0 * math.pi * freq


def node(stack, omega, rho, z_p):
    """Delta = F_P - F_K at rho (Q361 (a)): F_P the code's node `ports._same_level_value`
    (z_g = 0, the C_s of K^Phi at z_p from `greens._static_constant`, default driver keywords),
    F_K = `greens.regular_k_phi` (test side). Returns a record with value = Delta, p = the F_P
    result, k = the F_K result."""
    c_s = greens._static_constant("phi", stack, z_p)
    f_p = ports._same_level_value(stack, omega, rho, 0.0, z_p, c_s, {})
    f_k = greens.regular_k_phi(stack, omega, rho, z_p)
    return types.SimpleNamespace(value=f_p.value - f_k.value, p=f_p, k=f_k)


def driver_ref(spectral, stack, omega, rho, z_p):
    """S_0{D~_ref} with zeta = 0, C_s = 0j: one driver call on a reference D~ (z_g = 0)."""
    def f(krho):
        return spectral(stack, omega, krho, 0.0, z_p)
    return sommerfeld.s0(f, stack, omega, rho, 0.0, c_s=0j).value


def check_node(case, nd, ref):
    """|Delta - Delta_ref| <= NODE_TOL |F_P| (D105); returns the error relative to |F_P|."""
    err = abs(nd.value - ref) / abs(nd.p.value)
    assert err <= NODE_TOL, (case, err, nd.value, ref)
    return err


@pytest.mark.parametrize("name", list(NODE_STACKS))
def test_AA_028a_node_form_b(name):
    """AA-028a (ii), D105, Q361 (a): Delta = F_P - F_K (`node`) at rho = 0 and 0.5 mm (2 and
    7.2 mm with PYMOM_SLOW_TAIL_REFS=1) and FREQS13 returns (no raise; Q206) and agrees with
    S_0{form B}
    (port-excitation.md Sec. 4.2a). Form B is independent of the P~ and K~ assembly, **not of
    the TLGF**: it shares `tl` with the code (declared). Tolerance 1e-10 |F_P|."""
    stack, z_p = NODE_STACKS[name]
    rhos = (0.0, 0.5 * MM) + ((2.0 * MM, 7.2 * MM) if SLOW_REFS else ())
    worst = 0.0
    t0 = time.process_time()
    for freq in FREQS13:
        omega = omega_of(freq)
        for rho in rhos:
            nd = node(stack, omega, rho, z_p)
            ref = driver_ref(port_refs.form_b, stack, omega, rho, z_p)
            worst = max(worst, check_node((name, freq, rho), nd, ref))
    log("AA_028a_node_form_b", name, worst=worst, nodes=len(rhos) * len(FREQS13),
        cpu=time.process_time() - t0)


def test_AA_028a_node_one_medium():
    """AA-028a (ii), Q205: on STL (one medium between pec planes) Delta == 0 analytically
    (port-excitation.md Sec. 4.2a.3.2); the node at rho = 0, 0.5, 2, 7.2 mm and FREQS13
    returns and |Delta| <= 1e-10 |F_P| (D105)."""
    worst = 0.0
    t0 = time.process_time()
    for freq in FREQS13:
        for rho in (0.0, 0.5 * MM, 2.0 * MM, 7.2 * MM):
            nd = node(STL, omega_of(freq), rho, Z_SP)
            worst = max(worst, check_node(("STL", freq, rho), nd, 0.0))
    log("AA_028a_node_one_medium", "STL", worst=worst, cpu=time.process_time() - t0)


MP_FAST = {("ML-0.4", 25e6, 0.0), ("MLL-0.8", 100e6, 0.0), ("STLA", 25e6, 0.0),
           ("SP16", 10e9, 0.0)}
"""The mpmath nodes of `make check` (WP-07a2 Sec. 6); the others with slow refs."""
MP_CASES = ([(name, freq, 0.0) for name in NODE_STACKS for freq in (25e6, 100e6, 1e9, 10e9)]
            + [(name, freq, 2.0 * MM) for name in ("SP", "ML-0.4", "MLL-0.8", "STLA")
               for freq in (25e6, 1e9)])
"""The 40 mpmath nodes of WP-07a2 Sec. 10."""


@pytest.mark.parametrize("name,freq,rho", MP_CASES,
                         ids=[f"{n}-{f:.0e}-{r / MM:g}mm" for n, f, r in MP_CASES])
def test_AA_028a_node_mpmath(name, freq, rho):
    """AA-028a (ii), D105: the node against S_0 of the subtraction P~^Phi - K~^Phi evaluated in
    mpmath with a transfer-matrix TLGF (`port_refs.mp_difference`), independent of `tl` and of
    form B. Four nodes in `make check`, all 40 with PYMOM_SLOW_TAIL_REFS=1. Tolerance
    1e-10 |F_P|."""
    if not SLOW_REFS and (name, freq, rho) not in MP_FAST:
        pytest.skip("mpmath node: runs only with PYMOM_SLOW_TAIL_REFS=1 (make slow-refs)")
    stack, z_p = NODE_STACKS[name]
    omega = omega_of(freq)
    t0 = time.process_time()
    nd = node(stack, omega, rho, z_p)
    ref = driver_ref(port_refs.mp_difference, stack, omega, rho, z_p)
    err = check_node((name, freq, rho), nd, ref)
    log("AA_028a_node_mpmath", f"{name} {freq:.0e} {rho}", err=err,
        cpu=time.process_time() - t0)


def old_difference(stack, omega, krho, z_g, z_p):
    """The WP-07a integrand (Q197 (a)), test-side: the cut-point sum minus K~^Phi."""
    return (ports._voltage_kernel(stack, omega, krho, z_g, z_p, z_p)
            - kernels.k_phi_spectral(stack, omega, krho, z_p, z_p))


@pytest.mark.parametrize("name", list(NODE_STACKS))
def test_AA_028a_node_old(name):
    """AA-028a (ii), D105: agreement with the WP-07a node (one `s0` call on P~^Phi - K~^Phi,
    zeta = 0, C_s = 0j; Q197 (a)) at 1, 2.5, 5, 10 GHz and rho = 0, 2 mm, where it converged
    in the design measurement; a raise of the old node fails the test. **Not independent**:
    the same spectral functions as F_P and F_K (a regression check against WP-07a).
    Tolerance 1e-10 |F_P|."""
    stack, z_p = NODE_STACKS[name]
    worst = 0.0
    t0 = time.process_time()
    for freq in (1e9, 2.5e9, 5e9, 10e9):
        omega = omega_of(freq)
        for rho in (0.0, 2.0 * MM):
            nd = node(stack, omega, rho, z_p)
            ref = driver_ref(old_difference, stack, omega, rho, z_p)
            worst = max(worst, check_node((name, freq, rho), nd, ref))
    log("AA_028a_node_old", name, worst=worst, cpu=time.process_time() - t0)


@pytest.mark.parametrize("name,freq,rho", [("SP", 1e9, 0.0), ("ML-0.4", 25e6, 2.0 * MM)])
def test_AA_028a_node_parts(name, freq, rho, monkeypatch):
    """D134 (i), code identity (==): the node `ports._same_level_value` is one counted `s0`
    call; its integrand == `ports._voltage_kernel` at z' = z_p at two k_rho; its arguments
    zeta = 0, c_s == complex(`greens._static_constant("phi", stack, z_p)`), no retry keyword,
    the result not retried; the result == the test's own `sommerfeld.s0` call with the same
    arguments."""
    stack, z_p = NODE_STACKS[name]
    omega = omega_of(freq)
    c_s = greens._static_constant("phi", stack, z_p)
    calls = counting(monkeypatch)
    res = ports._same_level_value(stack, omega, rho, 0.0, z_p, c_s, {})
    monkeypatch.undo()
    assert len(calls) == 1 and calls[0][2] is res
    args, kwargs, _ = calls[0]
    assert args[1:5] == (stack, omega, rho, 0.0)
    assert kwargs["c_s"] == complex(c_s) and "retry" not in kwargs, kwargs
    assert not res.retried
    f_p = args[0]
    for krho in (0.3 * R.k0_of(omega), 1.0e4 + 2.0j):
        assert f_p(krho) == ports._voltage_kernel(stack, omega, krho, 0.0, z_p, z_p)

    def own(krho):
        return ports._voltage_kernel(stack, omega, krho, 0.0, z_p, z_p)

    assert res == sommerfeld.s0(own, stack, omega, rho, 0.0, c_s=c_s)


LOWF_CASES = {"SP": SP, "ML": ML, "STL": STL}
"""The 25 MHz table cases (z_g = 0, z_p = z_level = 0.8 mm; AA-028a (i))."""


@pytest.mark.parametrize("name", list(LOWF_CASES))
def test_AA_028a_low_frequency(name):
    """AA-028a (i) at 25 MHz (Q206, Q205): k_table at tau_tab = 1e-4, rho_max = 2.2 mm; the
    port table is built; its stated accuracy is asserted <= 1e-4 first (D134); `regular(0.0)`
    against F_K(0) + Delta_ref(0) and `value` at 10 points (seed SEED, uniform in
    (0, rho_max], as `_slab`) against K_s + F_K + Delta_ref, Delta_ref = S_0{form B} (zeta = 0,
    C_s = 0j; SP, ML) or 0 (STL). STL: no piece halved (`max_split_reached == 0`) and the start
    pieces those of k (P^Phi = K^Phi in one medium). Tolerance: the stated accuracy."""
    stack = LOWF_CASES[name]
    omega = omega_of(25e6)
    k = build_k(stack, omega, tau_tab=1.0e-4)
    p = build_p(stack, omega, 0.0, Z_SP, Z_SP, k_table=k)
    assert p.accuracy <= ACC_LOWF, p.accuracy
    tol = p.accuracy
    if name == "STL":
        assert p.max_split_reached == 0, p.max_split_reached
        assert T_TABLES.stored_starts(p) == T_TABLES.stored_starts(k)

        def delta_ref(rho):
            return 0.0
    else:
        def delta_ref(rho):
            return driver_ref(port_refs.form_b, stack, omega, rho, Z_SP)
    ref0 = greens.regular_k_phi(stack, omega, 0.0, Z_SP).value + delta_ref(0.0)
    err0 = rel(p.regular(0.0), ref0)
    assert err0 <= tol, (err0, tol)
    rng = random.Random(SEED)
    pts = [SP_RHO_MAX * (1.0 - rng.random()) for _ in range(N_LOWF)]
    worst = 0.0
    for rho in pts:
        ref = (greens.static_part_phi(stack, rho, Z_SP)
               + greens.regular_k_phi(stack, omega, rho, Z_SP).value + delta_ref(rho))
        err = rel(p.value(rho), ref)
        worst = max(worst, err)
        assert err <= tol, (rho, err, tol)
    log("AA_028a_low_frequency", name, worst=worst, regular0=err0, accuracy=p.accuracy,
        nodes=p.nodes, calls=p.driver_calls, k_nodes=k.nodes)
