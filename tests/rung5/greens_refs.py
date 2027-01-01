"""Reference helpers of the rung 5 tests (WP-05a Sec. 6.3, Q165); test code only, not a test
module.

The independent mpmath reference of D32 (sommerfeld-driver.md Sec. 8.2): the kernel at z = z'
on the interface between the air half-space and a slab of thickness d on `pec`, written by hand
with `cmath` in double precision (not through `pymom.tl.v_i` or `pymom.kernels`; only `tl.kz`,
the branch rule of AA-017, and `tl.MU_0`, `tl.EPS_0` are used), and S_0 = (I + S)/(2 pi) with I
on a semi-ellipse of its own by `mpmath.quad` at 20 digits and S by `tail_refs.zeta0_reference`
(D86) with the large-k_rho constant C of spectral-kernels.md Sec. 6.2 (interface row).
"""

import cmath
import math

import mpmath

import tail_refs
from pymom import tl

PATH_REF_DPS = 20
"""Working precision of the reference detour by mpmath.quad: 20 digits (WP-05a Sec. 6.3)."""
PATH_REF_PIECES = 8
"""The interval t in [0, pi] of the reference detour is cut into this many equal pieces for
mpmath.quad (a writer's choice; the path independence check of `test_AA_052_reference_check_air`
covers it)."""


def slab_kernels(omega, eps, d):
    """Hand-written G~^A_vv and K~^Phi at z = z' = d (the air interface) of a slab of
    relative permittivity eps (mu_r = 1) and thickness d on `pec` at z = 0, air above
    (WP-05a Sec. 6.3, Q165, [D] from AA-018 and AA-022).

    V^p = Z_a^p Z_s^p / (Z_a^p + Z_s^p): Z^e = k_z/(omega eps0 eps), Z^h = omega mu0/k_z
    (AA-018); Z_a^p of the air half-space (k_z on the branch Im k_z <= 0, AA-017 by `tl.kz`);
    Z_s^p = j Z_1^p tan(k_z1 d), the slab line shorted at the pec (from AA-022 with V = 0 at
    the pec; even in k_z1, so the branch of k_z1 does not matter). G~^A_vv = V^h/(j omega mu0)
    (AA-042), K~^Phi = -j omega eps0 (V^h - V^e)/k_rho^2 (AA-050), the difference formed first.
    Returns (g, k), two functions of one complex k_rho, in double precision.
    """
    k0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    wmu = omega * tl.MU_0
    weps = omega * tl.EPS_0
    kt2_air = k0 * k0
    kt2_slab = k0 * k0 * eps

    def voltages(krho):
        kz_a = tl.kz(kt2_air, 1.0, krho)
        kz_1 = tl.kz(kt2_slab, 1.0, krho)
        tan_1 = cmath.tan(kz_1 * d)
        out = []
        for z_a, z_1 in ((wmu / kz_a, wmu / kz_1),
                         (kz_a / weps, kz_1 / (weps * eps))):
            z_s = 1j * z_1 * tan_1
            out.append(z_a * z_s / (z_a + z_s))
        return out  # V^h, V^e

    def g(krho):
        v_h, _ = voltages(krho)
        return v_h / (1j * wmu)

    def k(krho):
        v_h, v_e = voltages(krho)
        return -1j * weps * (v_h - v_e) / complex(krho) ** 2

    return g, k


def interface_constant(kind, eps):
    """C of the large-k_rho limit C/k_rho at z = z' on the air/slab interface
    (spectral-kernels.md Sec. 6.2, interface row, mu_r = 1): 1/2 for G~^A_vv, 1/(1 + eps)
    for K~^Phi."""
    return 0.5 if kind == "g" else 1.0 / (1.0 + eps)


def path_reference(f, rho, a, height):
    """I = integral of f(k_rho) J_0(k_rho rho) k_rho over the semi-ellipse
    k_rho(t) = (a/2)(1 - cos t) + j height sin t, t in [0, pi], by mpmath.quad at
    PATH_REF_DPS digits; f in double precision at mpmath's nodes. The caller gives the height
    (the design path has height = k0/2, WP-05a Sec. 6.3, a path different from pymom's).
    Returns complex."""
    with mpmath.workdps(PATH_REF_DPS):
        half_a = mpmath.mpf(a) / 2
        h = mpmath.mpf(height)
        r = mpmath.mpf(rho)

        def g(t):
            krho = half_a * (1 - mpmath.cos(t)) + 1j * h * mpmath.sin(t)
            dk = half_a * mpmath.sin(t) + 1j * h * mpmath.cos(t)
            val = mpmath.mpmathify(complex(f(complex(krho))))
            return val * mpmath.besselj(0, krho * r) * krho * dk

        pts = [mpmath.pi * j / PATH_REF_PIECES for j in range(PATH_REF_PIECES + 1)]
        return complex(mpmath.quad(g, pts))


def s0_reference(kind, omega, eps, d, rho, a, height=None):
    """The D32 reference S_0 = (I + S)/(2 pi) of one kernel ("g": G^A_xx, "k": K^Phi) at
    z = z' = d on the slab of `slab_kernels`, lateral distance rho, break point a (the `a` of
    the s0 call under test). I by `path_reference` (height k0/2 unless given), S by
    `tail_refs.zeta0_reference` with C of `interface_constant` (D86). Returns
    (S_0, I, S), complex."""
    k0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    g, k = slab_kernels(omega, eps, d)
    f = g if kind == "g" else k
    i_ref = path_reference(f, rho, a, k0 / 2 if height is None else height)
    s_ref = tail_refs.zeta0_reference(f, interface_constant(kind, eps), rho, a)
    return (i_ref + s_ref) / (2 * math.pi), i_ref, s_ref
