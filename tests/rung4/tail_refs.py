"""Reference helpers of the tail tests (WP-04b Sec. 6); test code only, not a test module.

Every function here is independent of `pymom.sommerfeld.tail` and of its partition and
extrapolation (WP-04b Sec. 6 "Independence of the oracles"), except `halved_panel_integral`,
which repeats the panel rule of step 3 on purpose (it tests the quadrature only, spec Sec. 8
"References (RF3)").
"""

import functools
import math

import mpmath
import numpy as np
from scipy.special import j0

from pymom import sommerfeld, tl
from test_path import K0, OMEGA, ab055, eps_layer, mp_gl, mp_path

QUAD_AGREE = 1.0e-14
"""Gate of the zeta > 0 references: the agreement |I_1 - I_2| of the two mpmath tail
quadratures is at most QUAD_AGREE of the absolute-value integral A (Q138; 1e-15 A was met by a
factor 1.1 only, spec issue WP-04b-fix-3), and also at most QUAD_AGREE_T of T.
A reference that misses either gate makes the test fail. D86 amended 2026-11-25 (Q132) and
2026-11-26 (Q138). (1e-20 of A, the first version of
D86, cannot be met with double-precision kernels: spec issue WP-04b-1.)

Decision: D86
"""
QUAD_AGREE_T = 1.0e-13
"""Second gate of the zeta > 0 references: agreement <= QUAD_AGREE_T of the scale T of the
tail call compared with the reference (Q132, unchanged by Q138).

Decision: D86
"""
QUAD_DPS = 30
"""Working precision of the zeta > 0 quadrature by mpmath.quad: 30 digits.

Decision: D86
"""
QUAD_END = 90.0
"""Upper end of the zeta > 0 reference quadrature: the tail up to a + QUAD_END/zeta
(tail-extrapolation.md Sec. 8 "References (RF3)": "plain mpmath quadrature of the tail up to
a + 90/zeta").
"""
PATH_DPS = 80
"""Working precision of the AB-055 path in mpmath: 80 digits (tail-extrapolation.md Sec. 8
"References (RF3)"; WP-04b Sec. 6, `test_AC_066_reference`: the rule of
`test_AA_035a_mpmath` in tests/rung4/test_path.py, here at 80 digits).
"""
PATH_AGREE = 1.0e-20
"""The AB-055 path on M and on 2M panels agree to PATH_AGREE A before the reference is used:
the rule of `test_AA_035a_mpmath` in tests/rung4/test_path.py (1e-20 A), reused as WP-04b
Sec. 6 (`test_AC_066_reference`) says.
"""
OSC_DPS = 15
"""Working precision of the zeta = 0 remainder by mpmath.quadosc: 15 digits. The rung 3
kernels are evaluated in double precision (D86), so f - C/xi carries rounding noise of about
1e-16 C/xi, and quadosc's convergence test cannot be met at 30 digits (it does not finish;
spec issue WP-04b-2). D86 amended 2026-11-25 (Q133).

Decision: D86
"""


@functools.lru_cache(maxsize=None)
def _mp_gl(n, dps):
    with mpmath.workdps(dps):
        return mp_gl(n)


@functools.lru_cache(maxsize=None)
def j0_zero(m):
    """m-th positive zero of J_0 by mpmath (independent of scipy's jn_zeros)."""
    with mpmath.workdps(40):
        return mpmath.besseljzero(0, m)


# ----------------------------------------------------------------- AB-055 (closed form)


@functools.lru_cache(maxsize=None)
def ab_reference(eps, z, k0rho):
    """Tail of AB-055 = e^{-jkr}/r minus the detour integral in mpmath at 80 digits.

    The path: `mp_gl(32)` and `mp_path` on the panels, a and h of a default `path_integral`
    call, on M and on 2M panels. Returns (reference as complex, agreement |I_M - I_2M| / A,
    a of the path).
    """
    st = tl.Stack([eps_layer(eps)], [])
    f = ab055(st, eps, z)
    rho = k0rho / K0
    p = sommerfeld.path_integral(f, st, OMEGA, rho)
    with mpmath.workdps(PATH_DPS):
        xs, ws = _mp_gl(32, PATH_DPS)
        i1, a1 = mp_path(eps, z, rho, p.a, p.h, p.panels, xs, ws)
        i2, _ = mp_path(eps, z, rho, p.a, p.h, 2 * p.panels, xs, ws)
        k = mpmath.sqrt(mpmath.mpf(K0) ** 2 * mpmath.mpmathify(eps))
        if k.imag > 0:
            k = -k
        r = mpmath.sqrt(mpmath.mpf(rho) ** 2 + mpmath.mpf(z) ** 2)
        ref = mpmath.exp(-1j * k * r) / r - i2
        agree = float(abs(i1 - i2) / a1)
    return complex(ref), agree, p.a


# ------------------------------------------------------------ zeta > 0 (mpmath.quad)


def _zeros_between(rho, lo, hi):
    """Zeros of J_0(xi rho) in (lo, hi), mpmath values."""
    out = []
    m = max(1, int(float(lo) * rho / math.pi) - 1)
    while True:
        x = j0_zero(m) / rho
        if x >= hi:
            return out
        if x > lo:
            out.append(x)
        m += 1


def quad_reference(f, rho, a, zeta, c_z=sommerfeld.C_Z):
    """D86, zeta > 0: integral of f J_0 xi over [a, a + 90/zeta] by mpmath.quad at 30 digits.

    Subintervals between the zeros of J_0(xi rho), each further cut at multiples of c_z/zeta
    from a; computed twice, the second time with every subinterval halved. f is evaluated in
    double precision at mpmath's nodes. Returns (second result as complex, agreement
    |I_1 - I_2| / A, A).
    """
    with mpmath.workdps(QUAD_DPS):
        lo = mpmath.mpf(a)
        hi = lo + QUAD_END / mpmath.mpf(zeta)
        r = mpmath.mpf(rho)
        pts = {lo, hi}
        if rho > 0:
            pts.update(_zeros_between(r, lo, hi))
        step = mpmath.mpf(c_z) / mpmath.mpf(zeta)
        n = 1
        while lo + n * step < hi:
            pts.add(lo + n * step)
            n += 1
        pts = sorted(pts)

        def g(x):
            return mpmath.mpmathify(complex(f(float(x)))) * mpmath.besselj(0, x * r) * x

        i1 = mpmath.quad(g, pts)
        halved = []
        for p0, p1 in zip(pts[:-1], pts[1:]):
            halved += [p0, (p0 + p1) / 2]
        halved.append(pts[-1])
        i2 = mpmath.quad(g, halved)
        absval = mpmath.quad(lambda x: abs(g(x)), pts)
        return complex(i2), float(abs(i1 - i2) / absval), float(absval)


# ---------------------------------------------------- zeta = 0 (C/k_rho + quadosc)


def zeta0_reference(f, c, rho, a):
    """D86 (amended 2026-11-25, Q133), zeta = 0: C times AC-078 with z = 0, plus the rest by
    mpmath.quadosc at OSC_DPS = 15 digits.

    Decision: D86

    Closed part: C (1/rho - integral_0^a J_0(xi rho) dxi) (AC-078, nu = 0, z = 0; the finite
    integral by mpmath.quad between the zeros of J_0). Rest: integral of (f - C/xi) J_0 xi
    from a: by mpmath.quad on [a, xi_1] (xi_1 the first zero of J_0(xi rho) above a; points
    a 2^n below xi_1), then mpmath.quadosc from xi_1 with the zeros of
    J_0(xi rho). f in double precision at mpmath's nodes. Returns the reference as complex.
    """
    with mpmath.workdps(OSC_DPS):
        r = mpmath.mpf(rho)
        lo = mpmath.mpf(a)
        cc = mpmath.mpmathify(complex(c))
        m = 1
        while j0_zero(m) / r <= lo:
            m += 1
        first_zero = j0_zero(m) / r
        below = [j0_zero(j) / r for j in range(1, m)]
        fin = mpmath.quad(lambda x: mpmath.besselj(0, x * r), [mpmath.mpf(0)] + below + [lo])
        closed = cc * (1 / r - fin)

        def h(x):
            return ((mpmath.mpmathify(complex(f(float(x)))) - cc / x)
                    * mpmath.besselj(0, x * r) * x)

        # D86 (amended): the piece [a, first zero of J_0(xi rho) above a] by mpmath.quad on
        # the points a 2^n; quadosc from that zero on.
        pts = [lo]
        while 2 * pts[-1] < first_zero:
            pts.append(2 * pts[-1])
        pts.append(first_zero)
        first = mpmath.quad(h, pts)
        rest = mpmath.quadosc(h, [first_zero, mpmath.inf],
                              zeros=lambda n: j0_zero(n + m) / r)
        return complex(closed + first + rest)


# ----------------------------------------------------------------- AC-078 (static)


@functools.lru_cache(maxsize=None)
def static_reference(a, z, rho):
    """Right-hand side of AC-078 (MM2016 (78), nu = 0): 1/sqrt(z^2 + rho^2) minus the finite
    integral from 0 to a of e^{-xi z} J_0(xi rho) in mpmath (30 digits, cut at the zeros of
    J_0); for rho = 0: e^{-a z}/z (derived)."""
    with mpmath.workdps(30):
        a_, z_, r_ = mpmath.mpf(a), mpmath.mpf(z), mpmath.mpf(rho)
        if rho == 0:
            return float(mpmath.exp(-a_ * z_) / z_)
        pts = [mpmath.mpf(0)] + _zeros_between(r_, 0, a_) + [a_]
        fin = mpmath.quad(lambda x: mpmath.exp(-x * z_) * mpmath.besselj(0, x * r_), pts)
        return float(1 / mpmath.sqrt(z_**2 + r_**2) - fin)


# -------------------------------------------------- halved 32-point panels (step 3)


def ref_panels(lo, hi, k_s, zeta, c_z):
    """Step 3 of tail-extrapolation.md, written here from the spec (not from pymom)."""
    def bound(x):
        return min(x - k_s, c_z / zeta) if zeta > 0 else x - k_s

    ends = [lo]
    x = lo
    while True:
        b = bound(x)
        if x + b >= hi:
            return ends + [hi]
        if hi - (x + b) < 0.5 * bound(x + b):
            return ends + [(x + hi) / 2, hi]
        x = x + b
        ends.append(x)


_X32, _W32 = np.polynomial.legendre.leggauss(32)


def halved_panel_integral(f, rho, lo, hi, k_s, zeta, c_z=2.0):
    """The interval with 32-point panels, each panel of step 3 (with c_z = 2) halved."""
    ends = ref_panels(lo, hi, k_s, zeta, c_z)
    total = 0.0j
    for x0, x1 in zip(ends[:-1], ends[1:]):
        xm = (x0 + x1) / 2
        for p0, p1 in ((x0, xm), (xm, x1)):
            half, mid = (p1 - p0) / 2, (p1 + p0) / 2
            for xi, wi in zip(_X32, _W32):
                node = half * xi + mid
                total += half * wi * f(node) * j0(node * rho) * node
    return total


# ------------------------------------------------- Algorithms 3 and 6 (Levin-Sidi)


def levin_sidi(partial_sums, break_points, bridge):
    """Algorithm 6 (MM2016 p. 305) with Algorithm 3 (p. 296), t-variant (omega <- u), on the
    partial sums and break points of a tail call. X(n) = xi_n, n = 0 ... K; u_k = S_k - S_{k-1}
    (u_0 = S_0 - B). Returns the value after the last partial sum, or None if a u_k is 0."""
    xs = break_points[1:]
    a_arr, b_arr = [], []
    val = None
    prev = bridge
    for k, s in enumerate(partial_sums):
        u = s - prev
        prev = s
        if u == 0:
            return None
        b_arr.append(1 / u)
        a_arr.append(s * b_arr[k])
        for j in range(1, k + 1):
            d = 1 / xs[k] - 1 / xs[k - j]
            a_arr[k - j] = (a_arr[k - j + 1] - a_arr[k - j]) / d
            b_arr[k - j] = (b_arr[k - j + 1] - b_arr[k - j]) / d
        val = a_arr[0] / b_arr[0]
    return val
