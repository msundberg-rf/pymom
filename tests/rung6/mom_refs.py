"""Reference helpers of tests/rung6/test_mom.py (WP-06c Sec. 6; D98 = Q184 (a)).

Not a test module. Five parts:

1. Closed-form kernel objects with the interface of `pymom.tables.KernelTable` (`kind`,
   `same_level`, `c_s`, `rho_max`, `regular`, `value`, `regular_array`, `value_array`,
   `repeated_integrals`: closed form for the constant-F object, else `repeated_by_quadrature`,
   WP-08j-1) for a
   homogeneous vacuum at one level: K = e^{-jkR}/(4 pi R) for both G^A_xx and K^Phi (mu_r =
   eps_r = 1, the AB-055 limit), split as K_s = C_s/(2 pi R) with C_s = 1/2 (c = 1/(4 pi)) and
   F = (e^{-jkR} - 1)/(4 pi R); the static object (k = 0: F = 0); a constant-F object; and a
   counting wrapper; the free-space port kernel of WP-07b (Q217), P^Phi = K(rho, 0) -
   K(rho, h), kind "p_phi"; the synthetic kernels of WP-08j-1: K = R^2 (`SquareKernel`) and sums
   of static images (`StaticKernel`).

2. The D98 reference of the vacuum element tests (AD-127, AD-128): for two cells p, q on one
   level and separable weights t_p = X_p(x) Y_p(y), t_q = X_q(x') Y_q(y'),
   int_p int_q t_p f(rho - rho') t_q = int int W_x(u) W_y(v) f(u, v) du dv with
   W_x(u) = int X_p(x) X_q(x - u) dx over [x0_p, x1_p] and [x0_q + u, x1_q + u] (a piecewise
   polynomial, computed exactly as the integral of a quadratic) and likewise W_y
   (mom-assembly.md Sec. 5.6, the (u, v) identity). The twofold integral is split at the kinks
   of W_x, W_y and at u = 0, v = 0; the sub-rectangles with the singular point (0, 0) as a
   corner are integrated by mpmath.quad in polar coordinates around it (two triangles, the
   integrand r f(r) W_x W_y is smooth), the others by mpmath.quad in (u, v).
   The rooftop weights are written here from their definition (Sec. 5.6 step 1, D36, D42):
   on S^+ (x - x0)/a / w, on S^- (x1 - x)/a / w; div T = +-1/A.

3. The field guard of AD-128 (review q59 F1): -int T_i . E(T_j) dS with E = -j omega A - grad V,
   A = mu_0 int G T_j dS', V = (1/eps_0) int G Pi_j dS', Pi_j = -div T_j/(j omega), the
   closed-form gradient of G = e^{-jkR}/(4 pi R), no integration by parts, by a tensor
   Gauss-Legendre rule of order n on every cell (disjoint supports only).

4. The record invariants of a rectangle mesh (WP-09a-1 Sec. 6.2 k, review WP-09a finding 10):
   `record_invariants`, no hand values.

5. The difference rule (`difference_rule`, WP-08j-1 Sec. 6.2; D137 (ii); derivation
   docs/derivations/cell-pair-difference.md Sec. 2-4): the cell-pair integral over D =
   rho' - rho with the exact weights c_x(D_x) c_y(D_y). It uses the samples K(rho) of the kernel
   object (`value_array`) and shares no step with the border rule of `pymom.mom`.

k0 = omega sqrt(mu0 eps0) with `tl.MU_0`, `tl.EPS_0` throughout.
"""

import functools
import math

import mpmath
import numpy as np

from pymom import mom, tl

REF_DPS = 20
"""Working precision of the D98 reference, digits (a writer's choice; the tolerances are
1e-6 and 1e-5)."""


def k0_of(omega):
    return omega * math.sqrt(tl.MU_0 * tl.EPS_0)


# ================================================================ kernel objects


GL_REPEATED = 20
"""Gauss-Legendre points per panel of `repeated_by_quadrature` (a writer's choice: the functions
are analytic at least one panel length away from every panel, error below 1e-14)."""


def repeated_by_quadrature(h, rho, scale, longest=math.inf):
    """Hat H_n(rho) = int_0^1 h(rho w) (1 - w)^(n-1)/(n-1)! dw, n = 2 ... 5 (the second form of
    mom-assembly.md Sec. 5.5 step 9, AD-145c), h(s) = s K(s) on arrays, by Gauss-Legendre on
    panels cut at s = scale 2^k, k = 0, 1, ..., no panel longer than `longest`: `scale` the
    distance of the nearest image (h is singular at s = +-j scale), `longest` a length on which
    e^{-jks} varies little. Returns a complex array (4, len(rho)), the interface of
    `KernelTable.repeated_integrals`."""
    rho = np.asarray(rho, dtype=float)
    reach = float(np.max(rho, initial=0.0))
    cuts = [0.0, min(scale, longest)]
    while cuts[-1] < reach:
        cuts.append(cuts[-1] + min(cuts[-1], longest))
    x, weights = np.polynomial.legendre.leggauss(GL_REPEATED)
    x, weights = (x + 1.0) / 2.0, weights / 2.0
    out = np.zeros((4, len(rho)), dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        ends = [np.where(rho > 0.0, np.minimum(cut / rho, 1.0), float(cut > 0.0)) for cut in cuts]
    for w_0, w_1 in zip(ends[:-1], ends[1:]):
        for node, weight in zip(x, weights):
            w = w_0 + (w_1 - w_0) * node
            value = (w_1 - w_0) * weight * h(rho * w)
            for n in range(2, 6):
                out[n - 2] += value * (1.0 - w) ** (n - 1) / math.factorial(n - 1)
    return out


class ClosedFormKernel:
    """K = e^{-jkR}/(4 pi R) at one level (vacuum): C_s = 1/2, F = (e^{-jkR} - 1)/(4 pi R),
    F(0) = -jk/(4 pi). k = 0 gives the static kernel (F = 0)."""

    same_level = True
    c_s = 0.5

    def __init__(self, kind, k, rho_max):
        self.kind = kind
        self.k = k
        self.rho_max = rho_max

    def regular_array(self, rho):
        rho = np.asarray(rho, dtype=float)
        kr = self.k * rho
        out = np.empty(rho.shape, dtype=complex)
        small = kr == 0.0
        # e^{-jx} - 1 = -2 sin^2(x/2) - j sin x, without cancellation
        num = -2.0 * np.sin(kr / 2.0) ** 2 - 1j * np.sin(kr)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = num / (4.0 * math.pi * rho)
        out = np.where(small, -1j * self.k / (4.0 * math.pi), out)
        return out

    def value_array(self, rho):
        rho = np.asarray(rho, dtype=float)
        return np.exp(-1j * self.k * rho) / (4.0 * math.pi * rho)

    def _rho_value(self, rho):
        """h = rho K, finite at 0."""
        return np.exp(-1j * self.k * rho) / (4.0 * math.pi)

    def repeated_integrals(self, rho):
        return repeated_by_quadrature(self._rho_value, rho, math.inf,
                                      4.0 / self.k if self.k else math.inf)

    def regular(self, rho):
        return complex(self.regular_array(np.array([rho]))[0])

    def value(self, rho):
        return complex(self.value_array(np.array([rho]))[0])


class FreeSpacePortKernel:
    """The free-space port kernel of WP-07b Q217 (AD-149 oracle): a filament from z_g = -h up
    to z_p = 0 in vacuum carries the end charges +-1/(j omega) and no transverse vector
    potential, so at the level z_p P^Phi(rho) = K(rho, 0) - K(rho, h), K(rho, dz) =
    e^{-jkR}/(4 pi R), R = sqrt(rho^2 + dz^2). Kind "p_phi", same level, C_s = 1/2 (the
    singular part of K(rho, 0)); F = (e^{-jk rho} - 1)/(4 pi rho) - K(rho, h) (the first term
    as `ClosedFormKernel`, F(0) = -jk/(4 pi) - K(0, h))."""

    kind = "p_phi"
    same_level = True
    c_s = 0.5

    def __init__(self, k, h, rho_max):
        self.k = k
        self.h = h
        self.rho_max = rho_max
        self._direct = ClosedFormKernel("p_phi", k, rho_max)

    def _image(self, rho):
        r = np.sqrt(np.asarray(rho, dtype=float) ** 2 + self.h**2)
        return np.exp(-1j * self.k * r) / (4.0 * math.pi * r)

    def regular_array(self, rho):
        return self._direct.regular_array(rho) - self._image(rho)

    def value_array(self, rho):
        return self._direct.value_array(rho) - self._image(rho)

    def repeated_integrals(self, rho):
        return repeated_by_quadrature(
            lambda s: self._direct._rho_value(s) - s * self._image(s), rho, self.h,
            4.0 / self.k if self.k else math.inf)

    def regular(self, rho):
        return complex(self.regular_array(np.array([rho]))[0])

    def value(self, rho):
        return complex(self.value_array(np.array([rho]))[0])


class ConstantKernel:
    """A cheap synthetic kernel object: F = const (any level pair), C_s as given, as the
    synthetic kernels of test_tables.py. For two levels a C_s other than 0 is kept on purpose
    (the near rule must not add c = C_s/(2 pi) for z_p != z_q)."""

    def __init__(self, kind, same_level, rho_max, f=1.0, c_s=0.0):
        self.kind = kind
        self.same_level = same_level
        self.rho_max = rho_max
        self.f = complex(f)
        self.c_s = c_s

    def regular_array(self, rho):
        return np.full(np.shape(rho), self.f, dtype=complex)

    def value_array(self, rho):
        rho = np.asarray(rho, dtype=float)
        if not self.same_level:
            return self.regular_array(rho)
        return self.c_s / (2.0 * math.pi * rho) + self.regular_array(rho)

    def repeated_integrals(self, rho):
        """Closed form: h = c + F rho, c = C_s/(2 pi) for one level only, gives Hat H_n = c/n! +
        F rho/(n + 1)!."""
        rho = np.asarray(rho, dtype=float)
        c = self.c_s / (2.0 * math.pi) if self.same_level else 0.0
        return np.array([c / math.factorial(n) + self.f * rho / math.factorial(n + 1)
                         for n in range(2, 6)], dtype=complex)

    def regular(self, rho):
        return self.f

    def value(self, rho):
        return self.c_s / (2.0 * math.pi * rho) + self.f if self.same_level else self.f


class SquareKernel(ConstantKernel):
    """K = rho^2 (WP-08j-1 Sec. 6.2 `_exact`): h = rho^3, Hat H_n = 3! rho^3/(n + 3)!; c_s = 0."""

    def __init__(self, kind, same_level, rho_max):
        super().__init__(kind, same_level, rho_max)

    def regular_array(self, rho):
        return np.asarray(rho, dtype=float) ** 2 + 0j

    def regular(self, rho):
        return complex(rho) ** 2

    def value(self, rho):
        return self.regular(rho)

    def repeated_integrals(self, rho):
        rho = np.asarray(rho, dtype=float)
        return np.array([6.0 * rho**3 / math.factorial(n + 3) for n in range(2, 6)],
                        dtype=complex)


class StaticKernel(ConstantKernel):
    """K = sum over the images (amplitude a, distance z) of a/sqrt(rho^2 + z^2) (WP-08j-1 Sec. 6.2
    `_tolerance`): (1, 0) the static 1/R of one level (C_s = 2 pi a), (1, dz) that of two levels dz
    apart, (-1, 2h) the image in a ground plane at the distance h."""

    def __init__(self, kind, same_level, rho_max, images):
        singular = sum(a for a, z in images if z == 0.0)
        super().__init__(kind, same_level, rho_max, c_s=2.0 * math.pi * singular)
        self.images = images

    def regular_array(self, rho):
        rho = np.asarray(rho, dtype=float)
        return sum(a / np.sqrt(rho**2 + z**2) for a, z in self.images if z != 0.0) + 0j

    def regular(self, rho):
        return complex(self.regular_array(np.array([rho]))[0])

    def value(self, rho):
        return complex(self.value_array(np.array([rho]))[0])

    def repeated_integrals(self, rho):
        def h(s):
            return sum(a * (np.ones(np.shape(s)) if z == 0.0 else s / np.sqrt(s**2 + z**2))
                       for a, z in self.images)

        return repeated_by_quadrature(
            h, rho, min((z for _, z in self.images if z != 0.0), default=math.inf))


class Counting:
    """Wraps a kernel object and counts the calls of its five methods."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = 0
        self.kind = inner.kind
        self.same_level = inner.same_level
        self.c_s = inner.c_s
        self.rho_max = inner.rho_max

    def _count(self, name, rho):
        self.calls += 1
        return getattr(self._inner, name)(rho)

    def regular(self, rho):
        return self._count("regular", rho)

    def value(self, rho):
        return self._count("value", rho)

    def regular_array(self, rho):
        return self._count("regular_array", rho)

    def value_array(self, rho):
        return self._count("value_array", rho)

    def repeated_integrals(self, rho):
        return self._count("repeated_integrals", rho)


# ===================================================== the D98 reference (Q184 (a))


def _linear(t, lo, hi, axis):
    """The 1-D factor of a weight along `axis` as (c0, c1) of c0 + c1 s, in mpf: "1" or a weight
    along the other axis gives (1, 0); "+" rises (s - lo)/(hi - lo), "-" falls (hi - s)/(hi - lo)."""
    lo, hi = mpmath.mpf(lo), mpmath.mpf(hi)
    if t == "+" + axis:
        return (-lo / (hi - lo), 1 / (hi - lo))
    if t == "-" + axis:
        return (hi / (hi - lo), -1 / (hi - lo))
    return (mpmath.mpf(1), mpmath.mpf(0))


def w_exact(u, lo_p, hi_p, cp, lo_q, hi_q, cq):
    """W(u) = int X_p(x) X_q(x - u) dx over [lo_p, hi_p] and [lo_q + u, hi_q + u], X = c0 + c1 s:
    the integral of the quadratic (a0 + a1 x)(b0 + b1 (x - u)), exact."""
    a = max(lo_p, lo_q + u)
    b = min(hi_p, hi_q + u)
    if b <= a:
        return mpmath.mpf(0)
    a0, a1 = cp
    b0 = cq[0] - cq[1] * u
    b1 = cq[1]
    k0 = a0 * b0
    k1 = a0 * b1 + a1 * b0
    k2 = a1 * b1
    return k0 * (b - a) + k1 * (b * b - a * a) / 2 + k2 * (b ** 3 - a ** 3) / 3


def w_brute(u, lo_p, hi_p, cp, lo_q, hi_q, cq):
    """W(u) by a plain 1-D mpmath.quad (the D98 debugging check)."""
    a = max(lo_p, lo_q + u)
    b = min(hi_p, hi_q + u)
    if b <= a:
        return mpmath.mpf(0)
    return mpmath.quad(lambda x: (cp[0] + cp[1] * x) * (cq[0] + cq[1] * (x - u)), [a, b])


def _breaks(lo_p, hi_p, lo_q, hi_q):
    """The kinks of W and 0, sorted, near-duplicates (rounding of the float coordinates)
    merged."""
    pts = sorted({lo_p - hi_q, lo_p - lo_q, hi_p - hi_q, hi_p - lo_q})
    span = pts[-1] - pts[0]
    if pts[0] < 0 < pts[-1]:
        pts = sorted(set(pts) | {mpmath.mpf(0)})
    out = [pts[0]]
    for x in pts[1:]:
        if x - out[-1] > span * mpmath.mpf("1e-14"):
            out.append(x)
        elif x == 0:
            out[-1] = x
    return out


@functools.lru_cache(maxsize=None)
def ref_cell_pair(k, p, t_p, q, t_q):
    """D98 reference: int_p int_q t_p f t_q dS' dS, f = e^{-jkr}/(4 pi r), cells (x0, y0, x1,
    y1, z) on one level, weights as `pymom.mom.WEIGHTS`. Returns a complex."""
    with mpmath.workdps(REF_DPS):
        kk = mpmath.mpf(k)
        px0, py0, px1, py1 = (mpmath.mpf(v) for v in p[:4])
        qx0, qy0, qx1, qy1 = (mpmath.mpf(v) for v in q[:4])
        cxp = _linear(t_p, p[0], p[2], "x")
        cyp = _linear(t_p, p[1], p[3], "y")
        cxq = _linear(t_q, q[0], q[2], "x")
        cyq = _linear(t_q, q[1], q[3], "y")

        def wx(u):
            return w_exact(u, px0, px1, cxp, qx0, qx1, cxq)

        def wy(v):
            return w_exact(v, py0, py1, cyp, qy0, qy1, cyq)

        def f(u, v):
            r = mpmath.sqrt(u * u + v * v)
            return mpmath.exp(-1j * kk * r) / (4 * mpmath.pi * r)

        ub = _breaks(px0, px1, qx0, qx1)
        vb = _breaks(py0, py1, qy0, qy1)
        total = mpmath.mpc(0)
        for u0, u1 in zip(ub[:-1], ub[1:]):
            for v0, v1 in zip(vb[:-1], vb[1:]):
                if (u0 == 0 or u1 == 0) and (v0 == 0 or v1 == 0):
                    total += _polar(kk, wx, wy, u0, u1, v0, v1)
                else:
                    total += mpmath.quad(lambda u, v: wx(u) * wy(v) * f(u, v), [u0, u1],
                                         [v0, v1], method="gauss-legendre")
        return complex(total)


def _polar(kk, wx, wy, u0, u1, v0, v1):
    """The sub-rectangle with the origin as a corner in polar coordinates around it: two
    triangles; integrand r f(r) W_x W_y = e^{-jkr}/(4 pi) W_x W_y (smooth)."""
    su = 1 if u1 > 0 else -1
    sv = 1 if v1 > 0 else -1
    big_u = max(abs(u0), abs(u1))
    big_v = max(abs(v0), abs(v1))
    corner = mpmath.atan2(big_v, big_u)

    def g(r, th):
        return (mpmath.exp(-1j * kk * r) / (4 * mpmath.pi)
                * wx(su * r * mpmath.cos(th)) * wy(sv * r * mpmath.sin(th)))

    t1 = mpmath.quad(lambda th: mpmath.quad(lambda r: g(r, th), [0, big_u / mpmath.cos(th)],
                                            method="gauss-legendre"),
                     [0, corner], method="gauss-legendre")
    t2 = mpmath.quad(lambda th: mpmath.quad(lambda r: g(r, th), [0, big_v / mpmath.sin(th)],
                                            method="gauss-legendre"),
                     [corner, mpmath.pi / 2], method="gauss-legendre")
    return t1 + t2


def _roof_cells(mesh, i):
    """(cell, weight, sign, width) for S^+ and S^- of rooftop i, from the definition."""
    plus, minus, axis = mesh.rooftops[i]
    out = []
    for cell, w, s in ((plus, "+" + axis, 1.0), (minus, "-" + axis, -1.0)):
        c = mesh.cells[cell]
        width = c[3] - c[1] if axis == "x" else c[2] - c[0]
        out.append((c, w, s, width))
    return out


def ref_a(k, omega, mesh, i, j):
    """D98 reference of a_ij in vacuum: j omega mu_0 (e_i . e_j) sum_{p,q} int int
    (t_p/w_p) f (t_q/w_q)."""
    if mesh.rooftops[i][2] != mesh.rooftops[j][2]:
        return 0j
    total = 0j
    for cp, wp, _, widp in _roof_cells(mesh, i):
        for cq, wq, _, widq in _roof_cells(mesh, j):
            total += ref_cell_pair(k, cp, wp, cq, wq) / (widp * widq)
    return 1j * omega * tl.MU_0 * total


def ref_v(k, omega, mesh, i, j):
    """D98 reference of v_ij in vacuum (the derived form, D41): (1/(j omega eps_0)) sum_{p,q}
    sigma_p sigma_q int int f / (A_p A_q)."""
    total = 0j
    for cp, _, sp, _ in _roof_cells(mesh, i):
        for cq, _, sq, _ in _roof_cells(mesh, j):
            area_p = (cp[2] - cp[0]) * (cp[3] - cp[1])
            area_q = (cq[2] - cq[0]) * (cq[3] - cq[1])
            total += sp * sq * ref_cell_pair(k, cp, "1", cq, "1") / (area_p * area_q)
    return total / (1j * omega * tl.EPS_0)


# ==================================================================== difference rule


DIFFERENCE_ORDERS = (20, 16, 14)
"""Radial, angular and box order of `difference_rule` (WP-08j-1 Sec. 6.2)."""
DIFFERENCE_ALPHA = 2.0
"""The longest side ratio of a corner box (cell-pair-difference.md Sec. 3; WP-08j-1 Sec. 6.2)."""


def _factor_1d(t, axis, lo, hi, s):
    """The factor of the weight t along `axis` at s: 1, (s - lo)/(hi - lo) or (hi - s)/(hi - lo)."""
    if t == "+" + axis:
        return (s - lo) / (hi - lo)
    if t == "-" + axis:
        return (hi - s) / (hi - lo)
    return np.ones(np.shape(s))


def _overlap_weight(t_p, t_q, axis, lo_p, hi_p, lo_q, hi_q, big_d):
    """c(D) = int X_p(x) X_q(x + D) dx over max(lo_p, lo_q - D) ... min(hi_p, hi_q - D)
    (cell-pair-difference.md (2)), exact by two Gauss-Legendre points; 0 if empty."""
    a = np.maximum(lo_p, lo_q - big_d)
    b = np.maximum(a, np.minimum(hi_p, hi_q - big_d))
    total = np.zeros(np.shape(big_d))
    for s in (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)):
        x = (a + b) / 2.0 + (b - a) / 2.0 * s
        total += (b - a) / 2.0 * _factor_1d(t_p, axis, lo_p, hi_p, x) * _factor_1d(
            t_q, axis, lo_q, hi_q, x + big_d)
    return total


def _difference_breaks(lo_p, hi_p, lo_q, hi_q):
    """The breakpoints of c(D) and D = 0 if strictly inside, ascending, near-duplicates merged
    (0 kept)."""
    points = sorted({lo_q - hi_p, lo_q - lo_p, hi_q - hi_p, hi_q - lo_p})
    span = points[-1] - points[0]
    points = [0.0 if abs(x) <= 1.0e-13 * span else x for x in points]
    if points[0] < 0.0 < points[-1]:
        points = sorted(set(points) | {0.0})
    out = [points[0]]
    for x in points[1:]:
        if x - out[-1] > 1.0e-13 * span:
            out.append(x)
    return out


def _unit_gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) / 2.0, w / 2.0


def _corner_nodes(a, b, sigma, n_radial, n_angular):
    """(D_x, D_y, weight) on [0, a] x [0, b] with the hard point at 0 (cell-pair-difference.md
    Sec. 3 "Corner box"): two triangles, D_y = s sinh tau (and the axes exchanged), s cut at
    2 sigma 4^k."""
    out = []
    s_g, w_g = _unit_gauss(n_radial)
    tau_g, v_g = _unit_gauss(n_angular)
    for long_side, other, swap in ((a, b, False), (b, a, True)):
        cuts = [0.0]
        cut = 2.0 * sigma
        while cut < long_side:
            cuts.append(cut)
            cut *= 4.0
        cuts.append(long_side)
        tau_1 = math.asinh(other / long_side)
        for s_0, s_1 in zip(cuts[:-1], cuts[1:]):
            s = np.repeat(s_0 + (s_1 - s_0) * s_g, n_angular)
            tau = np.tile(tau_1 * tau_g, n_radial)
            weight = (np.repeat((s_1 - s_0) * w_g, n_angular) * np.tile(tau_1 * v_g, n_radial)
                      * s * np.cosh(tau))
            first, second = s, s * np.sinh(tau)
            out.append((second, first, weight) if swap else (first, second, weight))
    return out


def _box_nodes(x_0, x_1, y_0, y_1, n):
    """(D_x, D_y, weight) on a box in the first quadrant away from 0: halved along its longer side
    until that is <= its distance from 0, then tensor Gauss (Sec. 3 "Plain box")."""
    if max(x_1 - x_0, y_1 - y_0) > math.hypot(x_0, y_0):
        if x_1 - x_0 >= y_1 - y_0:
            middle = (x_0 + x_1) / 2.0
            return (_box_nodes(x_0, middle, y_0, y_1, n) + _box_nodes(middle, x_1, y_0, y_1, n))
        middle = (y_0 + y_1) / 2.0
        return _box_nodes(x_0, x_1, y_0, middle, n) + _box_nodes(x_0, x_1, middle, y_1, n)
    s, w = _unit_gauss(n)
    return [(np.repeat(x_0 + (x_1 - x_0) * s, n), np.tile(y_0 + (y_1 - y_0) * s, n),
             np.repeat((x_1 - x_0) * w, n) * np.tile((y_1 - y_0) * w, n))]


def difference_rule(kernel, p, q, pairs, sigma, orders=DIFFERENCE_ORDERS):
    """int_p int_q t_p K t_q dS' dS for every (t_p, t_q) of `pairs` as int int K(|D|) c_x(D_x)
    c_y(D_y) dD_x dD_y (cell-pair-difference.md (1), (2), Sec. 3): boxes between the breakpoints,
    corner boxes at D = 0 graded by sigma (Sec. 4), plain boxes halved. K from `value_array`.
    Returns a dict (t_p, t_q) -> complex."""
    n_radial, n_angular, n_box = orders
    nodes = []
    x_breaks = _difference_breaks(p[0], p[2], q[0], q[2])
    y_breaks = _difference_breaks(p[1], p[3], q[1], q[3])
    for x_0, x_1 in zip(x_breaks[:-1], x_breaks[1:]):
        for y_0, y_1 in zip(y_breaks[:-1], y_breaks[1:]):
            # reflected into the first quadrant
            sign_x, sign_y = (1.0 if x_1 > 0.0 else -1.0), (1.0 if y_1 > 0.0 else -1.0)
            a_0, a_1 = sorted((sign_x * x_0, sign_x * x_1))
            b_0, b_1 = sorted((sign_y * y_0, sign_y * y_1))
            if a_0 == 0.0 and b_0 == 0.0:
                a, b = min(a_1, DIFFERENCE_ALPHA * b_1), min(b_1, DIFFERENCE_ALPHA * a_1)
                parts = _corner_nodes(a, b, sigma, n_radial, n_angular)
                if a < a_1:
                    parts += _box_nodes(a, a_1, 0.0, b_1, n_box)
                if b < b_1:
                    parts += _box_nodes(0.0, a_1, b, b_1, n_box)
            else:
                parts = _box_nodes(a_0, a_1, b_0, b_1, n_box)
            nodes += [(sign_x * u, sign_y * v, w) for u, v, w in parts]
    d_x, d_y, weight = (np.concatenate([part[k] for part in nodes]) for k in range(3))
    values = kernel.value_array(np.hypot(d_x, d_y)) * weight
    c_x = {(t_p, t_q): _overlap_weight(t_p, t_q, "x", p[0], p[2], q[0], q[2], d_x)
           for t_p, t_q in pairs}
    c_y = {(t_p, t_q): _overlap_weight(t_p, t_q, "y", p[1], p[3], q[1], q[3], d_y)
           for t_p, t_q in pairs}
    return {pair: complex(np.sum(values * c_x[pair] * c_y[pair])) for pair in pairs}


# ======================================================================== field guard


def _tensor_nodes(cell, n):
    s, w = np.polynomial.legendre.leggauss(n)
    s = (s + 1.0) / 2.0
    w = w / 2.0
    a, b = cell[2] - cell[0], cell[3] - cell[1]
    x = np.repeat(cell[0] + a * s, n)
    y = np.tile(cell[1] + b * s, n)
    wt = np.repeat(a * w, n) * np.tile(b * w, n)
    return x, y, wt


def _t_vec(mesh, i):
    """(cell, sigma, axis) for S^+ and S^- of rooftop i (sigma = +1 on S^+, -1 on S^-)."""
    plus, minus, axis = mesh.rooftops[i]
    out = []
    for cell, sign in ((plus, 1.0), (minus, -1.0)):
        c = mesh.cells[cell]
        out.append((c, sign, axis))
    return out


def field_guard(k, omega, mesh, i, j, n):
    """-int T_i . E(T_j) dS, E = -j omega A - grad V, closed-form grad G, tensor
    Gauss-Legendre of order n per cell (supports of T_i and T_j disjoint)."""
    total = 0j
    for ci, si, axis_i in _t_vec(mesh, i):
        xi, yi, wi = _tensor_nodes(ci, n)
        if axis_i == "x":
            a, wd = ci[2] - ci[0], ci[3] - ci[1]
            t_i = ((xi - ci[0]) if si > 0 else (ci[2] - xi)) / (a * wd)
            ti_x, ti_y = t_i, np.zeros_like(t_i)
        else:
            a, wd = ci[3] - ci[1], ci[2] - ci[0]
            t_i = ((yi - ci[1]) if si > 0 else (ci[3] - yi)) / (a * wd)
            ti_x, ti_y = np.zeros_like(t_i), t_i
        for cj, sj, axis_j in _t_vec(mesh, j):
            xj, yj, wj = _tensor_nodes(cj, n)
            if axis_j == "x":
                a, wd = cj[2] - cj[0], cj[3] - cj[1]
                t_j = ((xj - cj[0]) if sj > 0 else (cj[2] - xj)) / (a * wd)
                tj_x, tj_y = t_j, np.zeros_like(t_j)
            else:
                a, wd = cj[3] - cj[1], cj[2] - cj[0]
                t_j = ((yj - cj[1]) if sj > 0 else (cj[3] - yj)) / (a * wd)
                tj_x, tj_y = np.zeros_like(t_j), t_j
            area_j = (cj[2] - cj[0]) * (cj[3] - cj[1])
            pi_j = -(sj / area_j) / (1j * omega)       # Pi_j = -div T_j / (j omega)
            dx = xi[:, None] - xj[None, :]
            dy = yi[:, None] - yj[None, :]
            r = np.hypot(dx, dy)
            g = np.exp(-1j * k * r) / (4.0 * math.pi * r)
            dg = -np.exp(-1j * k * r) * (1.0 + 1j * k * r) / (4.0 * math.pi * r * r)
            # j omega mu0 int int T_i . T_j G
            dot = ti_x[:, None] * tj_x[None, :] + ti_y[:, None] * tj_y[None, :]
            part_a = 1j * omega * tl.MU_0 * np.sum(wi[:, None] * wj[None, :] * dot * g)
            # int T_i . grad V, grad V = (1/eps0) int grad_rho G Pi_j dS'
            grad_dot = (ti_x[:, None] * dx + ti_y[:, None] * dy) / r * dg
            part_v = np.sum(wi[:, None] * wj[None, :] * grad_dot) * pi_j / tl.EPS_0
            total += part_a + part_v
    return complex(total)


# ======================================================= record invariants (WP-09a-1)


def record_invariants(mesh):
    """WP-09a-1 Sec. 6.2 k: assert the invariants of the edge records of a rectangle mesh
    (AD-123a), no hand values. Every side of every cell is in exactly one record (the pairs
    (edge_cells[e, s], edge_local[e, s]) with edge_cells[e, s] >= 0 are the 4 P pairs (c, l)
    once each); blocks[0].edges[cell_row[c], edge_local[e, s]] == e for each of them; signs +1
    at (S^+, l^+) and -1 at (S^-, l^-) of every inner edge, and +1 on local 1, 2, -1 on local
    0, 3 everywhere; edge_unknown[e] == e for the inner edges, -1 otherwise, and the inner
    edges are e = 0 ... N - 1; both cells of an inner edge on one level; rooftops == the
    first N records; edge_length[e] == (k_high - k_low) / grid from the vertices. Returns the
    number of edges checked."""
    count = len(mesh.cells)
    block = mesh.blocks[0]
    inner_code = mom.EDGE_TYPES.index("inner")
    open_code = mom.EDGE_TYPES.index("open")
    n_inner = len(mesh.rooftops)
    n_edges = mesh.edge_cells.shape[0]
    assert len(mesh.blocks) == len(mom.CELL_TYPES)
    assert np.array_equal(block.cells, np.arange(count))
    assert np.array_equal(mesh.cell_row, np.arange(count))
    pairs = []
    for e in range(n_edges):
        for s in (0, 1):
            cell, local = int(mesh.edge_cells[e, s]), int(mesh.edge_local[e, s])
            if cell < 0:
                assert s == 1 and local == -1 and mesh.edge_type[e] == open_code, e
                continue
            pairs.append((cell, local))
            assert block.edges[mesh.cell_row[cell], local] == e, (e, s)
    assert sorted(pairs) == [(c, l) for c in range(count) for l in range(4)]
    for e in range(n_edges):
        (c0, c1), (l0, l1) = mesh.edge_cells[e], mesh.edge_local[e]
        if e < n_inner:
            assert mesh.edge_type[e] == inner_code, e
            assert mesh.edge_unknown[e] == e, e
            assert block.signs[mesh.cell_row[c0], l0] == 1, e
            assert block.signs[mesh.cell_row[c1], l1] == -1, e
            assert mesh.cell_level[c0] == mesh.cell_level[c1], e
        else:
            assert mesh.edge_type[e] == open_code, e
            assert mesh.edge_unknown[e] == -1, e
        vertices = block.vertices[mesh.cell_row[c0]]
        a, b = vertices[l0], vertices[(l0 + 1) % 4]
        k_low, k_high = sorted((int(a[0]), int(b[0]))) if a[1] == b[1] else sorted(
            (int(a[1]), int(b[1])))
        assert mesh.edge_length[e] == (k_high - k_low) / mesh.grid, e
    for row in range(count):
        assert [int(v) for v in block.signs[row]] == [-1, 1, 1, -1], row
    assert mesh.rooftops == tuple(
        (int(mesh.edge_cells[e, 0]), int(mesh.edge_cells[e, 1]),
         "x" if mesh.edge_normal[e, 0] == 1.0 else "y") for e in range(n_inner))
    return n_edges
