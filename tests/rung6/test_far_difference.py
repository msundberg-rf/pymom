"""Rung 6, WP-08j-2: far cell pairs of rectangles by a few distances (AD-127c, D152;
spec/algorithms/mom-assembly.md Sec. 5.6 'Few distances', 'Which far rule'; derivation
docs/derivations/far-difference.md).

Oracles and tolerances: the register entry AD-127c and WP-08j-2 Sec. 6. `_exact` against a tensor
Gauss rule written out here (independent); `_tolerance` against the product rule at n_f = 16
(independent of the points and weights); `_border` against the border rule at pair_tol = 1e-12
(independent), for thin cells against n_f = 16; `_points` against numbers worked out by hand;
`_block_independent` against each pair alone (not independent: it tests D150). `test_AD_126_*`: the
numbers of points and the choice of the rule in the fill, against the same pairs alone and against
the look-ups of the kernel objects; the matrix against its elements is `test_AD_126_blocks` of
test_assembly.py.

The closed-form kernels here (`WaveKernel`, `PowerKernel`) carry `wavelength`, so that a far pair
takes the few distances; those of mom_refs.py have none and take the product rule. Cells and gaps
in metres, or in units of a cell where only ratios count.
"""

import functools
import itertools
import json
import math

import mom_refs as R
import numpy as np
import pytest
import test_assembly as A
import test_mom as M

from pymom import mom, tables, tl

REL_EXACT = 1.0e-12
"""AD-127c (i): of the largest integral of the pair."""
FACTOR_TOL = 5
"""AD-127c (ii): the error in units of far_tol, of the largest integral of the pair (Decision:
D152)."""
REL_BORDER = 1.0e-8
"""AD-127c (iii): of the largest integral of the pair and kind (Decision: D152)."""

MM = 1.0e-3
SEED = 20261227
ALL_PAIRS = tuple(itertools.product(mom.WEIGHTS, repeat=2))
VAC = tl.Stack([tl.Layer(1, 1, 1, 1)], [], "halfspace", "halfspace")


def log(test, case, **extra):
    print("R6LOG " + json.dumps({"test": test, "case": case, **extra}, default=str))


# ================================================================== kernel objects


class WaveKernel:
    """K = e^{-jkR}/R - e^{-jkR'}/R', R^2 = rho^2 + dz^2, R'^2 = rho^2 + image^2; without an image
    (None) the first term alone. The difference is formed without cancellation: with s = R' - R =
    (image^2 - dz^2)/(R + R') it is e^{-jkR} (s/(R R') + (1 - e^{-jks})/R'), 1 - e^{-jx} =
    2 sin^2(x/2) + j sin x."""

    c_s = 2.0 * math.pi

    def __init__(self, k, dz=0.0, image=None, kind="k_phi", rho_max=1.0e9):
        self.k, self.dz, self.image = k, dz, image
        self.kind = kind
        self.same_level = dz == 0.0
        self.rho_max = rho_max
        self.wavelength = 2.0 * math.pi / k if k else math.inf

    def value_array(self, rho):
        r = np.sqrt(rho * rho + self.dz**2)
        wave = np.exp(-1j * self.k * r)
        if self.image is None:
            return wave / r
        r_i = np.sqrt(rho * rho + self.image**2)
        s = (self.image**2 - self.dz**2) / (r + r_i)
        x = self.k * s
        return wave * (s / (r * r_i) + (2.0 * np.sin(x / 2.0) ** 2 + 1j * np.sin(x)) / r_i)

    def value(self, rho):
        return complex(self.value_array(np.array([rho]))[0])

    def regular_array(self, rho):
        return self.value_array(rho) - (1.0 / rho if self.same_level else 0.0)

    def regular(self, rho):
        return complex(self.regular_array(np.array([rho]))[0])

    def repeated_integrals(self, rho):
        return R.repeated_by_quadrature(lambda s: self.value_array(s) * s, rho,
                                        self.image or self.dz or math.inf,
                                        4.0 / self.k if self.k else math.inf)


class PowerKernel(WaveKernel):
    """K = (rho^2)^n = (D_x^2 + D_y^2)^n, a polynomial of degree 2n in D_x and in D_y."""

    def __init__(self, n):
        super().__init__(0.0)
        self.n = n

    def value_array(self, rho):
        return (rho * rho) ** self.n + 0j


# ================================================================ (i) exactness


def _factors(t_p, t_q, axis, s, w):
    """w_i w_j t_p(s_i) t_q(s_j) along one axis, a weight along the other axis counted as 1."""
    def of(t):
        if not t.endswith(axis):
            return np.ones(len(s))
        return s if t[0] == "+" else 1.0 - s

    return np.outer(w * of(t_p), w * of(t_q))


def tensor_gauss(n, sides, offset):
    """int_p int_q t_p t_q (D_x^2 + D_y^2)^n for all 25 weight pairs, by Gauss-Legendre of n + 1
    points in each of the four coordinates: exact, the degree in each is at most 2n + 1. sides:
    (a, c) and (b, d); offset: (x_0, y_0). Returns a dict (t_p, t_q) -> float."""
    x, w = np.polynomial.legendre.leggauss(n + 1)
    s, w = (x + 1.0) / 2.0, w / 2.0
    squares = []
    for (a, c), start in zip(sides, offset):
        squares.append((start + c * s[None, :] - a * s[:, None]) ** 2)
    kernel = (squares[0][:, :, None, None] + squares[1][None, None]) ** n
    area = math.prod(sides[0]) * math.prod(sides[1])
    found = {}
    for pair in ALL_PAIRS:
        over_y = np.sum(kernel * _factors(*pair, "y", s, w), axis=(2, 3))
        found[pair] = area * float(np.sum(over_y * _factors(*pair, "x", s, w)))
    return found


def _largest_power(pair, m_x, m_y):
    """The largest n for which the rule with m_x, m_y points integrates (D_x^2 + D_y^2)^n exactly
    with the weights of `pair` (derivation Sec. 2): along an axis with a linear weight the degree 2n
    <= m - 1, along one with the weights (1, 1) 2n <= 2m - 1."""
    text = "".join(pair)
    return min((m - 1) // 2 if axis in text else (2 * m - 1) // 2
               for axis, m in (("x", m_x), ("y", m_y)))


def few_distances(kernel, sides, offset, m_x, m_y, pairs=ALL_PAIRS):
    """The integrals of one cell pair by m_x x m_y points (steps b to d), dict pair -> complex."""
    rules = [mom._axis_rules(np.array([a]), np.array([c]), m)
             for (a, c), m in zip(sides, (m_x, m_y))]
    found = mom._far_moments((kernel,), (None,), np.array(offset, dtype=float)[:, None], rules,
                             np.zeros((2, 1), dtype=int), tuple((0, *pair) for pair in pairs))
    assert found.shape == (len(pairs), 1) and found.dtype == complex
    return dict(zip(pairs, found[:, 0].tolist()))


EXACT_POINTS = ((2, 2), (3, 2), (2, 5), (4, 4), (5, 3), (7, 4), (4, 9), (8, 8), (13, 6), (11, 20),
                (20, 20))
"""(m_x, m_y) of `test_AD_127c_exact`, 2 to 20, most of them unequal."""


@pytest.mark.parametrize("points", EXACT_POINTS, ids=lambda one: f"{one[0]}x{one[1]}")
def test_AD_127c_exact(points):
    """AD-127c (i), derivation Sec. 2, 3: K = (D_x^2 + D_y^2)^n with the largest n the rule must
    integrate exactly, all 25 weight pairs, sides 1:1 to 1:1000 on both axes and between the cells,
    both signs of both offsets, overlapping cells too (the rule does not ask for a gap), against
    tensor Gauss of the exact order within 1e-12 of the largest integral."""
    m_x, m_y = points
    rng = np.random.default_rng(SEED + 100 * m_x + m_y)
    cases = [(((1.0, 1.0), (1.0, 1.0)), (2.5, -1.7)), (((1.0, 1e-3), (1e-3, 1.0)), (-1.4, 1.1)),
             (((1.0, 1e-3), (1.0, 1e-3)), (0.3, 2.0)), (((2.0, 3.0), (0.5, 0.7)), (-6.0, -4.0))]
    for signs in itertools.product((-1.0, 1.0), repeat=2):
        for _ in range(2):
            a, c, b, d = 10.0 ** rng.uniform(-3.0, 0.0, 4)
            offset = [sign * rng.uniform(0.0, 3.0) for sign in signs]
            cases.append((((a, c), (b, d)), offset))
    worst = 0.0
    limits = {pair: _largest_power(pair, m_x, m_y) for pair in ALL_PAIRS}
    assert len(set(limits.values())) > 1
    for sides, offset in cases:
        for n in sorted(set(limits.values())):
            ref = tensor_gauss(n, sides, offset)
            found = few_distances(PowerKernel(n), sides, offset, m_x, m_y)
            scale = max(map(abs, ref.values()))
            for pair, limit in limits.items():
                if n <= limit:
                    error = abs(found[pair] - ref[pair]) / scale
                    worst = max(worst, error)
                    assert error <= REL_EXACT, (sides, offset, n, pair)
    log("AD_127c_exact", f"{m_x} x {m_y}", worst=worst, tol=REL_EXACT)


# ======================================================== the numbers of points

POINTS = (
    # sides (a, c), (b, d); gap; k; far_tol; (m_x, m_y)
    (((8.0, 10.0), (4.0, 6.0)), 12.0, 0.0, 1e-9, (16, 11)),
    (((8.0, 10.0), (4.0, 6.0)), 12.0, 0.0, 1e-6, (10, 8)),
    (((8.0, 10.0), (4.0, 6.0)), 12.0, 0.0, 1e-12, (22, 15)),
    (((4.0, 6.0), (8.0, 10.0)), 12.0, 0.0, 1e-9, (11, 16)),
    (((1.0, 39.0), (0.03, 0.01)), 99.0, 0.0, 1e-9, (8, 3)),
    (((1.0, 39.0), (0.03, 0.01)), 99.0, 0.0, 1e-2, (3, 2)),
    (((8.0, 10.0), (4.0, 6.0)), 12.0, 0.8, 1e-9, (17, 14)),
    (((8.0, 10.0), (3.0, 1.0)), 12.0, 1e3, 1e-2, (40, 40)),
)
"""Cases of `test_AD_127c_points`, worked out by hand from step a: error(m) = 5/(m^2 r^m) +
10 x^m/m!, r = y + sqrt(1 + y^2), y = gap/h, x = k h/4.
1 to 3: h_x = 9, y = 4/3, r = 4/3 + 5/3 = 3; h_y = 5, y = 12/5, r = 12/5 + 13/5 = 5.
  1e-9 : 5/(15^2 3^15) = 1.5e-9, 5/(16^2 3^16) = 4.5e-10;
         5/(10^2 5^10) = 5.1e-9, 5/(11^2 5^11) = 8.5e-10
  1e-6 : 5/(9^2 3^9) = 3.1e-6, 5/(10^2 3^10) = 8.5e-7; 5/(7^2 5^7) = 1.3e-6, 5/(8^2 5^8) = 2.0e-7
  1e-12: 5/(21^2 3^21) = 1.1e-12, 5/(22^2 3^22) = 3.3e-13;
         5/(14^2 5^14) = 4.2e-12, 5/(15^2 5^15) = 7.3e-13
4: the axes exchanged.
5, 6: h_x = 20, y = 4.95, r = 4.95 + 5.05 = 10; h_y = 0.02, r = 9900.
  1e-9 : 5/(7^2 10^7) = 1.0e-8, 5/(8^2 10^8) = 7.8e-10;
         5/(2^2 9900^2) = 1.3e-8, 5/(3^2 9900^3) = 5.7e-13
  1e-2 : 5/(2^2 10^2) = 1.25e-2, 5/(3^2 10^3) = 5.6e-4; m_y = 2, the least allowed
7: as 1 with x = 1.8 and 1: 10 1.8^16/16! = 5.8e-9;
   10 1.8^17/17! + 5/(17^2 3^17) = 6.1e-10 + 1.3e-10;
   10/13! = 1.6e-9; 10/14! + 5/(14^2 5^14) = 1.1e-10 + 4.2e-12
8: x = 2250 and 500: the law asks for more points than N_MAX_FAR = 40."""


def _corners(sides, start):
    """The observation and the source cell (x0, y0, x1, y1) with the given sides, the lower left
    corners at 0 and at `start`."""
    (a, c), (b, d) = sides
    return (0.0, 0.0, a, b), (start[0], start[1], start[0] + c, start[1] + d)


def test_AD_127c_points():
    """AD-127c, step a (D152): m_x and m_y by `_far_points` for the hand values of POINTS, each pair
    alone and pairs together (`==`): thin cells take other numbers per axis, a high frequency takes
    more, the user's tolerance counts. Then the distances a far pair of `cell_pair_integral` takes,
    two levels, 3-D gap sqrt(8^2 + 8^2 + 4^2) = 12: 16 x 11 as in the first case (with the lateral
    gap, 11.3, m_y would be 12)."""
    assert (mom.FAR_C, mom.FAR_WAVE_C, mom.FAR_WAVE_D) == (5, 10, 4)
    assert (mom.N_MIN_FAR, mom.N_MAX_FAR) == (2, 40)
    assert (mom.FAR_TOL, mom.FAR_TOL_RANGE, mom.FAR_RULE) == (1e-9, (1e-12, 1e-2), "moments")
    together = {}
    for sides, gap, k, tol, expected in POINTS:
        p, q = (np.array(cell)[:, None] for cell in _corners(sides, (64.0, 32.0)))
        wavelength = 2.0 * math.pi / k if k else math.inf
        found = mom._far_points(p, q, np.array([gap]), wavelength, tol)
        assert found.tolist() == [[expected[0]], [expected[1]]], (sides, gap, k, tol)
        together.setdefault((wavelength, tol), []).append((p, q, gap, expected))
    several = 0
    for (wavelength, tol), cases in together.items():
        p, q = (np.concatenate([case[side] for case in cases], axis=1) for side in (0, 1))
        found = mom._far_points(p, q, np.array([case[2] for case in cases]), wavelength, tol)
        assert found.T.tolist() == [list(case[3]) for case in cases]
        several += len(cases) > 1
    assert several
    sides = ((8.0, 10.0), (4.0, 6.0))
    p, q = _corners(sides, (16.0, 12.0))
    for k, orders, count in ((0.0, None, 16 * 11), (0.0, {"far_tol": 1e-6}, 10 * 8),
                             (0.8, None, 17 * 14)):
        kernel = Recording(WaveKernel(k, dz=4.0))
        res = mom.cell_pair_integral(kernel, VAC, (*p, 0.0), "1", (*q, 4.0), "1", orders=orders)
        assert kernel.lengths == [count] and res.rule == "far"
        assert res.orders == {"far_tol": (orders or {}).get("far_tol", 1e-9)}


class Recording:
    """A kernel object that records the number of distances of every `value_array` call and counts
    the calls of `repeated_integrals`; the attributes are those of the object it holds."""

    def __init__(self, inner):
        self.inner = inner
        self.lengths, self.repeated = [], 0

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def value_array(self, rho):
        self.lengths.append(len(rho))
        return self.inner.value_array(rho)

    def repeated_integrals(self, rho):
        self.repeated += 1
        return self.inner.repeated_integrals(rho)


# ================================================================ (ii) tolerance

REFERENCE = {"far_rule": "product", "n_f": 16, "n_f_close": 16}


def far_pair(rng, kind, ratio):
    """A seeded far pair (p, q), both (x0, y0, x1, y1, z), sides from 1/ratio to 1. kind: "limit", a
    gap of one larger diameter in a random direction of (g_x, g_y, dz), the overlaps along an axis
    with a gap 0 random; "above", equal or unequal cells above each other, one diameter apart in
    height; "beyond", as "limit" with a gap of 1 to 60 diameters. One millionth more than the
    diameter, so that the pair lies beyond the limit whatever the rounding."""
    a, b, c, d = ratio ** rng.uniform(-1.0, 0.0, 4)
    if kind == "above" and rng.random() < 0.7:
        c, d = a, b
    diameter = max(math.hypot(a, b), math.hypot(c, d)) * (1.0 + 1e-6)
    if kind == "above":
        g_x, g_y, dz = 0.0, 0.0, diameter
    else:
        gap = diameter * (1.0 if kind == "limit" else 60.0 ** rng.uniform(0.0, 1.0))
        parts = np.abs(rng.normal(size=3)) * rng.choice([0.0, 1.0], 3)
        parts = parts if parts.any() else np.array([1.0, 0.0, 0.0])
        g_x, g_y, dz = (gap * parts / np.linalg.norm(parts)).tolist()
    start = []
    for g, own, other in ((g_x, a, c), (g_y, b, d)):
        if g > 0.0:
            start.append(own + g if rng.random() < 0.5 else -other - g)
        elif kind == "above" and own == other:
            start.append(0.0)
        else:
            start.append(rng.uniform(-other, own))
    return ((0.0, 0.0, a, b, 0.0),
            (start[0], start[1], start[0] + c, start[1] + d, dz))


def all_weights(kernel, p, q, orders):
    """The 25 integrals of a pair with every weight pair in one pass (`_pair`), (25,), and their
    `PairResult.orders`."""
    found = mom._pair(((kernel.kind, kernel, ALL_PAIRS),), VAC, p, q, mom._check_orders(orders))
    results = [found[(kernel.kind, *pair)] for pair in ALL_PAIRS]
    assert all(one.orders == results[0].orders for one in results)
    return np.array([one.value for one in results]), results[0].orders


@pytest.mark.parametrize("kind", ("limit", "above", "beyond"))
def test_AD_127c_tolerance(kind):
    """AD-127c (ii), D152: closed-form kernels e^{-jkR}/R, two out of three with an image as near as
    1e-3 of the larger side up to that side, sides to 1:20, k times the larger side up to 3, one and
    two levels: all 25 weight pairs by the few distances at far_tol 1e-6, 1e-9, 1e-11 against the
    product rule at n_f = 16, within 5 far_tol of the largest integral. A third of the pairs at one
    diameter, a third above each other at one diameter (the worst case of the review), a third from
    1 to 60 diameters."""
    rng = np.random.default_rng(SEED + ("limit", "above", "beyond").index(kind))
    worst = dict.fromkeys((1e-6, 1e-9, 1e-11), 0.0)
    for n in range(200):
        p, q = far_pair(rng, kind, 20.0)
        side = max(p[2], p[3], q[2] - q[0], q[3] - q[1])
        dz = q[4]
        image = None if n % 3 == 0 else dz + side * 10.0 ** rng.uniform(-3.0, 0.0)
        k = 0.0 if n % 5 == 0 else 3.0 * rng.random() ** 2 / side
        kernel = WaveKernel(k, dz, image)
        ref, used = all_weights(kernel, p, q, REFERENCE)
        assert used == {"n_f": 16}
        scale = np.max(np.abs(ref))
        for tol in worst:
            found, used = all_weights(kernel, p, q, {"far_tol": tol})
            assert used == {"far_tol": tol}
            error = float(np.max(np.abs(found - ref)) / scale) / tol
            worst[tol] = max(worst[tol], error)
            assert error <= FACTOR_TOL, (p, q, k, image, tol, error)
    log("AD_127c_tolerance", kind, worst_in_far_tol=worst, tol=FACTOR_TOL)


# ================================================= (iii) kernel tables, the border rule

EPS_R = 4.34 * (1.0 - 0.02j)
OMEGA1 = 2.0 * math.pi * 1.0e9
TABLE_RHO_MAX = 52.0 * MM


def slab(height):
    """A substrate of the given height on a `pec` plane, air above."""
    return tl.Stack([tl.Layer(EPS_R, EPS_R, 1.0, 1.0), tl.Layer(1.0, 1.0, 1.0, 1.0)], [height],
                    "pec", "halfspace", z_bottom=0.0)


@functools.lru_cache(maxsize=None)
def slab_tables(height, two_levels):
    """Both kernel tables of `slab(height)` at 1 GHz and tau_tab = 1e-9, on the air interface or
    between the middle of the substrate and the interface."""
    z_m = height / 2.0 if two_levels else height
    return tuple(tables.kernel_table(kind, slab(height), OMEGA1, z_m, height, TABLE_RHO_MAX,
                                     tau_tab=1.0e-9) for kind in tables.KINDS)


def slab_pair(rng, height, two_levels, ratio, largest_gap):
    """A seeded pair of cells on the levels of `slab_tables`: the longest side from 1 to 100 times
    `height`, uniform in the logarithm, but at most 10 mm, the others shorter by a factor up to
    `ratio`; a 3-D gap of 1 to `largest_gap` diameters (or the distance of the levels, if that is
    more), in a random direction of the plane."""
    longest = min(height * 100.0 ** rng.uniform(0.0, 1.0), 10.0 * MM)
    a, b, c, d = longest * ratio ** rng.uniform(-1.0, 0.0, 4)
    diameter = max(math.hypot(a, b), math.hypot(c, d))
    dz = height / 2.0 if two_levels else 0.0
    gap = diameter * (1.0 + 1e-6 + (largest_gap - 1.0) * rng.random())
    lateral = math.sqrt(max(gap**2 - dz**2, 0.0))
    angle = rng.choice([0.0, rng.uniform(0.0, 0.5 * math.pi), 0.5 * math.pi])
    start = []
    for g, own, other in ((lateral * math.cos(angle), a, c), (lateral * math.sin(angle), b, d)):
        if g < 1e-9 * diameter:
            start.append(rng.uniform(-other, own))
        else:
            start.append(own + g if rng.random() < 0.5 else -other - g)
    return ((0.0, 0.0, a, b, height - dz),
            (start[0], start[1], start[0] + c, start[1] + d, height))


@pytest.mark.parametrize("two_levels", (False, True), ids=("one-level", "two-levels"))
@pytest.mark.parametrize("height", (0.1 * MM, 0.8 * MM), ids=("h0.1", "h0.8"))
def test_AD_127c_border(height, two_levels):
    """AD-127c (iii), D152: kernel tables of a slab at tau_tab = 1e-9, both kinds, one and two
    levels, cells from 1 to 100 times the substrate height: all 25 weight pairs by the few distances
    (the default far_tol) against the border rule at pair_tol = 1e-12, called directly, for sides to
    1:3 and gaps of 1 to 1.5 diameters; against the product rule at n_f = 16 for sides to 1:20 and
    gaps of 1 to 2 diameters; within 1e-8 of the largest integral of the pair and kind."""
    rng = np.random.default_rng(SEED + 10 * two_levels + int(height / (0.1 * MM)))
    worst = {}
    for reference, ratio, largest_gap in (("border", 3.0, 1.5), ("n_f 16", 20.0, 2.0)):
        for _ in range(25):
            p, q = slab_pair(rng, height, two_levels, ratio, largest_gap)
            request = tuple((table.kind, table, ALL_PAIRS)
                            for table in slab_tables(height, two_levels))
            found = mom._pair(request, slab(height), p, q, {})
            assert {tuple(one.orders.items()) for one in found.values()} == {(("far_tol", 1e-9),)}
            if reference == "border":
                # one pair, an array of one (D153)
                cells = (np.array(cell[:4])[:, None] for cell in (p, q))
                ref = {key: value[0]
                       for key, value in mom._border_rule(request, *cells, 1.0e-12).items()}
            else:
                ref = {key: one.value for key, one in mom._pair(
                    request, slab(height), p, q, mom._check_orders(REFERENCE)).items()}
            for kind in tables.KINDS:
                scale = max(abs(ref[kind, *pair]) for pair in ALL_PAIRS)
                error = max(abs(found[kind, *pair].value - ref[kind, *pair])
                            for pair in ALL_PAIRS) / scale
                worst[reference, kind] = max(worst.get((reference, kind), 0.0), error)
    log("AD_127c_border", f"h {height}, {'two' if two_levels else 'one'}",
        worst={" ".join(key): value for key, value in worst.items()}, tol=REL_BORDER)
    assert max(worst.values()) <= REL_BORDER


# ================================================================ which far rule

FAR_KEYS = ("n_f", "n_f_close")
NEAR_SETTINGS = {"n_o": 2, "n_u": 2, "n_r": 2, "n_o_thin": 2, "n_u_thin": 2,
                 "near_weights": "ray_moments"}
UNIT = (0.0, 0.0, 1.0, 1.0, 0.0)
"""A unit square; the cells below lie beside it, their gap in diameters (sqrt(2)) in the name."""
BESIDE = {"touching": (1.0, 0.0, 2.0, 1.0, 0.0), "0.7": (2.0, 0.0, 3.0, 1.0, 0.0),
          "1.4": (3.0, 0.0, 4.0, 1.0, 0.0), "3.5": (6.0, 0.0, 7.0, 1.0, 0.0)}


def expected_far(orders):
    """The table of 'Which far rule', written out: "moments" or "product" for the pairs beyond the
    border rule, None if the combination is refused."""
    near = any(key in orders for key in NEAR_SETTINGS)
    if near and orders.get("pair_rule") == "border":
        return None
    product = orders.get("pair_rule", "product" if near else "border") == "product"
    counted = any(key in orders for key in FAR_KEYS)
    if orders.get("far_rule") == "moments":
        return None if product or counted else "moments"
    if product or counted or orders.get("far_rule") == "product":
        return None if "far_tol" in orders else "product"
    return "moments"


def test_AD_127c_choice():
    """AD-127c, D152, Q403 ('Which far rule'): all combinations of "far_rule", "far_tol", "n_f",
    "n_f_close", "pair_rule" and one near setting (absent, or given): refused with a ValueError
    before any kernel call that names two of the keys, or the rule and the setting used by a
    touching pair, by one within one diameter, by one between one and two diameters and by one
    beyond, all told by `PairResult.orders` and by the look-ups of the kernel: no pair within one
    diameter takes the few distances. "pair_tol" goes with both far rules."""
    values = {"far_rule": (None, "moments", "product"), "far_tol": (None, 1e-6), "n_f": (None, 3),
              "n_f_close": (None, 5), "pair_rule": (None, "border", "product"), "n_o": (None, 2)}
    seen = {"moments": 0, "product": 0, None: 0}
    for combination in itertools.product(*values.values()):
        orders = {key: one for key, one in zip(values, combination) if one is not None}
        want = expected_far(orders)
        seen[want] += 1
        kernel = Recording(WaveKernel(0.0))
        if want is None:
            with pytest.raises(ValueError, match="orders: ") as info:
                mom.cell_pair_integral(kernel, VAC, UNIT, "1", BESIDE["3.5"], "1", orders=orders)
            assert sum(repr(key) in str(info.value) for key in orders) >= 2, (orders, info.value)
            assert kernel.lengths == [] and kernel.repeated == 0
            continue
        product_pairs = orders.get("pair_rule", "product" if "n_o" in orders else "border")
        few = {"far_tol": orders.get("far_tol", 1e-9)}
        closer, beyond = {"n_f": orders.get("n_f_close", 6)}, {"n_f": orders.get("n_f", 4)}
        expected = {"0.7": {"pair_tol": 1e-8} if product_pairs == "border" else closer,
                    "1.4": few if want == "moments" else closer,
                    "3.5": few if want == "moments" else beyond}
        for name, used in expected.items():
            kernel.lengths.clear()
            kernel.repeated = 0
            res = mom.cell_pair_integral(kernel, VAC, UNIT, "1", BESIDE[name], "1", orders=orders)
            assert res.orders == used and res.rule == "far", (orders, name)
            if "pair_tol" in used:
                assert kernel.lengths == [] and kernel.repeated == 1
            elif "n_f" in used:
                assert kernel.lengths == [used["n_f"] ** 4] and kernel.repeated == 0
            else:
                assert len(kernel.lengths) == 1 and kernel.lengths[0] < 256
        res = mom.cell_pair_integral(R.ConstantKernel("k_phi", True, 100.0), VAC, UNIT, "1",
                                     BESIDE["touching"], "1", orders=orders)
        assert set(res.orders) == ({"pair_tol"} if product_pairs == "border"
                                   else {"n_o", "n_u", "n_r"})
    assert min(seen.values()) > 0 and sum(seen.values()) == 144
    kernel = WaveKernel(0.0)
    for orders in ({"pair_tol": 1e-6, "far_tol": 1e-5}, {"pair_tol": 1e-6, "far_rule": "product"}):
        close, far = (mom.cell_pair_integral(kernel, VAC, UNIT, "1", BESIDE[name], "1",
                                             orders=orders).orders for name in ("0.7", "3.5"))
        assert close == {"pair_tol": 1e-6}
        assert far == ({"far_tol": 1e-5} if "far_tol" in orders else {"n_f": 4})
    for key, value in NEAR_SETTINGS.items():
        for other in ({"far_tol": 1e-6}, {"far_rule": "moments"}):
            with pytest.raises(ValueError, match=f"orders: .*{key}"):
                mom.cell_pair_integral(kernel, VAC, UNIT, "1", BESIDE["3.5"], "1",
                                       orders={key: value, **other})


def test_AD_127c_no_wavelength():
    """AD-127c, D173 ('Which far rule'): a kernel object without `wavelength`, also a port kernel,
    takes the product rule with its default orders, whatever "far_rule" or "far_tol" says, and with
    "n_f" those of the user; one such object of two in a pass is enough. A port table (kind
    "p_phi") with a `wavelength` takes the rule of the matrix, the few distances. With two
    wavelengths the smaller one sets the numbers of points of both."""
    port = WaveKernel(0.0, kind="p_phi")
    assert port.wavelength == math.inf
    few = {"far_tol": 1e-9}
    for orders, used in ((None, few), ({"far_rule": "moments"}, few),
                         ({"far_tol": 1e-6}, {"far_tol": 1e-6}),
                         ({"far_rule": "product"}, {"n_f": 4}), ({"n_f": 8}, {"n_f": 8})):
        res = mom.cell_pair_integral(port, VAC, UNIT, "1", BESIDE["3.5"], "1", orders=orders)
        assert res.orders == used, orders
    res = mom.cell_pair_integral(port, VAC, UNIT, "1", BESIDE["1.4"], "1")
    assert res.orders == few
    without = R.ClosedFormKernel("k_phi", 0.0, 100.0)
    port_without = R.ClosedFormKernel("p_phi", 0.0, 100.0)
    assert not hasattr(without, "wavelength") and not hasattr(port_without, "wavelength")
    for kernel in (port_without, without):
        for orders, n_f in ((None, 4), ({"far_rule": "moments"}, 4), ({"far_tol": 1e-6}, 4),
                            ({"far_rule": "product"}, 4), ({"n_f": 8}, 8)):
            res = mom.cell_pair_integral(kernel, VAC, UNIT, "1", BESIDE["3.5"], "1", orders=orders)
            assert res.orders == {"n_f": n_f}, (kernel.kind, orders)
        res = mom.cell_pair_integral(kernel, VAC, UNIT, "1", BESIDE["1.4"], "1",
                                     orders={"far_tol": 1e-6})
        assert res.orders == {"n_f": 6}
    one_pair = (("1", "1"),)

    def used(*kernels):
        """The setting and the look-ups of one pass with G^A_xx and K^Phi."""
        recorded = [Recording(kernel) for kernel in kernels]
        request = tuple((kernel.kind, kernel, one_pair) for kernel in recorded)
        found = mom._pair(request, VAC, UNIT, BESIDE["3.5"], {})
        settings = [one.orders for one in found.values()]
        assert settings[0] == settings[1] and recorded[0].lengths == recorded[1].lengths
        return settings[0], recorded[0].lengths[0]

    g_a, fast = WaveKernel(0.1, kind="g_a_xx"), WaveKernel(2.0, kind="k_phi")
    slow = WaveKernel(0.1, kind="k_phi")
    fast_a = WaveKernel(2.0, kind="g_a_xx")
    assert used(g_a, without) == ({"n_f": 4}, 256)
    (few, low), (_, first), (_, second), (_, both) = (
        used(g_a, slow), used(g_a, fast), used(fast_a, slow), used(fast_a, fast))
    assert few == {"far_tol": 1e-9} and low < first == second == both


BAD_WAVELENGTHS = (math.nan, 0.0, -0.1, -math.inf, True, np.bool_(True), "0.1", None, 0.1 + 0j)


def test_AD_127c_inputs():
    """WP-08j-2 Sec. 4a: a "far_tol" out of range, nan, a bool or a string and an unknown "far_rule"
    are a ValueError before any kernel call, the ends of the range are accepted; so is a kernel
    `wavelength` that is not a real number > 0, in `cell_pair_integral`, `a_element`, `v_element`
    and `z_matrix`; inf gives the numbers of points of a wave of zero frequency. `z_matrix`,
    `a_element` and `v_element` refuse the same combinations and record the settings given."""
    kernel = Recording(WaveKernel(0.0))
    far = BESIDE["3.5"]
    for key, values in (("far_tol", (0.99e-12, 1.01e-2, 0.0, -1e-9, math.nan, math.inf, True,
                                     "1e-9", None, 1e-9 + 0j)),
                        ("far_rule", ("Moments", "few", "", b"moments", None, True, 1))):
        for value in values:
            with pytest.raises(ValueError, match=rf"orders\['{key}'\] must"):
                mom.cell_pair_integral(kernel, VAC, UNIT, "1", far, "1", orders={key: value})
    mesh = mom.Mesh([(float(k), 0.0, k + 1.0, 1.0, 0.0) for k in range(7)])
    omega = 1.0

    def kernels(wavelength=math.inf):
        found = {}
        for kind in tables.KINDS:
            found[kind, 0.0, 0.0] = Recording(WaveKernel(0.0, kind=kind))
            found[kind, 0.0, 0.0].wavelength = wavelength
        return found

    calls = (lambda given, **kw: mom.z_matrix(mesh, given, VAC, omega, **kw, engine="python"),
             lambda given, **kw: mom.a_element(mesh, 0, 5, given, VAC, omega, **kw),
             lambda given, **kw: mom.v_element(mesh, 0, 5, given, VAC, omega, **kw))
    for value in BAD_WAVELENGTHS:
        kernel.wavelength = value
        given = kernels(value)
        for call in (lambda: mom.cell_pair_integral(kernel, VAC, UNIT, "1", far, "1"),
                     *(functools.partial(call, given) for call in calls)):
            with pytest.raises(ValueError, match="kernel wavelength must"):
                call()
        assert all(one.lengths == [] and one.repeated == 0 for one in (kernel, *given.values()))
    given = kernels()
    for call in calls:
        with pytest.raises(ValueError, match="orders: 'far_tol' .*'n_f'"):
            call(given, orders={"far_tol": 1e-6, "n_f": 4})
    assert all(one.lengths == [] and one.repeated == 0 for one in given.values())
    for orders in ({"far_tol": 1e-6}, {"far_rule": "moments"}, {"far_rule": "product"}):
        assert all(call(given, orders=orders).settings == orders for call in calls)
    lengths = []
    for wavelength in (math.inf, 1e30):
        kernel.wavelength = wavelength
        kernel.lengths.clear()
        for tol in (*mom.FAR_TOL_RANGE, np.float64(1e-6)):
            res = mom.cell_pair_integral(kernel, VAC, UNIT, "1", far, "1", orders={"far_tol": tol})
            assert res.orders == {"far_tol": float(tol)}
        lengths.append(list(kernel.lengths))
    assert lengths[0] == lengths[1] and lengths[0][0] > lengths[0][2] > lengths[0][1]


# ================================================= many pairs in arrays, the matrix fill


class _Lengths:
    """A `KernelTable` that records the number of distances of every array `_far_moments` gives
    it."""

    def __init__(self, table):
        self.table, self.kind, self.lengths = table, table.kind, []

    def _value_parts(self, rho, piece):
        self.lengths.append(rho.size)
        return self.table._value_parts(rho, piece)


def test_AD_127c_block_independent(monkeypatch):
    """AD-127c, D150: no digit of a pair depends on the other pairs of an array nor on the size of
    the arrays. The numbers of points (`_far_points`), the points and weights (`_axis_rules`) and
    all 25 integrals of both kinds (`_far_moments`) of 23 seeded pairs alone `==` those in arrays of
    2, of 7 and of all, in another order, and with other values of _FAR_BLOCK. One level and two, the
    piece of the tables given and looked up. The arrays that reach the kernel objects hold every
    distance once, at most _FAR_BLOCK of them, or those of one pair where that is more."""
    rng = np.random.default_rng(SEED + 1)
    terms = tuple((n, *pair) for n in range(2) for pair in ALL_PAIRS)
    for levels in ((M.Z_SP, M.Z_SP), (M.Z_SP2, M.Z_SP)):
        p, q = M.block_pairs(rng, 23, levels[0] != levels[1])
        sides_p, sides_q = p[2:] - p[:2], q[2:] - q[:2]
        kernels = tuple(_Lengths(M.sp_table(kind, *levels)) for kind in tables.KINDS)
        held = [M.piece_by_hand(kernels[0].table, p[:, m], q[:, m]) for m in range(23)]
        largest = max(set(held) - {None}, key=held.count)
        inside = [m for m in range(23) if held[m] == largest]
        assert len(inside) > 3

        def integrals(members, points, piece):
            """All integrals of the pairs `members`, the rules formed for these pairs only."""
            rules = [mom._axis_rules(sides_p[axis, members], sides_q[axis, members], m)
                     for axis, m in enumerate(points)]
            places = np.tile(np.arange(len(members)), (2, 1))
            return mom._far_moments(kernels, (piece, piece), q[:2, members] - p[:2, members], rules,
                                    places, terms), rules

        gap = mom._gap(p, q, levels[1] - levels[0])
        numbers = mom._far_points(p, q, gap, 0.01, 1e-9)
        assert len(set(numbers[0].tolist())) > 2 and (numbers[0] != numbers[1]).any()
        for m in range(23):
            assert gap[m] == mom._gap(p[:, m], q[:, m], levels[1] - levels[0])
            assert np.array_equal(mom._far_points(p[:, [m]], q[:, [m]], gap[[m]], 0.01, 1e-9),
                                  numbers[:, [m]])
        for points in ((2, 2), (3, 7), (8, 5), (15, 15)):
            for members, piece in ((list(range(23)), None), (inside, largest)):
                single = [integrals([m], points, piece) for m in members]
                alone = np.concatenate([one[0] for one in single], axis=1)
                assert np.isfinite(alone).all() and (alone != 0.0).all()
                shuffled = rng.permutation(len(members)).tolist()
                for block in (None, 1000, 1):
                    with monkeypatch.context() as patch:
                        if block is not None:
                            patch.setattr(mom, "_FAR_BLOCK", block)
                        for size in ((2, 7, 23) if block is None else (23,)):
                            for start in range(0, len(shuffled), size):
                                part = shuffled[start:start + size]
                                for kernel in kernels:
                                    kernel.lengths.clear()
                                found, rules = integrals([members[m] for m in part], points, piece)
                                assert np.array_equal(found, alone[:, part]), (levels, points,
                                                                               block, size)
                                for axis, (delta, weights) in enumerate(rules):
                                    for n, m in enumerate(part):
                                        one = single[m][1][axis]
                                        assert np.array_equal(delta[:, n], one[0][:, 0])
                                        assert np.array_equal(weights[:, :, n], one[1][:, :, 0])
                                count = points[0] * points[1]
                                for kernel in kernels:
                                    assert sum(kernel.lengths) == len(part) * count
                                    assert max(kernel.lengths) <= max(mom._FAR_BLOCK, count)
    log("AD_127c_block_independent", "SP", equal=True)


def _two_level_mesh():
    """Cells of random sides on the two levels of the SP stack, in a mixed order."""
    rng = np.random.default_rng(SEED + 2)
    cells = (A._uneven_grid(rng, 6, 2, 1.6 * MM, 0.4 * MM, M.Z_SP, 1.0)
             + A._uneven_grid(rng, 5, 1, 1.4 * MM, 0.2 * MM, M.Z_SP2, 1.0))
    return mom.Mesh([cells[k] for k in rng.permutation(len(cells))])


def test_AD_126_few_points(monkeypatch):
    """AD-126, D151, steps a, b: the fill and a single element take the same numbers of points for
    every far pair of cells, from the same cells, the same gap and the same wavelength, bit for bit;
    every far pair once in the fill; and the points and weights from the same sides, bit for bit.
    Two levels, unequal cells."""
    mesh = _two_level_mesh()
    kernels = {(kind, *z): M.sp_table(kind, *z) for kind in tables.KINDS
               for z in ((M.Z_SP, M.Z_SP), (M.Z_SP2, M.Z_SP2), (M.Z_SP2, M.Z_SP))}
    found, original = [], mom._far_points
    sides, axis_rules = set(), mom._axis_rules

    def recorded(p, q, gap, wavelength, tol):
        points = original(p, q, gap, wavelength, tol)
        found.extend(((*pair, wavelength, tol), tuple(numbers)) for pair, numbers in zip(
            np.concatenate([p, q, gap[None]]).T.tolist(), points.T.tolist()))
        return points

    def of_sides(a, c, m):
        sides.update(zip(a.tolist(), c.tolist(), [m] * len(a)))
        return axis_rules(a, c, m)

    monkeypatch.setattr(mom, "_far_points", recorded)
    monkeypatch.setattr(mom, "_axis_rules", of_sides)
    mom.z_matrix(mesh, kernels, M.SP, M.OMEGA25, engine="python")
    in_fill, sides_in_fill = dict(found), set(sides)
    assert len(in_fill) == len({one[0] for one in found})
    count = len(found)
    found.clear()
    sides.clear()
    n = len(mesh.rooftops)
    for i in range(n):
        for j in range(i, n):
            mom.v_element(mesh, i, j, kernels, M.SP, M.OMEGA25)
            mom.a_element(mesh, i, j, kernels, M.SP, M.OMEGA25)
    assert dict(found) == in_fill
    assert sides == sides_in_fill
    numbers = set(in_fill.values())
    log("AD_126_few_points", "two levels", pairs=count, numbers=len(numbers), sides=len(sides))
    assert len(numbers) > 10 and any(m_x != m_y for m_x, m_y in numbers)


def _wave_kernels(wavelengths, k=0.0):
    """Recording kernel objects for the levels 0 and 0.5, keyed as `z_matrix` takes them, with the
    wavelengths given per key (None: the object has none)."""
    found = {}
    for (kind, z_m, z_n), wavelength in wavelengths.items():
        kernel = WaveKernel(k, dz=z_n - z_m, kind=kind)
        kernel.wavelength = wavelength
        if wavelength is None:
            del kernel.wavelength
        found[kind, z_m, z_n] = Recording(kernel)
    return found


def test_AD_126_far_rule():
    """'Which far rule' in the fill (AD-127c, D152): if one kernel object of a pair of levels has no
    wavelength, both kinds take the product rule there and the other pairs of levels the few
    distances; of two wavelengths the smaller one counts for both kinds. The matrix `==` the one
    with "far_rule" "product", or with the smaller wavelength on both objects; the numbers of
    distances per kernel object. "far_tol" and "far_rule" of the user reach the fill."""
    mesh = mom.Mesh([(float(k), y, k + 1.0, y + 1.0, z) for z, y in ((0.0, 0.0), (0.5, 0.2))
                     for k in range(8)])
    levels = ((0.0, 0.0), (0.5, 0.5), (0.0, 0.5))
    keys = [(kind, *z) for z in levels for kind in tables.KINDS]

    def fill(wavelengths, orders=None):
        kernels = _wave_kernels({**dict.fromkeys(keys, 60.0), **wavelengths})
        matrix = mom.z_matrix(mesh, kernels, VAC, 1.0, orders=orders, engine="python").matrix
        return matrix, {key: sum(kernel.lengths) for key, kernel in kernels.items()}

    few, of_few = fill({})
    product, of_product = fill({}, {"far_rule": "product"})
    assert not np.array_equal(few, product)
    assert np.max(np.abs(few - product)) < 1e-6 * np.max(np.abs(few))
    assert all(of_few[key] < 0.8 * of_product[key] for key in keys)
    # without any wavelength: the product rule everywhere, whatever "far_rule" says
    for orders in (None, {"far_rule": "moments"}, {"far_tol": 1e-6}):
        matrix, count = fill(dict.fromkeys(keys, None), orders)
        assert np.array_equal(matrix, product) and count == of_product
    # one object of one pair of levels without
    for missing in (("k_phi", 0.0, 0.5), ("g_a_xx", 0.0, 0.0)):
        _, count = fill({missing: None})
        for key in keys:
            assert count[key] == (of_product if key[1:] == missing[1:] else of_few)[key], key
    # two wavelengths
    shorter, of_shorter = fill(dict.fromkeys(keys, 6.0))
    assert all(of_shorter[key] > of_few[key] for key in keys)
    for kind in tables.KINDS:
        matrix, count = fill({(kind, *z): 6.0 for z in levels})
        assert np.array_equal(matrix, shorter) and count == of_shorter
    # the user's tolerance
    _, of_loose = fill({}, {"far_tol": 1e-4})
    assert all(of_loose[key] < 0.6 * of_few[key] for key in keys)
