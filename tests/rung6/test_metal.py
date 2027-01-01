"""Rung 6, WP-12a: the metal loss of the strips (AS-072, AS-019, AS-019a, AS-071, AS-071a, AS-071b).

Oracles and tolerances: WP-12a Sec. 6 and the register entries (D157): mpmath with 40 digits for the
closed forms (1e-13, 1e-12); Table 19 of NIST2001 typed a second time from the page image; the
cells at the edges of a mesh found by hand (which cell, which W and a: `==`; the values 1e-13);
the sweep, the calibration and the refinement against single solves with `cell_impedances` at each
frequency; the loss of a line against the resistance of a strip of finite thickness (10 %).

`own_ratio` (PCHIP written out) and `own_factor` (the integrals of the current) share no code with
`pymom.metal`. Lengths in the meshes are in mm, on the grid.

Every accuracy check prints "R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import cmath
import dataclasses
import functools
import json
import math
import warnings

import mpmath as mp
import numpy as np
import pytest
import test_deembed_procedure as P

from pymom import circuit, deembed, metal, mom, ports, refine, sweep, tl
from pymom.circuit import LineEnd
from pymom.metal import Metal, cell_impedances, edge_factor
from pymom.ports import FilamentPort

REL_CLOSED = 1.0e-13
"""Tolerance of the closed forms, relative.

Decision: D157
"""
REL_INTEGRAL = 1.0e-12
"""Tolerance against integrals of mpmath, relative.

Decision: D157
"""
TOL_BAND = 1.0e-3
"""Tolerance of `calibrate_band` against `calibrate`, relative to the largest of each entry.

Decision: D157
"""
TOL_LOSS = 0.10
"""Tolerance of the loss of a line: the accuracy wanted for the metal loss.

Decision: D157
"""
MM = 1.0e-3
GHZ = 1.0e9
COPPER = Metal(5.8e7, 18.0e-6)
"""Copper of 18 um with edges of 90 degrees."""
OMEGA = 2.0 * math.pi * 2.45 * GHZ

TABLE_U = """0.03 0.04 0.05 0.06 0.10 0.14 0.25 0.50 0.64 0.71 0.79
             0.87 0.94 1.0  1.07 1.12 1.15 1.22 1.32 1.50 1.63 1.73
             1.87 2.00 2.18 2.29 2.51 2.76 3.00 3.55 4.00 4.53 4.74
             5.0  6.0  7.0  8.0  9.0  9.49 10.49 12.25 13.0 14.0 16.0"""
TABLE_90 = """9.18 9.18 9.19 9.19 9.25 9.45 11.76 33.97 61.90 81.32 108.83
              138.42 169.39 200.50 235.98 258.21 270.22 299.73 324.12 329.88 312.74 293.30
              266.73 244.95 221.57 210.25 200.43 189.28 178.57 170.73 168.50 171.59 172.81
              174.33 185.89 193.43 195.96 196.58 196.94 198.36 203.04 205.58 209.24 217.25"""
TABLE_45 = """6.57 6.57 6.57 6.58 6.62 6.77 8.43 26.72 49.41 65.51 89.23
              115.75 144.36 173.95 209.06 232.17 245.19 279.65 314.30 342.89 339.00 326.77
              306.15 288.35 271.18 265.33 264.15 274.11 288.74 317.89 327.08 327.42 326.99
              327.01 336.93 357.86 383.06 410.96 426.04 461.40 543.07 587.90 659.63 862.14"""
"""Table 19 of NIST2001, p. 69, typed from the page image column by column: t/(2 delta), t/Delta of
the edge of 90 and of 45 degrees."""
ROWS = [float(v) for v in TABLE_U.split()]
RATIOS = {90: [float(v) for v in TABLE_90.split()], 45: [float(v) for v in TABLE_45.split()]}


def log(test, case, **extra):
    print("R6LOG " + json.dumps({"test": test, "case": case, **extra}, default=str))


def omega_at(one, u):
    """The angular frequency at which t/(2 delta) = u for the metal `one`."""
    return 8.0 * u * u / (tl.MU_0 * one.sigma * one.t**2)


def own_sheet(one, omega):
    """Z_s of AS-072 without the roughness, by mpmath: -j omega mu/(2 k_c) cot(k_c t/2)."""
    omega, sigma, t, mu = (mp.mpf(v) for v in (omega, one.sigma, one.t, tl.MU_0))
    k_c = mp.mpc(1, -1) / mp.sqrt(2 / (omega * mu * sigma))
    return -1j * omega * mu / (2 * k_c) * mp.cot(k_c * t / 2)


def own_ratio(edge, u):
    """t/Delta between two inner rows: the monotone cubic of Fritsch and Butland, as PCHIP has it,
    of ln(t/Delta) over ln(t/(2 delta)); no code of SciPy."""
    x, y = [math.log(v) for v in ROWS], [math.log(v) for v in RATIOS[edge]]

    def slope(k):
        before, after = x[k] - x[k - 1], x[k + 1] - x[k]
        low, high = (y[k] - y[k - 1]) / before, (y[k + 1] - y[k]) / after
        if low * high <= 0.0:
            return 0.0
        w_1, w_2 = 2.0 * after + before, after + 2.0 * before
        return (w_1 + w_2) / (w_1 / low + w_2 / high)

    k = max(n for n, v in enumerate(ROWS) if v <= u)
    h = x[k + 1] - x[k]
    s = (math.log(u) - x[k]) / h
    return math.exp(y[k] * (1 + 2 * s) * (1 - s) ** 2 + y[k + 1] * s * s * (3 - 2 * s)
                    + h * slope(k) * s * (1 - s) ** 2 + h * slope(k + 1) * s * s * (s - 1))


@functools.lru_cache(maxsize=None)
def own_factor(a, w, delta):
    """F(a, W) by its integrals, not cut at 1: the loss of the density 1/sqrt(x (W - x)) from Delta
    to a (to W - Delta for one cell), over that of the mean of the density in the cell."""
    with mp.workdps(40):
        a, w, delta = (mp.mpf(v) for v in (a, w, delta))
        end = w - delta if a == w else a

        def loss(x):
            return 1 / (x * (w - x))

        def current(x):
            return 1 / mp.sqrt(x * (w - x))

        cuts = [delta]
        while cuts[-1] * 10 < end / 2:
            cuts.append(cuts[-1] * 10)
        cuts.append(end / 2)
        # towards the other edge the same steps back
        back = [w - v for v in reversed(cuts) if end / 2 < w - v < end]
        lost = mp.quad(loss, [*cuts, *back, end])
        total = mp.quad(current, [0, a / 2, a])
        return float(a * lost / total**2)


# =========================================================================== the sheet


@pytest.mark.parametrize("roughness", [1.0, 1.7])
def test_AS_072_values(roughness):
    """Z_s from t/(2 delta) = 1e-3 to 1e3 against mpmath, twice its real part against the printed
    R_sm of (72), both times the roughness: 1e-13 of |Z_s|."""
    one = Metal(5.8e7, 18.0e-6, roughness=roughness)
    worst = worst_real = 0.0
    with mp.workdps(40):
        for k in range(61):
            omega = omega_at(one, 10.0 ** (-3.0 + 0.1 * k))
            got = metal.surface_impedance(one, omega)
            assert isinstance(got, complex)
            ref = roughness * own_sheet(one, omega)
            worst = max(worst, float(abs(got - ref) / abs(ref)))
            x = mp.mpc(1, -1) * mp.sqrt(mp.mpf(omega) * tl.MU_0 * one.sigma / 2) * one.t  # k_c t
            r_sm = roughness * omega * tl.MU_0 * one.t * mp.im((mp.cot(x) + mp.csc(x)) / x)
            worst_real = max(worst_real, float(abs(2.0 * got.real - r_sm) / abs(ref)))
    log("test_AS_072_values", roughness, worst=worst, worst_real=worst_real, tol=REL_CLOSED)
    assert worst <= REL_CLOSED and worst_real <= REL_CLOSED


@pytest.mark.parametrize("roughness", [1.0, 1.7])
def test_AS_072_limits(roughness):
    """The limits 1/(sigma t) and (1 + j)/(2 sigma delta), and finite values without a warning for
    metal of 1 nm to 1 m from 1 Hz on."""
    one = Metal(5.8e7, 18.0e-6, roughness=roughness)
    thin, thick = omega_at(one, 1.0e-8), omega_at(one, 1.0e3)
    ref = roughness / (one.sigma * one.t)
    assert abs(metal.surface_impedance(one, thin) - ref) <= REL_CLOSED * ref
    ref = roughness * (1 + 1j) / (2.0 * one.sigma * math.sqrt(2.0 / (thick * tl.MU_0 * one.sigma)))
    assert abs(metal.surface_impedance(one, thick) - ref) <= REL_CLOSED * abs(ref)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for t in (1.0e-9, 1.0e-6, 18.0e-6, 1.0e-3, 1.0):
            for f in (1.0, 1.0e3, 1.0e6, 1.0e9, 1.0e12):
                other, omega = Metal(5.8e7, t, roughness=roughness), 2.0 * math.pi * f
                z = metal.surface_impedance(other, omega)
                delta = metal.stopping_distance(other, omega)
                assert cmath.isfinite(z) and z.real > 0.0 and 0.0 < delta < math.inf
                assert 1.0 <= edge_factor(0.1 * MM, 1.0 * MM, delta) < 5.0


def test_AS_072_metal_checks():
    """`Metal`: compared by value, frozen, checked when it is made; a bad metal or frequency."""
    assert Metal(5.8e7, 18e-6) == Metal(58000000, 18e-6, 90.0, 1) == COPPER
    assert len({COPPER, Metal(5.8e7, 18e-6)}) == 1
    others = [Metal(5.7e7, 18e-6), Metal(5.8e7, 35e-6), Metal(5.8e7, 18e-6, 45),
              Metal(5.8e7, 18e-6, roughness=1.5)]
    assert all(other != COPPER for other in others)
    with pytest.raises(AttributeError):
        COPPER.t = 1.0
    for given, text in (((0.0, 1e-6), "^sigma must"), ((math.nan, 1e-6), "^sigma must"),
                        ((5.8e7, -1e-6), "^t must"), ((5.8e7, "18"), "^t must"),
                        ((5.8e7, math.inf), "^t must"), ((5.8e7, 1e-6, 60), "^edge must"),
                        ((5.8e7, 1e-6, True), "^edge must"), ((5.8e7, 1e-6, None), "^edge must"),
                        ((5.8e7, 1e-6, 90, 0.99), "^roughness must"),
                        ((5.8e7, 1e-6, 90, math.inf), "^roughness must"),
                        ((5.8e7, 1e-6, 90, True), "^roughness must")):
        with pytest.raises(ValueError, match=text):
            Metal(*given)
    for call in (metal.surface_impedance, metal.stopping_ratio, metal.stopping_distance,
                 lambda one, omega: metal.strip_attenuation(one, 1.6 * MM, 50.0, omega)):
        with pytest.raises(ValueError, match="^metal must be a pymom.metal.Metal"):
            call(0.01, OMEGA)
        for omega in (0.0, -1.0, math.nan, 1j):
            with pytest.raises(ValueError, match="^omega must"):
                call(COPPER, omega)


# =========================================================================== the stopping distance


def test_AS_019_table():
    """The 88 values of Table 19, each at the frequency of its row."""
    assert len(ROWS) == len(RATIOS[90]) == len(RATIOS[45]) == 44
    assert ROWS == sorted(set(ROWS))
    worst = 0.0
    for edge, values in RATIOS.items():
        one = Metal(5.8e7, 18.0e-6, edge)
        for u, ref in zip(ROWS, values):
            got = metal.stopping_ratio(one, omega_at(one, u))
            assert isinstance(got, float)
            worst = max(worst, abs(got - ref) / ref)
    log("test_AS_019_table", "88 values", worst=worst, tol=REL_CLOSED)
    assert worst <= REL_CLOSED


@pytest.mark.parametrize("edge", [90, 45])
def test_AS_019_between(edge):
    """Between two rows the value lies between theirs; it is PCHIP of the logarithms (D155), here
    written out, in every interval but the first and the last. The roughness has no effect."""
    one = Metal(5.8e7, 18.0e-6, edge)
    rough = Metal(5.8e7, 18.0e-6, edge, 1.7)
    worst = 0.0
    for k in range(43):
        low, high = sorted(RATIOS[edge][k:k + 2])
        for part in (0.1, 0.5, 0.8):
            u = ROWS[k] ** (1.0 - part) * ROWS[k + 1] ** part
            omega = omega_at(one, u)
            got = metal.stopping_ratio(one, omega)
            assert low * (1.0 - 1.0e-14) <= got <= high * (1.0 + 1.0e-14), (u, got)
            assert low == high or low < got < high
            assert metal.stopping_ratio(rough, omega) == got
            if 0 < k < 42:
                worst = max(worst, abs(got - own_ratio(edge, u)) / got)
    log("test_AS_019_between", edge, worst=worst, tol=REL_CLOSED)
    assert worst <= REL_CLOSED


@pytest.mark.parametrize("edge", [90, 45])
def test_AS_019_outside(edge):
    """Below 0.03 the first row, above 16 the last, exactly."""
    one = Metal(5.8e7, 18.0e-6, edge)
    first, last = {90: (9.18, 217.25), 45: (6.57, 862.14)}[edge]
    for u in (1.0e-6, 1.0e-3, 0.0299):
        assert metal.stopping_ratio(one, omega_at(one, u)) == first
    for u in (16.01, 100.0, 1.0e6):
        assert metal.stopping_ratio(one, omega_at(one, u)) == last


def test_AS_019a_rule():
    """Delta is the larger of t/T and 0.09 lambda, lambda = |Z_s|/(omega mu_0): 18 um copper at 2.45
    GHz (t/T, twice the other) and at 1 MHz (0.09 lambda, 5 times the other), and at 0.1 GHz. A sum
    of the two would be wrong everywhere. The roughness has no effect."""
    rough = Metal(5.8e7, 18.0e-6, roughness=1.7)
    for f, decides, least in ((2.45 * GHZ, "table", 2.0), (1.0e6, "lambda", 5.0),
                              (0.10 * GHZ, None, 1.0)):
        omega = 2.0 * math.pi * f
        u = COPPER.t * math.sqrt(omega * tl.MU_0 * COPPER.sigma / 2.0) / 2.0
        table = COPPER.t / own_ratio(90, u)
        with mp.workdps(40):
            spread = float(mp.mpf("0.09") * abs(own_sheet(COPPER, omega))
                           / (mp.mpf(omega) * mp.mpf(tl.MU_0)))
        assert max(table, spread) / min(table, spread) > least
        assert decides is None or (table > spread) == (decides == "table")
        ref = max(table, spread)
        got = metal.stopping_distance(COPPER, omega)
        assert abs(got - ref) <= REL_CLOSED * ref, (f, got, table, spread)
        assert metal.stopping_distance(rough, omega) == got
        log("test_AS_019a_rule", f, table=table, spread=spread, error=abs(got - ref) / ref)


# =========================================================================== (71) and the factor


@pytest.mark.parametrize("omega", [OMEGA, 2.0e6 * math.pi], ids=["2.45 GHz", "1 MHz"])
@pytest.mark.parametrize("one", [COPPER, Metal(5.8e7, 18e-6, 45, 1.7)], ids=["90", "45 rough"])
def test_AS_071_attenuation(one, omega):
    """(71) for a strip of 1.6 mm: R'/(2 Z_0), R' = Re Z_s times the integral of the squared current
    I/(pi sqrt(x (w - x))) from Delta to w - Delta; Delta = t/T of the table, as printed: also at 1
    MHz, where `stopping_distance` is larger."""
    assert (metal.stopping_distance(one, omega) > 2.0 * one.t / metal.stopping_ratio(one, omega)
            ) == (omega < OMEGA)
    w, z_0 = 1.6 * MM, 48.0
    with mp.workdps(40):
        u = one.t * math.sqrt(omega * tl.MU_0 * one.sigma / 2.0) / 2.0
        delta = mp.mpf(one.t) / mp.mpf(metal.stopping_ratio(one, omega))
        assert abs(float(delta) * own_ratio(one.edge, u) / one.t - 1.0) <= REL_CLOSED
        half = mp.mpf(w) / 2
        cuts = [delta, *(v * delta for v in (10, 100, 1000) if v * delta < half), half]
        squared = 2 * mp.quad(lambda x: 1 / (x * (w - x)), cuts) / mp.pi**2  # its two halves
        ref = float(one.roughness * mp.re(own_sheet(one, omega)) * squared / (2 * z_0))
    got = metal.strip_attenuation(one, w, z_0, omega)
    log("test_AS_071_attenuation", f"{one.edge}, {omega:.3g}", got=got, error=abs(got - ref) / ref, tol=REL_INTEGRAL)
    assert abs(got - ref) <= REL_INTEGRAL * ref
    for given, text in (((0.0, z_0), "^w must"), ((w, -50.0), "^z_0 must"),
                        ((w, 50.0 + 1j), "^z_0 must"), ((2.0e-8, z_0), "twice the stopping")):
        with pytest.raises(ValueError, match=text):
            metal.strip_attenuation(one, *given, omega)


def test_AS_071a_factor():
    """F(a, W) for a/W from 1e-3 to 0.999 against the integrals of the current; never below 1."""
    worst, cut = 0.0, 0
    for w in (0.2 * MM, 4.0 * MM):
        for delta in (1.0e-7, 3.0e-7, 2.0e-6):
            for part in (1e-3, 3e-3, 0.01, 0.03, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.97, 0.999):
                a = part * w
                if 2.0 * delta >= a:
                    continue
                ref = own_factor(a, w, delta)
                got = edge_factor(a, w, delta)
                assert isinstance(got, float)
                cut += ref < 1.0
                worst = max(worst, abs(got - max(ref, 1.0)) / got)
    log("test_AS_071a_factor", "a < W", worst=worst, cut=cut, tol=REL_INTEGRAL)
    assert worst <= REL_INTEGRAL and cut > 0


def test_AS_071a_one_cell():
    """F(W, W), one cell with both edges, against the integral from Delta to W - Delta; with it R'
    of the strip, Re Z_s F(W, W)/W, is that of (71)."""
    worst = 0.0
    for w in (0.05 * MM, 0.2 * MM, 1.6 * MM, 4.0 * MM):
        for delta in (1.0e-7, 2.0e-7):
            ref = own_factor(w, w, delta)
            assert ref > 1.0
            worst = max(worst, abs(edge_factor(w, w, delta) - ref) / ref)
    log("test_AS_071a_one_cell", "a = W", worst=worst, tol=REL_INTEGRAL)
    assert worst <= REL_INTEGRAL
    w, z_0 = 1.6 * MM, 50.0
    factor = edge_factor(w, w, metal.stopping_distance(COPPER, OMEGA))
    alpha = metal.surface_impedance(COPPER, OMEGA).real * factor / w / (2.0 * z_0)
    ref = metal.strip_attenuation(COPPER, w, z_0, OMEGA)
    assert abs(alpha - ref) <= REL_INTEGRAL * ref


def test_AS_071a_floor():
    """Exactly 1 where Delta >= a/2, Delta > W, and where the formula gives less than 1."""
    w = 1.0 * MM
    almost = (1.0 - 1.0e-9) * w
    assert own_factor(almost, w, 0.4 * w) > 1.0  # there only the rule 2 Delta >= a gives 1
    for a, delta in ((almost, 0.5 * almost), (almost, 0.7 * w), (w, 0.5 * w), (0.1 * w, 0.05 * w),
                     (0.1 * w, 0.09 * w), (0.5 * w, 1.0 * w), (0.5 * w, 3.0 * w), (w, 7.0 * w),
                     (w, 1.0e6 * w)):
        assert edge_factor(a, w, delta) == 1.0, (a, delta)
    for a, delta in ((0.5 * w, 0.01 * w), (w, 0.1 * w), (0.9 * w, 0.02 * w)):
        assert 2.0 * delta < a and own_factor(a, w, delta) < 1.0
        assert edge_factor(a, w, delta) == 1.0, (a, delta)
    thick = metal.stopping_distance(Metal(5.8e7, 1.0), OMEGA)
    assert thick > 4.0 * MM and edge_factor(1.0 * MM, 4.0 * MM, thick) == 1.0
    for given, text in (((0.0, w, 1e-7), "^a must"), ((w, math.nan, 1e-7), "^w must"),
                        ((w, w, 0.0), "^delta must"), ((1.1 * w, w, 1e-7), "wider than")):
        with pytest.raises(ValueError, match=text):
            edge_factor(*given)


# =========================================================================== the cells


def grid_cells(xs, ys, keep=None, z=0.0):
    """Cells of the grid with the column edges xs and row edges ys (mm) at level z (m), row by row;
    keep: a set of (row, column), None: all."""
    return [(xs[i] * MM, ys[j] * MM, xs[i + 1] * MM, ys[j + 1] * MM, z)
            for j in range(len(ys) - 1) for i in range(len(xs) - 1)
            if keep is None or (j, i) in keep]


def edges_of(cells_, w, *widths):
    """{cell: (a, W)} in mm for the cells of `cells_` with the widths a in the same order."""
    return dict(zip(cells_, ((a, w) for a in widths)))


L_CELLS = grid_cells([0, 1, 2, 4], [0, 0.5, 1.5, 2.5], {(0, 0), (0, 1), (0, 2), (1, 0), (1, 1),
                                                        (1, 2), (2, 0), (2, 1)})
"""   6 7        An arm along x, 1.5 mm wide, and an arm along y, 2 mm wide.
      3 4 5
      0 1 2  """
L_ALONG_X = {**edges_of((0, 6), 2.5, 0.5, 1.0), **edges_of((1, 7), 2.5, 0.5, 1.0),
             **edges_of((2, 5), 1.5, 0.5, 1.0)}
L_ALONG_Y = {**edges_of((0, 2), 4.0, 1.0, 2.0), **edges_of((3, 5), 4.0, 1.0, 2.0),
             **edges_of((6, 7), 2.0, 1.0, 1.0)}
T_CELLS = grid_cells([0, 1.5, 2.0, 2.6, 4], [0, 1, 1.8, 3], {(0, 0), (0, 1), (0, 2), (0, 3), (1, 1),
                                                             (1, 2), (2, 1), (2, 2)})
"""   6 7        A bar along x, one cell wide, and a stem along y, two cells wide.
      4 5
    0 1 2 3  """
PATCH = grid_cells([0, 0.4, 1.4, 1.7], [0, 0.2, 1.2, 1.5])
"""Nine cells, the four sides with cells of different width."""
STEP = grid_cells([0, 1, 2, 3, 4.5], [0, 0.4, 1.0, 1.5], {(0, 0), (0, 1), (1, 0), (1, 1), (1, 2),
                                                          (1, 3), (2, 0), (2, 1)})
"""   6 7        A strip of 1.5 mm along x that goes on 0.6 mm wide.
      2 3 4 5
      0 1  """
ROW = grid_cells([0, 1, 2.5, 3], [0, 0.6])
"""A strip one cell wide, three cells long."""
PAIR = grid_cells([0, 1, 2], [0, 0.3, 0.7]) + grid_cells([0, 1, 2], [0.8, 1.5])
"""Two strips on one level, 0.1 mm apart: cells 0 to 3 and 4, 5."""
MESHES = {
    "L": (L_CELLS, L_ALONG_X, L_ALONG_Y),
    "L, cells in reverse": (L_CELLS[::-1], {7 - k: v for k, v in L_ALONG_X.items()},
                            {7 - k: v for k, v in L_ALONG_Y.items()}),
    "T": (T_CELLS, {0: (1.0, 1.0), 3: (1.0, 1.0), **edges_of((1, 6), 3.0, 1.0, 1.2),
                    **edges_of((2, 7), 3.0, 1.0, 1.2)},
          {**edges_of((0, 3), 4.0, 1.5, 1.4), **edges_of((4, 5), 1.1, 0.5, 0.6),
           **edges_of((6, 7), 1.1, 0.5, 0.6)}),
    "patch": (PATCH, {**edges_of((0, 6), 1.5, 0.2, 0.3), **edges_of((1, 7), 1.5, 0.2, 0.3),
                      **edges_of((2, 8), 1.5, 0.2, 0.3)},
              {**edges_of((0, 2), 1.7, 0.4, 0.3), **edges_of((3, 5), 1.7, 0.4, 0.3),
               **edges_of((6, 8), 1.7, 0.4, 0.3)}),
    "step": (STEP, {**edges_of((0, 6), 1.5, 0.4, 0.5), **edges_of((1, 7), 1.5, 0.4, 0.5),
                    4: (0.6, 0.6), 5: (0.6, 0.6)},
             {**edges_of((0, 1), 2.0, 1.0, 1.0), **edges_of((2, 5), 4.5, 1.0, 1.5),
              **edges_of((6, 7), 2.0, 1.0, 1.0)}),
    "one cell wide": (ROW, {k: (0.6, 0.6) for k in range(3)}, edges_of((0, 2), 3.0, 1.0, 0.5)),
    "two strips": (PAIR, {**edges_of((0, 2), 0.7, 0.3, 0.4), **edges_of((1, 3), 0.7, 0.3, 0.4),
                          4: (0.7, 0.7), 5: (0.7, 0.7)},
                   {**edges_of((0, 1), 2.0, 1.0, 1.0), **edges_of((2, 3), 2.0, 1.0, 1.0),
                    **edges_of((4, 5), 2.0, 1.0, 1.0)}),
}
"""name -> (cells, for the current along x {cell: (a, W)}, for the current along y), all found by
hand; every cell not named has the factor 1."""


def expected_row(count, places, one):
    """The factors of one row and its values for the metal `one` in every cell."""
    delta = metal.stopping_distance(one, OMEGA)
    factors = [1.0] * count
    for cell, (a, w) in places.items():
        factors[cell] = max(own_factor(a * MM, w * MM, delta), 1.0)
        assert factors[cell] > 1.0
    return [factor * metal.surface_impedance(one, OMEGA) for factor in factors]


@pytest.mark.parametrize("name", MESHES)
def test_AS_071b_cells(name):
    """Which cells have a factor, per direction, and with which a and W (by hand): the first and the
    last cell of a run across the current, W the length of the run at that place; all other cells
    exactly Z_s."""
    cells, along_x, along_y = MESHES[name]
    mesh = mom.Mesh(cells)
    result = cell_impedances(mesh, COPPER, OMEGA)
    assert result.values.shape == (2, len(cells)) and result.values.dtype == complex
    assert result.reported == ()
    z = metal.surface_impedance(COPPER, OMEGA)
    worst = 0.0
    for row, places in zip(result.values.tolist(), (along_x, along_y)):
        assert {k for k, value in enumerate(row) if value != z} == set(places)
        for got, ref in zip(row, expected_row(len(cells), places, COPPER)):
            worst = max(worst, abs(got - ref) / abs(ref))
    log("test_AS_071b_cells", name, worst=worst, tol=REL_CLOSED)
    assert worst <= REL_CLOSED


def test_AS_071b_cells_levels():
    """Two levels, one strip above the other: a run stays on its level, and with a dict each level
    has its own metal, whatever the order of cells and keys; the keys count on the grid of the mesh;
    a level that the mesh does not have is allowed. One `Metal` is that of all levels."""
    low, high = 0.4 * MM, 0.8 * MM
    upper = grid_cells([0, 1, 2], [0, 0.5, 1.2], z=high)
    lower = grid_cells([0, 1, 2], [0, 0.5], z=low)
    mesh = mom.Mesh([upper[0], lower[0], *upper[1:], lower[1]])  # upper: 0 2 3 4, lower: 1 5
    other = Metal(4.1e7, 35.0e-6, 45, 1.3)
    along_x = ({**edges_of((0, 3), 1.2, 0.5, 0.7), **edges_of((2, 4), 1.2, 0.5, 0.7)},
               {1: (0.5, 0.5), 5: (0.5, 0.5)})
    along_y = ({**edges_of((0, 2), 2.0, 1.0, 1.0), **edges_of((3, 4), 2.0, 1.0, 1.0)},
               edges_of((1, 5), 2.0, 1.0, 1.0))
    for upper_metal, lower_metal, z_s in (
            (COPPER, other, {high: COPPER, low: other}),
            (other, COPPER, {7.0: COPPER, low + 4.0e-13: COPPER, high - 4.0e-13: other}),
            (other, other, other)):
        result = cell_impedances(mesh, z_s, OMEGA)
        for row, places in zip(result.values, (along_x, along_y)):
            of_upper, of_lower = (expected_row(6, one, material) for one, material in
                                  zip(places, (upper_metal, lower_metal)))
            for k in range(6):
                ref = (of_lower if k in (1, 5) else of_upper)[k]
                assert abs(row[k] - ref) <= REL_CLOSED * abs(ref), (k, row[k], ref)


def test_AS_071b_cells_levels_inner():
    """Two levels of different metal with inner cells: exactly Z_s of their own level, for both
    directions of the current, whichever level is the lower one."""
    low, high = 0.4 * MM, 0.8 * MM
    grid = [0, 1, 2, 3]
    mesh = mom.Mesh(grid_cells(grid, grid, z=low) + grid_cells(grid, grid, z=high))
    other = Metal(4.1e7, 35.0e-6, 45, 1.3)
    for of_low, of_high in ((COPPER, other), (other, COPPER)):
        values = cell_impedances(mesh, {low: of_low, high: of_high}, OMEGA).values
        for first, one in ((0, of_low), (9, of_high)):
            z = metal.surface_impedance(one, OMEGA)
            for row, inner in ((0, (3, 4, 5)), (1, (1, 4, 7))):  # the middle row, the middle column
                assert {k for k in range(9) if values[row, first + k] == z} == set(inner)


def test_AS_071b_reports():
    """The two reports by hand, each once for a level, with no frequency in the text: metal above
    the last row of Table 19 (35 um copper above 3.65 GHz), a cell at an edge narrower than the
    metal is thick; neither."""
    z = 0.8 * MM
    thick = Metal(5.8e7, 35.0e-6)
    mesh = mom.Mesh(grid_cells([0, 1, 2, 3], [0, 0.5, 1.2], z=z))
    assert cell_impedances(mesh, thick, 2.0 * math.pi * 3.6 * GHZ).reported == ()
    above = ("level z = 0.0008 m: the metal, t = 3.5e-05 m, is thicker than Table 19 of NIST2001 "
             "goes (t/(2 delta) = 16.0): the stopping distance is taken from its last row")
    for f in (3.7 * GHZ, 9.0 * GHZ):
        assert cell_impedances(mesh, thick, 2.0 * math.pi * f).reported == (above,)

    def text(level, t):
        return (f"level z = {level} m: a cell at an edge is narrower than the metal is thick, t = "
                f"{t} m")

    # the rows of 0.03 and 0.02 mm lie at the edges, the inner row of 0.01 mm does not count
    narrow = mom.Mesh(grid_cells([0, 1, 2, 3], [0, 0.03, 0.04, 0.5, 0.52], z=z))
    assert cell_impedances(narrow, Metal(5.8e7, 18.0e-6), OMEGA).reported == ()
    assert cell_impedances(narrow, Metal(5.8e7, 25.0e-6), OMEGA).reported == (text(z, 2.5e-05),)
    turned = mom.Mesh([(c[1], c[0], c[3], c[2], z) for c in narrow.cells])
    assert cell_impedances(turned, Metal(5.8e7, 25.0e-6), OMEGA).reported == (text(z, 2.5e-05),)
    assert (cell_impedances(narrow, thick, 2.0 * math.pi * 9.0 * GHZ).reported
            == (above, text(z, 3.5e-05)))
    # each level by itself
    both = mom.Mesh(list(narrow.cells) + grid_cells([0, 1], [0, 1], z=0.4 * MM))
    result = cell_impedances(both, {z: COPPER, 0.4 * MM: thick}, 2.0 * math.pi * 9.0 * GHZ)
    assert result.reported == (above.replace("0.0008", "0.0004"),)


def test_AS_071b_cells_refused():
    """`cell_impedances`: no metal data, a bad dict, a level of the mesh without metal."""
    mesh = mom.Mesh(grid_cells([0, 1], [0, 1], z=0.4 * MM) + grid_cells([0, 1], [0, 1], z=0.8 * MM))
    for z_s, text in ((0.01, "Metal or a dict"), ([0.01, 0.01], "Metal or a dict"),
                      (None, "Metal or a dict"), ({}, "empty dict"),
                      ({0.4 * MM: COPPER}, "no metal for the level z = 0.0008 m"),
                      ({0.4 * MM: COPPER, 0.8 * MM: 0.01}, "for the level z = 0.0008 m"),
                      ({0.4 * MM: COPPER, "0.8": COPPER}, "a level in z_s must"),
                      ({0.4 * MM: COPPER, math.nan: COPPER}, "a level in z_s must"),
                      ({0.4 * MM: COPPER, 0.8 * MM: COPPER, 0.8 * MM + 1e-13: COPPER}, "two keys")):
        with pytest.raises(ValueError, match=text):
            cell_impedances(mesh, z_s, OMEGA)
    with pytest.raises(ValueError, match="^mesh must"):
        cell_impedances(mesh.cells, COPPER, OMEGA)
    with pytest.raises(ValueError, match="^omega must"):
        cell_impedances(mesh, COPPER, 0.0)


# =========================================================================== the sweep


H_SUB = 0.8 * MM
AIR = tl.Layer(1.0, 1.0, 1.0, 1.0)
BOARD = tl.Stack([tl.Layer(3.55, 3.55, 1.0, 1.0), AIR], [H_SUB], "pec", "halfspace", z_bottom=0.0)
"""0.8 mm of eps_r 3.55 without loss on a ground plane."""
RESISTIVE = Metal(1.0e5, 100.0e-6)
"""A bad conductor, thicker than its skin depth (71 um at 0.5 GHz, 29 um at 3 GHz): its loss is easy
to see in S and changes with the frequency."""
BAND = (0.5 * GHZ, 3.0 * GHZ)


def two_port(across=2, along=4, width=0.25, length=4.0):
    """A strip along x at `H_SUB` with a port in the middle of its first and of its last column of
    cells. Lengths in mm. Returns the mesh and the ports."""
    mesh = mom.Mesh(grid_cells([length * k / along for k in range(along + 1)],
                               [width * k / across for k in range(across + 1)], z=H_SUB))
    end = length / (2 * along)
    return mesh, [FilamentPort(x * MM, width / 2 * MM, H_SUB, 0.0, s=0.2 * MM)
                  for x in (end, length - end)]


def test_AS_071b_sweep():
    """A `Metal` in `frequency_sweep`, 0.5 to 3 GHz: "all" against single solves with
    `cell_impedances` at each frequency (1e-12); "smart", with a dict, against "all" (the tolerance
    of the sweep). With Z_s of the first or the last frequency everywhere S is more than 5
    tolerances away."""
    mesh, port_list = two_port()
    freqs = [BAND[0] + (BAND[1] - BAND[0]) * k / 20 for k in range(21)]
    some = freqs[::5]
    every = sweep.frequency_sweep(mesh, port_list, BOARD, some, method="all", z_s=RESISTIVE)
    of_metal = [cell_impedances(mesh, RESISTIVE, 2.0 * math.pi * f).values for f in some]
    worst, wrong = 0.0, []
    for k in (0, 2, 4):
        omega = 2.0 * math.pi * some[k]
        kernels = mom.mesh_kernels(mesh, BOARD, omega)
        tables = ports.port_kernels(mesh, port_list, kernels, BOARD, omega)
        for n in {0, k, 4}:
            matrix = mom.z_matrix(mesh, kernels, BOARD, omega, z_s=of_metal[n])
            z = ports.port_impedance(mesh, port_list, matrix, kernels, tables, BOARD, omega).z
            if n == k:
                worst = max(worst, float(np.max(np.abs(every.z[k] - z)) / np.max(np.abs(z))))
            else:
                wrong.append(float(np.max(np.abs(ports.s_matrix(z, 50.0) - every.s[k]))))
    assert worst <= REL_INTEGRAL
    smart = sweep.frequency_sweep(mesh, port_list, BOARD, freqs,
                                  z_s={H_SUB: RESISTIVE, 0.0: COPPER})
    assert smart.method_used == "smart"
    error = float(np.max(np.abs(smart.s[::5] - every.s)))
    log("test_AS_071b_sweep", "0.5 to 3 GHz", worst=worst, wrong=wrong, fills=len(smart.fills),
        error=error, error_sweep=smart.error_sweep, tol=sweep.SWEEP_TOL)
    assert error <= sweep.SWEEP_TOL
    assert min(wrong) > 5.0 * sweep.SWEEP_TOL


def test_AS_071b_sweep_reports():
    """The reports of `cell_impedances` reach the result of a sweep that ran by "smart", each once;
    none with metal that brings none."""
    mesh, port_list = two_port()
    freqs = [BAND[0] + (BAND[1] - BAND[0]) * k / 20 for k in range(21)]
    texts = report_texts(H_SUB, THICK.t)
    for one, times in ((THICK, 1), (RESISTIVE, 0)):
        result = sweep.frequency_sweep(mesh, port_list, BOARD, freqs, z_s=one)
        assert result.method_used == "smart"
        found = [text for text in result.reported if text.startswith("level z = ")]
        assert sorted(found) == sorted(texts * times), result.reported


# =========================================================================== the calibration


F_MAX = BAND[1]


def drawn_line(width, across, cell_length, stack=BOARD):
    """The feed line of a strip of `width` (mm) drawn on `stack`, `across` cells wide as
    `mesh_circuit` cuts them (equal ones, the metal edges shifted outwards), with cells of
    `cell_length` (mm) along it and the default length."""
    z = stack.heights[1]
    corners = [(x * MM, y * MM) for x, y in ((0, 0), (6, 0), (6, width), (0, width))]
    meshed = circuit.mesh_circuit([(corners, z)], [LineEnd(0.0, width / 2 * MM, z, 0.0)], stack,
                                  F_MAX, width / across * MM, 0)
    (feed,) = meshed.feeds
    assert feed.cells_across == across and feed.across[-1] > width / 2 * MM
    return dataclasses.replace(feed, cell_length=cell_length * MM, length_cells=None)


def worst_box(box, ref):
    """The largest deviation of an entry of the error box, relative."""
    return max(abs(getattr(box, name) - getattr(ref, name)) / abs(getattr(ref, name))
               for name in "abcd")


def test_AS_071b_calibrate():
    """`calibrate` with a `Metal` at 0.5 and 3 GHz against the public functions with
    `cell_impedances` of each mesh at each frequency: Z' of the standard, the box, both check lines,
    and the box of the scale check with Z_s at its own frequency (1e-12). With Z_s of the other
    frequency the box is more than 1e-3 away."""
    feed = drawn_line(0.5, 2, 0.8)
    cal = deembed.calibrate(feed, BOARD, BAND, z_s=RESISTIVE)
    kind = deembed.feed_kind(feed, BOARD, F_MAX)
    standard = deembed.standard_mesh(kind)
    lines = [deembed.check_line_mesh(kind, k) for k in (1, 2)]

    @functools.lru_cache
    def tables_at(f, scale):
        """The tables on check line 2, in the scale check on the standard."""
        on, omega = standard if scale else lines[1], 2.0 * math.pi * f
        kernels = mom.mesh_kernels(on.mesh, BOARD, omega)
        return kernels, ports.port_kernels(on.mesh, on.ports, kernels, BOARD, omega)

    def solve(geometry, f, f_metal, scale=False):
        omega = 2.0 * math.pi * f
        kernels, tables = tables_at(f, scale)
        z_s = cell_impedances(geometry.mesh, RESISTIVE, 2.0 * math.pi * f_metal).values
        matrix = mom.z_matrix(geometry.mesh, kernels, BOARD, omega, z_s=z_s)
        return ports.port_impedance(geometry.mesh, geometry.ports, matrix, kernels, tables, BOARD,
                                    omega)

    def box_of(solved):
        return deembed.error_box(solved.z, deembed.cut_current(solved.x, standard.cut))

    worst = worst_box(cal.scale_box, box_of(solve(standard, cal.f_s, cal.f_s, True)))
    wrong = [worst_box(cal.scale_box, box_of(solve(standard, cal.f_s, BAND[1], True)))]
    for point, other in zip(cal.points, BAND[::-1]):
        solved = solve(standard, point.freq, point.freq)
        worst = max(worst, P.mrel(point.z_std, solved.z), worst_box(point.box, box_of(solved)))
        for line, check in zip(lines, (point.check_1, point.check_2)):
            z = deembed.deembed_z(solve(line, point.freq, point.freq).z, [box_of(solved)] * 2).z_d
            worst = max(worst, P.mrel(check.z_d, z))
        wrong.append(worst_box(point.box, box_of(solve(standard, point.freq, other))))
    log("test_AS_071b_calibrate", "0.5, 3 GHz", worst=worst, wrong=wrong, tol=REL_INTEGRAL)
    assert worst <= REL_INTEGRAL
    assert min(wrong) > 1.0e-3


def test_AS_071b_calibrate_band():
    """`calibrate_band` with the metal by level, 1 to 3 GHz, 10 output frequencies: between its
    nodes the box is that of `calibrate` there (1e-3)."""
    feed = drawn_line(0.5, 2, 0.8)
    freqs = [(1.0 + 2.0 * k / 9.0) * GHZ for k in range(10)]
    by_level = {0.0: COPPER, H_SUB: RESISTIVE}
    coarse = {"tau_tab": 1.0e-3}
    band = deembed.calibrate_band(feed, BOARD, freqs, z_s=by_level, table_options=coarse)
    assert not band.direct and band.points.settings["z_s"] == by_level
    single = deembed.calibrate(feed, BOARD, freqs[1:9:4], f_max=freqs[-1], z_s=RESISTIVE,
                               scale_check=False, table_options=coarse)
    nodes = {point.freq for point in band.points.points}
    worst = 0.0
    for point in single.points:
        assert point.freq not in nodes
        worst = max(worst, worst_box(band.box(point.freq), point.box))
    log("test_AS_071b_calibrate_band", "1 to 3 GHz", worst=worst, change=band.change, tol=TOL_BAND)
    assert worst <= TOL_BAND


@pytest.mark.parametrize("width, across, r_strip", [(1.6, 2, 7.45), (1.6, 4, 7.45), (0.4, 2, 26.0),
                                                    (0.4, 4, 26.0)])
def test_AS_071b_strip_loss(width, across, r_strip):
    """The attenuation of check line 2, 18 um copper at 2.45 GHz, on 0.762 mm of a dielectric
    without loss, 2 and 4 cells across: 2 Re Z_c alpha against R' (Ohm/m) of a strip of finite
    thickness (WP-12a Sec. 6: [R], independent of Delta and of Z_s), 10 %. The strip as pymom meshes
    one of this drawn width: the cells across it from `mesh_circuit`."""
    board = tl.Stack([tl.Layer(3.55, 3.55, 1.0, 1.0), AIR], [0.762 * MM], "pec", "halfspace",
                     z_bottom=0.0)
    f = 2.45 * GHZ
    feed = drawn_line(width, across, 0.8, board)
    cal = deembed.calibrate(feed, board, [f], z_s=COPPER, scale_check=False)
    line = cal.points[0].line_2
    r_line = 2.0 * line.z_c.real * line.gamma.real
    log("test_AS_071b_strip_loss", f"{width} mm, {across} cells", alpha=line.gamma.real,
        z_c=line.z_c.real, r_line=r_line, r_strip=r_strip, error=r_line / r_strip - 1.0,
        tol=TOL_LOSS)
    assert abs(r_line / r_strip - 1.0) <= TOL_LOSS


def test_AS_071b_passive():
    """A line on a dielectric without loss at 2.45 GHz: |S11|^2 + |S21|^2 is below 1 and falls with
    the conductivity."""
    mesh, port_list = two_port()
    kernels = mom.mesh_kernels(mesh, BOARD, OMEGA)
    tables = ports.port_kernels(mesh, port_list, kernels, BOARD, OMEGA)
    powers = []
    for sigma in (5.8e7, 5.8e6, 5.8e5, 5.8e4):
        z_s = cell_impedances(mesh, Metal(sigma, 18.0e-6), OMEGA).values
        matrix = mom.z_matrix(mesh, kernels, BOARD, OMEGA, z_s=z_s)
        z = ports.port_impedance(mesh, port_list, matrix, kernels, tables, BOARD, OMEGA).z
        s = ports.s_matrix(z, 50.0)
        powers.append(float(abs(s[0, 0]) ** 2 + abs(s[1, 0]) ** 2))
    log("test_AS_071b_passive", "power", powers=powers)
    assert 1.0 > powers[0] > powers[1] > powers[2] > powers[3] > 0.0


# =========================================================================== feed lines, refinement


def test_AS_071b_feed():
    """The cells of a feed line have the same Z_s in the circuit as in the standard and the check
    lines, for the current along the line (row 0 for a line along x, row 1 for one along y; the
    calibration's lines lie along x). An L with a line end on each arm, of different width, the
    cells of the mesher with edge step 2."""
    corners = [(x * MM, y * MM) for x, y in ((0, 0), (7, 0), (7, 6), (5.4, 6), (5.4, 0.9),
                                             (0, 0.9))]
    line_ends = [LineEnd(0.0, 0.45 * MM, H_SUB, 0.0), LineEnd(6.2 * MM, 6.0 * MM, H_SUB, 0.0)]
    meshed = circuit.mesh_circuit([(corners, H_SUB)], line_ends, BOARD, F_MAX, 0.8 * MM, 2)
    of_circuit = cell_impedances(meshed.mesh, COPPER, OMEGA).values
    index = {cell: k for k, cell in enumerate(meshed.mesh.cells)}
    worst = 0.0
    assert [feed.direction for feed in meshed.feeds] == ["+x", "-y"]
    for row, feed in enumerate(meshed.feeds):
        kind = deembed.feed_kind(feed, BOARD, F_MAX)
        n, m = kind.length_cells, kind.cells_across
        assert m >= 4
        line = [index[cell] for cell in
                deembed.feed_line_cells(feed, n, grid=meshed.mesh.grid).cells]
        for geometry in (deembed.standard_mesh(kind), deembed.check_line_mesh(kind, 1)):
            of_line = cell_impedances(geometry.mesh, COPPER, OMEGA).values[0]
            got = of_circuit[row, line].reshape(n, m)
            ref = of_line[:n * m].reshape(n, m)
            worst = max(worst, float(np.max(np.abs(got - ref) / np.abs(ref))))
            assert len(set(ref[0].tolist())) > 1  # the edges have their factor
    log("test_AS_071b_feed", "L", worst=worst, tol=REL_CLOSED)
    assert worst <= REL_CLOSED


THICK = Metal(1.0e5, 3.0e-3)
"""Metal that brings both reports on every mesh of a strip of 1.6 mm from 1 GHz on."""


def report_texts(z, t):
    """The two reports of `cell_impedances` for the level z and the thickness t."""
    return [f"level z = {z!r} m: the metal, t = {t!r} m, is thicker than Table 19 of NIST2001 goes "
            "(t/(2 delta) = 16.0): the stopping distance is taken from its last row",
            f"level z = {z!r} m: a cell at an edge is narrower than the metal is thick, t = {t!r} "
            "m"]


def test_AS_071b_refine():
    """One step of `refine_circuit` with a `Metal` on an open stub: sweep, calibration and
    de-embedding equal the separate calls on the same mesh bit for bit. The reports of
    `cell_impedances` reach the results of all five functions, each text once."""
    corners = [(x * MM, y * MM) for x, y in ((0, 0), (4, 0), (4, 1.6), (0, 1.6))]
    end = LineEnd(0.0, 0.8 * MM, H_SUB, 0.0)
    freqs, outlines = (1.0 * GHZ, 5.0 * GHZ), [(corners, H_SUB)]
    options = {"table_options": {"tau_tab": 1.0e-4}, "z_s": THICK}
    way = {"engine": "python"}  # two fills by the C++ can differ in the last digit
    result = refine.refine_circuit(outlines, (end,), BOARD, freqs, h=1.6 * MM, max_unknowns=60,
                                   **way, **options)
    (one,) = result.steps
    assert result.stopped == "unknowns" and result.settings["z_s"] == THICK
    meshed = circuit.mesh_circuit(outlines, (end,), BOARD, freqs[-1], 1.6 * MM, 1)
    swept = sweep.frequency_sweep(meshed.mesh, meshed.ports, BOARD, freqs, **way, **options)
    band = deembed.calibrate_band(meshed.feeds[0], BOARD, freqs, f_max=freqs[-1], **way, **options)
    planes = deembed.deembed(swept.z, freqs, meshed.mesh, meshed.ports, meshed.feeds, [band], BOARD,
                             f_max=freqs[-1], **options)
    assert one.circuit.mesh.cells == meshed.mesh.cells
    assert np.array_equal(one.sweep.z, swept.z) and np.array_equal(one.s, planes.s_d)
    assert np.array_equal(one.deembedding.z_d, planes.z_d) and np.array_equal(result.s, planes.s_d)
    lossless = sweep.frequency_sweep(meshed.mesh, meshed.ports, BOARD, freqs[:1],
                                     table_options=options["table_options"])
    assert np.max(np.abs(lossless.s[0] - swept.s[0])) > 1.0e-3
    texts = report_texts(H_SUB, THICK.t)
    of_lines = [prefix + text for prefix in ("standard: ", "check line 1: ", "check line 2: ")
                for text in texts]
    for reported, expected in (
            (swept.reported, texts), (planes.reported, texts),
            *((point.reported, of_lines) for point in band.points.points),
            (band.points.scale_reported, ["scale check: " + texts[1]]),  # f_s is below 1 GHz
            (result.reported, ["step 1: " + text for text in (*texts, *of_lines)])):
        assert [reported.count(text) for text in expected] == [1] * len(expected), reported


# =========================================================================== refusals, settings


def test_AS_071b_refused(monkeypatch):
    """The five functions refuse bad metal data at their entry, before any table is built, with the
    cause named: a level without metal, an empty dict, a number in a dict, a list of two lists."""
    def no_table(*args, **kwargs):
        raise AssertionError("a table is built")

    monkeypatch.setattr(mom, "mesh_kernels", no_table)
    monkeypatch.setattr(ports, "port_kernels", no_table)
    mesh, port_list = two_port()
    feed = drawn_line(1.6, 1, 1.6)
    corners = [(x * MM, y * MM) for x, y in ((0, 0), (4, 0), (4, 1.6), (0, 1.6))]
    end = LineEnd(0.0, 0.8 * MM, H_SUB, 0.0)
    freqs = (1.0 * GHZ, 2.0 * GHZ)
    calls = {
        "sweep": lambda z_s: sweep.frequency_sweep(mesh, port_list, BOARD, freqs, z_s=z_s),
        "calibrate": lambda z_s: deembed.calibrate(feed, BOARD, freqs, z_s=z_s),
        "calibrate_band": lambda z_s: deembed.calibrate_band(feed, BOARD, freqs, z_s=z_s),
        "deembed": lambda z_s: deembed.deembed(np.ones((2, 2, 2)), freqs, mesh, port_list,
                                               [None, None], [], BOARD, z_s=z_s),
        "refine": lambda z_s: refine.refine_circuit([(corners, H_SUB)], (end,), BOARD, freqs,
                                                    h=1.6 * MM, z_s=z_s)}
    rows = [[0.01] * len(mesh.cells)] * 2
    for name, call in calls.items():
        for z_s, text in (
                ({}, "empty dict"),
                ({0.4 * MM: COPPER}, "no metal for the level z = 0.0008 m"),
                ({H_SUB: 0.01}, "z_s must hold a pymom.metal.Metal .* z = 0.0008 m"),
                ({H_SUB: COPPER, 0.0: None}, "z_s must hold a pymom.metal.Metal .* z = 0.0 m"),
                ({"top": COPPER}, "a level in z_s must"),
                (rows, "^z_s"), ("copper", "^z_s must"), (-0.01, "^z_s must"),
                (complex(0.0, math.inf), "^z_s must")):
            with pytest.raises(ValueError, match=text):
                call(z_s)
        if name not in ("deembed", "refine"):  # these two build no table for a good one either
            with pytest.raises(AssertionError, match="a table is built"):
                call({H_SUB: COPPER, 0.4 * MM: COPPER})


def test_AS_071b_refused_level_without_port(monkeypatch):
    """`refine_circuit` compares a dict with the levels of all outlines: metal missing for the level
    that carries no port is refused before any table is built; with it the calculation starts."""
    def no_table(*args, **kwargs):
        raise AssertionError("a table is built")

    monkeypatch.setattr(mom, "mesh_kernels", no_table)
    monkeypatch.setattr(ports, "port_kernels", no_table)
    low = 0.4 * MM
    stack = tl.Stack([BOARD.layers[0], BOARD.layers[0], AIR], [low, H_SUB], "pec", "halfspace",
                     z_bottom=0.0)
    corners = [(x * MM, y * MM) for x, y in ((0, 0), (4, 0), (4, 1.6), (0, 1.6))]
    end = LineEnd(0.0, 0.8 * MM, H_SUB, 0.0)

    def call(z_s):
        refine.refine_circuit([(corners, H_SUB), (corners, low)], (end,), stack,
                              (1.0 * GHZ, 2.0 * GHZ), h=1.6 * MM, z_s=z_s)

    with pytest.raises(ValueError, match="no metal for the level z = 0.0004 m"):
        call({H_SUB: COPPER})
    with pytest.raises(AssertionError, match="a table is built"):
        call({H_SUB: COPPER, low: COPPER})


def test_AS_071b_deembed_reports():
    """`deembed` takes the reports of the metal at the highest frequency: metal that passes the last
    row of Table 19 between the lowest and the highest one is reported."""
    z_m, _, _, boxes = P.common_case()
    t, middle = 35.0e-6, math.sqrt(P.FREQS_F[0] * P.FREQS_F[-1])
    one = Metal(8.0 * 16.0**2 / (tl.MU_0 * 2.0 * math.pi * middle * t**2), t)
    kinds = [P.kind_f(feed) for feed in (P.FEED_1, P.FEED_2)]
    cals = [P.calibration(kind, list(zip(P.FREQS_F, boxes[kind])),
                          settings={"k_l": P.K_L_F, "z_s": one}) for kind in kinds]
    mesh = mom.Mesh(grid_cells([0, 1], [0, 1], z=H_SUB))
    above = "is thicker than Table 19 of NIST2001"
    assert [any(above in text for text in
                cell_impedances(mesh, one, 2.0 * math.pi * f).reported)
            for f in (P.FREQS_F[0], P.FREQS_F[-1])] == [False, True]
    result = P.run_common(z_m, cals, z_s=one)
    assert len([text for text in result.reported if above in text]) == 1


def test_AS_071b_refused_calibration():
    """`deembed` compares the metal of the port's level by value: another metal, a number against a
    metal, or none against one is refused, naming the port; an equal one passes, given alone or in a
    dict, whatever the other levels are made of. The circuit has a strip on a second level."""
    z_m, _, _, boxes = P.common_case()
    kinds = [P.kind_f(feed) for feed in (P.FEED_1, P.FEED_2)]
    above = P.Z_P + 0.25
    cells = P.common_cells() + ((1.5, 1.5, 1.75, 2.5, above),)
    same, other = Metal(5.8e7, 18.0e-6), Metal(5.8e7, 18.0e-6, roughness=1.2)

    def run(z_s, *of_calibrations):
        cals = [P.calibration(kind, list(zip(P.FREQS_F, boxes[kind])),
                              settings={"k_l": P.K_L_F, **({} if one is None else {"z_s": one})})
                for kind, one in zip(kinds, of_calibrations)]
        return P.run_common(z_m, cals, cells=cells, z_s=z_s)

    by_level = {P.Z_P: COPPER, above: other}
    for z_s, of_calibrations in (
            (COPPER, (same, same)), (by_level, (same, same)),
            (by_level, ({P.Z_P: same}, {P.Z_P: same, above: COPPER, 9.0: other})),
            (COPPER, ({P.Z_P: same, above: other}, same)), (0, (None, None)), (0.01, (0.01, 0.01))):
        result = run(z_s, *of_calibrations)
        assert result.settings == {"k_l": P.K_L_F, **({"z_s": z_s} if z_s != 0 else {})}
    for z_s, port, of_calibrations in (
            (COPPER, 0, (other, same)), (COPPER, 1, (same, other)),
            (by_level, 0, ({P.Z_P: other, above: same}, same)), (other, 0, (same, same)),
            (COPPER, 0, (None, same)), (COPPER, 1, (same, 0.01)), (0.01, 0, (same, same)),
            (0, 0, (same, same)), (dataclasses.replace(COPPER, t=35.0e-6), 0, (same, same)),
            (dataclasses.replace(COPPER, edge=45), 0, (same, same))):
        with pytest.raises(ValueError, match=f"^port {port}: a calibration .* other solver "
                                             "settings .*z_s"):
            run(z_s, *of_calibrations)
    with pytest.raises(ValueError, match="no metal for the level z = "):
        run({P.Z_P: COPPER}, same, same)


def test_AS_071b_settings(monkeypatch):
    """`settings["z_s"]` of the results holds the number, the `Metal` or the dict as given, and is
    absent for 0; the tables are built once for all runs of a mesh."""
    built = {}

    def once(function):
        def call(*args, **kwargs):
            key = function.__name__, args[0], next(a for a in args[::-1] if isinstance(a, float))
            if key not in built:
                built[key] = function(*args, **kwargs)
            return built[key]
        return call

    monkeypatch.setattr(mom, "mesh_kernels", once(mom.mesh_kernels))
    monkeypatch.setattr(ports, "port_kernels", once(ports.port_kernels))
    feed = drawn_line(1.6, 1, 1.6)
    n = deembed.feed_length(feed, BOARD, F_MAX)
    line = mom.Mesh(deembed.feed_line_cells(feed, n).cells)
    f = (2.45 * GHZ,)
    by_level = {H_SUB: COPPER, 0.0: THICK}
    for z_s in (0, 0.0, 0.01, 0.02 + 0.01j, COPPER, by_level):
        expected = {} if isinstance(z_s, (int, float)) and z_s == 0 else {"z_s": z_s}
        for method in ("all", "smart"):  # one frequency: "smart" runs by "all"
            swept = sweep.frequency_sweep(line, [feed.port], BOARD, f, method=method, z_s=z_s)
            assert swept.settings == ({"method": "all"} if method == "all" else {}) | expected
        cal = deembed.calibrate(feed, BOARD, f, f_max=F_MAX, scale_check=False, z_s=z_s)
        band = deembed.calibrate_band(feed, BOARD, f, f_max=F_MAX, z_s=z_s)
        assert cal.settings == band.points.settings == expected
        planes = deembed.deembed(swept.z, f, line, [feed.port], [feed], [band], BOARD, f_max=F_MAX,
                                 z_s=z_s)
        assert planes.settings == expected
        if expected:
            assert type(cal.settings["z_s"]) is type(planes.settings["z_s"]) is type(z_s)
