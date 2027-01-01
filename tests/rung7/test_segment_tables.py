"""Rung 7, WP-13b: tables in the lateral distance of kernels averaged over vertical segments
(spec/algorithms/via-assembly.md Sec. 3).

Oracles: the average of e^{-jkR}/(4 pi R) in a uniform medium (mpmath); values of the driver without
anything taken off or added, S_0{f} as it stands, at random distances that are no nodes; the limit of
k_rho^2 f; mpmath integrals of the series of a table with its logarithm. Limits: the register
entries, D52, D177.

The accuracy checks print "R7LOG {json}" with the largest error (run with -s, or -rP for passed
tests).
"""

import cmath
import contextlib
import json
import math
import random
import signal
import time

import mpmath as mp
import numpy as np
import pytest

from pymom import kernels, segment_tables, sommerfeld, tl
from pymom.segment_tables import SegmentTable, segment_table

MM = 1.0e-3
UM = 1.0e-6
AIR = tl.Layer(1.0, 1.0, 1.0, 1.0)
SEED = 20261230
"""Seed of the random distances (writer's choice)."""


def material(eps, mu=1.0):
    return tl.Layer(eps, eps, mu, mu)


def log(test, **values):
    print("R7LOG " + json.dumps({"test": test, **values}, default=str))


@contextlib.contextmanager
def time_limit(seconds):
    """An error after `seconds` of processor time: an integral that never ends fails its test."""
    def stop(signum, frame):
        raise AssertionError(f"not finished after {seconds} s of processor time")

    before = signal.signal(signal.SIGVTALRM, stop)
    signal.setitimer(signal.ITIMER_VIRTUAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0.0)
        signal.signal(signal.SIGVTALRM, before)


# ------------------------------------------------------------------- uniform medium

UNIFORM = tl.Stack([material(3.1 - 0.06j, 1.4 - 0.03j)], [])
LOW, MIDDLE, TOP = (0.0, 0.4 * MM), (0.4 * MM, 1.1 * MM), (1.5 * MM, 1.9 * MM)
PAIRS = (  # kind, field, source, field weight, source weight
    ("k_phi", LOW, LOW, 0, 0),
    ("k_phi", LOW, MIDDLE, 0, 0),
    ("k_phi", TOP, LOW, 0, 0),
    ("k_phi", 0.4 * MM, LOW, 0, 0),
    ("k_phi", 1.9 * MM, MIDDLE, 0, 0),
    ("g_a_zz", LOW, LOW, 0, 1),
    ("g_a_zz", MIDDLE, MIDDLE, 1, 1),
    ("g_a_zz", LOW, MIDDLE, 1, 0),
)
DISTANCES = (0.1 * UM, 3.0 * UM, 47.0 * UM, 0.4 * MM, 0.61 * MM, 1.7 * MM, 5.3 * MM, 19.0 * MM)


def uniform_average(wavenumber, field, source, w, v, rho):
    """The average of e^{-jkR}/(4 pi R), R^2 = rho^2 + (z - z')^2, with the weights u^w u'^v over
    the two places, by one integral over delta = z - z'. What the weights give at one delta is a
    polynomial of degree w + v + 1 <= 3 in z', which Simpson's rule integrates exactly."""
    def green(delta):
        r = mp.sqrt(rho**2 + delta**2)
        return mp.exp(-1j * wavenumber * r) / (4 * mp.pi * r)

    cuts = [sign * rho * mp.mpf(4)**k for sign in (-1, 1) for k in range(12)] + [mp.mpf(0)]
    if not isinstance(field, tuple):
        a, b = source
        ends = sorted({field - b, field - a, *(d for d in cuts if field - b < d < field - a)})
        return mp.quad(lambda d: ((field - d - a) / (b - a))**v * green(d), ends) / (b - a)
    (a, b), (c, e) = field, source

    def weight(delta):
        lo, hi = max(c, a - delta), min(e, b - delta)
        total = sum(factor * ((z + delta - a) / (b - a))**w * ((z - c) / (e - c))**v
                    for z, factor in ((lo, 1), ((lo + hi) / 2, 4), (hi, 1)))
        return total * (hi - lo) / 6

    ends = sorted({a - e, b - e, a - c, b - c, *(d for d in cuts if a - e < d < b - c)})
    return mp.quad(lambda d: weight(d) * green(d), ends) / ((b - a) * (e - c))


@pytest.mark.parametrize("frequency", [1.0e6, 2.0e10], ids=["1MHz", "20GHz"])
def test_AD_145d_uniform(frequency):
    """Eight pairs of places in a lossy magnetic medium: with itself, touching, apart, a level at the
    end and one elsewhere, with weights. Oracle: average of e^{-jkR}/(4 pi R), times 1/eps for K^Phi
    and mu for G^A_zz; 1e-6 of the value."""
    omega = 2.0 * math.pi * frequency
    layer = UNIFORM.layers[0]
    wavenumber = omega * math.sqrt(tl.MU_0 * tl.EPS_0) * cmath.sqrt(layer.eps_t * layer.mu_t)
    largest = 0.0
    for kind, field, source, w, v in PAIRS:
        table = segment_table(kind, UNIFORM, omega, field, source, DISTANCES[-1], field_weight=w,
                              source_weight=v)
        assert table.accuracy <= 1.1e-6 and table.depth_limit_pieces == 0
        values = table.value(np.array(DISTANCES))
        factor = 1.0 / layer.eps_t if kind == "k_phi" else layer.mu_t
        for rho, value in zip(DISTANCES, values):
            exact = factor * complex(uniform_average(wavenumber, field, source, w, v, rho))
            error = abs(value - exact) / abs(exact)
            largest = max(largest, error)
            assert error <= 1.0e-6, (kind, field, source, w, v, rho)
    log("AD_145d_uniform", frequency=frequency, largest=largest, limit=1.0e-6)


# ------------------------------------------------------------------- layered boards

TWO = tl.Stack([material(4.34 - 0.09j), material(10.2 - 0.02j), AIR], [0.3 * MM, 0.762 * MM],
               bottom="pec", z_bottom=0.0)
UNIAXIAL = tl.Stack([tl.Layer(3.4 - 0.03j, 2.9 - 0.02j, 1.3 - 0.02j, 1.1),
                     tl.Layer(5.2 - 0.05j, 6.1 - 0.05j, 1.2, 1.5 - 0.01j), AIR],
                    [0.3 * MM, 0.762 * MM], bottom="pec", z_bottom=0.0)
"""Two materials below a strip, the second board uniaxial and magnetic (eps_t/eps_z 1.17, 0.85)."""
FIRST, SECOND, STRIP = (0.0, 0.3 * MM), (0.3 * MM, 0.762 * MM), 0.762 * MM
KEYS = (
    [("k_phi", *places, 0, 0) for places in ((FIRST, FIRST), (FIRST, SECOND), (SECOND, SECOND),
                                             (STRIP, FIRST), (STRIP, SECOND))]
    + [("g_a_zz", FIRST, SECOND, w, v) for w in (0, 1) for v in (0, 1)]
    + [("g_a_zz", one, one, w, v) for one in (FIRST, SECOND) for w, v in ((0, 0), (0, 1), (1, 1))]
    + [("c_phi", field, source, 0, v) for field in (FIRST, SECOND, STRIP)
       for source in (FIRST, SECOND) for v in (0, 1)])


def average(kind, stack, omega, krho, field, source, w, v):
    """f(k_rho) by the public averages of WP-13a."""
    if kind == "k_phi":
        return kernels.k_phi_average(stack, omega, krho, field, source)
    if kind == "c_phi":
        return kernels.c_phi_average(stack, omega, krho, field, source, v)
    return kernels.g_a_zz_average(stack, omega, krho, field, source, w, v)


def plain_driver(kind, stack, omega, field, source, w, v, rho):
    """S_0{f}(rho), rho > 0, nothing taken off, nothing added: `S0Result`."""
    (a, b), (c, d) = (one if isinstance(one, tuple) else (one, one) for one in (field, source))
    gap = max(c - b, a - d, 0.0)
    return sommerfeld.s0(
        lambda krho: average(kind, stack, omega, krho, field, source, w, v), stack, omega, rho, gap,
        retry=True)


def against_driver(table, stack, omega, distances):
    """The largest |table - driver| in units of the tolerance of D52, |Kbar| and N of the driver."""
    values = table.value(np.array(distances))
    largest = 0.0
    for rho, value in zip(distances, values):
        found = plain_driver(table.kind, stack, omega, table.field, table.source,
                             table.field_weight, table.source_weight, rho)
        limit = max(table.tau_tab * abs(found.value), table.c_n * found.scale) + 2.0 * found.error
        largest = max(largest, abs(value - found.value) / limit)
    return largest


@pytest.mark.parametrize("key", KEYS, ids=lambda key: "-".join(map(str, key)))
@pytest.mark.parametrize("name", ["two", "uniaxial"])
def test_AD_145d_layers(name, key):
    """Every table of a via through two materials, 5 GHz, at random distances. Oracle: the driver on
    f itself, without logarithm and without known function; twice the tolerance of D52. The scale is
    the thickness of the first board, in the uniaxial stack stretched by min(Re sqrt(eps_t/eps_z),
    Re sqrt(mu_t/mu_z)) (D182)."""
    stack = {"two": TWO, "uniaxial": UNIAXIAL}[name]
    omega = 2.0 * math.pi * 5.0e9
    kind, field, source, w, v = key
    table = segment_table(kind, stack, omega, field, source, 15.0 * MM, field_weight=w,
                          source_weight=v)
    assert table.depth_limit_pieces == 0 and table.max_split_reached <= 2
    assert table.accuracy == table.tau_tab == 1.0e-6
    stretch = 1.0 if name == "two" else min(cmath.sqrt((3.4 - 0.03j) / (2.9 - 0.02j)).real,
                                            cmath.sqrt((1.3 - 0.02j) / 1.1).real)
    assert table.scale == pytest.approx(0.3 * MM * stretch, rel=1e-12)
    rng = random.Random(SEED + KEYS.index(key))
    distances = [15.0 * MM * 10.0 ** rng.uniform(-4.0, 0.0) for _ in range(10)]
    largest = against_driver(table, stack, omega, distances)
    log("AD_145d_layers", board=name, key=key, largest_of_tolerance=largest, limit=2.0,
        calls=table.driver_calls)
    assert largest <= 2.0


def one_material(layer, **top):
    """One material above a `pec` plane at 0."""
    return tl.Stack([layer], [], bottom="pec", z_bottom=0.0, **top)


BOARD = material(4.34 - 0.09j)
ALL, CHARGE = ("k_phi", "g_a_zz", "c_phi"), ("k_phi",)
LOW_FREQUENCY = {  # stack, frequency, height of the segment, a level at its top as the field, kinds
    "100kHz-20um": (tl.Stack([BOARD, AIR], [20.0 * UM], bottom="pec", z_bottom=0.0), 1.0e5,
                    20.0 * UM, False, ALL),
    "1MHz-5um": (tl.Stack([BOARD, AIR], [5.0 * UM], bottom="pec", z_bottom=0.0), 1.0e6, 5.0 * UM,
                 False, ALL),
    "level-100kHz-20um": (one_material(BOARD), 1.0e5, 20.0 * UM, True, CHARGE),
    "level-1MHz-5um": (one_material(BOARD), 1.0e6, 5.0 * UM, True, CHARGE),
    "level-air-1kHz": (one_material(AIR), 1.0e3, 0.762 * MM, True, CHARGE),
    # C^Phi is 0 in one material
    "lid-100kHz-20um": (one_material(BOARD, top="pec", z_top=60.0 * UM), 1.0e5, 20.0 * UM, False,
                        ("k_phi", "g_a_zz")),
}


@pytest.mark.parametrize("name", LOW_FREQUENCY)
def test_AD_145d_low_frequency(name):
    """Low frequency and thin segments on a `pec` plane; every table ends. A segment with itself
    through one layer, the three kinds: with the 40 doublings of the strips the integral at rho = 0
    does not end (D178). A level at the top of the segment in one material, and a segment with itself
    under a lid at three times its length: C/kappa^2 equals the static f for kappa = 1/l and for
    kappa = 2/l, and the integral does not end (D184). Oracle: as `_layers`."""
    stack, frequency, height, from_level, kinds = LOW_FREQUENCY[name]
    omega = 2.0 * math.pi * frequency
    segment = (0.0, height)
    rng = random.Random(SEED)
    for kind in kinds:
        start = time.process_time()
        with time_limit(60.0):
            table = segment_table(kind, stack, omega, height if from_level else segment, segment,
                                  1.0 * MM)
        seconds = time.process_time() - start
        assert table.depth_limit_pieces == 0
        distances = [1.0 * MM * 10.0 ** rng.uniform(-4.0, 0.0) for _ in range(6)]
        largest = against_driver(table, stack, omega, distances)
        log("AD_145d_low_frequency", case=name, kind=kind, limit=2.0, seconds=round(seconds, 1),
            largest_of_tolerance=largest, calls=table.driver_calls)
        assert largest <= 2.0


@pytest.mark.parametrize("frequency, height", [(1.0e5, 20.0 * UM), (1.0e6, 5.0 * UM),
                                               (1.0e3, 0.1 * UM)],
                         ids=["100kHz-20um", "1MHz-5um", "1kHz-0.1um"])
def test_AD_145d_low_frequency_zero(frequency, height):
    """The tabulated function at rho = 0 for a segment with itself in a uniform medium: Kbar +
    C/(2 pi) ln(rho/s) -> (ln 2 - 1)/(2 pi l) - jk/(4 pi), s = l, times 1/eps or mu (elementary
    integral of 1/(4 pi R); next term of e^{-jkR}); 1e-6."""
    stack = tl.Stack([material(2.7, 1.6)], [])
    omega = 2.0 * math.pi * frequency
    wavenumber = omega * math.sqrt(tl.MU_0 * tl.EPS_0 * 2.7 * 1.6)
    exact = (math.log(2.0) - 1.0) / (2.0 * math.pi * height) - 1j * wavenumber / (4.0 * math.pi)
    for kind, factor in (("k_phi", 1.0 / 2.7), ("g_a_zz", 1.6)):
        table = segment_table(kind, stack, omega, (0.0, height), (0.0, height), height)
        assert table.scale == height
        # sum_k c_k T_k(-1): what the first piece holds at rho = 0
        held = sum(c * (-1) ** k for k, c in enumerate(table.pieces[0][2]))
        error = abs(held - factor * exact) / abs(factor * exact)
        log("AD_145d_low_frequency_zero", frequency=frequency, kind=kind, error=error, limit=1e-6)
        assert error <= 1.0e-6


CONSTANT_CASES = (
    # kind, stack, field, source, w, v
    ("k_phi", UNIAXIAL, FIRST, FIRST, 0, 0),
    ("k_phi", UNIAXIAL, SECOND, SECOND, 0, 0),
    ("k_phi", UNIAXIAL, 0.3 * MM, FIRST, 0, 0),
    ("k_phi", UNIAXIAL, 0.3 * MM, SECOND, 0, 0),
    ("k_phi", UNIAXIAL, SECOND, 0.3 * MM, 0, 0),
    ("k_phi", UNIAXIAL, STRIP, SECOND, 0, 0),
    ("k_phi", UNIAXIAL, STRIP, FIRST, 0, 0),
    ("k_phi", UNIAXIAL, 0.2 * MM, (0.0, 0.2 * MM), 0, 0),
    ("k_phi", UNIAXIAL, (0.2 * MM, 0.3 * MM), 0.2 * MM, 0, 0),
    ("k_phi", UNIAXIAL, FIRST, SECOND, 0, 0),
    ("k_phi", TWO, 0.3 * MM, FIRST, 0, 0),
    ("g_a_zz", UNIAXIAL, FIRST, FIRST, 0, 0),
    ("g_a_zz", UNIAXIAL, SECOND, SECOND, 0, 1),
    ("g_a_zz", UNIAXIAL, SECOND, SECOND, 1, 1),
    ("g_a_zz", UNIAXIAL, FIRST, SECOND, 1, 0),
    ("c_phi", UNIAXIAL, FIRST, FIRST, 0, 0),
    ("c_phi", UNIAXIAL, SECOND, SECOND, 0, 1),
    ("c_phi", UNIAXIAL, FIRST, SECOND, 0, 1),
    ("c_phi", UNIAXIAL, STRIP, SECOND, 0, 0),
)


@pytest.mark.parametrize("case", CONSTANT_CASES,
                         ids=lambda case: f"{case[0]}-{case[2]}-{case[3]}-{case[4]}{case[5]}")
def test_AD_145d_constant(case):
    """C against its definition, the limit of k_rho^2 f: from k_rho = 1e6 to 1e7 1/m the difference
    falls at least 5 times, or is below 1e-10."""
    kind, stack, field, source, w, v = case
    omega = 2.0 * math.pi * 5.0e9
    places = kernels._places(stack, field, source, w, v)
    constant = segment_tables._large_k_constant(kind, stack, *places, w, v)
    errors = [abs(krho**2 * average(kind, stack, omega, krho, field, source, w, v) - constant)
              for krho in (1.0e6, 1.0e7)]
    log("AD_145d_constant", case=str(case), constant=str(constant), errors=errors)
    assert errors[1] <= max(errors[0] / 5.0, 1.0e-10)
    # a logarithm where the limit is not 0, and none elsewhere
    touches = field == source or (kind == "k_phi" and not (isinstance(field, tuple)
                                                           and isinstance(source, tuple))
                                  and (field, source) != (STRIP, FIRST))
    assert (constant != 0) == (touches and kind != "c_phi")


def mirrored(change=0.0):
    """Three layers between two `pec` planes, mirror symmetric for change = 0."""
    return tl.Stack([material(4.34), material(3.2), material(4.34 * (1.0 + change))],
                    [0.2 * MM, 0.7 * MM], bottom="pec", top="pec", z_bottom=0.0, z_top=0.9 * MM)


def test_AD_145d_zero():
    """C^Phi of a segment with itself, v = 0, 1 MHz (D177). In a mirrored board it is exactly 0: the
    table ends, below 1e-9 of its natural size k_0^2/4 pi. With one layer changed by 1e-9 it ends
    too. In one material no call of the driver, value == 0."""
    omega = 2.0 * math.pi * 1.0e6
    segment = (0.2 * MM, 0.7 * MM)
    natural = omega**2 * tl.MU_0 * tl.EPS_0 / (4.0 * math.pi)
    with time_limit(60.0):
        table = segment_table("c_phi", mirrored(), omega, segment, segment, 10.0 * MM)
    distances = np.array([0.0, 1.0 * UM, 0.31 * MM, 0.5 * MM, 0.77 * MM, 4.3 * MM, 10.0 * MM])
    largest = float(np.max(np.abs(table.value(distances)))) / natural
    log("AD_145d_zero", largest=largest, limit=1e-9, calls=table.driver_calls)
    assert largest <= 1.0e-9
    assert table.accuracy == table.tau_tab and table.depth_limit_pieces == 0
    assert table.log_constant == 0
    with time_limit(60.0):
        table = segment_table("c_phi", mirrored(1.0e-9), omega, segment, segment, 10.0 * MM)
    assert table.accuracy == table.tau_tab and table.depth_limit_pieces == 0


def test_AD_145d_zero_no_call(monkeypatch):
    """The tables that are exactly 0 make no call of the driver: C^Phi in one material (D175), a level
    on a `pec` plane as the field of K^Phi and C^Phi, as the source of K^Phi. Every value == 0."""
    def refused(*args, **options):
        raise AssertionError("the driver was called")

    monkeypatch.setattr(sommerfeld, "s0", refused)
    omega = 2.0 * math.pi * 5.0e9
    one = tl.Stack([material(4.34 - 0.1j, 1.2)] * 2, [0.3 * MM], bottom="pec", z_bottom=0.0)
    for kind, stack, field, source in (("c_phi", one, FIRST, FIRST), ("c_phi", one, SECOND, FIRST),
                                       ("c_phi", one, STRIP, SECOND), ("k_phi", TWO, 0.0, FIRST),
                                       ("k_phi", TWO, SECOND, 0.0), ("c_phi", TWO, 0.0, SECOND)):
        table = segment_table(kind, stack, omega, field, source, 5.0 * MM)
        assert table.driver_calls == 0 and table.pieces == () and table.log_constant == 0
        assert table.accuracy == table.tau_tab
        assert table.value(0.0) == 0 and table.value(np.array([[1.0e-3], [5.0e-3]])).shape == (2, 1)
        for integral in table.repeated_integrals(np.array([0.0, 5.0e-3])):
            assert integral.shape == (2,) and np.all(integral == 0)
    with pytest.raises(AssertionError, match="driver was called"):
        segment_table("c_phi", TWO, omega, FIRST, FIRST, 5.0 * MM)
    with pytest.raises(AssertionError, match="driver was called"):
        segment_table("k_phi", one, omega, FIRST, FIRST, 5.0 * MM)


# ------------------------------------------------------------------- repeated integrals


def made_up_table(log_constant, scale, ends, seed):
    """A `SegmentTable` with random series on pieces with the given ends, one of them s; the
    coefficients fall by 3 from one to the next."""
    rng = np.random.default_rng(seed)
    pieces = []
    for number, (rho_a, rho_b) in enumerate(zip(ends[:-1], ends[1:])):
        count = 1 + (3 * number + 6) % 11
        coefficients = ((rng.normal(size=count) + 1j * rng.normal(size=count))
                        * 3.0 ** -np.arange(count) + np.eye(1, count)[0] * 5.0)
        pieces.append((rho_a, rho_b, tuple(coefficients.tolist()), 16, 0, 0.0, 0.0))
    return SegmentTable(
        kind="k_phi", field=(0.0, scale), source=(0.0, scale), field_weight=0, source_weight=0,
        rho_max=ends[-1], log_constant=log_constant, scale=scale, pieces=tuple(pieces),
        starts=tuple(piece[0] for piece in pieces), tau_tab=1e-6, c_n=1e-11, n_start=8, n_max=64,
        max_split=12, c_lambda=1.0, wavelength=math.inf, max_node_error=0.0, driver_calls=0,
        floor_pieces=0, max_floor_ratio=0.0, max_split_reached=0, depth_limit_pieces=0,
        accuracy=1e-6)


def held_kernel(table, rho):
    """Kbar(rho) in mpmath, from the pieces and the logarithm as Sec. 3 defines them."""
    piece = next(one for one in reversed(table.pieces) if one[0] <= rho)
    x = (2 * rho - piece[0] - piece[1]) / (mp.mpf(piece[1]) - piece[0])
    total = sum(mp.mpc(c) * mp.chebyt(k, x) for k, c in enumerate(piece[2]))
    if rho < table.scale:
        total -= mp.mpc(table.log_constant) / (2 * mp.pi) * mp.log(rho / mp.mpf(table.scale))
    return total


@pytest.mark.parametrize("log_constant, scale, ends", [
    (900.0 - 25.0j, 0.3 * MM, (0.0, 0.3 * MM, 0.6 * MM, 1.2 * MM, 2.0 * MM)),
    (0j, 0.3 * MM, (0.0, 0.3 * MM, 0.6 * MM, 1.2 * MM, 2.0 * MM)),
    # [0, s] cut by the wavelength; s = rho_max
    (-40.0 + 700.0j, 0.8 * MM, (0.0, 0.2 * MM, 0.4 * MM, 0.8 * MM, 1.6 * MM)),
    (300.0 + 0j, 0.8 * MM, (0.0, 0.4 * MM, 0.8 * MM)),
], ids=["logarithm", "none", "cut", "short"])
def test_AD_145e_integrals(log_constant, scale, ends):
    """Hhat_1, Hhat_2, P_2 and the value from 1e-9 s to the end, on both sides of s and of the ends
    of the pieces. Oracle: mpmath integrals of the series with the logarithm, by their definition;
    1e-11 of the value."""
    table = made_up_table(log_constant, scale, ends, seed=7)
    points = [1.0e-9 * scale, 1.0e-5 * scale, 0.013 * scale, 0.5 * scale]
    for end in ends[1:]:
        points += [end * (1.0 - 1.0e-7), end, end * (1.0 + 1.0e-7), 1.21 * end]
    points = sorted({rho for rho in points if rho <= ends[-1]})
    found = table.repeated_integrals(np.array(points))
    values = table.value(np.array(points))
    largest = 0.0
    with mp.workdps(30):
        for at, rho in enumerate(points):
            exact = held_kernel(table, mp.mpf(rho))
            assert abs(values[at] - complex(exact)) <= 1.0e-13 * float(abs(exact))
            top = mp.mpf(rho)
            cuts = [mp.mpf(0), *(mp.mpf(end) for end in ends[1:] if end < rho), top]
            for number, weight in enumerate((lambda s: s / top, lambda s: s * (top - s) / top**2,
                                             lambda s: top - s)):
                exact = mp.quad(lambda s: weight(s) * held_kernel(table, s), cuts, maxdegree=8)
                error = abs(found[number][at] - complex(exact)) / float(abs(exact))
                largest = max(largest, error)
                assert error <= 1.0e-11, (number, rho)
    log("AD_145e_integrals", log_constant=str(log_constant), largest=largest, limit=1e-11)
    # numbers, arrays of another shape, X = 0
    assert table.repeated_integrals(points[3]) == tuple(one[3] for one in found)
    square = np.array(points[:4]).reshape(2, 2)
    assert table.value(square).shape == (2, 2) and table.value(square)[1, 1] == values[3]
    assert all(np.array_equal(one, two[:4].reshape(2, 2))
               for one, two in zip(table.repeated_integrals(square), found))
    assert table.repeated_integrals(0.0) == (0, 0, 0)


def test_AD_145d_meets_at_s():
    """F up to s and Kbar beyond meet at s, and rho = 0 is a node: the first piece holds a finite
    value there."""
    table = segment_table("k_phi", TWO, 2.0 * math.pi * 5.0e9, FIRST, FIRST, 0.5 * MM,
                          tau_tab=1.0e-8)
    s = table.scale
    assert s == 0.3 * MM and table.starts[0] == 0.0 and s in table.starts
    below, at, above = (table.value(rho) for rho in (s * (1 - 1e-9), s, s * (1 + 1e-9)))
    assert abs(below - at) <= 1.0e-7 * abs(at) and abs(above - at) <= 1.0e-7 * abs(at)
    with pytest.raises(ValueError, match="logarithm"):
        table.value(0.0)
    assert table.settings == {"tau_tab": 1.0e-8}


# ------------------------------------------------------------------- arguments

GOOD = {"kind": "k_phi", "stack": TWO, "omega": 1.0e9, "field": FIRST, "source": FIRST,
        "rho_max": 1.0 * MM}


@pytest.mark.parametrize("change, text", [
    ({"kind": "g_a_xx"}, "kind"),
    ({"stack": None}, "Stack"),
    ({"omega": math.nan}, "omega"),
    ({"omega": 0.0}, "omega"),
    ({"rho_max": math.inf}, "rho_max"),
    ({"rho_max": 0.0}, "rho_max"),
    ({"field": (0.0, math.nan)}, "field"),
    ({"source": (0.1 * MM, 0.5 * MM)}, "one layer"),
    ({"source": (0.1 * MM, 0.2 * MM)}, "overlap"),
    ({"field": 0.1 * MM}, "overlap"),
    ({"field": 0.3 * MM, "source": 0.762 * MM}, "at least one segment"),
    ({"kind": "g_a_zz", "field": 0.3 * MM}, "two segments"),
    ({"field_weight": 1}, "field_weight"),
    ({"source_weight": 1}, "source_weight"),
    ({"kind": "c_phi", "field_weight": 1}, "field_weight"),
    ({"kind": "c_phi", "source_weight": 2}, "weight"),
    ({"tau_tab": 0.0}, "tau_tab"),
    ({"n_max": 20}, "n_max"),
    ({"c_s": 1.0}, "c_s"),
    ({"zeta": 1.0}, "zeta"),
    ({"tail_options": {"doublings": 9}}, "doublings"),
    ({"tail_options": 7}, "tail_options"),
    ({"stack": tl.Stack([material(4.34), AIR], [0.3 * MM], bottom="metal", z_bottom=0.0,
                        ground=tl.Ground(5.8e7, 35.0e-6)), "field": 0.0}, "metal plane"),
], ids=lambda value: "-".join(map(str, value)) if isinstance(value, dict) else None)
def test_AD_145d_refused(change, text, monkeypatch):
    """Bad arguments: a ValueError that names them, before any call of the driver."""
    monkeypatch.setattr(sommerfeld, "s0", None)
    arguments = {**GOOD, **change}
    positional = [arguments.pop(name) for name in GOOD]
    with pytest.raises(ValueError, match=text):
        segment_table(*positional, **arguments)


def test_AD_145d_options():
    """`tail_options` of the caller win over J_MAX_SEGMENTS and are recorded; without them the tail
    gets 80 doublings (D178) and nothing is recorded. The look-ups refuse what is no distance."""
    stack = tl.Stack([material(2.0)], [])
    omega = 2.0 * math.pi * 1.0e3
    segment = (0.0, 0.1 * UM)
    with pytest.raises(ValueError, match="j_max = 40"):
        segment_table("k_phi", stack, omega, segment, segment, 0.1 * UM, tail_options={"j_max": 40})
    table = segment_table("k_phi", stack, omega, segment, segment, 0.1 * UM,
                          tail_options={"j_max": 70})
    assert table.settings == {"tail_options": {"j_max": 70}}
    same = segment_table("k_phi", stack, omega, segment, segment, 0.1 * UM)
    assert same.settings == {} and same.pieces == table.pieces
    assert segment_tables.J_MAX_SEGMENTS == 80
    for bad in (-1.0e-9, math.nan, 0.2 * UM, "1", 1j, True):
        with pytest.raises(ValueError):
            table.value(bad)
        with pytest.raises(ValueError):
            table.repeated_integrals(bad)
