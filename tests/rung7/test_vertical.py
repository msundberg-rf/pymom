"""Rung 7, WP-13a: layer functions of vertical currents, their kernels and the averages over
vertical segments (spec/algorithms/vertical-kernels.md).

Oracles: the 60-digit solution of the transmission-line equations (`rung7_reference.Exact`, AA-062b)
on random stacks; finite differences for the equations themselves; closed forms in a uniform medium;
the field (28) of MM1997. Limits: the register entries, D175.

The accuracy checks print "R7LOG {json}" with the largest error and its case (run with -s, or -rP
for passed tests).
"""

import cmath
import json
import math
import random

import mpmath as mp
import pytest
from rung2_samples import (
    ARC_STEP,
    MODES,
    OMEGA,
    VI_STACKS,
    krho_arc,
    krho_regular,
    near_pec,
    points,
)
from rung7_reference import DIGITS, LEAST, Exact, random_case, random_places, to_mp

from pymom import _segments, kernels, tl

REL = 3.0e-13
"""Limit against the reference: relative for V_v, I_v, I_i, G~^A_zz and its averages; K~^Phi and
C~^Phi on the size of the two parts of their difference (`Exact.k_phi`, `Exact.c_phi`).

Decision: D175
"""
TOL_ODE = 1.0e-6
"""Limit of the finite differences (AA-022, AA-023).

Decision: D74
"""
H_ODE = 1.0e-3
"""Step of the central differences, in units of 1/|k_z|.

Decision: D74
"""
SEED = 20261230
"""Seed of the random stacks (writer's choice)."""
PARTS = 8
STACKS_PER_PART = 28
PAIRS = 4
"""Pairs of places per k_rho (WP-13a Sec. 6)."""

MM = 1.0e-3
UM = 1.0e-6


class Worst:
    """The largest error of every name, in units given by the caller, with its case."""

    def __init__(self):
        self.errors, self.cases, self.count = {}, {}, 0

    def add(self, name, got, value, size, case):
        """|got - value|/size; a value whose size is 0 must be 0 exactly, one below LEAST is not
        compared (D171)."""
        if size == 0:
            assert got == 0, (name, case, got)
            return
        if size < LEAST:
            return
        self.count += 1
        error = float(abs(got - value) / size)
        if not error <= self.errors.get(name, -1.0):  # a nan stays
            self.errors[name], self.cases[name] = error, case

    def check(self, test, limit, at_least, **extra):
        print("R7LOG " + json.dumps({"test": test, "limit": limit, "compared": self.count, **extra,
                                     "worst": self.errors, "cases": self.cases}, default=str))
        assert self.count >= at_least
        assert all(error <= limit for error in self.errors.values()), (self.errors, self.cases)


def random_points(part):
    """The random stacks of one part, 1 to 5 finite layers: (stack, omega, k_rho, [(field, source,
    field weight, source weight)]) per k_rho, the weight of a level 0."""
    rng = random.Random(SEED + part)
    for number in range(STACKS_PER_PART):
        stack, omega, krho, cuts = random_case(rng, 1 + (part + number) % 5)
        for one in krho:
            places = []
            for _ in range(PAIRS):
                field, source = random_places(rng, stack, cuts)
                places.append((field, source,
                               rng.randrange(2) if isinstance(field, tuple) else 0,
                               rng.randrange(2) if isinstance(source, tuple) else 0))
            yield stack, omega, one, places


def random_heights(part):
    """`random_points`, the first half of the pairs, with two heights in place of the two segments:
    one end of each, so also the same height twice."""
    rng = random.Random(SEED + 1000 + part)
    for stack, omega, krho, places in random_points(part):
        heights = []
        for field, source, _, _ in places[:PAIRS // 2]:
            z = rng.choice(field) if isinstance(field, tuple) else field
            zp = rng.choice(source) if isinstance(source, tuple) else source
            heights.append((z, zp))
        yield stack, omega, krho, heights


# ------------------------------------------------------------------- the reference itself


@pytest.mark.parametrize("part", range(2))
def test_AA_062b_reference(part):
    """The reference against what is known without it: V_i against `tl.v_i` (WP-10d-1), and the
    averages, whose source is spread over its segment, against Gauss-Legendre sums over the values
    of sources at single heights."""
    worst = Worst()
    nodes = {}
    rng = random.Random(part)
    with mp.workdps(DIGITS):
        for x, weight in mp.calculus.quadrature.GaussLegendre(mp.mp).calc_nodes(4, 200):
            nodes[(1 + x) / 2] = weight / 2

        def summed(exact, mode, kind, field, source, w, v):
            """The average (V, I) from the values at single heights; for a segment with itself the
            field is cut at the source, where the voltage or the current has its step."""
            total = [mp.mpc(0), mp.mpc(0)]
            for t, weight in nodes.items() if isinstance(source, tuple) else ((0, 1),):
                zp = source[0] + t * (source[1] - source[0]) if weight != 1 else source
                solution = exact.field(mode, kind, zp)
                if not isinstance(field, tuple):
                    values = [(mp.mpf(1), solution.at(field))]
                else:
                    ends = [field[0], zp, field[1]] if field == source else list(field)
                    length = mp.mpf(field[1]) - field[0]
                    values = []
                    for lo, hi in zip(ends, ends[1:]):
                        for u, one in nodes.items():
                            z = lo + u * (mp.mpf(hi) - lo)
                            values.append((one * (mp.mpf(hi) - lo) / length
                                           * ((z - field[0]) / length)**w, solution.at(z)))
                for factor, (volt, amp) in values:
                    total[0] += weight * t**v * factor * volt
                    total[1] += weight * t**v * factor * amp
            return total

        for number, (stack, omega, krho, places) in enumerate(random_points(part)):
            exact = Exact(stack, omega, krho)
            z, zp = (one[0] if isinstance(one, tuple) else one for one in places[0][:2])
            case = (stack.bottom, stack.top, omega, krho)
            for mode in MODES:
                value = exact.point("V_i", mode, z, zp)
                worst.add("V_i", tl.v_i(mode, stack, omega, krho, z, zp), value, abs(value), case)
            field, source, w, v = places[1]
            length = max(one[1] - one[0] for one in (field, source) if isinstance(one, tuple)
                         ) if tuple in map(type, (field, source)) else 0.0
            if number % 16 != 5 or abs(krho) * length > 1.0:
                continue
            mode, kind = rng.choice(MODES), rng.choice("iv")
            want = summed(exact, mode, kind, field, source, w, v)
            got = exact.over(mode, kind, field, source, w, v)
            for name, one, two in zip(("mean V", "mean I"), got, want):
                worst.add(name, one, two, abs(two), (*case, field, source))
    worst.check("test_AA_062b_reference", REL, 700, part=part)
    assert "mean V" in worst.errors


# ------------------------------------------------------------------- the point functions


def _in_layer(stack, n, lo, hi):
    return stack.heights[n - 1] <= lo and hi <= stack.heights[n]


def _equations(name, mode, volt, amp, source_of):
    """Both lines of (22) or (23) away from z' by central differences (D74), in units of
    |k_z| max(|V|, |Z I|) (the second line: divided by |Z|), and the steps at z', in units of 1 or,
    where there is none, of max(|V|, |Z I|) (I: divided by |Z|): (largest residual, number of
    points, number of steps, number of steps on an interface). source_of: the step (of volt, of
    amp)."""
    stack = VI_STACKS[name]
    planes = set(filter(math.isfinite, stack.heights))
    # a source one float below a `pec` top at z = 0 has a distance without digits (left out as D74)
    sources = sorted(planes | {z for z in points(stack) if not near_pec(stack, z)})
    worst, count, steps, on_interface = 0.0, 0, 0, 0
    for krho in krho_regular(stack, mode) + krho_arc(stack, mode)[::ARC_STEP]:
        k_z, z_c, _ = tl.layer_constants(mode, stack, OMEGA, krho)

        def pair(z, zp):
            return (volt(mode, stack, OMEGA, krho, z, zp), amp(mode, stack, OMEGA, krho, z, zp))

        for zp in sources:
            for z in points(stack):
                n = stack.layer_of(z)
                k, zc = k_z[n - 1], z_c[n - 1]
                h = H_ODE / abs(k)
                if not _in_layer(stack, n, z - h, z + h) or z - h <= zp <= z + h:
                    continue
                (v_lo, i_lo), (v, i), (v_hi, i_hi) = (pair(x, zp) for x in (z - h, z, z + h))
                size = abs(k) * max(abs(x) for x in (v_lo, v, v_hi, zc * i_lo, zc * i, zc * i_hi))
                volts = (v_hi - v_lo) / (2 * h) + 1j * k * zc * i
                amps = (i_hi - i_lo) / (2 * h) + 1j * k / zc * v
                if size > 0:
                    worst = max(worst, abs(volts) / size, abs(amps) * abs(zc) / size)
                else:
                    assert volts == amps == 0
                count += 1
            below = math.nextafter(zp, -math.inf)
            if stack.bottom != "halfspace" and below < stack.heights[0]:
                continue
            (v, i), (v_lo, i_lo) = pair(zp, zp), pair(below, zp)
            zc = z_c[stack.layer_of(zp) - 1]
            size = max(abs(x) for x in (v, v_lo, zc * i, zc * i_lo))
            for step, one, two, unit in ((source_of[0], v, v_lo, size),
                                         (source_of[1], i, i_lo, size / abs(zc))):
                worst = max(worst, abs(one - two - step) / (1.0 if step else unit))
            steps += 1
            on_interface += zp in stack.heights
    print("R7LOG " + json.dumps({"test": f"{volt.__name__}, {amp.__name__}", "case": [name, mode],
                                 "limit": TOL_ODE, "worst": worst, "points": count}))
    return worst, count, steps, on_interface


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", VI_STACKS)
def test_AA_023_equations(name, mode):
    """dV_v/dz = -j k_z Z I_v and dI_v/dz = -j k_z V_v/Z away from z', on the stacks of rung 2 with
    z' in a layer, on an interface and on a plane; V_v just above less just below z' is 1, I_v has
    no step there."""
    worst, count, steps, on_interface = _equations(name, mode, tl.v_v, tl.i_v, (1, 0))
    assert count >= 20 and steps >= 20
    assert on_interface or VI_STACKS[name].n_layers == 1
    assert worst <= TOL_ODE


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", VI_STACKS)
def test_AA_022_i_i_equations(name, mode):
    """dV_i/dz = -j k_z Z I_i and dI_i/dz = -j k_z V_i/Z away from z', the same stacks and heights;
    I_i just above less just below z' is 1, V_i has no step there."""
    worst, count, steps, on_interface = _equations(name, mode, tl.v_i, tl.i_i, (0, 1))
    assert count >= 20 and steps >= 20
    assert on_interface or VI_STACKS[name].n_layers == 1
    assert worst <= TOL_ODE


@pytest.mark.parametrize("part", range(2))
def test_AA_024_vertical(part):
    """I_v(z|z') = I_v(z'|z), V_v(z|z') = -I_i(z'|z) and I_i(z|z') = -V_v(z'|z) for z != z' in the
    same layer and in two layers, on the random stacks."""
    worst, same, other = Worst(), 0, 0
    for stack, omega, krho, heights in random_heights(part):
        for z, zp in heights:
            if z == zp:
                continue
            if stack.layer_of(z) == stack.layer_of(zp):
                same += 1
            else:
                other += 1
            for mode in MODES:
                line, swapped = (mode, stack, omega, krho, z, zp), (mode, stack, omega, krho, zp, z)
                case = (mode, stack.bottom, stack.top, omega, krho, z, zp)
                for name, one, two in (("I_v", tl.i_v(*line), tl.i_v(*swapped)),
                                       ("V_v", tl.v_v(*line), -tl.i_i(*swapped)),
                                       ("I_i", tl.i_i(*line), -tl.v_v(*swapped))):
                    worst.add(name, one, two, abs(two), case)
    worst.check("test_AA_024_vertical", REL, 1000, part=part)
    assert same > 100 and other > 100


@pytest.mark.parametrize("part", range(PARTS))
def test_AA_062b_digits(part):
    """V_v, I_v and I_i of both modes at two heights, on 224 random stacks (`random_case`: 1 to 5
    finite layers of 1 um to 3 mm, uniaxial, magnetic, every end, 0.1 MHz to 40 GHz, 8 k_rho on the
    path and 8 on the tail) against 60 digits, relative; with layers between, on interfaces and
    planes, and at equal heights."""
    worst = Worst()
    between = 0
    for stack, omega, krho, heights in random_heights(part):
        with mp.workdps(DIGITS):
            exact = Exact(stack, omega, krho)
            for z, zp in heights:
                between += abs(stack.layer_of(z) - stack.layer_of(zp)) > 1
                for mode in MODES:
                    for name, function in (("V_v", tl.v_v), ("I_v", tl.i_v), ("I_i", tl.i_i)):
                        value = exact.point(name, mode, z, zp)
                        worst.add(f"{name}^{mode}", function(mode, stack, omega, krho, z, zp),
                                  value, abs(value), (stack.bottom, stack.top, omega, krho, z, zp))
    worst.check("test_AA_062b_digits", REL, 3000, part=part)
    assert between > 50


GROUND = tl.Ground(5.8e7, 18.0 * UM, 1.5)
UNIAXIAL = tl.Layer(5.12 - 0.05j, 3.4, 1.8, 1.3 - 0.02j)
OTHER = tl.Layer(2.9, 9.8 - 0.1j, 1.2, 2.1)
AIR = tl.Layer(1.0, 1.0, 1.0, 1.0)
EQUAL_HEIGHTS = {
    # the stack, and z = z': in a layer, on an interface, on the planes
    "pec, open": (tl.Stack([UNIAXIAL, OTHER, AIR], [0.4 * MM, 1.0 * MM], "pec", z_bottom=0.0),
                  (0.1 * MM, 0.7 * MM, 1.6 * MM, 0.4 * MM, 1.0 * MM, 0.0)),
    "metal, pec": (tl.Stack([OTHER, UNIAXIAL], [0.3 * MM], "metal", "pec", z_bottom=0.0,
                            z_top=0.9 * MM, ground=GROUND),
                   (0.1 * MM, 0.5 * MM, 0.3 * MM, 0.0, 0.9 * MM)),
    "open, pec": (tl.Stack([AIR, OTHER], [-0.2 * MM], "halfspace", "pec", z_top=0.6 * MM),
                  (-0.5 * MM, 0.1 * MM, -0.2 * MM, 0.6 * MM)),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", EQUAL_HEIGHTS)
def test_AA_062b_equal_heights(name, mode):
    """At z = z' in a layer, on an interface, on a `pec` and a metal plane and on a `pec` top: V_v
    and I_i are the values just above the source, Z_u/(Z_d + Z_u) and Z_d/(Z_d + Z_u), I_v is
    1/(Z_d + Z_u), with Z_d, Z_u of the reference; the heights next to z' have the values of their
    side, on an end plane only the one in the stack."""
    stack, heights = EQUAL_HEIGHTS[name]
    worst = Worst()
    for krho in (0.3 * 21.0, 21.0 + 9.0j, 400.0, 6000.0):
        for z in heights:
            with mp.workdps(DIGITS):
                volt, amp = Exact(stack, OMEGA, krho).field(mode, "v", z).at(z)
                z_u, z_d = volt / amp, (1 - volt) / amp
                want = {"V_v": z_u / (z_d + z_u), "I_v": 1 / (z_d + z_u), "I_i": z_d / (z_d + z_u)}
                below = {"V_v": -z_d / (z_d + z_u), "I_v": want["I_v"],
                         "I_i": -z_u / (z_d + z_u)}
            for key, function in (("V_v", tl.v_v), ("I_v", tl.i_v), ("I_i", tl.i_i)):
                def at(height):
                    return function(mode, stack, OMEGA, krho, height, z)

                case = (krho, z)
                worst.add(key, at(z), want[key], abs(want[key]), case)
                lo, hi = math.nextafter(z, -math.inf), math.nextafter(z, math.inf)
                if hi <= stack.heights[-1]:
                    worst.add(f"{key} above", at(hi), want[key], abs(want[key]), case)
                if lo >= stack.heights[0]:
                    worst.add(f"{key} below", at(lo), below[key], abs(below[key]), case)
    worst.check("test_AA_062b_equal_heights", REL, 120, case=[name, mode])


@pytest.mark.parametrize("mode", MODES)
def test_AA_062b_planes(mode):
    """V_v is exactly 0 on a `pec` plane, except at the height of the source on the bottom plane,
    where it is 1, and not 0 on a metal plane; I_v and I_i are not 0 on either; a source of current
    on a `pec` plane gives nothing elsewhere."""
    stack = EQUAL_HEIGHTS["pec, open"][0]
    closed = EQUAL_HEIGHTS["metal, pec"][0]
    for krho in (6.0, 21.0 + 9.0j, 400.0):
        for zp in (0.2 * MM, 0.4 * MM, 1.3 * MM):
            assert tl.v_v(mode, stack, OMEGA, krho, 0.0, zp) == 0
            assert abs(tl.i_v(mode, stack, OMEGA, krho, 0.0, zp)) > 0
            assert abs(tl.i_i(mode, stack, OMEGA, krho, 0.0, zp)) > 0
            assert tl.i_i(mode, stack, OMEGA, krho, zp, 0.0) == 0
        assert abs(tl.v_v(mode, stack, OMEGA, krho, 0.0, 0.0) - 1) <= REL
        assert tl.v_v(mode, closed, OMEGA, krho, 0.9 * MM, 0.2 * MM) == 0
        assert tl.v_v(mode, closed, OMEGA, krho, 0.9 * MM, 0.9 * MM) == 0
        assert tl.i_i(mode, closed, OMEGA, krho, 0.2 * MM, 0.9 * MM) == 0
        assert abs(tl.v_v(mode, closed, OMEGA, krho, 0.0, 0.2 * MM)) > 0


@pytest.mark.parametrize("function", [tl.v_v, tl.i_v, tl.i_i])
def test_AA_062b_arguments(function):
    """The mode and the heights are checked as by `v_i`."""
    stack = EQUAL_HEIGHTS["metal, pec"][0]
    with pytest.raises(ValueError, match="mode"):
        function("x", stack, OMEGA, 10.0, 0.0, 0.0)
    for z in (-1.0 * UM, 1.0 * MM, math.nan):
        with pytest.raises(ValueError, match="z"):
            function("e", stack, OMEGA, 10.0, z, 0.1 * MM)
        with pytest.raises(ValueError, match="z"):
            function("e", stack, OMEGA, 10.0, 0.1 * MM, z)


# ------------------------------------------------------------------- the kernels at two heights

UNIFORM = {
    "air": tl.Layer(1.0, 1.0, 1.0, 1.0),
    "magnetic, lossy": tl.Layer(4.3 - 0.09j, 4.3 - 0.09j, 2.0 - 0.01j, 2.0 - 0.01j),
}


@pytest.mark.parametrize("plane", [False, True])
@pytest.mark.parametrize("name", UNIFORM)
def test_AA_043_closed(name, plane):
    """G~^A_zz in a uniform isotropic medium of one or three layers: mu e^{-j k_z |z - z'|}/(2 j
    k_z); over a `pec` plane at z_1 the image is added with the same sign."""
    layer = UNIFORM[name]
    cuts = [0.3 * MM, 1.1 * MM]
    z_1 = -0.4 * MM
    ends = dict(bottom="pec", z_bottom=z_1) if plane else {}
    heights = (z_1, 0.0, 0.3 * MM, 0.9 * MM, 1.1 * MM, 7.0 * MM)
    worst = Worst()
    for stack in (tl.Stack([layer], [], **ends), tl.Stack([layer] * 3, cuts, **ends)):
        for krho in (0.02, 11.0, 25.0 + 9.0j, 300.0, 9000.0):
            with mp.workdps(DIGITS):
                exact = Exact(stack, OMEGA, krho)
                gamma = exact.media("e")[0][0]
                for z in heights:
                    for zp in heights:
                        value = mp.exp(-gamma * abs(mp.mpf(z) - mp.mpf(zp)))
                        if plane:
                            value += mp.exp(-gamma * (mp.mpf(z) + mp.mpf(zp) - 2 * mp.mpf(z_1)))
                        value *= to_mp(layer.mu_t) / (2 * gamma)
                        worst.add("G", kernels.g_a_zz_spectral(stack, OMEGA, krho, z, zp), value,
                                  abs(value), (stack.n_layers, krho, z, zp))
    worst.check("test_AA_043_closed", REL, 300, case=[name, plane])


FIELD_STACKS = {
    "pec, open": EQUAL_HEIGHTS["pec, open"][0],
    "metal, pec": EQUAL_HEIGHTS["metal, pec"][0],
    "open, open": tl.Stack([OTHER, UNIAXIAL, OTHER, AIR], [0.0, 0.3 * MM, 0.8 * MM]),
}
"""Uniaxial and magnetic layers, no two neighbours of one material."""


@pytest.mark.parametrize("name", FIELD_STACKS)
def test_AA_043_field(name):
    """The zz part of the field (28) from the potentials (58), field and source in two layers of
    different material: -j omega mu_0 G~^A_zz - (dV_v^e/dz)/(j omega eps_0 eps_z(z')) =
    k_rho^2 I_v^e/((j omega eps_0)^2 eps_z(z) eps_z(z')) (docs/derivations/vertical-averages.md
    Sec. 3); V_v^e, its slope and I_v^e from the reference."""
    stack = FIELD_STACKS[name]
    finite = [z for z in stack.heights if math.isfinite(z)]
    lows = ([finite[0] - 0.5 * MM] if stack.bottom == "halfspace" else []) + finite
    heights = [lo + 0.37 * (hi - lo) for lo, hi in zip(lows, lows[1:])]
    if stack.top == "halfspace":
        heights.append(finite[-1] + 0.4 * MM)
    worst = Worst()
    for krho in (6.0, 21.0 + 9.0j, 400.0, 6000.0):
        for z in heights:
            for zp in heights:
                m, n = stack.layer_of(z), stack.layer_of(zp)
                if m == n:
                    continue
                with mp.workdps(DIGITS):
                    exact = Exact(stack, OMEGA, krho)
                    solution = exact.field("e", "v", zp)
                    step = mp.mpf(10) ** -22
                    slope = (solution.at(mp.mpf(z) + step)[0]
                             - solution.at(mp.mpf(z) - step)[0]) / (2 * step)
                    y = 1j * exact.omega * exact.eps_0
                    eps, eps_p = (to_mp(stack.layers[k - 1].eps_z) for k in (m, n))
                    e_z = exact.krho**2 / (y**2 * eps * eps_p) * solution.at(z)[1]
                    value = -(e_z + slope / (y * eps_p)) / (1j * exact.omega * exact.mu_0)
                worst.add("G", kernels.g_a_zz_spectral(stack, OMEGA, krho, z, zp), value,
                          abs(value), (krho, z, zp))
    worst.check("test_AA_043_field", REL, 8, case=name)


@pytest.mark.parametrize("part", range(PARTS))
def test_AA_051_digits(part):
    """C~^Phi and G~^A_zz at two heights, also equal ones and heights on the planes, on the random
    stacks against 60 digits; C~^Phi on the size of its two parts."""
    worst, equal = Worst(), 0
    for stack, omega, krho, heights in random_heights(part):
        with mp.workdps(DIGITS):
            exact = Exact(stack, omega, krho)
            for z, zp in heights:
                equal += z == zp
                case = (stack.bottom, stack.top, omega, krho, z, zp)
                worst.add("C", kernels.c_phi_spectral(stack, omega, krho, z, zp),
                          *exact.c_phi(z, zp), case)
                worst.add("G", kernels.g_a_zz_spectral(stack, omega, krho, z, zp),
                          *exact.g_a_zz(z, zp), case)
    worst.check("test_AA_051_digits", REL, 1000, part=part, equal=equal)
    assert equal > 50


# ------------------------------------------------------------------- the integrals of the averages

SINGLE = {("S", w): (lambda a, _, x, w=w: _segments._s(a, w, x)) for w in (0, 1, 2)}
SINGLE |= {("R", w): (lambda a, _, x, w=w: _segments._r(a, w, x)) for w in (0, 1)}
PAIRED = {("P", p): (lambda a, b, x, p=p: _segments._p(a, b, p, x)) for p in (0, 1, 2)}
PAIRED |= {("Q", p, q): (lambda a, b, x, p=p, q=q: _segments._q(a, b, p, q, x))
           for p, q in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0))}
INTEGRALS = SINGLE | PAIRED
"""{(name, weights): function of (a, b, x)}, a and b 0 for ch, 1 for sh; S and R have a only. The
weights are those of vertical-kernels.md Sec. 7."""


def _integrated(function, x):
    """int_0^T f dt as a function of T, for functions {(k, s): factor}, the sum of factor t^k
    e^{s x t}: by parts, one power after the other."""
    out = {}
    for (k, s), factor in function.items():
        rate = s * x
        if rate == 0:
            out[k + 1, 0] = out.get((k + 1, 0), 0) + factor / (k + 1)
            continue
        term = factor / rate
        for power in range(k, -1, -1):
            out[power, s] = out.get((power, s), 0) + term
            if power == 0:
                out[0, 0] = out.get((0, 0), 0) - term
            term = -term * power / rate
    return out


def _product(one, two, power):
    out = {}
    for (k, s), f in one.items():
        for (m, r), g in two.items():
            out[k + m + power, s + r] = out.get((k + m + power, s + r), 0) + f * g
    return out


def _exact_integral(key, a, b, x):
    """The integral of Sec. 6.1 in mpmath, from its definition (150 digits: at |x| = 1e-9 the parts
    are up to 1e54 times the result)."""
    x = to_mp(x)
    up = [{(0, 1): mp.mpf(1) / 2, (0, -1): sign * mp.mpf(1) / 2} for sign in (1, -1)]
    down = [{(0, -1): mp.exp(x) / 2, (0, 1): sign * mp.exp(-x) / 2} for sign in (1, -1)]
    name, *weights = key
    if name == "Q":
        inner = _integrated(_product(up[a], {(0, 0): 1}, weights[0]), x)
        function = _product(inner, down[b], weights[1])
    elif name == "P":
        function = _product(up[a], down[b], weights[0])
    else:
        function = _product((up if name == "S" else down)[a], {(0, 0): 1}, weights[0])
    return mp.exp(-x) * sum(factor * mp.exp(s * x)
                            for (_, s), factor in _integrated(function, x).items())


@pytest.mark.parametrize("key", INTEGRALS, ids=lambda key: "".join(map(str, key)))
def test_AA_050b_integrals(key):
    """S, R, P and Q alone, from |x| = 0 to 1e6 in three directions (90 degrees: a layer without
    loss on the real axis, there to 12 only), against mpmath; exactly 0 at x = 0 for an odd number
    of sh. Some of the exact values against a double quadrature, which does not integrate by parts."""
    worst = Worst()
    with mp.workdps(150):
        for a in (0, 1):
            for b in (0, 1) if key in PAIRED else (0,):
                for size in (0.0, 1.0e-9, 0.5, 1.99, 5.0, 12.0, 100.0, 1.0e4, 1.0e6):
                    for phase in (0.0, 45.0, 90.0):
                        if phase == 90.0 and size > 12.0:
                            continue
                        x = complex(size * math.cos(math.radians(phase)),
                                    size * math.sin(math.radians(phase)))
                        got = INTEGRALS[key](a, b, x)
                        value = _exact_integral(key, a, b, x)
                        if x == 0 and a + b == 1:
                            assert got == 0 and abs(value) < 1.0e-100
                            continue
                        worst.add("integral", got, value, abs(value), (a, b, size, phase))
    if key == ("Q", 1, 1):
        x = mp.mpc(1.1, 1.3)
        functions = mp.cosh, mp.sinh
        for a in (0, 1):
            for b in (0, 1):
                direct = mp.exp(-x) * mp.quad(
                    lambda t: t * functions[b](x * (1 - t))
                    * mp.quad(lambda s: s * functions[a](x * s), [0, t]), [0, 1])
                with mp.workdps(150):
                    exact = _exact_integral(key, a, b, x)
                assert abs(direct - exact) <= 1.0e-12 * abs(exact)
    worst.check("test_AA_050b_integrals", 1.0e-13, 40 if key in SINGLE else 80, key=str(key))


@pytest.mark.parametrize("key", INTEGRALS, ids=lambda key: "".join(map(str, key)))
def test_AA_050b_threshold(key, monkeypatch):
    """The series is used just below |x| = 2, the exponentials just above; at both places the two
    ways agree, five phases of x. Each x is taken both ways, by the setting: between the two places
    themselves an integral near a zero of its own (P_cc at 90 degrees) changes by more than the
    limit."""
    used = []
    series = _segments._series
    monkeypatch.setattr(_segments, "_series",
                        lambda x, coefficient: used.append(x) or series(x, coefficient))
    worst = Worst()
    for degrees in (0.0, 22.5, 45.0, 67.5, 90.0):
        turn = complex(math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))
        for a in (0, 1):
            for b in (0, 1) if key in PAIRED else (0,):
                for x, by_series in ((2.0 * (1.0 - 1.0e-15) * turn, True),
                                     (2.0 * (1.0 + 1.0e-15) * turn, False)):
                    monkeypatch.setattr(_segments, "SERIES_BELOW", 2.0)
                    used.clear()
                    one = INTEGRALS[key](a, b, x)
                    assert used == ([x] if by_series else [])
                    monkeypatch.setattr(_segments, "SERIES_BELOW", 1.9 if by_series else 2.1)
                    two = INTEGRALS[key](a, b, x)
                    assert used == [x]
                    worst.add("integral", one, two, abs(two), (a, b, degrees, by_series))
    worst.check("test_AA_050b_threshold", 1.0e-14, 20, key=str(key))


def test_AA_050b_settings():
    """The defaults of the two settings (D175)."""
    assert (_segments.SERIES_BELOW, _segments.SERIES_STOP) == (2.0, 1.0e-17)


def test_AA_050b_series_guard(monkeypatch):
    """A series that does not end is an error, not a loop."""
    monkeypatch.setattr(_segments, "SERIES_BELOW", 100.0)
    with pytest.raises(RuntimeError, match="series"):
        _segments._s(0, 0, 60.0 + 0.0j)


# ------------------------------------------------------------------- the averages


def _kind(stack, field, source):
    """The kinds of pairs that WP-13a Sec. 6 asks for."""
    levels = [not isinstance(one, tuple) for one in (field, source)]
    if field == source:
        return "one level" if levels[0] else "same segment"
    if all(levels):
        return "two levels"
    if any(levels):
        level, segment = (field, source) if levels[0] else (source, field)
        where = "at an end" if level in segment else "elsewhere"
        return f"{'field' if levels[0] else 'source'} level {where}"
    low, high = sorted((field, source))
    if low[1] == high[0]:
        return "touching"
    apart = stack.layer_of(high[0]) - stack.layer_of(low[0])
    return "layers between" if apart > 1 else "apart"


def _digits(test, part, name, function, value_of, weights_of):
    """One average on the random stacks of a part against 60 digits. Every kind of pair and every
    weight must have been compared often."""
    worst, kinds, weights = Worst(), {}, {}
    for stack, omega, krho, places in random_points(part):
        with mp.workdps(DIGITS):
            exact = Exact(stack, omega, krho)
            for field, source, w, v in places:
                used = weights_of(w, v)
                kind = _kind(stack, field, source)
                kinds[kind] = kinds.get(kind, 0) + 1
                if isinstance(field, tuple) and isinstance(source, tuple):
                    weights[used] = weights.get(used, 0) + 1
                worst.add(name, function(stack, omega, krho, field, source, *used),
                          *value_of(exact, field, source, *used),
                          (stack.bottom, stack.top, omega, krho, field, source, used))
    worst.check(test, REL, 1200, part=part, kinds=kinds, weights=str(weights))
    assert set(kinds) == {"same segment", "touching", "apart", "layers between", "one level",
                          "two levels", "field level at an end", "field level elsewhere",
                          "source level at an end", "source level elsewhere"}
    assert min(kinds.values()) >= 15 and min(weights.values()) >= 100
    return weights


@pytest.mark.parametrize("part", range(PARTS))
def test_AA_050b_digits(part):
    """<K~^Phi> against 60 digits, on the size of its two parts."""
    _digits("test_AA_050b_digits", part, "K", kernels.k_phi_average, Exact.k_phi,
            lambda w, v: ())


@pytest.mark.parametrize("part", range(PARTS))
def test_AA_051a_digits(part):
    """<C~^Phi> with both source weights against 60 digits, on the size of its two parts, which is
    that of W, without the 1 V of the source."""
    weights = _digits("test_AA_051a_digits", part, "C", kernels.c_phi_average, Exact.c_phi,
                      lambda w, v: (v,))
    assert len(weights) == 2


@pytest.mark.parametrize("part", range(PARTS))
def test_AA_043a_digits(part):
    """<G~^A_zz> with the four pairs of weights against 60 digits, relative."""
    weights = _digits("test_AA_043a_digits", part, "G", kernels.g_a_zz_average, Exact.g_a_zz,
                      lambda w, v: (w, v))
    assert len(weights) == 4


THIN = {
    # layers of 1 um to 20 um; next to a plane below Z_d/(Z_d + Z_u) is small
    "pec, open": tl.Stack([UNIAXIAL, OTHER, UNIAXIAL, OTHER, AIR],
                          [1.0 * UM, 2.0 * UM, 4.0 * UM, 20.0 * UM], "pec", z_bottom=0.0),
    "open, pec": tl.Stack([AIR, OTHER, UNIAXIAL, OTHER], [0.0, 1.0 * UM, 3.0 * UM], "halfspace",
                          "pec", z_top=4.0 * UM),
    "metal, open": tl.Stack([OTHER, UNIAXIAL, AIR], [1.0 * UM, 3.0 * UM], "metal", z_bottom=0.0,
                            ground=GROUND),
}


@pytest.mark.parametrize("f", [1.0e5, 1.0e9])
@pytest.mark.parametrize("name", THIN)
def test_AA_051a_digits_thin(name, f):
    """The three averages on layers of a few um from 0.1 MHz on, every segment (each layer is cut
    in two) with every other, through all layers between, every height as a level, all weights. W is
    1e-5 V and less next to a plane below: the 1 V of the source must not be subtracted from V_v."""
    stack, omega = THIN[name], 2.0 * math.pi * f
    k_0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    cuts = [z for z in stack.heights if math.isfinite(z)]
    cuts = sorted(cuts + [lo + 0.4 * (hi - lo) for lo, hi in zip(cuts, cuts[1:])])
    if stack.bottom == "halfspace":
        cuts.insert(0, cuts[0] - 5.0 * UM)
    if stack.top == "halfspace":
        cuts.append(cuts[-1] + 5.0 * UM)
    segments = list(zip(cuts, cuts[1:]))
    worst, least = Worst(), 1.0
    for krho in (complex(0.7 * k_0, 0.4 * k_0), 30.0 * k_0, 2.0e4):
        with mp.workdps(DIGITS):
            exact = Exact(stack, omega, krho)
            for field in segments + cuts:
                for source in segments + cuts:
                    if _kind(stack, field, source) == "one level":
                        continue
                    case = (krho, field, source)
                    args = stack, omega, krho, field, source
                    worst.add("K", kernels.k_phi_average(*args), *exact.k_phi(field, source), case)
                    for v in (0, 1) if isinstance(source, tuple) else (0,):
                        worst.add(f"C, v = {v}", kernels.c_phi_average(*args, v),
                                  *exact.c_phi(field, source, v), case)
                        least = min(least, *(float(abs(exact.w(mode, field, source, v))) or 1.0
                                             for mode in MODES))
                        for w in (0, 1) if isinstance(field, tuple) else (0,):
                            worst.add(f"G, w = {w}, v = {v}",
                                      kernels.g_a_zz_average(*args, w, v),
                                      *exact.g_a_zz(field, source, w, v), case)
    worst.check("test_AA_051a_digits_thin", REL, 1000, case=[name, f], least_w=least)
    assert least < 1.0e-5 or stack.bottom == "halfspace"


@pytest.mark.parametrize("part", range(2))
def test_AA_051a_field(part):
    """The uz part of the field (28) from the potentials (58), averaged over a source segment (a,
    b): [K~^Phi(b) - K~^Phi(a)]/l - <C~^Phi> = <V_v^e>/eps_z(z') (docs/derivations/vertical-averages.md
    (3)), the field at a level or over a segment, on the random stacks; V_v^e from the reference.
    In units of the right side plus the sizes of the three parts of the left side."""
    worst = Worst()
    for stack, omega, krho, places in random_points(part):
        with mp.workdps(DIGITS):
            exact = Exact(stack, omega, krho)
            for field, source, _, _ in places[:PAIRS // 2]:
                if not isinstance(source, tuple):
                    continue
                at_a, at_b = (kernels.k_phi_average(stack, omega, krho, field, z) for z in source)
                length = source[1] - source[0]
                got = (at_b - at_a) / length - kernels.c_phi_average(stack, omega, krho, field,
                                                                     source)
                eps_z = to_mp(stack.layers[stack.layer_of(source[0]) - 1].eps_z)
                value = exact.over("e", "v", field, source, 0, 0)[0] / eps_z
                size = abs(value) + exact.c_phi(field, source)[1] + sum(
                    exact.k_phi(field, z)[1] for z in source) / length
                worst.add("field", got, value, size, (stack.bottom, stack.top, omega, krho, field,
                                                      source))
    worst.check("test_AA_051a_field", REL, 400, part=part)


ISOTROPIC = tl.Layer(4.3 - 0.09j, 4.3 - 0.09j, 2.0 - 0.01j, 2.0 - 0.01j)
ZERO_CUTS = (0.0, 0.3 * MM, 0.8 * MM, 1.0 * MM)
ENDS = {
    "open": {},
    "pec, open": dict(bottom="pec", z_bottom=0.0),
    "open, pec": dict(top="pec", z_top=1.0 * MM),
    "pec, pec": dict(bottom="pec", z_bottom=0.0, top="pec", z_top=1.0 * MM),
    "metal, open": dict(bottom="metal", z_bottom=0.0, ground=GROUND),
}


def _c_values(stack, krho):
    """[(C~^Phi, (field, source, source weight))]: the averages over all pairs of the segments
    between ZERO_CUTS and some levels, no level inside the segment it is paired with, and the point
    kernel at the lower ends of the segments and the levels."""
    segments = list(zip(ZERO_CUTS, ZERO_CUTS[1:]))
    fields, sources = segments + [0.0, 0.3 * MM, 0.9 * MM], segments + [0.1 * MM, 0.8 * MM]
    out = []
    for field in fields:
        for source in sources:
            z, zp = (one[0] if isinstance(one, tuple) else one for one in (field, source))
            out.append((kernels.c_phi_spectral(stack, OMEGA, krho, z, zp), (z, zp, 0)))
            if any(isinstance(one, tuple) and not isinstance(other, tuple)
                   and one[0] < other < one[1]
                   for one, other in ((field, source), (source, field))):
                continue
            for v in (0, 1) if isinstance(source, tuple) else (0,):
                out.append((kernels.c_phi_average(stack, OMEGA, krho, field, source, v),
                            (field, source, v)))
    return out


@pytest.mark.parametrize("krho", [7.0 + 5.0j, 900.0])
@pytest.mark.parametrize("ends", ["open", "pec, open", "open, pec", "pec, pec"])
@pytest.mark.parametrize("layer", [AIR, ISOTROPIC], ids=["air", "magnetic"])
def test_AA_051a_zero(layer, ends, krho):
    """C~^Phi and its averages are exactly 0 in one isotropic material without a metal end, in one
    layer or cut into three."""
    inner = list(ZERO_CUTS[1:-1])
    for stack in (tl.Stack([layer], [], **ENDS[ends]), tl.Stack([layer] * 3, inner, **ENDS[ends])):
        values = _c_values(stack, krho)
        assert len(values) > 30
        assert all(value == 0 for value, _ in values)


def _changed(layer, names, by=1.0e-3):
    return tl.Layer(*(getattr(layer, name) * (1.0 + by * (name in names))
                      for name in ("eps_t", "eps_z", "mu_t", "mu_z")))


NOT_ZERO = {
    "metal, one layer": tl.Stack([AIR], [], **ENDS["metal, open"]),
    "metal, three layers": tl.Stack([ISOTROPIC] * 3, list(ZERO_CUTS[1:-1]), **ENDS["metal, open"]),
    "uniaxial": tl.Stack([_changed(AIR, ("eps_t",), 2.0)], [], **ENDS["pec, open"]),
    "mu_t not mu_z": tl.Stack([_changed(AIR, ("mu_t",), 1.0)], [], **ENDS["pec, open"]),
    "equal eps, two mu": tl.Stack([ISOTROPIC, _changed(ISOTROPIC, ("mu_t", "mu_z"), 0.5)],
                                  [0.3 * MM]),
}
"""Stacks in which the rule of the exact 0 must not hold."""
NOT_ZERO |= {
    f"layer {k} with other {' '.join(names)}": tl.Stack(
        [_changed(ISOTROPIC, names) if n == k else ISOTROPIC for n in range(3)],
        list(ZERO_CUTS[1:-1]), **ENDS["pec, open"])
    for k in range(3) for names in (("eps_t", "eps_z"), ("mu_t", "mu_z"), ("eps_t",), ("eps_z",),
                                    ("mu_t",), ("mu_z",))}


@pytest.mark.parametrize("name", NOT_ZERO)
def test_AA_051a_not_zero(name):
    """The rule of the exact 0 looks at every layer, at eps and mu, t and z, and at a metal end: in
    these stacks C~^Phi is not 0, but what the reference has, far above rounding for some pair."""
    stack = NOT_ZERO[name]
    worst, largest = Worst(), 0.0
    for krho in (7.0 + 5.0j, 900.0):
        with mp.workdps(DIGITS):
            exact = Exact(stack, OMEGA, krho)
            for got, (field, source, v) in _c_values(stack, krho):
                value, size = exact.c_phi(field, source, v)
                worst.add("C", got, value, size, (krho, field, source, v))
                if size > LEAST:
                    largest = max(largest, float(abs(got) / size))
    worst.check("test_AA_051a_not_zero", REL, 30, case=name, largest=largest)
    assert largest > 1.0e-6


# ------------------------------------------------------------------- averages against each other

TOP_AIR = 2.0 * MM
SPLIT = {
    # (stack, the same with one layer cut into two of the same material)
    "uniaxial": (tl.Stack([OTHER, UNIAXIAL, AIR], [0.4 * MM, 1.2 * MM], "pec", z_bottom=0.0),
                 tl.Stack([OTHER, UNIAXIAL, UNIAXIAL, AIR], [0.4 * MM, 0.7 * MM, 1.2 * MM], "pec",
                          z_bottom=0.0)),
    "isotropic, covered": (tl.Stack([ISOTROPIC, UNIAXIAL], [0.7 * MM], "metal", "pec",
                                    z_bottom=0.0, z_top=TOP_AIR, ground=GROUND),
                           tl.Stack([ISOTROPIC, ISOTROPIC, UNIAXIAL], [0.4 * MM, 0.7 * MM],
                                    "metal", "pec", z_bottom=0.0, z_top=TOP_AIR, ground=GROUND)),
}
SPLIT_CUTS = (0.0, 0.4 * MM, 0.7 * MM, 1.2 * MM, TOP_AIR)
KRHO = (7.0 + 5.0j, 60.0, 900.0, 2.0e4)


def _averages(stack, krho, field, source, w, v, omega=OMEGA):
    """{name: average} of the three kernels."""
    args = stack, omega, krho, field, source
    return {"K": kernels.k_phi_average(*args), "C": kernels.c_phi_average(*args, v),
            "G": kernels.g_a_zz_average(*args, w, v)}


def _exact_averages(stack, krho, field, source, w, v, omega=OMEGA):
    """{name: (value, size)} from the reference."""
    with mp.workdps(DIGITS):
        exact = Exact(stack, omega, krho)
        return {name: tuple(float(abs(x)) if k else complex(x) for k, x in enumerate(pair))
                for name, pair in (("K", exact.k_phi(field, source)),
                                   ("C", exact.c_phi(field, source, v)),
                                   ("G", exact.g_a_zz(field, source, w, v)))}


@pytest.mark.parametrize("name", SPLIT)
def test_AA_043a_split(name):
    """A layer cut into two of the same material changes none of the three averages, for all pairs
    of segments and all weights, also where the cut lies between the two or at an end of one."""
    whole, cut = SPLIT[name]
    segments = [one for one in zip(SPLIT_CUTS, SPLIT_CUTS[1:])]
    worst = Worst()
    for krho in KRHO:
        for field in segments:
            for source in segments:
                for w, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    sizes = _exact_averages(whole, krho, field, source, w, v)
                    one, two = (_averages(stack, krho, field, source, w, v)
                                for stack in (whole, cut))
                    for key, (_, size) in sizes.items():
                        worst.add(key, two[key], one[key], size, (krho, field, source, w, v))
    worst.check("test_AA_043a_split", REL, 500, case=name)


def _halves(segment):
    """[(part of the length, half)] of a segment, not cut in the middle; a level is one piece."""
    if not isinstance(segment, tuple):
        return [(1.0, segment)]
    low, high = segment
    middle = low + 0.3 * (high - low)
    return [((middle - low) / (high - low), (low, middle)),
            ((high - middle) / (high - low), (middle, high))]


@pytest.mark.parametrize("cut", ["field", "source", "both"])
def test_AA_043a_halves(cut):
    """The averages over two parts of a segment, weights 0, each times its part of the length, add
    up to the average over the whole; a segment with itself is cut on both sides."""
    stack = SPLIT["uniaxial"][0]
    places = [(0.0, 0.4 * MM), (0.5 * MM, 1.1 * MM), (1.2 * MM, 1.9 * MM)]
    places += [0.45 * MM] if cut != "both" else []
    worst = Worst()
    for krho in KRHO:
        for field in places:
            for source in places:
                if (field == source) != (cut == "both"):
                    continue
                fields = _halves(field) if cut != "source" else [(1.0, field)]
                sources = _halves(source) if cut != "field" else [(1.0, source)]
                total = dict.fromkeys("KCG", 0j)
                for f_part, one in fields:
                    for s_part, two in sources:
                        for key, value in _averages(stack, krho, one, two, 0, 0).items():
                            total[key] += f_part * s_part * value
                whole = _averages(stack, krho, field, source, 0, 0)
                for key, (_, size) in _exact_averages(stack, krho, field, source, 0, 0).items():
                    worst.add(key, total[key], whole[key], size, (krho, field, source))
    worst.check("test_AA_043a_halves", REL, 36, case=cut)


def test_AA_043a_lid():
    """A `pec` lid 0.5 m above a board in air changes nothing at 5 GHz for |k_rho| of 1.5 k_max and
    more: the three averages are those of the open stack."""
    omega = 2.0 * math.pi * 5.0e9
    layers, cuts = [UNIAXIAL, OTHER, AIR], [0.5 * MM, 1.3 * MM]
    opened = tl.Stack(layers, cuts, "pec", z_bottom=0.0)
    closed = tl.Stack(layers, cuts, "pec", "pec", z_bottom=0.0, z_top=1.3 * MM + 0.5)
    k_max = omega * math.sqrt(tl.MU_0 * tl.EPS_0) * max(
        math.sqrt(max(abs(one.eps_t), abs(one.eps_z)) * max(abs(one.mu_t), abs(one.mu_z)))
        for one in layers)
    places = [(0.0, 0.5 * MM), (0.5 * MM, 0.9 * MM), (0.9 * MM, 1.3 * MM), (1.3 * MM, 3.0 * MM),
              1.3 * MM, 0.5 * MM]
    worst = Worst()
    for krho in (1.5 * k_max, complex(1.5, 0.2) * k_max, 4.0 * k_max, 40.0 * k_max):
        for field in places:
            for source in places:
                if not (isinstance(field, tuple) or isinstance(source, tuple)):
                    continue
                for w, v in ((0, 0), (1, 1)):
                    w = w if isinstance(field, tuple) else 0
                    v = v if isinstance(source, tuple) else 0
                    sizes = _exact_averages(opened, krho, field, source, w, v, omega)
                    one, two = (_averages(stack, krho, field, source, w, v, omega)
                                for stack in (opened, closed))
                    for key, (_, size) in sizes.items():
                        worst.add(key, two[key], one[key], size, (krho, field, source, w, v))
    worst.check("test_AA_043a_lid", REL, 500)


def _large_k_errors(krho):
    """{case: error} of k_rho^2 times the averages against their limits for large k_rho
    (vertical-kernels.md Sec. 8), relative; C~^Phi, whose limit is 0, in units of k_0^2 |mu_t|."""
    stack = tl.Stack([UNIAXIAL, OTHER, AIR], [0.4 * MM, 0.5 * MM], "pec", z_bottom=0.0)
    k_0 = OMEGA * math.sqrt(tl.MU_0 * tl.EPS_0)

    def root(layer):
        return cmath.sqrt(layer.eps_t * layer.eps_z)

    out = {}
    segments = [(UNIAXIAL, (0.0, 0.05 * MM)), (UNIAXIAL, (0.1 * MM, 0.4 * MM)),
                (OTHER, (0.4 * MM, 0.5 * MM)), (AIR, (0.5 * MM, 1.5 * MM))]
    for layer, one in segments:
        length = one[1] - one[0]
        value = krho**2 * kernels.k_phi_average(stack, OMEGA, krho, one, one)
        out["K", one] = abs(value * layer.eps_t * length - 1.0)
        for w in (0, 1):
            for v in (0, 1):
                value = krho**2 * kernels.g_a_zz_average(stack, OMEGA, krho, one, one, w, v)
                out["G", one, w, v] = abs(value * (w + v + 1) * length / layer.mu_t - 1.0)
    levels = [(0.1 * MM, UNIAXIAL, UNIAXIAL, segments[1:2]),
              (0.4 * MM, UNIAXIAL, OTHER, segments[1:3]),
              (0.5 * MM, OTHER, AIR, segments[2:4])]
    for level, below, above, touching in levels:
        c_s = 2.0 / (root(below) + root(above))
        for layer, one in touching:
            want = c_s / (2.0 * (one[1] - one[0]) * cmath.sqrt(layer.eps_t / layer.eps_z))
            for field, source in ((level, one), (one, level)):
                value = krho**2 * kernels.k_phi_average(stack, OMEGA, krho, field, source)
                out["K", field, source] = abs(value / want - 1.0)
    places = [one for _, one in segments] + [level for level, *_ in levels]
    for field in places:
        for source in places:
            if not (isinstance(field, tuple) or isinstance(source, tuple)):
                continue  # between two levels C~^Phi has other limits
            for v in (0, 1) if isinstance(source, tuple) else (0,):
                if any(isinstance(a, tuple) and not isinstance(b, tuple) and a[0] < b < a[1]
                       for a, b in ((field, source), (source, field))):
                    continue
                mu_t = stack.layers[stack.layer_of(source[0] if isinstance(source, tuple)
                                                   else source) - 1].mu_t
                value = krho**2 * kernels.c_phi_average(stack, OMEGA, krho, field, source, v)
                out["C", field, source, v] = abs(value) / (k_0**2 * abs(mu_t))
    return out


def test_AA_050b_large_k():
    """k_rho^2 times the averages tends to the constants of vertical-kernels.md Sec. 8, uniaxial
    magnetic layers, segments of 50 um and more: from k_rho = 1e6 to 1e7 1/m the error falls at
    least 5 times, or it is below 1e-10."""
    first, second = _large_k_errors(1.0e6), _large_k_errors(1.0e7)
    print("R7LOG " + json.dumps({"test": "test_AA_050b_large_k", "1e6": max(first.values()),
                                 "1e7": max(second.values()), "compared": len(first)}))
    assert len(first) > 60
    bad = {case: (one, second[case]) for case, one in first.items()
           if not (second[case] <= one / 5.0 or second[case] <= 1.0e-10)}
    assert not bad
    assert max(second.values()) < 0.1


# ------------------------------------------------------------------- the arguments

AVERAGES = {
    "k_phi_average": kernels.k_phi_average,
    "c_phi_average": kernels.c_phi_average,
    "g_a_zz_average": kernels.g_a_zz_average,
}
BOARD = tl.Stack([AIR, AIR], [0.5 * MM], "pec", "pec", z_bottom=0.0, z_top=1.0 * MM)
"""One material: C~^Phi is 0 here, but only after the checks."""
GOOD = (0.1 * MM, 0.2 * MM)
BAD_SEGMENTS = {
    "upside down": (0.2 * MM, 0.1 * MM),
    "no length": (0.2 * MM, 0.2 * MM),
    "nan below": (math.nan, 0.2 * MM),
    "nan above": (0.1 * MM, math.nan),
    "infinite": (0.6 * MM, math.inf),
    "level nan": math.nan,
    "level infinite": -math.inf,
    "below the stack": (-0.1 * MM, 0.2 * MM),
    "above the stack": (0.7 * MM, 1.1 * MM),
    "level below the stack": -0.1 * MM,
    "level above the stack": 1.1 * MM,
    "two layers": (0.4 * MM, 0.6 * MM),
    "three heights": (0.1 * MM, 0.2 * MM, 0.3 * MM),
    "no number": ("a", 0.2 * MM),
    "none": None,
}


@pytest.mark.parametrize("place", ["field", "source"])
@pytest.mark.parametrize("bad", BAD_SEGMENTS)
@pytest.mark.parametrize("name", AVERAGES)
def test_AA_050b_arguments(name, bad, place):
    """A segment that is not one is refused, by name and with its value (WP-13a Sec. 4a)."""
    segment = BAD_SEGMENTS[bad]
    given = {"field": GOOD, "source": GOOD} | {place: segment}
    with pytest.raises(ValueError, match=place) as error:
        AVERAGES[name](BOARD, OMEGA, 10.0, given["field"], given["source"])
    assert repr(segment) in str(error.value)


@pytest.mark.parametrize("name", AVERAGES)
def test_AA_050b_arguments_pair(name):
    """Two segments that overlap without being equal, and a level inside a segment, are refused; the
    text has both. Equal ones, touching ones and a level at an end are taken, also the level on the
    upper end of a layer, which belongs to the next one."""
    function = AVERAGES[name]
    inside = (0.12 * MM, 0.15 * MM)
    for field, source in ((GOOD, (0.15 * MM, 0.3 * MM)), ((0.15 * MM, 0.3 * MM), GOOD),
                          (GOOD, inside), (inside, GOOD), (GOOD, 0.15 * MM), (0.15 * MM, GOOD),
                          (GOOD, (0.1 * MM, math.nextafter(0.2 * MM, 1.0)))):
        with pytest.raises(ValueError, match="field.*source") as error:
            function(BOARD, OMEGA, 10.0, field, source)
        assert repr(field) in str(error.value) and repr(source) in str(error.value)
    for field, source in ((GOOD, GOOD), (list(GOOD), GOOD), (GOOD, (0.2 * MM, 0.5 * MM)),
                          (GOOD, 0.1 * MM), (0.2 * MM, GOOD), ((0.2 * MM, 0.5 * MM), 0.5 * MM),
                          ((0.5 * MM, 1.0 * MM), (0.0, 0.5 * MM)), (0.5 * MM, 0.5 * MM)):
        assert cmath.isfinite(function(BOARD, OMEGA, 10.0, field, source))


@pytest.mark.parametrize("weight", [2, -1, 0.5, math.nan])
def test_AA_050b_arguments_weights(weight):
    """A weight is 0 or 1, and 0 for a level."""
    with pytest.raises(ValueError, match="source.*weight"):
        kernels.c_phi_average(BOARD, OMEGA, 10.0, GOOD, GOOD, weight)
    with pytest.raises(ValueError, match="field.*weight"):
        kernels.g_a_zz_average(BOARD, OMEGA, 10.0, GOOD, GOOD, weight, 0)
    with pytest.raises(ValueError, match="source.*weight"):
        kernels.g_a_zz_average(BOARD, OMEGA, 10.0, GOOD, GOOD, 0, weight)
    with pytest.raises(ValueError, match="source.*level"):
        kernels.c_phi_average(BOARD, OMEGA, 10.0, GOOD, 0.3 * MM, 1)
    with pytest.raises(ValueError, match="field.*level"):
        kernels.g_a_zz_average(BOARD, OMEGA, 10.0, 0.3 * MM, GOOD, 1, 1)
    with pytest.raises(ValueError, match="source.*level"):
        kernels.g_a_zz_average(BOARD, OMEGA, 10.0, GOOD, 0.3 * MM, 1, 1)


@pytest.mark.parametrize("krho", [0.0, 0j, 0.9e-150])
@pytest.mark.parametrize("function", [kernels.c_phi_spectral, kernels.g_a_zz_spectral,
                                      *AVERAGES.values()])
def test_AA_050b_arguments_krho(function, krho):
    """|k_rho| below the floor of D11 is refused by every kernel, also where C~^Phi is 0; at the
    floor the kernels answer."""
    with pytest.raises(ValueError, match="k_rho"):
        function(BOARD, OMEGA, krho, 0.1 * MM, 0.3 * MM)
    assert cmath.isfinite(function(BOARD, OMEGA, 1.0e-150, 0.1 * MM, 0.3 * MM))


def test_AA_050b_planes():
    """<K~^Phi> with a level on a `pec` plane, field or source, and <C~^Phi> with the field level
    there are exactly 0; not with a source level there, nor on a metal plane, nor for a segment that
    ends on the plane."""
    stack = tl.Stack([UNIAXIAL, OTHER], [0.4 * MM], "pec", "pec", z_bottom=0.0, z_top=1.0 * MM)
    metal = EQUAL_HEIGHTS["metal, pec"][0]
    segment, other = (0.1 * MM, 0.4 * MM), (0.4 * MM, 0.7 * MM)
    for plane in (0.0, 1.0 * MM):
        for one in (segment, other, 0.2 * MM, plane):
            args = stack, OMEGA, 30.0
            assert kernels.k_phi_average(*args, plane, one) == 0
            assert kernels.k_phi_average(*args, one, plane) == 0
            assert kernels.c_phi_average(*args, plane, one) == 0
            if one != plane:
                assert abs(kernels.c_phi_average(*args, one, plane)) > 0
    assert abs(kernels.k_phi_average(metal, OMEGA, 30.0, 0.0, other)) > 0
    assert abs(kernels.k_phi_average(metal, OMEGA, 30.0, other, 0.0)) > 0
    assert abs(kernels.c_phi_average(metal, OMEGA, 30.0, 0.0, other)) > 0
    assert abs(kernels.k_phi_average(stack, OMEGA, 30.0, (0.0, 0.1 * MM), segment)) > 0


def test_AA_050b_nan():
    """A nan in k_rho is passed on, as by `v_i`; no error, no endless series."""
    for function in AVERAGES.values():
        assert cmath.isnan(function(EQUAL_HEIGHTS["pec, open"][0], OMEGA, math.nan, GOOD, GOOD))
