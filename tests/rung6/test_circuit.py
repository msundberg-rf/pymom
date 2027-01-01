"""Rung 6, WP-09b-2: the mesh, the ports and the feed lines of a circuit from its metal outlines
(AK-005g).

Oracles and tolerances: WP-09b-2 Sec. 6 and AK-005g: geometry `==`
on the grid integers, Z_D of a drawn strip against its own check line 2 (D143). The cells, offsets
and lengths of the hand cases were worked out by hand from spec/algorithms/meshing.md Sec. 4, 8;
the moves of metal edges come from the reference of test_mesher.py (quadrature, mpmath).

Outlines are written in um, results compared in grid steps (nm on the default grid). `drawing` puts
a case along x or y, ports at its low or high end, from one description (u along, v across).
"""

import dataclasses
import json
import math
import random
from fractions import Fraction

import numpy as np
import pytest
import test_deembed_procedure as P
import test_mesher as T
import test_mom as M
from test_port_impedance import TAU_REDUCED

from pymom import deembed as D
from pymom import circuit, mesher, mom, ports, tl
from pymom.circuit import CircuitMesh, LineEnd, mesh_circuit
from pymom.deembed import FeedLine
from pymom.ports import FilamentPort

REL_CHECK_LINE = 1.0e-10
"""Tolerance of `test_AK_005g_check_line`: Z_D of a drawn strip of length 2 L against that of check
line 2 of its own calibration, max |Z - Z_ref| / max |Z_ref|.

Decision: D143
"""
G = 10**9
Z = M.Z_SP
"""The level of the metal: 0.8 mm above the ground plane."""
F_MAX = 5.0e9
DIRECTIONS = ("+x", "-x", "+y", "-y")


def log(test, **extra):
    print("R6LOG " + json.dumps({"test": test, **extra}, default=str))


# ===================================================================== helpers


def drawing(direction, *boxes, z=Z):
    """Rectangles (u0, v0, u1, v1) in um, u along the feed line into the circuit from the port, v
    across, ascending along +x or +y, as `metal` for a port of that direction."""
    metal = []
    for u0, v0, u1, v1 in boxes:
        if direction[0] == "-":
            u0, u1 = -u1, -u0
        metal.append(T.rect(*((u0, v0, u1, v1) if direction[1] == "x" else (v0, u0, v1, u1)), z=z))
    return metal


def point(direction, u, v, **fields):
    """A `LineEnd` at (u, v) in um, as `drawing`."""
    u = -u if direction[0] == "-" else u
    x, y = T.um([(u, v) if direction[1] == "x" else (v, u)])[0]
    return LineEnd(x, y, fields.pop("z", Z), 0.0, **fields)


def steps_of(values):
    """Lengths in m as grid steps, exact ones only."""
    ints = tuple(round(v * G) for v in values)
    assert tuple(k / G for k in ints) == tuple(values)
    return ints


def seen(feed):
    """What a feed line on the default grid holds, in grid steps: (direction, W, N, Delta, along,
    across, offsets), along and across the port point."""
    along, across = steps_of((feed.port.x, feed.port.y))
    if feed.direction[1] == "y":
        along, across = across, along
    width, delta = steps_of((feed.width, feed.cell_length))
    assert feed.cells_across == len(feed.across) - 1
    return feed.direction, width, feed.length_cells, delta, along, across, steps_of(feed.across)


def cell_set(us, vs, axis):
    """The cells between the lines us (along) and vs (across) of a line along `axis`."""
    return {(u0, v0, u1, v1, Z) if axis == "x" else (v0, u0, v1, u1, Z)
            for u0, u1 in zip(us, us[1:]) for v0, v1 in zip(vs, vs[1:])}


def side_box(feed, rows, delta):
    """The rectangle of a feed line in m, (outline, two fixed pieces), from its port point in grid
    steps: written here for `mesh_outlines` alone, by meshing.md Sec. 8 items 2, 3."""
    direction, width, _, _, along, across, _ = seen(feed)
    sign = 1 if direction[0] == "+" else -1
    end = along - sign * delta // 2
    plane = end + sign * rows * delta
    low = across - width // 2
    u0, u1 = sorted((end, plane))
    axis = direction[1]
    box = (u0, low, u1, low + width) if axis == "x" else (low, u0, low + width, u1)
    return T.steps(*box, z=Z), [(axis, u / G, low / G, (low + width) / G, Z) for u in (u0, u1)]


# ===================================================================== the strip


STRIP_U = (3100, 13400)
STRIP_V = (-2300, -700)
"""A strip of 10.3 mm x 1.6 mm off the origin, um. L = 8.2 mm at h = 0.8 mm:
N = ceil(10.25) = 11, L / 22 = 372727.27..., Delta = 2 * 372728 = 745456, N Delta = 8200016."""
STRIP_FEEDS = ((11, 745456, 3100000 - 8200016, 3100000 - 8200016 + 372728),
               (11, 745456, 13400000 + 8200016, 13400000 + 8200016 - 372728))
"""N, Delta, outer end, port point along the line, of the low and the high end, grid steps."""
STRIP_LINES = {0: (0, 800, 1600), 1: (0, 800, 1600), 2: (0, 160, 800, 1440, 1600)}
"""The lines across, um from the drawn low side: a = 0.8 mm, cut at 0.2 a at step 2."""


@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("step", [0, 1, 2])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_AK_005g_strip(axis, step, shift):
    """A strip whose length is no multiple of H, drawn as one polygon and as two side by side:
    all cells, the planes at the drawn ends, the outer ends, the port points, Delta, N, W and the
    offsets by hand. The point given need not be the middle of the line end."""
    lines = STRIP_LINES[step]
    move = 0
    if shift:
        move = T.reference_move(lines, True, True)
        if step < 2:
            assert move == round(1600000 * T.ONE_CELL) == 96338
    low, high = -2300000 - move, -700000 + move
    vs = [round(low + Fraction(v, 1600) * (high - low)) for v in lines]
    (rows, delta, first_end, first_port), (_, _, last_end, last_port) = STRIP_FEEDS
    us = [first_end + k * delta for k in range(rows + 1)]
    assert us[-1] == 3100000
    us += [round(3100000 + Fraction(k, 13) * 10300000) for k in range(1, 14)]  # ceil(12.875) = 13
    us += [last_end - k * delta for k in range(rows - 1, -1, -1)]
    offsets = tuple(v + 1500000 for v in vs)
    if step < 2:
        assert offsets == (-800000 - move, 0, 800000 + move)
    elif not shift:
        assert offsets == (-800000, -640000, 0, 640000, 800000)

    whole = [(STRIP_U[0], STRIP_V[0], STRIP_U[1], STRIP_V[1])]
    halves = [(STRIP_U[0], -2300, STRIP_U[1], -1600), (STRIP_U[0], -1600, STRIP_U[1], -700)]
    results = []
    for boxes in (whole, halves):
        for v in (-1600, -1000):  # -1600: where the two polygons touch
            given = [point("+" + axis, STRIP_U[0], v, length=8.2e-3),
                     point("+" + axis, STRIP_U[1], v, length=8.2e-3)]
            result = mesh_circuit(drawing("+" + axis, *boxes), given, M.SP, F_MAX, 0.8e-3, step,
                                  shift=shift)
            assert isinstance(result, CircuitMesh)
            assert set(T.cells_of(result.mesh)) == cell_set(us, vs, axis)
            assert len(result.mesh.cells) == (len(us) - 1) * (len(vs) - 1)
            low_feed, high_feed = result.feeds
            assert seen(low_feed) == ("+" + axis, 1600000, 11, 745456, first_port, -1500000,
                                      offsets)
            assert seen(high_feed) == ("-" + axis, 1600000, 11, 745456, last_port, -1500000,
                                       offsets)
            assert result.ports == (low_feed.port, high_feed.port)
            for feed, plane, end in ((low_feed, 3100000, first_end),
                                     (high_feed, 13400000, last_end)):
                line = D.feed_line_cells(feed, 11)
                assert (line.plane, line.end) == (plane / G, end / G)
            assert (D.feed_kind(low_feed, M.SP, F_MAX) == D.feed_kind(high_feed, M.SP, F_MAX))
            assert result.settings == ({} if shift else {"shift": False})
            assert result.outline.mesh is result.mesh
            results.append(result)
    assert all(r == results[0] for r in results)
    log("test_AK_005g_strip", axis=axis, step=step, shift=shift, move=move, offsets=offsets)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_AK_005g_strip_odd(direction):
    """W = 1600001 grid steps: the port point is half a step off the middle, ties to even, and the
    offsets are exact. Two places one step apart: 800000.5 -> 800000 and 800001.5 -> 800002.
    h = 1 mm (two cells across), L = 2.4 mm: N = 3, Delta = 0.8 mm."""
    for low, port_v, offsets in ((0, 800000, (-800000, 0, 800001)),
                                 (1, 800002, (-800001, 0, 800000))):
        sign = 1 if direction[0] == "+" else -1
        u0, u1 = sorted((0, sign * 5000000))
        box = (u0, low, u1, low + 1600001)
        if direction[1] == "y":
            box = (box[1], box[0], box[3], box[2])
        end = dataclasses.replace(point(direction, 0, 800), length=2.4e-3, width=1600001 / G)
        result = mesh_circuit([T.steps(*box, z=Z)], [end], M.SP, F_MAX, 1.0e-3, 0, k_l=1.0,
                              shift=False)
        assert seen(result.feeds[0]) == (direction, 1600001, 3, 800000, -sign * 2000000, port_v,
                                         offsets)


# ===================================================================== lengths


STUB = (0, 0, 2000, 1600)
"""A strip of 2 mm x 1.6 mm, um, for the lengths."""


def stub(h, step=0, k_l=1.0, f_max=F_MAX, shift=False, **fields):
    """The feed line at the low end of `STUB` and the result."""
    result = mesh_circuit(drawing("+x", STUB), [point("+x", 0, 800, **fields)], M.SP, f_max, h,
                          step, k_l=k_l, shift=shift)
    return result.feeds[0], result


def test_AK_005g_length():
    """N and Delta of meshing.md Sec. 8 item 2 by hand, for a user's L and the default; the plane
    does not depend on h or the step."""
    cases = [  # h, L in m; N, Delta in grid steps
        (0.8e-3, 8.0e-3, 10, 800000),  # L = N H
        (0.8e-3, 8.000001e-3, 11, 727274),  # one step more: 8000001 / 22 = 363636.4
        (0.8e-3, 3 * 0.8e-3, 3, 800000),  # the float is above 2.4e-3
        (1.0e-3, 1.955e-3, 2, 977500),  # the float times G is above 1955000
        (800003e-9, 2400012e-9, 3, 800004),  # H = 2 round(400001.5) = 800004
        (800003e-9, 2400013e-9, 4, 600004),  # 2400013 / 8 = 300001.6
        (800001e-9, 2400000e-9, 3, 800000),  # H = 2 round(400000.5) = 800000
        (800001e-9, 2400003e-9, 4, 600002),  # 2400003 / 8 = 300000.4
        (3.0e-3, 1.7e-3, 1, 1700000),
    ]
    assert 3 * 0.8e-3 > 2.4e-3 and 1.955e-3 * G > 1955000
    for h, length, rows, delta in cases:
        feed, _ = stub(h, length=length)
        assert seen(feed)[2:5] == (rows, delta, -rows * delta + delta // 2), (h, length)
        assert D.feed_line_cells(feed, rows).plane == 0.0

    def expected(cell, k_l, f_max):
        line = FeedLine(FilamentPort(0.0, 0.0, Z, 0.0), "+x", 1.6e-3, 1, cell / G)
        return D.feed_length(line, M.SP, f_max, k_l=k_l)

    # default L, H = 2 round(500001.5) = 1000004: k_l W = 8 H exactly, 8.000008 cells of h
    feed, _ = stub(1000003e-9, k_l=5.00002)
    assert seen(feed)[2:4] == (8, 1000004)
    assert expected(1000004, 5.00002, F_MAX) == 8 and expected(1000003, 5.00002, F_MAX) == 9
    # D106 decides: lambda_g / 5 = 14.39 mm at 2 GHz, 17.98 cells
    feed, _ = stub(0.8e-3, k_l=5.0, f_max=2.0e9)
    assert seen(feed)[2:4] == (17, 800000)
    assert expected(800000, 5.0, 2.0e9) == 17
    # the plane is the drawn end for every h and step
    ends = set()
    for h in (0.8e-3, 0.4e-3):
        for step in (0, 2):
            feed, _ = stub(h, step, shift=True, length=1.955e-3)
            line = D.feed_line_cells(feed, feed.length_cells)
            assert line.plane == 0.0
            ends.add(line.end)
    assert ends == {-1955004 / G, -1955000 / G}  # 0.8: 3 x 651668; 0.4: 5 x 391000
    log("test_AK_005g_length", cases=len(cases), ends=sorted(ends))


def test_AK_005g_length_reference():
    """WP-09b-2 Sec. 10: the height in D107 is that over the port's reference z_g. W = 0.4 mm,
    k_l = 20, h = 0.4 mm: L_min = 20 x 0.8 mm = 40 cells, with z_g = 0.4 mm 20 x 0.4 mm = 20 cells
    (D106: 5.76 mm, 14 cells)."""
    for z_g, rows in ((0.0, 40), (0.4e-3, 20)):
        end = dataclasses.replace(point("+x", 0, 200), z_g=z_g)
        result = mesh_circuit(drawing("+x", (0, 0, 2000, 400)), [end], M.SP, F_MAX, 0.4e-3, 1,
                              k_l=20.0)
        assert seen(result.feeds[0])[:4] == ("+x", 400000, rows, 400000)
        assert result.ports[0].z_g == z_g and result.feeds[0].port.z_g == z_g


def test_AK_005g_length_seeded():
    """500 seeded (h, L): the mesh has N rows, N Delta >= L, Delta even and <= H."""
    rng = random.Random(20261225)
    for _ in range(500):
        k, length = rng.randint(300000, 2000000), rng.randint(1600000, 6000000)
        limit = 2 * round(Fraction(k, 2))
        feed, result = stub(k / G, length=length / G)
        _, _, rows, delta, along, _, _ = seen(feed)
        assert rows == math.ceil(Fraction(length, limit)), (k, length)
        assert delta % 2 == 0 and delta <= limit and length <= rows * delta < length + 2 * rows
        sides = {x for c in T.cells_of(result.mesh) for x in (c[0], c[2]) if x <= 0}
        assert sides == {-n * delta for n in range(rows + 1)}, (k, length)
        assert along == -rows * delta + delta // 2


# ===================================================================== what lies behind the plane


STEP_BOXES = ((0, 0, 3000, 2400), (3000, 500, 6500, 1500))
"""A line of 2.4 mm that goes on as one of 1.0 mm, off its middle, um."""
STEP_LINES = {1: ([0, 500], [500, 1000, 1500], [1500, 1950, 2400]),
              2: ([0, 100, 500], [500, 600, 1000, 1400, 1500], [1500, 1950, 2310, 2400])}
"""The lines across of its three chords at h = 0.8 mm, um: widths 0.5, 1.0 and 0.9 mm in 1, 2 and 2
cells; the outer chords are metal edges on their outer side only. At step 2 cut at 0.2 a."""


@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_AK_005g_width_step(direction, step, shift):
    """A narrower piece behind the plane, off the middle: the offsets of the wide feed line contain
    the lines of the narrow one, ascending along +x or +y in every direction; two kinds."""
    lower, middle, upper = STEP_LINES[step]
    moves = {}
    if shift:
        inner = T.reference_move(middle, True, True)
        moves = {("v", 0): -T.reference_move(lower, True, False), ("v", 500): -inner,
                 ("v", 1500): inner, ("v", 2400): T.reference_move(upper, False, True)}
    parts = [T.moved(lines, "v", moves) for lines in (lower, middle, upper)]
    wide = tuple(v - 1200000 for v in sorted(set().union(*parts)))
    narrow = tuple(v - 1000000 for v in parts[1])
    if not shift:
        assert wide == {1: (-1200000, -700000, -200000, 300000, 750000, 1200000),
                        2: (-1200000, -1100000, -700000, -600000, -200000, 200000, 300000, 750000,
                            1110000, 1200000)}[step]
    assert wide != tuple(-v for v in reversed(wide))
    given = [point(direction, 0, 1200, length=2.4e-3), point(direction, 6500, 1000, length=2.4e-3)]
    result = mesh_circuit(drawing(direction, *STEP_BOXES), given, M.SP, F_MAX, 0.8e-3, step,
                          k_l=1.0, shift=shift)
    sign = 1 if direction[0] == "+" else -1
    back = ("-" if sign > 0 else "+") + direction[1]
    assert seen(result.feeds[0]) == (direction, 2400000, 3, 800000, -sign * 2000000, 1200000, wide)
    assert seen(result.feeds[1]) == (back, 1000000, 3, 800000, sign * 8500000, 1000000, narrow)
    assert {v - 200000 for v in narrow} <= set(wide)
    if step == 1:
        # all cells: 3 rows of each feed line; 3.0 mm in ceil(3.75) = 4, 3.5 mm in ceil(4.375) = 5
        # cells; the edge at u = 3 mm moves outwards, both planes stay
        along = [0, 750, 1500, 2250, 3000]
        if shift:
            moves["u", 3000] = T.reference_move(along, False, True)
        wide_u = [-2400000, -1600000, -800000] + T.moved(along, "u", moves)
        narrow_u = T.moved([3000, 3700, 4400, 5100, 5800, 6500], "u", moves)
        narrow_u += [7300000, 8100000, 8900000]
        cells = set()
        for us, vs in ((wide_u, sorted(set().union(*parts))), (narrow_u, parts[1])):
            cells |= cell_set(us if sign > 0 else [-u for u in reversed(us)], vs, direction[1])
        assert set(T.cells_of(result.mesh)) == cells
        assert len(result.mesh.cells) == len(cells) == 7 * 5 + 8 * 2
    kinds = [D.feed_kind(feed, M.SP, F_MAX, k_l=1.0) for feed in result.feeds]
    assert kinds[0] != kinds[1]
    assert kinds[0].across == tuple(v / G for v in wide)
    log("test_AK_005g_width_step", direction=direction, step=step, shift=shift, wide=wide)


BEND = [T.rect(0, 0, 5000, 1600, z=Z), T.rect(3400, 0, 5000, 6000, z=Z)]
"""A bend of a line of 1.6 mm: ports at x = 0 (into +x) and at y = 6 mm (into -y), um."""


def test_AK_005g_bend():
    """Ports in +x and -y: equal kinds; one calibration (made up here) serves both in `deembed`."""
    given = [LineEnd(0.0, 0.8e-3, Z, 0.0, length=2.4e-3),
             LineEnd(4.2e-3, 6.0e-3, Z, 0.0, length=2.4e-3)]
    result = mesh_circuit(BEND, given, M.SP, F_MAX, 0.8e-3, 1, k_l=1.0)
    offsets = (-896338, 0, 896338)
    assert seen(result.feeds[0]) == ("+x", 1600000, 3, 800000, -2000000, 800000, offsets)
    assert seen(result.feeds[1]) == ("-y", 1600000, 3, 800000, 8000000, 4200000, offsets)
    # all cells; every free edge asks for the move of a strip of two cells, 96338 steps: y = 0 and
    # 1.6 mm (0 to 1.6 mm across), x = 3.4 and 5 mm. 3.4 mm in ceil(4.25) = 5, 4.4 mm in
    # ceil(5.5) = 6 cells, each between a plane and a moved line
    m = 96338
    across_x = [3400000 - m, 4200000, 5000000 + m]
    across_y = [-m, 800000, 1600000 + m]
    xs = [-2400000, -1600000, -800000] + [round(Fraction(k, 5) * across_x[0]) for k in range(6)]
    ys = [round(across_y[2] + Fraction(k, 6) * (6000000 - across_y[2])) for k in range(7)]
    ys += [6800000, 7600000, 8400000]
    cells = cell_set(xs + across_x[1:], across_y, "x") | cell_set(across_x, ys, "x")
    assert set(T.cells_of(result.mesh)) == cells
    assert len(result.mesh.cells) == len(cells) == 10 * 2 + 2 * 9
    kinds = [D.feed_kind(feed, M.SP, F_MAX, k_l=1.0) for feed in result.feeds]
    assert kinds[0] == kinds[1]
    rng = np.random.default_rng(20261225)
    box = P.random_box(rng)
    g = P.normal(rng, (2, 2))
    z_m = P.embed(g + g.T, [box, box])
    calibration = P.calibration(kinds[0], [(F_MAX, box)], stack=M.SP)
    found = D.deembed(z_m[None], [F_MAX], result.mesh, result.ports, result.feeds, [calibration],
                      M.SP, k_l=1.0)
    assert found.kinds == tuple(kinds)
    assert np.array_equal(found.z_d[0], D.deembed_z(z_m, [box, box]).z_d)
    assert [line.plane for line in found.planes] == [0.0, 6.0e-3]
    assert found.reported == ()


# ===================================================================== refusals


BASE = (0, 0, 5000, 1600)
"""A strip, um. With L = 2.4 mm the rectangle of the feed line at u = 0 is (-2400, 0, 0, 1600)."""


def attempt(boxes, *given, direction="+x", more=(), **options):
    """`mesh_circuit` on boxes in um with ports of L = 2.4 mm; `more`: further metal."""
    keywords = {"k_l": 1.0, **options}
    return mesh_circuit(drawing(direction, *boxes) + list(more), list(given), M.SP, F_MAX, 0.8e-3,
                        1, **keywords)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_AK_005g_refused_line_end(direction):
    """Item 1, in four directions: the point off the border, at a corner, on a piece that is not a
    line end (metal that goes on or touches at the low corner only, at the high corner only)."""
    def end(u, v, **fields):
        return point(direction, u, v, length=2.4e-3, **fields)

    assert attempt([BASE], end(0, 800), direction=direction).feeds[0].direction == direction
    for u, v, words in ((-1, 800, "outside it"), (90000, 90000, "outside it"),
                        (0, 1601, "outside it"), (0, -1, "outside it"), (1, 800, "inside it"),
                        (0, 0, "at a corner"), (0, 1600, "at a corner"),
                        (5000, 0, "at a corner")):
        with pytest.raises(ValueError, match=rf"^ports\[0\] at \(.*{words}"):
            attempt([BASE], end(u, v), direction=direction)
    pieces = {
        "goes on, low": (-1000, -1000, 5000, 0), "goes on, high": (-1000, 1600, 5000, 2600),
        "touches, low": (-1000, -1000, 0, 0), "touches, high": (-1000, 1600, 0, 2600),
    }
    for name, piece in pieces.items():
        for u, box in ((0, piece), (5000, (5000 - piece[2], piece[1], 5000 - piece[0], piece[3]))):
            # u = 5000: the same at the far end, where the metal lies on the other side
            with pytest.raises(ValueError, match=r"^ports\[0\] at .* is not a line end") as error:
                attempt([BASE, box], end(u, 800), direction=direction)
            corner = 0.0 if "low" in name else 1.6e-3
            assert f"{corner!r} m the metal does not turn away" in str(error.value), name
    # the border of a hole is the border of the metal, but no line end
    ring = [(0, 0, 6000, 1000), (0, 4000, 6000, 5000), (0, 0, 1000, 5000), (5000, 0, 6000, 5000)]
    with pytest.raises(ValueError, match="is not a line end"):
        attempt(ring, end(1000, 2500), direction=direction)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_AK_005g_refused_metal(direction):
    """Item 3, in four directions: metal in the closed rectangle of the feed line, or that only
    touches its side, its outer end or a corner of its outer end; one grid step off is accepted."""
    end = point(direction, 0, 800, length=2.4e-3)
    inside = [(-1500, 500, -1000, 1000), (-2400, 0, -2000, 1600), (-1500, -500, -1000, 2000),
              (-3000, -500, -2000, 2000)]
    touching = {"high side": (-1500, 1600, -1000, 2600), "low side": (-1500, -1000, -1000, 0),
                "outer end": (-3400, 200, -2400, 800), "low corner": (-3400, -1000, -2400, 0),
                "high corner": (-3400, 1600, -2400, 2600)}
    for box in inside + list(touching.values()):
        with pytest.raises(ValueError, match=r"^ports\[0\] at .*: other metal .* touches"):
            attempt([BASE, box], end, direction=direction)
    for name, (u0, v0, u1, v1) in touching.items():
        du = 0.001 if "side" not in name else 0
        dv = {"high side": 0.001, "low side": -0.001}.get(name, 0)
        apart = (u0 - du, v0 + dv, u1 - du, v1 + dv)
        result = attempt([BASE, apart], end, direction=direction, shift=False)
        assert result.feeds[0].length_cells == 3, name


def test_AK_005g_refused_lines():
    """Item 3: two added feed lines that cross, and two that only touch; one step apart accepted.
    Two ports on one line end. Item 1 before item 3."""
    first = LineEnd(0.0, 0.8e-3, Z, 0.0, length=2.4e-3)  # its feed line: y = 0 to 1.6 mm
    for top, words in ((-1000000, True), (-2400000, True), (-2400001, False)):
        second = LineEnd(-1.0e-3, top / G, Z, 0.0, length=2.4e-3)  # y = top to top + 2.4 mm
        metal = [T.rect(*BASE, z=Z), T.steps(-1800000, -8000000, -200000, top, z=Z)]
        for given in ([first, second], [second, first]):
            if words:
                with pytest.raises(ValueError, match=r"^ports\[0\] at .*: other metal .*: the feed "
                                                     r"line added at ports\[1\] at"):
                    mesh_circuit(metal, given, M.SP, F_MAX, 0.8e-3, 1, k_l=1.0)
            else:
                result = mesh_circuit(metal, given, M.SP, F_MAX, 0.8e-3, 1, k_l=1.0, shift=False)
                assert {feed.direction for feed in result.feeds} == {"+x", "-y"}
    # the same on two levels: accepted
    metal = [T.rect(*BASE, z=Z), T.rect(-1800, -8000, -200, -1000, z=0.4e-3)]
    second = LineEnd(-1.0e-3, -1.0e-3, 0.4e-3, 0.0, length=2.4e-3)
    assert len(mesh_circuit(metal, [first, second], M.SP, F_MAX, 0.8e-3, 1, k_l=1.0).feeds) == 2
    # two line ends exactly above each other: two feed lines
    metal = [T.rect(*BASE, z=Z), T.rect(*BASE, z=0.4e-3)]
    under = dataclasses.replace(first, z_p=0.4e-3)
    feeds = mesh_circuit(metal, [first, under], M.SP, F_MAX, 0.8e-3, 1, k_l=1.0).feeds
    assert [feed.port.z_p for feed in feeds] == [Z, 0.4e-3]
    assert feeds[0] != feeds[1] and seen(feeds[0]) == seen(feeds[1])
    # two ports on one line end
    other = dataclasses.replace(first, y=0.3e-3, length=None)
    with pytest.raises(ValueError, match=r"^ports\[0\] at .* and ports\[2\] at .* one line end"):
        attempt([BASE], first, point("+x", 5000, 800), other)
    # two reasons: item 1 of the second port before item 3 of the first
    blocked = (-1500, 500, -1000, 1000)
    with pytest.raises(ValueError, match=r"^ports\[1\] at .* at a corner"):
        attempt([BASE, blocked], first, point("+x", 5000, 0, length=2.4e-3))


def test_AK_005g_refused_width():
    """Q402: the drawn width given is accepted, one grid step more or less refused, both widths in
    the message; the side of a patch is a line end, and `width` checks it."""
    end = point("+x", 0, 800, length=2.4e-3, width=1.6e-3)
    assert attempt([BASE], end).feeds[0].width == 1.6e-3
    for steps in (1600001, 1599999):
        with pytest.raises(ValueError, match=rf"^ports\[0\] at .*width.*{steps / G!r}.*0\.0016 m"):
            attempt([BASE], dataclasses.replace(end, width=steps / G))
    # before item 3
    with pytest.raises(ValueError, match=r"width given"):
        attempt([BASE, (-1500, 500, -1000, 1000)], dataclasses.replace(end, width=1.7e-3))
    patch = (0, 0, 6000, 4000)
    result = attempt([patch], point("+x", 0, 1000, length=6e-3), point("+x", 6000, 1000,
                                                                       length=6e-3, width=4e-3))
    assert [(feed.direction, feed.width) for feed in result.feeds] == [("+x", 4e-3), ("-x", 4e-3)]
    long_side = LineEnd(1.0e-3, 0.0, Z, 0.0, length=6e-3)
    assert attempt([patch], long_side).feeds[0].width == 6e-3
    assert attempt([patch], long_side).feeds[0].direction == "+y"
    with pytest.raises(ValueError, match="width given"):
        attempt([patch], dataclasses.replace(long_side, width=1.6e-3))


def test_AK_005g_refused_inputs():
    """The other rows of Sec. 4a: no metal on z_p, the length, the types; refusals of the mesher
    passed on."""
    end = point("+x", 0, 800, length=2.4e-3)
    good = {"metal": drawing("+x", BASE), "ports": [end], "stack": M.SP, "f_max": F_MAX,
            "h": 0.8e-3, "step": 1, "k_l": 1.0}
    assert mesh_circuit(**good).feeds[0].length_cells == 3
    uniaxial = tl.Stack([tl.Layer(4.0, 3.0, 1.0, 1.0), M.layer(1.0)], [Z], "pec", "halfspace",
                        z_bottom=0.0)  # accepted since WP-08t
    assert (mesh_circuit(**{**good, "stack": uniaxial}).mesh.cells
            == mesh_circuit(**good).mesh.cells)
    cases = [
        ({"ports": [dataclasses.replace(end, z_p=0.4e-3)]}, r"^ports\[0\] at .*no metal .*0\.0004"),
        ({"k_l": 5.0},
         r"^ports\[0\] at .*length = 0\.0024 m: length_cells = 3 is below N_min = 10"),
        ({"ports": [dataclasses.replace(end, length=1.4e-3)]}, "below N_min = 3"),
        ({"ports": [dataclasses.replace(end, length=1e-10)]}, "length = 1e-10 m is 0 on the grid"),
        ({"ports": []}, "^ports must be a non-empty sequence"),
        ({"ports": end}, "^ports must be a non-empty sequence"),
        ({"ports": "ab"}, "^ports must be a non-empty sequence"),
        ({"ports": [end, (0.0, 0.8e-3)]}, r"^ports\[1\] must be a pymom.circuit.LineEnd"),
        ({"stack": None}, "^stack must be a pymom.tl.Stack"),
        ({"f_max": 0.0}, "^f_max must be a finite real number > 0"),
        ({"k_l": -1.0}, "^k_l must be a finite real number > 0"),
        ({"h": 0.0}, "^h must be a finite real number > 0"),
        ({"h": 9e-9}, "^h must be at least 10 grid steps"),
        ({"h": 1e-10}, "^h must be at least 10 grid steps"),
        ({"grid": 0}, "^grid must be an integer"),
        ({"metal": 3}, "^metal must be a sequence"),
        ({"metal": [T.um(T.corners(*BASE))]}, r"^metal\[0\] must be \(points, z\)"),
        ({"metal": []}, "no metal on its level"),
        ({"metal": [([(0, 0), (1e-3, 1e-3), (0, 1e-3), (0, 5e-4)], Z)]}, "not parallel"),
        ({"step": -1}, "^step must be an integer >= 0"),
        ({"edge_cut": 1.5}, "^edge_cut must lie between 0 and 1"),
        ({"shift": 1}, "^shift must be True or False"),
        ({"height": 0.0}, "^height must be a finite real number > 0"),
        ({"step": 9}, "too fine"),
    ]
    for change, words in cases:
        with pytest.raises(ValueError, match=words):
            mesh_circuit(**{**good, **change})
    fields = {"x": 0.0, "y": 0.8e-3, "z_p": Z, "z_g": 0.0}
    for change, words in [({"x": math.nan}, "^x must"), ({"y": "a"}, "^y must"),
                          ({"z_g": Z}, "needs z_g < z_p"), ({"s": 0.0}, "^s must"),
                          ({"r_0": -1.0}, "^r_0 must"), ({"length": 0.0}, "^length must"),
                          ({"length": math.inf}, "^length must"), ({"width": -1e-3}, "^width must"),
                          ({"width": True}, "^width must")]:
        with pytest.raises(ValueError, match=words):
            LineEnd(**{**fields, **change})
    stored = LineEnd(0, 1, 2, 1, 3, 4, 5, 6)
    assert dataclasses.astuple(stored) == (0.0, 1.0, 2.0, 1.0, 3.0, 4.0, 5.0, 6.0)
    assert all(type(v) is float for v in dataclasses.astuple(stored))


def test_AK_005g_accepted():
    """Metal beside the added line with a gap, and metal of another level under it: accepted, and
    found by the coupling report."""
    end = point("+x", 0, 800, length=2.4e-3)
    for *box, z in ((-2000, 2100, -1000, 2600, Z), (-2000, 200, -1000, 1200, 0.4e-3)):
        result = attempt([BASE], end, more=[T.rect(*box, z=z)])
        feed = result.feeds[0]
        assert seen(feed)[2:4] == (3, 800000)
        near = tuple(k for k, c in enumerate(result.mesh.cells)
                     if c[4] == z and c[0] < 0 and c[1] >= (0 if z != Z else 1.8e-3))
        assert near
        assert D.coupling_report(result.mesh, feed, 3)[0] == near
    # cells beside or under the line that share its rows (without shift) are not taken for it
    for *box, z in ((-2400, 2100, 0, 2600, Z), (-2400, 200, 0, 1000, 0.4e-3)):
        result = attempt([BASE], end, more=[T.rect(*box, z=z)], shift=False)
        rows = {(c[0], c[2]) for c in T.cells_of(result.mesh) if c[4] == z and c[2] <= 0}
        assert rows == {(-2400000, -1600000), (-1600000, -800000), (-800000, 0)}
        assert seen(result.feeds[0])[6] == (-800000, 0, 800000)


# ===================================================================== what is passed on


def test_AK_005g_probe():
    """A `FilamentPort` in the list is passed on unchanged, its feed line None, the order kept; in
    the closed rectangle of an added feed line it is refused."""
    probe = FilamentPort(2.5e-3, 0.8e-3, Z, 0.0, s=0.5e-3, r_0=0.1e-3)
    low, high = point("+x", 0, 800, length=2.4e-3), point("+x", 5000, 800, length=2.4e-3)
    result = attempt([BASE], high, probe, low)
    assert result.ports[1] is probe and result.feeds[1] is None
    assert [feed and feed.direction for feed in result.feeds] == ["-x", None, "+x"]
    plain = attempt([BASE], high, low)
    assert result.mesh == plain.mesh and result.ports[::2] == plain.ports
    alone = attempt([BASE], probe)
    assert alone.feeds == (None,) and alone.ports == (probe,)
    assert alone.outline == mesher.mesh_outlines(drawing("+x", BASE), 0.8e-3, 1)
    for x, y in ((-1.0e-3, 0.8e-3), (-2.4e-3, 0.0), (0.0, 0.8e-3), (-1.0e-3, 1.6e-3)):
        inside = dataclasses.replace(probe, x=x, y=y)
        with pytest.raises(ValueError, match=r"^ports\[0\] at .* lies in the closed rectangle of "
                                             r"the feed line added at ports\[1\]"):
            attempt([BASE], inside, low)
    # one step beyond the plane, and in the rectangle but on the metal of another level: accepted
    below = T.rect(-2000, 200, -1000, 1200, z=0.4e-3)
    for x, z in ((1e-9, Z), (-1.0e-3, 0.4e-3)):
        outside = dataclasses.replace(probe, x=x, z_p=z)
        assert attempt([BASE], outside, low, more=[below]).ports[0] is outside


@pytest.mark.parametrize("shift", [False, True])
def test_AK_005g_probe_on_metal(shift):
    """WP-09b-2 Sec. 10 (Q406): a port without a feed line must lie on the drawn metal of its level,
    border included; the shift moves the edge y = 1.6 mm by 96338 steps, over a point at 1.65 mm."""
    low = point("+x", 0, 800, length=2.4e-3)

    def run(x, y, z=Z, boxes=(BASE,), given=(low,)):
        probe = FilamentPort(x / G, y / G, z, 0.0)
        return attempt(boxes, probe, *given, shift=shift).ports[0] is probe

    # the border, a corner, on the grid the border
    for x, y in ((2500000, 1600000), (5000000, 1600000), (5000000, 800000), (2500000, 1600000.4)):
        assert run(x, y)
    # beside the feed line, beside the strip, one step off the border and beyond the outer end
    for x, y in ((-1000000, 1650000), (2500000, 1650000), (2500000, 1600001), (5000001, 800000),
                 (-2400001, 800000), (90000000, 0)):
        with pytest.raises(ValueError, match=r"^ports\[0\] at .* is not on the drawn metal"):
            run(x, y)
    with pytest.raises(ValueError, match=r"^ports\[0\] at .*no metal on its level z_p = 0\.0004"):
        run(2500000, 800000, z=0.4e-3)
    ring = ((0, 0, 6000, 1000), (0, 4000, 6000, 5000), (0, 0, 1000, 5000), (5000, 0, 6000, 5000))
    assert run(1000000, 2500000, boxes=ring, given=())
    for x in (1000001, 3000000):
        with pytest.raises(ValueError, match="is not on the drawn metal"):
            run(x, 2500000, boxes=ring, given=())
    # the rectangles are checked first
    with pytest.raises(ValueError, match="lies in the closed rectangle"):
        attempt([BASE], FilamentPort(9.0, 9.0, Z, 0.0), FilamentPort(-1e-3, 0.8e-3, Z, 0.0), low)


def test_AK_005g_passed_on():
    """Every argument reaches its function and the settings record it: `mesh_outlines` called with
    the same metal gives the same outline; the defaults leave `settings` empty."""
    end = point("+x", 0, 800, s=1.0e-3, r_0=0.1e-3)
    metal = drawing("+x", BASE)
    options = {"edge_cut": 0.3, "shift": False, "height": 0.2e-3, "grid": 10**8}
    result = mesh_circuit(metal, [end], M.SP, 20.0e9, 0.8e-3, 2, k_l=1.5, **options)
    # D106: 1.44 mm, one cell; D107: 1.5 x 1.6 = 2.4 mm, N = 3
    rectangle = [T.rect(-2400, 0, 0, 1600, z=Z)]
    pieces = [T.fix("x", u, 0, 1600, z=Z) for u in (-2400, 0)]
    assert result.outline == mesher.mesh_outlines(metal + rectangle, 0.8e-3, 2, fixed=pieces,
                                                  **options)
    assert result.mesh == result.outline.mesh and result.mesh.grid == 10**8
    assert any("given height" in text for text in result.outline.reported)
    assert result.settings == {**options, "k_l": 1.5}
    assert result.ports == (FilamentPort(-2.0e-3, 0.8e-3, Z, 0.0, 1.0e-3, 0.1e-3),)
    # a = 0.8 mm cut at 0.3 a = 0.24 mm
    assert result.feeds == (FeedLine(result.ports[0], "+x", 1.6e-3, 4, 0.8e-3, 3,
                                     (-0.8e-3, -0.56e-3, 0.0, 0.56e-3, 0.8e-3)),)
    # one at a time, against the defaults
    for name, value in {**options, "k_l": 1.5}.items():
        one = mesh_circuit(metal, [end], M.SP, F_MAX, 0.8e-3, 2, **{name: value})
        assert one.settings == {name: value}
        assert one.feeds[0].length_cells == (7 if name == "k_l" else 10)  # D106: 5.76 mm
    default = mesh_circuit(metal, [end], M.SP, F_MAX, 0.8e-3, 2)
    assert default.settings == {} and default.outline.settings == {}
    outline, fixed = side_box(default.feeds[0], 10, 800000)
    assert default.outline == mesher.mesh_outlines(metal + [outline], 0.8e-3, 2, fixed=fixed)
    # length, width and a probe on the grid 1e8: 250000 steps, N = ceil(3.125) = 4,
    # Delta = 2 ceil(31250) = 62500; the port point at -4 * 62500 + 31250
    sized = point("+x", 0, 800, length=2.5e-3, width=1.6e-3)
    coarse = {"k_l": 1.0, "grid": 10**8}
    feed = mesh_circuit(metal, [sized], M.SP, F_MAX, 0.8e-3, 0, **coarse).feeds[0]
    assert (feed.length_cells, feed.cell_length, feed.width) == (4, 62500 / 10**8, 1.6e-3)
    assert (feed.port.x, feed.port.y) == (-218750 / 10**8, 80000 / 10**8)
    near = dataclasses.replace(sized, width=1.600004e-3)  # 160000.4 steps
    assert mesh_circuit(metal, [near], M.SP, F_MAX, 0.8e-3, 0, **coarse).feeds[0] == feed
    for width in (160001 / 10**8, 159999 / 10**8):
        with pytest.raises(ValueError, match="width given"):
            mesh_circuit(metal, [dataclasses.replace(sized, width=width)], M.SP, F_MAX, 0.8e-3,
                         0, **coarse)
    for x in (-1.0e-3, -2.5e-3):
        with pytest.raises(ValueError, match="lies in the closed rectangle"):
            mesh_circuit(metal, [sized, FilamentPort(x, 0.8e-3, Z, 0.0)], M.SP, F_MAX, 0.8e-3,
                         0, **coarse)
    # an odd h: the mesher gets H
    odd = mesh_circuit(metal, [end], M.SP, F_MAX, 800003e-9, 1)
    outline, fixed = side_box(odd.feeds[0], 10, 800004)
    assert odd.outline == mesher.mesh_outlines(metal + [outline], 800004e-9, 1, fixed=fixed)
    assert circuit.mesh_circuit.__kwdefaults__["k_l"] == D.K_L


# ===================================================================== against the check line


@pytest.mark.parametrize("axis, step", [("x", 1), ("y", 2)])
def test_AK_005g_check_line(axis, step):
    """A drawn strip of 1.6 mm x 2 L off the origin, with shift, L = 3 cells of 0.8 mm: its mesh is
    check line 2 of its own calibration, moved (and x, y exchanged), and Z_D is that of the check
    line, which is built without the outline."""
    u0, v0 = 1300, -700  # um
    metal = drawing("+" + axis, (u0, v0, u0 + 4800, v0 + 1600))
    given = [point("+" + axis, u, v0 + 500, length=2.4e-3) for u in (u0, u0 + 4800)]
    result = mesh_circuit(metal, given, M.SP, F_MAX, 0.8e-3, step, k_l=1.5)
    kinds = [D.feed_kind(feed, M.SP, F_MAX, k_l=1.5) for feed in result.feeds]
    assert kinds[0] == kinds[1] and kinds[0].length_cells == 3
    line = D.check_line_mesh(kinds[0], 2)
    du, dv = (u0 + 2400) * 1000, (v0 + 800) * 1000
    cells = {(a + du, b + dv, c + du, d + dv, z) if axis == "x" else (b + dv, a + du, d + dv,
                                                                     c + du, z)
             for a, b, c, d, z in T.cells_of(line.mesh)}
    assert set(T.cells_of(result.mesh)) == cells
    assert len(result.mesh.cells) == len(line.mesh.cells) == 12 * (2 if step == 1 else 4)

    options = {"tau_tab": TAU_REDUCED}
    omega = 2 * math.pi * F_MAX
    kernels = mom.mesh_kernels(result.mesh, M.SP, omega, **options)
    port_tables = ports.port_kernels(result.mesh, result.ports, kernels, M.SP, omega)
    matrix = mom.z_matrix(result.mesh, kernels, M.SP, omega)
    solved = ports.port_impedance(result.mesh, result.ports, matrix, kernels, port_tables, M.SP,
                                  omega)
    calibration = D.calibrate(result.feeds[0], M.SP, [F_MAX], k_l=1.5, table_options=options,
                              scale_check=False)
    found = D.deembed(solved.z[None], [F_MAX], result.mesh, result.ports, result.feeds,
                      [calibration], M.SP, k_l=1.5, table_options=options)
    want = calibration.points[0].check_2.z_d
    error = P.mrel(found.z_d[0], want)
    log("test_AK_005g_check_line", axis=axis, step=step, cells=len(cells), error=error,
        tol=REL_CHECK_LINE, z_c=calibration.points[0].line_2.z_c)
    assert error <= REL_CHECK_LINE
