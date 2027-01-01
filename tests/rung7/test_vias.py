"""Rung 7, WP-13b: integrals of a segment kernel on the plane, meshes with vertical walls, their
matrix (spec/algorithms/via-assembly.md Sec. 2, 4, 5).

Oracles: mpmath integrals over the supports for kernels with known antiderivatives; lists of
unknowns by hand; (58) by plain Gauss quadrature of e^{-jkR}/(4 pi R) over both supports; loops of
strip and walls against each other, against the resistance of a small loop, and `mom.z_matrix`.
Limits: the work package, Sec. 6.

The accuracy checks print "R7LOG {json}" with the largest error (run with -s, or -rP for passed
tests).
"""

import cmath
import json
import math
import re

import mpmath as mp
import numpy as np
import pytest

from pymom import mom, segment_tables, sommerfeld, tables, tl, vias
from pymom.vias import ViaMesh, cell_wall_integral, via_kernels, via_matrix, wall_pair_integral

MM = 1.0e-3
AIR = tl.Layer(1.0, 1.0, 1.0, 1.0)


def material(eps, mu=1.0):
    return tl.Layer(eps, eps, mu, mu)


def log(test, **values):
    print("R7LOG " + json.dumps({"test": test, **values}, default=str))


# ------------------------------------------------------------------- integrals on the plane


class Known:
    """A kernel with known repeated integrals, the interface of a `SegmentTable` without rho_max:
    "one": 1; "log": -ln(rho/m); "source": 1/(4 pi sqrt(rho^2 + H^2)), H = 0.23 mm."""

    HEIGHT = mp.mpf("0.23e-3")

    def __init__(self, name):
        self.name = name

    def value(self, rho):
        if self.name == "one":
            return np.ones(np.shape(rho), dtype=complex)
        if self.name == "log":
            return -np.log(rho) + 0j
        return 1.0 / (4.0 * math.pi * np.hypot(rho, float(self.HEIGHT))) + 0j

    def of(self, x):
        """(Hhat_1, Hhat_2, P_2) at one X > 0."""
        if self.name == "one":
            return x / 2, x / 6, x**2 / 2
        if self.name == "log":
            log_x = mp.log(x)
            return (-x / 2 * (log_x - mp.mpf(1) / 2), -x / 6 * (log_x - mp.mpf(5) / 6),
                    -x**2 / 2 * (log_x - mp.mpf(3) / 2))
        h, r = self.HEIGHT, mp.sqrt(x**2 + self.HEIGHT**2)
        angle = mp.asinh(x / h)
        h_2 = x * (r - h) - (x * r - h**2 * angle) / 2
        return tuple(one / (4 * mp.pi) for one in ((r - h) / x, h_2 / x**2, x * angle - (r - h)))

    def repeated_integrals(self, rho):
        with mp.workdps(30):
            found = [[complex(one) for one in self.of(mp.mpf(x))] if x else [0j] * 3
                     for x in rho.tolist()]
        return tuple(np.array(one) for one in zip(*found))

    def twice(self, t, a):
        """G(t) with G'' = K(sqrt(t^2 + a^2)), a >= 0."""
        if self.name == "one":
            return t**2 / 2
        if self.name == "log":
            square = t**2 + a**2
            if square == 0:
                return mp.mpf(0)
            angle = t * mp.atan(t / a) - a / 2 * mp.log(1 + (t / a)**2) if a else mp.mpf(0)
            return -((square * mp.log(square) - t**2) / 4 - t**2 / 2 + a * angle)
        a = mp.sqrt(a**2 + self.HEIGHT**2)
        return (t * mp.asinh(t / a) - mp.sqrt(t**2 + a**2)) / (4 * mp.pi)

    def once(self, t, a):
        """g(t) with g' = K(sqrt(t^2 + a^2)), a >= 0."""
        if self.name == "one":
            return t
        if self.name == "log":
            if t == 0:
                return mp.mpf(0)
            return -(t * mp.log(t**2 + a**2) / 2 - t + (a * mp.atan(t / a) if a else 0))
        return mp.asinh(t / mp.sqrt(a**2 + self.HEIGHT**2)) / (4 * mp.pi)


def segments_together(kernel, a_0, a_1, b_0, b_1, distance):
    """int int K(sqrt((x' - x)^2 + distance^2)) over a_0 < x < a_1, b_0 < x' < b_1: the second
    antiderivative at the four differences of the ends."""
    def twice(t):
        return kernel.twice(t, distance)

    return twice(b_1 - a_0) + twice(b_0 - a_1) - twice(b_0 - a_0) - twice(b_1 - a_1)


def exact_mean(kernel, box, line):
    """The mean over a box (x0, y0, x1, y1), a cell or a line, and a line, in mpmath: closed along
    the line, by quadrature across it if the box has an extension there."""
    if line[0] == line[2]:  # along y: exchange x and y
        box, line = ((one[1], one[0], one[3], one[2]) for one in (box, line))
    (x0, y0, x1, y1), (u0, v, u1, _) = ([mp.mpf(repr(one)) for one in given]
                                        for given in (box, line))
    size = (u1 - u0) * (x1 - x0 or 1) * (y1 - y0 or 1)

    def at(y):
        if x0 == x1:
            return kernel.once(u1 - x0, abs(v - y)) - kernel.once(u0 - x0, abs(v - y))
        return segments_together(kernel, x0, x1, u0, u1, abs(v - y))

    if y0 == y1:
        return at(y0) / size
    cuts = sorted({y0, y1, *(one for one in (v,) if y0 < v < y1)})
    return mp.quad(at, cuts) / size


def images(shape):
    """A box in the eight positions of a square: turned and mirrored."""
    x0, y0, x1, y1 = shape
    for a in (1, -1):
        for b in (1, -1):
            for turned in (False, True):
                corners = [(a * x0, b * y0), (a * x1, b * y1)]
                if turned:
                    corners = [(y, x) for x, y in corners]
                (xa, ya), (xb, yb) = corners
                yield min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)


WALLS = {  # the two lines, mm
    "equal": ((0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    "touching": ((0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 1.7, 0.0)),
    "on-one-line": ((0.0, 0.0, 1.0, 0.0), (1.4, 0.0, 2.2, 0.0)),
    "inside": ((0.0, 0.0, 1.0, 0.0), (0.2, 0.0, 0.5, 0.0)),
    "parallel": ((0.0, 0.0, 1.0, 0.0), (0.3, 0.4, 1.6, 0.4)),
    "parallel-equal": ((0.0, 0.0, 1.0, 0.0), (0.0, -0.4, 1.0, -0.4)),
    "parallel-apart": ((0.0, 0.0, 1.0, 0.0), (1.8, 0.7, 2.3, 0.7)),
    "corner": ((0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 0.8)),
    "T": ((0.0, 0.0, 1.0, 0.0), (0.3, 0.0, 0.3, 0.8)),
    "cross": ((0.0, 0.0, 1.0, 0.0), (0.3, -0.2, 0.3, 0.8)),
    "angle-apart": ((0.0, 0.0, 1.0, 0.0), (1.3, 0.2, 1.3, 0.9)),
    "angle-beside": ((0.0, 0.0, 1.0, 0.0), (0.4, 0.1, 0.4, 0.9)),
    "1-to-50": ((0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 0.02)),
    "1-to-50-parallel": ((0.0, 0.0, 1.0, 0.0), (0.0, 0.02, 1.0, 0.02)),
    "far": ((0.0, 0.0, 1.0, 0.0), (80.0, 60.0, 81.0, 60.0)),
    "far-angle": ((0.0, 0.0, 1.0, 0.0), (80.0, 60.0, 80.0, 61.0)),
}
CELLS = {  # the cell and the line, mm
    "on-a-side": ((0.0, 0.0, 1.0, 0.7), (0.0, 0.0, 1.0, 0.0)),
    "part-of-a-side": ((0.0, 0.0, 1.0, 0.7), (0.2, 0.0, 0.6, 0.0)),
    "at-a-corner": ((0.0, 0.0, 1.0, 0.7), (1.0, 0.7, 1.0, 1.5)),
    "side-carried-on": ((0.0, 0.0, 1.0, 0.7), (1.0, 0.0, 1.8, 0.0)),
    "through": ((0.0, 0.0, 1.0, 0.7), (-0.3, 0.2, 1.4, 0.2)),
    "inside": ((0.0, 0.0, 1.0, 0.7), (0.3, 0.1, 0.3, 0.6)),
    "apart": ((0.0, 0.0, 1.0, 0.7), (1.3, 0.9, 1.3, 1.8)),
    "beside": ((0.0, 0.0, 1.0, 0.7), (0.1, 0.9, 0.8, 0.9)),
    "1-to-50": ((0.0, 0.0, 1.0, 0.02), (0.0, 0.0, 0.0, 0.02)),
    "far": ((0.0, 0.0, 1.0, 1.0), (80.0, 60.0, 81.0, 60.0)),
}


def plane_errors(function, shapes):
    """The largest relative error of a plane rule at the eight images of the shapes (mm), for the
    three kernels."""
    shapes = [tuple(value * MM for value in shape) for shape in shapes]
    largest = {}
    for name in ("one", "log", "source"):
        kernel = Known(name)
        with mp.workdps(25):
            exact = complex(exact_mean(kernel, *shapes))
        errors = [abs(function(kernel, *pair) - exact) / abs(exact)
                  for pair in zip(*(images(shape) for shape in shapes))]
        largest[name] = max(errors)
    return largest


@pytest.mark.parametrize("position", WALLS)
def test_AD_127d_walls(position):
    """Two walls on the plane, all positions of the register, each in the eight images of a square.
    Oracle: antiderivatives along the lines in mpmath; 1e-8. The two members exchanged agree."""
    largest = plane_errors(wall_pair_integral, WALLS[position])
    log("AD_127d_walls", position=position, largest=largest, limit=1e-8)
    assert max(largest.values()) <= 1.0e-8
    e, f = (tuple(value * MM for value in line) for line in WALLS[position])
    one, other = (wall_pair_integral(Known("source"), *pair) for pair in ((e, f), (f, e)))
    assert abs(one - other) <= 1.0e-8 * abs(one)


@pytest.mark.parametrize("position", CELLS)
def test_AD_127d_cells(position):
    """A cell and a wall on a side, at a corner, through the cell, apart, far; as `_walls`."""
    largest = plane_errors(cell_wall_integral, CELLS[position])
    log("AD_127d_cells", position=position, largest=largest, limit=1e-8)
    assert max(largest.values()) <= 1.0e-8


def test_AD_127d_arguments():
    """The lines are taken in any direction, rounded to the grid; a table that ends too early is an
    error, one that ends 1e-13 of the distance too early is not; bad arguments are named."""
    kernel = Known("source")
    line, other, cell = (0.0, 0.0, MM, 0.0), (0.3 * MM, 0.0, 0.3 * MM, MM), (0.0, 0.0, MM, MM)
    expected = wall_pair_integral(kernel, line, other)
    assert wall_pair_integral(kernel, (MM, 0.0, 0.0, 0.0), other) == expected
    assert wall_pair_integral(kernel, (0.0, 2.0e-10, MM, -2.0e-10), other) == expected
    # a grid of 1/8 mm: 0.3 mm is taken as 0.25 mm
    assert (wall_pair_integral(kernel, line, other, grid=8000)
            == wall_pair_integral(kernel, line, (0.25 * MM, 0.0, 0.25 * MM, MM)))
    assert (cell_wall_integral(kernel, (0.0, 0.0, 1.05 * MM, MM), other, grid=8000)
            == cell_wall_integral(kernel, cell, (0.25 * MM, 0.0, 0.25 * MM, MM)))

    kernel.rho_max = MM * (1.0 - 1.0e-13)
    assert abs(wall_pair_integral(kernel, line, line) - wall_pair_integral(
        Known("source"), line, line)) <= 1.0e-12 * abs(expected)
    for rho_max in (MM * (1.0 - 1.0e-9), 0.5 * MM):
        kernel.rho_max = rho_max
        with pytest.raises(RuntimeError, match="rho_max"):
            wall_pair_integral(kernel, line, line)
        with pytest.raises(RuntimeError, match="rho_max"):
            cell_wall_integral(kernel, cell, line)

    good = Known("one")
    for function, first in ((wall_pair_integral, line), (cell_wall_integral, cell)):
        for bad, options, text in (
                (((0.0, 0.0, 1.0), other), {}, "4 numbers"),
                ((first, (0.0, 0.0, math.nan, 0.0)), {}, "f"),
                ((first, (0.0, 0.0, MM, MM)), {}, "along"),
                ((first, (0.0, 0.0, 1.0e-10, 0.0)), {}, "length 0"),
                (((0.0, 0.0, 0.0, 0.0), other), {}, "length 0|degenerate"),
                ((first, other), {"tol": 1.0}, "tol"),
                ((first, other), {"tol": math.nan}, "tol"),
                ((first, other), {"grid": 0}, "grid")):
            with pytest.raises(ValueError, match=text):
                function(good, *bad, **options)
        with pytest.raises(ValueError, match="value"):
            function(7, first, other)


class Ends(Known):
    """`Known("source")` that refuses a distance above its rho_max, as a `SegmentTable` does, and
    keeps the largest distance it is asked for."""

    def __init__(self, rho_max=math.inf):
        super().__init__("source")
        self.rho_max, self.largest = rho_max, 0.0

    def check(self, rho):
        self.largest = max(self.largest, float(np.max(rho)))
        if np.any(rho > self.rho_max):
            raise ValueError(f"rho = {float(np.max(rho))!r} is beyond the table's rho_max")

    def value(self, rho):
        self.check(rho)
        return super().value(rho)

    def repeated_integrals(self, rho):
        self.check(rho)
        return super().repeated_integrals(rho)


@pytest.mark.parametrize("function, shapes", [
    (wall_pair_integral, WALLS["equal"]), (wall_pair_integral, WALLS["parallel"]),
    (wall_pair_integral, WALLS["angle-apart"]), (cell_wall_integral, CELLS["apart"]),
    (cell_wall_integral, CELLS["on-a-side"]),
], ids=["one-line", "parallel", "angle", "cell-apart", "cell-side"])
def test_AD_127d_clip(function, shapes):
    """A table that ends below the largest distance of the pair by rounding, one step of the last
    digit or 5e-13: this distance is taken as rho_max, for the values and the repeated integrals, and
    the table is never asked beyond its end; the mean is the same to 1e-11. 2e-12 too early is an
    error of the rule."""
    shapes = [tuple(value * MM for value in shape) for shape in shapes]
    whole = Ends()
    expected = function(whole, *shapes)
    largest = whole.largest
    for rho_max in (largest, math.nextafter(largest, 0.0), largest * (1.0 - 5.0e-13)):
        table = Ends(rho_max)
        assert abs(function(table, *shapes) - expected) <= 1.0e-11 * abs(expected)
        assert table.largest == rho_max
    with pytest.raises(RuntimeError, match="rho_max"):
        function(Ends(largest * (1.0 - 2.0e-12)), *shapes)


# ------------------------------------------------------------------- the mesh and its unknowns

H, G = 0.762 * MM, 0.3 * MM  # the level of the strips, the interface below it
UNIT = 10**6  # 1 mm in steps of the grid
OPEN = tl.Stack([material(4.34), material(10.2), AIR], [G, H], bottom="pec", z_bottom=0.0)
ONE = tl.Stack([material(4.34), AIR], [H], bottom="pec", z_bottom=0.0)
CLOSED = tl.Stack([material(4.34), AIR], [H], bottom="pec", z_bottom=0.0, top="pec",
                  z_top=2.0 * MM)
STRIP = ((0.0, 0.0, MM, MM, H), (MM, 0.0, 2 * MM, MM, H))
"""Two cells of 1 mm: one unknown of the mesh, through the edge at x = 1 mm."""
ROOFTOP = (("strip", 0, 1, 1.0), ("strip", 1, 3, -1.0))
LEFT, INNER = (0.0, 0.0, 0.0, MM), (MM, 0.0, MM, MM)  # lines
LEFT_LINE, INNER_LINE = (0, 0, 0, UNIT), (UNIT, 0, UNIT, UNIT)


def up(cell):
    """Out of an edge into the wall above it."""
    return ("wall", cell, 1, (1, -1), -1.0)


def down(cell):
    """Out of an edge into the wall below it."""
    return ("wall", cell, -1, (0, 1), -1.0)


def through(cell):
    """Out of the wall below through the edge at its top."""
    return ("wall", cell, 1, (0, 1), 1.0)


def strip(cell, side):
    return ("strip", cell, side, 1.0)


def check_currents(via_mesh):
    """At every edge the currents of the unknowns that leave the sheets through it: their sum is 0
    and their rank the number of sheets less 1; on a `pec` plane the rank is their number."""
    mesh = via_mesh.mesh
    sheets, currents = {}, {}
    boxes = [tuple(round(v * 1e9) for v in cell[:4]) for cell in mesh.cells]
    for cell, (x0, y0, x1, y1) in enumerate(boxes):
        sides = ((x0, y0, x1, y0), (x1, y0, x1, y1), (x0, y1, x1, y1), (x0, y0, x0, y1))
        for side, line in enumerate(sides):
            sheets.setdefault((line, mesh.cells[cell][4]), []).append(("strip", cell, side))
    for number, (line, segment) in enumerate(via_mesh.wall_cells):
        for end, z in enumerate(segment):
            sheets.setdefault((line, z), []).append(("wall", number, end))
    for unknown, halves in enumerate(via_mesh.unknowns):
        for kind, number, *rest in halves:
            if kind == "strip":
                sheet, sigma = (kind, number, rest[0]), rest[1]
            else:
                direction, (c_0, c_1), sigma = rest
                end = {(0, 1): 1, (1, -1): 0}[c_0, c_1]  # t = 1 there
                assert sigma == (direction if end else -direction)  # out of the sheet, or into it
                assert sigma == direction * c_1  # the integral of the divergence
                sheet = kind, number, end
            currents.setdefault(sheet, {})[unknown] = sigma
    planes = {0.0} | ({2.0 * MM} if via_mesh.stack.top == "pec" else set())
    for (_, z), members in sheets.items():
        rows = np.zeros((len(members), len(via_mesh.unknowns)))
        for row, sheet in enumerate(members):
            for unknown, sigma in currents.get(sheet, {}).items():
                rows[row, unknown] = sigma
        if z in planes:
            assert np.linalg.matrix_rank(rows) == len(members)
        else:
            assert np.all(rows.sum(axis=0) == 0)
            assert np.linalg.matrix_rank(rows) == len(members) - 1


def test_AD_123e_unknowns_edges():
    """A wall at an outer and one at an inner edge, foot on the plane, one layer."""
    outer = ViaMesh(mom.Mesh(STRIP), ONE, [(*LEFT, 0.0, H)])
    assert outer.heights == (0.0, H) and outer.segments == ((0.0, H),) and outer.levels == (H,)
    assert outer.wall_cells == ((LEFT_LINE, (0.0, H)),)
    assert outer.walls == ((*LEFT, 0.0, H),) and outer.cuts == () and outer.reported == ()
    assert outer.unknowns == (ROOFTOP, (up(0),), (strip(0, 3), down(0)))
    assert outer.rho_max == pytest.approx(math.sqrt(5.0) * MM, rel=1e-15)
    # the reference cell of an inner edge is the first of its two cells
    inner = ViaMesh(mom.Mesh(STRIP), ONE, [(MM, MM, MM, 0.0, 0.0, H)])  # ends the other way round
    assert inner.walls == ((*INNER, 0.0, H),)
    assert inner.unknowns == (ROOFTOP, (up(0),), (strip(0, 1), down(0)))
    for via_mesh in (outer, inner):
        check_currents(via_mesh)
    with pytest.raises(AttributeError):
        outer.walls = ()


def test_AD_123e_unknowns_tube():
    """A square tube around the first cell; the wall at its edge to the second cell has two sheets
    beside it."""
    tube = [(0.0, 0.0, MM, 0.0), INNER, (0.0, MM, MM, MM), LEFT]
    via_mesh = ViaMesh(mom.Mesh(STRIP), ONE, [(*line, 0.0, H) for line in tube])
    assert [line for line, _ in via_mesh.wall_cells] == [
        (0, 0, UNIT, 0), INNER_LINE, (0, UNIT, UNIT, UNIT), LEFT_LINE]
    assert via_mesh.unknowns == (ROOFTOP, *(one for k in range(4)
                                            for one in ((up(k),), (strip(0, k), down(k)))))
    check_currents(via_mesh)


def test_AD_123e_unknowns_levels():
    """A wall through a height without metal, through a level with metal of two cells, and with a pad
    of one cell; the wall goes on above the strip to a free end."""
    walls = [(*LEFT, 0.0, H)]
    bare = ViaMesh(mom.Mesh(STRIP), OPEN, walls)
    assert bare.segments == ((0.0, G), (G, H)) and bare.levels == (H,)
    assert bare.unknowns == (ROOFTOP, (up(0),), (through(0), up(1)), (strip(0, 3), down(1)))

    pad = ViaMesh(mom.Mesh([*STRIP, (0.0, 0.0, MM, MM, G)]), OPEN, walls)
    assert pad.levels == (G, H)
    assert pad.unknowns == (ROOFTOP, (up(0),), (strip(2, 3), down(0)), (strip(2, 3), up(1)),
                            (strip(0, 3), down(1)))

    two = [(-MM, 0.0, 0.0, MM, G), (0.0, 0.0, MM, MM, G)]  # the wall stands on their inner edge
    metal = ViaMesh(mom.Mesh([*STRIP, *two]), OPEN, walls)
    assert metal.unknowns == (
        (("strip", 2, 1, 1.0), ("strip", 3, 3, -1.0)), ROOFTOP, (up(0),), (strip(2, 1), down(0)),
        (strip(2, 1), up(1)), (strip(0, 3), down(1)))

    free = ViaMesh(mom.Mesh(STRIP), ONE, [(*LEFT, 0.0, 1.5 * MM)], cuts=[1.0 * MM])
    assert free.heights == (0.0, H, 1.0 * MM, 1.5 * MM) and free.cuts == (1.0 * MM,)
    assert free.unknowns == (ROOFTOP, (up(0),), (strip(0, 3), down(0)), (strip(0, 3), up(1)),
                             (through(1), up(2)))
    assert free.segments == ((0.0, H), (H, 1.0 * MM), (1.0 * MM, 1.5 * MM))
    assert len(free.reported) == 1 and "free end at z = 0.0015 m" in free.reported[0]
    for via_mesh in (bare, pad, metal, free):
        check_currents(via_mesh)


def test_AD_123e_unknowns_planes():
    """Foot and top on `pec` planes, apart from any strip; two walls of one line, the upper one given
    first, with a gap between them that is no gap for the unknowns above; a free wall."""
    through_all = ViaMesh(mom.Mesh(STRIP[:1]), CLOSED, [(5 * MM, 0.0, 5 * MM, MM, 0.0, 2 * MM)])
    assert through_all.levels == () and through_all.rho_max == pytest.approx(
        math.sqrt(26.0) * MM, rel=1e-15)
    assert through_all.unknowns == ((up(0),), (through(0), up(1)), (down(1),))

    top, bottom = (*LEFT, H, 2 * MM), (*LEFT, 0.0, H)
    pair = ViaMesh(mom.Mesh(STRIP), CLOSED, [top, (*INNER, 0.0, H), bottom])
    assert pair.wall_cells == ((LEFT_LINE, (0.0, H)), (LEFT_LINE, (H, 2 * MM)),
                               (INNER_LINE, (0.0, H)))
    assert pair.unknowns == (ROOFTOP, (up(0),), (strip(0, 3), down(0)), (strip(0, 3), up(1)),
                             (down(1),), (up(2),), (strip(0, 1), down(2)))

    broken = ViaMesh(mom.Mesh(STRIP), CLOSED, [(*LEFT, 0.0, G), (*LEFT, 0.5 * MM, H)])
    assert broken.segments == ((0.0, G), (0.5 * MM, H))
    assert broken.unknowns == (ROOFTOP, (up(0),), (strip(0, 3), down(1)))
    assert len(broken.reported) == 2

    alone = ViaMesh(mom.Mesh(STRIP), CLOSED, [(5 * MM, 0.0, 5 * MM, MM, 1.0 * MM, 1.5 * MM)])
    assert alone.unknowns == (ROOFTOP,) and alone.segments == () and len(alone.reported) == 2
    assert ViaMesh(mom.Mesh(STRIP), CLOSED, []).unknowns == (ROOFTOP,)
    for via_mesh in (through_all, pair):
        check_currents(via_mesh)


WALL = (*LEFT, 0.0, H)
METAL = tl.Stack([material(4.34), AIR], [H], bottom="metal", z_bottom=0.0,
                 ground=tl.Ground(5.8e7, 35.0e-6))
LOWER = (0.0, 0.0, MM, MM, G)
REFUSED_WALLS = {
    # cells, stack, walls, the wall named, text
    "five": (STRIP, OPEN, [WALL, WALL[:5]], 1, "6 numbers"),
    "nan": (STRIP, OPEN, [(*LEFT, 0.0, math.nan)], 0, "finite"),
    "text": (STRIP, OPEN, [(*LEFT, 0.0, "1")], 0, "real"),
    "upside-down": (STRIP, OPEN, [(*LEFT, H, 0.0)], 0, "z_a < z_b"),
    "no-height": (STRIP, OPEN, [(*LEFT, G, G)], 0, "z_a < z_b"),
    "below": (STRIP, OPEN, [(*LEFT, -G, H)], 0, "outside the stack"),
    "above": (STRIP, CLOSED, [(*LEFT, 0.0, 2.1 * MM)], 0, "outside the stack"),
    "oblique": (STRIP, OPEN, [(0.0, 0.0, MM, MM, 0.0, H)], 0, "along x or along y"),
    "point": (STRIP, OPEN, [(0.0, 0.0, 0.0, 1.0e-10, 0.0, H)], 0, "length 0"),
    "metal": (STRIP, METAL, [WALL], 0, "line charges are missing, a later version"),
    "part-of-a-side": (STRIP, OPEN, [(0.0, 0.0, 0.0, 0.5 * MM, 0.0, H)], 0, "full side"),
    "two-sides": (STRIP, OPEN, [(0.0, 0.0, 2 * MM, 0.0, 0.0, H)], 0, "full side"),
    "inside": (STRIP, OPEN, [(0.5 * MM, 0.0, 0.5 * MM, MM, 0.0, H)], 0, "inside of cell 0"),
    "inside-below": ([*STRIP, (-0.5 * MM, 0.0, 0.5 * MM, MM, G)], OPEN, [WALL], 0,
                     "inside of cell 2"),
    "same": (STRIP, OPEN, [WALL, WALL], 1, "heights in common"),
    "same-overlap": (STRIP, OPEN, [(*LEFT, 0.0, G), (*LEFT, 0.2 * MM, H)], 1, "heights in common"),
    "cross": ([LOWER], OPEN, [(5 * MM, 0.0, 5 * MM, MM, 0.0, H),
                              (4 * MM, 0.5 * MM, 6 * MM, 0.5 * MM, 0.0, H)], 1, "end point"),
    "T": ([LOWER], OPEN, [(5 * MM, 0.0, 5 * MM, MM, 0.0, H),
                          (5 * MM, 0.5 * MM, 6 * MM, 0.5 * MM, 0.0, H)], 1, "end point"),
    "common-part": ([LOWER], OPEN, [(5 * MM, 0.0, 5 * MM, MM, 0.0, H),
                                    (5 * MM, 0.5 * MM, 5 * MM, 2 * MM, 0.0, H)], 1, "end point"),
    "one-height": ([LOWER], OPEN, [(5 * MM, 0.0, 5 * MM, MM, 0.0, G),
                                   (5 * MM, 0.5 * MM, 5 * MM, 2 * MM, G, H)], 1, "end point"),
}


@pytest.mark.parametrize("name", REFUSED_WALLS)
def test_AD_123e_refused(name):
    """Every row of the package's Sec. 4a on walls: a ValueError with the number and the numbers of
    the wall."""
    cells, stack, walls, number, text = REFUSED_WALLS[name]
    with pytest.raises(ValueError, match=text) as error:
        ViaMesh(mom.Mesh(cells), stack, walls)
    assert f"wall {number} " in str(error.value)
    for value in walls[number]:
        assert repr(value) in str(error.value)


def test_AD_123e_refused_not():
    """What is allowed beside the refused: end points in common, lines that cross at heights apart,
    walls of one line that meet at a height, a cell passed by a wall that ends below its level."""
    line, across = (5 * MM, 0.0, 5 * MM, MM), (4 * MM, 0.5 * MM, 6 * MM, 0.5 * MM)
    for walls in ([(*line, 0.0, H), (5 * MM, MM, 5 * MM, 2 * MM, 0.0, H)],
                  [(*line, 0.0, H), (5 * MM, MM, 6 * MM, MM, 0.0, H)],
                  [(*line, 0.0, 0.2 * MM), (*across, G, H)],
                  [(*line, 0.0, G), (*line, G, H)]):
        check_currents(ViaMesh(mom.Mesh(STRIP), OPEN, walls))
    under = ViaMesh(mom.Mesh(STRIP), OPEN, [(0.5 * MM, 0.0, 0.5 * MM, MM, 0.0, G)])
    assert under.unknowns == (ROOFTOP, (up(0),)) and len(under.reported) == 1


def test_AD_123e_refused_others():
    """Heights less than one step of the grid apart (D179), cuts, mesh, stack, a level with a half
    function on a plane."""
    mesh = mom.Mesh(STRIP)
    total = G + 0.2 * MM + 0.262 * MM
    assert total != H and abs(total - H) < 1e-15
    with pytest.raises(ValueError, match=f"{re.escape(repr(min(total, H)))}.*"
                                         f"{re.escape(repr(max(total, H)))}"):
        ViaMesh(mesh, OPEN, [(*LEFT, 0.0, total)])
    with pytest.raises(ValueError, match="one height"):
        ViaMesh(mesh, OPEN, [], cuts=[G + 0.9e-9])
    assert ViaMesh(mesh, OPEN, [], cuts=[G + 1.1e-9]).heights == (0.0, G, G + 1.1e-9, H)
    # a coarser grid of the mesh, 1 um: its step counts
    coarse = mom.Mesh(STRIP, grid=10**6)
    with pytest.raises(ValueError, match="one height"):
        ViaMesh(coarse, OPEN, [], cuts=[G + 0.9e-6])
    for cuts, text in (([math.nan], "cuts"), ([-G], "z ="), ("1", "cuts"), (5, "sequences")):
        with pytest.raises(ValueError, match=text):
            ViaMesh(mesh, OPEN, [WALL], cuts=cuts)
    with pytest.raises(ValueError, match="sequences"):
        ViaMesh(mesh, OPEN, None)
    with pytest.raises(ValueError, match="mesh"):
        ViaMesh(STRIP, OPEN, [])
    with pytest.raises(ValueError, match="Stack"):
        ViaMesh(mesh, None, [])
    with pytest.raises(ValueError, match="plane"):
        ViaMesh(mom.Mesh([(*cell[:4], 0.0) for cell in STRIP]), OPEN, [])


# ------------------------------------------------------------------- tables and arguments


class Flat:
    """A table with one value everywhere."""

    rho_max = 1.0

    def __init__(self, value):
        self.constant = value

    def value(self, rho):
        return np.full(np.shape(rho), self.constant, dtype=complex)

    def repeated_integrals(self, rho):
        return self.constant * rho / 2, self.constant * rho / 6, self.constant * rho**2 / 2


def flat_kernels(via_mesh):
    """Different constants for every table of the walls; `keys` as `via_kernels` makes them."""
    segments, levels = via_mesh.segments, via_mesh.levels
    pairs = [(a, b) for a in segments for b in segments if a <= b]
    keys = [("k_phi", a, b, 0, 0) for a, b in pairs]
    keys += [("k_phi", level, b, 0, 0) for level in levels for b in segments]
    keys += [("g_a_zz", a, b, w, v) for a, b in pairs for w in (0, 1) for v in (0, 1)
             if a != b or w <= v]
    keys += [("c_phi", a, b, 0, v) for a in (*segments, *levels) for b in segments for v in (0, 1)]
    size = {"k_phi": 700.0, "g_a_zz": 900.0, "c_phi": 4.0e5}
    return {key: Flat(size[key[0]] * complex(1.0 + 0.1 * k, 0.03 * k)) for k, key in enumerate(keys)}


APART = (5 * MM, 0.0, 5 * MM, MM)
"""A line that touches no cell of `STRIP`."""
CLOSED_MAGNETIC = tl.Stack([material(4.0, 1.5), material(10.0, 2.5)], [G], bottom="pec",
                           z_bottom=0.0, top="pec", z_top=1.0 * MM)


def test_AD_126b_by_hand():
    """A wall between two planes through two magnetic materials, every kernel a constant: the entries
    of foot, middle and top by hand from the table of via-assembly.md Sec. 5, and the exchanged G
    with its factor mu_t eps_z of the field over that of the source."""
    omega = 2.0e9 * math.pi
    via_mesh = ViaMesh(mom.Mesh([LOWER]), CLOSED_MAGNETIC, [(*APART, 0.0, 1.0 * MM)])
    assert via_mesh.unknowns == ((up(0),), (through(0), up(1)), (down(1),))
    kernels = flat_kernels(via_mesh)
    a, b = (0.0, G), (G, 1.0 * MM)
    length = {a: G, b: 0.7 * MM}

    def k(p, q):
        return kernels["k_phi", *sorted((p, q)), 0, 0].constant

    def c(p, q, v):
        return kernels["c_phi", p, q, 0, v].constant

    def g(p, q, w, v):
        if ("g_a_zz", p, q, w, v) in kernels:
            return kernels["g_a_zz", p, q, w, v].constant
        factor = {(a, a): 1.0, (b, b): 1.0, (b, a): 2.5 * 10.0 / (1.5 * 4.0)}[p, q]
        return factor * kernels["g_a_zz", q, p, v, w].constant

    # segment, current direction, (c_0, c_1), charge
    unknowns = ([(a, 1, (1, -1), -1)], [(a, 1, (0, 1), 1), (b, 1, (1, -1), -1)],
                [(b, -1, (0, 1), -1)])
    expected = np.zeros((3, 3), dtype=complex)
    for i in range(3):
        for j in range(3):
            for p, d_p, c_p, sigma_p in unknowns[i]:
                for q, d_q, c_q, sigma_q in unknowns[j]:
                    charge = sigma_p * sigma_q * k(p, q) + sigma_p * d_q * length[q] * sum(
                        c_q[v] * c(p, q, v) for v in (0, 1))
                    current = d_p * d_q * length[p] * length[q] * sum(
                        c_p[w] * c_q[v] * g(p, q, w, v) for w in (0, 1) for v in (0, 1))
                    expected[i, j] += (charge / (1j * omega * tl.EPS_0)
                                       + 1j * omega * tl.MU_0 * current)
    result = via_matrix(via_mesh, kernels, omega)
    for i in range(3):
        for j in range(3):  # formed for i <= j, mirrored
            exact = expected[min(i, j), max(i, j)]
            assert abs(result.matrix[i, j] - exact) <= 1.0e-7 * abs(exact), (i, j)
    whole, _, _ = both_triangles(via_mesh, kernels, omega, result.matrix)
    assert np.max(np.abs(whole - expected) / np.abs(expected)) <= 1.0e-7
    assert result.engine == "python" and result.settings == {}
    # one line: one integral per table and weight that is used: 3 of K^Phi, 10 of G^A_zz, 7 of C^Phi
    # (charge above, current of weight 1 - u below occurs only below the diagonal)
    assert result.reported == ("20 integrals of a wall with a wall, a cell or an edge",)


def test_AD_126b_refused():
    """Kernels that do not fit, bad arguments, nan: a ValueError that names them."""
    omega = 2.0e9 * math.pi
    via_mesh = ViaMesh(mom.Mesh([LOWER]), CLOSED_MAGNETIC, [(*APART, 0.0, 1.0 * MM)])
    kernels = flat_kernels(via_mesh)
    for key in kernels:
        with pytest.raises(ValueError, match=re.escape(repr(key))):
            via_matrix(via_mesh, {one: kernels[one] for one in kernels if one != key}, omega)

    def changed(**attributes):
        key = ("c_phi", (G, MM), (0.0, G), 0, 1)
        table = Flat(kernels[key].constant)
        for name, value in attributes.items():
            setattr(table, name, value)
        return {**kernels, key: table}

    with pytest.raises(ValueError, match="rho_max"):
        via_matrix(via_mesh, changed(rho_max=0.99 * via_mesh.rho_max), omega)
    assert np.all(np.isfinite(via_matrix(via_mesh, changed(rho_max=via_mesh.rho_max), omega).matrix))
    with pytest.raises(ValueError, match="c_phi.*wavelength"):
        via_matrix(via_mesh, changed(wavelength=1.0), omega)
    with pytest.raises(ValueError, match="no method 'value'"):
        via_matrix(via_mesh, changed(value=None), omega)
    # D185: 1e-12 of the wavelength 2 pi/(k_0 sqrt(10 x 2.5)); an omega formed in another order is
    # the same frequency
    wavelength = 2.0 * math.pi / (omega * math.sqrt(tl.MU_0 * tl.EPS_0) * 5.0)
    kept = changed(wavelength=wavelength)
    for same in (omega, math.nextafter(omega, 0.0), math.nextafter(omega, math.inf),
                 omega * (1.0 + 0.5e-12), omega * (1.0 - 0.5e-12)):
        assert np.all(np.isfinite(via_matrix(via_mesh, kept, same).matrix))
    for factor in (1.0 + 2.0e-12, 1.0 - 2.0e-12, 1.0 + 1.0e-9, 1.0 - 1.0e-9, 2.0):
        with pytest.raises(ValueError, match="c_phi.*wavelength.*another frequency"):
            via_matrix(via_mesh, kept, omega * factor)
    for bad in (math.nan, None, math.inf):
        with pytest.raises(ValueError, match="c_phi.*wavelength"):
            via_matrix(via_mesh, changed(wavelength=bad), omega)
    for bad in (math.nan, math.inf):
        # C^Phi of a charge in the upper, a current in the lower segment, for i <= j: only (1, 1)
        with (pytest.raises(ValueError, match=r"\b1, 1\b|\b1\]\[1\b"),
              np.errstate(invalid="ignore")):
            via_matrix(via_mesh, changed(constant=bad), omega)
    for arguments, options, text in (
            ((None, kernels, omega), {}, "ViaMesh"), ((via_mesh, [], omega), {}, "mapping"),
            ((via_mesh, kernels, 0.0), {}, "omega"), ((via_mesh, kernels, math.nan), {}, "omega"),
            ((via_mesh, kernels, omega), {"pair_tol": 1.0}, "pair_tol")):
        with pytest.raises(ValueError, match=text):
            via_matrix(*arguments, **options)
    assert via_matrix(via_mesh, kernels, omega, pair_tol=1.0e-10).settings == {"pair_tol": 1.0e-10}


def test_AD_145d_via_kernels(monkeypatch):
    """The keys of the tables of a pad of one cell (a level that carries only a junction half), the
    options of every table, and what is refused before the first of them."""
    via_mesh = ViaMesh(mom.Mesh([*STRIP, LOWER]), OPEN, [WALL])
    made = []

    def segment(kind, stack, omega, one, two, rho_max, **options):
        made.append((stack, omega, rho_max, options))
        return kind, one, two

    def strips(stack, omega, z_m, z_n, rho_max, **options):
        made.append((stack, omega, rho_max, options))
        assert options["engine"] == "native" and ("c_retry" in options) == (z_m != z_n)
        return ("g_a_xx", z_m, z_n), ("k_phi", z_m, z_n)

    monkeypatch.setattr(segment_tables, "segment_table", segment)
    monkeypatch.setattr(tables, "_kernel_tables", strips)
    omega = 1.0e9
    found = via_kernels(via_mesh, omega, engine="native", tau_tab=1.0e-5, c_retry=2.0)
    walls = set(flat_kernels(via_mesh))
    assert set(found) == walls | {(kind, one, two) for kind in ("g_a_xx", "k_phi")
                                  for one, two in ((G, G), (G, H), (H, H))}
    n, m = 2, 2
    assert len(walls) == n * (n + 1) // 2 + n * m + 3 * n + 2 * n * (n - 1) + 2 * n**2 + 2 * n * m
    assert len(made) == len(walls) + 3
    for key, table in found.items():
        assert table == key[:3]
    for stack, one, rho_max, options in made:
        assert stack is OPEN and one == omega and rho_max == via_mesh.rho_max
        assert options["tau_tab"] == 1.0e-5

    made.clear()
    no_decay = tl.Stack([tl.Layer(-4.0, 3.0, 1.0, 1.0), AIR], [H], bottom="pec", z_bottom=0.0)
    for arguments, options, text in (
            ((None, omega), {}, "ViaMesh"), ((via_mesh, 0.0), {}, "omega"),
            ((via_mesh, omega), {"engine": "c++"}, "engine"),
            ((via_mesh, omega), {"tau_tabb": 1.0}, "tau_tabb"),
            ((ViaMesh(mom.Mesh(STRIP), no_decay, [WALL]), omega), {}, "layer 1 .*nothing decays")):
        with pytest.raises(ValueError, match=text):
            via_kernels(*arguments, **options)
    with pytest.raises(ValueError, match="layer 1 .*nothing decays"):
        via_matrix(ViaMesh(mom.Mesh(STRIP), no_decay, [WALL]), found, omega)
    assert made == []


def test_AD_145d_via_kernels_errors(monkeypatch):
    """An error of the driver names the key of the table, keeps its type and its text: each table of
    a wall in turn; the two of a pair of strip levels, which are made together; the driver itself."""
    omega = 2.0e9 * math.pi
    inside = ViaMesh(mom.Mesh([LOWER]), CLOSED_MAGNETIC, [(*APART, 0.0, 1.0 * MM)])
    first = ("k_phi", (0.0, G), (0.0, G), 0, 0)
    with pytest.raises(ValueError, match=re.escape(repr(first)) + ".*j_max = 4") as caught:
        via_kernels(inside, omega, tail_options={"j_max": 4})
    assert isinstance(caught.value.__cause__, ValueError)

    via_mesh = ViaMesh(mom.Mesh([*STRIP, LOWER]), OPEN, [WALL])
    refused = []

    def segment(kind, stack, omega, one, two, rho_max, *, field_weight, source_weight):
        if (kind, one, two, field_weight, source_weight) in refused:
            raise sommerfeld.TailResidualError("has not decayed")

    def strips(stack, omega, z_m, z_n, rho_max, **options):
        if (z_m, z_n) in refused:
            raise ValueError("not converged")
        return None, None

    monkeypatch.setattr(segment_tables, "segment_table", segment)
    monkeypatch.setattr(tables, "_kernel_tables", strips)
    for key in flat_kernels(via_mesh):
        refused[:] = [key]
        with pytest.raises(sommerfeld.TailResidualError,
                           match=re.escape(repr(key)) + ".*has not decayed"):
            via_kernels(via_mesh, omega)
    for levels in ((G, G), (G, H), (H, H)):
        refused[:] = [levels]
        with pytest.raises(ValueError, match="not converged") as caught:
            via_kernels(via_mesh, omega)
        for kind in ("g_a_xx", "k_phi"):
            assert repr((kind, *levels)) in str(caught.value)
    refused.clear()
    assert len(via_kernels(via_mesh, omega)) == len(flat_kernels(via_mesh)) + 6


def test_AD_145d_uniaxial_gap():
    """eps_t/eps_z = 1/4 beside a gap, which the driver refused before WP-08t: zeta is the stretched
    distance, half the gap (D182). Oracle: the isotropic partner, eps_r = 4 and half the thickness
    (docs/derivations/uniaxial-layers.md Sec. 1, a = 2, mu left at 1), at 1 MHz, where the charge
    alone counts: mean over the segment, 1e-5."""
    stack = tl.Stack([tl.Layer(2.0, 8.0, 1.0, 1.0), AIR], [H], bottom="pec", z_bottom=0.0)
    partner = tl.Stack([material(4.0), AIR], [H / 2.0], bottom="pec", z_bottom=0.0)
    rho = np.array([0.0, 0.1, 1.0, 5.0]) * MM
    for omega in (2.0e6 * math.pi, 2.0e10 * math.pi):
        table = segment_tables.segment_table("k_phi", stack, omega, H, (0.0, G), 5.0 * MM)
        assert table.depth_limit_pieces == 0 and table.accuracy == table.tau_tab
        assert table.scale == pytest.approx(min(H - G, G) / 2.0, rel=1e-12)
        if omega < 1.0e8:
            exact = segment_tables.segment_table("k_phi", partner, omega, H / 2.0, (0.0, G / 2.0),
                                                 5.0 * MM).value(rho)
            assert np.max(np.abs(table.value(rho) - exact) / np.abs(exact)) <= 1.0e-5


# ------------------------------------------------------------------- the matrix


def both_triangles(via_mesh, kernels, omega, matrix):
    """(the matrix with every entry formed, its K part, its C and G part): the entries below the
    diagonal, which `via_matrix` mirrors, formed as those above it. The parts without the pairs of
    two strips."""
    fill = vias._WallFill(vias._halves_of(via_mesh, vias._cell_corners(via_mesh.mesh)), kernels,
                          omega, via_mesh.mesh.grid, mom.PAIR_TOL)
    count = len(matrix)
    parts = np.array([[fill.entry(i, j) for j in range(count)] for i in range(count)])
    walls = parts.sum(axis=2)
    below = np.tril(np.ones((count, count), dtype=bool), -1)
    return np.where(below, matrix - walls.T + walls, matrix), parts[:, :, 0], parts[:, :, 1]


def loop_board(stack, *, cuts=(), image=False):
    """A strip 3 mm x 1.6 mm (6 x 2 cells) at 0.762 mm with a wall at each end, down to the plane, or
    to a second strip as far below z = 0: `ViaMesh`."""
    levels = (-H, H) if image else (H,)
    cells = [(0.5 * i * MM, 0.8 * j * MM, 0.5 * (i + 1) * MM, 0.8 * (j + 1) * MM, z) for z in levels
             for j in range(2) for i in range(6)]
    walls = [(x, 0.8 * j * MM, x, 0.8 * (j + 1) * MM, -H if image else 0.0, H)
             for x in (0.0, 3.0 * MM) for j in range(2)]
    return ViaMesh(mom.Mesh(cells), stack, walls, cuts=cuts)


def voltage(via_mesh, x=1.5 * MM):
    """1 V across the cut at x of the strip, in the direction of +x; on the image strip against
    it."""
    mesh = via_mesh.mesh
    v = np.zeros(len(via_mesh.unknowns))
    for i in range(mesh.n_x):
        cell = mesh.cells[mesh.rooftops[i][0]]
        if abs(cell[2] - x) < 1.0e-9:
            v[i] = 1.0 if cell[4] > 0.0 else -1.0
    assert np.count_nonzero(v) == 2 * len(via_mesh.levels)
    return v


def impedance(via_mesh, matrix, v):
    """Z of the cut where v = 1: 1 V over the current through it."""
    current = np.linalg.solve(matrix, v)
    return 1.0 / np.sum(current[v > 0])


def solved(stack, frequency, **options):
    """(mesh, tables, matrix, Z) of a loop board."""
    omega = 2.0 * math.pi * frequency
    via_mesh = loop_board(stack, **options)
    kernels = via_kernels(via_mesh, omega)
    result = via_matrix(via_mesh, kernels, omega)
    return via_mesh, kernels, result, impedance(via_mesh, result.matrix, voltage(via_mesh))


def check_symmetry(name, via_mesh, kernels, result, frequency):
    """Both triangles, formed with the places exchanged: a) the K part 1e-12, b) the C and G part
    1e-6 of its largest entry, c) L from the whole matrix 1e-8."""
    omega = 2.0 * math.pi * frequency
    whole, charges, currents = both_triangles(via_mesh, kernels, omega, result.matrix)
    errors = [np.max(np.abs(part - part.T)) / np.max(np.abs(part)) for part in (charges, currents)]
    v = voltage(via_mesh)
    one, two = (impedance(via_mesh, matrix, v).imag for matrix in (result.matrix, whole))
    log("AD_126b_symmetry", board=name, k_part=errors[0], c_g_part=errors[1],
        inductance=abs(two - one) / one, limits=(1e-12, 1e-6, 1e-8))
    assert errors[0] <= 1.0e-12
    assert errors[1] <= 1.0e-6
    assert abs(two - one) <= 1.0e-8 * one


LOOP_AIR = tl.Stack([AIR], [], bottom="pec", z_bottom=0.0)
LOOP_ONE = tl.Stack([material(4.34), AIR], [H], bottom="pec", z_bottom=0.0)
INDUCTANCE = 1.098352317e-9
"""L in H of the loop in air at 5 MHz, by `test_AD_126b_materials[air]`; the others are compared with
it."""
INDUCTANCE_ONE = 1.0983524136e-9
"""The same on one layer of eps_r 4.34, by `test_AD_126b_materials[one]`; `_cut` compares with it."""


@pytest.mark.parametrize("name, stack", [("air", LOOP_AIR), ("one", LOOP_ONE), ("two", OPEN)],
                         ids=["air", "one", "two"])
def test_AD_126b_materials(name, stack):
    """A loop of strip and two walls over the plane at 5 MHz: in air, on eps_r 4.34, on 4.34 below
    10.2. A magnetostatic inductance does not see eps: the same L, 1e-6; the trial has 1.09835 nH.
    Both triangles of each matrix (`check_symmetry`)."""
    via_mesh, kernels, result, z = solved(stack, 5.0e6)
    inductance = z.imag / (2.0e6 * math.pi * 5.0)
    log("AD_126b_materials", board=name, inductance=inductance, tables=len(kernels),
        error=abs(inductance / INDUCTANCE - 1.0), limit=1e-6)
    if name in ("air", "one"):  # the stored values
        stored = {"air": INDUCTANCE, "one": INDUCTANCE_ONE}[name]
        assert inductance == pytest.approx(stored, rel=1.0e-9)
    assert abs(inductance - INDUCTANCE) <= 1.0e-6 * INDUCTANCE
    assert abs(inductance - 1.09835e-9) <= 1.0e-5 * 1.09835e-9
    assert result.engine == "python"
    check_symmetry(name, via_mesh, kernels, result, 5.0e6)


def test_AD_126b_symmetry():
    """Both triangles for a loop on two magnetic materials, mu_r 1.5 below 2.5, eps_r 4.34 below
    10.2: the exchanged tables of G^A_zz carry the ratio of mu_t eps_z, their weights exchanged."""
    stack = tl.Stack([material(4.34, 1.5), material(10.2, 2.5), AIR], [G, H], bottom="pec",
                     z_bottom=0.0)
    via_mesh, kernels, result, _ = solved(stack, 5.0e6)
    check_symmetry("magnetic", via_mesh, kernels, result, 5.0e6)


# (58) by plain quadrature


def gauss_points(via_mesh, half, order=10):
    """A half function on a Gauss net: (points, T dS there, div T dS, box of the support in m)."""
    x, weights = np.polynomial.legendre.leggauss(order)
    x, weights = (x + 1.0) / 2.0, weights / 2.0
    kind, number, *rest = half
    s, t = (one.ravel() for one in np.meshgrid(x, x, indexing="ij"))
    area = np.outer(weights, weights).ravel()  # of the unit square
    if kind == "strip":
        x0, y0, x1, y1, z = via_mesh.mesh.cells[number]
        side, sigma = rest
        across = {0: 1.0 - t, 1: s, 2: t, 3: 1.0 - s}[side]  # 0 to 1 towards the edge
        outward = {0: (0, -1, 0), 1: (1, 0, 0), 2: (0, 1, 0), 3: (-1, 0, 0)}[side]
        width, length = (x1 - x0, y1 - y0) if side in (0, 2) else (y1 - y0, x1 - x0)
        points = np.stack([x0 + s * (x1 - x0), y0 + t * (y1 - y0), np.full(len(s), z)])
        # unit current through the edge, out of the half for sigma = +1
        density = sigma * np.outer(outward, across / width)
        box = (x0, y0, z, x1, y1, z)
    else:
        direction, (c_0, c_1), sigma = rest
        line, (z_a, z_b) = via_mesh.wall_cells[number]
        x0, y0, x1, y1 = (one / via_mesh.mesh.grid for one in line)
        width, length = math.hypot(x1 - x0, y1 - y0), z_b - z_a
        points = np.stack([x0 + s * (x1 - x0), y0 + s * (y1 - y0), z_a + t * length])
        density = np.outer((0, 0, 1), direction * (c_0 + c_1 * t) / width)
        box = (x0, y0, z_a, x1, y1, z_b)
    return points, density * area * width * length, sigma * area, box


def box_gap(one, two):
    return math.sqrt(sum(max(two[k] - one[k + 3], one[k] - two[k + 3], 0.0)**2 for k in range(3)))


def test_AD_126b_entries():
    """Strips and walls in one lossy magnetic material, both ends of the stack open, 5 GHz, one
    further cut of the heights, a wall at each end (one goes on above the strip) and one along the
    strip: every entry of two unknowns at least one cell apart. Oracle: (58), j omega mu_0 mu
    int int T . T' g + 1/(j omega eps_0 eps) int int div T div' T' g, g = e^{-jkR}/(4 pi R), by
    Gauss sums of 10^2 points over each half; 1e-5 of the entry, or, for one below 1e-3 of the
    largest entry of the matrix, 1e-5 of the largest of those compared (the charges of two halves
    cancel there: the error is that of the tables)."""
    eps, mu = 3.1 - 0.06j, 1.4 - 0.03j
    stack = tl.Stack([material(eps, mu)], [])
    omega = 2.0 * math.pi * 5.0e9
    z = 0.6 * MM
    cells = [(k * MM, 0.0, (k + 1) * MM, 0.8 * MM, z) for k in range(4)]
    walls = [(0.0, 0.0, 0.0, 0.8 * MM, 0.0, z), (4 * MM, 0.0, 4 * MM, 0.8 * MM, 0.0, 0.9 * MM),
             (MM, 0.0, 2 * MM, 0.0, 0.0, z)]
    via_mesh = ViaMesh(mom.Mesh(cells), stack, walls, cuts=[G])
    assert len(via_mesh.unknowns) == 3 + 2 + 3 + 2 and len(via_mesh.reported) == 4
    result = via_matrix(via_mesh, via_kernels(via_mesh, omega), omega)
    nets = [[gauss_points(via_mesh, half) for half in unknown] for unknown in via_mesh.unknowns]
    wavenumber = omega * math.sqrt(tl.MU_0 * tl.EPS_0) * cmath.sqrt(eps * mu)

    def plain(p, q):
        distance = np.sqrt(sum((p[0][k][:, None] - q[0][k][None, :])**2 for k in range(3)))
        green = np.exp(-1j * wavenumber * distance) / (4.0 * math.pi * distance)
        currents = sum(p[1][k] @ green @ q[1][k] for k in range(3))
        return (1j * omega * tl.MU_0 * mu * currents
                + p[2] @ green @ q[2] / (1j * omega * tl.EPS_0 * eps))

    pairs, strips_and_walls = {}, 0
    for i, first in enumerate(nets):
        for j, second in enumerate(nets):
            if min(box_gap(p[3], q[3]) for p in first for q in second) < MM * (1.0 - 1.0e-9):
                continue
            pairs[i, j] = sum(plain(p, q) for p in first for q in second)
            strips_and_walls += (i < 3) != (j < 3)
    top = max(abs(one) for one in pairs.values())
    limit = 1.0e-3 * np.max(np.abs(result.matrix))
    errors = {pair: abs(result.matrix[pair] - exact) / (abs(exact) if abs(exact) >= limit else top)
              for pair, exact in pairs.items()}
    log("AD_126b_entries", largest=max(errors.values()), limit=1e-5, entries=len(errors))
    assert len(errors) >= 30 and strips_and_walls >= 10
    assert max(errors.values()) <= 1.0e-5, max(errors, key=errors.get)


# ------------------------------------------------------------------- circuits


def test_AD_126b_image():
    """The loop in air over the plane against two strips and two walls through both halves of the
    height, 1 V across both cuts in opposite directions, at 1 GHz: the same Z of one cut, 1e-7."""
    *_, one = solved(LOOP_AIR, 1.0e9)
    *_, two = solved(tl.Stack([AIR], []), 1.0e9, image=True, cuts=[0.0])
    log("AD_126b_image", error=abs(two - one) / abs(one), limit=1e-7,
        inductance=one.imag / (2.0e9 * math.pi))
    assert abs(two - one) <= 1.0e-7 * abs(one)


TUBES = [  # cells, mm: a strip with a bend, 5 cells, and a pad below its first cell
    (0.1, 0.2, 0.7, 0.7, H), (0.7, 0.2, 1.3, 0.7, H), (1.3, 0.2, 1.9, 0.7, H),
    (1.3, 0.7, 1.9, 1.2, H), (1.3, 1.2, 1.9, 1.7, H), (0.1, 0.2, 0.7, 0.7, G),
    (1.3, 1.2, 1.9, 1.7, G)]


def tubes(turned=False, backwards=False, shift=(0.0, 0.0)):
    """Two square tubes, below the first and the last cell of the strip, each with a pad of one cell
    on the interface: (`ViaMesh`, the voltage across the cut between the second and third cell)."""
    def place(x, y):
        x, y = x + shift[0], y + shift[1]
        return (-y * MM, x * MM) if turned else (x * MM, y * MM)

    cells = []
    for x0, y0, x1, y1, z in TUBES:
        (xa, ya), (xb, yb) = place(x0, y0), place(x1, y1)
        cells.append((min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb), z))
    walls = []
    for number in (0, 4):
        x0, y0, x1, y1, _ = cells[number]
        walls += [(*line, 0.0, H) for line in ((x0, y0, x1, y0), (x1, y0, x1, y1),
                                               (x0, y1, x1, y1), (x0, y0, x0, y1))]
    order = list(range(len(cells)))[::-1 if backwards else 1]
    via_mesh = ViaMesh(mom.Mesh([cells[k] for k in order]), OPEN, walls)
    v = np.zeros(len(via_mesh.unknowns))
    for i, unknown in enumerate(via_mesh.unknowns):
        if all(half[0] == "strip" for half in unknown) and {order[half[1]]
                                                            for half in unknown} == {1, 2}:
            v[i] = 1.0
    assert np.count_nonzero(v) == 1
    return via_mesh, v


def test_AD_126b_turned():
    """Two tubes with pads on the level between two materials, 3 GHz: the board turned by 90 degrees,
    with the cells in reverse order, both, and moved; the same Z, 1e-8. The pads carry only halves
    of junctions. The tables do not know the directions: made once. The moved board, whose
    positions in m are rounded in other places, has as many different integrals: equal pairs are
    found on the grid integers."""
    omega = 2.0 * math.pi * 3.0e9
    boards = [tubes(turned, backwards) for turned in (False, True) for backwards in (False, True)]
    boards.append(tubes(shift=(12.3, -4.7)))
    first = boards[0][0]
    # four edges per tube: foot 1, at the pad 2, at the strip 1
    assert len(first.unknowns) == 4 + 8 * 4 and first.levels == (G, H)
    check_currents(first)
    # the diagonals are equal but for the last digit
    assert all(one.rho_max == pytest.approx(first.rho_max, rel=1e-14) for one, _ in boards)
    kernels = via_kernels(max((one for one, _ in boards), key=lambda one: one.rho_max), omega)
    found, counts = [], []
    for via_mesh, v in boards:
        result = via_matrix(via_mesh, kernels, omega)
        found.append(impedance(via_mesh, result.matrix, v))
        counts.append(result.reported)
    assert counts[0] == counts[-1] and "integrals" in counts[0][0]
    errors = [abs(z - found[0]) / abs(found[0]) for z in found[1:]]
    log("AD_126b_turned", errors=errors, limit=1e-8, z=str(found[0]), tables=len(kernels))
    assert max(errors) <= 1.0e-8


CUT_3GHZ = 0.00364448068 + 21.468959497j
"""Z in ohm of the loop on two layers of one material at 3 GHz, by `test_AD_126b_cut[layers-3GHz]`;
the board with a cut is compared with it."""


@pytest.mark.parametrize("frequency", [5.0e6, 3.0e9], ids=["5MHz", "3GHz"])
@pytest.mark.parametrize("name", ["layers", "cut"])
def test_AD_126b_cut(name, frequency):
    """One material as two layers, and as one layer with a cut of the heights: at 5 MHz the Z of the
    one layer without a cut (`test_AD_126b_materials[one]`), at 3 GHz, where another basis gives
    another Z, that of the two layers, which has the same unknowns; 1e-7."""
    fr4 = material(4.34)
    layers = tl.Stack([fr4, fr4, AIR], [G, H], bottom="pec", z_bottom=0.0)
    stack, cuts = (layers, ()) if name == "layers" else (LOOP_ONE, (G,))
    via_mesh, *_, z = solved(stack, frequency, cuts=cuts)
    assert via_mesh.segments == ((0.0, G), (G, H))
    exact = 2.0e6j * math.pi * 5.0 * INDUCTANCE_ONE if frequency == 5.0e6 else CUT_3GHZ
    error = abs(z - exact) / abs(exact)
    log("AD_126b_cut", board=name, frequency=frequency, z=repr(z), error=error, limit=1e-7)
    if (name, frequency) == ("layers", 3.0e9):
        assert error <= 1.0e-9
    assert error <= 1.0e-7


INDUCTANCE_50MHZ = 1.098356817e-9
"""L in H of the loop in air at 50 MHz, by `test_AD_126b_radiation`; the board with a lid is compared
with it."""


def test_AD_126b_radiation():
    """Re Z of the loop in air at 50 MHz against the radiation of a small loop with its image,
    eta_0 k^4 (2A)^2/(12 pi), A = length x height: a magnetic dipole of area A' in free space has
    R = eta_0 k^4 A'^2/(6 pi); the loop and its image have A' = 2A, and half of the power and of the
    voltage belongs to the half above the plane; 1e-4."""
    *_, z = solved(LOOP_AIR, 50.0e6)
    k = 2.0 * math.pi * 50.0e6 * math.sqrt(tl.MU_0 * tl.EPS_0)
    exact = math.sqrt(tl.MU_0 / tl.EPS_0) * k**4 * (2.0 * 3.0 * MM * H)**2 / (12.0 * math.pi)
    inductance = z.imag / (2.0 * math.pi * 50.0e6)
    log("AD_126b_radiation", error=abs(z.real / exact - 1.0), limit=1e-4, inductance=inductance)
    assert abs(z.real - exact) <= 1.0e-4 * exact
    assert inductance == pytest.approx(INDUCTANCE_50MHZ, rel=1.0e-9)


def test_AD_126b_lid():
    """A `pec` plane 400 mm above the loop, 50 MHz: L of the open board, 1e-6."""
    lid = tl.Stack([AIR], [], bottom="pec", z_bottom=0.0, top="pec", z_top=400.0 * MM)
    *_, z = solved(lid, 50.0e6)
    inductance = z.imag / (2.0 * math.pi * 50.0e6)
    log("AD_126b_lid", inductance=inductance, limit=1e-6,
        error=abs(inductance / INDUCTANCE_50MHZ - 1.0))
    assert abs(inductance - INDUCTANCE_50MHZ) <= 1.0e-6 * INDUCTANCE_50MHZ


def test_AD_126b_cube():
    """A cube of 1 mm in free space at 1 MHz, one constant charge per cell, 2 x 2 cells a face, at
    one potential: walls by (A) to (C), horizontal faces by `mom.cell_pair_integral`. The six faces
    carry the same charge, 1e-7; the capacitance is 0.6488 x 4 pi eps_0 a for this mesh (trial;
    fine meshes: 0.6607), 1e-4."""
    a = 1.0 * MM
    stack = tl.Stack([AIR], [])
    omega = 2.0 * math.pi * 1.0e6
    segments = ((0.0, a / 2), (a / 2, a))
    rho_max = 1.5 * a
    kernels = {("k_phi", *places): segment_tables.segment_table("k_phi", stack, omega, *places,
                                                                rho_max)
               for places in ((segments[0], segments[0]), (segments[0], segments[1]),
                              *((level, one) for level in (0.0, a) for one in segments))}
    # the same by translation and reflection: one pair of levels, one segment with itself
    kernels["k_phi", segments[1], segments[1]] = kernels["k_phi", segments[0], segments[0]]
    flat = {0.0: tables.kernel_table("k_phi", stack, omega, 0.0, 0.0, rho_max),
            a: tables.kernel_table("k_phi", stack, omega, 0.0, a, rho_max)}
    half = (0.0, a / 2)
    panels = []  # (face, place, box)
    for face, level in enumerate((0.0, a)):
        panels += [(face, level, (x, y, x + a / 2, y + a / 2)) for x in half for y in half]
    for x in half:
        for segment in segments:
            for face, at in ((2, 0.0), (3, a)):
                panels.append((face, segment, (x, at, x + a / 2, at)))
                panels.append((face + 2, segment, (at, x, at, x + a / 2)))

    def mean(p, q):
        (_, one, box), (_, two, other) = p, q
        if isinstance(one, tuple) and isinstance(two, tuple):
            return wall_pair_integral(kernels["k_phi", *sorted((one, two))], box, other)
        if isinstance(two, tuple):
            return cell_wall_integral(kernels["k_phi", one, two], box, other)
        if isinstance(one, tuple):
            return mean(q, p)
        value = mom.cell_pair_integral(flat[abs(one - two)], stack, (*box, 0.0), "1",
                                       (*other, abs(one - two)), "1").value
        return value / (a / 2)**4

    potentials = np.array([[mean(p, q) for q in panels] for p in panels])
    charges = np.linalg.solve(potentials, np.ones(24))
    faces = np.array([sum(charges[k] for k in range(24) if panels[k][0] == face)
                      for face in range(6)])
    spread = np.max(np.abs(faces - np.mean(faces))) / abs(np.mean(faces))
    capacitance = np.sum(charges).real / (4.0 * math.pi * a)
    log("AD_126b_cube", spread=spread, limit=1e-7, capacitance=capacitance)
    assert spread <= 1.0e-7
    assert abs(capacitance - 0.6488) <= 1.0e-4


@pytest.mark.parametrize("walls", [(), (WALL,)], ids=["none", "one"])
def test_AD_126b_strips(walls):
    """Without walls the matrix and what is reported are those of `z_matrix` in Python; with a wall
    the block of the strips is: `==`."""
    omega = 2.0 * math.pi * 5.0e9
    mesh = mom.Mesh([(k * MM, j * MM, (k + 1) * MM, (j + 1) * MM, H) for j in range(2)
                     for k in range(3)])
    via_mesh = ViaMesh(mesh, ONE, walls)
    kernels = via_kernels(via_mesh, omega)
    strips = mom.z_matrix(mesh, kernels, ONE, omega, engine="python")
    result = via_matrix(via_mesh, kernels, omega)
    n = len(mesh.rooftops)
    assert np.array_equal(result.matrix[:n, :n], strips.matrix)
    assert len(result.matrix) == n + 2 * len(walls)
    assert np.array_equal(result.matrix, result.matrix.T)
    assert result.max_cell_d == strips.max_cell_d and result.engine == "python"
    if not walls:
        assert (result.near_pairs, result.far_pairs) == (strips.near_pairs, strips.far_pairs)
        assert result.reported == strips.reported and result.settings == strips.settings
        assert len(kernels) == 2
        same = mom.mesh_kernels(mesh, ONE, omega)
        assert same.keys() == kernels.keys()


def test_AD_126b_reports():
    """The number of the integrals with a wall, the free ends, and a segment longer than a tenth of
    the guided wavelength, by the rule of the cells (D100)."""
    omega = 2.0 * math.pi * 10.0e9  # 30 mm / sqrt(4) / 10 = 1.5 mm in the layer
    stack = tl.Stack([material(4.0), material(4.0)], [1.4 * MM], bottom="pec", z_bottom=0.0,
                     top="pec", z_top=3.1 * MM)
    via_mesh = ViaMesh(mom.Mesh(STRIP[:1]), stack, [(*APART, 0.0, 3.1 * MM),
                                                    (0.0, 5 * MM, MM, 5 * MM, 0.0, 0.7 * MM)])
    result = via_matrix(via_mesh, flat_kernels(via_mesh), omega)
    long = [one for one in result.reported if one.startswith("segment")]
    assert len(long) == 1 and "0.0014, 0.0031" in long[0] and "length" in long[0]
    assert sum("free end" in one for one in result.reported) == 1
    assert sum("integrals of a wall" in one for one in result.reported) == 1
    assert result.reported == tuple(sorted(result.reported)) and len(result.reported) == 3
