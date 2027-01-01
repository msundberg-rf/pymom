"""Rung 6, WP-09b-1: the rectangle mesher (AD-123b) and the static shift of a metal edge
(AD-123c).

Oracles and tolerances: WP-09b-1 Sec. 6 and the register entries:
geometry `==` on the grid integers, `edge_shift` on beta = 1 / (1 + 2 s / w) (D142). The lines of
the hand shapes were worked out by hand from spec/algorithms/meshing.md Sec. 3, 4; the moves
of their metal edges come from `reference_shift` of this file (quadrature, mpmath), rounded.

Lengths of the hand shapes are written in um; the default grid has 1000 steps per um.
"""

import collections
import json
import math
import random
from fractions import Fraction

import mpmath
import numpy as np
import pytest

from pymom import mesher, mom

TOL_BETA = 1.0e-14
"""Tolerance on beta of `test_AD_123c_one_cell` and `test_AD_123c_below`.

Decision: D142
"""
TOL_CONSTANT = 1.0e-5
"""Absolute tolerance on the constant c of `test_AD_123c_constant`.

Decision: D142
"""
EDGE_CONSTANT = 0.115052118984776
"""c of s = c a for many equal cells a: a Wiener-Hopf integral, another method (WP-09b-1 Sec. 6)."""
ONE_CELL = (math.exp(1.5) / 4.0 - 1.0) / 2.0
"""s / w of one cell, and of two equal cells (equal charges by symmetry), in closed form."""


def log(test, **extra):
    print("R6LOG " + json.dumps({"test": test, **extra}, default=str))


# ===================================================================== helpers


def um(points):
    return [(x * 1000 / 10**9, y * 1000 / 10**9) for x, y in points]


def corners(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def rect(x0, y0, x1, y1, z=0.0):
    """A rectangle in um as one item of `metal`."""
    return um(corners(x0, y0, x1, y1)), z


def steps(k0, k1, k2, k3, z=0.0):
    """A rectangle in grid steps as one item of `metal`."""
    return [(x / 10**9, y / 10**9) for x, y in corners(k0, k1, k2, k3)], z


def fix(axis, at, low, high, z=0.0):
    """A fixed piece in um."""
    return axis, at * 1000 / 10**9, low * 1000 / 10**9, high * 1000 / 10**9, z


def cells_of(mesh):
    """The cells as grid integers (x0, y0, x1, y1) and z, in the order of the mesh."""
    vertices = mesh.blocks[0].vertices
    return [(int(v[0][0]), int(v[0][1]), int(v[2][0]), int(v[2][1]), c[4])
            for v, c in zip(vertices, mesh.cells)]


def shifts_of(result):
    """The shifts as (axis, coordinate, move), in grid steps."""
    return [(axis, round(at * 10**9), round(move * 10**9)) for axis, at, z, move in result.shifts]


_reference = {}


def reference_shift(fractions):
    """s / w of a divided strip with two metal edges: the potential of a cell in closed form, its
    average over another cell by numerical integration (tanh-sinh), the system in mpmath."""
    key = tuple(fractions)
    if key in _reference:
        return _reference[key]
    x = [mpmath.mpf(f.numerator) / f.denominator for f in key]
    n = len(x) - 1

    def part(u):
        return u - u * mpmath.log(abs(u)) if u else mpmath.mpf(0)

    a = mpmath.matrix(n, n)
    for p in range(n):
        for q in range(p, n):
            a[p, q] = a[q, p] = mpmath.quad(lambda t: part(t - x[q]) - part(t - x[q + 1]),
                                            [x[p], x[p + 1]])
    l = mpmath.matrix([x[p + 1] - x[p] for p in range(n)])
    charge = mpmath.lu_solve(a, l)
    v = 1 / sum(charge[p] * l[p] for p in range(n))
    _reference[key] = float((mpmath.exp(v) / 4 - 1) / 2)
    return _reference[key]


def reference_move(lines, low_edge, high_edge):
    """The outward move (grid steps) of the metal edges of a chord with the hand lines `lines`
    (um): meshing.md Sec. 5 items 2, 4."""
    width = lines[-1] - lines[0]
    f = [Fraction(v) - lines[0] for v in lines]
    if low_edge and high_edge:
        return round(1000 * width * reference_shift([v / width for v in f]))
    if high_edge:
        f = [width - v for v in reversed(f)]
    double = [v / (2 * width) for v in f]
    return round(2000 * width * reference_shift(double + [1 - v for v in double[-2::-1]]))


def moved(lines, axis, moves):
    """The hand lines (um) in grid steps on the moved chord: round(low + f width)."""
    low = 1000 * lines[0] + moves.get((axis, lines[0]), 0)
    high = 1000 * lines[-1] + moves.get((axis, lines[-1]), 0)
    width = lines[-1] - lines[0]
    return [round(low + Fraction(Fraction(v) - lines[0]) / width * (high - low)) for v in lines]


def product(blocks, x_lines, y_lines, z=0.0):
    """The cells of blocks (x chord, y chord) in the order block, x, y."""
    cells = []
    for a, b in blocks:
        for x0, x1 in zip(x_lines[a], x_lines[a][1:]):
            for y0, y1 in zip(y_lines[b], y_lines[b][1:]):
                cells.append((x0, y0, x1, y1, z))
    return cells


def check_by_hand(metal, blocks, edges, h, step, x_lines, y_lines, fixed=()):
    """The mesh without shift: the hand lines. With shift: the moves of the metal edges, listed by
    hand in `edges` as (axis, coordinate, sign, chord, low side is a metal edge, high side), and the
    hand lines on the moved chords. Returns the result with shift."""
    plain = mesher.mesh_outlines(metal, h * 1e-6, step, shift=False, fixed=fixed)
    want_x = {k: [round(1000 * v) for v in lines] for k, lines in x_lines.items()}
    want_y = {k: [round(1000 * v) for v in lines] for k, lines in y_lines.items()}
    assert cells_of(plain.mesh) == product(blocks, want_x, want_y)
    assert plain.shifts == () and plain.settings == {"shift": False}
    moves = {}
    for axis, at, sign, chord, low_edge, high_edge in edges:
        lines = (x_lines if axis == "x" else y_lines)[chord]
        moves[axis, at] = sign * reference_move(lines, low_edge, high_edge)
    result = mesher.mesh_outlines(metal, h * 1e-6, step, fixed=fixed)
    assert shifts_of(result) == [(axis, 1000 * at, move) for (axis, at), move in moves.items()]
    want_x = {k: moved(lines, "x", moves) for k, lines in x_lines.items()}
    want_y = {k: moved(lines, "y", moves) for k, lines in y_lines.items()}
    assert cells_of(result.mesh) == product(blocks, want_x, want_y)
    assert result.settings == {}
    return result


# ===================================================================== hand shapes

# name: (metal, blocks (x chord, y chord) in the order low x, low y, metal edges, lines by
# (h, step))
# metal edges: (axis, coordinate, outward sign, chord, low side is a metal edge, high side)
SHAPES = {
    "strip": (
        [rect(1000, 200, 4000, 800)],
        [("x", "y")],
        [("x", 1000, -1, "x", True, True), ("x", 4000, 1, "x", True, True),
         ("y", 200, -1, "y", True, True), ("y", 800, 1, "y", True, True)],
        {
            (1000, 0): ({"x": [1000, 2000, 3000, 4000]}, {"y": [200, 800]}),
            (1000, 1): ({"x": [1000, 2000, 3000, 4000]}, {"y": [200, 500, 800]}),
            (1000, 2): ({"x": [1000, 1200, 2000, 3000, 3800, 4000]},
                        {"y": [200, 260, 500, 740, 800]}),
            (1000, 3): ({"x": [1000, 1040, 1200, 2000, 3000, 3800, 3960, 4000]},
                        {"y": [200, 212, 260, 500, 740, 788, 800]}),
            (250, 0): ({"x": [1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3500,
                              3750, 4000]}, {"y": [200, 400, 600, 800]}),
            (250, 1): ({"x": [1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3500,
                              3750, 4000]}, {"y": [200, 400, 600, 800]}),
            (250, 2): ({"x": [1000, 1050, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250,
                              3500, 3750, 3950, 4000]}, {"y": [200, 240, 400, 600, 760, 800]}),
            (250, 3): ({"x": [1000, 1010, 1050, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000,
                              3250, 3500, 3750, 3950, 3990, 4000]},
                       {"y": [200, 208, 240, 400, 600, 760, 792, 800]}),
        }),
    "L": (
        [rect(0, 0, 400, 2000), rect(0, 0, 1600, 600)],
        [("leg", "foot"), ("leg", "up"), ("right", "foot")],
        [("x", 0, -1, "leg", True, True), ("x", 400, 1, "leg", True, True),
         ("x", 1600, 1, "right", False, True), ("y", 0, -1, "foot", True, True),
         ("y", 600, 1, "foot", True, True), ("y", 2000, 1, "up", False, True)],
        {
            (1000, 0): ({"leg": [0, 400], "right": [400, 1000, 1600]},
                        {"foot": [0, 600], "up": [600, 1300, 2000]}),
            (1000, 1): ({"leg": [0, 200, 400], "right": [400, 1000, 1600]},
                        {"foot": [0, 300, 600], "up": [600, 1300, 2000]}),
            (1000, 2): ({"leg": [0, 40, 200, 360, 400], "right": [400, 1000, 1480, 1600]},
                        {"foot": [0, 60, 300, 540, 600], "up": [600, 1300, 1860, 2000]}),
            (1000, 3): ({"leg": [0, 8, 40, 200, 360, 392, 400],
                         "right": [400, 1000, 1480, 1576, 1600]},
                        {"foot": [0, 12, 60, 300, 540, 588, 600],
                         "up": [600, 1300, 1860, 1972, 2000]}),
            (300, 0): ({"leg": [0, 200, 400], "right": [400, 700, 1000, 1300, 1600]},
                       {"foot": [0, 300, 600], "up": [600, 880, 1160, 1440, 1720, 2000]}),
            (300, 1): ({"leg": [0, 200, 400], "right": [400, 700, 1000, 1300, 1600]},
                       {"foot": [0, 300, 600], "up": [600, 880, 1160, 1440, 1720, 2000]}),
            (300, 2): ({"leg": [0, 40, 200, 360, 400],
                        "right": [400, 700, 1000, 1300, 1540, 1600]},
                       {"foot": [0, 60, 300, 540, 600],
                        "up": [600, 880, 1160, 1440, 1720, 1944, 2000]}),
            (300, 3): ({"leg": [0, 8, 40, 200, 360, 392, 400],
                        "right": [400, 700, 1000, 1300, 1540, 1588, 1600]},
                       {"foot": [0, 12, 60, 300, 540, 588, 600],
                        "up": [600, 880, 1160, 1440, 1720, 1944, Fraction(19888, 10), 2000]}),
        }),
    "T": (
        [rect(0, 1000, 3100, 1600), rect(1200, 0, 1600, 1000)],
        [("west", "bar"), ("stem", "stem"), ("stem", "bar"), ("east", "bar")],
        [("x", 0, -1, "west", True, False), ("x", 1200, -1, "stem", True, True),
         ("x", 1600, 1, "stem", True, True), ("x", 3100, 1, "east", False, True),
         ("y", 0, -1, "stem", True, False), ("y", 1000, -1, "bar", True, True),
         ("y", 1600, 1, "bar", True, True)],
        {
            (800, 0): ({"west": [0, 600, 1200], "stem": [1200, 1600], "east": [1600, 2350, 3100]},
                       {"bar": [1000, 1600], "stem": [0, 500, 1000]}),
            (800, 1): ({"west": [0, 600, 1200], "stem": [1200, 1400, 1600],
                        "east": [1600, 2350, 3100]},
                       {"bar": [1000, 1300, 1600], "stem": [0, 500, 1000]}),
            (800, 2): ({"west": [0, 120, 600, 1200], "stem": [1200, 1240, 1400, 1560, 1600],
                        "east": [1600, 2350, 2950, 3100]},
                       {"bar": [1000, 1060, 1300, 1540, 1600], "stem": [0, 100, 500, 1000]}),
            (250, 0): ({"west": [0, 240, 480, 720, 960, 1200], "stem": [1200, 1400, 1600],
                        "east": [1600, 1850, 2100, 2350, 2600, 2850, 3100]},
                       {"bar": [1000, 1200, 1400, 1600], "stem": [0, 250, 500, 750, 1000]}),
            (250, 1): ({"west": [0, 240, 480, 720, 960, 1200], "stem": [1200, 1400, 1600],
                        "east": [1600, 1850, 2100, 2350, 2600, 2850, 3100]},
                       {"bar": [1000, 1200, 1400, 1600], "stem": [0, 250, 500, 750, 1000]}),
            (250, 2): ({"west": [0, 48, 240, 480, 720, 960, 1200],
                        "stem": [1200, 1240, 1400, 1560, 1600],
                        "east": [1600, 1850, 2100, 2350, 2600, 2850, 3050, 3100]},
                       {"bar": [1000, 1040, 1200, 1400, 1560, 1600],
                        "stem": [0, 50, 250, 500, 750, 1000]}),
        }),
    "plus": (
        [rect(0, 1000, 2600, 1400), rect(1000, 0, 1600, 2400)],
        [("west", "mid"), ("mid", "south"), ("mid", "mid"), ("mid", "north"), ("east", "mid")],
        [("x", 0, -1, "west", True, False), ("x", 1000, -1, "mid", True, True),
         ("x", 1600, 1, "mid", True, True), ("x", 2600, 1, "east", False, True),
         ("y", 0, -1, "south", True, False), ("y", 1000, -1, "mid", True, True),
         ("y", 1400, 1, "mid", True, True), ("y", 2400, 1, "north", False, True)],
        {
            (900, 0): ({"west": [0, 500, 1000], "mid": [1000, 1600], "east": [1600, 2100, 2600]},
                       {"south": [0, 500, 1000], "mid": [1000, 1400],
                        "north": [1400, 1900, 2400]}),
            (900, 1): ({"west": [0, 500, 1000], "mid": [1000, 1300, 1600],
                        "east": [1600, 2100, 2600]},
                       {"south": [0, 500, 1000], "mid": [1000, 1200, 1400],
                        "north": [1400, 1900, 2400]}),
            (900, 2): ({"west": [0, 100, 500, 1000], "mid": [1000, 1060, 1300, 1540, 1600],
                        "east": [1600, 2100, 2500, 2600]},
                       {"south": [0, 100, 500, 1000], "mid": [1000, 1040, 1200, 1360, 1400],
                        "north": [1400, 1900, 2300, 2400]}),
            (220, 0): ({"west": [0, 200, 400, 600, 800, 1000], "mid": [1000, 1200, 1400, 1600],
                        "east": [1600, 1800, 2000, 2200, 2400, 2600]},
                       {"south": [0, 200, 400, 600, 800, 1000], "mid": [1000, 1200, 1400],
                        "north": [1400, 1600, 1800, 2000, 2200, 2400]}),
            (220, 1): ({"west": [0, 200, 400, 600, 800, 1000], "mid": [1000, 1200, 1400, 1600],
                        "east": [1600, 1800, 2000, 2200, 2400, 2600]},
                       {"south": [0, 200, 400, 600, 800, 1000], "mid": [1000, 1200, 1400],
                        "north": [1400, 1600, 1800, 2000, 2200, 2400]}),
            (220, 2): ({"west": [0, 40, 200, 400, 600, 800, 1000],
                        "mid": [1000, 1040, 1200, 1400, 1560, 1600],
                        "east": [1600, 1800, 2000, 2200, 2400, 2560, 2600]},
                       {"south": [0, 40, 200, 400, 600, 800, 1000],
                        "mid": [1000, 1040, 1200, 1360, 1400],
                        "north": [1400, 1600, 1800, 2000, 2200, 2360, 2400]}),
        }),
    "U": (
        [(um([(0, 0), (2400, 0), (2400, 1600), (1600, 1600), (1600, 500), (600, 500),
              (600, 2000), (0, 2000)]), 0.0)],
        [("left", "base"), ("left", "tall"), ("mid", "base"), ("right", "base"),
         ("right", "short")],
        [("x", 0, -1, "left", True, True), ("x", 600, 1, "left", True, True),
         ("x", 1600, -1, "right", True, True), ("x", 2400, 1, "right", True, True),
         ("y", 0, -1, "base", True, True), ("y", 500, 1, "base", True, True),
         ("y", 1600, 1, "short", False, True), ("y", 2000, 1, "tall", False, True)],
        {
            (900, 0): ({"left": [0, 600], "mid": [600, 1100, 1600], "right": [1600, 2400]},
                       {"base": [0, 500], "tall": [500, 1250, 2000], "short": [500, 1050, 1600]}),
            (900, 1): ({"left": [0, 300, 600], "mid": [600, 1100, 1600],
                        "right": [1600, 2000, 2400]},
                       {"base": [0, 250, 500], "tall": [500, 1250, 2000],
                        "short": [500, 1050, 1600]}),
            (900, 2): ({"left": [0, 60, 300, 540, 600], "mid": [600, 1100, 1600],
                        "right": [1600, 1680, 2000, 2320, 2400]},
                       {"base": [0, 50, 250, 450, 500], "tall": [500, 1250, 1850, 2000],
                        "short": [500, 1050, 1490, 1600]}),
            (250, 0): ({"left": [0, 200, 400, 600], "mid": [600, 850, 1100, 1350, 1600],
                        "right": [1600, 1800, 2000, 2200, 2400]},
                       {"base": [0, 250, 500], "tall": [500, 750, 1000, 1250, 1500, 1750, 2000],
                        "short": [500, 720, 940, 1160, 1380, 1600]}),
            (250, 1): ({"left": [0, 200, 400, 600], "mid": [600, 850, 1100, 1350, 1600],
                        "right": [1600, 1800, 2000, 2200, 2400]},
                       {"base": [0, 250, 500], "tall": [500, 750, 1000, 1250, 1500, 1750, 2000],
                        "short": [500, 720, 940, 1160, 1380, 1600]}),
            (250, 2): ({"left": [0, 40, 200, 400, 560, 600], "mid": [600, 850, 1100, 1350, 1600],
                        "right": [1600, 1640, 1800, 2000, 2200, 2360, 2400]},
                       {"base": [0, 50, 250, 450, 500],
                        "tall": [500, 750, 1000, 1250, 1500, 1750, 1950, 2000],
                        "short": [500, 720, 940, 1160, 1380, 1556, 1600]}),
        }),
    # a ring drawn as one line: it goes along y = 800 from the outer border to the hole and back
    "hole": (
        [(um([(0, 0), (3100, 0), (3100, 2400), (0, 2400), (0, 800), (1000, 800), (1000, 1400),
              (1600, 1400), (1600, 800), (1000, 800), (0, 800)]), 0.0)],
        [("west", "south"), ("west", "mid"), ("west", "north"), ("mid", "south"),
         ("mid", "north"), ("east", "south"), ("east", "mid"), ("east", "north")],
        [("x", 0, -1, "west", True, True), ("x", 1000, 1, "west", True, True),
         ("x", 1600, -1, "east", True, True), ("x", 3100, 1, "east", True, True),
         ("y", 0, -1, "south", True, True), ("y", 800, 1, "south", True, True),
         ("y", 1400, -1, "north", True, True), ("y", 2400, 1, "north", True, True)],
        {
            (1500, 0): ({"west": [0, 1000], "mid": [1000, 1600], "east": [1600, 3100]},
                        {"south": [0, 800], "mid": [800, 1400], "north": [1400, 2400]}),
            (1500, 1): ({"west": [0, 500, 1000], "mid": [1000, 1600], "east": [1600, 2350, 3100]},
                        {"south": [0, 400, 800], "mid": [800, 1400], "north": [1400, 1900, 2400]}),
            (1500, 2): ({"west": [0, 100, 500, 900, 1000], "mid": [1000, 1600],
                         "east": [1600, 1750, 2350, 2950, 3100]},
                        {"south": [0, 80, 400, 720, 800], "mid": [800, 1400],
                         "north": [1400, 1500, 1900, 2300, 2400]}),
            (250, 0): ({"west": [0, 250, 500, 750, 1000], "mid": [1000, 1200, 1400, 1600],
                        "east": [1600, 1850, 2100, 2350, 2600, 2850, 3100]},
                       {"south": [0, 200, 400, 600, 800], "mid": [800, 1000, 1200, 1400],
                        "north": [1400, 1650, 1900, 2150, 2400]}),
            (250, 1): ({"west": [0, 250, 500, 750, 1000], "mid": [1000, 1200, 1400, 1600],
                        "east": [1600, 1850, 2100, 2350, 2600, 2850, 3100]},
                       {"south": [0, 200, 400, 600, 800], "mid": [800, 1000, 1200, 1400],
                        "north": [1400, 1650, 1900, 2150, 2400]}),
            (250, 2): ({"west": [0, 50, 250, 500, 750, 950, 1000], "mid": [1000, 1200, 1400, 1600],
                        "east": [1600, 1650, 1850, 2100, 2350, 2600, 2850, 3050, 3100]},
                       {"south": [0, 40, 200, 400, 600, 760, 800], "mid": [800, 1000, 1200, 1400],
                        "north": [1400, 1450, 1650, 1900, 2150, 2350, 2400]}),
        }),
    # the lines x = 1000 and y = 1000 carry an edge of each square: opposite moves, they stay
    "corner": (
        [rect(0, 0, 1000, 1000), rect(1000, 1000, 1900, 1900)],
        [("a", "a"), ("b", "b")],
        [("x", 0, -1, "a", True, True), ("x", 1900, 1, "b", True, True),
         ("y", 0, -1, "a", True, True), ("y", 1900, 1, "b", True, True)],
        {
            (1200, 0): ({"a": [0, 1000], "b": [1000, 1900]}, {"a": [0, 1000], "b": [1000, 1900]}),
            (1200, 1): ({"a": [0, 500, 1000], "b": [1000, 1450, 1900]},
                        {"a": [0, 500, 1000], "b": [1000, 1450, 1900]}),
            (1200, 2): ({"a": [0, 100, 500, 900, 1000], "b": [1000, 1090, 1450, 1810, 1900]},
                        {"a": [0, 100, 500, 900, 1000], "b": [1000, 1090, 1450, 1810, 1900]}),
            (300, 0): ({"a": [0, 250, 500, 750, 1000], "b": [1000, 1300, 1600, 1900]},
                       {"a": [0, 250, 500, 750, 1000], "b": [1000, 1300, 1600, 1900]}),
            (300, 1): ({"a": [0, 250, 500, 750, 1000], "b": [1000, 1300, 1600, 1900]},
                       {"a": [0, 250, 500, 750, 1000], "b": [1000, 1300, 1600, 1900]}),
            (300, 2): ({"a": [0, 50, 250, 500, 750, 950, 1000],
                        "b": [1000, 1060, 1300, 1600, 1840, 1900]},
                       {"a": [0, 50, 250, 500, 750, 950, 1000],
                        "b": [1000, 1060, 1300, 1600, 1840, 1900]}),
        }),
    # stairs: the line x = 1800 from the corner (1800, 600) crosses the line y = 1000 on its way
    # up, the line y = 1000 from (1000, 1000) crosses x = 1800
    "stairs": (
        [rect(1800, 0, 3000, 1800), rect(1000, 600, 1800, 1800), rect(0, 1000, 1000, 1800)],
        [("a", "r"), ("b", "q"), ("b", "r"), ("c", "p"), ("c", "q"), ("c", "r")],
        [("x", 0, -1, "a", True, False), ("x", 1000, -1, "b", True, False),
         ("x", 1800, -1, "c", True, True), ("x", 3000, 1, "c", True, True),
         ("y", 0, -1, "p", True, False), ("y", 600, -1, "q", True, False),
         ("y", 1000, -1, "r", True, True), ("y", 1800, 1, "r", True, True)],
        {
            (1000, 0): ({"a": [0, 1000], "b": [1000, 1800], "c": [1800, 2400, 3000]},
                        {"p": [0, 600], "q": [600, 1000], "r": [1000, 1800]}),
            (1000, 1): ({"a": [0, 1000], "b": [1000, 1800], "c": [1800, 2400, 3000]},
                        {"p": [0, 600], "q": [600, 1000], "r": [1000, 1400, 1800]}),
            (1000, 2): ({"a": [0, 200, 1000], "b": [1000, 1160, 1800],
                         "c": [1800, 1920, 2400, 2880, 3000]},
                        {"p": [0, 120, 600], "q": [600, 680, 1000],
                         "r": [1000, 1080, 1400, 1720, 1800]}),
            (500, 0): ({"a": [0, 500, 1000], "b": [1000, 1400, 1800],
                        "c": [1800, 2200, 2600, 3000]},
                       {"p": [0, 300, 600], "q": [600, 1000], "r": [1000, 1400, 1800]}),
            (500, 1): ({"a": [0, 500, 1000], "b": [1000, 1400, 1800],
                        "c": [1800, 2200, 2600, 3000]},
                       {"p": [0, 300, 600], "q": [600, 1000], "r": [1000, 1400, 1800]}),
            (500, 2): ({"a": [0, 100, 500, 1000], "b": [1000, 1080, 1400, 1800],
                        "c": [1800, 1880, 2200, 2600, 2920, 3000]},
                       {"p": [0, 60, 300, 600], "q": [600, 680, 1000],
                        "r": [1000, 1080, 1400, 1720, 1800]}),
        }),
}
CASES = [(name, h, step) for name, shape in SHAPES.items() for h, step in shape[3]]


@pytest.mark.parametrize("name, h, step", CASES)
def test_AD_123b_shapes(name, h, step):
    """Every line of the hand shapes, without shift and with it; the moves; the cell order; the
    ring drawn as one line; two squares touching at a corner: opposite moves, two lines stay."""
    metal, blocks, edges, lines = SHAPES[name]
    result = check_by_hand(metal, blocks, edges, h, step, *lines[h, step])
    opposite = [r for r in result.reported if r.startswith("opposite moves")]
    assert len(opposite) == (2 if name == "corner" else 0)
    log("test_AD_123b_shapes", case=[name, h, step], cells=len(result.mesh.cells),
        moves=shifts_of(result))


# ===================================================================== random unions

LATTICE = 500
"""The lattice of the random outlines, grid steps; the unit squares of the oracle."""
SIZE = 40
"""Unit squares along each axis."""


def random_union(seed, unit=LATTICE, offset=0):
    """1 to 5 rectangles on the lattice and h (2000 to 20000 grid steps)."""
    rnd = random.Random(seed)
    boxes = []
    for _ in range(rnd.randint(1, 5)):
        (x0, x1), (y0, y1) = (sorted(rnd.sample(range(SIZE + 1), 2)) for _ in range(2))
        boxes.append((x0, y0, x1, y1))
    metal = [steps(*(unit * v + offset for v in box)) for box in boxes]
    return boxes, metal, rnd.randint(2000, 20000) / 10**9


def test_AD_123b_area():
    """200 unions, shift off, steps 0 to 3 in turn: the cells cover each unit square inside the
    union completely and the others not at all; the total area."""
    for seed in range(200):
        boxes, metal, h = random_union(seed)
        inside = np.zeros((SIZE, SIZE), dtype=np.int64)
        for i in range(SIZE):
            for j in range(SIZE):
                inside[i, j] = any(x0 <= i < x1 and y0 <= j < y1 for x0, y0, x1, y1 in boxes)
        mesh = mesher.mesh_outlines(metal, h, seed % 4, shift=False).mesh
        c = np.array([cell[:4] for cell in cells_of(mesh)], dtype=np.int64)
        low = LATTICE * np.arange(SIZE)
        along = [np.maximum(0, np.minimum(c[:, a + 2, None], low + LATTICE)
                            - np.maximum(c[:, a, None], low)) for a in (0, 1)]
        assert np.array_equal(along[0].T @ along[1], LATTICE**2 * inside), seed
        assert ((c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])).sum() == LATTICE**2 * inside.sum()


REFUSED = {0: {"meet": 12, "turned over": 11}, 1: {"meet": 12, "turned over": 11}, 2: {}, 3: {}}
"""Refusals with shift per step for the 200 seeds (steps 0 and 1: the same shift by symmetry, one
cell and two equal cells)."""


@pytest.mark.parametrize("step", [0, 1, 2, 3])
def test_AD_123b_conforming(step):
    """The same 200 unions without and with shift: `Mesh` accepts the cells (Q182); with shift a
    refusal only as edges that meet, a block turned over or a cell too short, their number for
    these seeds; where it is meshed, the same cells are joined as without shift."""
    refused = collections.Counter()
    for seed in range(200):
        _, metal, h = random_union(seed)
        plain = mesher.mesh_outlines(metal, h, step, shift=False)
        try:
            result = mesher.mesh_outlines(metal, h, step)
        except ValueError as error:
            words = [w for w in ("meet", "turned over", "too fine") if w in str(error)]
            assert len(words) == 1, str(error)
            refused[words[0]] += 1
            continue
        assert isinstance(result.mesh, mom.Mesh)
        assert set(result.mesh.rooftops) == set(plain.mesh.rooftops), seed
    log("test_AD_123b_conforming", step=step, built=200 - sum(refused.values()), refused=refused)
    assert refused == REFUSED[step]


# ===================================================================== fixed pieces


def transposed(cells):
    return {(y0, x0, y1, x1, z) for x0, y0, x1, y1, z in cells}


END_LINES = {
    1: ({"x": [0, 1000, 2000, 3000]}, {"y": [0, 300, 600]}),
    2: ({"x": [0, 1000, 2000, 2800, 3000]}, {"y": [0, 60, 300, 540, 600]}),
    3: ({"x": [0, 1000, 2000, 2800, 2960, 3000]}, {"y": [0, 12, 60, 300, 540, 588, 600]}),
}
"""A strip 3000 x 600 um, h = 1000 um, the end x = 0 fixed: no cuts there, the other end one
metal edge."""
FEED_LINES = {
    1: ({"feed": [0, 400, 800, 1200], "plane": [1200, 1600, 2000],
         "patch": [2000, 2500, 3000, 3500, 4000]},
        {"feed": [0, 200, 400], "south": [-800, -400, 0], "north": [400, 800, 1200]}),
    2: ({"feed": [0, 400, 800, 1200], "plane": [1200, 1600, 2000],
         "patch": [2000, 2100, 2500, 3000, 3500, 3900, 4000]},
        {"feed": [0, 40, 200, 360, 400], "south": [-800, -720, -400, 0],
         "north": [400, 800, 1120, 1200]}),
    3: ({"feed": [0, 400, 800, 1200], "plane": [1200, 1600, 2000],
         "patch": [2000, 2020, 2100, 2500, 3000, 3500, 3900, 3980, 4000]},
        {"feed": [0, 8, 40, 200, 360, 392, 400], "south": [-800, -784, -720, -400, 0],
         "north": [400, 800, 1120, 1184, 1200]}),
}
"""A feed 2000 x 400 um with a fixed end x = 0 and a fixed plane x = 1200 um into a patch
[2000, 4000] x [-800, 1200] um, h = 500 um."""
FEED = [rect(0, 0, 2000, 400), rect(2000, -800, 4000, 1200)]


@pytest.mark.parametrize("step", [1, 2, 3])
def test_AD_123b_fixed(step):
    """A fixed end and a fixed plane inside the metal are neither cut nor moved, for normals along x
    and along y; the lengths between them stay; all other lines as by hand."""
    metal, fixed = [rect(0, 0, 3000, 600)], [fix("x", 0, 0, 600)]
    end = check_by_hand(
        metal, [("x", "y")],
        [("x", 3000, 1, "x", False, True), ("y", 0, -1, "y", True, True),
         ("y", 600, 1, "y", True, True)], 1000, step, *END_LINES[step], fixed=fixed)
    assert end.reported == ()
    swapped = mesher.mesh_outlines([rect(0, 0, 600, 3000)], 1e-3, step,
                                   fixed=[fix("y", 0, 0, 600)])
    assert set(cells_of(swapped.mesh)) == transposed(cells_of(end.mesh))
    feed = check_by_hand(
        FEED,
        [("feed", "feed"), ("plane", "feed"), ("patch", "south"), ("patch", "feed"),
         ("patch", "north")],
        [("x", 2000, -1, "patch", True, True), ("x", 4000, 1, "patch", True, True),
         ("y", -800, -1, "south", True, False), ("y", 0, -1, "feed", True, True),
         ("y", 400, 1, "feed", True, True), ("y", 1200, 1, "north", False, True)],
        500, step, *FEED_LINES[step], fixed=[fix("x", 0, 0, 400), fix("x", 1200, 0, 400)])
    assert feed.reported == ()
    x = {v for c in cells_of(feed.mesh) for v in (c[0], c[2])}
    assert sorted(v for v in x if v <= 1200000) == [0, 400000, 800000, 1200000]


def test_AD_123b_fixed_stays():
    """A line that carries a fixed piece stays and is reported if another piece of it asks for a
    move: a fixed end as part of a longer straight border; a fixed plane in the line of a patch
    edge. In the first case the fixed end is cut with the free border, reported with and
    without shift (Q390)."""
    metal = [rect(0, 0, 3000, 600), rect(0, 600, 1000, 1500)]
    free = mesher.mesh_outlines(metal, 1e-3, 1)
    assert ("x", 0) in {s[:2] for s in shifts_of(free)}
    result = mesher.mesh_outlines(metal, 1e-3, 1, fixed=[fix("x", 0, 0, 600)])
    assert shifts_of(result) == [s for s in shifts_of(free) if s[:2] != ("x", 0)]
    assert min(c[0] for c in cells_of(result.mesh)) == 0
    [report] = [r for r in reports(result, "fixed piece") if "is not moved" in r]
    # the chord 0 to 1000 um with two metal edges asks for 0.0602111 x 1000 um
    assert "x = 0.0 m (y = 0.0 to 0.0015 m, z = 0.0 m)" in report and "-6.0211e-05 m" in report
    # one cell, but two between two metal edges, then cut at 0.2 and 0.04 of 500 um from each
    lines = {0: [0, 1000], 1: [0, 500, 1000], 2: [0, 100, 500, 900, 1000],
             3: [0, 20, 100, 500, 900, 980, 1000]}
    swapped = [rect(0, 0, 600, 3000), rect(600, 0, 1500, 1000)]
    turned = [rect(-3000, 0, 0, 600), rect(-1000, 600, 0, 1500)]
    for step, want in lines.items():
        plain = mesher.mesh_outlines(metal, 1e-3, step, shift=False, fixed=[fix("x", 0, 0, 600)])
        x = {v for c in cells_of(plain.mesh) for v in (c[0], c[2]) if v <= 1000000}
        assert sorted(x) == [1000 * v for v in want]
        for shift in (False, True):
            for name, outline in (("x", metal), ("y", swapped), ("x", turned)):
                result = mesher.mesh_outlines(outline, 1e-3, step, shift=shift,
                                              fixed=[fix(name, 0, 0, 600)])
                cut = [r for r in reports(result, "fixed piece") if "is cut" in r]
                assert len(cut) == (step > 0)
                other = "y" if name == "x" else "x"
                for r in cut:
                    assert f"{name} = 0.0 m ({other} = 0.0 to 0.0006 m, z = 0.0 m)" in r
                    assert f"{len(want) - 1} cells" in r and "instead of 1" in r
    # the patch edge x = 2000 um, the plane across the mouth of the feed
    result = mesher.mesh_outlines(FEED, 0.5e-3, 1, fixed=[fix("x", 2000, 0, 400)])
    assert ("x", 2000000) not in {s[:2] for s in shifts_of(result)}
    [report] = [r for r in result.reported if r.startswith("fixed piece")]
    assert "x = 0.002 m (y = -0.0008 to 0.0012 m, z = 0.0 m)" in report
    # nobody asks for a move: no report
    result = mesher.mesh_outlines(FEED, 0.5e-3, 1, shift=False, fixed=[fix("x", 2000, 0, 400)])
    assert not [r for r in result.reported if r.startswith("fixed piece")]


@pytest.mark.parametrize("pieces, words", [
    ([fix("x", 0, 0, 300)], "in part only"),  # half of the end of the feed
    ([fix("x", 0, 0, 200), fix("x", 0, 300, 400)], "in part only"),
    ([fix("y", 0, 0, 1000)], "in part only"),  # half of the lower side of the feed
    ([fix("x", 4000, 0, 200)], "in part only"),  # a high side along x, one along y
    ([fix("y", 400, 0, 1000)], "in part only"),
    ([fix("x", 1200, 0, 300)], "ends inside the metal"),
    ([fix("x", 1200, 100, 400)], "ends inside the metal"),
    ([fix("x", 3000, 0, 1200)], "ends inside the metal"),
    ([fix("x", 1200, 0, 500)], "neither"),  # partly outside the metal
    ([fix("x", 0, 0, 500)], "neither"),
    ([fix("x", 2000, -800, 1200)], "neither"),  # border, mouth of the feed, border
    ([fix("x", 5000, 0, 400)], "neither"),  # not on the metal
    ([fix("x", 0, 0, 400, 1e-3)], "not on the metal"),
    ([fix("x", 0, 400, 400)], "low must be below high"),
    ([fix("x", 0, 400, 0)], "low must be below high"),
    ([fix("z", 0, 0, 400)], "axis"),
    ([(0, 0.0, 0.0, 4e-4, 0.0)], "axis"),
    ([("x", 0.0, 0.0, 4e-4)], "coordinate, low, high"),
    ([("x", math.nan, 0.0, 4e-4, 0.0)], "finite real"),
    (5, "sequence"),
])
def test_AD_123b_fixed_refused(pieces, words):
    with pytest.raises(ValueError, match=words):
        mesher.mesh_outlines(FEED, 0.5e-3, 1, fixed=pieces)


def test_AD_123b_fixed_two_halves():
    """Two fixed pieces that take a block side together give what one piece gives."""
    one = mesher.mesh_outlines(FEED, 0.5e-3, 2, fixed=[fix("x", 0, 0, 400)])
    two = mesher.mesh_outlines(FEED, 0.5e-3, 2,
                               fixed=[fix("x", 0, 250, 400), fix("x", 0, 0, 250)])
    assert cells_of(two.mesh) == cells_of(one.mesh) and two.shifts == one.shifts


# ===================================================================== levels, order, mirror


def test_AD_123b_levels():
    """Two levels with outlines on top of each other, given mixed up: each as if alone, the lower
    level first; a fixed piece acts on its own level only. z that differ by rounding: two
    levels."""
    low, high = SHAPES["plus"][0], [(points, 1e-3) for points, _ in SHAPES["L"][0]]
    fixed = [fix("x", 0, 0, 2000, 1e-3)]
    alone = [mesher.mesh_outlines(low, 0.4e-3, 2),
             mesher.mesh_outlines(high, 0.4e-3, 2, fixed=fixed)]
    both = mesher.mesh_outlines([high[0], low[0], high[1], low[1]], 0.4e-3, 2, fixed=fixed)
    assert both.mesh.cells == alone[0].mesh.cells + alone[1].mesh.cells
    assert both.shifts == alone[0].shifts + alone[1].shifts
    # the plus has 8 metal edges, the L 6, one of them fixed
    assert [s[2] for s in both.shifts] == [0.0] * 8 + [0.001] * 5
    assert both.reported == alone[0].reported + alone[1].reported
    near = mesher.mesh_outlines([rect(0, 0, 100, 100, 0.3), rect(0, 0, 100, 100, 0.1 + 0.2)],
                                1e-3, 0)
    assert near.mesh.levels == (0.3, 0.1 + 0.2) and len(near.mesh.cells) == 2


OTHER_POLYGONS = {
    "L": [[(um([(1600, 600), (400, 600), (400, 2000), (0, 2000), (0, 0), (1600, 0)]), 0.0)],
          [rect(0, 600, 400, 2000), rect(200, 0, 1600, 600), rect(0, 0, 300, 700)]],
    "plus": [[rect(1000, 0, 1600, 2400), rect(0, 1000, 2600, 1400)],
             [rect(1000, 0, 1600, 1000), rect(0, 1000, 1300, 1400), rect(1200, 1000, 2600, 1400),
              rect(1000, 1400, 1600, 2400)]],
    "U": [[rect(1600, 0, 2400, 1600), rect(0, 0, 600, 2000), rect(0, 0, 2400, 500)],
          [(um([(0, 2000), (600, 2000), (600, 500), (1600, 500), (1600, 1600), (2400, 1600),
                (2400, 0), (1100, 0), (0, 0)]), 0.0)]],  # clockwise, one point on a side
    "hole": [[rect(0, 0, 1000, 2400), rect(1600, 0, 3100, 2400), rect(0, 0, 3100, 800),
              rect(0, 1400, 3100, 2400)]],
}


@pytest.mark.parametrize("name", OTHER_POLYGONS)
def test_AD_123b_order(name):
    """The same metal by polygons in another order, from another corner, the other way round, or by
    overlapping pieces: the same cells, in the same order, and the same moves."""
    for step in (0, 2):
        want = mesher.mesh_outlines(SHAPES[name][0], 0.35e-3, step)
        for metal in OTHER_POLYGONS[name]:
            result = mesher.mesh_outlines(metal, 0.35e-3, step)
            assert set(result.mesh.cells) == set(want.mesh.cells)
            assert result == want


def attempt(metal, h, step):
    try:
        return set(cells_of(mesher.mesh_outlines(metal, h, step).mesh))
    except ValueError:
        return None


def test_AD_123b_mirror():
    """A mirrored outline gives the mirrored mesh, exactly: x -> -x, y -> -y, x <-> y. Odd
    lengths off the origin, so that positions fall on halves of a grid step; a line at a half goes
    to the even absolute coordinate (1 + 1001 / 2 = 501.5 -> 502)."""
    half = mesher.mesh_outlines([steps(1, 1, 1002, 1002)], 1e-6, 1, shift=False)
    assert {c[0] for c in cells_of(half.mesh)} == {1, 502}
    outlines = [(metal, 0.7e-3, 2) for metal, *_ in SHAPES.values()]
    for seed in range(100):
        _, metal, h = random_union(seed, 501, 1)
        outlines.append((metal, h, seed % 4))
    built = 0
    for n, (metal, h, step) in enumerate(outlines):
        cells = attempt(metal, h, step)
        images = (
            ([([(-x, y) for x, y in p], z) for p, z in metal],
             lambda c: (-c[2], c[1], -c[0], c[3], c[4])),
            ([([(x, -y) for x, y in p], z) for p, z in metal],
             lambda c: (c[0], -c[3], c[2], -c[1], c[4])),
            ([([(y, x) for x, y in p], z) for p, z in metal],
             lambda c: (c[1], c[0], c[3], c[2], c[4])))
        for image, back in images:
            other = attempt(image, h, step)
            assert (other is None) == (cells is None), n
            if cells is not None:
                assert {back(c) for c in other} == cells, n
        built += cells is not None
    assert built > 80


# ===================================================================== reports and refusals


def reports(result, kind):
    return [r for r in result.reported if r.startswith(kind)]


def strips(*bounds):
    """Strips along x, 2000 um long, between the given y (um)."""
    return [rect(0, y0, 2000, y1) for y0, y1 in bounds]


def test_AD_123b_reports_gap():
    """A gap below 3 edge cells, the larger of the two, is reported, one of 3 is not; once per pair
    of lines; not through metal in between, without overlap or on two levels."""
    def gaps(metal, step, h=1e-3):
        return reports(mesher.mesh_outlines(metal, h, step), "small gap")

    # step 2: the strips 400 um wide have edge cells of 40 um, 3 of them 120 um
    [text] = gaps(strips((0, 400), (500, 900)), 2)
    for words in ("y = 0.0004 m", "y = 0.0005 m", "z = 0.0 m", "0.0001 m", "4e-05 m"):
        assert words in text
    assert gaps(strips((0, 400), (519, 919)), 2) != []
    assert gaps(strips((0, 400), (520, 920)), 2) == []
    assert gaps(strips((0, 400), (500, 900)), 3) == []  # edge cells of 8 um
    # a strip 100 um wide has edge cells of 10 um: the larger one counts, on either side
    assert len(gaps(strips((0, 400), (500, 600)), 2)) == 1
    assert len(gaps(strips((0, 100), (200, 600)), 2)) == 1
    assert gaps(strips((0, 100), (200, 300)), 2) == []
    # nothing between
    texts = gaps(strips((0, 400), (450, 550), (600, 1000)), 1)
    assert len(texts) == 2
    assert "0.0004 m" in texts[0] and "0.00045 m" in texts[0]
    assert "0.00055 m" in texts[1] and "0.0006 m" in texts[1]
    # no overlap along the edge; two levels
    assert gaps([rect(0, 0, 1000, 400), rect(1100, 450, 2100, 850)], 1) == []
    assert gaps([rect(0, 0, 2000, 400), rect(0, 450, 2000, 850, 1.0)], 1) == []
    # three blocks on each side of the gap, one pair of lines; edges along y
    metal = strips((0, 400), (500, 900)) + [rect(800, -500, 1200, 0), rect(800, 900, 1200, 1400)]
    assert len(gaps(metal, 2)) == 1
    # the same coordinates twice, x = 0 to 2000 and 3000 to 5000 um: two texts with their ranges
    texts = gaps(strips((0, 400), (500, 900))
                 + [rect(3000, 0, 5000, 400), rect(3000, 500, 5000, 900)], 2)
    assert len(texts) == 2 and "from 0.0 to 0.002 m along the edge" in texts[0]
    assert "from 0.003 to 0.005 m along the edge" in texts[1]
    # far ends fixed: one cell of 1000 um, cut at 200 um from the gap: 3 x 200 um; an end that is
    # not fixed: two cells, cut at 100 um, the smaller edge cell
    for g, count in ((500, 1), (700, 0)):
        ends = [fix("x", 0, 0, 600), fix("x", 2000 + g, 0, 600)]
        for fixed in (ends, ends[:1], ends[1:]):
            result = mesher.mesh_outlines([rect(0, 0, 1000, 600), rect(1000 + g, 0, 2000 + g, 600)],
                                          1e-3, 2, fixed=fixed)
            texts = reports(result, "small gap")
            assert len(texts) == count
            assert all("edge cells of 0.0002 m" in t for t in texts)
    # three pieces of one line face x = 1500 um or stand next to it, one cell each: the largest
    metal = [rect(0, 0, 1000, 1000), rect(1000, 1000, 1200, 2000), rect(500, 2000, 1000, 3000),
             rect(1500, 0, 1900, 3000)]
    [text] = [t for t in gaps(metal, 0, 2e-3) if "x = 0.001 m and x = 0.0015 m" in t]
    assert "edge cells of 0.001 m" in text and "from 0.0 to 0.003 m along the edge" in text
    # the hole of the plate, 600 um wide, edge cells of 500 and 750 um, of 400 and 500 um
    assert [t.count("x = ") for t in gaps(SHAPES["hole"][0], 1, 1.5e-3)] == [2, 0]
    assert gaps(SHAPES["hole"][0], 2, 0.25e-3) == []


def test_AD_123b_reports_height():
    """An edge cell above 0.6 of the distance to the nearest other level, or of the given height, is
    reported per line; at 0.6 it is not. A square of 600 um at step 2: edge cells of 60 um."""
    def cells(metal, **options):
        return reports(mesher.mesh_outlines(metal, 1e-3, 2, **options), "edge cell")

    square = rect(0, 0, 600, 600)
    assert cells([square]) == []
    assert cells([square], height=100e-6) == []
    texts = cells([square], height=99e-6)
    assert len(texts) == 4
    assert "x = 0.0 m (y = 0.0 to 0.0006 m, z = 0.0 m)" in texts[0]
    assert "6e-05 m" in texts[0] and "given height, 9.9e-05 m" in texts[0]
    assert cells([square, rect(0, 0, 600, 600, 100e-6)]) == []
    texts = cells([square, rect(0, 0, 600, 600, 99e-6), rect(0, 0, 600, 600, 1.0)])
    assert len(texts) == 8
    assert all("nearest other level, 9.9e-05 m" in t for t in texts)
    # a fixed side is not a metal edge
    assert len(cells([square], height=99e-6, fixed=[fix("x", 0, 0, 600)])) == 3
    # there one cell of 600 um, cut at 120 um from the free end: below 0.6 x 250 um, the rest not
    assert cells([square], height=250e-6, fixed=[fix("x", 0, 0, 600)]) == []
    # levels far apart: the given height
    texts = cells([square, rect(0, 0, 600, 600, 1.0)], height=99e-6)
    assert len(texts) == 8 and all("given height, 9.9e-05 m" in t for t in texts)


def test_AD_123b_reports_opposite():
    """Pieces of one line that ask for opposite moves: it stays, reported. Two plates that overlap
    along y with their edges on one line (a jog of zero length); two squares that touch at a
    corner: test_AD_123b_shapes."""
    metal = [rect(0, 0, 1000, 1000), rect(1000, 400, 2200, 1400)]
    result = mesher.mesh_outlines(metal, 2e-3, 1)
    assert [s[:2] for s in shifts_of(result)] == [
        ("x", 0), ("x", 2200000), ("y", 0), ("y", 400000), ("y", 1000000), ("y", 1400000)]
    [text] = reports(result, "opposite moves")
    # 0.0602111 of 1000 um to the right, of 1200 um to the left
    for words in ("x = 0.001 m (y = 0.0 to 0.0014 m, z = 0.0 m)", "-7.2253e-05 m", "6.0211e-05 m"):
        assert words in text
    assert {c[0] for c in cells_of(result.mesh)} >= {1000000}
    assert reports(mesher.mesh_outlines(metal, 2e-3, 1, shift=False), "opposite moves") == []


@pytest.mark.parametrize("width, step", [(100, 3), (5, 0)])
def test_AD_123b_reports_opposite_zero(width, step):
    """A square of 1000 um and a strip of a few grid steps that touch at a corner: the move of the
    strip rounds to 0, its direction is still opposite; the refusal is the one of the cells."""
    assert round(width * reference_shift([Fraction(v, 50) for v in (0, 1, 5, 25, 45, 49, 50)]
                                         if step == 3 else [Fraction(0), Fraction(1)])) == 0
    metal = [steps(0, 0, 10**6, 10**6), steps(10**6, 10**6, 10**6 + width, 2 * 10**6)]
    with pytest.raises(ValueError, match=f"step {step} is too fine"):
        mesher.mesh_outlines(metal, 1e-3, step)


MOVE_400 = 24084
"""round(400000 ONE_CELL): the move of the edges of a strip of 400 um at steps 0 and 1."""
MOVE_1000 = 60211


@pytest.mark.parametrize("step", [0, 1])
def test_AD_123b_reports_meet(step):
    """Moved edges that meet are refused, one grid step more is meshed: two strips; two corners that
    approach diagonally (they would touch at a point only)."""
    assert (round(400000 * ONE_CELL), round(1000000 * ONE_CELL)) == (MOVE_400, MOVE_1000)

    def pair(gap):
        return [steps(0, 0, 2000000, 400000), steps(0, 400000 + gap, 2000000, 800000 + gap)]

    with pytest.raises(ValueError, match="meet") as error:
        mesher.mesh_outlines(pair(2 * MOVE_400), 3e-3, step)
    for words in ("y = 0.0004 m", "y = 0.000448168 m", "z = 0.0 m", "larger step", "no shift"):
        assert words in str(error.value)
    with pytest.raises(ValueError, match="meet"):  # they cross
        mesher.mesh_outlines(pair(1000), 3e-3, step)
    result = mesher.mesh_outlines(pair(2 * MOVE_400 + 1), 3e-3, step)
    y = sorted({v for c in cells_of(result.mesh) for v in (c[1], c[3])})
    assert 400000 + MOVE_400 in y and 400000 + MOVE_400 + 1 in y
    assert len(result.mesh.cells) == 2 * (1 if step == 0 else 4)
    mesher.mesh_outlines(pair(1000), 3e-3, step, shift=False)

    def squares(gap_x, gap_y):
        return [steps(0, 0, 1000000, 1000000),
                steps(1000000 + gap_x, 1000000 + gap_y, 2000000 + gap_x, 2000000 + gap_y)]

    near = 2 * MOVE_1000
    with pytest.raises(ValueError, match="meet") as error:
        mesher.mesh_outlines(squares(near, near), 3e-3, step)
    assert "x = 0.001 m" in str(error.value) and "y = 0.001 m" in str(error.value)
    for gaps in ((near + 1, near), (near, near + 1), (near + 1, 0), (1, near + 1)):
        assert len(mesher.mesh_outlines(squares(*gaps), 3e-3, step).mesh.cells) == (
            2 if step == 0 else 8)


def test_AD_123b_reports_turned_over():
    """A width step of 20 um in a strip 1000 um wide: the longer edge moves by 60 um, over the
    step."""
    metal = [rect(0, 0, 2000, 1000), rect(2000, 0, 4000, 1020)]
    with pytest.raises(ValueError, match="turned over") as error:
        mesher.mesh_outlines(metal, 3e-3, 1)
    for words in ("y = 0.001 m", "y = 0.00102 m", "z = 0.0 m", "larger step", "no shift"):
        assert words in str(error.value)
    assert mesher.mesh_outlines(metal, 3e-3, 3).shifts != ()
    assert mesher.mesh_outlines(metal, 3e-3, 1, shift=False).shifts == ()


def test_AD_123b_reports_too_fine():
    """A cell of 10 grid steps is meshed, one of 9 refused naming the step; a step far too large is
    refused at once."""
    def mesh(width, step, **options):
        return mesher.mesh_outlines([steps(0, 0, width, 5000)], 1e-5, step, shift=False, **options)

    # two cells, cut at 0.2 and 0.04 of them: 500 steps -> 250, 50, 10; 450 -> 225, 45, 9
    assert min(c[2] - c[0] for c in cells_of(mesh(500, 3).mesh)) == 10
    with pytest.raises(ValueError, match="step 3 is too fine"):
        mesh(450, 3)
    with pytest.raises(ValueError, match="step 4 is too fine"):
        mesh(500, 4)
    with pytest.raises(ValueError, match="step 1000000 is too fine"):
        mesh(500, 10**6)
    with pytest.raises(ValueError, match="too fine"):
        mesh(9, 0)
    assert len(mesh(10, 0).mesh.cells) == 1
    # no metal edge, nothing to cut: any step
    ends = [("x", v / 10**9, 0.0, 5e-6, 0.0) for v in (0, 500)]
    sides = [("y", v / 10**9, 0.0, 5e-7, 0.0) for v in (0, 5000)]
    assert len(mesh(500, 10**6, fixed=ends + sides).mesh.cells) == 1


SQUARE = [rect(0, 0, 600, 600)]
STRETCH = [(0, 0), (4, 0), (4, 4), (1, 4), (1, 1), (3, 1), (3, 3), (1, 3), (1, 2), (0, 2)]
"""A polygon (mm) that encloses [1, 3] x [1, 3] twice."""


@pytest.mark.parametrize("metal, h, step, options, words", [
    ([], 1e-3, 0, {}, "empty"),
    ([(um([(0, 0), (600, 0), (900, 0), (600, 0)]), 0.0)], 1e-3, 0, {}, "empty"),
    (5, 1e-3, 0, {}, "sequence"),
    ([5], 1e-3, 0, {}, "sequence"),
    ([(um(corners(0, 0, 1, 1)),)], 1e-3, 0, {}, r"\(points, z\)"),
    ([(um(corners(0, 0, 1, 1)[:3]), 0.0)], 1e-3, 0, {}, "at least 4 points"),
    ([([(0.0, 0.0), (1e-3, 0.0), (1e-3, 1e-3), 7], 0.0)], 1e-3, 0, {}, "sequence"),
    ([([(0.0, 0.0), (1e-3, 0.0), (1e-3, 1e-3), (0.0, 1e-3, 0.0)], 0.0)], 1e-3, 0, {}, "point"),
    ([([(0.0, 0.0), (1e-3, 0.0), (1e-3, math.inf), (0.0, 1e-3)], 0.0)], 1e-3, 0, {}, "finite"),
    ([(um(corners(0, 0, 1, 1)), math.nan)], 1e-3, 0, {}, "finite"),
    ([(um([(0, 0), (600, 0), (600, 600), (1, 600)]), 0.0)], 1e-3, 0, {}, "not parallel"),
    ([(um(corners(0, 0, 600, 600) + [(0, 0)]), 0.0)], 1e-3, 0, {}, "length 0"),
    ([(um([(0, 0), (600, 0), (600, 600), (300, 600), (300, -300), (0, -300)]), 0.0)], 1e-3, 0, {},
     "cross"),
    # the same crossing at a point drawn on both sides
    ([(um([(0, 0), (300, 0), (600, 0), (600, 600), (300, 600), (300, 0), (300, -300), (0, -300)]),
       0.0)], 1e-3, 0, {}, "cross"),
    # a crossing along a stretch of x = 1 mm: no two sides cross at a point (Q391)
    ([(um([(1000 * x, 1000 * y) for x, y in STRETCH]), 0.0)], 1e-3, 0, {}, "crosses itself"),
    ([(um([(1000 * x, 1000 * y) for x, y in STRETCH[::-1]]), 0.0)], 1e-3, 0, {}, "crosses itself"),
    (SQUARE, 0.0, 0, {}, "h must be"),
    (SQUARE, -1e-3, 0, {}, "h must be"),
    (SQUARE, 9e-9, 0, {}, "10 grid steps"),
    (SQUARE, 1e-3, -1, {}, "step must be"),
    (SQUARE, 1e-3, 1.0, {}, "step must be"),
    (SQUARE, 1e-3, True, {}, "step must be"),
    (SQUARE, 1e-3, 0, {"edge_cut": 0.0}, "edge_cut"),
    (SQUARE, 1e-3, 0, {"edge_cut": 1.0}, "edge_cut"),
    (SQUARE, 1e-3, 0, {"shift": "no"}, "shift"),
    (SQUARE, 1e-3, 0, {"height": 0.0}, "height"),
    (SQUARE, 1e-3, 0, {"height": -1e-3}, "height"),
    (SQUARE, 1e-3, 0, {"grid": 0}, "grid"),
])
def test_AD_123b_reports_inputs(metal, h, step, options, words):
    with pytest.raises(ValueError, match=words):
        mesher.mesh_outlines(metal, h, step, **options)


def test_AD_123b_ring():
    """A ring drawn as one line touches itself along the way to the hole: accepted in both senses
    of rotation, the same metal."""
    [(points, z)] = SHAPES["hole"][0]
    assert (mesher.mesh_outlines([(points[::-1], z)], 1e-3, 1)
            == mesher.mesh_outlines([(points, z)], 1e-3, 1))


def test_AD_123b_settings():
    """The settings that differ from the defaults are recorded and act: another grid, another
    cut; the smallest h."""
    assert (mesher.EDGE_CUT, mesher.GAP_CELLS, mesher.HEIGHT_CELL, mesher.CELL_STEPS) == (
        0.2, 3, 0.6, 10)
    plain = mesher.mesh_outlines(SQUARE, 1e-3, 2)
    same = mesher.mesh_outlines(SQUARE, 1e-3, 2, edge_cut=0.2, shift=True, fixed=(), height=None,
                                grid=10**9)
    assert plain == same and plain.settings == {} and plain.mesh.grid == 10**9
    other = mesher.mesh_outlines(SQUARE, 1e-3, 2, edge_cut=0.5, shift=False, height=1.0, grid=10**6)
    assert other.settings == {"edge_cut": 0.5, "shift": False, "height": 1.0, "grid": 10**6}
    assert other.mesh.grid == 10**6
    assert sorted({c[0] for c in cells_of(other.mesh)}) == [0, 150, 300, 450]
    assert len(mesher.mesh_outlines([steps(0, 0, 20, 20)], 1e-8, 0).mesh.cells) == 4


# ===================================================================== AD-123c


def beta(fractions):
    return 1.0 / (1.0 + 2.0 * mesher.edge_shift(fractions))


def test_AD_123c_one_cell():
    """One cell: beta = 4 exp(-3/2). Two equal cells carry equal charges: the same."""
    want = 4.0 * math.exp(-1.5)
    errors = [abs(beta(f) - want) for f in ([0, 1], [0.0, 0.5, 1.0])]
    log("test_AD_123c_one_cell", errors=errors)
    assert max(errors) <= TOL_BETA


def test_AD_123c_constant():
    """64 and 128 equal cells a, s / a extrapolated in 1 / n, against the Wiener-Hopf constant."""
    c = {n: n * mesher.edge_shift([i / n for i in range(n + 1)]) for n in (64, 128)}
    error = 2.0 * c[128] - c[64] - EDGE_CONSTANT
    log("test_AD_123c_constant", error=error)
    assert abs(error) <= TOL_CONSTANT


def test_AD_123c_below():
    """The divided strip has at least the static energy of the exact one, and any further division
    lowers it: beta < 1, never smaller when a cell is split (200 seeded divisions, every cell);
    larger for splits that are not symmetric."""
    lowest = math.inf
    for seed in range(200):
        rnd = random.Random(seed)
        f = [0.0] + sorted(rnd.random() for _ in range(rnd.randint(0, 8))) + [1.0]
        before = beta(f)
        assert before < 1.0
        for i in range(len(f) - 1):
            split = f[:i + 1] + [f[i] + (f[i + 1] - f[i]) * rnd.uniform(0.01, 0.99)] + f[i + 1:]
            after = beta(split)
            assert after < 1.0
            lowest = min(lowest, after - before)
    log("test_AD_123c_below", lowest_change=lowest)
    assert lowest >= -TOL_BETA
    for f, split in (([0, 1], [0, 0.1, 1]), ([0, 1], [0, 0.4, 1]), ([0, 0.5, 1], [0, 0.2, 0.5, 1]),
                     ([0, 0.5, 1], [0, 0.5, 0.75, 1]), ([0, 0.1, 1], [0, 0.1, 0.9, 1])):
        assert beta(split) > beta(f) + 1e-3


@pytest.mark.parametrize("fractions", [
    [], [0], [1], 5, None, "01", [0, 0.5], [0.1, 1], [0, 0.5, 0.5, 1], [0, 0.6, 0.5, 1],
    [0, math.nan, 1], [0, 1.5, 1], [0, "a", 1], [0, 1e-200, 1]])
def test_AD_123c_inputs(fractions):
    with pytest.raises(ValueError):
        mesher.edge_shift(fractions)
