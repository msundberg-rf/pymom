"""Vertical walls: vias as square tubes, walls to a `pec` plane or between levels (ladder rung 7).

Rung 7, WP-13b (spec/algorithms/via-assembly.md; docs/derivations/via-assembly.md): a mesh of strips
with vertical walls and its unknowns (AD-123e), the kernel tables it needs (AD-145d), the integrals
of a segment kernel over two walls and over a cell and a wall (AD-127d), and the matrix (AD-126b).

A wall is a line along x or y between two heights. All heights of a mesh cut it into segments, each
inside one layer; line x segment is a wall cell. The current of a wall is vertical, constant across
it and linear in z. A half function carries a unit current through its edge: the half rooftop of a
strip cell, or a wall half. The heights are averaged over in the tables (`pymom.segment_tables`), so
that only integrals on the plane are left; these are along lines, with the node law of the border
rule of `pymom.mom` (D136).

Heights are compared with == to each other and to those of the stack; lateral positions are the grid
integers of the mesh, and distances that are zero are recognised on them. Python only (Q512).
Conventions (spec/conventions.md): e^{j omega t}, SI units. Input checks: `pymom._checks` (Q148), at
the public entry points only.
"""

import contextlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from pymom import _checks, greens, mom, segment_tables, tables, tl
from pymom.mom import PAIR_TOL

# ======================================================================= the mesh (AD-123e)

_INTO_ABOVE = (1, (1, -1), -1.0)
"""The wall half (direction d, (c_0, c_1), sigma) of the current out of an edge into the wall above
it: t = c_0 + c_1 u = 1 - u (via-assembly.md Sec. 2 'Half functions'). Serves `ViaMesh`."""
_INTO_BELOW = (-1, (0, 1), -1.0)
"""The same into the wall below the edge, t = u. Serves `ViaMesh`."""
_FROM_BELOW = (1, (0, 1), 1.0)
"""The same out of the wall below through the edge, upwards, t = u. Serves `ViaMesh`."""


def _line_on_grid(name, line, grid):
    """A line (x0, y0, x1, y1) in m as grid integers, the lower left end first; ValueError, naming
    it, if it is not along x or y or has the length 0 on the grid. Serves `ViaMesh`,
    `wall_pair_integral`, `cell_wall_integral`."""
    x0, y0, x1, y1 = (mom._on_grid(name, value, grid)[0] for value in line)
    if (x0, y0) == (x1, y1):
        raise ValueError(f"{name} has the length 0 on the grid of {grid} steps per metre: {line!r}")
    if x0 != x1 and y0 != y1:
        raise ValueError(f"{name} must run along x or along y: {line!r}")
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _numbers(name, values, count):
    """`count` finite real numbers as floats; ValueError otherwise, naming them. Serves `ViaMesh`,
    `wall_pair_integral`, `cell_wall_integral`."""
    try:
        values = tuple(values)
    except TypeError:
        values = (values,)
    if len(values) != count:
        raise ValueError(f"{name} must be {count} numbers, got {values!r}")
    return tuple(_checks.real(f"{name}: {values!r}: number {k}", v) for k, v in enumerate(values))


def _cell_corners(mesh):
    """The corners (x0, y0, x1, y1) of every cell in grid integers. Serves `ViaMesh`,
    `via_matrix`."""
    corners = []
    for cell in range(len(mesh.cells)):
        vertices = mesh.blocks[mesh.cell_type[cell]].vertices[mesh.cell_row[cell]].tolist()
        corners.append((*vertices[0], *vertices[2]))
    return corners


def _side(corners, local):
    """Local edge 0 ... 3 (bottom, right, top, left) of a cell as a line, lower left end first.
    Serves `ViaMesh`, `via_matrix`, `cell_wall_integral`."""
    x0, y0, x1, y1 = corners
    return ((x0, y0, x1, y0), (x1, y0, x1, y1), (x0, y1, x1, y1), (x0, y0, x0, y1))[local]


def _common(one, two):
    """The common part of two closed boxes (x0, y0, x1, y1), a line or a point included; None if
    they are apart. Serves `ViaMesh`."""
    x0, y0, x1, y1 = (max(one[0], two[0]), max(one[1], two[1]), min(one[2], two[2]),
                      min(one[3], two[3]))
    return (x0, y0, x1, y1) if x0 <= x1 and y0 <= y1 else None


def _check_wall(name, wall, line, stack):
    """ValueError if the wall (six numbers, its line on the grid) has no height, leaves the stack or
    stands on a `metal` plane. Serves `ViaMesh`."""
    z_a, z_b = wall[4:]
    if not z_a < z_b:
        raise ValueError(f"{name}: needs z_a < z_b")
    for z in (z_a, z_b):
        try:
            stack.layer_of(z)
        except ValueError as error:
            raise ValueError(f"{name}: an end lies outside the stack: {error}") from None
    if tl._plane_at(stack, z_a) == "metal":
        raise ValueError(f"{name}: the foot lies on a metal plane: line charges are missing, a later "
                         "version (Q496)")


def _check_conforming(name, wall, line, mesh, corners):
    """ValueError if, on a level in the height range of the wall, its line runs through a cell or
    touches one along a length without being a full side of it (via-assembly.md Sec. 2 item 4).
    Serves `ViaMesh`."""
    for cell, box in enumerate(corners):
        z = mesh.cells[cell][4]
        if not wall[4] <= z <= wall[5]:
            continue
        common = _common(line, box)
        if common is None or common[:2] == common[2:]:
            continue
        if not any(line[k] == line[k + 2] in (box[k], box[k + 2]) for k in (0, 1)):
            raise ValueError(f"{name}: runs through the inside of cell {cell}, {mesh.cells[cell]!r}")
        if line not in [_side(box, local) for local in range(4)]:
            raise ValueError(f"{name}: is not a full side of cell {cell}, {mesh.cells[cell]!r}, "
                             "which it touches along a length")


def _check_two_walls(names, walls, lines):
    """ValueError for two walls on one line with a common part of their heights, and for two
    different lines with more than an end point in common if the walls have a height in common.
    Serves `ViaMesh`."""
    lo, hi = max(wall[4] for wall in walls), min(wall[5] for wall in walls)
    if lines[0] == lines[1]:
        if lo < hi:
            raise ValueError(f"{names[0]} and {names[1]} stand on one line and have a part of their "
                             "heights in common")
        return
    common = _common(*lines)
    if lo > hi or common is None:
        return
    is_point = common[:2] == common[2:]
    if not (is_point and all(common[:2] in (line[:2], line[2:]) for line in lines)):
        raise ValueError(f"{names[0]} and {names[1]} have more than an end point of their lines in "
                         "common")


def _checked_heights(mesh, stack, walls, cuts):
    """The one list of heights of the mesh, ascending: those of the stack, the levels, the ends of
    the walls, the cuts, as they are given (via-assembly.md Sec. 2 item 2). ValueError for two that
    are less than one step of the grid apart (D179). Serves `ViaMesh`."""
    heights = {z for z in stack.heights if math.isfinite(z)} | set(mesh.levels) | set(cuts)
    heights = sorted(heights | {z for wall in walls for z in wall[4:]})
    for one, two in zip(heights, heights[1:]):
        if two - one < 1.0 / mesh.grid:
            raise ValueError(f"the heights {one!r} and {two!r} m are less than one step of the grid "
                             f"(1/{mesh.grid} m) apart: they are one height, give the same number for "
                             "both (D179)")
    return tuple(heights)


@dataclass(frozen=True)
class ViaMesh:
    """A mesh of strips with vertical walls and its unknowns.

    Implements: AD-123e
    Decision: D114, D179

    Constructed as `ViaMesh(mesh, stack, walls, *, cuts=())`; via-assembly.md Sec. 2.

    mesh    : `pymom.mom.Mesh`, the strips
    stack   : `pymom.tl.Stack`
    walls   : sequence of (x0, y0, x1, y1, z_a, z_b) in m, z_a < z_b, a line along x or y between two
              heights. Stored with the line on the grid of the mesh, its lower left end first. A wall
              is a full side of every cell it touches along a length, on every level from z_a to z_b
    cuts    : further heights in m at which every wall is cut (keyword only)
    heights : the finite heights of the stack, the levels, the ends of the walls and the cuts,
              ascending; a segment (z_a, z_b) is the space between two neighbours
    wall_cells : (line, segment) of every wall cell, the line (x0, y0, x1, y1) in grid integers: line
              by line in the order of the first wall on it, from below
    unknowns : the half functions of every unknown, a tuple each. First those of the mesh in its
              order, S^+ then S^-; then for each line and each height at which a wall cell ends, from
              below: on a `pec` plane one per wall cell, its half alone; where strip cells have the
              line as a side one per wall cell (below, above), first the half of the reference cell
              (S^+ of an inner edge, the cell of an open one), then that of the wall; elsewhere one
              from the wall below to the wall above, or none at a free end.
              A strip half is ("strip", cell, local side, sigma), a wall half ("wall", wall cell,
              direction, (c_0, c_1), sigma): the current direction x (c_0 + c_1 u), u from 0 at the
              lower to 1 at the upper end. sigma = +1 where the current leaves the half through its
              edge, -1 where it enters there
    segments, levels : those that carry a half function, ascending
    rho_max : the diagonal of the box around all cells and walls, m
    reported : the free ends, one string each

    Raises ValueError for: mesh not a `Mesh`; stack not a `Stack`; a wall, named with its number and
    numbers, that is not six finite numbers, has z_a >= z_b, an end outside the stack, a line not
    along x or y or of length 0 on the grid, or its foot on a `metal` plane; that is not a full side
    of a cell it touches along a length or runs through one, on a level in its height range; two
    walls on one line with a common part of their heights; two walls with a height in common whose
    lines have more than an end point in common; a cut that is not finite or outside the stack; two
    heights less than one step of the grid apart (both are named); a level with a half function on or
    beyond an end plane.
    """

    mesh: mom.Mesh
    stack: tl.Stack
    walls: tuple
    cuts: tuple = field(default=(), kw_only=True)
    heights: tuple = field(init=False)
    segments: tuple = field(init=False)
    wall_cells: tuple = field(init=False)
    unknowns: tuple = field(init=False)
    levels: tuple = field(init=False)
    rho_max: float = field(init=False)
    reported: tuple = field(init=False)

    def __post_init__(self):
        mesh, stack = self.mesh, self.stack
        mom._check_mesh(mesh)
        if not isinstance(stack, tl.Stack):
            raise ValueError(f"stack must be a pymom.tl.Stack, got {stack!r}")
        try:
            given, cuts = tuple(self.walls), tuple(self.cuts)
        except TypeError:
            raise ValueError("walls and cuts must be sequences, got "
                             f"{self.walls!r}, {self.cuts!r}") from None
        cuts = tuple(_checks.real(f"cuts[{k}]", z) for k, z in enumerate(cuts))
        for z in cuts:
            stack.layer_of(z)

        names, walls, lines = [], [], []
        for number, wall in enumerate(given):
            name = f"wall {number} {wall!r}"
            numbers = _numbers(name, wall, 6)
            line = _line_on_grid(name, numbers[:4], mesh.grid)
            _check_wall(name, numbers, line, stack)
            names.append(name)
            walls.append((*(k / mesh.grid for k in line), *numbers[4:]))
            lines.append(line)
        heights = _checked_heights(mesh, stack, walls, cuts)
        corners = _cell_corners(mesh)
        for number, (wall, line) in enumerate(zip(walls, lines)):
            _check_conforming(names[number], wall, line, mesh, corners)
            for other in range(number):
                pair = other, number
                _check_two_walls(*([every[k] for k in pair] for every in (names, walls, lines)))

        wall_cells = []
        for line in dict.fromkeys(lines):
            of_line = [wall for wall, one in zip(walls, lines) if one == line]
            wall_cells += [(line, (lo, hi)) for lo, hi in zip(heights, heights[1:])
                           if any(wall[4] <= lo and hi <= wall[5] for wall in of_line)]
        unknowns = [tuple(("strip", *half) for half in mom._halves(mesh, i))
                    for i in range(len(mesh.rooftops))]
        junctions, reported = _junctions(mesh, stack, heights, wall_cells, corners)
        unknowns += junctions
        halves = [half for unknown in unknowns for half in unknown]
        levels = sorted({mesh.cells[half[1]][4] for half in halves if half[0] == "strip"})
        for z in levels:
            mom._check_level(stack, z)
        values = {
            "walls": tuple(walls), "cuts": cuts, "heights": heights,
            "segments": tuple(sorted({wall_cells[half[1]][1] for half in halves
                                      if half[0] == "wall"})),
            "wall_cells": tuple(wall_cells), "unknowns": tuple(unknowns), "levels": tuple(levels),
            "rho_max": _diagonal(corners + lines, mesh.grid), "reported": tuple(reported),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)


def _junctions(mesh, stack, heights, wall_cells, corners):
    """The unknowns at the ends of the wall cells, each a tuple of half functions, and the reports
    of the free ends (via-assembly.md Sec. 2 'Unknowns'). Serves `ViaMesh`."""
    # the strip cell, with its local side, that every side of a cell has as reference: S^+ of an
    # inner edge, the only cell of an open one
    reference = {}
    for edge in range(len(mesh.edge_cells)):
        cell, local = int(mesh.edge_cells[edge, 0]), int(mesh.edge_local[edge, 0])
        reference[_side(corners[cell], local), mesh.cells[cell][4]] = cell, local
    unknowns, reported = [], []
    for line in dict.fromkeys(line for line, _ in wall_cells):
        below, above = {}, {}  # height -> the wall cell of this line that ends there
        for number, (one, (z_a, z_b)) in enumerate(wall_cells):
            if one == line:
                above[z_a] = below[z_b] = number
        for z in heights:
            # the halves from the edge into the wall below and into the wall above
            into = [("wall", cells[z], *half) for cells, half in ((below, _INTO_BELOW),
                                                                  (above, _INTO_ABOVE))
                    if z in cells]
            if tl._plane_at(stack, z) == "pec":
                unknowns += [(half,) for half in into]
            elif (line, z) in reference:
                strip = ("strip", *reference[line, z], 1.0)
                unknowns += [(strip, half) for half in into]
            elif len(into) == 2:
                unknowns.append((("wall", below[z], *_FROM_BELOW), into[1]))
            elif len(into) == 1:
                x0, y0, x1, y1 = (k / mesh.grid for k in line)
                reported.append(f"free end at z = {z!r} m of the wall on the line ({x0!r}, {y0!r}) to "
                                f"({x1!r}, {y1!r}) m: no unknown, no current there")
    return unknowns, reported


def _diagonal(boxes, grid):
    """The diagonal in m of the box around boxes (x0, y0, x1, y1) in grid integers: the largest
    distance of two of their points; not below the one that `mom._check_kernel` forms from the
    positions in m. 0 without boxes. Serves `ViaMesh`."""
    if not boxes:
        return 0.0
    around = (min(box[0] for box in boxes), min(box[1] for box in boxes),
              max(box[2] for box in boxes), max(box[3] for box in boxes))
    in_metres = tuple(k / grid for k in around)
    return max(mom._max_lateral(in_metres, in_metres),
               math.hypot((around[2] - around[0]) / grid, (around[3] - around[1]) / grid))


# ======================================================================= the tables (AD-145d)


WAVELENGTH_TOL = 1.0e-12
"""`via_matrix` takes a table of a segment whose `wavelength` agrees with that of the stack at omega
within WAVELENGTH_TOL (relative): room for an omega formed in another order, about 1e-16.

Implements: AD-126b
Decision: D185
"""


def _wall_table_keys(via_mesh):
    """The keys (kind, field, source, w, v) of the tables of the segments, in their order
    (via-assembly.md Sec. 3 'Which'). Serves `via_kernels`, `via_matrix`."""
    segments, levels = via_mesh.segments, via_mesh.levels
    pairs = [(one, two) for k, one in enumerate(segments) for two in segments[k:]]
    from_levels = [(level, segment) for level in levels for segment in segments]
    keys = [("k_phi", *places, 0, 0) for places in pairs + from_levels]
    keys += [("g_a_zz", one, two, w, v) for one, two in pairs for w in (0, 1) for v in (0, 1)
             if one != two or w <= v]
    keys += [("c_phi", field, source, 0, v)
             for field, source in [(one, two) for one in segments for two in segments] + from_levels
             for v in (0, 1)]
    return keys


def _check_via_mesh(via_mesh):
    """ValueError unless `via_mesh` is a `ViaMesh`. Serves `via_kernels`, `via_matrix`."""
    if not isinstance(via_mesh, ViaMesh):
        raise ValueError(f"via_mesh must be a pymom.vias.ViaMesh, got {via_mesh!r}")


@contextlib.contextmanager
def _naming_the_table(*keys):
    """A ValueError raised inside, as every error of the driver is one, comes out as the same type
    with the keys of the tables that were being made in front. Serves `via_kernels`."""
    try:
        yield
    except ValueError as error:
        raise type(error)(f"table {' or '.join(map(repr, keys))}: {error}") from error


def via_kernels(via_mesh, omega, *, engine="auto", **table_options):
    """The kernel tables a mesh with walls needs, keyed as `via_matrix` looks them up.

    Implements: AD-145d

    via-assembly.md Sec. 3 'Which': for the levels and segments that carry a half function, all up to
    `via_mesh.rho_max`:
    - strips: ("g_a_xx", z_m, z_n), ("k_phi", z_m, z_n) for z_m <= z_n, as
      `pymom.mom.mesh_kernels` makes them;
    - walls (`pymom.segment_tables.segment_table`): (kind, field, source, w, v), a segment as
      (z_a, z_b), a level as a number: "k_phi" for two segments field <= source and for a level and
      a segment; "g_a_zz" for two segments field <= source with the weights w, v = 0, 1, for a
      segment with itself w <= v; "c_phi" for every two segments and for a level and a segment,
      v = 0, 1.
    A pair of places the other way round follows from one of these (`via_matrix`).

    via_mesh : `ViaMesh`; the stack is its own, isotropic or uniaxial layers
    omega    : angular frequency, rad/s, > 0
    engine   : "auto", "native" or "python": the way the tables of the strips are made; those of the
               walls are made by Python
    table_options : settings of the tables (tau_tab, c_n, n_start, n_max, max_split, c_lambda) and
               keywords of the driver (a, c_h, c_retry, path_options, tail_options) for every table;
               c_retry not for those of one level, which do not take it
    Returns a dict; empty for a mesh without unknowns.

    Raises ValueError, before the first table, for: via_mesh not a `ViaMesh`; an unknown engine; a
    layer in which nothing decays (`greens._check_stack`); omega not a finite real number > 0; an
    option name no table takes. While building
    the errors of the tables, those of the driver with the key of the table in front (of the two keys
    of a pair of strip levels, which are made together); no partial dict is returned.
    """
    _check_via_mesh(via_mesh)
    tables._check_engine(engine)
    stack = via_mesh.stack
    greens._check_stack(stack)
    omega = _checks.positive("omega", omega)
    for name in table_options:
        if name not in mom._taken_options(False):
            raise ValueError(f"table option {name!r} is not taken by any table")
    rho_max = via_mesh.rho_max
    built = {}
    for z_m, z_n in mom._level_pairs(via_mesh.levels):
        with _naming_the_table(("g_a_xx", z_m, z_n), ("k_phi", z_m, z_n)):
            built.update(
                mom._level_pair_tables(stack, omega, z_m, z_n, rho_max, engine, table_options))
    for key in _wall_table_keys(via_mesh):
        kind, one, two, w, v = key
        with _naming_the_table(key):
            built[key] = segment_tables.segment_table(
                kind, stack, omega, one, two, rho_max, field_weight=w, source_weight=v,
                **table_options)
    return built


# ================================================================ integrals on the plane (AD-127d)


class _Rule(NamedTuple):
    """A mean over two supports on the plane: the sum over k of h_k rho_k Kbar(rho_k) +
    h_1k Hhat_1(rho_k) + h_2k Hhat_2(rho_k) + p_2k P_2(rho_k), one after the other. A weight array
    that is not needed is None. The kernel does not enter. Serves `wall_pair_integral`,
    `cell_wall_integral`, `via_matrix`."""

    rho: np.ndarray
    h: np.ndarray | None = None
    h_1: np.ndarray | None = None
    h_2: np.ndarray | None = None
    p_2: np.ndarray | None = None


def _line_nodes(d, cuts, grid, tol):
    """The nodes on a line at the distance |d| from 0, d != 0, between the first and the last of the
    `cuts`, piece by piece between them, an empty one left out; d and the cuts in grid integers.
    t = |d| sinh tau, R = |d| cosh tau, nodes in tau as the border rule with the size 1 for every
    piece (mom-assembly.md Sec. 5.6 'Border rule' e; D136). Returns (t, R, the weights of d tau).
    Serves `wall_pair_integral`, `cell_wall_integral`, `via_matrix`."""
    cuts = sorted(cuts)
    pieces = np.array([(lo, hi) for lo, hi in zip(cuts, cuts[1:]) if lo < hi], dtype=float) / grid
    distance = abs(d) / grid
    tau_0, tau_1 = np.arcsinh(pieces.T / distance)
    _, tau, weights = mom._segment_nodes(tau_0, tau_1, np.ones(len(pieces)), tol)
    return distance * np.sinh(tau), distance * np.cosh(tau), weights


def _parallel_nodes(length, b_0, b_1, d, grid, tol):
    """Rule (A) of via-assembly.md Sec. 4: (R, the weights l(t) d tau) for two parallel lines, the
    first from 0 to `length`, the second from b_0 to b_1 along it, at the distance d != 0, grid
    integers; l(t) in m, the length of the first line with a partner t further. Serves as
    `_line_nodes`."""
    t, distance, weights = _line_nodes(d, (b_0 - length, b_0, b_1 - length, b_1), grid, tol)
    common = np.minimum(length / grid, b_1 / grid - t) - np.maximum(0.0, b_0 / grid - t)
    return distance, np.maximum(0.0, common) * weights


def _difference_sides(e, f):
    """The rectangle of f - e for two lines at right angles, grid integers, as its sides in the order
    of a closed path counter-clockwise from the bottom: (d, the distance from 0, outward positive;
    the axis along the side, 0 for x; its two ends along it; the other coordinate). A side with d = 0
    is left out: it contributes nothing. Serves as `_line_nodes`."""
    x0, y0, x1, y1 = f[0] - e[2], f[1] - e[3], f[2] - e[0], f[3] - e[1]
    sides = ((-y0, 0, (x0, x1), y0), (x1, 1, (y0, y1), x1), (y1, 0, (x0, x1), y1),
             (-x0, 1, (y0, y1), x0))
    return [side for side in sides if side[0] != 0]


def _length(line):
    """The length of a line in grid integers. Serves as `_line_nodes`."""
    return line[2] - line[0] + line[3] - line[1]


def _axis(line):
    """0 for a line along x, 1 along y. Serves as `_line_nodes`."""
    return 0 if line[1] == line[3] else 1


def _offsets(e, f):
    """For two parallel lines: (b_0, b_1, d), the ends of f along e from the start of e, and f - e
    across them, along +y for lines along x, +x for lines along y. Serves as `_line_nodes`."""
    axis = _axis(e)
    return f[axis] - e[axis], f[axis + 2] - e[axis], f[1 - axis] - e[1 - axis]


def _wall_pair_rule(e, f, grid, tol):
    """The `_Rule` of two lines in grid integers (via-assembly.md Sec. 4 (A), (A0), (B)). Serves
    `wall_pair_integral`, `via_matrix`."""
    length = _length(e)
    size = length / grid * (_length(f) / grid)
    if _axis(e) == _axis(f):
        b_0, b_1, d = _offsets(e, f)
        if d == 0:  # (A0)
            ends = np.array([abs(b_1), abs(b_0 - length), abs(b_0), abs(b_1 - length)]) / grid
            return _Rule(ends, p_2=np.array([1.0, 1.0, -1.0, -1.0]) / size)
        distance, weights = _parallel_nodes(length, b_0, b_1, d, grid, tol)
        return _Rule(distance, h=weights / size)
    parts = []
    for d, _, ends, _ in _difference_sides(e, f):  # (B)
        _, distance, weights = _line_nodes(d, ends, grid, tol)
        parts.append((distance, d / grid * weights))
    distance, weights = (np.concatenate(one) for one in zip(*parts))
    return _Rule(distance, h_1=weights / size)


def _cell_wall_rule(cell, f, grid, tol):
    """The `_Rule` of a cell (x0, y0, x1, y1) and a line f in grid integers (via-assembly.md Sec. 4
    (C)), side by side of the cell, counter-clockwise from the bottom. Serves `cell_wall_integral`,
    `via_matrix`."""
    parts = []  # (R, weights of Hhat_1, weights of Hhat_2)
    for local, inward in enumerate((1, -1, -1, 1)):  # the inner normal along +y, -x, -y, +x
        e = _side(cell, local)
        if _axis(e) == _axis(f):
            b_0, b_1, d = _offsets(e, f)
            if d != 0:
                distance, weights = _parallel_nodes(_length(e), b_0, b_1, d, grid, tol)
                parts.append((distance, d * inward / grid * weights, np.zeros(len(distance))))
            continue
        across = 1 - _axis(e)  # the axis of the inner normal of e
        for d, axis, ends, other in _difference_sides(e, f):
            t, distance, weights = _line_nodes(d, ends, grid, tol)
            normal = inward * (t if axis == across else other / grid)  # D . nu
            parts.append((distance, np.zeros(len(distance)), d / grid * normal * weights))
    distance, h_1, h_2 = (np.concatenate(one) for one in zip(*parts))
    size = ((cell[2] - cell[0]) / grid) * ((cell[3] - cell[1]) / grid) * (_length(f) / grid)
    return _Rule(distance, h_1=h_1 / size, h_2=h_2 / size)


def _mean(table, rule):
    """The sum of a `_Rule` for one table. A distance above the rho_max of the table by at most
    RHO_CLIP (relative; rounding) is taken as rho_max, more is a RuntimeError (the rule of the border
    rule, mom-assembly.md Sec. 5.6 f; D136). Serves `wall_pair_integral`, `cell_wall_integral`,
    `via_matrix`."""
    rho_max = float(getattr(table, "rho_max", math.inf))
    largest = float(np.max(rule.rho))
    if largest > rho_max * (1.0 + mom.RHO_CLIP):
        raise RuntimeError(f"wall integral: a distance {largest!r} lies above the table's rho_max = "
                           f"{rho_max!r}")
    rho = np.minimum(rule.rho, rho_max)
    at_node = np.zeros(len(rho), dtype=complex)
    if rule.h is not None:
        at_node += rule.h * rho * table.value(rho)
    if any(weights is not None for weights in rule[2:]):
        for weights, values in zip(rule[2:], table.repeated_integrals(rho)):
            if weights is not None:
                at_node += weights * values
    return sum(at_node.tolist(), 0j)


def _check_plane_arguments(table, tol, grid):
    """(tol, grid) checked, and the interface of the table. Serves `wall_pair_integral`,
    `cell_wall_integral`."""
    for name in ("value", "repeated_integrals"):
        if not callable(getattr(table, name, None)):
            raise ValueError(f"table {table!r} has no method {name!r}")
    return _check_tol("tol", tol), mom._check_grid(grid)


def _check_tol(name, tol):
    """A tolerance of the plane rules: a real number within `mom.PAIR_TOL_RANGE`. Serves
    `wall_pair_integral`, `cell_wall_integral`, `via_matrix`."""
    value = _checks.real(name, tol)
    if not mom.PAIR_TOL_RANGE[0] <= value <= mom.PAIR_TOL_RANGE[1]:
        raise ValueError(f"{name} must lie within {mom.PAIR_TOL_RANGE!r}, got {tol!r}")
    return value


def wall_pair_integral(table, e, f, *, tol=PAIR_TOL, grid=mom.GRID):
    """The mean of a segment kernel over two walls, (1/(|e||f|)) int_e int_f Kbar(|r' - r|).

    Implements: AD-127d
    Decision: D114, D136

    via-assembly.md Sec. 4: parallel lines (A), lines on one line (A0) in closed form with P_2, lines
    at right angles (B); one rule for every distance (Q506).

    table : an object with `value` and `repeated_integrals` of
            `pymom.segment_tables.SegmentTable`; its `rho_max`, if it has one, is at least the
            largest distance
    e, f  : the lines (x0, y0, x1, y1) of the two walls along x or y, m; rounded to the grid
    tol   : tolerance of every piece of the rule, relative to its size (default PAIR_TOL)
    grid  : steps per metre (default `pymom.mom.GRID`)
    Returns the mean, complex, in the unit of the kernel.

    Raises ValueError for: a table without the two methods; a line that is not four finite numbers,
    not along x or y or of length 0 on the grid; tol outside `pymom.mom.PAIR_TOL_RANGE`; a bad grid.
    RuntimeError for a distance beyond the rho_max of the table.
    """
    tol, grid = _check_plane_arguments(table, tol, grid)
    e, f = (_line_on_grid(name, _numbers(name, line, 4), grid) for name, line in (("e", e), ("f", f)))
    return _mean(table, _wall_pair_rule(e, f, grid, tol))


def cell_wall_integral(table, cell, f, *, tol=PAIR_TOL, grid=mom.GRID):
    """The mean of a segment kernel over a cell and a wall, (1/(A |f|)) int_cell int_f Kbar.

    Implements: AD-127d
    Decision: D114, D136

    via-assembly.md Sec. 4 (C): along the sides of the cell, with the repeated integrals of the
    kernel; the wall may lie anywhere, on a side, through the cell or apart.

    cell : (x0, y0, x1, y1), x0 < x1, y0 < y1, m; rounded to the grid. The other arguments, the return
           value and the errors as `wall_pair_integral`; ValueError also for a cell that is
           degenerate on the grid.
    """
    tol, grid = _check_plane_arguments(table, tol, grid)
    corners = tuple(mom._on_grid("cell", value, grid)[0] for value in _numbers("cell", cell, 4))
    if not (corners[0] < corners[2] and corners[1] < corners[3]):
        raise ValueError(f"cell is degenerate on the grid of {grid} steps per metre: {cell!r}")
    f = _line_on_grid("f", _numbers("f", f, 4), grid)
    return _mean(table, _cell_wall_rule(corners, f, grid, tol))


# ======================================================================= the matrix (AD-126b)


class _Half(NamedTuple):
    """A half function as the fill needs it. Serves `via_matrix`.

    place  : the level of a strip half, the segment of a wall half
    shape  : the cell or the line, (x0, y0, x1, y1) in grid integers
    sigma  : +1 or -1
    edge   : of a strip half without partner across its edge: that edge, a line; else None
    current: of a wall half: direction x length of the segment, m; else 0
    weights: of a wall half (c_0, c_1)
    factor : of a wall half mu_t eps_z of its layer
    """

    place: object
    shape: tuple
    sigma: float
    edge: tuple | None = None
    current: float = 0.0
    weights: tuple = ()
    factor: complex = 1.0

    @property
    def is_wall(self):
        return isinstance(self.place, tuple)


def _halves_of(via_mesh, corners):
    """The `_Half`s of every unknown. Serves `via_matrix`."""
    unknowns = []
    for unknown in via_mesh.unknowns:
        alone = sum(half[0] == "strip" for half in unknown) == 1
        halves = []
        for kind, number, *rest in unknown:
            if kind == "strip":
                local, sigma = rest
                halves.append(_Half(via_mesh.mesh.cells[number][4], corners[number], sigma,
                                    edge=_side(corners[number], local) if alone else None))
                continue
            direction, weights, sigma = rest
            line, (z_a, z_b) = via_mesh.wall_cells[number]
            layer = via_mesh.stack.layers[via_mesh.stack.layer_of(z_a) - 1]
            halves.append(_Half((z_a, z_b), line, sigma, current=direction * (z_b - z_a),
                                weights=weights, factor=layer.mu_t * layer.eps_z))
        unknowns.append(halves)
    return unknowns


class _WallFill:
    """The entries of the matrix that a wall takes part in (via-assembly.md Sec. 5). Serves
    `via_matrix`.

    halves : of `_halves_of`; kernels : of `via_kernels`; grid, tol : of the plane rules
    means  : (key of the table, both shapes from the lower left corner of the first) -> mean, every
             one formed once ('Classes', Sec. 4)
    """

    def __init__(self, halves, kernels, omega, grid, tol):
        self.halves, self.kernels, self.omega = halves, kernels, omega
        self.grid, self.tol = grid, tol
        self.means = {}
        self.rules = {}  # both shapes -> `_Rule`

    def mean(self, key, p, q):
        """The mean of the table `key` over the shapes p and q, of which one or both are lines."""
        x, y = p[:2]
        shapes = tuple((one[0] - x, one[1] - y, one[2] - x, one[3] - y) for one in (p, q))
        if (key, shapes) not in self.means:
            if shapes not in self.rules:
                p, q = shapes
                is_line = [one[0] == one[2] or one[1] == one[3] for one in shapes]
                self.rules[shapes] = (
                    _wall_pair_rule(p, q, self.grid, self.tol) if all(is_line)
                    else _cell_wall_rule(*((q, p) if is_line[0] else (p, q)), self.grid, self.tol))
            self.means[key, shapes] = _mean(self.kernels[key], self.rules[shapes])
        return self.means[key, shapes]

    def charge_charge(self, p, q):
        """sigma_p sigma_q <<Kbar^Phi(p|q)>>; the kernel is symmetric in the two places."""
        key = ("k_phi", p.place, q.place, 0, 0)
        if key not in self.kernels:
            key = ("k_phi", q.place, p.place, 0, 0)
        return p.sigma * q.sigma * self.mean(key, p.shape, q.shape)

    def charge_current(self, p, q, shape):
        """sigma_p d_q l_q sum_v c_{q,v} <<Cbar^Phi_v(p|q)>> of the charge of p, spread over `shape`,
        and the current of the wall half q."""
        total = 0j
        for v, c in enumerate(q.weights):
            if c != 0:
                total += c * self.mean(("c_phi", p.place, q.place, 0, v), shape, q.shape)
        return p.sigma * q.current * total

    def current_current(self, p, q):
        """d_p d_q l_p l_q sum_{w,v} c_{p,w} c_{q,v} <<Gbar_{w,v}(p|q)>> of two wall halves. A table
        that exists only for the places exchanged gives Gbar_{w,v}(A|B) = [mu_t(A) eps_z(A)/(mu_t(B)
        eps_z(B))] Gbar_{v,w}(B|A) (Sec. 3 'Exchanged')."""
        total = 0j
        for w, c_p in enumerate(p.weights):
            for v, c_q in enumerate(q.weights):
                if c_p == 0 or c_q == 0:
                    continue
                key, factor = ("g_a_zz", p.place, q.place, w, v), 1.0
                if key not in self.kernels:
                    key, factor = ("g_a_zz", q.place, p.place, v, w), p.factor / q.factor
                total += c_p * c_q * factor * self.mean(key, p.shape, q.shape)
        return p.current * q.current * total

    def entry(self, i, j):
        """(the part of K^Phi, the part of C^Phi and G^A_zz) of C[i, j], in ohm, without the pairs of
        two strip halves: the table of Sec. 5."""
        charges = mixed = currents = 0j
        for p in self.halves[i]:
            for q in self.halves[j]:
                if not (p.is_wall or q.is_wall):
                    continue
                charges += self.charge_charge(p, q)
                if q.is_wall:
                    mixed += self.charge_current(p, q, p.shape)
                else:
                    mixed += self.charge_current(q, p, q.shape)
                    if q.edge is not None:  # in a rooftop the edges of its two halves cancel
                        mixed -= self.charge_current(q, p, q.edge)
                if p.is_wall and q.is_wall:
                    currents += self.current_current(p, q)
        return (mom._v_value(self.omega, charges),
                mom._v_value(self.omega, mixed) + mom._a_value(self.omega, currents))


def _strip_part(via_mesh, kernels, omega, given):
    """The matrix of all unknowns from the pairs of two strip halves (Sec. 5 step 1): the results of
    `mom._strip_matrix`. Every kernel object of the strips is checked before. Serves
    `via_matrix`."""
    halves = []
    for unknown in via_mesh.unknowns:
        strips = [half[1:] for half in unknown if half[0] == "strip"]
        axis = mom._half(strips[0])[0] if strips else "x"
        halves.append((axis, tuple(mom._strip_half(via_mesh.mesh, half) for half in strips)))
    plan = mom._fill_plan(via_mesh.mesh, halves, kernels)
    return mom._strip_matrix(via_mesh.mesh, halves, plan, via_mesh.stack, omega, given)


def _check_wall_tables(via_mesh, kernels, omega):
    """ValueError if a table of a segment is missing, has not the interface of a `SegmentTable`,
    ends before the largest distance of the mesh, or was made for another frequency: its
    `wavelength`, if it has one, is not that of the stack at omega within WAVELENGTH_TOL (D185).
    Another stack is noticed only if its largest index (`greens._index`) differs. Serves
    `via_matrix`."""
    wavelength = tables._wavelength(via_mesh.stack, omega)
    for key in _wall_table_keys(via_mesh):
        if key not in kernels:
            raise ValueError(f"kernels has no entry for {key!r}")
        table = kernels[key]
        for name in ("value", "repeated_integrals"):
            if not callable(getattr(table, name, None)):
                raise ValueError(f"kernels[{key!r}] has no method {name!r}")
        rho_max = _checks.real(f"kernels[{key!r}].rho_max", getattr(table, "rho_max", math.inf),
                               finite=False)
        if rho_max < via_mesh.rho_max:
            raise ValueError(f"kernels[{key!r}]: rho_max = {rho_max!r} is below the largest lateral "
                             f"distance {via_mesh.rho_max!r} of the mesh")
        made_for = _checks.real(f"kernels[{key!r}].wavelength",
                                getattr(table, "wavelength", wavelength), finite=False)
        # True also for inf with inf, a stack without a guided wavelength
        if not math.isclose(made_for, wavelength, rel_tol=WAVELENGTH_TOL, abs_tol=0.0):
            raise ValueError(f"kernels[{key!r}] was made for the wavelength {made_for!r} m, not "
                             f"{wavelength!r}: another frequency, or a stack with another largest "
                             "index Re sqrt(eps mu)")


def _segment_reports(via_mesh, omega):
    """The lambda_g/10 reports of the segments that carry a half function, by the rule of
    `mom._wavelength_reports` (D100): the current is linear in z. Serves `via_matrix`."""
    reports = []
    for z_a, z_b in via_mesh.segments:
        guided = mom._guided_wavelength(via_mesh.stack, omega, (z_a + z_b) / 2.0)
        reports += mom._size_reports(f"segment ({z_a!r}, {z_b!r}) m", "length", z_b - z_a, guided)
    return reports


def via_matrix(via_mesh, kernels, omega, *, pair_tol=PAIR_TOL):
    """The matrix C of a mesh of strips and vertical walls, one row and column per unknown of
    `ViaMesh.unknowns`.

    Implements: AD-126b
    Decision: D100, D136, D185

    via-assembly.md Sec. 5: C_ij = j omega mu_0 <T_i; G^A; T_j> + (1/(j omega eps_0)) <div T_i
    (K^Phi div T_j + C^Phi z . T_j)>, the sum over the half functions of i and of j. The pairs of two
    strip halves come from the Python fill of `pymom.mom.z_matrix`, all others from the tables of the
    segments and the rules of Sec. 4, for i <= j; C[j, i] = C[i, j] (Q507). The part of a vertical
    test and a horizontal source enters through C^Phi with the places exchanged and an integral along
    the edge of the strip half of a junction. No metal loss. The matrix is not a way to the inductance
    of a closed loop below about 1 MHz: the charge parts, about 1/(omega C), cancel around the loop
    and leave omega L, and rounding grows like 1/f^2 (Sec. 6; a loop of a few mm: 1e-7 of L at 1 MHz,
    3e-5 at 100 kHz, up to 1e-2 at 10 kHz). Without walls the result is that of
    `z_matrix(..., engine="python")`.

    via_mesh : `ViaMesh`
    kernels  : mapping as `via_kernels` returns it, made for the same stack at the same omega. The
               tables of the walls are checked for another frequency (their `wavelength`, within
               WAVELENGTH_TOL), not for every other stack: one with the same largest index,
               Re sqrt(eps mu) (uniaxial layers: of the three products of D182), is not noticed
    omega    : angular frequency, rad/s, > 0
    pair_tol : tolerance of the border rule for the strips and of the plane rules for the walls
               (default PAIR_TOL)
    Returns a `pymom.mom.MatrixResult`. Its counts and `max_cell_d` are those of the strips;
    `reported` holds the reports of `z_matrix`, the free ends, the segments longer than lambda_g /
    CELLS_PER_WAVELENGTH, and the number of integrals with a wall; `settings` pair_tol if it is not
    the default.

    Raises ValueError, before any integral, for: via_mesh not a `ViaMesh`; a layer in which
    nothing decays (`greens._check_stack`); omega not a finite real number > 0; pair_tol outside
    `pymom.mom.PAIR_TOL_RANGE`; kernels not a mapping,
    or one of them missing (its key is named), with a rho_max below the largest distance, or, of a
    wall, made for another frequency; and as `z_matrix` for those of the strips. After the integrals
    for an entry that is nan or inf, the first one named.
    """
    _check_via_mesh(via_mesh)
    mesh, stack = via_mesh.mesh, via_mesh.stack
    omega = _checks.positive("omega", omega)
    greens._check_stack(stack)
    if not isinstance(kernels, Mapping):
        raise ValueError(f"kernels must be a mapping as `via_kernels` returns it, got {kernels!r}")
    pair_tol = _check_tol("pair_tol", pair_tol)
    given = mom._check_orders({"pair_tol": pair_tol} if pair_tol != PAIR_TOL else None)
    _check_wall_tables(via_mesh, kernels, omega)
    matrix, near_pairs, far_pairs, kept = _strip_part(via_mesh, kernels, omega, given)

    fill = _WallFill(_halves_of(via_mesh, _cell_corners(mesh)), kernels, omega, mesh.grid, pair_tol)
    # the unknowns with a wall half come after those of the mesh
    for j in range(len(mesh.rooftops), len(matrix)):
        for i in range(j + 1):
            matrix[i, j] += sum(fill.entry(i, j))
            matrix[j, i] = matrix[i, j]
    mom._check_matrix(matrix)

    reports = {*mom._wavelength_reports(mesh, stack, omega), *kept.reports, *via_mesh.reported,
               *_segment_reports(via_mesh, omega)}
    if fill.means:
        reports.add(f"{len(fill.means)} integrals of a wall with a wall, a cell or an edge")
    return mom.MatrixResult(matrix=matrix, near_pairs=near_pairs, far_pairs=far_pairs,
                            max_cell_d=kept.max_cell_d, reported=tuple(sorted(reports)),
                            settings=given, engine="python")
