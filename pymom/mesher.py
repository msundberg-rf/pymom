"""Rectangle mesher: a conforming mesh from metal outlines, a cell length and a step number
(ladder rung 6).

WP-09b-1 (spec/algorithms/meshing.md; D141, D142). Metal outlines with sides parallel to x and y
go in, per level; a conforming `pymom.mom.Mesh` comes out (`mesh_outlines`, AD-123b). The current
density grows like 1/sqrt(d) at a metal edge, so the cells next to the metal edges set the
error of S. Two remedies are used together: a step k = 0, 1, 2, ... narrows these cells
(meshing.md Sec. 4), and the metal edges are moved outwards by the amount that the cells there
lose (`edge_shift`, AD-123c; Sec. 5).

How a level is meshed (meshing.md Sec. 3 to 5):

1. everything on the integer grid of D114 (`pymom.mom._on_grid`), the union of the polygons on
   the raster of all their coordinates (`_Level`);
2. lines from every corner of the metal along both axes to the border (`_draw_lines`); the
   blocks between them (`_find_blocks`); the runs, the unit that is moved (`_find_runs`); the
   chords, blocks joined through opposite sides that share one division (`_find_chords`);
3. the fractions of each chord (`_fractions`), the shift of its metal edges (`_request`), the
   moves of the runs (`_move_runs`), the refusals (`_check_moves`);
4. the lines of each chord at round(low + f width) of the moved block (`_lines`), the cells;
5. the reports on fixed pieces that are cut, on small gaps and on large edge cells
   (`_fixed_reports`, `_gap_reports`, `_height_reports`).

Axes: "x" is axis 0, "y" axis 1. A line of axis a has its normal along a, so a line of axis 0 lies
at x = constant. Arrays per axis have the shape (lines, segments): entry [i, j] of axis 0 is the
piece of x = xs[i] between ys[j] and ys[j + 1], of axis 1 the piece of y = ys[i] between xs[j] and
xs[j + 1]. Coordinates are Python integers and the fractions are `fractions.Fraction`: every
position is exact until its one rounding, so a mirrored outline gives the mirrored mesh.

Conventions (spec/conventions.md): SI units. Input checks: `pymom._checks` (Q148), at the public
entry points only.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from pymom import _checks, mom

EDGE_CUT = 0.2
"""Default rho: from step 2 on, further lines at a rho, a rho^2, ..., a rho^(step - 1) from each
metal edge, a the length of the equal cells of the chord (meshing.md Sec. 4). Overridden by the
argument `edge_cut` of `mesh_outlines`.

Implements: AD-123b
Decision: D141
"""
GAP_CELLS = 3
"""A gap between two facing metal edges of one level is reported when it is smaller than GAP_CELLS
edge cells, the larger of the two (meshing.md Sec. 6): the shift assumes a lone edge.

Implements: AD-123b
Decision: D141
"""
HEIGHT_CELL = 0.6
"""An edge cell longer than HEIGHT_CELL times the distance to another level, or times the height
given by the user, is reported (meshing.md Sec. 5 item 3, Sec. 6): there the shift is too large.

Implements: AD-123b
Decision: D141
"""
CELL_STEPS = 10
"""The shortest cell, and the smallest h, in grid steps (meshing.md Sec. 6): below it rounding would
change the fractions, so it is refused.

Implements: AD-123b
Decision: D141
"""

_AXES = ("x", "y")
"""The names of axis 0 and axis 1. Serves `mesh_outlines` and `pymom.circuit.mesh_circuit`."""


# =========================================================================== shift of an edge


def _f(d):
    """F(d) = 3/4 d^2 - 1/2 d^2 ln|d|, F(0) = 0 (meshing.md Sec. 5 item 1), on an array of
    differences d. Serves `edge_shift`."""
    zero = d == 0.0
    return np.where(zero, 0.0, 0.75 * d**2 - 0.5 * d**2 * np.log(np.abs(np.where(zero, 1.0, d))))


def edge_shift(fractions):
    """The outward shift s / w, on each side, that makes a divided strip act like the exact strip.

    Implements: AD-123c

    fractions : the division of the strip as fractions of its width w, 0 = x_0 < x_1 < ... <
                x_n = 1 (at least two finite real numbers)

    meshing.md Sec. 5 items 1, 2, for a strip of width 1, static, kernel -ln|x|, a constant charge
    per cell tested by the same functions: A q = l with l_m = x_m - x_(m-1) and A_mn =
    F(x_m - x_(n-1)) + F(x_(m-1) - x_n) - F(x_m - x_n) - F(x_(m-1) - x_(n-1)); V = 1 / sum q_n l_n;
    the divided strip acts like an exact one of width beta w, beta = 4 e^(-V) < 1; returned is
    s / w = (1 / beta - 1) / 2, a float. Both sides of the strip are metal edges; for a chord
    with one metal edge the caller passes the chord with its mirror image (item 4).

    Raises ValueError for fractions that are not as above, and for a result that is not finite.
    """
    try:
        given = tuple(fractions)
    except TypeError:
        raise ValueError(f"fractions must be a sequence of real numbers, got "
                         f"{fractions!r}") from None
    x = [_checks.real(f"fractions[{k}]", v) for k, v in enumerate(given)]
    if len(x) < 2 or x[0] != 0.0 or x[-1] != 1.0:
        raise ValueError(f"fractions must run from 0 to 1, got {fractions!r}")
    if not all(a < b for a, b in zip(x, x[1:])):
        raise ValueError(f"fractions must increase, got {fractions!r}")
    x = np.array(x)
    low, high = x[:-1], x[1:]
    l = high - low
    a = (_f(np.subtract.outer(high, low)) + _f(np.subtract.outer(low, high))
         - _f(np.subtract.outer(high, high)) - _f(np.subtract.outer(low, low)))
    try:
        q = np.linalg.solve(a, l)
    except np.linalg.LinAlgError:
        raise ValueError(f"the static system of the fractions {fractions!r} is singular") from None
    with np.errstate(all="ignore"):
        beta = 4.0 * np.exp(-1.0 / np.dot(q, l))
        shift = float((1.0 / beta - 1.0) / 2.0)
    _checks.finite_value(f"the shift of the fractions {fractions!r} is not finite", shift)
    return shift


# =========================================================================== input


@dataclass(frozen=True)
class OutlineMesh:
    """Result of `mesh_outlines`: the mesh of metal outlines and what was done to them.

    Implements: AD-123b
    Decision: D50, D141

    mesh     : the `pymom.mom.Mesh`. Its cells are in the order: level (ascending z), block (the
               low x, then the low y of the drawn block), then x, then y of the cell
    shifts   : tuple of (axis, coordinate, z, move), one per moved line: axis "x" or "y" the normal
               of the line, its drawn coordinate, its level and the signed move along the axis,
               m. In the order level, axis, coordinate, position along the line. Two separate
               lines at one coordinate of a level give two entries
    reported : tuple of str, what the mesher did not refuse but the user should know: a gap below
               `GAP_CELLS` edge cells ("small gap"), an edge cell above `HEIGHT_CELL` of a level
               distance or of the given height ("edge cell"), a line that stays because its pieces
               ask for opposite moves ("opposite moves") or because it carries a fixed piece,
               or a fixed piece that is cut ("fixed piece"). Each names the axis, the drawn
               coordinates, z and the numbers compared
    settings : the settings edge_cut, shift, height, grid that differ from the defaults (D50)
    """

    mesh: mom.Mesh
    shifts: tuple
    reported: tuple
    settings: dict


def _decimal(v):
    """The decimal number that the float v prints as, exact (0.2 is 1/5). Serves `mesh_outlines`:
    rho, and the comparisons of Sec. 6 with distances given in metres."""
    return Fraction(repr(v))


def _sequence(name, value):
    """`value` as a tuple; ValueError naming `name` if it is not iterable. Serves
    `mesh_outlines` and `pymom.circuit.mesh_circuit`."""
    try:
        return tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be a sequence, got {value!r}") from None


def _polygon(name, points, grid):
    """The corners of a polygon as grid integers [(kx, ky), ...], checked (WP-09b-1 Sec. 4a):
    at least four points, finite, on the grid every side parallel to an axis and none of
    length 0, no side crossing another, and a winding number of 0 and one of +1, -1 only (a crossing
    along a shared stretch encloses a region twice or in both senses; meshing.md Sec. 2). A
    polygon may touch itself. Serves `mesh_outlines` and `pymom.circuit.mesh_circuit`."""
    given = _sequence(name, points)
    if len(given) < 4:
        raise ValueError(f"{name} must have at least 4 points, got {len(given)}")
    corners = []
    for n, point in enumerate(given):
        pair = _sequence(f"{name}[{n}]", point)
        if len(pair) != 2:
            raise ValueError(f"{name}[{n}] must be a point (x, y), got {point!r}")
        corners.append(tuple(
            mom._on_grid(f"{name}[{n}][{a}]", _checks.real(f"{name}[{n}][{a}]", v), grid)[0]
            for a, v in enumerate(pair)))
    for n, p in enumerate(corners):
        q = corners[(n + 1) % len(corners)]
        side = f"{name}: the side from {given[n]!r} to {given[(n + 1) % len(corners)]!r}"
        if p == q:
            raise ValueError(f"{side} has length 0 on the grid (the first point is not repeated "
                             f"at the end)")
        if p[0] != q[0] and p[1] != q[1]:
            raise ValueError(f"{side} is not parallel to x or y on the grid")
    # sides, straight continuations joined, so that a crossing at a point drawn in the middle of
    # a side is found as well
    turns = [p for n, p in enumerate(corners)
             if not _straight(corners[n - 1], p, corners[(n + 1) % len(corners)])]
    upright, level = [], []
    for n, p in enumerate(turns):
        q = turns[(n + 1) % len(turns)]
        if p[0] == q[0]:
            upright.append((p[0], min(p[1], q[1]), max(p[1], q[1])))
        else:
            level.append((p[1], min(p[0], q[0]), max(p[0], q[0])))
    for x, y0, y1 in upright:
        for y, x0, x1 in level:
            if x0 < x < x1 and y0 < y < y1:
                raise ValueError(f"{name}: two sides cross at ({x / grid!r}, {y / grid!r}) m")
    winding = _winding(corners, *(sorted({p[a] for p in corners}) for a in (0, 1)))
    if winding.max(initial=0) - winding.min(initial=0) > 1:  # 0 is always one of the values
        raise ValueError(f"{name} crosses itself along a stretch: it encloses a region twice or in "
                         f"both senses")
    return corners


def _winding(polygon, xs, ys):
    """The winding number of a polygon around every cell of the raster xs, ys (ascending grid
    integers that contain its corners): each side along y counts for all cells to its left, +1
    upwards, -1 downwards. Serves `mesh_outlines` and `pymom.circuit.mesh_circuit`."""
    winding = np.zeros((len(xs) - 1, len(ys) - 1), dtype=int)
    for n, p in enumerate(polygon):
        q = polygon[(n + 1) % len(polygon)]
        if p[0] == q[0]:
            j0, j1 = sorted((ys.index(p[1]), ys.index(q[1])))
            winding[:xs.index(p[0]), j0:j1] += 1 if q[1] > p[1] else -1
    return winding


def _straight(p, q, r):
    """True if the way from p over q to r goes straight on (no turn, no way back). Serves
    `mesh_outlines` and `pymom.circuit.mesh_circuit` through `_polygon`; p to q and q to r are
    parallel to an axis."""
    a = (q[0] - p[0], q[1] - p[1])
    b = (r[0] - q[0], r[1] - q[1])
    return a[0] * b[1] == a[1] * b[0] and a[0] * b[0] + a[1] * b[1] > 0


def _fixed_piece(name, piece, grid):
    """A fixed piece (axis, coordinate, low, high, z) checked: returned as (axis number, the three
    grid integers, z). Serves `mesh_outlines`."""
    items = _sequence(name, piece)
    if len(items) != 5:
        raise ValueError(f"{name} must be (axis, coordinate, low, high, z), got {piece!r}")
    if not (isinstance(items[0], str) and items[0] in _AXES):
        raise ValueError(f"{name}[0] must be the axis \"x\" or \"y\", got {items[0]!r}")
    at, low, high = (mom._on_grid(f"{name}[{n}]", _checks.real(f"{name}[{n}]", items[n]), grid)[0]
                     for n in (1, 2, 3))
    if not low < high:
        raise ValueError(f"{name}: low must be below high on the grid, got {piece!r}")
    return _AXES.index(items[0]), at, low, high, _checks.real(f"{name}[4]", items[4])


# =========================================================================== one level


class _Level:
    """The metal of one level on the raster of all coordinates of its polygons and fixed pieces
    (grid integers). Serves `mesh_outlines` and `pymom.circuit.mesh_circuit`.

    z        : the level, m
    at       : (xs, ys), the raster coordinates of each axis, ascending
    metal    : bool (cells along x, cells along y), the union of the polygons, each by the even-odd
               rule
    border, inside : per axis, (lines, segments): metal on one side of the segment, on both
    cut      : per axis: the segments inside the metal on a line (`_draw_lines`)
    fixed    : per axis: the segments of a fixed piece
    """

    def __init__(self, z, polygons, pieces):
        self.z = z
        xs = {p[0] for polygon in polygons for p in polygon}
        ys = {p[1] for polygon in polygons for p in polygon}
        for axis, at, low, high in pieces:
            (xs, ys)[axis].add(at)
            (xs, ys)[1 - axis].update((low, high))
        self.at = (sorted(xs), sorted(ys))
        self.index = tuple({v: n for n, v in enumerate(at)} for at in self.at)
        shape = (len(self.at[0]) - 1, len(self.at[1]) - 1)
        self.metal = np.zeros(shape, dtype=bool)
        for polygon in polygons:
            self.metal |= _winding(polygon, *self.at) % 2 == 1  # the even-odd rule
        self.border, self.inside, self.cut, self.fixed = [], [], [], []
        for metal in (self.metal, self.metal.T):
            none = np.zeros((1, metal.shape[1]), dtype=bool)
            below, above = np.vstack((none, metal)), np.vstack((metal, none))
            self.border.append(below ^ above)
            self.inside.append(below & above)
            self.cut.append(np.zeros(below.shape, dtype=bool))
            self.fixed.append(np.zeros(below.shape, dtype=bool))


def _set_fixed(level, pieces, names, grid):
    """Mark the fixed pieces of a level (meshing.md Sec. 2): on the border as they are, inside the
    metal as a line of its own. Refused: a piece that is not all on the border or all inside the
    metal, and one inside the metal that does not run from border to border. Serves
    `mesh_outlines`."""
    for (axis, at, low, high), name in zip(pieces, names):
        i = level.index[axis][at]
        j0, j1 = level.index[1 - axis][low], level.index[1 - axis][high]
        where = (f"{name} ({_AXES[axis]} = {at / grid!r}, {low / grid!r} to {high / grid!r} m, "
                 f"z = {level.z!r} m)")
        border, inside = level.border[axis][i], level.inside[axis][i]
        if inside[j0:j1].all():
            if (j0 > 0 and inside[j0 - 1]) or (j1 < len(inside) and inside[j1]):
                raise ValueError(f"{where} ends inside the metal: a fixed piece inside the metal "
                                 f"must run from border to border")
            level.cut[axis][i, j0:j1] = True
        elif not border[j0:j1].all():
            raise ValueError(f"{where} is neither a piece of the metal border nor a line inside "
                             f"the metal from border to border")
        level.fixed[axis][i, j0:j1] = True


def _is_corner(level, i, j):
    """True if the metal border turns at raster point (i, j), or if two pieces of metal touch
    there only (meshing.md Sec. 3 item 1). Serves `mesh_outlines` through `_draw_lines`."""
    def metal(a, b):
        return (0 <= a < level.metal.shape[0] and 0 <= b < level.metal.shape[1]
                and bool(level.metal[a, b]))

    around = (metal(i - 1, j - 1), metal(i, j - 1), metal(i, j), metal(i - 1, j))
    count = sum(around)
    return count % 2 == 1 or (count == 2 and around[0] == around[2])


def _draw_lines(level):
    """The lines: from every corner along both axes, both ways, through the metal until the border
    is reached (meshing.md Sec. 3 item 2). Serves `mesh_outlines`."""
    for i in range(len(level.at[0])):
        for j in range(len(level.at[1])):
            if not _is_corner(level, i, j):
                continue
            for axis, (line, start) in enumerate(((i, j), (j, i))):
                inside, cut = level.inside[axis][line], level.cut[axis][line]
                n = start
                while n < len(inside) and inside[n]:
                    cut[n] = True
                    n += 1
                n = start - 1
                while n >= 0 and inside[n]:
                    cut[n] = True
                    n -= 1


def _find_blocks(level):
    """The blocks, the rectangles between the lines (meshing.md Sec. 3 item 2), as raster indices
    ((i0, i1), (j0, j1)), ordered by the low x, then the low y. No line ends inside the metal,
    so from its low corner a block reaches to the first line in each direction. Serves
    `mesh_outlines`."""
    side = [level.border[axis] | level.cut[axis] for axis in (0, 1)]
    taken = np.zeros(level.metal.shape, dtype=bool)
    blocks = []
    for i0, j0 in np.argwhere(level.metal).tolist():
        if taken[i0, j0]:
            continue
        i1, j1 = i0 + 1, j0 + 1
        while not side[0][i1, j0]:
            i1 += 1
        while not side[1][j1, i0]:
            j1 += 1
        taken[i0:i1, j0:j1] = True
        blocks.append(((i0, i1), (j0, j1)))
    return blocks


def _check_fixed_sides(level, blocks, grid):
    """Refuse a block side on the metal border that is fixed in part only (meshing.md Sec. 2).
    Serves `mesh_outlines`."""
    for block in blocks:
        for axis in (0, 1):
            j0, j1 = block[1 - axis]
            for i in block[axis]:
                fixed = level.fixed[axis][i, j0:j1]
                if level.border[axis][i, j0] and fixed.any() and not fixed.all():
                    raise ValueError(
                        f"the side {_place(level, axis, i, j0, j1, grid)} of a block is fixed in "
                        f"part only: a fixed piece on the border must take whole block sides")


@dataclass
class _Run:
    """A line, the unit that is moved: a connected straight run of lines through the metal and of
    border pieces (meshing.md Sec. 3 item 3): line i of the axis, segments j0 to j1. `asked` holds
    the moves that its metal edges ask for as (direction, amount), direction -1 or +1 along the axis
    (outwards), amount >= 0; `move` the signed one it makes (grid steps). Serves
    `mesh_outlines`."""

    axis: int
    i: int
    j0: int
    j1: int
    asked: list
    move: int = 0


def _find_runs(level):
    """The runs of a level, ordered by axis, coordinate, position, and per axis the index of the
    run of every segment (-1: none). Neighbouring segments share a point, so they are connected.
    Serves `mesh_outlines`."""
    runs, run_of = [], []
    for axis in (0, 1):
        side = level.border[axis] | level.cut[axis]
        of = np.full(side.shape, -1, dtype=int)
        for i, row in enumerate(side):
            for j, here in enumerate(row):
                if not here:
                    continue
                if j == 0 or not row[j - 1]:
                    runs.append(_Run(axis, i, j, j, []))
                runs[-1].j1 = j + 1
                of[i, j] = len(runs) - 1
        run_of.append(of)
    return runs, run_of


@dataclass
class _Chord:
    """A chord: a largest set of blocks joined through the sides parallel to its axis, together a
    rectangle: lines i0 to i1 of the axis, segments j0 to j1 (meshing.md Sec. 3 item 4).

    runs     : the runs that carry its low and its high side
    edges    : (low, high): the side is a metal edge (item 5)
    division : the fractions of its lines, 0 to 1 (`_fractions`)
    lines    : the positions of its lines after the moves, grid integers (`_lines`)

    Serves `mesh_outlines`.
    """

    axis: int
    i0: int
    i1: int
    j0: int
    j1: int
    runs: tuple = ()
    edges: tuple = ()
    division: tuple = ()
    lines: tuple = ()


def _find_chords(level, blocks, run_of):
    """The chords of both axes, and per axis the chord of each block. A side is a metal edge if
    any part of it is border that is not fixed (meshing.md Sec. 3 item 5). Serves
    `mesh_outlines`."""
    chords, chord_of = [], []
    for axis in (0, 1):
        of = [None] * len(blocks)
        order = sorted(range(len(blocks)), key=lambda b: (blocks[b][axis], blocks[b][1 - axis]))
        for b in order:
            (i0, i1), (j0, j1) = blocks[b][axis], blocks[b][1 - axis]
            last = chords[-1] if chords else None
            if last and (last.axis, last.i0, last.i1, last.j1) == (axis, i0, i1, j0):
                last.j1 = j1
            else:
                chords.append(_Chord(axis, i0, i1, j0, j1))
            of[b] = chords[-1]
        chord_of.append(of)
    for c in chords:
        free = level.border[c.axis] & ~level.fixed[c.axis]
        c.edges = tuple(bool(free[i, c.j0:c.j1].any()) for i in (c.i0, c.i1))
        c.runs = tuple(int(run_of[c.axis][i, c.j0]) for i in (c.i0, c.i1))
    return chords, chord_of


# =========================================================================== division, moves


def _fractions(width, edges, h, step, rho, extent):
    """The division of a chord of `width` grid steps as fractions 0 ... 1 (meshing.md Sec. 4).

    n = max(1, ceil(width / h)) equal cells, from step 1 on at least 2 between two metal edges;
    from step 2 on, at each side that is a metal edge, further lines at a rho, ..., a rho^(step - 1)
    from it, a = width / n. `extent` (grid steps) is the larger extent of the metal: no moved
    chord is wider than twice that, so a division with a shorter cell than CELL_STEPS even then
    is refused at once (else a large step would never end). Serves `mesh_outlines`.
    """
    n = max(1, -(-width // h))
    if step >= 1 and all(edges):
        n = max(2, n)
    lines = {Fraction(i, n) for i in range(n + 1)}
    if step >= 2 and any(edges):
        smallest = min(float(rho)**(step - 1), float(rho)**(step - 2) * (1.0 - float(rho))) / n
        if 2 * extent * smallest < CELL_STEPS:
            raise ValueError(f"step {step} is too fine: the cells at the metal edges would be "
                             f"shorter than {CELL_STEPS} grid steps")
        cuts = [rho**j / n for j in range(1, step)]
        if edges[0]:
            lines.update(cuts)
        if edges[1]:
            lines.update(1 - c for c in cuts)
    return tuple(sorted(lines))


def _request(width, division, edges):
    """The outward move, in grid steps, that a chord asks for its metal edges (meshing.md Sec. 5
    items 4, 6): with two metal edges the shift of its own fractions; with one, the chord and its
    mirror image at the other side as one strip of twice the width, the metal edge at 0. Serves
    `mesh_outlines`."""
    if all(edges):
        return round(width * edge_shift([float(f) for f in division]))
    if edges[1]:
        division = tuple(1 - f for f in reversed(division))
    half = [f / 2 for f in division]
    strip = half + [1 - f for f in reversed(half[:-1])]
    return round(2 * width * edge_shift([float(f) for f in strip]))


def _place(level, axis, i, j0, j1, grid):
    """Words for the piece of a line: axis, drawn coordinate, range, z (m). Serves
    `mesh_outlines`."""
    along = level.at[1 - axis]
    return (f"{_AXES[axis]} = {level.at[axis][i] / grid!r} m ({_AXES[1 - axis]} = "
            f"{along[j0] / grid!r} to {along[j1] / grid!r} m, z = {level.z!r} m)")


def _move_runs(level, chords, runs, grid):
    """The move of every run (meshing.md Sec. 5 item 6), away from the metal, and the reports on
    the runs that stay: because of a fixed piece, or of moves in opposite directions (the
    directions of the edges: an amount can round to 0). Serves `mesh_outlines`."""
    for c in chords:
        if not any(c.edges):
            continue
        at = level.at[c.axis]
        amount = _request(at[c.i1] - at[c.i0], c.division, c.edges)
        for run, edge, outwards in zip(c.runs, c.edges, (-1, 1)):
            if edge:
                runs[run].asked.append((outwards, amount))
    reported = []
    for run in runs:
        if not run.asked:
            continue
        place = _place(level, run.axis, run.i, run.j0, run.j1, grid)
        moves = " and ".join(f"{d * m / grid!r} m" for d, m in sorted(set(run.asked)))
        if level.fixed[run.axis][run.i, run.j0:run.j1].any():
            reported.append(f"fixed piece: the line {place} is not moved, a metal edge on it asks "
                            f"for a move by {moves}")
        elif len({direction for direction, _ in run.asked}) > 1:
            reported.append(f"opposite moves: the line {place} is not moved, metal edges on it "
                            f"ask for moves by {moves}")
        elif len(set(run.asked)) > 1:
            raise RuntimeError(f"internal error: the metal edges of the line {place} ask for "
                               f"different moves in one direction: {moves}")
        else:
            run.move = run.asked[0][0] * run.asked[0][1]
    return reported


def _check_moves(level, blocks, runs, run_of, grid):
    """Refuse moves that change how the metal is connected (meshing.md Sec. 6): a block turned
    over, and two blocks apart as drawn that meet (also at a corner only) or overlap once moved.
    Blocks that touch as drawn share the lines they touch on, so they go on touching in the
    same way. Serves `mesh_outlines`."""
    hint = "a larger step or no shift (shift=False) may mesh it"

    def edge(block, axis, end):
        i = block[axis][end]
        run = runs[run_of[axis][i, block[1 - axis][0]]]
        return level.at[axis][i], level.at[axis][i] + run.move

    # (blocks, axis, end), as drawn and moved
    sides = np.array([[[edge(block, axis, end) for end in (0, 1)] for axis in (0, 1)]
                      for block in blocks], dtype=np.int64)
    drawn, moved = sides[..., 0], sides[..., 1]

    def words(b, axis, end):
        return (f"{_AXES[axis]} = {int(drawn[b, axis, end]) / grid!r} m (moved by "
                f"{int(moved[b, axis, end] - drawn[b, axis, end]) / grid!r} m)")

    for b, axis in np.argwhere(moved[:, :, 0] >= moved[:, :, 1]).tolist():
        raise ValueError(f"the shift of the metal edges turned over the block between "
                         f"{words(b, axis, 0)} and {words(b, axis, 1)}, z = {level.z!r} m: {hint}")

    def touch(box, b):
        return ((box[b + 1:, :, 0] <= box[b, :, 1])
                & (box[b, :, 0] <= box[b + 1:, :, 1])).all(axis=1)

    for b in range(len(blocks) - 1):
        for k in np.flatnonzero(touch(moved, b) & ~touch(drawn, b)).tolist():
            other = b + 1 + k
            pairs = []
            for axis in (0, 1):
                for low, high in ((b, other), (other, b)):
                    if drawn[low, axis, 1] < drawn[high, axis, 0]:
                        pairs.append(f"{words(low, axis, 1)} and {words(high, axis, 0)}")
            raise ValueError(f"the shift of the metal edges makes edges meet that are apart: "
                             f"{'; '.join(pairs)}, z = {level.z!r} m: {hint}")


def _lines(level, c, runs, step, grid):
    """The lines of a chord, each at round(low + f width), low and width of the moved chord, ties to
    even (meshing.md Sec. 4: an absolute coordinate); a cell shorter than CELL_STEPS is refused
    (Sec. 6). Serves `mesh_outlines`."""
    low, high = (level.at[c.axis][i] + runs[r].move for i, r in zip((c.i0, c.i1), c.runs))
    lines = tuple(round(low + f * (high - low)) for f in c.division)
    shortest = min(b - a for a, b in zip(lines, lines[1:]))
    if shortest < CELL_STEPS:
        raise ValueError(f"step {step} is too fine: between {_AXES[c.axis]} = {low / grid!r} and "
                         f"{high / grid!r} m, z = {level.z!r} m, a cell is {shortest} grid steps "
                         f"long, shorter than {CELL_STEPS}")
    return lines


# =========================================================================== reports


def _edge_cells(level, chords):
    """The edge cell of every chord side, in grid steps (exact): per axis a dictionary (line,
    segment, end) -> length of the cell of the division of the drawn chord next to that side, end
    0 for the low side of the chord, 1 for the high one. Serves `mesh_outlines`."""
    cells = ({}, {})
    for c in chords:
        width = level.at[c.axis][c.i1] - level.at[c.axis][c.i0]
        for j in range(c.j0, c.j1):
            cells[c.axis][c.i0, j, 0] = width * c.division[1]
            cells[c.axis][c.i1, j, 1] = width * (1 - c.division[-2])
    return cells


def _fixed_reports(level, chords, h, grid):
    """The report on fixed pieces of the border that are cut (meshing.md Sec. 2, Sec. 6): their
    chord side goes on as free border, so it is a metal edge, and the chord has more cells than
    the n = ceil(width / h) equal ones of the uncut side. Once per connected fixed piece. Serves
    `mesh_outlines`."""
    reported = []
    for c in chords:
        at = level.at[c.axis]
        cells, equal = len(c.division) - 1, -(-(at[c.i1] - at[c.i0]) // h)
        for i, edge in zip((c.i0, c.i1), c.edges):
            if not edge or cells <= equal:
                continue
            held = level.fixed[c.axis][i] & level.border[c.axis][i]
            j = c.j0
            while j < c.j1:
                start = j
                while j < c.j1 and held[j]:
                    j += 1
                if j > start:
                    name = _AXES[c.axis]
                    reported.append(
                        f"fixed piece: {_place(level, c.axis, i, start, j, grid)} is cut with the "
                        f"free border on its line: {cells} cells between {name} = "
                        f"{at[c.i0] / grid!r} and {at[c.i1] / grid!r} m instead of {equal}")
                j += 1
    return reported


def _gap_reports(level, runs, run_of, cells, grid):
    """The report on gaps (meshing.md Sec. 6): two sides on the metal border that face each other
    with nothing between and overlap along the edge, drawn distance below GAP_CELLS edge cells
    (the larger of the two). Once per pair of lines, with the largest edge cell and the range along
    the edge in which they face each other. Serves `mesh_outlines`."""
    found = {}
    for axis in (0, 1):
        metal = level.metal if axis == 0 else level.metal.T
        for j in range(metal.shape[1]):
            rows = np.flatnonzero(metal[:, j]).tolist()
            for below, above in zip(rows, rows[1:]):
                if above == below + 1:
                    continue
                pair = (int(run_of[axis][below + 1, j]), int(run_of[axis][above, j]))
                cell = max(cells[axis][below + 1, j, 1], cells[axis][above, j, 0])
                largest, j0, _ = found.get(pair, (0, j, j))
                found[pair] = (max(cell, largest), j0, j + 1)
    reported = []
    for (a, b), (cell, j0, j1) in sorted(found.items()):
        at, along = level.at[runs[a].axis], level.at[1 - runs[a].axis]
        gap = at[runs[b].i] - at[runs[a].i]
        if gap < GAP_CELLS * cell:
            name = _AXES[runs[a].axis]
            reported.append(
                f"small gap: between the metal edges {name} = {at[runs[a].i] / grid!r} m and "
                f"{name} = {at[runs[b].i] / grid!r} m, z = {level.z!r} m, from "
                f"{along[j0] / grid!r} to {along[j1] / grid!r} m along the edge: {gap / grid!r} m, "
                f"below {GAP_CELLS} edge cells of {float(cell / grid)!r} m")
    return reported


def _height_reports(level, chords, runs, zs, height, grid):
    """The report on large edge cells (meshing.md Sec. 5 item 3, Sec. 6): per line the largest cell
    at a metal edge, against HEIGHT_CELL times the distance to the nearest other level and times
    the given height. Serves `mesh_outlines`."""
    limits = []
    others = [abs(_decimal(z) - _decimal(level.z)) for z in zs if z != level.z]
    if others:
        limits.append((min(others), "distance to the nearest other level"))
    if height is not None:
        limits.append((_decimal(height), "given height"))
    largest = {}
    for c in chords:
        width = level.at[c.axis][c.i1] - level.at[c.axis][c.i0]
        for run, edge, share in zip(c.runs, c.edges, (c.division[1], 1 - c.division[-2])):
            if edge:
                largest[run] = max(width * share, largest.get(run, 0))
    reported = []
    for n, cell in sorted(largest.items()):
        run = runs[n]
        for distance, words in limits:
            if cell / grid > _decimal(HEIGHT_CELL) * distance:
                reported.append(
                    f"edge cell: at the metal edge "
                    f"{_place(level, run.axis, run.i, run.j0, run.j1, grid)} it is "
                    f"{float(cell / grid)!r} m long, above {HEIGHT_CELL} times the {words}, "
                    f"{float(distance)!r} m")
    return reported


# =========================================================================== entry


def mesh_outlines(metal, h, step, *, edge_cut=EDGE_CUT, shift=True, fixed=(), height=None,
                  grid=mom.GRID):
    """The rectangle mesh of metal outlines, refined at the metal edges in steps.

    Implements: AD-123b
    Decision: D114, D141

    metal    : sequence of (points, z): points the corners (x, y) of a closed polygon in order, m,
               the last not repeated, sides parallel to x and y; z its level, m. The metal of a
               level is the union of its polygons (inside of a polygon: even-odd rule); a polygon
               may touch itself, also along a stretch (a ring drawn as one line), but not cross
               itself. z that differ, by rounding too, are different levels
    h        : the largest cell length wanted, m (the edge cells are shorter from step 2 on; the
               shift can make a cell slightly longer)
    step     : integer >= 0: 0 the coarsest; 1 at least two cells between two metal edges; from 2 on
               the cells at the metal edges are cut step - 1 times
    edge_cut : rho, 0 < rho < 1: the cuts lie at a rho, a rho^2, ... from the metal edge
    shift    : move the metal edges outwards by the static shift (`edge_shift`)
    fixed    : sequence of (axis, coordinate, low, high, z), axis "x" or "y" the normal: pieces
               that are neither cut nor moved. On the metal border (a line end at a port): whole
               block sides; inside the metal, from border to border (a reference plane): a line
               of its own. Exception: where the same side of the metal goes on as free border on
               the line of a fixed piece of the border, the piece is cut with it, reported (it
               cannot happen at a feed with no other metal beside it up to its reference plane)
    height   : None, or the distance in m to the nearest ground plane or cover, which the outlines
               do not tell; used for the report on large edge cells only
    grid     : the grid of the mesh in steps per metre (`pymom.mom.GRID`, D114)

    Returns an `OutlineMesh`: the mesh, the moved lines, the reports, the settings.

    **The step alone does not make S converge**: it changes the cells at the metal edges only and
    the error of all others stays. Halve h with each step (meshing.md Sec. 7).

    **Limit of the shift** (meshing.md Sec. 5 item 3): it is the static one of a lone edge, right
    as long as the edge cell is at most 0.6 times the height over a ground plane, under a cover or
    the distance to another level, and at most half the gap to other metal. Beyond, the shift is
    too large: C' of a strip over ground with 1 or 2 cells across comes out 0.2 % too large at
    w / height = 1, 1.2 % at 2.5, 3.2 % at 5, 5.7 % at 10; from step 2 on below 0.4 %. Such cases
    are reported, not refused; the height over ground only if `height` is given.

    Raises ValueError for inputs that are not as above: a polygon of fewer than 4 points, with a
    side that is oblique or of length 0 on the grid, or that crosses itself; no metal on a level;
    h below `CELL_STEPS` grid steps; a fixed piece with low >= high, not on the metal, on part of
    a block side, or inside the metal but not from border to border. Raises ValueError as well
    when the shift makes edges meet that are apart, or turns over a block (a larger step or no
    shift may mesh it), and when a cell is shorter than `CELL_STEPS` grid steps (meshing.md
    Sec. 6).
    """
    grid = mom._check_grid(grid)
    h_steps = mom._on_grid("h", _checks.positive("h", h), grid)[0]
    if h_steps < CELL_STEPS:
        raise ValueError(f"h must be at least {CELL_STEPS} grid steps of {1 / grid!r} m, got {h!r}")
    step = _checks.integer("step", step, 0)
    edge_cut = _checks.positive("edge_cut", edge_cut)
    if not edge_cut < 1.0:
        raise ValueError(f"edge_cut must lie between 0 and 1, got {edge_cut!r}")
    if not isinstance(shift, (bool, np.bool_)):
        raise ValueError(f"shift must be True or False, got {shift!r}")
    if height is not None:
        height = _checks.positive("height", height)
    polygons = {}
    for n, item in enumerate(_sequence("metal", metal)):
        pair = _sequence(f"metal[{n}]", item)
        if len(pair) != 2:
            raise ValueError(f"metal[{n}] must be (points, z), got {item!r}")
        z = _checks.real(f"metal[{n}][1]", pair[1])
        polygons.setdefault(z, []).append(_polygon(f"metal[{n}][0]", pair[0], grid))
    if not polygons:
        raise ValueError("metal is empty: no polygon given")
    pieces = {z: ([], []) for z in polygons}
    for n, item in enumerate(_sequence("fixed", fixed)):
        axis, at, low, high, z = _fixed_piece(f"fixed[{n}]", item, grid)
        if z not in pieces:
            raise ValueError(f"fixed[{n}] is not on the metal: there is none on z = {z!r} m")
        pieces[z][0].append((axis, at, low, high))
        pieces[z][1].append(f"fixed[{n}]")

    cells, shifts, reported = [], [], []
    for z in sorted(polygons):
        level = _Level(z, polygons[z], pieces[z][0])
        if not level.metal.any():
            raise ValueError(f"metal is empty on the level z = {z!r} m")
        _set_fixed(level, *pieces[z], grid)
        _draw_lines(level)
        blocks = _find_blocks(level)
        _check_fixed_sides(level, blocks, grid)
        runs, run_of = _find_runs(level)
        chords, chord_of = _find_chords(level, blocks, run_of)
        extent = max(at[-1] - at[0] for at in level.at)
        for c in chords:
            width = level.at[c.axis][c.i1] - level.at[c.axis][c.i0]
            c.division = _fractions(width, c.edges, h_steps, step, _decimal(edge_cut), extent)
        if shift:
            reported.extend(_move_runs(level, chords, runs, grid))
            _check_moves(level, blocks, runs, run_of, grid)
        for c in chords:
            c.lines = _lines(level, c, runs, step, grid)
        shifts.extend((_AXES[r.axis], level.at[r.axis][r.i] / grid, z, r.move / grid)
                      for r in runs if r.move != 0)
        edge_cells = _edge_cells(level, chords)
        reported.extend(_fixed_reports(level, chords, h_steps, grid))
        reported.extend(_gap_reports(level, runs, run_of, edge_cells, grid))
        reported.extend(_height_reports(level, chords, runs, polygons, height, grid))
        for along_x, along_y in zip(*chord_of):
            for x0, x1 in zip(along_x.lines, along_x.lines[1:]):
                for y0, y1 in zip(along_y.lines, along_y.lines[1:]):
                    cells.append((x0 / grid, y0 / grid, x1 / grid, y1 / grid, z))

    given = {"edge_cut": (edge_cut, EDGE_CUT), "shift": (bool(shift), True),
             "height": (height, None), "grid": (grid, mom.GRID)}
    settings = {name: value for name, (value, default) in given.items() if value != default}
    return OutlineMesh(mom.Mesh(cells, grid=grid), tuple(shifts), tuple(reported), settings)
