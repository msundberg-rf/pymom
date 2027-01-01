"""Mesh, ports and feed lines of a circuit from its metal outlines (ladder rung 6).

WP-09b-2 (spec/algorithms/meshing.md Sec. 8; Q398 to Q402). The metal of the circuit and one point
per port go in; the mesh, the `pymom.ports.FilamentPort` of every port and the
`pymom.deembed.FeedLine` that `calibrate` and `deembed` take come out (`mesh_circuit`, AK-005g).

A port at a drawn line end is given by a point on it (`LineEnd`). The drawn line end is the
reference plane; the feed line is added outside it, so it is not drawn. Per port:

1. the line end around the point, its width W and its direction (`_line_end`), and the check that
   no other port has the same one (`_line_ends`, shared with `pymom.refine`);
2. the number N of rows of the feed line and their length Delta (`_rows`);
3. no other metal in the closed rectangle of the feed line (`_check_free`).

A port without a feed line must lie on the drawn metal (`_check_on_metal`).

Then the outlines and the added rectangles are meshed as one (`pymom.mesher.mesh_outlines`), the
plane and the outer end of each feed line as fixed pieces, and the cell sides across each feed
line are read from the mesh (`_offsets`): the calibration standard gets the same ones (AK-005d).

Axes as in `pymom.mesher`: "x" is axis 0, "y" axis 1; the axis of a line end is that of its normal,
the axis along the feed line. All geometry is done in grid integers (D114); a length in metres is
such an integer divided by the grid once, at the end, so that equal line ends get equal kinds.

Conventions (spec/conventions.md): SI units. Input checks: `pymom._checks` (Q148), at the public
entry points only.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from pymom import _checks, deembed, mesher, mom, tl
from pymom.ports import FilamentPort


# =========================================================================== data types


@dataclass(frozen=True)
class LineEnd:
    """A port at a drawn line end of the metal: `mesh_circuit` adds its feed line.

    Implements: AK-005g
    Decision: D106, D107

    x, y   : a point on the line end, strictly between its corners, m
    z_p    : the level of the metal, m
    z_g    : the reference of the port, m, z_g < z_p (`pymom.ports.FilamentPort`)
    s, r_0 : the feed size and the probe radius, m, or None (`pymom.ports.FilamentPort`)
    length : the length L wanted for the feed line, m, or None (L by D106 and D107)
    width  : None, or the drawn width meant, m: compared in grid steps with the width of the line
             end that is found (Q402)

    Raises ValueError for x, y, z_p, z_g, s, r_0 as `FilamentPort`, and for length or width
    neither None nor a finite real number > 0. The values are stored as floats.
    """

    x: float
    y: float
    z_p: float
    z_g: float
    s: object = None
    r_0: object = None
    length: object = None
    width: object = None

    def __post_init__(self):
        checked = FilamentPort(self.x, self.y, self.z_p, self.z_g, self.s, self.r_0)
        for name in ("x", "y", "z_p", "z_g", "s", "r_0"):
            object.__setattr__(self, name, getattr(checked, name))
        for name in ("length", "width"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _checks.positive(name, value))


@dataclass(frozen=True)
class CircuitMesh:
    """Result of `mesh_circuit`: the mesh of a circuit with its ports and feed lines.

    Implements: AK-005g
    Decision: D50

    mesh     : the `pymom.mom.Mesh` of the metal and the added feed lines
    ports    : tuple of `pymom.ports.FilamentPort`, in the order given
    feeds    : tuple, per port its `pymom.deembed.FeedLine` (width: the drawn width W;
               length_cells: the N rows of the mesh; across: the cell sides of the mesh), or
               None for a port given as `FilamentPort`
    outline  : the `pymom.mesher.OutlineMesh`, with its moved lines and its reports
    settings : the settings that differ from the defaults: those of the outline (edge_cut, shift,
               height, grid) and k_l (D50)
    """

    mesh: mom.Mesh
    ports: tuple
    feeds: tuple
    outline: mesher.OutlineMesh
    settings: dict


@dataclass(frozen=True)
class _End:
    """A line end that was found, in grid steps. Serves `mesh_circuit`.

    axis      : the axis of its normal, along the feed line (0: x, 1: y)
    plane     : its coordinate on that axis, the reference plane
    sigma     : +1 if the metal lies on the side of larger coordinates, else -1
    low, high : its two corners on the other axis
    """

    axis: int
    plane: int
    sigma: int
    low: int
    high: int

    @property
    def direction(self):
        """The direction from the port into the circuit, as `pymom.deembed.FeedLine`."""
        return ("+" if self.sigma > 0 else "-") + mesher._AXES[self.axis]

    def box(self, first, second):
        """The rectangle (x0, y0, x1, y1) as wide as the line end between the coordinates `first`
        and `second` of its axis."""
        u0, u1 = sorted((first, second))
        return (u0, self.low, u1, self.high) if self.axis == 0 else (self.low, u0, self.high, u1)


# =========================================================================== the line end


def _point(name, port, grid):
    """The point of a port in grid steps. Serves `mesh_circuit`."""
    return tuple(mom._on_grid(f"{name}: the point {axis}", v, grid)[0]
                 for axis, v in zip(mesher._AXES, (port.x, port.y)))


def _around(level, point):
    """What lies around a point (grid steps) of a level (`pymom.mesher._Level`): per axis the
    raster cells just below and just above it (one cell twice if the point is on no raster line),
    and which of the four cells [x][y] are metal. Serves `mesh_circuit`."""
    near = [(bisect_left(at, v) - 1, bisect_right(at, v) - 1) for at, v in zip(level.at, point)]

    def is_metal(i, j):
        return (0 <= i < level.metal.shape[0] and 0 <= j < level.metal.shape[1]
                and bool(level.metal[i, j]))

    return near, [[is_metal(i, j) for j in near[1]] for i in near[0]]


def _line_end(name, port, level, grid):
    """The line end of the metal of `level` (`pymom.mesher._Level`) on which the point of the
    `LineEnd` lies (meshing.md Sec. 8 item 1): a straight piece of the metal border, the point
    strictly between its two corners, at both of which the metal turns away and nothing touches it.
    ValueError with what was found otherwise, or if the width given is not that of the piece
    (Q402). Serves `mesh_circuit`."""
    point = _point(name, port, grid)
    near, around = _around(level, point)
    count = sum(map(sum, around))
    if count in (0, 4):
        raise ValueError(f"{name} is not on the border of the metal: the point lies "
                         f"{'inside' if count else 'outside'} it")
    if around[0] == around[1]:
        axis, sigma = 1, 1 if around[0][1] else -1
    elif around[0][0] == around[0][1] and around[1][0] == around[1][1]:
        axis, sigma = 0, 1 if around[1][0] else -1
    else:
        raise ValueError(f"{name} is at a corner of the metal: the point must lie strictly "
                         f"between the two corners of a line end")
    i = level.index[axis][point[axis]]
    metal = level.metal if axis == 0 else level.metal.T
    inner, border = metal[i if sigma > 0 else i - 1], level.border[axis][i]
    j0 = j1 = near[1 - axis][0]
    while j0 > 0 and border[j0 - 1] and inner[j0 - 1]:
        j0 -= 1
    while j1 < len(border) - 1 and border[j1 + 1] and inner[j1 + 1]:
        j1 += 1
    low, high = level.at[1 - axis][j0], level.at[1 - axis][j1 + 1]
    for beyond, corner in ((j0 - 1, low), (j1 + 1, high)):
        if 0 <= beyond < len(border) and (border[beyond] or inner[beyond]):
            raise ValueError(
                f"{name} is not a line end: the point lies on the piece {mesher._AXES[axis]} = "
                f"{point[axis] / grid!r} m, {mesher._AXES[1 - axis]} = {low / grid!r} to "
                f"{high / grid!r} m of the metal border, and at {mesher._AXES[1 - axis]} = "
                f"{corner / grid!r} m the metal does not turn away from it (it goes on there, or "
                f"other metal touches the corner)")
    if port.width is not None:
        if mom._on_grid(f"{name}: width", port.width, grid)[0] != high - low:
            raise ValueError(f"{name}: the width given, {port.width!r} m, is not the width of the "
                             f"line end found, {(high - low) / grid!r} m")
    return _End(axis, point[axis], sigma, low, high)


def _check_ports(ports):
    """`ports` checked: a non-empty sequence of `LineEnd` or `FilamentPort`, returned as a tuple.
    Serves `mesh_circuit` and `pymom.refine.refine_circuit`."""
    if isinstance(ports, (str, bytes)) or not isinstance(ports, Sequence) or len(ports) < 1:
        raise ValueError(f"ports must be a non-empty sequence of LineEnd or FilamentPort, got "
                         f"{ports!r}")
    ports = tuple(ports)
    for p, port in enumerate(ports):
        if not isinstance(port, (LineEnd, FilamentPort)):
            raise ValueError(f"ports[{p}] must be a pymom.circuit.LineEnd or a "
                             f"pymom.ports.FilamentPort, got {port!r}")
    return ports


class _Drawn(NamedTuple):
    """The drawn metal and its line ends (`_line_ends`). Serves `mesh_circuit` and
    `pymom.refine.refine_circuit`.

    outlines : list of (corners in grid steps, z), one per polygon given
    levels   : dict z -> `pymom.mesher._Level` of the drawn metal
    names    : per port the text that names it in a message
    ends     : per port its `_End`, None for a `FilamentPort`
    """

    outlines: list
    levels: dict
    names: list
    ends: list


def _line_ends(metal, ports, grid):
    """The outlines read and the line end of every `LineEnd` found, before anything is meshed: no h
    and no step enters. `ports` and `grid` are checked (`_check_ports`, `mom._check_grid`).
    ValueError for metal that is no list of outlines, a port on a level without metal, a point that
    is not on a line end (`_line_end`), two ports on one line end. Returns a `_Drawn`. Serves
    `mesh_circuit` and `pymom.refine.refine_circuit`."""
    outlines = []
    for n, item in enumerate(mesher._sequence("metal", metal)):
        pair = mesher._sequence(f"metal[{n}]", item)
        if len(pair) != 2:
            raise ValueError(f"metal[{n}] must be (points, z), got {item!r}")
        z = _checks.real(f"metal[{n}][1]", pair[1])
        outlines.append((mesher._polygon(f"metal[{n}][0]", pair[0], grid), z))
    levels = {}
    for z in {z for _, z in outlines}:
        levels[z] = mesher._Level(z, [polygon for polygon, z_n in outlines if z_n == z], [])

    names = [f"ports[{p}] at ({port.x!r}, {port.y!r}) m" for p, port in enumerate(ports)]
    ends = []
    for name, port in zip(names, ports):
        if isinstance(port, FilamentPort):
            ends.append(None)
            continue
        if port.z_p not in levels:
            raise ValueError(f"{name}: there is no metal on its level z_p = {port.z_p!r} m")
        end = _line_end(name, port, levels[port.z_p], grid)
        for other, other_port, other_end in zip(names, ports, ends):
            if other_end == end and other_port.z_p == port.z_p:
                raise ValueError(f"{other} and {name} are on one line end")
        ends.append(end)
    return _Drawn(outlines, levels, names, ends)


# =========================================================================== the feed line


def _rows(name, port, end, h, stack, f_max, k_l, grid):
    """The rows of a feed line (meshing.md Sec. 8 item 2): (N, Delta), their number and their
    length in grid steps, for rows of at most h grid steps (even). L = N h with N of D106, D107 for
    the drawn width, or the user's L on the grid with N = ceil(L / h), which `feed_length` refuses
    below D107; Delta = 2 ceil(L / (2 N)), so N Delta >= L. Serves `mesh_circuit`."""
    def length_cells(delta, rows):
        feed = deembed.FeedLine(FilamentPort(port.x, port.y, port.z_p, port.z_g), end.direction,
                                (end.high - end.low) / grid, 1, delta / grid, length_cells=rows)
        try:
            return deembed.feed_length(feed, stack, f_max, k_l=k_l)
        except ValueError as error:
            given = "" if port.length is None else f"length = {port.length!r} m: "
            raise ValueError(f"{name}: {given}{error}") from error

    if port.length is None:
        rows = length_cells(h, None)
        length = rows * h
    else:
        length = mom._on_grid(f"{name}: length", port.length, grid)[0]
        if length < 1:
            raise ValueError(f"{name}: length = {port.length!r} m is 0 on the grid")
        rows = -(-length // h)
    delta = 2 * -(-length // (2 * rows))
    length_cells(delta, rows)
    return rows, delta


def _meet(a, b):
    """True if the closed rectangles a and b (x0, y0, x1, y1) have a point in common, also if they
    only touch. Serves `mesh_circuit`."""
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _check_free(names, ports, ends, boxes, levels, grid):
    """Refuse a feed line that other metal would join (meshing.md Sec. 8 item 3): in its closed
    rectangle there is no metal of its level except the metal behind the plane, no other added
    feed line, and no port without a feed line. `ends` and `boxes` (the rectangles, grid steps)
    hold None for such a port. Serves `mesh_circuit`."""
    def words(box):
        x0, y0, x1, y1 = (v / grid for v in box)
        return f"x = {x0!r} to {x1!r} m, y = {y0!r} to {y1!r} m"

    for p, (port, end, box) in enumerate(zip(ports, ends, boxes)):
        if end is None:
            continue
        where = f"the closed rectangle of its feed line, {words(box)}"
        level = levels[port.z_p]
        for i, j in zip(*level.metal.nonzero()):
            cell = (level.at[0][i], level.at[1][j], level.at[0][i + 1], level.at[1][j + 1])
            # the plane is a raster line: a cell lies on one side of it
            behind = (cell[end.axis] >= end.plane if end.sigma > 0
                      else cell[end.axis + 2] <= end.plane)
            if not behind and _meet(cell, box):
                raise ValueError(f"{names[p]}: other metal of the level lies in or touches "
                                 f"{where}: the metal at {words(cell)}")
        for q, other in enumerate(ports):
            if q == p or other.z_p != port.z_p:
                continue
            if ends[q] is not None:
                if q > p and _meet(boxes[q], box):
                    raise ValueError(f"{names[p]}: other metal lies in or touches {where}: the "
                                     f"feed line added at {names[q]}, {words(boxes[q])}")
                continue
            x, y = _point(names[q], other, grid)
            if _meet((x, y, x, y), box):
                raise ValueError(f"{names[q]} lies in the closed rectangle of the feed line added "
                                 f"at {names[p]}, {words(box)}")


def _check_on_metal(name, port, levels, grid):
    """Refuse a port without a feed line that is not on the drawn metal of its level, border
    included (meshing.md Sec. 8 item 3, Q406): the shift could bring the metal to a point just
    beside it. Serves `mesh_circuit`."""
    if port.z_p not in levels:
        raise ValueError(f"{name}: there is no metal on its level z_p = {port.z_p!r} m")
    if not any(map(any, _around(levels[port.z_p], _point(name, port, grid))[1])):
        raise ValueError(f"{name} is not on the drawn metal of its level z_p = {port.z_p!r} m")


def _offsets(mesh, z, end, row, v_p):
    """The cell sides across a feed line, read from the mesh (meshing.md Sec. 8 item 4): grid steps
    from the port point v_p, ascending. `row` holds the two coordinates of a row along the line;
    its cells are those of the level z between them that follow each other without a gap from the
    port point on (metal beside the feed line is apart from it). Serves `mesh_circuit`."""
    row = sorted(row)
    pairs = []
    for cell in mesh.cells:
        if cell[4] == z:
            box = [round(v * mesh.grid) for v in cell[:4]]  # exact: the cells are on the grid
            if [box[end.axis], box[end.axis + 2]] == row:
                pairs.append((box[1 - end.axis], box[3 - end.axis]))
    upwards, downwards = dict(pairs), {high: low for low, high in pairs}
    start = [low for low, high in pairs if low <= v_p < high]
    if not start:
        raise RuntimeError(f"internal error: the mesh has no row of the feed line between "
                           f"{row[0] / mesh.grid!r} and {row[1] / mesh.grid!r} m")
    sides = [start[0]]
    while sides[-1] in upwards:
        sides.append(upwards[sides[-1]])
    while sides[0] in downwards:
        sides.insert(0, downwards[sides[0]])
    return [v - v_p for v in sides]


# =========================================================================== entry


def mesh_circuit(metal, ports, stack, f_max, h, step, *, k_l=deembed.K_L,
                 edge_cut=mesher.EDGE_CUT, shift=True, height=None, grid=mom.GRID):
    """The mesh, the ports and the feed lines of a circuit from its metal outlines.

    Implements: AK-005g
    Decision: D50, D106, D107, D114, D141

    metal    : the outlines, as `pymom.mesher.mesh_outlines`, without the feed lines
    ports    : non-empty sequence of `LineEnd` (a port at a drawn line end; its feed line is added
               outside the metal) or `pymom.ports.FilamentPort` (a port on the drawn metal, its
               border included, without a feed line; passed on unchanged)
    stack    : `pymom.tl.Stack`, isotropic or uniaxial layers
    f_max    : the top frequency of the sweep, Hz: it sets the default length of a feed line
    k_l      : the factor of the shortest feed line (D107)
    h, step, edge_cut, shift, height, grid : as `pymom.mesher.mesh_outlines`; the mesher gets h
               rounded to an even number of grid steps

    Returns a `CircuitMesh`.

    **What S refers to**: after `pymom.deembed.deembed`, S refers to the drawn line ends. They do
    not depend on h or step.

    **What a line end is**: a straight piece of the metal border between two corners at which the
    metal turns away. A full side between two such corners is always taken as a line end, also the
    side of a rectangular patch or the long side of a strip; the outline cannot tell them apart.
    Give `width` to check it, and see `feeds` for the width and the direction found.

    **How to use it**: all ports of one solve need the same z_p (Q210). Draw a piece of uniform line
    before the first discontinuity: more than the line mode reaches a plane right at it, and it is
    de-embedded wrongly. Pass the same f_max and k_l, and grid where the function takes it, to
    `pymom.deembed.calibrate` and `deembed`. One calibration is needed for each different
    `pymom.deembed.feed_kind` of the `feeds`; the kinds change with h, step and shift.

    Raises ValueError before anything is meshed, naming the port and what was found: ports not as
    above; the point of a `LineEnd` not on the border of the metal of z_p, at a corner of it, or on
    a piece that is not a line end; no metal on z_p; a width that differs from that of the line
    end; two ports on one line end; a length below D107 (`pymom.deembed.feed_length`); in the
    closed rectangle of an added feed line other metal of the level, another added feed line
    (touching included) or a port without a feed line; a port without a feed line that is not on
    the drawn metal of its level (Q406). Metal of other levels is accepted there;
    metal near a feed line is reported by `pymom.deembed.coupling_report`. Raises ValueError as
    well for stack not a `Stack`, f_max or k_l not a finite real number > 0, and for the refusals
    of `mesh_outlines`.
    """
    grid = mom._check_grid(grid)
    ports = _check_ports(ports)
    if not isinstance(stack, tl.Stack):
        raise ValueError(f"stack must be a pymom.tl.Stack, got {stack!r}")
    f_max = _checks.positive("f_max", f_max)
    k_l = _checks.positive("k_l", k_l)
    h_steps = mom._on_grid("h", _checks.positive("h", h), grid)[0]
    if h_steps < mesher.CELL_STEPS:
        raise ValueError(f"h must be at least {mesher.CELL_STEPS} grid steps of {1 / grid!r} m, "
                         f"got {h!r}")
    h_steps = 2 * round(h_steps / 2)  # even, ties to even (meshing.md Sec. 8 item 2)
    outlines, levels, names, ends = _line_ends(metal, ports, grid)

    rows, boxes = [], []
    for name, port, end in zip(names, ports, ends):
        if end is None:
            rows.append(None)
            boxes.append(None)
            continue
        count, delta = _rows(name, port, end, h_steps, stack, f_max, k_l, grid)
        rows.append((count, delta))
        boxes.append(end.box(end.plane - end.sigma * count * delta, end.plane))
    _check_free(names, ports, ends, boxes, levels, grid)
    for name, port, end in zip(names, ports, ends):
        if end is None:
            _check_on_metal(name, port, levels, grid)

    drawn = [([(x / grid, y / grid) for x, y in polygon], z) for polygon, z in outlines]
    fixed = []
    for port, end, box in zip(ports, ends, boxes):
        if end is None:
            continue
        x0, y0, x1, y1 = (v / grid for v in box)
        drawn.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], port.z_p))
        for at in (box[end.axis], box[end.axis + 2]):  # the outer end and the plane
            fixed.append((mesher._AXES[end.axis], at / grid, end.low / grid, end.high / grid,
                          port.z_p))
    outline = mesher.mesh_outlines(drawn, h_steps / grid, step, edge_cut=edge_cut, shift=shift,
                                   fixed=fixed, height=height, grid=grid)

    filaments, feeds = [], []
    for name, port, end, row in zip(names, ports, ends, rows):
        if end is None:
            filaments.append(port)
            feeds.append(None)
            continue
        count, delta = row
        outer = end.plane - end.sigma * count * delta
        along = outer + end.sigma * delta // 2
        across = round((end.low + end.high) / 2)  # ties to even
        x, y = (along, across) if end.axis == 0 else (across, along)
        offsets = _offsets(outline.mesh, port.z_p, end, (outer, outer + end.sigma * delta), across)
        filament = FilamentPort(x / grid, y / grid, port.z_p, port.z_g, port.s, port.r_0)
        feed = deembed.FeedLine(filament, end.direction, (end.high - end.low) / grid,
                                len(offsets) - 1, delta / grid, length_cells=count,
                                across=[v / grid for v in offsets])
        try:
            deembed.check_feed_line(outline.mesh, feed, count)
        except ValueError as error:
            raise RuntimeError(f"internal error: {name}: {error}") from error
        filaments.append(filament)
        feeds.append(feed)
    settings = dict(outline.settings)
    if k_l != deembed.K_L:
        settings["k_l"] = k_l
    return CircuitMesh(outline.mesh, tuple(filaments), tuple(feeds), outline, settings)
