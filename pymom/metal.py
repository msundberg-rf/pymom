"""Metal loss of the strips: surface impedance, edge factor and the value of every cell (ladder rung
6).

WP-12a (spec/algorithms/metal-loss.md; docs/derivations/edge-loss.md; D155, D156). A strip is one
sheet without thickness. Its surface impedance Z_s(f) follows from conductivity and thickness
(`surface_impedance`, AS-072). The current crowds at the edges of the metal, also within a cell,
where the basis functions hold only its mean across the current: the cells at an edge get a factor F
for the current along that edge (`edge_factor`, AS-071a), which contains the stopping distance Delta
of the metal (`stopping_ratio`, AS-019; `stopping_distance`, AS-019a). `cell_impedances` (AS-071b)
gives Z_s of every cell of a mesh for the two directions of the current, the argument `z_s` of
`pymom.mom.z_matrix`. `strip_attenuation` (AS-071) is a check by hand for the user.

The callers (`pymom.sweep.frequency_sweep`, `pymom.deembed.calibrate`, `calibrate_band` and
`deembed`, `pymom.refine.refine_circuit`) take a number, a `Metal` or a dict level -> `Metal`: one
check at their entry (`_check_z_s`), then the values at each frequency that is filled (`_at`).

The ground plane is not given here but with the stack: `pymom.tl.Ground` in a `pymom.tl.Stack` with
the bottom "metal" (WP-12b; metal-loss.md Sec. 9). Conventions (spec/conventions.md): e^{j omega t},
SI units, Z_s in Ohm per square. Input checks: `pymom._checks` (Q148).
"""

import cmath
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from pymom import _checks, mom, tl

STOPPING_TABLE = (
    (0.03, 9.18, 6.57), (0.04, 9.18, 6.57), (0.05, 9.19, 6.57), (0.06, 9.19, 6.58),
    (0.10, 9.25, 6.62), (0.14, 9.45, 6.77), (0.25, 11.76, 8.43), (0.50, 33.97, 26.72),
    (0.64, 61.90, 49.41), (0.71, 81.32, 65.51), (0.79, 108.83, 89.23), (0.87, 138.42, 115.75),
    (0.94, 169.39, 144.36), (1.0, 200.50, 173.95), (1.07, 235.98, 209.06), (1.12, 258.21, 232.17),
    (1.15, 270.22, 245.19), (1.22, 299.73, 279.65), (1.32, 324.12, 314.30), (1.50, 329.88, 342.89),
    (1.63, 312.74, 339.00), (1.73, 293.30, 326.77), (1.87, 266.73, 306.15), (2.00, 244.95, 288.35),
    (2.18, 221.57, 271.18), (2.29, 210.25, 265.33), (2.51, 200.43, 264.15), (2.76, 189.28, 274.11),
    (3.00, 178.57, 288.74), (3.55, 170.73, 317.89), (4.00, 168.50, 327.08), (4.53, 171.59, 327.42),
    (4.74, 172.81, 326.99), (5.0, 174.33, 327.01), (6.0, 185.89, 336.93), (7.0, 193.43, 357.86),
    (8.0, 195.96, 383.06), (9.0, 196.58, 410.96), (9.49, 196.94, 426.04), (10.49, 198.36, 461.40),
    (12.25, 203.04, 543.07), (13.0, 205.58, 587.90), (14.0, 209.24, 659.63), (16.0, 217.25, 862.14))
"""Table 19 of NIST2001 (p. 69): rows (t/(2 delta), t/Delta for an edge of 90 degrees, t/Delta for
an edge of 45 degrees). Between the rows PCHIP of ln(t/Delta) over ln(t/(2 delta)), outside the
nearest row.

Implements: AS-019
Decision: D155
"""
SPREADING = 0.09
"""The least stopping distance as a part of lambda = |Z_s|/(omega mu_0), the distance from the edge
within which the resistance of the sheet spreads the current (metal-loss.md Sec. 3). Fitted, not
derived (edge-loss.md Sec. 4).

Implements: AS-019a
Decision: D156
"""

_EDGES = (90, 45)
"""The edge shapes of `Metal`, degrees, in the order of the columns of `STOPPING_TABLE`. Serves
`Metal`, `stopping_ratio`."""
_LOG_RATIO = tuple(PchipInterpolator(np.log([row[0] for row in STOPPING_TABLE]),
                                     np.log([row[column] for row in STOPPING_TABLE]))
                   for column in (1, 2))
"""ln(t/Delta) over ln(t/(2 delta)) for each of `_EDGES` (metal-loss.md Sec. 3). Serves
`stopping_ratio`.

Decision: D155
"""


# =========================================================================== the metal


@dataclass(frozen=True)
class Metal:
    """The metal of the strips of a level.

    Implements: AS-019, AS-072
    Decision: D155

    metal-loss.md Sec. 1. **Not the argument `metal` of `pymom.circuit.mesh_circuit` and
    `pymom.refine.refine_circuit`**: that is the list of outlines, the shape of the strips; this is
    what they are made of, and goes into the argument `z_s`.

    sigma     : conductivity, S/m, > 0 (copper: 5.8e7)
    t         : thickness of the strips, m, > 0
    edge      : shape of the edges, 90 or 45 degrees (the columns of `STOPPING_TABLE`)
    roughness : factor on Z_s for rough metal, >= 1, the same at all frequencies: pymom has no model
                of the roughness, the number is the user's

    Two of equal values are equal. No permeability: magnetic metal is not supported.

    How good the loss is (metal-loss.md Sec. 8), copper, against a strip of finite thickness: 18 um
    at 2.45 GHz -5 to +5 %. Microstrip 0.2 to 4 mm wide, 0.1 MHz to 6 GHz (35 um to 2.45 GHz):
    with four cells across -11 to +13 % for 18 um and up to +21 % for 35 um on narrow strips, with
    two cells -10 to +23 %. In a narrow gap (0.1 mm) between two strips the loss is up to 43 % too
    low with edge step 1: take edge step 2 or more there. The metal of 35 um lies beyond the last
    row of the table from 3.65 GHz on (reported). Not checked: edges of 45 degrees, roughness,
    corners, a measured loss.

    Raises ValueError for: sigma, t not a finite real number > 0; edge neither 90 nor 45; roughness
    not a finite real number >= 1.
    """

    sigma: float
    t: float
    edge: int = 90
    roughness: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "sigma", _checks.positive("sigma", self.sigma))
        object.__setattr__(self, "t", _checks.positive("t", self.t))
        edge = _checks.real("edge", self.edge)
        if edge not in _EDGES:
            raise ValueError(f"edge must be 90 or 45 (degrees), got {self.edge!r}")
        object.__setattr__(self, "edge", int(edge))
        roughness = _checks.real("roughness", self.roughness)
        if not roughness >= 1.0:
            raise ValueError(f"roughness must be a finite real number >= 1, got "
                             f"{self.roughness!r}")
        object.__setattr__(self, "roughness", roughness)


def _check_metal(metal):
    """Raise ValueError unless `metal` is a `Metal`. Serves `surface_impedance`, `stopping_ratio`,
    `stopping_distance`, `strip_attenuation`."""
    if not isinstance(metal, Metal):
        raise ValueError(f"metal must be a pymom.metal.Metal, got {metal!r}")


def _skin_depth(metal, omega):
    """delta = sqrt(2/(omega mu_0 sigma)), m. Serves `surface_impedance`, `stopping_ratio`,
    `stopping_distance`, `cell_impedances`."""
    return math.sqrt(2.0 / (omega * tl.MU_0 * metal.sigma))


def _smooth_impedance(metal, omega):
    """Z_s = (1 + j)/(2 sigma delta) coth((1 + j) t/(2 delta)) without the roughness factor
    (metal-loss.md Sec. 2; 1/tanh, which does not overflow). Serves `surface_impedance`,
    `stopping_distance`."""
    delta = _skin_depth(metal, omega)
    return (1 + 1j) / (2.0 * metal.sigma * delta) / cmath.tanh((1 + 1j) * metal.t / (2.0 * delta))


def surface_impedance(metal, omega):
    """The surface impedance Z_s of the sheet, with the roughness factor.

    Implements: AS-072
    Decision: D155

    metal-loss.md Sec. 2: Z_s = (1 + j)/(2 sigma delta) coth((1 + j) t/(2 delta)), delta =
    sqrt(2/(omega mu_0 sigma)), equal current on both faces of the sheet; then times
    `metal.roughness`. For t much below delta 1/(sigma t), for t much above it (1 + j)/(2 sigma
    delta). The R_sm of NIST2001 (72) is counted per face: R_sm = 2 Re Z_s.

    metal : `Metal`
    omega : angular frequency, rad/s, > 0
    Returns Z_s, complex, Ohm per square.

    Raises ValueError for metal not a `Metal`; omega not a finite real number > 0.
    """
    _check_metal(metal)
    omega = _checks.positive("omega", omega)
    return metal.roughness * _smooth_impedance(metal, omega)


# =========================================================================== the edge


def stopping_ratio(metal, omega):
    """t/Delta, the thickness over the stopping distance, of Table 19.

    Implements: AS-019
    Decision: D155

    metal-loss.md Sec. 3: the column of `metal.edge` of `STOPPING_TABLE` at t/(2 delta); between the
    rows PCHIP of ln(t/Delta) over ln(t/(2 delta)); below the first and above the last row the
    value of that row (`cell_impedances` reports metal above the last one).

    metal : `Metal`
    omega : angular frequency, rad/s, > 0
    Returns t/Delta, a float.

    Raises ValueError for metal not a `Metal`; omega not a finite real number > 0.
    """
    _check_metal(metal)
    omega = _checks.positive("omega", omega)
    column = _EDGES.index(metal.edge)
    u = metal.t / (2.0 * _skin_depth(metal, omega))
    if u <= STOPPING_TABLE[0][0]:
        return STOPPING_TABLE[0][1 + column]
    if u >= STOPPING_TABLE[-1][0]:
        return STOPPING_TABLE[-1][1 + column]
    return math.exp(float(_LOG_RATIO[column](math.log(u))))


def stopping_distance(metal, omega):
    """The stopping distance Delta, where the current density 1/sqrt(x) at an edge is cut off.

    Implements: AS-019a
    Decision: D156

    metal-loss.md Sec. 3: Delta = max(t/T, SPREADING lambda), T = `stopping_ratio`, lambda =
    |Z_s|/(omega mu_0) with Z_s without the roughness factor. The second length counts for metal
    that is thin against the skin depth.

    metal : `Metal`
    omega : angular frequency, rad/s, > 0
    Returns Delta, m, a float.

    Raises ValueError for metal not a `Metal`; omega not a finite real number > 0.
    """
    _check_metal(metal)
    omega = _checks.positive("omega", omega)
    spread = abs(_smooth_impedance(metal, omega)) / (omega * tl.MU_0)
    return max(metal.t / stopping_ratio(metal, omega), SPREADING * spread)


def strip_attenuation(metal, w, z_0, omega):
    """The attenuation of a microstrip by the loss of its strip, NIST2001 (71): a check by hand.

    Implements: AS-071

    alpha = (R_sm/Z_0) ln((w/t) (t/Delta) - 1)/(2 pi^2 w), R_sm = 2 Re Z_s (`surface_impedance`,
    with the roughness), t/Delta = `stopping_ratio`, as printed: without the lower limit of
    `stopping_distance`, so too large for metal thin against the skin depth. The current of a strip
    alone, 1/sqrt(x (w - x)); the loss of the ground plane is not in it. Not used by the solver.

    metal : `Metal`
    w     : width of the strip, m, > 2 Delta
    z_0   : characteristic impedance of the line, Ohm, > 0
    omega : angular frequency, rad/s, > 0
    Returns alpha, Np/m, a float (dB/m: times 8.686).

    Raises ValueError for metal not a `Metal`; w, z_0, omega not a finite real number > 0; a strip
    not wider than 2 Delta, where the logarithm is not positive.
    """
    _check_metal(metal)
    w = _checks.positive("w", w)
    z_0 = _checks.positive("z_0", z_0)
    omega = _checks.positive("omega", omega)
    ratio = w / metal.t * stopping_ratio(metal, omega)
    if not ratio > 2.0:
        raise ValueError(f"w = {w!r} m is not above twice the stopping distance: NIST2001 (71) "
                         "holds for a strip much wider than that")
    r_sm = 2.0 * surface_impedance(metal, omega).real
    return r_sm / z_0 * math.log(ratio - 1.0) / (2.0 * math.pi**2 * w)


def edge_factor(a, w, delta):
    """The factor F(a, W) on Z_s of a cell at the edge of the metal, current along the edge.

    Implements: AS-071a
    Decision: D155, D156

    metal-loss.md Sec. 4: the loss of the current density 1/sqrt(x (W - x)), cut off at the stopping
    distance Delta from the edge, over the loss of its mean in the cell:
    F(a, W) = (a/W) ln(a (W - Delta)/(Delta (W - a)))/(4 arcsin^2 sqrt(a/W)) for a < W,
    F(W, W) = 2 ln((W - Delta)/Delta)/pi^2 for one cell with two edges. 1 where that is less than 1
    and where 2 Delta >= a.

    a     : width of the cell across the current, m, > 0
    w     : W, width of the metal there, m, >= a
    delta : the stopping distance Delta, m, > 0 (`stopping_distance`)
    Returns F, a float >= 1.

    Raises ValueError for a, w, delta not a finite real number > 0; a > w.
    """
    a = _checks.positive("a", a)
    w = _checks.positive("w", w)
    delta = _checks.positive("delta", delta)
    if a > w:
        raise ValueError(f"the cell, a = {a!r} m, is wider than the metal, w = {w!r} m")
    if 2.0 * delta >= a:
        return 1.0
    if a == w:
        factor = 2.0 * math.log((w - delta) / delta) / math.pi**2
    else:
        factor = (a / w * math.log(a * (w - delta) / (delta * (w - a)))
                  / (4.0 * math.asin(math.sqrt(a / w)) ** 2))
    return max(factor, 1.0)


# =========================================================================== the cells of a mesh


def _of_level(z_s, z, grid):
    """What the checked `z_s` (`_check_z_s`) holds for the level z: the number or the `Metal`
    itself; of a dict the value of the key that is z on the grid (metal-loss.md Sec. 6). ValueError
    naming the level if no key is. Serves `cell_impedances`, `pymom.deembed.deembed`, and
    `frequency_sweep`, `calibrate`, `refine_circuit` (through `_check_z_s`)."""
    if not isinstance(z_s, Mapping):
        return z_s
    place = mom._on_grid("the level z", z, grid)[0]
    for key, metal in z_s.items():
        if mom._on_grid("a level in z_s", key, grid)[0] == place:
            return metal
    raise ValueError(f"z_s has no metal for the level z = {z!r} m, its levels are "
                     f"{sorted(z_s)!r}")


def _check_z_s(z_s, levels, grid):
    """The `z_s` of a circuit or a calibration checked (metal-loss.md Sec. 6): one finite number
    with Re z_s >= 0, a `Metal`, or a non-empty dict level (m) -> `Metal` with a key for each of
    `levels`, compared on the grid of `grid` steps per metre (other keys allowed, no two for one
    level). Returned as given, a dict as a new dict. Serves `cell_impedances`,
    `pymom.deembed.calibrate`, `calibrate_band`, `deembed`, `pymom.sweep.frequency_sweep`,
    `pymom.refine.refine_circuit`."""
    if isinstance(z_s, Metal):
        return z_s
    if isinstance(z_s, Mapping):
        if not z_s:
            raise ValueError("z_s is an empty dict: it needs a pymom.metal.Metal for every level "
                             "with metal")
        places = {}
        for key, metal in z_s.items():
            place = mom._on_grid("a level in z_s", _checks.real("a level in z_s", key), grid)[0]
            if place in places:
                raise ValueError(f"z_s has two keys for one level on the grid of the mesh: "
                                 f"{places[place]!r} and {key!r} m")
            places[place] = key
            if not isinstance(metal, Metal):
                raise ValueError(f"z_s must hold a pymom.metal.Metal for each level, got {metal!r} "
                                 f"for the level z = {key!r} m")
        for z in levels:
            _of_level(z_s, z, grid)
        return dict(z_s)
    if not isinstance(z_s, numbers.Number) or isinstance(z_s, (bool, np.bool_)):
        raise ValueError("z_s must be one finite number with Re z_s >= 0, a pymom.metal.Metal or a "
                         "dict of them by level (a per-cell z_s is refused by the SOC calibration, "
                         f"I6), got {z_s!r}")
    if not _checks.finite_number("z_s", z_s).real >= 0.0:
        raise ValueError(f"z_s must have a real part >= 0 (passive conductor), got {z_s!r}")
    return z_s


@dataclass(frozen=True)
class CellImpedances:
    """Result of `cell_impedances`.

    Implements: AS-071b

    values   : (2, number of cells), complex: Z_s of each cell, Ohm per square, in row 0 for the
               current along x, in row 1 for the current along y: the argument `z_s` of
               `pymom.mom.z_matrix`
    reported : tuple of strings, each once, without the frequency (metal-loss.md Sec. 7)
    """

    values: np.ndarray
    reported: tuple


def _runs(mesh, axis):
    """The runs of cells of one level that are neighbours along `axis` ("x" or "y") and joined by a
    rooftop (metal-loss.md Sec. 5): lists of cell indices, each from the low to the high end; every
    cell is in one run. Serves `cell_impedances`."""
    after = {low: high for low, high, normal in mesh.rooftops if normal == axis}
    runs = []
    for first in sorted(set(range(len(mesh.cells))) - set(after.values())):
        run = [first]
        while run[-1] in after:
            run.append(after[run[-1]])
        runs.append(run)
    return runs


def cell_impedances(mesh, z_s, omega):
    """Z_s of every cell of a mesh for both directions of the current, from metal data.

    Implements: AS-071b
    Decision: D155

    metal-loss.md Sec. 5, 6. For the current along x the cells of a level that are neighbours in y
    and joined by a rooftop form a run, W its length in y. The first and the last cell of a run lie
    at an edge of the metal and get F(a, W) Z_s, a their own width in y; a cell that is a run by
    itself gets F(W, W) Z_s; all others Z_s (`edge_factor`, `surface_impedance`,
    `stopping_distance`). For the current along y the same with x and y exchanged. At an L or a T a
    run is as long as the arm: the factor is then a little too large in the corner block.

    Reported, each text once and without the frequency (Sec. 7): a level whose metal is so thick
    that t/(2 delta) lies above the last row of `STOPPING_TABLE`; a level with a cell at an edge
    that is narrower than the metal is thick.

    mesh  : `pymom.mom.Mesh` (rectangular cells)
    z_s   : a `Metal` for all levels, or a dict level (m) -> `Metal`: the levels compared on the
            grid of the mesh, one key for every level of the mesh, others allowed
    omega : angular frequency, rad/s, > 0
    Returns a `CellImpedances`.

    Raises ValueError for: mesh not a `Mesh`; omega not a finite real number > 0; z_s neither a
    `Metal` nor a dict; an empty dict; a key that is not a finite real number, or beyond the range
    of the grid; two keys for one level; a value that is not a `Metal`; a level of the mesh without
    a key.
    """
    mom._check_mesh(mesh)
    omega = _checks.positive("omega", omega)
    if not isinstance(z_s, (Metal, Mapping)):
        raise ValueError(f"z_s must be a pymom.metal.Metal or a dict of them by level, got {z_s!r}")
    z_s = _check_z_s(z_s, mesh.levels, mesh.grid)
    metals = [_of_level(z_s, z, mesh.grid) for z in mesh.levels]
    sheets = [surface_impedance(metal, omega) for metal in metals]
    deltas = [stopping_distance(metal, omega) for metal in metals]
    thick, narrow = [], []  # the two reports
    for z, metal in zip(mesh.levels, metals):
        if metal.t / (2.0 * _skin_depth(metal, omega)) > STOPPING_TABLE[-1][0]:
            thick.append(f"level z = {z!r} m: the metal, t = {metal.t!r} m, is thicker than Table "
                         f"19 of NIST2001 goes (t/(2 delta) = {STOPPING_TABLE[-1][0]!r}): the "
                         "stopping distance is taken from its last row")

    level_of = mesh.cell_level.tolist()
    values = np.array([[sheets[level] for level in level_of]] * 2, dtype=complex)
    corners = mesh.blocks[0].vertices[mesh.cell_row].tolist()  # grid integers (rectangles only)
    for row, across in enumerate(("y", "x")):  # the axis across the current along x, along y
        k = "xy".index(across)
        for run in _runs(mesh, across):
            level = level_of[run[0]]
            width = (corners[run[-1]][2][k] - corners[run[0]][0][k]) / mesh.grid
            for cell in dict.fromkeys((run[0], run[-1])):
                a = (corners[cell][2][k] - corners[cell][0][k]) / mesh.grid
                values[row, cell] = edge_factor(a, width, deltas[level]) * sheets[level]
                if a < metals[level].t:
                    narrow.append(f"level z = {mesh.levels[level]!r} m: a cell at an edge is "
                                  f"narrower than the metal is thick, t = {metals[level].t!r} m")
    return CellImpedances(values=values, reported=tuple(dict.fromkeys((*thick, *narrow))))


def _at(mesh, z_s, omega):
    """The checked `z_s` of a sweep or a calibration at the angular frequency omega, for
    `pymom.mom.z_matrix`: `cell_impedances` for a `Metal` or a dict; a number, or one number per
    cell, unchanged and without a report. Serves `pymom.sweep.frequency_sweep`,
    `pymom.deembed.calibrate`, `calibrate_band` and `deembed`."""
    if isinstance(z_s, (Metal, Mapping)):
        return cell_impedances(mesh, z_s, omega)
    return CellImpedances(values=z_s, reported=())
