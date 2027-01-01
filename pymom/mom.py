"""Mesh, rooftop basis functions, charge doublets, cell-pair integrals, the parts a_ij, v_ij,
l_ij of a matrix element, the excitation element b_i, the kernel tables of a mesh, the matrix
and the solve (ladder rung 6).

Rung 6, WP-06c: a mesh of axis-parallel rectangular cells on one or more conductor levels
(AD-123a; spec/algorithms/mom-assembly.md Sec. 5.1, Q182: conforming meshes only), the rooftops
T_i and their charge doublets Pi_i (AD-123, AD-124; Sec. 5.2, D36, D42), the cell-pair
integral I(p, q) = int_p int_q t_p K t_q dS' dS by the far and near rules of Sec. 5.6
(AD-127a; D40, D55, D96, D97), and a_ij, v_ij (AD-127, AD-128; Sec. 5.3, 5.6 steps 2, 3, 8;
D41: the derived form of v_ij, not the printed (128)).

Rung 6, WP-06d: the ohmic part l_ij with a surface impedance per cell given per call (AD-129;
Q193), the excitation element b_i (AD-130; D99), the tables a mesh needs (AD-145b; D38), the
matrix C = [a_ij + v_ij + l_ij] with each cell-pair integral computed once and the
lambda_g/10 report (AD-126; Q187, D100), and the dense solve with its residual and condition
estimate (AD-125; Q191, Q194).

WP-V1: the surface current density J_s = sum_i alpha_i T_i from the solved coefficients, at a
point (`current_density`) and at the centroid of every cell (`cell_currents`) (AD-124a; D36,
D42). Presentation (the results file, the viewer) lives in the separate package `pymomview`.

WP-09a-1: the mesh on an integer grid of `GRID` steps per metre (conventions Sec. 2, D114),
every side of every cell an edge record with a type tag (Q240 (a)), one orientation and order
rule for all edges (Q241 (a), Q300 (a)), the level table and one block per cell type (AD-123a;
mom-assembly.md Sec. 5.1, 5.2).

WP-09a-2 (Q303 (a)): the fill (a_ij, v_ij, l_ij), b_i, the current density and the level list
read each basis function's two half functions from the edge records (`edge_cells`,
`edge_local`, the block `signs` through `cell_row`) and the half-function table `_RECT_HALF`
(mom-assembly.md Sec. 5.2 "Half functions"; D36, D42), not from the position in
`Mesh.rooftops`; widths and areas stay computed from `Mesh.cells`, the arithmetic is
unchanged.

WP-08a (Q187 (b), Q312, Q313): one near pass per near cell pair and one far pass per far cell
pair return every integral of the pair that the caller needs, both kinds and all weight pairs
(mom-assembly.md Sec. 5.6 'Sharing within a cell pair'; the plan of `z_matrix` and of each
element call); by default each value is formed by the operations of its evaluation alone,
so no number changes (D116, D117); the ray-moment form of the near pass is an option, the
`orders` entry "near_weights" = "ray_moments" (Sec. 5.6 'Ray moments'; D117, D118).

WP-08i: `z_matrix` reads each rooftop once (`_rooftop_halves`) and sums the elements itself;
`a_element`, `v_element` keep their own sum (`_element_sum`). The tests compare the two.

WP-08j-1 (D135, D136): two rectangles within BORDER_GAP cell diameters take the border rule
(AD-127b; mom-assembly.md Sec. 5.6 'Border rule', 'Which rule'): one-dimensional integrals along
the sides of one cell shifted by the corners of the other, with the repeated integrals of rho K
(AD-145c). Its geometry (`_border_geometry`: distances and real weights) is formed without the
kernel. All other pairs take the far rule. The near rule of WP-06c is kept as the product rule:
the `orders` entry "pair_rule" = "product", or any setting of the near rule alone.

WP-08k (Q403): the far rule takes the kernel at all node pairs of a cell pair in one array
look-up per kind (`_far_rule`; blocks of `_FAR_BLOCK` distances for large n_f), with the
operations and their order as before. The settings of the far rule, "n_f_close" and "n_f", do not
choose the rule of the close pairs (`_rule_of`).

WP-08n (D150, D151): the fill goes over blocks of cells (mom-assembly.md Sec. 5.6 'Fill by blocks of
cells'): the eight basic integrals of _CELL_BLOCK cells with all later cells as arrays
(`_block_integrals`), the far pairs many at a time (`_far_block`), the close ones once per
translation class (`_ClosePairs`); five sparse matrices of the half functions turn them into matrix
elements (`_add_block`). An element equals the one computed alone to rounding, 1e-13 of the largest
entry. A pair exactly on the limit between two rules belongs to the closer range (`_within`).

WP-08j-2 (AD-127c, D152): a far pair of rectangles takes the few distances (mom-assembly.md Sec. 5.6
'Few distances'; docs/derivations/far-difference.md): the reduction to D = rho' - rho, whose weight
is a product of one factor per axis; per axis a few points and real weights from the two sides alone
(`_axis_rules`), their number from the tolerance "far_tol" (`_far_points`), then all integrals of
the pair from m_x m_y kernel values (`_far_moments`), for one pair (`_pair`) and for many
(`_block_integrals`, the points and weights once per block of cells, `_side_rules`). The product
rule (`_far_rule`, `_far_block`) remains for kernel objects without a wavelength and by `orders`
(`_far_rule_of`); port tables take the few distances since WP-10d-2 (D173).

WP-08o (D153): the border rule takes many cell pairs in one array (mom-assembly.md Sec. 5.6 'Border
rule' h): the cells as (4, n) corners, then the segments and the nodes of all pairs, one pair after
the other (`_border_segments`, `_border_geometry`); every operation acts on a segment or a node with
the numbers of its own pair and the sums run node by node, so that no digit of a pair depends on the
others. A single pair (`_pair`) is an array of one. The fill computes the translation classes that
are new in a block of cells in arrays of _BORDER_BLOCK (`_ClosePairs.add_border`).

WP-12a (AS-071b): Z_s of a cell may differ between the current along x and along y; l_ij takes that
of the axis of its two rooftops (`_l_value`).

The kernels come from objects with the interface of `pymom.tables.KernelTable` (`kind`,
`same_level`, `c_s`, `rho_max`, `regular`, `value`, `regular_array`, `value_array`,
`repeated_integrals`, and `wavelength`, without which the far pairs take the product rule); no
Sommerfeld integral is evaluated here. Each quadrature rule is evaluated on the array of its nodes
(D53; the border rule on those of many pairs, D153, as the far rules, D150); the sums are sequential
(outer points, sides, rays, radial pieces, nodes). Conventions (spec/conventions.md): e^{j omega t},
SI units. Input checks: `pymom._checks` (Q148), at the public entry points only.
"""

import collections
import functools
import inspect
import math
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.linalg.lapack
import scipy.sparse

from pymom import _checks, greens, tables, tl
from pymom.tables import _check_engine

N_F_CLOSE = 6
"""Default far-rule order n_f (n_f x n_f Gauss-Legendre points per cell) for a far pair whose
gap is at most FAR_CLOSE_DIAMETERS diameters (mom-assembly.md Sec. 5.6 step 5). Overridden by
`orders["n_f_close"]`.

Implements: AD-127a
Decision: D40
"""
N_F = 4
"""Default far-rule order n_f for a far pair whose gap is above FAR_CLOSE_DIAMETERS
diameters (Sec. 5.6 step 5; AD-p191 "a simple 4 x 4 Gaussian quadrature"). Overridden by
`orders["n_f"]`.

Implements: AD-127a
Decision: D40
"""
FAR_CLOSE_DIAMETERS = 2
"""The far-rule order switch: n_f = N_F_CLOSE when the gap (3-D distance between the two cells)
is at most this many cell diameters (the larger diagonal of the pair, D97; a tie, within _TIE,
belongs to the closer range), N_F beyond (Sec. 5.6 step 5, 'Which rule').

Implements: AD-127a
Decision: D40
"""
N_O = 16
"""Default outer order n_o of the near rule (n_o x n_o mapped Gauss-Legendre points on the
observation cell) for cell size / d <= CELL_D_SWITCH (Sec. 5.6 step 6). Overridden by
`orders["n_o"]`.

Implements: AD-127a
Decision: D55
"""
N_U = 12
"""Default angular order n_u of the near rule (Gauss-Legendre in u of the sinh substitution,
per triangle) for cell size / d <= CELL_D_SWITCH (Sec. 5.6 step 6). Overridden by
`orders["n_u"]`.

Implements: AD-127a
Decision: D55
"""
N_R = 12
"""Default radial order n_R of the near rule: Gauss-Legendre points per radial piece
(Sec. 5.6 step 6, graded rule). Overridden by `orders["n_r"]`.

Implements: AD-127a
Decision: D55
"""
N_O_THIN = 32
"""Default outer order n_o of the near rule for cell size / d > CELL_D_SWITCH (Sec. 5.6
step 6; the switch confirmed by D96). Overridden by `orders["n_o_thin"]`.

Implements: AD-127a
Decision: D55, D96
"""
N_U_THIN = 24
"""Default angular order n_u of the near rule for cell size / d > CELL_D_SWITCH (Sec. 5.6
step 6; D96). Overridden by `orders["n_u_thin"]`.

Implements: AD-127a
Decision: D55, D96
"""
CELL_D_SWITCH = 20
"""Cell size / d above which the near rule takes N_O_THIN, N_U_THIN (Sec. 5.6 step 6; d to any
interface or end plane, D96; cell size and d of a pair by D97).

Implements: AD-127a
Decision: D55, D96
"""
CELL_D_REPORT = 300
"""Cell size / d above which a near pair is reported (outside the measured range), not refused
(Sec. 5.6 step 6; D24).

Implements: AD-127a
Decision: D55
"""
RADIAL_FIRST_CUT = 2
"""First cut of the graded radial rule, in units of d: [0, R_max] is cut at
RADIAL_FIRST_CUT d RADIAL_RATIO^k, k = 0, 1, ..., while the cut lies below R_max (Sec. 5.6
step 6).

Implements: AD-127a
Decision: D55
"""
RADIAL_RATIO = 4
"""Ratio of consecutive cuts of the graded radial rule (Sec. 5.6 step 6).

Implements: AD-127a
Decision: D55
"""
NEAR_WEIGHTS = "per_weight"
"""Default form of the near pass (`orders` entry "near_weights"; mom-assembly.md Sec. 5.6
'Sharing within a cell pair', 'Ray moments'): "per_weight" forms each integral by the
operations of its evaluation alone; "ray_moments" uses two moments per ray and kind (another
summation order, D118). Every call in pymom uses the default until a benchmark decides
otherwise (Q312).

Implements: AD-127a
Decision: D117
"""
PAIR_TOL = 1.0e-8
"""Default tolerance eps of the border rule, relative to the self term of the larger cell
(mom-assembly.md Sec. 5.6 'Border rule' d, e): it sets the node number of every segment.
Overridden by `orders["pair_tol"]` (user accuracy control).

Implements: AD-127b
Decision: D136
"""
PAIR_TOL_RANGE = (1.0e-12, 1.0e-2)
"""The values `orders["pair_tol"]` may take, both ends included (rounding below, meaningless
above; Sec. 5.6 'Border rule').

Implements: AD-127b
Decision: D136
"""
N_EXTRA = 1
"""Gauss-Legendre points added to the node number of the formula on every panel of the border
rule (Sec. 5.6 'Border rule' e; without it the error reached 78 eps).

Implements: AD-127b
Decision: D136
"""
N_MIN = 2
"""Smallest node number of a panel of the border rule before N_EXTRA is added (Sec. 5.6 'Border
rule' e).

Implements: AD-127b
Decision: D136
"""
N_MAX_BORDER = 40
"""Largest node number of a panel of the border rule before N_EXTRA is added (N_MAX of Sec. 5.6
'Border rule' e; `tables.N_MAX` is the largest degree of a table piece).

Implements: AD-127b
Decision: D136
"""
U_MAX = 6
"""Largest length of a panel of the border rule in tau, t = |d| sinh tau (Sec. 5.6 'Border rule'
e).

Implements: AD-127b
Decision: D136
"""
BORDER_DROP = 0.1
"""A segment of the border rule whose size A is below BORDER_DROP eps is left out (Sec. 5.6
'Border rule' e).

Implements: AD-127b
Decision: D136
"""
SEGMENT_TOL = 1.0e-12
"""A segment of the border rule with |d| <= SEGMENT_TOL times the longest side of the two cells,
and a parallel piece not longer than that, is left out (Sec. 5.6 'Border rule' b).

Implements: AD-127b
Decision: D136
"""
RHO_CLIP = 1.0e-12
"""A distance of the border rule above the rho_max of the kernel by at most RHO_CLIP (relative;
rounding) is taken as rho_max; more is a RuntimeError (Sec. 5.6 'Border rule' f).

Implements: AD-127b
Decision: D136
"""
BORDER_GAP = 1.0
"""Range of the border rule: two rectangles whose gap (3-D distance) is at most BORDER_GAP times
the larger cell diameter (a tie, within _TIE, included) take it, touching or not (Sec. 5.6 'Which
rule').

Implements: AD-127b
Decision: D135
"""
PAIR_RULE = "border"
"""Default rule of the close cell pairs (`orders` entry "pair_rule"; Sec. 5.6 'Which rule',
`_rule_of`): "border" the border rule within BORDER_GAP diameters and the far rule beyond,
"product" the far and the near rule of Sec. 5.6 steps 5, 6 by the position of the pair.

Implements: AD-127b
Decision: D135
"""
FAR_RULE = "moments"
"""Default far rule of two rectangles (`orders` entry "far_rule"; mom-assembly.md Sec. 5.6 'Few
distances', 'Which far rule', `_far_rule_of`): "moments" the few distances, "product" the product
rule of step 5.

Implements: AD-127c
Decision: D152
"""
FAR_TOL = 1.0e-9
"""Default tolerance of the few distances, relative to the largest integral of the cell pair and
kind (Sec. 5.6 'Few distances' a): it sets the numbers of points m_x, m_y. Overridden by
`orders["far_tol"]` (user accuracy control).

Implements: AD-127c
Decision: D152
"""
FAR_TOL_RANGE = (1.0e-12, 1.0e-2)
"""The values `orders["far_tol"]` may take, both ends included.

Implements: AD-127c
Decision: D152
"""
FAR_C = 5
"""Constant of the first term, FAR_C m^(-2) r^(-m), of the law for the number of points m of an axis
(Sec. 5.6 'Few distances' a; derivation far-difference.md (4)): the distance to the singular point
of the kernel. A fit.

Implements: AD-127c
Decision: D152
"""
FAR_WAVE_C = 10
"""Constant of the second term, FAR_WAVE_C (k h/FAR_WAVE_D)^m / m!, of the same law: the wave
e^(-jkR). A fit.

Implements: AD-127c
Decision: D152
"""
FAR_WAVE_D = 4
"""Divisor of k h in the second term of the same law. A fit.

Implements: AD-127c
Decision: D152
"""
N_MIN_FAR = 2
"""Smallest number of points of an axis of the few distances (Sec. 5.6 'Few distances' a).

Implements: AD-127c
Decision: D152
"""
N_MAX_FAR = 40
"""Largest number of points of an axis of the few distances, taken also where the law asks for more
(Sec. 5.6 'Few distances' a).

Implements: AD-127c
Decision: D152
"""
N_B = 6
"""Default n_b of `b_element`: n_b x n_b Gauss-Legendre points on each cell of the rooftop
(mom-assembly.md Sec. 5.6 step 7; Q189; exact for a field polynomial of degree <= 10 along the
current). Overridden by the argument `n_b`.

Implements: AD-130
Decision: D99
"""
CELLS_PER_WAVELENGTH = 10
"""Threshold of the lambda_g report of `z_matrix`: a level is reported when a cell side
exceeds lambda_g / CELLS_PER_WAVELENGTH (mom-assembly.md Sec. 5.1, AD-p184; Q190). A report
threshold, not an input.

Implements: AD-126
Decision: D100
"""
GRID = 10**9
"""Default grid of a mesh: the lateral cell coordinates lie on an integer grid of GRID steps per
metre (unit 1 nm; conventions Sec. 2, Q242 (a), Q298). A coordinate v is stored as the integer
k = round(v GRID) (ties to even) and used in metres as k / GRID. The default of `Mesh(grid=)`
and of the `grid` arguments of `pymom.deembed` (`feed_line_cells`, `standard_mesh`,
`check_line_mesh`, `calibrate`); recorded where a run uses another grid (D50).

Implements: AD-123a
Decision: D114
"""

CELL_TYPES = ("rectangle",)
"""The cell types of a mesh; the code of a type is its index (`Mesh.cell_type`, the index into
`Mesh.blocks`). Later types are appended, never inserted (WP-11a "triangle", WP-11b polygons,
rung 7 vertical cells; AD-123a, Q240 (a))."""
EDGE_TYPES = ("inner", "open", "port_half", "vertical_junction", "magnetic", "symmetry_wall")
"""The type tags of an edge record; the code of a tag is its index (`Mesh.edge_type`). Fixed
(AD-123a, Q240 (a)): rung 6 creates "inner" (a full side shared by two cells on one level) and
"open" (every other side) only; the other four are reserved ("magnetic" although slots are
parked, Q246)."""

WEIGHTS = ("1", "+x", "-x", "+y", "-y")
"""The weights t of a cell-pair integral (WP-06c Sec. 4.1): constant 1, rising from 0 at the low
edge to 1 at the high edge in x or y, or falling (Sec. 5.6 step 1)."""
NEAR_WEIGHTS_FORMS = ("per_weight", "ray_moments")
"""The values of the `orders` entry "near_weights" (D117)."""
PAIR_RULES = ("border", "product")
"""The values of the `orders` entry "pair_rule" (Sec. 5.6 'Which rule').

Implements: AD-127b
Decision: D135
"""
FAR_RULES = ("moments", "product")
"""The values of the `orders` entry "far_rule" (Sec. 5.6 'Few distances', 'Which far rule').

Implements: AD-127c
Decision: D152
"""
ORDER_KEYS = ("n_f_close", "n_f", "n_o", "n_u", "n_r", "n_o_thin", "n_u_thin", "near_weights",
              "pair_rule", "pair_tol", "far_rule", "far_tol")
"""The keys of the `orders` argument (the settings of Sec. 5, in lower case; "near_weights"
takes a value of NEAR_WEIGHTS_FORMS, "pair_rule" one of PAIR_RULES, "far_rule" one of FAR_RULES,
"pair_tol" a real number within PAIR_TOL_RANGE, "far_tol" one within FAR_TOL_RANGE, the others
integers >= 1)."""
_NEAR_RULE_KEYS = ("n_o", "n_u", "n_r", "n_o_thin", "n_u_thin", "near_weights")
"""The `orders` keys of the near rule of the product rule (Sec. 5.6 step 6): without effect in the
border rule, so refused together with it (Sec. 5.6 'Which rule', D135). Serves
`cell_pair_integral`, `a_element`, `v_element`, `z_matrix` through `_check_orders`,
`_rule_of`."""
_FAR_ORDER_KEYS = ("n_f_close", "n_f")
"""The `orders` keys of the product rule for far pairs (Sec. 5.6 step 5): given without "far_rule"
they choose it ('Which far rule' (iii)); without effect in the few distances, so refused together
with them. Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix` through
`_check_orders`, `_far_rule_of`."""
_FAR_BLOCK = 32768
"""The most distances in one array of the far rules (Sec. 5.6 step 5, 'Few distances'): of as many
cell pairs as fit (`_far_block`: 128 pairs for n_f = 4; `_far_moments`: 910 for 6 x 6 points), or of
one pair, in the product rule then in whole observation nodes and at least one node (n_f <= 13 is
one look-up per cell pair and kind). Also the most nodes in one array of the weights of the few
distances (`_axis_rules`). It limits the memory (n_f = 40 has 2.56 million distances) and keeps the
arrays in the cache; it does not set accuracy: no value depends on it. Serves `cell_pair_integral`,
`a_element`, `v_element`, `z_matrix`, and `pymom.ports.b_filament`, `pymom.ports.port_impedance`,
which read it at each call.

Decision: D150
"""
_BORDER_BLOCK = 64
"""The most cell pairs in one array of the border rule (Sec. 5.6 'Border rule' h) in the matrix
fill: with up to about 400 nodes per pair and 36 numbers per node, arrays of at most about 7 MB. It
sets the memory and the time of a fill, not its accuracy: no digit depends on it. Serves
`z_matrix`, which reads it at each call.

Decision: D153
"""
_CELL_BLOCK = 64
"""The number of cells whose pairs with all later cells the matrix fill computes at once (Sec. 5.6
'Fill by blocks of cells'), and the number of rows in which C = F + F^T is formed. It sets the
memory and the time of a fill, not its accuracy. Serves `z_matrix`, which reads it at each call.

Decision: D150
"""
_TIE = 1.0e-12
"""The relative margin of a comparison with a limit between two rules (Sec. 5.6 'Which rule'): a gap
at most (1 + _TIE) times BORDER_GAP or FAR_CLOSE_DIAMETERS diameters belongs to the closer range, so
that a pair exactly on the limit, common on regular grids, does so whatever the rounding of its gap
(`_within`). In the fill also the margin of a distance next to the end of a piece of a kernel table
(`_far_groups`; no digit depends on it). Serves `cell_pair_integral`, `a_element`, `v_element`,
`z_matrix`, and `pymom.ports.b_filament`, `pymom.ports.port_impedance`.

Decision: D150
"""
_KERNEL_ATTRIBUTES = ("kind", "same_level", "c_s", "rho_max")
"""Data attributes of a kernel object (the interface of `tables.KernelTable`). Serves
`cell_pair_integral`, `a_element`, `v_element` through `_check_kernel`."""
_KERNEL_METHODS = ("regular", "value", "regular_array", "value_array", "repeated_integrals")
"""Methods of a kernel object (the interface of `tables.KernelTable`). Serves
`cell_pair_integral`, `a_element`, `v_element` through `_check_kernel`."""


# =========================================================================== mesh


def _cell(name, cell):
    """A cell (x0, y0, x1, y1, z) checked: five finite real numbers (`_checks.real`), x0 < x1,
    y0 < y1; returned as a tuple of floats. Serves `Mesh` and `cell_pair_integral`."""
    try:
        items = tuple(cell)
    except TypeError:
        raise ValueError(f"{name} must be a sequence (x0, y0, x1, y1, z), got {cell!r}") from None
    if len(items) != 5:
        raise ValueError(f"{name} must have five entries (x0, y0, x1, y1, z), got {cell!r}")
    x0, y0, x1, y1, z = (_checks.real(f"{name}[{k}]", v) for k, v in enumerate(items))
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"{name} is degenerate: need x0 < x1 and y0 < y1, got {cell!r}")
    return (x0, y0, x1, y1, z)


def _check_grid(grid):
    """The grid G of a mesh checked: an integer 1 ... 2**53, in steps per metre (D114;
    `_checks.integer`, so a bool, a float or a string is refused); returned as an `int`.

    Serves `Mesh`, and `pymom.deembed.feed_line_cells`, `standard_mesh`, `check_line_mesh`,
    `calibrate` (their `grid` argument), and `pymomview.results.read_results` (the `grid` of a
    results file, RF Sec. 4 rule 5).
    """
    value = _checks.integer("grid", grid, 1)
    if value > 2**53:
        raise ValueError(f"grid must be an integer 1 ... 2**53 (steps per metre, D114), got "
                         f"{grid!r}")
    return value


def _on_grid(name, v, grid):
    """A lateral coordinate v (m) put on the grid of `grid` steps per metre (conventions Sec. 2,
    D114, Q297 (a)): s = v * grid; |s| < 2**51, else ValueError naming `name`, v and the grid
    range (below 2**51 the round trip k -> k / grid -> k is lossless, D114); k = round(s)
    (Python `round`: ties to even, an `int`); the value in metres is k / grid (true division of
    two ints, correctly rounded, so a coordinate with at most log10(grid) decimals keeps its
    float; -0.0 becomes 0.0). Returns (k, k / grid). Trusts v (a finite float) and grid (an
    `int` from `_check_grid`).

    Serves `Mesh` (each lateral cell coordinate), `pymom.ports.b_filament`,
    `pymom.ports.port_impedance` and `pymom.deembed.deembed` (the port point, through
    `pymom.ports._feed_area`), and `pymom.deembed.feed_line_cells` (and through it
    `check_feed_line`, `coupling_report`, `deembed`).
    """
    s = v * grid
    if not abs(s) < 2**51:
        raise ValueError(f"{name} = {v!r} lies beyond the grid range: |v * grid| must be < 2**51 "
                         f"(grid = {grid} steps per metre, D114)")
    k = round(s)
    return k, k / grid


@dataclass(frozen=True, eq=False)
class CellBlock:
    """The cells of one cell type of a mesh, at the stride of that type (Q225: no padding).

    Implements: AD-123a

    cell_type : the index into `CELL_TYPES`
    cells     : int64 (n,), the global indices of the block's cells, ascending (Q301 (a))
    vertices  : int64 (n, m, 2), the grid integers (Q227) of the m vertices of each cell,
                counter-clockwise starting at the vertex (x0, y0); m = 4 for a rectangle:
                ((ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1))
    edges     : int64 (n, m), the global edge of local edge l, which joins vertex l and vertex
                l + 1 (mod m) (mom-assembly.md Sec. 5.2 "Half functions"; on a rectangle 0
                bottom, 1 right, 2 top, 3 left)
    signs     : int8 (n, m), sigma = +1 if the edge's normal (`Mesh.edge_normal`) points out of
                the cell, -1 if into it (on a rectangle (-1, +1, +1, -1))

    The arrays are read-only. Built by `Mesh`.
    """

    cell_type: int
    cells: np.ndarray
    vertices: np.ndarray
    edges: np.ndarray
    signs: np.ndarray


def _read_only(array):
    """`array` with `flags.writeable` set to False, returned. Serves `Mesh`."""
    array.flags.writeable = False
    return array


_RECT_SIDES = (("y", 0), ("x", 1), ("y", 1), ("x", 0))
"""The local edges l = 0 ... 3 of a rectangle as (normal axis, end): the side with a normal
along x or y at the low end (0: x0 or y0) or the high end (1: x1 or y1) of the cell. Counter-
clockwise from the vertex (x0, y0): 0 bottom, 1 right, 2 top, 3 left; local edge l joins vertex
l and vertex l + 1 (mod 4) (mom-assembly.md Sec. 5.2 "Half functions", AD-123a). The one place
that numbers the sides of a rectangle. Serves `Mesh`."""


@dataclass(frozen=True)
class Mesh:
    """A mesh of axis-parallel rectangular cells on an integer grid, its edge records and its
    list of rooftops.

    Implements: AD-123a
    Decision: D40, D42, D114

    Constructed as `Mesh(cells, *, grid=GRID)`. The views `cells`, `rooftops`, `n_x` keep their
    meaning (Q296 (a)); the edge records and blocks are the structure later packages build on.

    cells    : sequence of cells (x0, y0, x1, y1, z) in m, x0 < x1, y0 < y1; the index of a
               cell is its position (Q241 (c)). Stored as a tuple of float tuples with each
               lateral coordinate put on the grid (`_on_grid`: k = round(v grid), ties to
               even, value k / grid); z as given (not on the grid)
    grid     : the grid in steps per metre, an integer 1 ... 2**53 (keyword-only; default
               `GRID`, D114)
    rooftops : edge i for i < N as (plus, minus, axis): the cell indices of S_i^+, S_i^- and
               axis "x" or "y" (normal (1, 0) or (0, 1)); S_i^+ the cell whose right or top
               side the edge is (D42: T_i points from S_i^+ into S_i^-). x-directed first,
               ordered by (level, y0 of the side, x of the side), then y-directed ordered by
               (level, x0 of the side, y of the side) (AD-123: i = 1 ... N_x x-directed; index
               i - 1)
    n_x      : the number N_x of inner edges with normal along x
    levels   : the distinct z of the cells, ascending (tuple of floats)
    cell_level, cell_type, cell_row : int64 (P,), int8 (P,), int64 (P,): per cell the index
               into `levels`, into `CELL_TYPES` (all 0: rectangles) and its row in
               `blocks[cell_type]` (Q301 (a))
    blocks   : tuple of `CellBlock`, one per entry of `CELL_TYPES` (index = type code; a type
               without cells has a block of 0 rows)
    edge_cells   : int64 (E, 2), (S^+, S^-) of an inner edge, (cell, -1) of an open edge
    edge_local   : int64 (E, 2), the local edge index of the edge in edge_cells[e, 0] and in
                   edge_cells[e, 1] (-1 for the second entry of an open edge)
    edge_type    : int8 (E,), the index into `EDGE_TYPES` (0 inner, 1 open here)
    edge_length  : float64 (E,), (k_high - k_low) / grid, m (axis-parallel edges)
    edge_normal  : float64 (E, 2), the unit normal: (1.0, 0.0) or (0.0, 1.0)
    edge_unknown : int64 (E,), the unknown index: e for an inner edge, -1 otherwise (Q300 (a))

    Every side of every cell is one edge record. Orientation (Q241 (a)): the normal of a side
    along y is (1, 0), of a side along x (0, 1); S^+ of an inner edge is the cell the normal
    points out of. Order (Q300 (a)): the inner edges first (edge i = unknown i), then the open
    edges; each group by the key (0, level index, iy of the low end, ix of the side) for an x
    normal, then (1, level index, ix of the low end, iy of the side) for a y normal. Conformity
    is decided on the grid integers (Q182). The arrays are read-only and hold nothing that
    depends on frequency (Q243 (a)). Equality and hash: from cells, grid, rooftops, n_x.

    Raises ValueError for: grid not an integer 1 ... 2**53 (bool, float included); a cell that
    is not five finite real numbers, or with x0 >= x1 or y0 >= y1; a lateral coordinate v with
    |v grid| >= 2**51 (the grid range, D114); a cell degenerate on the grid (x0 and x1, or y0
    and y1, on one grid integer); two cells on one level that overlap (interiors intersect),
    or that touch along part of a side only (a contact of positive length that is not a full
    side of both).
    """

    cells: tuple
    grid: int = field(default=GRID, kw_only=True)
    rooftops: tuple = field(init=False)
    n_x: int = field(init=False)
    levels: tuple = field(init=False, compare=False, repr=False)
    cell_level: np.ndarray = field(init=False, compare=False, repr=False)
    cell_type: np.ndarray = field(init=False, compare=False, repr=False)
    cell_row: np.ndarray = field(init=False, compare=False, repr=False)
    blocks: tuple = field(init=False, compare=False, repr=False)
    edge_cells: np.ndarray = field(init=False, compare=False, repr=False)
    edge_local: np.ndarray = field(init=False, compare=False, repr=False)
    edge_type: np.ndarray = field(init=False, compare=False, repr=False)
    edge_length: np.ndarray = field(init=False, compare=False, repr=False)
    edge_normal: np.ndarray = field(init=False, compare=False, repr=False)
    edge_unknown: np.ndarray = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        grid = _check_grid(self.grid)
        try:
            given = tuple(self.cells)
        except TypeError:
            raise ValueError(f"cells must be a sequence of cells, got {self.cells!r}") from None
        checked = tuple(_cell(f"cells[{k}]", c) for k, c in enumerate(given))
        # snap (Q297 (a)): the grid integers of each cell and its coordinates in metres
        ints = []
        cells = []
        for k, c in enumerate(checked):
            snapped = [_on_grid(f"cells[{k}][{n}]", c[n], grid) for n in range(4)]
            ix0, iy0, ix1, iy1 = (s[0] for s in snapped)
            if not (ix0 < ix1 and iy0 < iy1):
                raise ValueError(f"cells[{k}] is degenerate on the grid of {grid} steps per "
                                 f"metre (unit {1 / grid!r} m, D114): {given[k]!r}")
            ints.append((ix0, iy0, ix1, iy1))
            cells.append(tuple(s[1] for s in snapped) + (c[4],))
        cells = tuple(cells)
        levels = tuple(sorted({c[4] for c in cells}))
        level_of = {z: n for n, z in enumerate(levels)}
        cell_level = [level_of[c[4]] for c in cells]
        count = len(cells)
        cell_type = [CELL_TYPES.index("rectangle")] * count
        cell_row = list(range(count))
        edges, n_inner = _edge_records(cells, ints, cell_level, len(levels))
        # the records and the rectangle block (signs: +1 where the normal points out of the
        # cell; on an inner edge that is S^+, on an open edge the side at the high end)
        block_edges = np.full((count, 4), -1, dtype=np.int64)
        block_signs = np.zeros((count, 4), dtype=np.int8)
        edge_type, edge_length, edge_normal = [], [], []
        for e, (c0, l0, c1, l1) in enumerate(edges):
            block_edges[cell_row[c0], l0] = e
            axis, end = _RECT_SIDES[l0]
            if c1 >= 0:
                block_edges[cell_row[c1], l1] = e
                block_signs[cell_row[c0], l0] = 1
                block_signs[cell_row[c1], l1] = -1
                edge_type.append(EDGE_TYPES.index("inner"))
            else:
                block_signs[cell_row[c0], l0] = 1 if end == 1 else -1
                edge_type.append(EDGE_TYPES.index("open"))
            ix0, iy0, ix1, iy1 = ints[c0]
            if axis == "x":
                edge_length.append((iy1 - iy0) / grid)
                edge_normal.append((1.0, 0.0))
            else:
                edge_length.append((ix1 - ix0) / grid)
                edge_normal.append((0.0, 1.0))
        block = CellBlock(
            CELL_TYPES.index("rectangle"),
            _read_only(np.array([k for k in range(count) if cell_type[k] == 0], dtype=np.int64)),
            _read_only(np.array([_rect_vertices(*v) for v in ints],
                                dtype=np.int64).reshape((count, 4, 2))),
            _read_only(block_edges), _read_only(block_signs))
        rooftops = tuple((c0, c1, _RECT_SIDES[l0][0]) for c0, l0, c1, _ in edges[:n_inner])
        values = {
            "cells": cells,
            "grid": grid,
            "rooftops": rooftops,
            "n_x": sum(1 for r in rooftops if r[2] == "x"),
            "levels": levels,
            "cell_level": np.array(cell_level, dtype=np.int64),
            "cell_type": np.array(cell_type, dtype=np.int8),
            "cell_row": np.array(cell_row, dtype=np.int64),
            "blocks": (block,),
            "edge_cells": np.array([(c0, c1) for c0, _, c1, _ in edges],
                                   dtype=np.int64).reshape((-1, 2)),
            "edge_local": np.array([(l0, l1) for _, l0, _, l1 in edges],
                                   dtype=np.int64).reshape((-1, 2)),
            "edge_type": np.array(edge_type, dtype=np.int8),
            "edge_length": np.array(edge_length, dtype=np.float64),
            "edge_normal": np.array(edge_normal, dtype=np.float64).reshape((-1, 2)),
            "edge_unknown": np.array([e if e < n_inner else -1 for e in range(len(edges))],
                                     dtype=np.int64),
        }
        for name, value in values.items():
            if isinstance(value, np.ndarray):
                _read_only(value)
            object.__setattr__(self, name, value)


def _rect_vertices(ix0, iy0, ix1, iy1):
    """The four vertices of a rectangle (grid integers) in the order of its local edges: vertex
    l is the corner where local edge l - 1 meets local edge l (`_RECT_SIDES`), so that local
    edge l joins vertex l and vertex l + 1: ((ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1)).
    Serves `Mesh`."""
    ends = {"x": (ix0, ix1), "y": (iy0, iy1)}
    vertices = []
    for l in range(4):
        corner = {}
        for axis, end in (_RECT_SIDES[l - 1], _RECT_SIDES[l]):
            corner[axis] = ends[axis][end]
        vertices.append((corner["x"], corner["y"]))
    return tuple(vertices)


def _inner_edge(cells, ints, ka, kb):
    """The inner edge of two cells on one level, or None if they share no full side.

    Serves `Mesh` (through `_edge_records`). Decided on the grid integers ints[k] = (ix0, iy0,
    ix1, iy1) (Q182, D114); `cells` (the metre tuples) only name the cells in a message.
    Returns (low, high, axis): the cell whose side at its high end (x1 or y1) the edge is, the
    cell whose side at its low end it is, and the axis of the normal ("x" for a side along y).
    Raises ValueError for an overlap or a contact along part of a side (Q182).
    """
    ax0, ay0, ax1, ay1 = ints[ka]
    bx0, by0, bx1, by1 = ints[kb]
    if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
        raise ValueError(f"cells {ka} and {kb} overlap: {cells[ka]!r}, {cells[kb]!r}")
    if ax1 == bx0 or bx1 == ax0:
        if max(ay0, by0) < min(ay1, by1):
            if not (ay0 == by0 and ay1 == by1):
                raise ValueError(f"cells {ka} and {kb} touch along part of a side only "
                                 f"(non-conforming, Q182): {cells[ka]!r}, {cells[kb]!r}")
            low, high = (ka, kb) if ax1 == bx0 else (kb, ka)
            return low, high, "x"
    if ay1 == by0 or by1 == ay0:
        if max(ax0, bx0) < min(ax1, bx1):
            if not (ax0 == bx0 and ax1 == bx1):
                raise ValueError(f"cells {ka} and {kb} touch along part of a side only "
                                 f"(non-conforming, Q182): {cells[ka]!r}, {cells[kb]!r}")
            low, high = (ka, kb) if ay1 == by0 else (kb, ka)
            return low, high, "y"
    return None


def _near_pairs(ints, group):
    """The pairs (ka, kb), ka < kb, of the cells `group` (indices into `ints`, one level) whose
    closed rectangles meet, sorted.

    Serves `Mesh` (through `_edge_records`). Decided on the grid integers ints[k] = (ix0, iy0,
    ix1, iy1), equality included: cells that overlap, touch along a side or part of it, or
    meet in a corner only are pairs. The cells are taken in the order of ix0; each is compared
    with the cells that begin before or at its start and have not ended before it. A long cell
    stays among these while shorter ones pass (at worst all pairs are compared). The result is
    sorted, so its order is that of a double loop over an ascending `group`, and the first
    fault `_edge_records` finds does not depend on the order used here.
    """
    pairs = []
    reaching = []  # the cells taken so far that have not ended before the start of this one
    for k in sorted(group, key=lambda n: ints[n][0]):
        ix0, iy0, _, iy1 = ints[k]
        reaching = [n for n in reaching if ints[n][2] >= ix0]
        for n in reaching:
            if ints[n][1] <= iy1 and iy0 <= ints[n][3]:
                pairs.append((min(n, k), max(n, k)))
        reaching.append(k)
    return sorted(pairs)


def _side_key(ints, level, k, l):
    """The order key of local edge l of cell k (Q300 (a), mom-assembly.md Sec. 5.2): (0, level
    index, iy of the low end, ix of the side) for an x normal, (1, level index, ix of the low
    end, iy of the side) for a y normal (`_RECT_SIDES`). Serves `Mesh` (through
    `_edge_records`)."""
    ix0, iy0, ix1, iy1 = ints[k]
    axis, end = _RECT_SIDES[l]
    if axis == "x":
        return (0, level, iy0, (ix0, ix1)[end])
    return (1, level, ix0, (iy0, iy1)[end])


def _edge_records(cells, ints, cell_level, count_levels):
    """The edge records of a rectangle mesh, in their order, and the number of inner edges.

    Serves `Mesh`. Conformity (Q182) per level, levels ascending, the pairs (ka < kb) of a
    level in input order (`_inner_edge`), only those whose closed rectangles meet
    (`_near_pairs`): the others share no side and break no rule. A full side shared by two
    cells is an inner edge, every other side of a cell an open edge (AD-123a). Orientation
    (Q241 (a), D42): S^+ of an inner edge is the cell whose side at its high end the edge is
    (the normal (1, 0) or (0, 1) points out of it). Order (Q300 (a)): the inner edges first,
    then the open edges, each group sorted by `_side_key` (of the S^+ side for an inner edge;
    keys are unique on a conforming mesh). Returns (edges, n_inner), edges a list of (cell_0,
    local_0, cell_1, local_1): (S^+, l^+, S^-, l^-) of an inner edge, (cell, l, -1, -1) of an
    open edge.
    """
    members = [[] for _ in range(count_levels)]
    for k, level in enumerate(cell_level):
        members[level].append(k)
    inner = []
    shared = set()
    for group in members:
        for ka, kb in _near_pairs(ints, group):
            contact = _inner_edge(cells, ints, ka, kb)
            if contact is None:
                continue
            low, high, axis = contact
            edge = (low, _RECT_SIDES.index((axis, 1)), high, _RECT_SIDES.index((axis, 0)))
            inner.append((_side_key(ints, cell_level[low], low, edge[1]), edge))
            shared.update(((edge[0], edge[1]), (edge[2], edge[3])))
    outer = []
    for k in range(len(ints)):
        for l in range(4):
            if (k, l) not in shared:
                outer.append((_side_key(ints, cell_level[k], k, l), (k, l, -1, -1)))
    inner.sort()
    outer.sort()
    edges = [edge for _, edge in inner] + [edge for _, edge in outer]
    return edges, len(inner)


_RECT_HALF = (
    ("y", "-y", -1.0),  # 0 bottom
    ("x", "+x", 1.0),  # 1 right
    ("y", "+y", 1.0),  # 2 top
    ("x", "-x", -1.0),  # 3 left
)
"""The half function t_l of local edge l of a rectangle (mom-assembly.md Sec. 5.2 "Half
functions"; D36, D42) as (axis of the current, weight, outward sign o(l)): t_l = o(l) e_axis
weight / |e_l|, |e_l| the side length = the width w across the current, the weight one of
`WEIGHTS` (rising towards e_l). The basis function of inner edge i is sigma t_l on each of its
cells (sigma from the block `signs`), with the direction factor sigma o(l) along e_axis. Local
edges as `_RECT_SIDES` (0 bottom, 1 right, 2 top, 3 left). Serves `z_matrix`, `a_element`,
`v_element`, `l_element`, `b_element`, `current_density`, `cell_currents`."""


def _halves(mesh, i):
    """The two half functions of basis function i, read from the edge records: ((S_i^+, l_i^+,
    sigma), (S_i^-, l_i^-, sigma)), the cells from `edge_cells[i]`, the local edges from
    `edge_local[i]` (edge i = unknown i, Q300 (a)) and sigma (a float, +1.0 or -1.0) from the
    block `signs` of each cell, row `cell_row[c]` of `blocks[cell_type[c]]` (Q301 (a)), not set
    by position. Trusts i (an inner edge). Serves `a_element`, `v_element`, `l_element`,
    `b_element`, `z_matrix`."""
    halves = []
    for k in range(2):
        cell = int(mesh.edge_cells[i, k])
        local = int(mesh.edge_local[i, k])
        block = mesh.blocks[mesh.cell_type[cell]]
        sigma = float(block.signs[mesh.cell_row[cell], local])
        halves.append((cell, local, sigma))
    return tuple(halves)


def _half(half):
    """(axis, weight, direction factor sigma o(l)) of a half function (cell, local edge l,
    sigma) on a rectangle, from `_RECT_HALF` (mom-assembly.md Sec. 5.2 "Half functions"); the
    direction factor is exactly +1.0 or -1.0 (+1.0 on both cells of every inner edge of a
    rectangle). Serves `a_element`, `l_element`, `b_element`, `z_matrix`, `current_density`,
    `cell_currents`."""
    _, local, sigma = half
    axis, weight, outward = _RECT_HALF[local]
    return axis, weight, sigma * outward


def _check_mesh(mesh):
    """Raise ValueError unless `mesh` is a `Mesh`. Serves `rooftop`, `charge_doublet`,
    `a_element`, `v_element`, `l_element`, `b_element`, `mesh_kernels`, `z_matrix`,
    `current_density`, `cell_currents`, and
    `pymom.ports.port_kernels`, `pymom.ports.b_filament`, `pymom.ports.port_impedance`,
    `pymom.sweep.frequency_sweep`."""
    if not isinstance(mesh, Mesh):
        raise ValueError(f"mesh must be a pymom.mom.Mesh, got {mesh!r}")


def _index(mesh, name, i):
    """A rooftop index checked: an integer 0 <= i < N (`_checks.integer` and a range check).
    Serves `rooftop`, `charge_doublet`, `a_element`, `v_element`, `l_element`, `b_element`."""
    i = _checks.integer(name, i, 0)
    if i >= len(mesh.rooftops):
        raise ValueError(f"{name} must be < N = {len(mesh.rooftops)}, got {i!r}")
    return i


def _inside_closed(cell, x, y):
    """(x, y) in the closed rectangle of the cell. Serves `rooftop`, `charge_doublet`, and
    `pymom.ports.b_filament`, `pymom.ports.port_impedance` (the feed area, D61)."""
    return cell[0] <= x <= cell[2] and cell[1] <= y <= cell[3]


def _inside_open(cell, x, y):
    """(x, y) in the open rectangle of the cell. Serves `charge_doublet`."""
    return cell[0] < x < cell[2] and cell[1] < y < cell[3]


def rooftop(mesh, i, x, y):
    """The rooftop T_i at (x, y) on the level of rooftop i.

    Implements: AD-123
    Decision: D36, D42

    mom-assembly.md Sec. 5.6 step 1: on a cell p of length a_p along e_i and width w across
    it, with xi the coordinate along e_i measured from the upstream edge of the cell (the
    outer edge of S_i^+, the common edge of S_i^-): T_i = e_i xi / (a_p w) on S_i^+ and
    e_i (a_p - xi) / (a_p w) on S_i^-, zero outside S_i (closed cells). On the common edge
    both forms give the peak 1/w (D36: the coefficient is the current in A through the edge).

    mesh : `Mesh`
    i    : rooftop index, integer 0 <= i < N
    x, y : point, m, finite real
    Returns (T_x, T_y), floats, 1/m.

    Raises ValueError for: mesh not a `Mesh`; i not an integer in 0 ... N - 1; x or y not a
    finite real number.
    """
    _check_mesh(mesh)
    i = _index(mesh, "i", i)
    x = _checks.real("x", x)
    y = _checks.real("y", y)
    plus, minus, axis = mesh.rooftops[i]
    cp = mesh.cells[plus]
    cm = mesh.cells[minus]
    if axis == "x":
        along, lo, hi, width = x, 0, 2, cp[3] - cp[1]
    else:
        along, lo, hi, width = y, 1, 3, cp[2] - cp[0]
    if _inside_closed(cp, x, y):
        a_p = cp[hi] - cp[lo]
        t = (along - cp[lo]) / (a_p * width)
    elif _inside_closed(cm, x, y):
        a_p = cm[hi] - cm[lo]
        t = (a_p - (along - cm[lo])) / (a_p * width)
    else:
        t = 0.0
    return (t, 0.0) if axis == "x" else (0.0, t)


def charge_doublet(mesh, i, x, y, omega):
    """The charge function Pi_i = -div T_i / (j omega) at (x, y).

    Implements: AD-124
    Decision: D42

    mom-assembly.md Sec. 5.6 step 1: div T_i = sigma / A_p on cell p of S_i, sigma = +1 on
    S_i^+ and -1 on S_i^-, so Pi_i = -sigma / (j omega A_p) inside cell p, 0 outside S_i
    (the pulse doublet of AD-124; D42: j omega Pi_i < 0 on S_i^+).

    mesh  : `Mesh`
    i     : rooftop index, integer 0 <= i < N
    x, y  : point, m, finite real; not on the boundary of S_i^+ or S_i^-
    omega : angular frequency, rad/s, > 0
    Returns a complex, 1/m^2 s.

    Raises ValueError for: mesh not a `Mesh`; i not an integer in 0 ... N - 1; x or y not a
    finite real number; omega not a finite real number > 0; a point on the common edge or the
    outer border of S_i (Pi_i is not defined there; never needed, the elements integrate cell
    by cell).
    """
    _check_mesh(mesh)
    i = _index(mesh, "i", i)
    x = _checks.real("x", x)
    y = _checks.real("y", y)
    omega = _checks.positive("omega", omega)
    plus, minus, _ = mesh.rooftops[i]
    for cell, sigma in ((mesh.cells[plus], 1.0), (mesh.cells[minus], -1.0)):
        if _inside_open(cell, x, y):
            area = (cell[2] - cell[0]) * (cell[3] - cell[1])
            return -sigma / (1j * omega * area)
    for cell in (mesh.cells[plus], mesh.cells[minus]):
        if _inside_closed(cell, x, y):
            raise ValueError(f"({x!r}, {y!r}) lies on the boundary of a cell of rooftop {i}: "
                             "Pi_i is not defined there")
    return 0j


# ======================================================= current density (WP-V1: AD-124a)


def _check_alpha(mesh, alpha):
    """`alpha` checked: a numeric (int, float or complex; not bool or object) array of shape
    (N,), N the rooftops of the mesh, of finite numbers; returned as a complex NumPy array (a
    copy). Serves `current_density` and `cell_currents` (Q148)."""
    count = len(mesh.rooftops)
    try:
        a = np.asarray(alpha)
    except (TypeError, ValueError) as err:
        raise ValueError(f"alpha must be a numeric array of shape ({count},), got {alpha!r} "
                         f"({err})") from None
    if a.dtype.kind not in "iufc" or a.shape != (count,):
        raise ValueError(f"alpha must be a numeric array of shape ({count},) (N = the rooftops "
                         f"of the mesh), got dtype {a.dtype}, shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("alpha must hold finite numbers (no nan or inf)")
    return np.array(a, dtype=complex)


def _rooftops_of_cells(mesh):
    """For every cell index c, the half functions on c of the rooftops i with c as S_i^+ or
    S_i^-, as (i, local edge l, sigma), ascending in i. Read from the edge records: the local
    edges of c are row `cell_row[c]` of `blocks[cell_type[c]]` (Q301 (a)), the global edge of
    local edge l is `edges[row, l]`, an inner one has the unknown i = `edge_unknown[e]` >= 0,
    and sigma (a float) is `signs[row, l]`. Serves `current_density` and `cell_currents`
    (through `_density`)."""
    of_cell = []
    for c in range(len(mesh.cells)):
        block = mesh.blocks[mesh.cell_type[c]]
        row = mesh.cell_row[c]
        halves = []
        for local in range(block.edges.shape[1]):
            i = int(mesh.edge_unknown[block.edges[row, local]])
            if i >= 0:
                halves.append((i, local, float(block.signs[row, local])))
        halves.sort()
        of_cell.append(halves)
    return of_cell


def _density(mesh, alpha, of_cell, k, x, y):
    """J_s(x, y) = sum_i alpha_i T_i(x, y) evaluated on cell k, inputs already checked (the
    point in the closed rectangle of cell k). Serves `current_density` and `cell_currents`.

    AD-124a convention (one cell): the sum runs over the rooftops having cell k as S_i^+ or
    S_i^-, each once, in ascending index i (sequential sum, x- and y-components apart), with
    T_i restricted to cell k. T_i is written here from its half function on k (it does not call
    `rooftop`): of_cell[k] (`_rooftops_of_cells`) gives (i, local edge l, sigma) from the edge
    records, `_half` the axis, the weight and the direction factor sigma o(l) (`_RECT_HALF`;
    mom-assembly.md Sec. 5.2 "Half functions", Sec. 5.6 step 1): on cell k, of length a_k
    along the axis and width w across it, T_i . e_axis = sigma o(l) d / (a_k w) with d the
    numerator of the weight (`_weight`): the distance of the point from the side of k opposite
    local edge l ("+x": x - x0, "-x": x1 - x, likewise in y).
    """
    cell = mesh.cells[k]
    j_x = 0j
    j_y = 0j
    for i, local, sigma in of_cell[k]:
        axis, weight, direction = _half((k, local, sigma))
        if axis == "x":
            along, lo, hi, width_lo, width_hi = x, 0, 2, 1, 3
        else:
            along, lo, hi, width_lo, width_hi = y, 1, 3, 0, 2
        if weight[0] == "+":
            distance = along - cell[lo]
        else:
            distance = cell[hi] - along
        length = cell[hi] - cell[lo]
        width = cell[width_hi] - cell[width_lo]
        value = alpha[i] * (direction * distance / (length * width))
        if axis == "x":
            j_x += value
        else:
            j_y += value
    return (complex(j_x), complex(j_y))


def current_density(mesh, alpha, z, x, y, *, cell=None):
    """The surface current density J_s = sum_i alpha_i T_i at (x, y) on the level z, evaluated
    on one cell.

    Implements: AD-124a
    Decision: D36, D42

    AD-124 (first sum), with T_i of mom-assembly.md Sec. 5.6 step 1 (D36: peak 1/w, so alpha_i
    is the current in A through the common edge; D42: T_i points from S_i^+ into S_i^-).
    AD-124a convention: J_s is linear on each closed cell and its tangential component may jump
    across a side shared by two cells, so the value is taken on one cell: `cell` if given, else
    the lowest-index cell of level z whose closed rectangle contains (x, y). The sum runs over
    the rooftops having that cell as S_i^+ or S_i^-, each once, in ascending i, with T_i
    restricted to that cell. The normal component on a common side is the same from both
    cells. A point in no closed cell of level z gives (0, 0) (AD-123: zero outside S_i) when
    `cell` is None. T_i is evaluated here; `rooftop` is not called (its test is an independent
    path).

    mesh  : `Mesh`
    alpha : the coefficients alpha_i, shape (N,), A (complex; e.g. a column of
            `pymom.ports.PortImpedance.x` or a combination of them)
    z     : the level, m, finite real
    x, y  : the point, m, finite real
    cell  : None, or the index of the cell to evaluate on: an integer 0 <= cell < number of
            cells, on level z, whose closed rectangle contains (x, y)
    Returns (J_x, J_y), complex, A/m.

    Raises ValueError, before any evaluation, for: mesh not a `Mesh`; alpha not a numeric
    array of shape (N,) of finite numbers; z, x or y not a finite real number; cell not None
    and not an integer in 0 ... number of cells - 1, or a cell not on level z, or one whose
    closed rectangle does not contain (x, y).
    """
    _check_mesh(mesh)
    alpha = _check_alpha(mesh, alpha)
    z = _checks.real("z", z)
    x = _checks.real("x", x)
    y = _checks.real("y", y)
    if cell is not None:
        cell = _checks.integer("cell", cell, 0)
        if cell >= len(mesh.cells):
            raise ValueError(f"cell must be < the number of cells {len(mesh.cells)}, "
                             f"got {cell!r}")
        if mesh.cells[cell][4] != z:
            raise ValueError(f"cell {cell} is on level {mesh.cells[cell][4]!r}, not on z = {z!r}")
        if not _inside_closed(mesh.cells[cell], x, y):
            raise ValueError(f"cell {cell} does not contain ({x!r}, {y!r}) (closed rectangle)")
        k = cell
    else:
        k = next((p for p, c in enumerate(mesh.cells) if c[4] == z and _inside_closed(c, x, y)),
                 None)
        if k is None:
            return (0j, 0j)
    return _density(mesh, alpha, _rooftops_of_cells(mesh), k, x, y)


def cell_currents(mesh, alpha):
    """J_s at the centroid of every cell, the cell average (J_s is linear on a cell).

    Implements: AD-124a
    Decision: D36, D42

    For cell p = (x0, y0, x1, y1, z): J_s((x0 + x1)/2, (y0 + y1)/2) evaluated on cell p, as
    `current_density` with cell=p (the centroid lies in the interior of p only, so this is
    also the value with cell=None). No search over the cells: the cost is linear in the
    number of rooftops (each rooftop is summed on its two cells).

    mesh  : `Mesh`
    alpha : the coefficients alpha_i, shape (N,), A
    Returns a complex NumPy array of shape (number of cells, 2): row p is (J_x, J_y) of cell
    p, A/m.

    Raises ValueError, before any evaluation, for: mesh not a `Mesh`; alpha not a numeric
    array of shape (N,) of finite numbers.
    """
    _check_mesh(mesh)
    alpha = _check_alpha(mesh, alpha)
    of_cell = _rooftops_of_cells(mesh)
    out = np.zeros((len(mesh.cells), 2), dtype=complex)
    for p, cell in enumerate(mesh.cells):
        x_c, y_c = 0.5 * (cell[0] + cell[2]), 0.5 * (cell[1] + cell[3])
        out[p, 0], out[p, 1] = _density(mesh, alpha, of_cell, p, x_c, y_c)
    return out


# ================================================================ cell-pair integral


@dataclass(frozen=True)
class PairResult:
    """Result of `cell_pair_integral`.

    Implements: AD-127a, AD-127b, AD-127c

    value    : I(p, q), complex (units of the kernel times m^4)
    rule     : "near" or "far", the position of the pair (Sec. 5.6 step 4), not the rule that
               computed it: with the border rule a "far" pair within BORDER_GAP diameters
               is computed by the border rule (Sec. 5.6 'Which rule'); `orders` tells
    orders   : the setting used: {"pair_tol": ...} for the border rule, {"far_tol": ...} for the few
               distances, {"n_f": ...} for the product rule of a far pair, {"n_o": ..., "n_u": ...,
               "n_r": ...} for that of a near pair
    cell_d   : cell size / d of the pair (D97); 0.0 when d = inf
    pieces   : the largest number of radial pieces on a ray (near rule); 0 for the border rule
               and the far rule
    reported : tuple of strings: a pair computed by the near rule with cell size / d >
               CELL_D_REPORT (D55, D24); the border rule has no such limit (Q371)
    """

    value: complex
    rule: str
    orders: dict
    cell_d: float
    pieces: int
    reported: tuple


@functools.lru_cache(maxsize=None)
def _gauss01(n):
    """Gauss-Legendre nodes and weights of order n on [0, 1] (numpy.polynomial.legendre),
    as float arrays. Serves `cell_pair_integral` (far, near and border rule) and
    `b_element`."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) / 2.0, w / 2.0


def _weight(t, cell, x, y):
    """The weight t of a cell at (x, y) (floats or arrays; the linear weights extended beyond
    the cell as the same polynomial): "1", "+x" = (x - x0)/a, "-x" = (x1 - x)/a, "+y", "-y"
    likewise (Sec. 5.6 step 1). Serves `cell_pair_integral` (far and near rule) and
    `b_element`."""
    if t == "+x":
        return (x - cell[0]) / (cell[2] - cell[0])
    if t == "-x":
        return (cell[2] - x) / (cell[2] - cell[0])
    if t == "+y":
        return (y - cell[1]) / (cell[3] - cell[1])
    if t == "-y":
        return (cell[3] - y) / (cell[3] - cell[1])
    return 1.0


def _max_lateral(p, q):
    """The largest lateral distance between a point of p and one of q (their farthest
    corners; also of two boxes (x0, y0, x1, y1)). Serves `cell_pair_integral` (the rho_max
    check and the clip of the near rule), `mesh_kernels` (rho_max of two level boxes), and
    `pymom.ports.port_kernels`, `pymom.ports.port_impedance` (the same, for the port tables
    and the k_table check)."""
    dx = max(p[2] - q[0], q[2] - p[0])
    dy = max(p[3] - q[1], q[3] - p[1])
    return math.hypot(dx, dy)


def _gap(p, q, dz):
    """The 3-D distance between two cells (x0, y0, x1, y1, ...), dz apart in height:
    hypot(hypot(g_x, g_y), dz), g_x and g_y the distances along x and y, 0 where the cells overlap
    there (Sec. 5.6 step 4, D97). The corners as numbers, or as arrays for many pairs (then
    elementwise, with the same digits). The one gap of the choice of the rule and of the numbers of
    points, for a single pair (`_classify`) and for the fill (`_block_pairs`). Serves
    `cell_pair_integral`, `a_element`, `v_element`, `z_matrix`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance`."""
    g_x = np.maximum(np.maximum(p[0], q[0]) - np.minimum(p[2], q[2]), 0.0)
    g_y = np.maximum(np.maximum(p[1], q[1]) - np.minimum(p[3], q[3]), 0.0)
    return np.hypot(np.hypot(g_x, g_y), dz)


def _classify(p, q):
    """Sec. 5.6 step 4 with D97: (near, gap, diameter). near: the footprints touch or overlap
    (closed rectangles intersect) and |z_p - z_q| < the larger cell diameter (the larger
    diagonal); gap: the 3-D distance between the cells (`_gap`). Serves `cell_pair_integral`."""
    touch = max(p[0], q[0]) <= min(p[2], q[2]) and max(p[1], q[1]) <= min(p[3], q[3])
    dz = abs(p[4] - q[4])
    diameter = max(math.hypot(p[2] - p[0], p[3] - p[1]), math.hypot(q[2] - q[0], q[3] - q[1]))
    near = touch and dz < diameter
    return near, float(_gap(p, q, dz)), diameter


def _within(gap, diameters, diameter):
    """True if a gap (3-D distance of two cells) belongs to the closer side of the limit of
    `diameters` times `diameter`, an exact tie included, whatever its rounding (_TIE; Sec. 5.6
    'Which rule', D150). gap, diameter: floats, or arrays (then elementwise). Serves
    `cell_pair_integral`, `a_element`, `v_element`, `z_matrix`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance` (through `_pair`)."""
    return gap <= diameters * diameter * (1.0 + _TIE)


def _level_distance(stack, z):
    """d of a level (D97): the distance from z to the nearest interface or end plane other
    than one at z, stretched in uniaxial layers (`greens._distance`; D182); math.inf if there is
    none. Serves `cell_pair_integral`, `z_matrix`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance`."""
    d = math.inf
    for h in stack.heights:
        if math.isfinite(h) and h != z:
            d = min(d, greens._distance(stack, h, z))
    return d


def _check_level(stack, z):
    """A level z of a cell checked against the stack: in the closed range of its layers
    (`Stack.layer_of`) and not on a `pec` or metal plane (Sec. 4.3). Serves `cell_pair_integral`,
    `a_element`, `v_element`, `mesh_kernels`, `z_matrix`, and `pymom.ports.port_kernels`,
    `pymom.ports.b_filament`, `pymom.ports.port_impedance`."""
    stack.layer_of(z)
    plane = tl._plane_at(stack, z)
    if plane is not None:
        raise ValueError(f"level z = {z!r} lies on a {plane} plane")


def _check_orders(orders):
    """The `orders` argument checked: None or a mapping with keys from ORDER_KEYS; "near_weights"
    a `str` equal to one of NEAR_WEIGHTS_FORMS (kept as given; D117), "pair_rule" a `str` equal to
    one of PAIR_RULES (D135), "far_rule" one of FAR_RULES (D152), "pair_tol" a finite real number
    within PAIR_TOL_RANGE (D136), "far_tol" one within FAR_TOL_RANGE (D152), every other key an
    integer >= 1 (`_checks.integer`); then the combinations in which a setting would be without
    effect: a setting of the near rule (_NEAR_RULE_KEYS) with "pair_rule" "border" or with
    "pair_tol", and "pair_tol" with "pair_rule" "product" (Sec. 5.6 'Which rule'); "far_rule"
    "moments" with the pair rule "product", however chosen, or with "n_f" or "n_f_close", and
    "far_tol" where the far rule is "product" ('Which far rule', `_far_rule_of`), are refused,
    naming the keys. Returned as a new dict (the settings given, D50). Serves `cell_pair_integral`,
    `a_element`, `v_element`, `z_matrix`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance`."""
    if orders is None:
        return {}
    if not isinstance(orders, Mapping):
        raise ValueError(f"orders must be a dict or None, got {orders!r}")
    given = {}
    for key, val in orders.items():
        if key not in ORDER_KEYS:
            raise ValueError(f"orders: unknown key {key!r}; allowed: {list(ORDER_KEYS)!r}")
        if key == "near_weights":
            if not isinstance(val, str) or val not in NEAR_WEIGHTS_FORMS:
                raise ValueError(f"orders['near_weights'] must be one of "
                                 f"{NEAR_WEIGHTS_FORMS!r}, got {val!r}")
            given[key] = val
        elif key in ("pair_rule", "far_rule"):
            allowed = PAIR_RULES if key == "pair_rule" else FAR_RULES
            if not isinstance(val, str) or val not in allowed:
                raise ValueError(f"orders[{key!r}] must be one of {allowed!r}, got {val!r}")
            given[key] = val
        elif key in ("pair_tol", "far_tol"):
            least, largest = PAIR_TOL_RANGE if key == "pair_tol" else FAR_TOL_RANGE
            tol = _checks.real(f"orders[{key!r}]", val)
            if not least <= tol <= largest:
                raise ValueError(f"orders[{key!r}] must lie within {(least, largest)!r}, got "
                                 f"{val!r}")
            given[key] = tol
        else:
            given[key] = _checks.integer(f"orders[{key!r}]", val, 1)
    for key in _NEAR_RULE_KEYS:
        if key in given and given.get("pair_rule") == "border":
            raise ValueError(f"orders: {key!r} is a setting of the product rule and has no effect "
                             "with 'pair_rule' = 'border'")
        if key in given and "pair_tol" in given:
            raise ValueError(f"orders: {key!r} is a setting of the product rule, 'pair_tol' one "
                             "of the border rule; give one of them")
    if "pair_tol" in given and given.get("pair_rule") == "product":
        raise ValueError("orders: 'pair_tol' is a setting of the border rule and has no effect "
                         "with 'pair_rule' = 'product'")
    product = [key for key in ("pair_rule", *_NEAR_RULE_KEYS) if key in given]
    if given.get("far_rule") == "moments":
        if _rule_of(given) == "product":
            raise ValueError("orders: 'far_rule' = 'moments' does not go with the pair rule "
                             f"'product', chosen by {product!r}")
        for key in _FAR_ORDER_KEYS:
            if key in given:
                raise ValueError(f"orders: {key!r} is a setting of the product rule and has no "
                                 "effect with 'far_rule' = 'moments'")
    if "far_tol" in given and _far_rule_of(given) == "product":
        chosen = [key for key in (*product, "far_rule", *_FAR_ORDER_KEYS) if key in given]
        raise ValueError("orders: 'far_tol' is a setting of the few distances and has no effect "
                         f"with the far rule 'product', chosen by {chosen!r}")
    return given


def _rule_of(given):
    """The rule of the cell pairs, "border" or "product", from the checked `orders` entries given
    (Sec. 5.6 'Which rule'; D135): "pair_rule" if given; else "border" if "pair_tol" is given;
    else "product" if any setting of the near rule (_NEAR_RULE_KEYS) is given (so that no setting
    is without effect); else the default PAIR_RULE. "n_f_close" and "n_f" do not count: they act
    on the pairs of the far rule under either rule (Q403). Serves `cell_pair_integral`,
    `a_element`, `v_element`, `z_matrix`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance` (through `_pair`)."""
    if "pair_rule" in given:
        return given["pair_rule"]
    if "pair_tol" in given:
        return "border"
    if any(key in given for key in _NEAR_RULE_KEYS):
        return "product"
    return PAIR_RULE


def _far_rule_of(given):
    """The far rule of two rectangles, "moments" (the few distances) or "product" (step 5), from the
    checked `orders` entries given (Sec. 5.6 'Which far rule'; D152): (i) "product" if the pair rule
    is "product", however it was chosen (`_rule_of`); (ii) "far_rule" if given; (iii) "product" if
    "n_f" or "n_f_close" is given; (iv) else the default FAR_RULE. A kernel object without a
    wavelength takes the product rule all the same (`_shortest_wavelength`). Serves
    `cell_pair_integral`, `a_element`, `v_element`, `z_matrix`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance`."""
    if _rule_of(given) == "product":
        return "product"
    if "far_rule" in given:
        return given["far_rule"]
    if any(key in given for key in _FAR_ORDER_KEYS):
        return "product"
    return FAR_RULE


def _shortest_wavelength(kernels):
    """lambda_s of the checked kernel objects of a cell pair, the smaller one if they differ (Sec.
    5.6 'Few distances' a); None if the pair must take the product rule: one of them has no
    attribute `wavelength` ('Which far rule'). A port table counts like the others (D173). None
    entries (a kind that is not needed) do not count. Serves `cell_pair_integral`, `a_element`,
    `v_element`, `z_matrix`, and `pymom.ports.b_filament`, `pymom.ports.port_impedance`."""
    kernels = [kernel for kernel in kernels if kernel is not None]
    if any(not hasattr(kernel, "wavelength") for kernel in kernels):
        return None
    return min(float(kernel.wavelength) for kernel in kernels)


def _check_kernel(kernel, p, q, kind=None):
    """A kernel object checked for the cell pair (p, q) (WP-06c Sec. 4.1 `kernels`): it has the
    interface of `tables.KernelTable`, its `kind` equals `kind` if given (`a_element`,
    `v_element`, `z_matrix`: one of `tables.KINDS`), else is one of `tables.KINDS` +
    `tables.PORT_KINDS` (`cell_pair_integral`: also a port table, WP-07a Q198),
    `same_level` is a bool equal to z_p == z_q, `rho_max` is a real number, not
    nan (`_checks.real`, +inf admitted), >= the largest lateral distance between the two
    cells, and `wavelength`, if the object has it (`_shortest_wavelength`), is a real number > 0,
    +inf admitted; ValueError otherwise. Serves `cell_pair_integral`, `a_element`, `v_element`,
    `z_matrix`, and `pymom.ports.b_filament`, `pymom.ports.port_impedance` (the port tables)."""
    for name in _KERNEL_ATTRIBUTES:
        if not hasattr(kernel, name):
            raise ValueError(f"kernel object {kernel!r} has no attribute {name!r}")
    for name in _KERNEL_METHODS:
        if not callable(getattr(kernel, name, None)):
            raise ValueError(f"kernel object {kernel!r} has no method {name!r}")
    if (kernel.kind not in tables.KINDS + tables.PORT_KINDS
            or (kind is not None and kernel.kind != kind)):
        want = kind if kind is not None else tables.KINDS + tables.PORT_KINDS
        raise ValueError(f"kernel kind must be {want!r}, got {kernel.kind!r}")
    if not isinstance(kernel.same_level, (bool, np.bool_)):
        raise ValueError(f"kernel same_level must be a bool, got {kernel.same_level!r}")
    same = p[4] == q[4]
    if bool(kernel.same_level) != same:
        raise ValueError(f"kernel same_level = {kernel.same_level!r} does not match the levels "
                         f"z_p = {p[4]!r}, z_q = {q[4]!r}")
    rho_max = _checks.real("kernel rho_max", kernel.rho_max, finite=False)
    reach = _max_lateral(p, q)
    if not rho_max >= reach:
        raise ValueError(f"kernel rho_max = {kernel.rho_max!r} is below the largest lateral "
                         f"distance {reach!r} between the cells {p!r} and {q!r}")
    if hasattr(kernel, "wavelength"):
        if not _checks.real("kernel wavelength", kernel.wavelength, finite=False) > 0.0:
            raise ValueError(f"kernel wavelength must be > 0, got {kernel.wavelength!r}")


def _far_rule(request, p, q, n_f):
    """Sec. 5.6 step 5: Gauss-Legendre n_f x n_f on each cell (tensor rule, n_f^4 kernel
    values), K from `value_array` on the distances of all node pairs in one 1-D array per kind, or,
    above _FAR_BLOCK distances, in blocks of whole observation nodes; one pass for every integral
    of the request (Sec. 5.6 'Sharing within a cell pair'; the derivation moment-form.md Sec. 5,
    Lemma 2). One cell pair; the fill takes many by `_far_block`, whose reference in the tests this
    is.

    Serves `cell_pair_integral`, `a_element`, `v_element`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance` (through `_pair`).
    request: tuple of (kind, kernel object, tuple of weight pairs (t_p, t_q)), kinds distinct.
    Nodes of both cells: x outer, y inner. The nodes and their weights once; the source factor
    (W'_c W'_e) t_q once per t_q of the request, the observation factor (W_a W_b) t_p once per t_p;
    per block the distances once, observation node by observation node, and the kernel values once
    per kind (`value_array`); per (kind, t_q) and observation node the inner sum over the source
    nodes, of which only the last partial sum is kept; the outer sum over the observation nodes per
    (kind, t_p, t_q). Each value by the operations, in the order, of its evaluation alone (no
    reassociation, sums sequential, D53), so it does not depend on the block. Not affected by
    "near_weights" (D117).

    Returns a dict (kind, t_p, t_q) -> I(p, q), one entry per (kind, pair) of the request.
    """
    s, w = _gauss01(n_f)
    a_p, b_p = p[2] - p[0], p[3] - p[1]
    a_q, b_q = q[2] - q[0], q[3] - q[1]
    x_obs = np.repeat(p[0] + a_p * s, n_f)
    y_obs = np.tile(p[1] + b_p * s, n_f)
    x_src = np.repeat(q[0] + a_q * s, n_f)
    y_src = np.tile(q[1] + b_q * s, n_f)
    t_qs = {kind: sorted({t_q for _, t_q in pairs}) for kind, _, pairs in request}
    w_obs = {}
    for t_p in sorted({t_p for _, _, pairs in request for t_p, _ in pairs}):
        w_obs[t_p] = (np.repeat(a_p * w, n_f) * np.tile(b_p * w, n_f)
                      * _weight(t_p, p, x_obs, y_obs)).tolist()
    w_src = {}
    for t_q in sorted({t for ts in t_qs.values() for t in ts}):
        w_src[t_q] = (np.repeat(a_q * w, n_f) * np.tile(b_q * w, n_f)
                      * _weight(t_q, q, x_src, y_src))
    # inner[kind, t_q]: the sum over the source nodes, one entry per observation node
    inner = {(kind, t_q): [] for kind, ts in t_qs.items() for t_q in ts}
    n_nodes = n_f * n_f
    step = max(1, _FAR_BLOCK // n_nodes)
    for start in range(0, n_nodes, step):
        block = slice(start, start + step)
        rho = np.hypot(x_obs[block, None] - x_src, y_obs[block, None] - y_src).ravel()
        for kind, kernel, _ in request:
            kv = kernel.value_array(rho).reshape(-1, n_nodes)
            for t_q in t_qs[kind]:
                partial = np.add.accumulate(kv * w_src[t_q], axis=1)
                inner[kind, t_q].extend(partial[:, -1].tolist())
    total = {}
    for kind, _, pairs in request:
        for t_p, t_q in pairs:
            value = 0j
            for w_node, inner_node in zip(w_obs[t_p], inner[kind, t_q]):
                value += w_node * inner_node
            total[kind, t_p, t_q] = value
    return total


def _far_points(p, q, gap, wavelength, tol):
    """Sec. 5.6 'Few distances' step a: the numbers of points m_x, m_y of many cell pairs, from the
    same numbers for a single pair as for the pairs of the fill (D151).

    Per axis the least m >= N_MIN_FAR with
    FAR_C m^(-2) r^(-m) + FAR_WAVE_C (k h/FAR_WAVE_D)^m / m! <= tol, r = y + sqrt(1 + y^2),
    y = gap/h, h half the sum of the two sides along that axis (derivation far-difference.md (4)),
    k = 2 pi/wavelength; N_MAX_FAR where no m up to it does.
    p, q       : float arrays (4, n), x0, y0, x1, y1 relative to the lower left corner of p
    gap        : float array (n,), of `_gap`
    wavelength : lambda_s > 0 of the kernel objects (`_shortest_wavelength`); inf gives k = 0
    tol        : far_tol
    r^(-m) and (k h/4)^m / m! are formed factor by factor, every operation elementwise, so that no
    digit depends on the other pairs (D150). Returns an int64 array (2, n), m_x and m_y. Serves
    `cell_pair_integral`, `a_element`, `v_element` (through `_pair`) and `z_matrix`."""
    h = ((p[2:] - p[:2]) + (q[2:] - q[:2])) / 2.0
    y = gap / h
    r = y + np.sqrt(1.0 + y * y)
    x = 2.0 * math.pi / wavelength * h / FAR_WAVE_D
    points = np.full(h.shape, N_MAX_FAR, dtype=np.int64)
    searched = np.ones(h.shape, dtype=bool)
    # r^(-m) and x^m / m! at m = 0
    decay, wave = np.ones(h.shape), np.ones(h.shape)
    for m in range(1, N_MAX_FAR + 1):
        decay = decay / r
        # inf for cells of very many wavelengths: the law then asks for N_MAX_FAR
        with np.errstate(over="ignore"):
            wave = wave * x / m
        if m < N_MIN_FAR:
            continue
        found = searched & (FAR_C * decay / m**2 + FAR_WAVE_C * wave <= tol)
        points[found] = m
        searched &= ~found
        if not searched.any():
            break
    return points


def _weighted_sum(weights, values):
    """sum_i weights[i] values[i] over the first axis, term by term in the order of i, every
    operation elementwise over the other axes (no NumPy reduction, whose order of additions depends
    on the shape; D150, D153). Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix`
    (the sums of the few distances, `_axis_rules` and `_far_moments`; the sum over n of the border
    rule, `_border_rule`)."""
    total = weights[0] * values[0]
    for weight, value in zip(weights[1:], values[1:]):
        total += weight * value
    return total


def _axis_rules(a, c, m):
    """Sec. 5.6 'Few distances' step b: the points delta_i and the weights W_i,alpha beta of one
    axis for many side pairs and one number of points m (derivation far-difference.md Sec. 2).

    a, c : float arrays (n,), the sides of the observation and of the source cell along the axis
    Returns (delta, weights), float arrays (m, n) and (4, m, n): delta ascending in (-a, c), the
    weights for the pairs (1, 1), (u, 1), (1, u'), (u, u') in this order (alpha + 2 beta).

    With D = c u' - a u, h = (a + c)/2, t = (D - (c - a)/2)/h in [-1, 1] and <f, g> the integral of
    f g over u, u' in 0 ... 1, by Gauss-Legendre of m + 1 points each (exact: every degree is at
    most 2m in u and in u'), the orthonormal polynomials of t obey t p_k = b_(k+1) p_(k+1) + a_k p_k
    + b_k p_(k-1), p_0 = 1. The delta_i are the Gauss points of the weight (0, 0): t_i the
    eigenvalues of the symmetric tridiagonal matrix of a_0 ... a_(m-1) and b_1 ... b_(m-1). The
    Lagrange polynomials of these points are l_i = lambda_i sum_k p_k(t_i) p_k, k < m, 1/lambda_i =
    sum_k p_k(t_i)^2 (their Gauss rule is exact for l_i p_k), so that (3) becomes
    W_i,alpha beta = a c lambda_i sum_k p_k(t_i) <p_k, u^alpha u'^beta>.
    The kernel and the offset of the cells do not enter. Every operation acts on each side pair by
    itself, in arrays of at most _FAR_BLOCK nodes (at least one side pair), so that no digit depends
    on the others (D150). Serves `cell_pair_integral`, `a_element`, `v_element` (through `_pair`)
    and `z_matrix`."""
    s, w = _gauss01(m + 1)
    w_u = w * s
    delta, weights = np.empty((m, len(a))), np.empty((4, m, len(a)))
    step = max(1, _FAR_BLOCK // (m + 1)**2)
    for first in range(0, len(a), step):
        part = slice(first, first + step)
        a_p, c_q = a[part], c[part]
        h = (a_p + c_q) / 2.0
        # step b: t at the nodes (u, u', side pair); D - (c - a)/2 = c (u' - 1/2) - a (u - 1/2)
        t = (c_q * (s[None, :, None] - 0.5) - a_p * (s[:, None, None] - 0.5)) / h
        # step b: the recurrence, a_k = <t p_k, p_k> and b_(k+1) = |(t - a_k) p_k - b_k p_(k-1)|,
        # and the moments <p_k, u^alpha u'^beta>; every sum over the nodes u first, then over u'
        diagonal, beside, moments = [], [np.zeros(len(a_p))], []
        before, p_k = np.zeros(t.shape), np.ones(t.shape)
        for k in range(m):
            of_1, of_u = _weighted_sum(w, p_k), _weighted_sum(w_u, p_k)
            moments.append([_weighted_sum(w, of_1), _weighted_sum(w, of_u),
                            _weighted_sum(w_u, of_1), _weighted_sum(w_u, of_u)])
            diagonal.append(_weighted_sum(w, _weighted_sum(w, t * p_k * p_k)))
            if k == m - 1:
                break
            rest = (t - diagonal[k]) * p_k - beside[k] * before
            beside.append(np.sqrt(_weighted_sum(w, _weighted_sum(w, rest * rest))))
            before, p_k = p_k, rest / beside[k + 1]
        # step b: the Gauss points of the weight (0, 0)
        matrix = np.zeros((len(a_p), m, m))
        for k in range(m):
            matrix[:, k, k] = diagonal[k]
            if k:
                matrix[:, k, k - 1] = matrix[:, k - 1, k] = beside[k]
        t_i = np.linalg.eigvalsh(matrix).T
        # step b, derivation (3): the sums over k of p_k(t_i)^2 and of p_k(t_i) times the moments,
        # p_k(t_i) by the same recurrence
        before, p_k = np.zeros(t_i.shape), np.ones(t_i.shape)
        square = np.zeros(t_i.shape)
        sums = np.zeros((4, *t_i.shape))
        for k in range(m):
            square += p_k * p_k
            for total, moment in zip(sums, moments[k]):
                total += p_k * moment
            if k < m - 1:
                before, p_k = p_k, (((t_i - diagonal[k]) * p_k - beside[k] * before)
                                    / beside[k + 1])
        delta[:, part] = (c_q - a_p) / 2.0 + h * t_i
        weights[:, :, part] = a_p * c_q * (sums / square)
    return delta, weights


_BASIC = (("g_a_xx", "1", "1"), ("g_a_xx", "+x", "1"), ("g_a_xx", "1", "+x"),
          ("g_a_xx", "+x", "+x"), ("g_a_xx", "+y", "1"), ("g_a_xx", "1", "+y"),
          ("g_a_xx", "+y", "+y"), ("k_phi", "1", "1"))
"""The eight basic integrals of a cell pair (kind, t_p, t_q), p the observation cell (Sec. 5.6 'Fill
by blocks of cells'): with u, v the position in the cell along x and y, 0 ... 1, "+x" = u and "+y" =
v; every other weight is 1 minus one of them, so every integral of the matrix follows from these.
The index of an integral here is its row in every array of the fill. Serves `z_matrix`."""
_EXCHANGED = tuple(_BASIC.index((kind, t_q, t_p)) for kind, t_p, t_q in _BASIC)
"""Per basic integral the one with the weights of the two cells exchanged: what the row k holds of a
pair (p, q) seen as (q, p). Serves `z_matrix`."""
_WEIGHT_PAIRS = {kind: tuple(sorted((t_p, t_q) for one, t_p, t_q in _BASIC if one == kind))
                 for kind in tables.KINDS}
"""The weight pairs of the basic integrals per kind, as `_pair` takes them. Serves `z_matrix`."""


_BASIC_TERMS = tuple((tables.KINDS.index(kind), t_p, t_q) for kind, t_p, t_q in _BASIC)
"""The basic integrals as `_far_moments` takes them, the place of the kind in `tables.KINDS` for the
kind. Serves `z_matrix`."""
_KIND_WEIGHTS = (("1", "+x", "+y"), ("1",))
"""Per kind (the order of `tables.KINDS`) the weights 1, u, v that its basic integrals have on one
cell, in the order of the sums of `_node_sums`. Serves `z_matrix`."""


def _node_sums(values, s, w, linear):
    """The sums over the n x n nodes of a cell with the weights t = 1, u, v (Sec. 5.6 step 5): sum_c
    sum_e w_c w_e t values[c, e], c the node along x, e the node along y, s the nodes u_c = v_e in 0
    ... 1 and w their weights; if not `linear`, with t = 1 only. Node by node, y inside, then x,
    every operation elementwise over the other axes of `values` (at least one; D150): no NumPy
    reduction, whose order of additions depends on the shape. Returns the arrays (sum with 1, with
    u, with v), or (sum with 1,). Serves `z_matrix` (through `_far_block`)."""
    shape = values.shape[2:]
    sum_1, sum_u, sum_v = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    term = np.empty(shape)
    nodes = list(zip(s.tolist(), w.tolist()))
    for of_x, (u_c, w_c) in zip(values, nodes):
        row_1, row_v = np.zeros(shape), np.zeros(shape)
        for value, (v_e, w_e) in zip(of_x, nodes):
            np.multiply(value, w_e, out=term)
            row_1 += term
            if linear:
                term *= v_e
                row_v += term
        row_1 *= w_c
        sum_1 += row_1
        if linear:
            row_v *= w_c
            sum_v += row_v
            row_1 *= u_c
            sum_u += row_1
    return (sum_1, sum_u, sum_v) if linear else (sum_1,)


def _kernel_parts(kernel, rho, piece):
    """The kernel at an array of distances of any shape as two float arrays (real part, imaginary
    part): by `KernelTable._value_parts`, with the index `piece` of the piece of the table that
    holds them all, or None; an object without it by `value_array`, the distances as one 1-D array.
    Serves `cell_pair_integral`, `a_element`, `v_element` and `z_matrix` (through `_far_block`,
    `_far_moments`)."""
    if hasattr(kernel, "_value_parts"):
        return kernel._value_parts(rho, piece)
    values = kernel.value_array(rho.ravel()).reshape(rho.shape)
    return values.real, values.imag


def _far_block(kernels, pieces, p, q, n_f):
    """Sec. 5.6 step 5 on many cell pairs: the eight basic integrals (`_BASIC`) of each pair by the
    far rule, n_f x n_f Gauss-Legendre points on each cell, the rule of `_far_rule` (D150).

    Every operation acts on each pair by itself: the distance rho = sqrt(dx^2 + dy^2) of every node
    pair, the kernel as two real arrays, the sums node by node (`_node_sums`), first over the source
    nodes with the weights 1, u', v', then over the observation nodes with 1, u, v, last the areas
    of the two cells. So the digits of a pair depend neither on the other pairs nor on how the
    distances are cut into arrays of at most _FAR_BLOCK (read at each call): as many pairs as fit,
    or for one pair with more distances (large n_f) as many whole observation nodes.

    kernels : (kernel object of G^A_xx, of K^Phi) for (level of p | level of q), the order of
              `tables.KINDS`; None for a kind that is not needed: its integrals are 0
    pieces  : per kernel the index of the piece of its table that holds every distance of all the
              pairs (`KernelTable._piece_of`), or None
    p, q    : observation and source cells, float arrays (4, m): x0, y0, x1, y1 of the m pairs
    A kernel object without `_value_parts` gives its values through `value_array`, the distances of
    an array as one 1-D array. Returns a complex array (8, m), a row per entry of `_BASIC`. Serves
    `z_matrix`."""
    s, w = _gauss01(n_f)
    nodes = n_f * n_f
    pairs = max(1, _FAR_BLOCK // nodes**2)
    step = min(nodes, max(1, _FAR_BLOCK // nodes))
    count = p.shape[1]
    result = np.zeros((len(_BASIC), count), dtype=complex)
    for first in range(0, count, pairs):
        block = slice(first, first + pairs)
        p_0, p_1, q_0, q_1 = p[:2, block], p[2:, block], q[:2, block], q[2:, block]
        size_p, size_q = p_1 - p_0, q_1 - q_0
        # step 5: the squared differences along x and y of (source node, observation node, pair)
        square = []
        for axis in (0, 1):
            source = q_0[axis] + size_q[axis] * s[:, None]
            observation = p_0[axis] + size_p[axis] * s[:, None]
            difference = source[:, None] - observation
            square.append(difference * difference)
        # per observation node (x outer, y inner), so that whole nodes can be cut off
        dx2 = np.repeat(square[0], n_f, axis=1)
        dy2 = np.tile(square[1], (1, n_f, 1))
        area = size_p[0] * size_p[1] * (size_q[0] * size_q[1])
        # inner[kind][part, t']: the sums over the source nodes, t' = 1, u', v' (K^Phi: 1)
        inner = [np.empty((2, len(weights), nodes, size_p.shape[1])) for weights in _KIND_WEIGHTS]
        for start in range(0, nodes, step):
            of_nodes = slice(start, start + step)
            rho = np.sqrt(dx2[:, None, of_nodes] + dy2[None, :, of_nodes])
            for kernel, piece, sums in zip(kernels, pieces, inner):
                if kernel is None:
                    continue
                # step 5: the sums over the source nodes, real and imaginary part by itself
                for part, values in enumerate(_kernel_parts(kernel, rho, piece)):
                    for t_q, total in enumerate(_node_sums(values, s, w, sums.shape[1] > 1)):
                        sums[part, t_q, of_nodes] = total
        for kind, weights, kernel, sums in zip(tables.KINDS, _KIND_WEIGHTS, kernels, inner):
            if kernel is None:
                continue
            for t_q, name_q in enumerate(weights):
                # step 5: the sums over the observation nodes, t = 1, u, v
                real, imag = (_node_sums(part[t_q].reshape(n_f, n_f, -1), s, w, len(weights) > 1)
                              for part in sums)
                for t_p, name_p in enumerate(weights):
                    if (kind, name_p, name_q) in _BASIC:
                        row = _BASIC.index((kind, name_p, name_q))
                        result.real[row, block] = real[t_p] * area
                        result.imag[row, block] = imag[t_p] * area
    return result


def _axis_weights(basic, axis, t_p, t_q):
    """The weights W_i(t_p, t_q) of one axis ("x" or "y") for the weights t_p, t_q of WEIGHTS on the
    observation and the source cell (Sec. 5.6 'Few distances' d): "+" is u, "-" is 1 - u, a weight
    along the other axis counts as 1 here. basic: (4, m, n), the weights of `_axis_rules` for (1,
    1), (u, 1), (1, u'), (u, u'). Returns an array (m, n). Serves `cell_pair_integral`, `a_element`,
    `v_element`, `z_matrix` (through `_far_moments`)."""
    one_one, u_one, one_u, u_u = basic
    of_p, of_q = (t[0] if t[-1] == axis else "1" for t in (t_p, t_q))
    # the weight of p first, for the weight 1 and for the weight u' of q
    if of_p == "+":
        with_one, with_u = u_one, u_u
    elif of_p == "-":
        with_one, with_u = one_one - u_one, one_u - u_u
    else:
        with_one, with_u = one_one, one_u
    if of_q == "+":
        return with_u
    return with_one - with_u if of_q == "-" else with_one


def _far_moments(kernels, pieces, offset, rules, places, terms):
    """Sec. 5.6 'Few distances' steps c, d on many cell pairs with the same numbers of points m_x,
    m_y: I(t_p, t_q) = sum_i sum_j W^x_i(t_p, t_q) W^y_j(t_p, t_q) K(R_ij) for every term, from
    m_x m_y values per kernel object (derivation far-difference.md Sec. 3).

    kernels : the kernel objects of the pairs; None for one that is not needed: its terms are 0
    pieces  : per kernel object the index of the piece of its table that holds every distance of all
              the pairs (`KernelTable._piece_of`), or None
    offset  : float array (2, n), x_0 and y_0, the lower left corner of the source cell from that of
              the observation cell
    rules   : for x and for y the points and weights (`_axis_rules`) of some side pairs
    places  : int array (2, n), per axis the column of each cell pair in `rules`
    terms   : tuple of (index into `kernels`, t_p, t_q), any weights of WEIGHTS

    In arrays of as many pairs as _FAR_BLOCK distances hold (at least one; read at each call); every
    operation acts on each pair by itself and the sums run point by point, so that the digits of a
    pair do not depend on the others (D150). Returns a complex array (len(terms), n). Serves
    `cell_pair_integral`, `a_element`, `v_element` (through `_pair`) and `z_matrix`."""
    m_x, m_y = (len(delta) for delta, _ in rules)
    count = offset.shape[1]
    result = np.zeros((len(terms), count), dtype=complex)
    # the weights of every term along x and along y: ("1", "1") on an axis that neither belongs to
    along = [tuple((t_p, t_q) if axis in t_p + t_q else ("1", "1") for axis in "xy")
             for _, t_p, t_q in terms]
    step = max(1, _FAR_BLOCK // (m_x * m_y))
    for first in range(0, count, step):
        block = slice(first, first + step)
        # step c: the squares of x_0 + delta_i and of y_0 + eta_j; the lateral part of R_ij, by
        # which the kernels are tabulated, as (j, i, pair)
        squares, basic = [], []
        for of_axis, place, (delta, weights) in zip(offset[:, block], places[:, block], rules):
            distance = of_axis + delta[:, place]
            squares.append(distance * distance)
            basic.append(weights[:, :, place])
        rho = np.sqrt(squares[0] + squares[1][:, None])
        # step d: W^x_i and W^y_j of the pairs of weights that occur
        w_x, w_y = ({pair: _axis_weights(weights, axis, *pair) for pair in set(pairs)}
                    for axis, weights, pairs in zip("xy", basic, zip(*along)))
        for n, (kernel, piece) in enumerate(zip(kernels, pieces)):
            if kernel is None:
                continue
            for part, values in zip((result.real, result.imag), _kernel_parts(kernel, rho, piece)):
                # the sum over j (y) first, once per pair of weights along y, then over i (x)
                over_y = {}
                for row, ((of_kernel, *_), (of_x, of_y)) in enumerate(zip(terms, along)):
                    if of_kernel != n:
                        continue
                    if of_y not in over_y:
                        over_y[of_y] = _weighted_sum(w_y[of_y], values)
                    part[row, block] = _weighted_sum(w_x[of_x], over_y[of_y])
    return result


def _outer_map(n_o):
    """The mapped outer rule of Sec. 5.6 step 6 on [0, 1]: Gauss-Legendre in s mapped by
    x = s^2 / (s^2 + (1 - s)^2), weights times dx/ds. Serves `cell_pair_integral` (near
    rule)."""
    s, w = _gauss01(n_o)
    den = s * s + (1.0 - s) * (1.0 - s)
    x = s * s / den
    dxds = 2.0 * s * (1.0 - s) / (den * den)
    return x, w * dxds


def _radial_ends(r_max, d):
    """The ends of the radial pieces of the graded rule on [0, r_max] (Sec. 5.6 step 6, D55):
    cuts at RADIAL_FIRST_CUT d RADIAL_RATIO^k while below r_max; one piece for d = inf.
    Serves `cell_pair_integral` (near rule)."""
    ends = [0.0]
    if math.isfinite(d):
        cut = RADIAL_FIRST_CUT * d
        while cut < r_max:
            ends.append(cut)
            cut = cut * RADIAL_RATIO
    ends.append(r_max)
    return ends


def _sides(q):
    """The four sides of cell q in counter-clockwise order: (A, B, outward normal, unit
    tangent from A to B). Serves `cell_pair_integral` (near rule)."""
    x0, y0, x1, y1, _ = q
    return (((x0, y0), (x1, y0), (0.0, -1.0), (1.0, 0.0)),
            ((x1, y0), (x1, y1), (1.0, 0.0), (0.0, 1.0)),
            ((x1, y1), (x0, y1), (0.0, 1.0), (-1.0, 0.0)),
            ((x0, y1), (x0, y0), (-1.0, 0.0), (0.0, -1.0)))


def _slope(t, q, ex, ey):
    """The derivative of the weight t of cell q along the unit vector (ex, ey) (mom-assembly.md
    Sec. 5.6 'Ray moments': beta_t . e, the weights affine as `_weight`): "1": 0.0; "+x":
    ex / a; "-x": -ex / a; "+y": ey / b; "-y": -ey / b, a = q[2] - q[0], b = q[3] - q[1] (the
    sides of the source cell). Serves `cell_pair_integral`, `a_element`, `v_element`,
    `z_matrix` (the near rule under "near_weights" = "ray_moments", through `_pair`)."""
    if t == "+x":
        return ex / (q[2] - q[0])
    if t == "-x":
        return -ex / (q[2] - q[0])
    if t == "+y":
        return ey / (q[3] - q[1])
    if t == "-y":
        return -ey / (q[3] - q[1])
    return 0.0


def _near_rule(request, p, q, d, n_o, n_u, n_r, form):
    """Sec. 5.6 step 6: the near rule for the cell pair (p observation, q source), one pass for
    every integral of the request (Sec. 5.6 'Sharing within a cell pair'; the derivation
    moment-form.md Sec. 2, 4, Lemma 1).

    Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix` (through `_pair`).
    request: tuple of (kind, kernel object, tuple of weight pairs (t_p, t_q)), kinds distinct.
    Outer: n_o x n_o mapped Gauss-Legendre points on p (`_outer_map`). Inner, per outer point
    rho: q as the signed sum of the triangles with apex rho and one side of q as base (+ if rho
    is on the inner side of that side, - otherwise; a side at distance d_side = 0 contributes
    nothing). On a side, t = d_side sinh u; a ray in direction u meets it at d_side cosh u,
    clipped at the largest lateral distance of the pair (rounding); dS' = R dR du / cosh u.
    Triangle: int (1/cosh u) int_0^{R_max} [c + R F(R)] t_q dR du by Gauss-Legendre n_u in u
    and the graded radial rule (n_r points per piece, cuts by d, `_radial_ends`), with
    R K(R) = c + R F(R), c = C_s/(2 pi) of that kind for z_p = z_q and 0 otherwise, F from
    `regular_array` (one array per triangle and kind). d is the d of the pair (D97; math.inf:
    one piece). The geometry (outer nodes, sides, rays, pieces, radial nodes and weights) once
    per pass; c once per kind; the outer sum per (kind, t_p, t_q).

    form (D117): "per_weight": per kind and t_q, the weighted radial sums, the ray factor and the
    triangle sum, each value by the operations, in the order, of its evaluation alone (no
    reassociation, sums sequential, D53; D116); "ray_moments": per ray and kind the moments
    mu_0 = sum [R K] w and mu_1 = sum (R [R K]) w (per piece, then over the pieces), then per
    t_q t_q(rho) mu_0 + (beta_tq . e) mu_1 (`_slope`) times the ray factor (Sec. 5.6 'Ray
    moments'; another summation order, D118).

    Returns (dict (kind, t_p, t_q) -> I(p, q) with one entry per (kind, pair) of the request,
    the largest number of radial pieces on a ray).
    """
    kinds = []
    for kind, kernel, pairs in request:
        c = kernel.c_s / (2.0 * math.pi) if kernel.same_level else 0.0
        kinds.append((kind, kernel, c, sorted({t_q for _, t_q in pairs}), pairs))
    per_weight = form == "per_weight"
    clip = _max_lateral(p, q)
    phi, w_phi = _outer_map(n_o)
    a_p, b_p = p[2] - p[0], p[3] - p[1]
    xo = [float(v) for v in p[0] + a_p * phi]
    yo = [float(v) for v in p[1] + b_p * phi]
    wxo = [float(v) for v in a_p * w_phi]
    wyo = [float(v) for v in b_p * w_phi]
    su, wu = _gauss01(n_u)
    sr, wr = _gauss01(n_r)
    sides = _sides(q)
    pieces_max = 0
    total = {(kind, t_p, t_q): 0j for kind, _, pairs in request for t_p, t_q in pairs}
    for x, wx in zip(xo, wxo):
        for y, wy in zip(yo, wyo):
            inner = {(kind, t_q): 0j for kind, _, _, t_qs, _ in kinds for t_q in t_qs}
            for (ax, ay), (bx, by), (nx, ny), (tx, ty) in sides:
                h = nx * (ax - x) + ny * (ay - y)
                if h == 0.0:
                    continue
                sign = 1.0 if h > 0.0 else -1.0
                d_side = abs(h)
                fx, fy = x + h * nx, y + h * ny
                u_a = math.asinh((tx * (ax - fx) + ty * (ay - fy)) / d_side)
                u_b = math.asinh((tx * (bx - fx) + ty * (by - fy)) / d_side)
                px, py = sign * nx, sign * ny
                u = u_a + (u_b - u_a) * su
                w_u = (u_b - u_a) * wu
                cosh_u = np.cosh(u)
                sinh_u = np.sinh(u)
                r_max = np.minimum(d_side * cosh_u, clip)
                ex = (px + sinh_u * tx) / cosh_u
                ey = (py + sinh_u * ty) / cosh_u
                rays = []
                nodes = []
                for k in range(n_u):
                    ends = _radial_ends(float(r_max[k]), d)
                    pieces_max = max(pieces_max, len(ends) - 1)
                    rays.append(len(ends) - 1)
                    for r0, r1 in zip(ends[:-1], ends[1:]):
                        nodes.append(r0 + (r1 - r0) * sr)
                        nodes.append((r1 - r0) * wr)
                r_all = np.concatenate(nodes[0::2])
                w_all = np.concatenate(nodes[1::2])
                ray_of = np.repeat(np.arange(n_u), [m * n_r for m in rays])
                if per_weight:
                    xs = x + r_all * ex[ray_of]
                    ys = y + r_all * ey[ray_of]
                for kind, kernel, c, t_qs, _ in kinds:
                    kap = c + r_all * kernel.regular_array(r_all)
                    if per_weight:
                        for t_q in t_qs:
                            vals = (kap * _weight(t_q, q, xs, ys) * w_all).tolist()
                            triangle = 0j
                            start = 0
                            for k in range(n_u):
                                ray = 0j
                                for _ in range(rays[k]):
                                    ray += sum(vals[start:start + n_r], 0j)
                                    start += n_r
                                triangle += float(w_u[k]) / float(cosh_u[k]) * ray
                            inner[kind, t_q] += sign * triangle
                    else:
                        m0 = (kap * w_all).tolist()
                        m1 = (r_all * kap * w_all).tolist()
                        tri_sum = dict.fromkeys(t_qs, 0j)
                        start = 0
                        for k in range(n_u):
                            mu0 = 0j
                            mu1 = 0j
                            for _ in range(rays[k]):
                                mu0 += sum(m0[start:start + n_r], 0j)
                                mu1 += sum(m1[start:start + n_r], 0j)
                                start += n_r
                            e_x, e_y = float(ex[k]), float(ey[k])
                            for t_q in t_qs:
                                ray = (_weight(t_q, q, x, y) * mu0
                                       + _slope(t_q, q, e_x, e_y) * mu1)
                                tri_sum[t_q] += float(w_u[k]) / float(cosh_u[k]) * ray
                        for t_q in t_qs:
                            inner[kind, t_q] += sign * tri_sum[t_q]
            for kind, _, _, _, pairs in kinds:
                for t_p, t_q in pairs:
                    total[kind, t_p, t_q] += wx * wy * _weight(t_p, p, x, y) * inner[kind, t_q]
    return total, pieces_max


_Segments = collections.namedtuple(
    "_Segments", "pair parallel d t_0 t_1 u nu point "
    "back factor side_u side_nu side_nu_q cross length b_0 b_1 same")
"""Segments of the border rule (Sec. 5.6 'Border rule' b, h; border-rule.md Sec. 4, 5), of many cell
pairs in one array: every field has the segments, or the nodes, along its last axis; the vectors and
points have the shape (2, ...).

pair : int, the cell pair; parallel : bool, True for a piece of two parallel sides, (4), False for a
border, (3). Both: D = d nu + t u, t from t_0 to t_1.
Border (table of Sec. 4): u, nu the unit vector and inner normal of the side that is shifted; rho =
point - back D, rho' = point + (1 - back) D, back = 1 on w_j - e_i (rho' = w_j) and 0 on f_j - v_i
(rho = v_i); factor = s_+- f; side_u = u_I, side_nu = nu_I, side_nu_q = nu'_J and cross = S = u_I x
u'_J of the perpendicular pair of sides (I, J) the border belongs to.
Piece of e_i, f_j (Sec. 5): u = u_i, nu = nu_i, point = v_i, length = L_i, [b_0, b_1] the ends of
f_j along u_i from v_i, same = sign(u_i . u'_j).
The fields of the other formula are 0 and not read. Serves `cell_pair_integral`, `a_element`,
`v_element`, `z_matrix` (through `_border_geometry`)."""


def _corner_sides(cell):
    """The sides of n cells from their corners, counter-clockwise from the lower left (Sec. 5.6
    'Border rule' a): a tuple of (corner v_i where side i starts, unit vector u_i, inner normal
    nu_i = u_i turned by +90 degrees, length L_i), i = 0 ... 3, as float arrays (2, n), (2, n),
    (2, n), (n,). cell: x0, y0, x1, y1, a float array (4, n). Serves `cell_pair_integral`,
    `a_element`, `v_element`, `z_matrix` (the border rule, through `_border_segments`)."""
    x0, y0, x1, y1 = cell
    along_x, along_y = x1 - x0, y1 - y0
    zero, one = np.zeros(len(x0)), np.ones(len(x0))
    sides = ((x0, y0, one, zero, along_x), (x1, y0, zero, one, along_y),
             (x1, y1, -one, zero, along_x), (x0, y1, zero, -one, along_y))
    return tuple((np.stack((x, y)), np.stack((u_x, u_y)), np.stack((-u_y, u_x)), length)
                 for x, y, u_x, u_y, length in sides)


def _border_segments(p, q):
    """The segments of the border rule of n cell pairs (Sec. 5.6 'Border rule' b, h), p and q their
    cells, float arrays (4, n). Every pair has the same 56 places, in this order: for every side e_i
    of p, for every side f_j of q, the border w_j - e_i and the border f_j - v_i, each for the one
    perpendicular pair of sides it belongs to (border-rule.md Sec. 4: + (i, j) or - (i, j - 1);
    + (i - 1, j) or - (i, j); the other pair is parallel, Sec. 7), then for e_i parallel to f_j the
    three pieces of (4) between the sorted values b_0 - L_i, b_0, b_1 - L_i, b_1. Left out, in every
    pair by itself: |d| <= SEGMENT_TOL x the longest side of the two cells, and parallel pieces not
    longer than that. Returns the `_Segments` of the others, one pair after the other, each in the
    order of the places. Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix` (through
    `_border_geometry`)."""
    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1]

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    p_sides, q_sides = _corner_sides(p), _corner_sides(q)
    negligible = SEGMENT_TOL * np.max([length for *_, length in p_sides + q_sides], axis=0)
    zero, one = np.zeros(p.shape[1]), np.ones(p.shape[1])
    vectors = ("u", "nu", "point", "side_u", "side_nu", "side_nu_q")
    empty = _Segments(None, None, *(np.zeros((2, len(zero))) if name in vectors else zero
                                    for name in _Segments._fields[2:]))
    present, places = [], []

    def place(there, **fields):
        """Appends one place: for which pairs its segment is there, and its `_Segments` for all
        pairs, the fields not given 0."""
        present.append(there)
        places.append(empty._replace(**fields))

    def border(there, shifted, d, t_0, point, back, f, plus, minus):
        """The border of the side `shifted`, t from t_0 over its length; plus, minus: the pairs of
        sides (I, J) of the table with s_+ and s_-, of which the perpendicular one is taken: the one
        with an even and an odd number."""
        s, (side_p, side_q) = (1.0, plus) if (plus[0] - plus[1]) % 2 else (-1.0, minus)
        (_, u_p, nu_p, _), (_, u_q, nu_q, _) = p_sides[side_p], q_sides[side_q]
        _, u, nu, length = shifted
        place(there, parallel=False, d=d, t_0=t_0, t_1=t_0 + length, u=u, nu=nu, point=point,
              back=back, factor=s * f, side_u=u_p, side_nu=nu_p, side_nu_q=nu_q,
              cross=cross(u_p, u_q))

    for i, (v_i, u_i, nu_i, length_i) in enumerate(p_sides):
        for j, (w_j, u_j, nu_j, length_j) in enumerate(q_sides):
            offset = w_j - v_i
            d, along = dot(offset, nu_i), dot(offset, u_i)
            apart = np.abs(d) > negligible
            # w_j - e_i
            border(apart, p_sides[i], d, along - length_i, w_j, one, d, (i, j), (i, j - 1))
            # f_j - v_i
            d_j = dot(offset, nu_j)
            border(np.abs(d_j) > negligible, q_sides[j], d_j, dot(offset, u_j), v_i, zero, -d_j,
                   (i - 1, j), (i, j))
            if (i - j) % 2 == 0:    # e_i parallel to f_j
                same = dot(u_i, u_j)
                b_0, b_1 = np.sort((along, along + same * length_j), axis=0)
                cuts = np.sort((b_0 - length_i, b_0, b_1 - length_i, b_1), axis=0)
                for t_0, t_1 in zip(cuts[:-1], cuts[1:]):
                    place(apart & (t_1 - t_0 > negligible), parallel=True, d=d, t_0=t_0, t_1=t_1,
                          u=u_i, nu=nu_i, point=v_i, length=length_i, b_0=b_0, b_1=b_1, same=same)
    # the segments that are there: pair by pair, each in the order of the places
    pair, at = np.nonzero(np.array(present).T)
    _, parallel, *fields = zip(*places)
    return _Segments(pair, np.array(parallel)[at],
                     *(np.stack(values, axis=-2)[..., at, pair] for values in fields))


def _outer(f, g):
    """The products f_a g_b of two sets of three functions (a, b = 1, x - x_c, y - y_c) on the
    nodes: (3, K), (3, K) -> (3, 3, K). Serves `cell_pair_integral`, `a_element`, `v_element`,
    `z_matrix` (the border rule, through `_border_terms`, `_parallel_terms`)."""
    return f[:, None, :] * g[None, :, :]


def _basis(points, cell):
    """The basis 1, x - x_c, y - y_c of the affine weights about the centre of the own cell (Sec.
    5.6 'Border rule' a, c) at points (2, K), cell (4, K) the cell of each point: (3, K). Serves as
    `_outer`."""
    x_c, y_c = (cell[0] + cell[2]) / 2.0, (cell[1] + cell[3]) / 2.0
    return np.stack((np.ones(points.shape[1]), points[0] - x_c, points[1] - y_c))


def _derivatives(vector):
    """The derivatives vector . grad phi of the basis 1, x - x_c, y - y_c (the same for both
    cells): 0, vector_x, vector_y; (2, K) -> (3, K). Serves as `_outer`."""
    return np.stack((np.zeros(vector.shape[1]), vector[0], vector[1]))


def _border_terms(segment, t, p, q):
    """The factors C_n of Hat H_n, n = 2 ... 5, in (3) of border-rule.md, the tau-integrand without
    dtau (Sec. 5.6 'Border rule' c), for sides that are not parallel: s_+- f xi (D . nu_I) times
    phi_a phi_b (n = 3), (a_a - v_a) phi_b - phi_a (a_b + v_b) (n = 4) and
    2 v_a v_b - a_a v_b + v_a a_b - a_a a_b (n = 5), with a = D . grad phi, xi = (D . nu'_J)/S,
    v_a = xi u_I . grad phi_a, v_b = xi u_I . grad phi_b + a_b.

    segment : the border of each node, `_Segments` with one column per node; t : the nodes (K,);
    p, q : the cells of each node, (4, K). Returns a real array (4, 3, 3, K), index n - 2, a, b,
    node. Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix` (through
    `_segment_terms`)."""
    big_d = segment.d * segment.nu + t * segment.u
    phi_a = _basis(segment.point - segment.back * big_d, p)
    phi_b = _basis(segment.point + (1.0 - segment.back) * big_d, q)
    a = _derivatives(big_d)
    xi = (big_d[0] * segment.side_nu_q[0] + big_d[1] * segment.side_nu_q[1]) / segment.cross
    v_a = xi * _derivatives(segment.side_u)
    v_b = v_a + a
    h_3 = _outer(phi_a, phi_b)
    h_4 = _outer(a - v_a, phi_b) - _outer(phi_a, a + v_b)
    h_5 = _outer(2.0 * v_a, v_b) - _outer(a, v_b) + _outer(v_a, a) - _outer(a, a)
    common = (segment.factor * xi
              * (big_d[0] * segment.side_nu[0] + big_d[1] * segment.side_nu[1]))
    return common * np.stack((np.zeros(h_3.shape), h_3, h_4, h_5))


def _parallel_terms(segment, t, p, q):
    """The factors C_n of Hat H_n, n = 2 ... 5, in (4) of border-rule.md, the tau-integrand without
    dtau (Sec. 5.6 'Border rule' c), for parallel sides: -sign(u_i . u'_j) d^2 times the integral
    over the common part x_0 = max(0, b_0 - t) ... x_1 = min(L_i, b_1 - t) of phi_a phi_b (n = 2),
    a_a phi_b - phi_a a_b (n = 3) and -a_a a_b (n = 4), rho = v_i + x u_i, rho' = rho + D, a = D .
    grad phi; exact with two Gauss-Legendre points (quadratic in x). Arguments, return value and
    `Serves` as `_border_terms`, segment the piece of each node."""
    big_d = segment.d * segment.nu + t * segment.u
    a = _derivatives(big_d)
    x_0 = np.maximum(0.0, segment.b_0 - t)
    x_1 = np.minimum(segment.length, segment.b_1 - t)
    h_2 = np.zeros((3, 3, len(t)))
    h_3 = np.zeros((3, 3, len(t)))
    for s, w in zip(*_gauss01(2)):
        rho = segment.point + (x_0 + (x_1 - x_0) * s) * segment.u
        phi_a = _basis(rho, p)
        phi_b = _basis(rho + big_d, q)
        h_2 += w * _outer(phi_a, phi_b)
        h_3 += w * (_outer(a, phi_b) - _outer(phi_a, a))
    h_4 = -_outer(a, a)
    common = -segment.same * segment.d**2 * (x_1 - x_0)
    return common * np.stack((h_2, h_3, h_4, np.zeros(h_4.shape)))


def _segment_terms(segments, of, t, p, q):
    """The factors C_n (Sec. 5.6 'Border rule' c) at the points t (K,), of[k] the segment of point
    k, a column of the `_Segments`; p, q the cells of the pairs, (4, n): (3) on the borders
    (`_border_terms`), (4) on the parallel pieces (`_parallel_terms`), each on the array of its
    points, every point with the numbers of its own segment and pair (D53, D153). Returns a real
    array (4, 3, 3, K) in the order of the points. Serves `cell_pair_integral`, `a_element`,
    `v_element`, `z_matrix` (through `_border_geometry`)."""
    terms = np.empty((4, 3, 3, len(t)))
    for parallel, formula in ((False, _border_terms), (True, _parallel_terms)):
        here = np.flatnonzero(segments.parallel[of] == parallel)
        segment = _Segments(*(values[..., of[here]] for values in segments))
        terms[..., here] = formula(segment, t[here], p[:, segment.pair], q[:, segment.pair])
    return terms


def _segment_sizes(segments, span, p, q):
    """The size A of every segment, span its tau_1 - tau_0 (Sec. 5.6 'Border rule' d): the span
    times the largest |C_n| / (n! l_a l'_b min(A_p, A_q) sqrt(max(A_p, A_q))) over n, the nine
    (a, b) and the segment's two ends and middle (in t); l_1 = 1, l_x = l_y = the longest side of
    the own cell; the lengths and areas of its own pair (h = 1 gives Hat H_n = 1/n!; the last factor
    is the self term of the larger cell, scaled to the areas). p, q : the cells of the pairs, (4,
    n). Returns a float array (S,). Serves `cell_pair_integral`, `a_element`, `v_element`,
    `z_matrix` (through `_border_geometry`)."""
    def unit(cell):
        """l_1, l_x, l_y of every pair: (3, n)."""
        side = np.maximum(cell[2] - cell[0], cell[3] - cell[1])
        return np.stack((np.ones(len(side)), side, side))

    area_p = (p[2] - p[0]) * (p[3] - p[1])
    area_q = (q[2] - q[0]) * (q[3] - q[1])
    self_term = np.minimum(area_p, area_q) * np.sqrt(np.maximum(area_p, area_q))
    factorial = np.array([math.factorial(n) for n in range(2, 6)], dtype=float)
    # n! l_a l'_b times the self term, index n - 2, a, b, pair
    unit_ab = factorial[:, None, None, None] * _outer(unit(p), unit(q)) * self_term
    # the two ends and the middle of every segment
    t = np.stack((segments.t_0, (segments.t_0 + segments.t_1) / 2.0, segments.t_1), axis=1)
    of = np.repeat(np.arange(len(span)), 3)
    terms = _segment_terms(segments, of, t.reshape(-1), p, q)
    # step d: the largest over n, a, b at every point, then over the three points of a segment
    largest = np.max(np.abs(terms) / unit_ab[..., segments.pair[of]], axis=(0, 1, 2))
    return span * np.max(largest.reshape(-1, 3), axis=1)


def _segment_nodes(tau_0, tau_1, size, tol):
    """The nodes and weights in tau of S segments (Sec. 5.6 'Border rule' e), each from its own
    size A: none if A < BORDER_DROP tol; else m = ceil((tau_1 - tau_0)/U_MAX) equal panels of length
    U with min(max(ceil(ln(max(A/tol, 1))/(2 ln r)), N_MIN), N_MAX_BORDER) + N_EXTRA Gauss-Legendre
    points each, r = y + sqrt(1 + y^2), y = pi/U (the integrand is analytic up to |Im tau| = pi/2;
    border-rule.md Sec. 6). tau_0, tau_1, size: float arrays (S,). Returns (segment of each node,
    tau, weight), arrays (K,), one segment after the other, its panels and their nodes in ascending
    order. Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix` (through
    `_border_geometry`)."""
    kept = np.flatnonzero(~(size < BORDER_DROP * tol))
    span = tau_1[kept] - tau_0[kept]
    panels = np.ceil(span / U_MAX)
    length = span / panels
    y = math.pi / length
    r = y + np.sqrt(1.0 + y * y)
    n = np.ceil(np.log(np.maximum(size[kept] / tol, 1.0)) / (2.0 * np.log(r)))
    points = (np.minimum(np.maximum(n, N_MIN), N_MAX_BORDER) + N_EXTRA).astype(np.int64)
    # every node: its segment (a place in `kept`), its panel there and its number in the panel
    nodes = panels.astype(np.int64) * points
    of = np.repeat(np.arange(len(kept)), nodes)
    panel, number = np.divmod(np.arange(len(of)) - (np.cumsum(nodes) - nodes)[of], points[of])
    # the rules on [0, 1] with the numbers of points that occur, one after the other
    orders, rule = np.unique(points, return_inverse=True)
    s, w = np.concatenate([np.empty((2, 0)), *(np.array(_gauss01(one)) for one in orders.tolist())],
                          axis=1)
    at = (np.cumsum(orders) - orders)[rule[of]] + number
    return kept[of], tau_0[kept[of]] + (panel + s[at]) * length[of], length[of] * w[at]


def _border_geometry(p, q, tol):
    """The geometry of the border rule for n pairs of rectangles (Sec. 5.6 'Border rule' a-f, h):
    the distances R_k = |d| cosh tau_k and the real weights C_n,ab(k) (dtau included), so that
    M_ab = int_p int_q phi_a K phi_b dS' dS = sum_k sum_n C_n,ab(k) Hat H_n(R_k), k over the nodes
    of the pair, phi the basis 1, x - x_c, y - y_c about the centre of the own cell. Neither the
    kernel nor the stack nor the frequency enters. The nodes of a pair stand together, in the order
    of its segments (`_border_segments`), within a segment in ascending tau. Every operation acts on
    each segment or node with the numbers of its own pair, so no digit of a pair depends on the
    others (D153).

    p, q : the cells (observation, source), x0, y0, x1, y1, float arrays (4, n); tol : eps, relative
    to the self term of the larger cell of the pair. Returns (pair, R, C), shapes (K,), (K,) and
    (4, 3, 3, K): the cell pair of each node, ascending, its distance and its weights, C's index
    n - 2, a, b, node. Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix` (through
    `_border_rule`)."""
    segments = _border_segments(p, q)    # steps a, b
    distance = np.abs(segments.d)
    tau_0, tau_1 = np.arcsinh(segments.t_0 / distance), np.arcsinh(segments.t_1 / distance)
    size = _segment_sizes(segments, tau_1 - tau_0, p, q)    # step d
    of, tau, weights = _segment_nodes(tau_0, tau_1, size, tol)    # step e
    # step f: t = |d| sinh tau, R = |d| cosh tau
    terms = _segment_terms(segments, of, distance[of] * np.sinh(tau), p, q)
    return segments.pair[of], distance[of] * np.cosh(tau), terms * weights


def _affine(t, cell):
    """The weight t of a cell in the basis 1, x - x_c, y - y_c (Sec. 5.6 'Border rule' a): "1" =
    1, "+x" = 1/2 + (x - x_c)/a, "-x" = 1/2 - (x - x_c)/a, "+y", "-y" likewise, as a tuple of
    (index, coefficient) without the zero ones; cell (4, n), the coefficients numbers or arrays
    (n,). Serves `cell_pair_integral`, `a_element`, `v_element`, `z_matrix` (through
    `_border_rule`)."""
    if t == "1":
        return ((0, 1.0),)
    sign = 1.0 if t[0] == "+" else -1.0
    if t[1] == "x":
        return ((0, 0.5), (1, sign / (cell[2] - cell[0])))
    return ((0, 0.5), (2, sign / (cell[3] - cell[1])))


def _border_rule(request, p, q, tol):
    """Sec. 5.6 'Border rule' for n cell pairs (p observation, q source) with the same kernel
    objects, one pass for every integral of the request: the geometry once (`_border_geometry`), Hat
    H_2 ... Hat H_5 at its distances once per kind (`repeated_integrals`), then for each (a, b) a
    weight pair of the kind needs M_ab = sum_k sum_n C_n,ab(k) Hat H_n(R_k) (step f: at every node
    over n, then over the nodes of each pair in their order), and I = sum_ab alpha_a beta_b M_ab. An
    integral depends neither on the others of the request (M_11 of K^Phi is one value per cell pair,
    step g) nor on the other pairs of the array: a single pair is an array of one (step h, D153).

    Serves `cell_pair_integral`, `a_element`, `v_element` (through `_pair`) and `z_matrix` (through
    `_ClosePairs.add_border`).
    request: tuple of (kind, kernel object, tuple of weight pairs (t_p, t_q)), kinds distinct; p, q:
    the cells, float arrays (4, n); tol: as `_border_geometry`. A distance above the kernel's
    rho_max by at most RHO_CLIP (relative) is taken as rho_max; RuntimeError beyond, naming the
    first such pair (the corner distance `_check_kernel` compares with rho_max is the largest
    distance, so only rounding is expected). Returns a dict (kind, t_p, t_q) -> I(p, q), a complex
    array (n,); 0 for a pair without any node."""
    count = p.shape[1]
    pair, rho, weights = _border_geometry(p, q, tol)
    values = {}
    for kind, kernel, pairs in request:
        rho_max = float(kernel.rho_max)
        above = rho > rho_max * (1.0 + RHO_CLIP)
        if above.any():
            one = pair[np.argmax(above)]
            reach = float(np.max(rho[pair == one]))
            raise RuntimeError(f"border rule: a distance {reach!r} between the cells "
                               f"{tuple(p[:, one].tolist())!r} and {tuple(q[:, one].tolist())!r} "
                               f"lies above the kernel's rho_max = {rho_max!r}")
        h = kernel.repeated_integrals(np.minimum(rho, rho_max))
        moments = {}
        for t_p, t_q in pairs:
            # step f: I = sum_ab alpha_a beta_b M_ab; M_ab formed once per kind (step g)
            value = np.zeros(count, dtype=complex)
            for a, alpha in _affine(t_p, p):
                for b, beta in _affine(t_q, q):
                    if (a, b) not in moments:
                        # step f: M_ab, over n = 2 ... 5 at every node, then node by node
                        # (`np.bincount` adds the entries of each pair one after the other)
                        at_node = _weighted_sum(weights[:, a, b], h)
                        moment = np.empty(count, dtype=complex)
                        moment.real = np.bincount(pair, at_node.real, count)
                        moment.imag = np.bincount(pair, at_node.imag, count)
                        moments[a, b] = moment
                    value += alpha * beta * moments[a, b]
            values[kind, t_p, t_q] = value
    return values


def _pair(request, stack, p, q, given, sides=None):
    """Classification (step 4), choice of the rule (Sec. 5.6 'Which rule', `_rule_of`; D135) and of
    its orders (steps 5, 6; D55, D96, D97), the form of the near pass (D117) and the rule, for
    checked arguments; one pass of the rule for every integral of the request (Sec. 5.6 'Sharing
    within a cell pair'). Rule "border": the border rule for a gap within BORDER_GAP diameters, the
    far rule beyond. Rule "product": the near rule for a near pair, the far rule for a far one. A
    gap exactly on a limit of diameters belongs to the closer range (`_within`, D150). The far rule
    is the few distances or the product rule ('Which far rule', `_far_rule_of`; D152, D173), the
    latter always if a kernel object has no `wavelength` (`_shortest_wavelength`). Serves
    `cell_pair_integral`, `a_element`, `v_element`, `z_matrix`, and `pymom.ports.b_filament`,
    `pymom.ports.port_impedance` (`pymom.ports._python_integrals`).

    request: tuple of (kind, kernel object for (z_p | z_q), tuple of distinct weight pairs
    (t_p, t_q) of WEIGHTS), kinds distinct; the kinds and the pairs in sorted() order (the
    values do not depend on the order). Returns a dict (kind, t_p, t_q) -> `PairResult`, one
    per (kind, pair) of the request, in request order; each value checked by
    `_checks.finite_value`; rule, orders, cell_d, pieces and reported the same for every entry.
    Integrates relative to the lower-left corner of p: p and q are first shifted by
    (-p[0], -p[1]) (Sec. 5.6 'Translation classes'); exact for the cells of `_relative_cells`.

    sides: from a caller that knows the mesh and may reach the few distances, the sides of p and of
    q along x and y, ((a_x, a_y), (c_x, c_y)), as `_grid_sides` gives them; None: the differences of
    the coordinates. Only the points and weights of the few distances take them (step b), as in the
    fill: x1 - x0 of two rounded coordinates may differ from them in the last digit, and a distance
    on the joint of two pieces of a kernel table then comes from the other piece (D151).
    """
    # integrate relative to the lower-left corner of p (Sec. 5.6 'Translation classes');
    # for the cells of `_relative_cells` the corner is (0.0, 0.0) and the shift is exact
    x0, y0 = p[0], p[1]
    p = (p[0] - x0, p[1] - y0, p[2] - x0, p[3] - y0, p[4])
    q = (q[0] - x0, q[1] - y0, q[2] - x0, q[3] - y0, q[4])
    near, gap, diameter = _classify(p, q)
    d = min(_level_distance(stack, p[4]), _level_distance(stack, q[4]))
    size = max(p[2] - p[0], p[3] - p[1], q[2] - q[0], q[3] - q[1])
    cell_d = size / d if math.isfinite(d) else 0.0
    reported = ()
    position = "near" if near else "far"
    wavelength = _shortest_wavelength([kernel for _, kernel, _ in request])
    pair_rule = _rule_of(given)
    if pair_rule == "border" and _within(gap, BORDER_GAP, diameter):
        # the arrays of the fill (`_ClosePairs.add_border`) with one pair
        tol = given.get("pair_tol", PAIR_TOL)
        found = _border_rule(request, *(np.array(cell[:4], dtype=float)[:, None]
                                        for cell in (p, q)), tol)
        values = {one: value.tolist()[0] for one, value in found.items()}
        orders = {"pair_tol": tol}
        rule = "border"
        pieces = 0
    elif pair_rule == "product" and near:
        if cell_d > CELL_D_SWITCH:
            n_o = given.get("n_o_thin", N_O_THIN)
            n_u = given.get("n_u_thin", N_U_THIN)
        else:
            n_o = given.get("n_o", N_O)
            n_u = given.get("n_u", N_U)
        n_r = given.get("n_r", N_R)
        form = given.get("near_weights", NEAR_WEIGHTS)
        values, pieces = _near_rule(request, p, q, d, n_o, n_u, n_r, form)
        orders = {"n_o": n_o, "n_u": n_u, "n_r": n_r}
        rule = "near"
        if cell_d > CELL_D_REPORT:
            reported = (f"near pair with cell size / d = {cell_d:.6g} > {CELL_D_REPORT} "
                        "(outside the measured range, D55)",)
    elif _far_rule_of(given) == "moments" and wavelength is not None:
        # the arrays of the fill (`_block_integrals`) with one pair, the same numbers of points
        tol = given.get("far_tol", FAR_TOL)
        corners_p, corners_q = np.array(p[:4])[:, None], np.array(q[:4])[:, None]
        points = _far_points(corners_p, corners_q, np.array([gap]), wavelength, tol)
        if sides is None:
            sides = (p[2] - p[0], p[3] - p[1]), (q[2] - q[0], q[3] - q[1])
        rules = [_axis_rules(np.array([a]), np.array([c]), int(m))
                 for a, c, (m,) in zip(*sides, points)]
        terms = [(n, *pair) for n, (_, _, pairs) in enumerate(request) for pair in pairs]
        found = _far_moments([kernel for _, kernel, _ in request], [None] * len(request),
                             corners_q[:2] - corners_p[:2], rules, np.zeros((2, 1), dtype=np.int64),
                             terms)
        values = {(request[n][0], t_p, t_q): value
                  for (n, t_p, t_q), value in zip(terms, found[:, 0].tolist())}
        orders = {"far_tol": tol}
        rule = "far"
        pieces = 0
    else:
        if _within(gap, FAR_CLOSE_DIAMETERS, diameter):
            n_f = given.get("n_f_close", N_F_CLOSE)
        else:
            n_f = given.get("n_f", N_F)
        values = _far_rule(request, p, q, n_f)
        orders = {"n_f": n_f}
        rule = "far"
        pieces = 0
    results = {}
    for kind, _, pairs in request:
        for t_p, t_q in pairs:
            value = values[kind, t_p, t_q]
            _checks.finite_value(f"cell-pair integral ({rule} rule) is nan or inf, {kind!r} with "
                                 f"the weights {t_p!r}, {t_q!r}", value)
            results[kind, t_p, t_q] = PairResult(value=complex(value), rule=position,
                                                 orders=dict(orders), cell_d=cell_d,
                                                 pieces=pieces, reported=reported)
    return results


def _relative_cells(mesh, lo, hi):
    """The translation key and the cells of the pair (lo observation, hi source) relative to
    the lower-left corner of cell lo, from the grid integers (mom-assembly.md Sec. 5.6
    'Translation classes'; conventions Sec. 2, D114). Serves `a_element`, `v_element`
    (through `_element_sum`), `z_matrix` (through `_ClosePairs`, `_block_pairs`), and
    `pymom.ports.b_filament`, `pymom.ports.port_impedance`.

    Returns (key, p, q): key = (level index of lo, level index of hi, ix1 - ix0, iy1 - iy0,
    jx1 - jx0, jy1 - jy0, jx0 - ix0, jy0 - iy0) as Python ints ((ix0, iy0), (ix1, iy1) the
    vertices 0 and 2 of lo, (jx0, jy0), (jx1, jy1) those of hi); p = (0.0, 0.0, (ix1 - ix0)
    / G, (iy1 - iy0) / G, z of lo), q = ((jx0 - ix0) / G, (jy0 - iy0) / G, (jx1 - ix0) / G,
    (jy1 - iy0) / G, z of hi), G = mesh.grid, each an int difference divided once (correctly
    rounded). p and q are functions of the key: equal keys give equal cells, bit for bit.
    Rectangles only (the vertices 0 and 2 of `CellBlock.vertices`). Trusts a checked `Mesh`.
    """
    corners = []
    for cell in (lo, hi):
        vertices = mesh.blocks[mesh.cell_type[cell]].vertices[mesh.cell_row[cell]]
        corners.append((int(vertices[0][0]), int(vertices[0][1]),
                        int(vertices[2][0]), int(vertices[2][1])))
    (ix0, iy0, ix1, iy1), (jx0, jy0, jx1, jy1) = corners
    key = (int(mesh.cell_level[lo]), int(mesh.cell_level[hi]), ix1 - ix0, iy1 - iy0,
           jx1 - jx0, jy1 - jy0, jx0 - ix0, jy0 - iy0)
    grid = mesh.grid
    p = (0.0, 0.0, (ix1 - ix0) / grid, (iy1 - iy0) / grid, mesh.cells[lo][4])
    q = ((jx0 - ix0) / grid, (jy0 - iy0) / grid, (jx1 - ix0) / grid, (jy1 - iy0) / grid,
         mesh.cells[hi][4])
    return key, p, q


def _grid_sides(key, grid):
    """The sides of the two cells of a translation key (of `_relative_cells`), ((a_x, a_y), (c_x,
    c_y)) in metres: each a grid integer divided once by the grid, the numbers `_side_rules` takes
    in the fill. Serves `a_element`, `v_element` (through `_element_sum`)."""
    a_x, a_y, c_x, c_y = key[2:6]
    return (a_x / grid, a_y / grid), (c_x / grid, c_y / grid)


def _check_weight(name, t):
    """A weight from WEIGHTS. Serves `cell_pair_integral`."""
    if not isinstance(t, str) or t not in WEIGHTS:
        raise ValueError(f"{name} must be one of {WEIGHTS!r}, got {t!r}")
    return t


def cell_pair_integral(kernel, stack, p, t_p, q, t_q, *, orders=None):
    """The cell-pair integral I(p, q) = int_p int_q t_p K t_q dS' dS, border, far or near rule.

    Implements: AD-127a, AD-127b, AD-127c
    Decision: D40, D55, D96, D97, D117, D135, D136, D150, D152, D173

    mom-assembly.md Sec. 5.6 steps 4-6, 'Border rule', 'Few distances', 'Which rule'. p is the
    observation cell, as given (no reordering). The pair is integrated relative to the lower-left
    corner of p (p and q shifted by (-x0_p, -y0_p) in floats; Sec. 5.6 'Translation classes').
    Classification (step 4): near if the footprints touch or overlap and |z_p - z_q| is smaller than
    the larger cell diameter; far otherwise. Which rule (D135), by `orders`: "pair_rule" if given;
    else "border" if "pair_tol" is given; else "product" if a setting of the near rule is given
    ("n_o", "n_u", "n_r", "n_o_thin", "n_u_thin", "near_weights"); else PAIR_RULE. "n_f_close" and
    "n_f" do not choose it. "border": the border rule (AD-127b) when the gap (3-D distance) is at
    most BORDER_GAP diameters, touching or not: line integrals along the shifted sides with the
    repeated integrals of rho K (`repeated_integrals`), node numbers from the tolerance "pair_tol"
    (default PAIR_TOL, relative to the self term of the larger cell); the far rule beyond.
    "product": the near rule for a near pair, the far rule for a far one. Which far rule (D152), in
    this order: the product rule if the pair rule is "product"; "far_rule" if given; the product
    rule if "n_f" or "n_f_close" is given; else FAR_RULE. "moments": the few distances (AD-127c),
    m_x m_y values of the kernel at points of rho' - rho, the numbers of points from the tolerance
    "far_tol" (default FAR_TOL, relative to the largest integral of the pair over all weights), the
    gap, the sides and the wavelength of the kernel object. "product" (step 5): Gauss-Legendre n_f x
    n_f on each cell, n_f = N_F_CLOSE when the gap is at most FAR_CLOSE_DIAMETERS diameters, N_F
    beyond; always for a kernel object without `wavelength`, whatever "far_rule" and "far_tol" say.
    A port table takes the rules of the matrix (D173). A gap exactly on one of the two limits,
    whatever its rounding, belongs to the closer range (D150). Near rule (step 6): mapped outer rule, signed triangles,
    sinh substitution, graded radial rule; n_o / n_u = N_O / N_U for cell size / d <= CELL_D_SWITCH,
    N_O_THIN / N_U_THIN above; reported above CELL_D_REPORT. Pair sizes by D97: d the smaller d of
    the two levels (distance to the nearest other interface or end plane; inf if none), cell size
    the largest side, diameter the larger diagonal.

    kernel : an object with the interface of `tables.KernelTable` for (z_p | z_q): a
             `tables.KernelTable` of `tables.KINDS`, or a port table of `tables.PORT_KINDS`
             (`pymom.ports.VoltageKernelTable`, Q198); its `wavelength` is optional (above)
    stack  : `pymom.tl.Stack` (isotropic or uniaxial layers); the levels lie in it, on no end plane
    p, q   : cells (x0, y0, x1, y1, z), m, x0 < x1, y0 < y1
    t_p, t_q : weights, one of WEIGHTS: "1", "+x" = (x - x0)/a, "-x" = (x1 - x)/a, "+y", "-y"
    orders : None or a dict with keys from ORDER_KEYS: "pair_rule" one of PAIR_RULES, "far_rule" one
             of FAR_RULES, "pair_tol" a real number within PAIR_TOL_RANGE, "far_tol" one within
             FAR_TOL_RANGE, "near_weights" one of NEAR_WEIGHTS_FORMS (default NEAR_WEIGHTS), integer
             values >= 1 for the others; a given key overrides the default for the pairs it applies
             to (D45, D50, D117, D135, D152). "n_f_close" and "n_f" may be given with either pair
             rule and act on the pairs of the far rule only, which then is the product rule: with
             the border rule "n_f_close" on gaps from one to two diameters and "n_f" beyond, while
             the close pairs are set by "pair_tol". The settings of the near rule may not be given
             with "pair_rule" "border" or "pair_tol", nor "pair_tol" with "pair_rule" "product"; nor
             "far_rule" "moments" with the pair rule "product", however chosen, or with "n_f" or
             "n_f_close"; nor "far_tol" where `orders` give the product rule for the far pairs
    Returns a `PairResult`.

    Raises ValueError, before any kernel call, for: a cell not five finite real numbers or
    degenerate; a weight not in WEIGHTS; a bad stack (as `greens._check_stack`); a
    level beyond or on a `pec` or metal plane; orders not a dict, an unknown key, an order not an
    integer >= 1, a "near_weights" value not in NEAR_WEIGHTS_FORMS, a "pair_rule" not in
    PAIR_RULES, a "far_rule" not in FAR_RULES, a "pair_tol" or "far_tol" not a real number within
    its range, or two keys that exclude each other (above); a kernel object without the interface,
    with an unknown kind, a `same_level` that does not match z_p == z_q, rho_max below the largest
    lateral distance between the cells, or a `wavelength` that is not a real number > 0 (inf
    admitted). After the kernel calls: a nan or inf sum (`_checks.finite_value`).
    """
    p = _cell("p", p)
    q = _cell("q", q)
    t_p = _check_weight("t_p", t_p)
    t_q = _check_weight("t_q", t_q)
    greens._check_stack(stack)
    _check_level(stack, p[4])
    _check_level(stack, q[4])
    given = _check_orders(orders)
    _check_kernel(kernel, p, q)
    return _pair(((kernel.kind, kernel, ((t_p, t_q),)),), stack, p, q, given)[
        (kernel.kind, t_p, t_q)]


# ========================================================================= elements


@dataclass(frozen=True)
class ElementResult:
    """Result of `a_element` and `v_element`.

    Implements: AD-127, AD-128

    value      : a_ij or v_ij, complex, Ohm
    near_pairs : the number of cell-pair terms of the sum whose pair is near (its position, step
                 4 of mom-assembly.md Sec. 5.6; not the rule that computed it, `PairResult`)
    far_pairs  : the number whose pair is far
    max_cell_d : the largest `cell_d` of the near terms; 0.0 if none
    reported   : the union of the pair reports (sorted tuple of strings)
    settings   : the `orders` entries given (D50)
    """

    value: complex
    near_pairs: int
    far_pairs: int
    max_cell_d: float
    reported: tuple
    settings: dict


def _lookup(kernels, kind, z_p, z_q):
    """The kernel object for (kind, z_p, z_q), else (kind, z_q, z_p) (reciprocity, Sec. 5.3
    "Several levels"). Serves `a_element`, `v_element`, `z_matrix`."""
    for key in ((kind, z_p, z_q), (kind, z_q, z_p)):
        if key in kernels:
            return kernels[key]
    raise ValueError(f"kernels has no entry for {(kind, z_p, z_q)!r} or {(kind, z_q, z_p)!r}")


def _element_terms(mesh, i, j, weights_of):
    """The cell-pair terms of an element in the canonical order (Sec. 5.6 step 8; WP-06c
    Sec. 4.1 "Symmetry by construction").

    Serves `a_element`, `v_element`. The half functions (cell, local edge, sigma)
    of i and j are read from the edge records (`_halves`, S^+ first); for each cell p of i and q
    of j (with the weight and sign given by weights_of(half)), the integral is taken with the
    cell of lower index as observation cell; for p = q the weight of the function of lower
    index goes to the observation side. Returns a list of (lo, t_lo, s_lo, hi, t_hi, s_hi),
    sorted by (lo, hi, t_lo, t_hi).
    """
    terms = []
    halves_j = _halves(mesh, j)
    for half_i in _halves(mesh, i):
        p = half_i[0]
        t_i, s_i = weights_of(half_i)
        for half_j in halves_j:
            q = half_j[0]
            t_j, s_j = weights_of(half_j)
            if p < q or (p == q and i <= j):
                terms.append((p, t_i, s_i, q, t_j, s_j))
            else:
                terms.append((q, t_j, s_j, p, t_i, s_i))
    terms.sort(key=lambda term: (term[0], term[3], term[1], term[4]))
    return terms


def _check_kernels(kernels):
    """The `kernels` argument checked: a mapping (Sec. 4.3). Serves `a_element`, `v_element`,
    `z_matrix`."""
    if not isinstance(kernels, Mapping):
        raise ValueError(f"kernels must be a mapping (kind, z_p, z_q) -> table, got {kernels!r}")


def _check_levels(mesh, i, j, stack):
    """The levels of the cells of rooftops i and j checked against the stack (`_check_level`).
    Serves `a_element`, `v_element`."""
    for k in (i, j):
        for cell in mesh.rooftops[k][:2]:
            _check_level(stack, mesh.cells[cell][4])


def _element_checks(mesh, i, j, kernels, stack, omega, orders):
    """The checks of one element call before any kernel object is looked up: mesh, i, j,
    omega, the stack, kernels as a mapping, the levels of the cells of i and j, orders (in this
    order). Serves `a_element`, `v_element` (through `_element`). Returns the checked
    (i, j, omega, orders given)."""
    _check_mesh(mesh)
    i = _index(mesh, "i", i)
    j = _index(mesh, "j", j)
    omega = _checks.positive("omega", omega)
    greens._check_stack(stack)
    _check_kernels(kernels)
    _check_levels(mesh, i, j, stack)
    given = _check_orders(orders)
    return i, j, omega, given


def _element_kernels(mesh, terms, kernels, kind):
    """The kernel object of each term (`_lookup`), checked for its cell pair (`_check_kernel`)
    before any integral. Serves `a_element`, `v_element` (through `_element`). Returns the list
    of kernel objects, in the order of the terms.
    """
    tables_of = []
    for lo, _, _, hi, _, _ in terms:
        p, q = mesh.cells[lo], mesh.cells[hi]
        kernel = _lookup(kernels, kind, p[4], q[4])
        _check_kernel(kernel, p, q, kind)
        tables_of.append(kernel)
    return tables_of


def _plan_add(plan, terms, tables_of, kind):
    """Adds the cell-pair terms of one element and kind to the plan (Sec. 5.6 'Sharing within
    a cell pair'): for each term (lo, t_lo, s_lo, hi, t_hi, s_hi) and its kernel object (the
    list `tables_of` of `_element_kernels`, in the order of the terms), (t_lo, t_hi) is added to
    plan[(lo, hi)][kind] = (kernel, set of weight pairs). The plan holds, per cell pair, the
    kinds and weight pairs the caller's terms need. Serves `a_element`, `v_element` (through
    `_element`)."""
    for term, kernel in zip(terms, tables_of):
        lo, t_lo, _, hi, t_hi, _ = term
        entry = plan.setdefault((lo, hi), {})
        if kind not in entry:
            entry[kind] = (kernel, set())
        entry[kind][1].add((t_lo, t_hi))


def _element_sum(mesh, stack, given, kind, terms, factor_of, cache, plan):
    """The sum of factor_of(term) I(term) over the cell-pair terms of an element, in their
    canonical order (`_element_terms`; Sec. 5.6 step 8), for checked arguments.

    Serves `a_element`, `v_element` (through `_element`, a fresh dict `cache` per call). Each
    I(term) is taken from `cache` under the key (kind, lower cell, its weight, higher cell, its
    weight). On a miss, the plan's entry of the cell pair (`_plan_add`) is removed from the
    plan, the cell pair's relative cells are formed from the grid integers (`_relative_cells`),
    and one pass of `_pair` on them computes every integral the entry lists (all its weight
    pairs; Sec. 5.6 'Sharing within a cell pair'), stored in `cache`; the sides of the cells go
    with them, from the grid integers as in the fill (`_grid_sides`). Returns (sum, near terms,
    far terms, largest near cell_d, set of reports); the counts are per term of this sum
    (`ElementResult`).
    """
    total = 0j
    near = far = 0
    max_cell_d = 0.0
    reports = set()
    for term in terms:
        lo, t_lo, _, hi, t_hi, _ = term
        key = (kind, lo, t_lo, hi, t_hi)
        if key not in cache:
            # the plan covers every term of the element (`_plan_add` before the sum): a cell
            # pair missing here is an internal error, and plan.pop raises KeyError
            entry = plan.pop((lo, hi))
            of_cells, p, q = _relative_cells(mesh, lo, hi)
            request = tuple((k, kernel, tuple(sorted(pairs)))
                            for k, (kernel, pairs) in sorted(entry.items()))
            results = _pair(request, stack, p, q, given, _grid_sides(of_cells, mesh.grid))
            for (k, t_a, t_b), res in results.items():
                cache[(k, lo, t_a, hi, t_b)] = res
        res = cache[key]
        if res.rule == "near":
            near += 1
            max_cell_d = max(max_cell_d, res.cell_d)
        else:
            far += 1
        reports.update(res.reported)
        total += factor_of(term) * res.value
    return total, near, far, max_cell_d, reports


def _element(mesh, i, j, kernels, stack, omega, orders, kind, rules):
    """The checked sum over the cell-pair terms of an element. Serves `a_element`,
    `v_element`.

    Checks mesh, i, j, omega, the stack and the levels, orders (`_element_checks`), and every
    needed kernel object (`_element_kernels`) before any integral; then sums factor_of(term)
    I(term) in the canonical order of `_element_terms` (`_element_sum` with a fresh cache:
    each distinct integral evaluated once per call; the plan of its cell pairs by `_plan_add`,
    one pass per cell pair). rules = (weights_of, factor_of) of `_a_rules` or `_v_rules`.
    Returns (sum, omega, near count, far count, largest near cell_d, reports, settings).
    """
    i, j, omega, given = _element_checks(mesh, i, j, kernels, stack, omega, orders)
    weights_of, factor_of = rules
    terms = _element_terms(mesh, i, j, weights_of)
    tables_of = _element_kernels(mesh, terms, kernels, kind)
    plan = {}
    _plan_add(plan, terms, tables_of, kind)
    total, near, far, max_cell_d, reports = _element_sum(
        mesh, stack, given, kind, terms, factor_of, {}, plan)
    return total, omega, near, far, max_cell_d, tuple(sorted(reports)), given


def _perpendicular(mesh, i, j):
    """True if the normals of edges i and j are orthogonal (e_i . e_j = 0), read from the edge
    records (`edge_normal`). Serves `a_element`, `l_element`, and `z_matrix` (through
    `_l_value`)."""
    n_i, n_j = mesh.edge_normal[i], mesh.edge_normal[j]
    return bool(n_i[0] * n_j[0] + n_i[1] * n_j[1] == 0.0)


def _a_rules(mesh, i, j):
    """The weights and the factor of the cell-pair terms of a_ij (Sec. 5.6 step 3), for
    parallel functions i, j, read from the edge records and `_RECT_HALF` (the axis of the
    current from the half function of S_i^+). Serves `a_element`.
    Returns (weights_of, factor_of) for `_element_terms` and `_element_sum`."""
    axis = _half(_halves(mesh, i)[0])[0]

    def _weights_of(half):
        """Weight and direction factor sigma o(l) of a half function (cell, local edge l,
        sigma) (`_half`). Serves `a_element`."""
        _, weight, direction = _half(half)
        return weight, direction

    def _factor_of(term):
        """The factor d_p d_q / (w_p w_q) of a cell-pair term, d the direction factors.
        Serves `a_element`."""
        lo, _, s_lo, hi, _, s_hi = term
        return s_lo * s_hi / (_width(mesh, lo, axis) * _width(mesh, hi, axis))

    return _weights_of, _factor_of


def _a_value(omega, total):
    """a_ij = j omega mu_0 (e_i . e_j) total, total the sum of the terms I(p, q)/(w_p w_q) of
    parallel rooftops (e_i . e_j = 1; Sec. 5.6 step 3); a number or an array. Serves `a_element`,
    `z_matrix`."""
    e_dot = 1.0
    return 1j * omega * tl.MU_0 * e_dot * total


def _v_rules(mesh):
    """The weights and the factor of the cell-pair terms of v_ij (Sec. 5.6 step 2). Serves
    `v_element`. Returns (weights_of, factor_of) for `_element_terms` and `_element_sum`."""

    def _weights_of(half):
        """Weight "1" and sign sigma of a half function (cell, local edge, sigma), sigma read
        from the block `signs` (`_halves`). Serves `v_element`."""
        _, _, sigma = half
        return "1", sigma

    def _factor_of(term):
        """The factor sigma_p sigma_q / (A_p A_q) of a cell-pair term. Serves `v_element`."""
        lo, _, s_lo, hi, _, s_hi = term
        return s_lo * s_hi / (_area(mesh, lo) * _area(mesh, hi))

    return _weights_of, _factor_of


def _v_value(omega, total):
    """v_ij = total / (j omega eps_0), total the sum of sigma_p sigma_q I_Phi(p, q)/(A_p A_q)
    (the derived form, D41; Sec. 5.6 step 2); a number or an array. Serves `v_element`,
    `z_matrix`."""
    return total / (1j * omega * tl.EPS_0)


def a_element(mesh, i, j, kernels, stack, omega, *, orders=None):
    """The vector-potential part a_ij of the matrix element.

    Implements: AD-127, AD-127c
    Decision: D40, D55, D152

    mom-assembly.md Sec. 5.3, 5.6 step 3: a_ij = j omega mu_0 (e_i . e_j) sum_{p,q}
    int_p int_q t_i^p G^A_xx(rho; z_p|z_q) t_j^q dS' dS, t the scalar factor of step 1:
    T_i = e_i t / w on a cell of width w across the current, with t the rising weight along
    e_i on S_i^+ and the falling one on S_i^- ("+x"/"-x" or "+y"/"-y"); so each cell-pair
    term is I(p, q) / (w_p w_q) with I by `cell_pair_integral`. Each term with the lower cell
    index as observation cell, summed in the canonical order (step 8): a_element(i, j) equals
    a_element(j, i) exactly. Exactly 0 for perpendicular functions, without any kernel call
    (after the checks of mesh, i, j, omega, stack, kernels as a mapping, levels and orders).

    mesh    : `Mesh`
    i, j    : rooftop indices, integers 0 <= i, j < N (i the testing function)
    kernels : mapping (kind, z_p, z_q) -> kernel object (the interface of
              `tables.KernelTable`); "g_a_xx" is used, looked up for (z_p, z_q), else
              (z_q, z_p). The caller is responsible that the tables match omega.
    stack   : `pymom.tl.Stack` (isotropic or uniaxial layers); the levels lie in it, on no end plane
    omega   : angular frequency, rad/s, > 0
    orders  : None or a dict of settings of the cell-pair rules (`cell_pair_integral`: "pair_rule",
              "pair_tol", "far_rule", "far_tol", the orders of the product rule), applied to every
              pair
    Returns an `ElementResult` (value in Ohm).

    Raises ValueError, before any kernel call, for: mesh not a `Mesh`; i, j not integers in
    0 ... N - 1; omega not a finite real number > 0; a bad stack, level or orders (as
    `cell_pair_integral`); kernels not a mapping; a needed kernel object missing, of the
    wrong kind, with a wrong `same_level` or `wavelength`, or with rho_max below the largest lateral
    distance of its cell pair. After the kernel calls: a nan or inf sum (`_checks.finite_value`).
    """
    _check_mesh(mesh)
    i = _index(mesh, "i", i)
    j = _index(mesh, "j", j)
    if _perpendicular(mesh, i, j):
        _checks.positive("omega", omega)
        greens._check_stack(stack)
        _check_kernels(kernels)
        _check_levels(mesh, i, j, stack)
        settings = _check_orders(orders)
        return ElementResult(value=0j, near_pairs=0, far_pairs=0, max_cell_d=0.0,
                             reported=(), settings=settings)
    total, omega, near, far, max_cell_d, reports, given = _element(
        mesh, i, j, kernels, stack, omega, orders, "g_a_xx", _a_rules(mesh, i, j))
    value = _a_value(omega, total)
    _checks.finite_value(f"a_element({i}, {j}) is nan or inf", value)
    return ElementResult(value=value, near_pairs=near, far_pairs=far, max_cell_d=max_cell_d,
                         reported=reports, settings=given)


def _width(mesh, cell, axis):
    """The width w of a cell across a current along `axis` ("x" or "y", from `_RECT_HALF`),
    from `Mesh.cells`: the y-extent for "x", the x-extent for "y". Serves `a_element`,
    `z_matrix` (through `_rooftop_halves`)."""
    c = mesh.cells[cell]
    return c[3] - c[1] if axis == "x" else c[2] - c[0]


def v_element(mesh, i, j, kernels, stack, omega, *, orders=None):
    """The scalar-potential part v_ij of the matrix element (the derived form, D41).

    Implements: AD-128, AD-127c
    Decision: D40, D41, D55, D152

    mom-assembly.md Sec. 5.3, 5.6 step 2: v_ij = (1 / (j omega eps_0)) sum_{p,q}
    sigma_i^p sigma_j^q I_Phi(p, q) / (A_p A_q), sigma = +1 on S^+ and -1 on S^-,
    I_Phi(p, q) = int_p int_q K^Phi(rho; z_p|z_q) dS' dS by `cell_pair_integral` with
    weights "1"; not the printed (128) (Q59, D41). Lower cell index as observation cell,
    canonical sum order (step 8): v_element(i, j) equals v_element(j, i) exactly.

    Arguments, return value and errors as `a_element`, with kind "k_phi"; perpendicular
    functions are not zero here.
    """
    total, omega, near, far, max_cell_d, reports, given = _element(
        mesh, i, j, kernels, stack, omega, orders, "k_phi", _v_rules(mesh))
    value = _v_value(omega, total)
    _checks.finite_value(f"v_element({i}, {j}) is nan or inf", value)
    return ElementResult(value=value, near_pairs=near, far_pairs=far, max_cell_d=max_cell_d,
                         reported=reports, settings=given)


def _area(mesh, cell):
    """The area A_p of a cell. Serves `v_element`, `z_matrix` (through `_rooftop_halves`), and
    `pymom.ports.b_filament`, `pymom.ports.port_impedance` (A_p and the feed area A_e)."""
    c = mesh.cells[cell]
    return (c[2] - c[0]) * (c[3] - c[1])


# =================================================================== ohmic part, b_i


def _z_value(name, value):
    """One surface impedance checked: a finite number, real or complex, not bool
    (`_checks.finite_number`), with Re >= 0 (passive; conventions Sec. 1); returned as a
    complex. Serves `l_element`, `z_matrix` (through `_check_z_s`)."""
    z = _checks.finite_number(name, value)
    if not z.real >= 0.0:
        raise ValueError(f"{name} must have a real part >= 0 (passive conductor), got {value!r}")
    return z


def _check_z_s(mesh, z_s):
    """The `z_s` argument checked (Sec. 4.3, Q193): one number for all cells; a 1-D sequence or
    NumPy array with one number per cell (the order of `mesh.cells`); or a 2-D NumPy array (2,
    number of cells), row 0 for the current along x, row 1 for the current along y (AS-071b); each
    number by `_z_value`. Metal data (a dict, `pymom.metal.Metal`) are refused: they need a
    frequency (`pymom.metal.cell_impedances`). Serves `l_element`, `z_matrix`, and
    `pymom.sweep.frequency_sweep`. Returns two tuples of complex, one number per cell, for the
    current along x and along y."""
    count = len(mesh.cells)
    if isinstance(z_s, numbers.Number) and not isinstance(z_s, (bool, np.bool_)):
        row = (_z_value("z_s", z_s),) * count
        return row, row
    if isinstance(z_s, np.ndarray) and z_s.shape == (2, count):
        return tuple(tuple(_z_value(f"z_s[{n}, {k}]", v) for k, v in enumerate(row))
                     for n, row in enumerate(z_s))
    needed = (f"z_s must be a number, a 1-D sequence of {count} numbers (one per cell) or a NumPy "
              f"array (2, {count}) (one per direction of the current and cell)")
    if isinstance(z_s, (str, bytes, bool, np.bool_, Mapping)) or (
            isinstance(z_s, np.ndarray) and z_s.ndim != 1):
        raise ValueError(f"{needed}, got {z_s!r}")
    try:
        items = tuple(z_s)
    except TypeError:
        raise ValueError(f"{needed}, got {z_s!r}") from None
    if len(items) != count:
        raise ValueError(f"z_s must have one entry per cell ({count}), got {len(items)}")
    row = tuple(_z_value(f"z_s[{k}]", v) for k, v in enumerate(items))
    return row, row


def _l_value(mesh, i, j, z_cell):
    """l_ij for checked i, j and the surface impedances z_cell of the cells for the current along x
    and along y, the two rows of `_check_z_s` (Sec. 5.6 step 7; the closed forms of AD-129). Serves
    `l_element`, `z_matrix`.

    0 for perpendicular functions. Otherwise the sum, over the cells p common to S_i and S_j
    (in the order S_i^+, S_i^-), of Z_s(p) int_p T_i . T_j dS = Z_s(p) d_i d_j a_p m / w
    (mom-assembly.md Sec. 5.2 "Half functions"): the half functions (cell, local edge l,
    sigma) of i and j read from the edge records (`_halves`), d_i, d_j their direction factors
    sigma o(l) and the axis from `_RECT_HALF` (`_half`), a_p the length of p along the current,
    w its width across it (from `Mesh.cells`), and m = int_0^1 s^2 ds = 1/3 when both have the
    same local edge on p (the same weight), m = int_0^1 s (1 - s) ds = 1/6 otherwise (the
    opposite side: a rising and a falling weight). Z_s(p) is that of the axis of the two functions
    (AS-071b). Cells on different levels are never common, so different levels give 0.
    """
    if _perpendicular(mesh, i, j):
        return 0j
    halves_j = _halves(mesh, j)
    total = 0j
    for half_i in _halves(mesh, i):
        p, l_p = half_i[0], half_i[1]
        axis, _, d_i = _half(half_i)
        for half_j in halves_j:
            q, l_q = half_j[0], half_j[1]
            if p != q:
                continue
            _, _, d_j = _half(half_j)
            c = mesh.cells[p]
            if axis == "x":
                a_p, w, z_row = c[2] - c[0], c[3] - c[1], z_cell[0]
            else:
                a_p, w, z_row = c[3] - c[1], c[2] - c[0], z_cell[1]
            m = 1.0 / 3.0 if l_p == l_q else 1.0 / 6.0
            total += z_row[p] * (d_i * d_j * a_p * m / w)
    return total


def l_element(mesh, i, j, *, z_s=0):
    """The ohmic part l_ij of the matrix element.

    Implements: AD-129
    Decision: D40

    mom-assembly.md Sec. 5.3, 5.6 step 7: l_ij = sum_p Z_s(p) int_p T_i . T_j dS over the
    cells p common to S_i and S_j (Z_s per cell stays under the integral, and is that of the
    direction of the two rooftops, AD-129 conventions), in closed form per cell (Sec. 5.6 step
    1, peak 1/w): a_p / (3 w) for a cell in the same position in both rooftops (the self term
    i = j: (a_- + a_+)/(3 w) for equal Z_s), a_p / (6 w) for the cell shared by two collinear
    neighbours. 0 for perpendicular functions, disjoint supports and different levels. No omega:
    Z_s is given per call (Q193) for the frequency of the caller.

    mesh : `Mesh`
    i, j : rooftop indices, integers 0 <= i, j < N
    z_s  : surface impedance, Ohm per square: one number for all cells; a 1-D sequence or
           NumPy array with one number per cell (the order of `mesh.cells`); or a NumPy array (2,
           number of cells), row 0 for the current along x, row 1 for the current along y
           (`pymom.metal.cell_impedances(...).values`); each finite, Re z_s >= 0 (passive);
           default 0 (perfect conductor)
    Returns a complex, Ohm.

    Raises ValueError for: mesh not a `Mesh`; i, j not integers in 0 ... N - 1; z_s not a
    number, a 1-D sequence of the length of `mesh.cells` or a NumPy array of shape (2, that
    length) (a list of two lists is refused); an entry not a finite number (nan, inf, bool, a
    string) or with Re < 0.
    """
    _check_mesh(mesh)
    i = _index(mesh, "i", i)
    j = _index(mesh, "j", j)
    z_cell = _check_z_s(mesh, z_s)
    return _l_value(mesh, i, j, z_cell)


@dataclass(frozen=True)
class ExcitationResult:
    """Result of `b_element`.

    Implements: AD-130
    Decision: D99

    value    : b_i, complex, V
    settings : {"n_b": n_b} when n_b is given and differs from N_B, else empty (D50)
    """

    value: complex
    settings: dict


def _field_value(e_field, x, y, z):
    """e_field(x, y, z) called once at a node and checked: a pair of finite numbers, real or
    complex (`_checks.finite_number`); returned as (E_x, E_y), complex. Serves `b_element`."""
    value = e_field(x, y, z)
    where = f"e_field({x!r}, {y!r}, {z!r})"
    if isinstance(value, (str, bytes)):
        items = None
    else:
        try:
            items = tuple(value)
        except TypeError:
            items = None
    if items is None or len(items) != 2:
        raise ValueError(f"{where} must return a pair (E_x, E_y), got {value!r}")
    return (_checks.finite_number(f"{where}[0] (E_x)", items[0]),
            _checks.finite_number(f"{where}[1] (E_y)", items[1]))


def b_element(mesh, i, e_field, *, n_b=None):
    """The excitation element b_i = int_{S_i} T_i . E^e dS.

    Implements: AD-130
    Decision: D99

    mom-assembly.md Sec. 5.3, 5.6 step 7 ("b_i by the far rule on each cell"; Q189): an
    n_b x n_b Gauss-Legendre rule on each of the two cells of rooftop i (S_i^+ first), with
    T_i = e_i t / w (Sec. 5.6 step 1: t the rising weight on S_i^+, the falling one on S_i^-,
    w the width across the current), so the integrand at a node is t / w times the component
    of E^e along e_i. The sums are sequential (cells, then x nodes, then y nodes).

    mesh    : `Mesh`
    i       : rooftop index, integer 0 <= i < N
    e_field : callable e_field(x, y, z) -> (E_x, E_y), V/m, real or complex; called once per
              node with float arguments, z the level of rooftop i
    n_b     : None (default N_B) or the number of Gauss-Legendre points per coordinate and
              cell, an integer >= 1
    Returns an `ExcitationResult` (value in V).

    Raises ValueError for: mesh not a `Mesh`; i not an integer in 0 ... N - 1; e_field not
    callable; n_b not an integer >= 1. After an e_field call: a value that is not a pair of
    finite numbers (nan, inf, a wrong shape), naming the node. After the sum: a nan or inf sum
    (`_checks.finite_value`, Sec. 4a), e.g. finite node values whose sum overflows.
    """
    _check_mesh(mesh)
    i = _index(mesh, "i", i)
    if not callable(e_field):
        raise ValueError(f"e_field must be callable e_field(x, y, z) -> (E_x, E_y), "
                         f"got {e_field!r}")
    n = N_B if n_b is None else _checks.integer("n_b", n_b, 1)
    settings = {"n_b": n} if n != N_B else {}
    # the two half functions (S_i^+ first) from the edge records, the axis, weight and
    # direction factor of each from `_RECT_HALF` (WP-09a-2, Q303 (a))
    s, w = _gauss01(n)
    total = 0j
    for half in _halves(mesh, i):
        c = mesh.cells[half[0]]
        axis, t, direction = _half(half)
        a_x, a_y = c[2] - c[0], c[3] - c[1]
        width = a_y if axis == "x" else a_x
        xs = [float(v) for v in c[0] + a_x * s]
        ys = [float(v) for v in c[1] + a_y * s]
        wxs = [float(v) for v in a_x * w]
        wys = [float(v) for v in a_y * w]
        for x, wx in zip(xs, wxs):
            for y, wy in zip(ys, wys):
                e_x, e_y = _field_value(e_field, x, y, c[4])
                e_along = e_x if axis == "x" else e_y
                total += wx * wy * (direction * _weight(t, c, x, y) / width) * e_along
    _checks.finite_value(f"b_i of rooftop {i} is nan or inf", total)
    return ExcitationResult(value=total, settings=settings)


# ==================================================================== kernel tables


def _rooftop_levels(mesh):
    """The levels z that carry at least one rooftop (an inner edge), ascending: the entries of
    `Mesh.levels` at the `cell_level` of the cells S^+ of the inner edges, read from the edge
    records (`edge_type`, `edge_cells`). Serves `mesh_kernels`, `z_matrix`, and
    `pymom.ports.port_kernels`, `pymom.ports.b_filament`, `pymom.ports.port_impedance` (the
    port levels, Q210 (b))."""
    inner = mesh.edge_type == EDGE_TYPES.index("inner")
    indices = {int(n) for n in mesh.cell_level[mesh.edge_cells[inner, 0]]}
    return tuple(mesh.levels[n] for n in sorted(indices))


def _level_box(mesh, z):
    """The bounding box (x0, y0, x1, y1) of the cells on level z (AD-145b conventions).
    Serves `mesh_kernels`, and `pymom.ports.port_kernels`, `pymom.ports.port_impedance` (the
    rho_max of the port tables and the k_table check)."""
    on = [c for c in mesh.cells if c[4] == z]
    return (min(c[0] for c in on), min(c[1] for c in on), max(c[2] for c in on),
            max(c[3] for c in on))


_TABLE_KEYWORDS = tuple(
    name for name, par in inspect.signature(tables.kernel_table).parameters.items()
    if par.kind is inspect.Parameter.KEYWORD_ONLY)
"""The settings keywords of `tables.kernel_table` (tau_tab, c_n, n_start, n_max, max_split,
c_lambda since WP-08g), taken by every table. Serves `mesh_kernels`."""


def _level_pairs(levels):
    """The pairs (z_m, z_n), z_m <= z_n, of the ascending `levels` in the order of the tables: the
    pairs of a level with itself, then z_m < z_n, both ascending. Serves `mesh_kernels`,
    `pymom.vias.via_kernels`."""
    return [(z, z) for z in levels] + [
        (levels[a], levels[b]) for a in range(len(levels)) for b in range(a + 1, len(levels))]


def _taken_options(same_level):
    """The option names a table of one level, or of two, takes. Serves `mesh_kernels`,
    `pymom.vias.via_kernels`."""
    driver = tables._SAME_LEVEL_KEYWORDS if same_level else tables._TWO_LEVEL_KEYWORDS
    return set(_TABLE_KEYWORDS) | set(driver)


def _level_pair_tables(stack, omega, z_m, z_n, rho_max, engine, table_options):
    """The tables of G^A_xx and K^Phi of the levels z_m <= z_n up to rho_max, with those of
    `table_options` that they take: {("g_a_xx", z_m, z_n): ..., ("k_phi", z_m, z_n): ...}
    (`tables._kernel_tables`). Serves `mesh_kernels`, `pymom.vias.via_kernels`."""
    takes = _taken_options(z_m == z_n)
    options = {k: v for k, v in table_options.items() if k in takes}
    g_table, k_table = tables._kernel_tables(stack, omega, z_m, z_n, rho_max, engine=engine,
                                             **options)
    return {("g_a_xx", z_m, z_n): g_table, ("k_phi", z_m, z_n): k_table}


def mesh_kernels(mesh, stack, omega, *, engine="auto", **table_options):
    """The kernel tables a mesh needs, keyed as `a_element`, `v_element` and `z_matrix`
    look them up.

    Implements: AD-145b
    Decision: D38, D119

    mom-assembly.md Sec. 5.5 steps 1, 3: for the levels of `mesh` that carry at least one
    rooftop, one table per kind ("g_a_xx", "k_phi") and per unordered pair z_m <= z_n,
    `tables.kernel_table(kind, stack, omega, z_m, z_n, rho_max, **options)` with rho_max the
    distance of the farthest corners of the bounding boxes B_m, B_n of the cells on the two
    levels (AD-145b). Keys in this order: the same-level pairs (ascending z) first, then the
    pairs z_m < z_n (ascending), each pair "g_a_xx" then "k_phi". The two tables of a pair are
    built together by `tables._kernel_tables` (K^Phi first; mom-assembly.md Sec. 5.5 'Sharing
    between the two tables of a level pair'), each equal to its `tables.kernel_table` call
    (D119). With the C++ (`engine`) each is made by itself.

    mesh   : `Mesh`
    stack  : `pymom.tl.Stack` (isotropic or uniaxial layers); the levels lie in it, on no end plane
    omega  : angular frequency, rad/s, > 0 (the caller passes the same omega to `z_matrix`)
    engine : "auto" (default), "native" or "python": the way every table is made
             (`tables.kernel_table`)
    table_options : settings of `tables.kernel_table` (tau_tab, c_n, n_start, n_max,
             max_split, c_lambda) and its driver keywords; each name must be taken by at least
             one table the mesh needs. A driver keyword taken only by two-level tables
             (c_retry, `tables._TWO_LEVEL_KEYWORDS`) goes to those only; every other option
             goes to every table unchanged. Values are checked by `kernel_table`.
    Returns a dict (kind, z_m, z_n) -> `tables.KernelTable`; empty for a mesh without
    rooftops.

    Raises ValueError, before the first table, for: an unknown engine; mesh not a `Mesh`; a bad
    stack (as `greens._check_stack`); omega not a finite real number > 0; a level beyond or on an
    end plane; an option name no needed table takes (c_retry on a mesh with one level included).
    While building: the errors of `kernel_table` (a bad option value, driver errors); when
    both tables of a pair fail, the K^Phi table's error; no partial dict is returned.
    """
    _check_engine(engine)
    _check_mesh(mesh)
    greens._check_stack(stack)
    omega = _checks.positive("omega", omega)
    levels = _rooftop_levels(mesh)
    for z in levels:
        _check_level(stack, z)
    pairs = _level_pairs(levels)
    for name in table_options:
        if not any(name in _taken_options(z_m == z_n) for z_m, z_n in pairs):
            raise ValueError(f"table option {name!r} is not taken by any table this mesh needs "
                             f"(levels {list(levels)!r})")
    boxes = {z: _level_box(mesh, z) for z in levels}
    built = {}
    for z_m, z_n in pairs:
        rho_max = _max_lateral(boxes[z_m], boxes[z_n])
        built.update(_level_pair_tables(stack, omega, z_m, z_n, rho_max, engine, table_options))
    return built


# ========================================================================== matrix


@dataclass(frozen=True)
class MatrixResult:
    """Result of `z_matrix`.

    Implements: AD-126
    Decision: D55, D100, D164

    matrix     : C, an N x N complex NumPy array, Ohm; C[i, j] = a_ij + v_ij + l_ij
    near_pairs : the number of distinct cell-pair integrals of near pairs (both kinds; each
                 once per matrix); near is the position of the pair (step 4 of mom-assembly.md
                 Sec. 5.6), not the rule that computed it (`PairResult`)
    far_pairs  : the number of those of far pairs
    max_cell_d : the largest `cell_d` of the near integrals; 0.0 if none
    reported   : sorted tuple of strings: the cell-pair reports (D55; product rule only, Q371) and
                 the lambda_g/10
                 report of each level with a cell larger than lambda_g / CELLS_PER_WAVELENGTH
                 (D100); reported, not enforced (D24). The accuracy of each table stays on the
                 table (D56)
    settings   : the `orders` entries given (D50)
    engine     : the way the matrix was made (Sec. 5.6 "Two ways to fill"): "native" (the C++) or
                 "python"
    engine_reason : why "auto" could not take the C++, "" if it did or if the way was asked for;
                 not in `reported`, as it says nothing about the numbers
    """

    matrix: np.ndarray
    near_pairs: int
    far_pairs: int
    max_cell_d: float
    reported: tuple
    settings: dict
    engine: str = "python"
    engine_reason: str = ""


def _engine_of(ways):
    """(engine, engine_reason) of several matrices and tables from those of each, `ways`, in the
    order made: "python" if any of them is, with the first reason that is not empty. Serves
    `pymom.sweep.frequency_sweep`, `pymom.deembed.calibrate`, `pymom.deembed.calibrate_band`."""
    engine = "python" if any(one == "python" for one, _ in ways) else "native"
    return engine, next((reason for _, reason in ways if reason), "")


def _guided_wavelength(stack, omega, z):
    """lambda_g of a level (D100): 2 pi / (k_0 n), n the index `greens._index` of the layers that
    touch z: the layer of z (`Stack.layer_of`) and, when z lies on an interface, the layer
    below it (conventions Sec. 3 Q4); k_0 = omega sqrt(mu_0 eps_0). None if n is <= 0
    (in every touching layer Re sqrt(eps mu) <= 0, e.g. eps = -2: lambda_g undefined). Serves
    `z_matrix` (through `_wavelength_reports`)."""
    n = stack.layer_of(z)
    touching = [n]
    if n > 1 and z == stack.heights[n - 1]:
        touching.append(n - 1)
    index = greens._index([stack.layers[m - 1] for m in touching])
    if index <= 0.0:
        return None
    k_0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    return 2.0 * math.pi / (k_0 * index)


def _size_reports(place, what, size, guided):
    """The lambda_g/10 report (D100) of one place, a list of no or one string: `what`, of the length
    `size` in m, exceeds guided / CELLS_PER_WAVELENGTH, or guided, of `_guided_wavelength`, is None.
    Serves `z_matrix` (through `_wavelength_reports`) and `pymom.vias.via_matrix` (the segments)."""
    if guided is None:
        return [f"lambda_g undefined at {place}: Re sqrt(eps mu) <= 0 "
                "in every layer touching it (D100; no lambda_g/10 check)"]
    limit = guided / CELLS_PER_WAVELENGTH
    if size > limit:
        return [f"{place}: {what} {size:.6g} m > lambda_g / "
                f"{CELLS_PER_WAVELENGTH} = {limit:.6g} m (D100; reported, not "
                "enforced)"]
    return []


def _wavelength_reports(mesh, stack, omega):
    """The lambda_g/10 reports (Sec. 5.1, AD-p184; D100): for each level with rooftops whose
    largest cell side (D97) exceeds lambda_g / CELLS_PER_WAVELENGTH, one string naming the
    level, that size and the limit; for a level whose lambda_g is undefined
    (`_guided_wavelength` None) no check and one string "lambda_g undefined at level z". Needs
    only the stack, omega and the cells (computed before the fill). Serves `z_matrix`."""
    reports = []
    for z in _rooftop_levels(mesh):
        size = max(max(c[2] - c[0], c[3] - c[1]) for c in mesh.cells if c[4] == z)
        reports += _size_reports(f"level z = {z!r} m", "largest cell side", size,
                                 _guided_wavelength(stack, omega, z))
    return reports


def _strip_half(mesh, half):
    """What the fill needs of a half function (cell, local edge, sigma), as `_halves` gives it:
    (cell, weight t, direction factor sigma o(l), width w of the cell across the current
    (`_width`), sign sigma, area A of the cell (`_area`)). Serves `z_matrix` (through
    `_rooftop_halves`), `pymom.vias.via_matrix`."""
    cell, _, sigma = half
    axis, weight, direction = _half(half)
    return cell, weight, direction, _width(mesh, cell, axis), sigma, _area(mesh, cell)


def _rooftop_halves(mesh):
    """What the fill needs of every rooftop, read once from the edge records (`_halves`,
    `_half`) and `Mesh.cells`. Serves `z_matrix`.

    Returns a tuple with one entry (axis, halves) per rooftop: axis "x" or "y" of the current
    (from the half function of S_i^+), halves the two half functions, S_i^+ first, each as
    `_strip_half` gives it, in Python numbers and strings.
    """
    rooftops = []
    for i in range(len(mesh.rooftops)):
        halves = _halves(mesh, i)
        rooftops.append((_half(halves[0])[0], tuple(_strip_half(mesh, half) for half in halves)))
    return tuple(rooftops)


@dataclass
class _FillPlan:
    """The cells of the fill and the kernel objects they need (`_fill_plan`; mom-assembly.md
    Sec. 5.6 'Fill by blocks of cells'). Serves `z_matrix`.

    cells     : int64 (n,), the cells that carry a half function, by ascending (level, index)
    spans     : dict level index -> (start, stop), the places of its cells in `cells`; ascending
                levels, only those with such cells
    corners   : int64 (4, n), x0, y0, x1, y1 of these cells in grid integers
    diameter  : float64 (n,), the diagonal of each (`math.hypot`)
    sides     : int64, the distinct lengths of the sides of these cells in grid integers, ascending
    side      : int64 (2, n), the place in `sides` of the side along x and along y of each cell
    functions : int64 (2, n), the number of half functions along x and along y on each
    kernels   : dict (level of the observation cell, level of the source cell) -> (kernel object of
                G^A_xx, of K^Phi), the order of `tables.KINDS`; None for a kind no cell pair of
                these levels needs; only the ordered pairs of levels that occur
    """

    cells: np.ndarray
    spans: dict
    corners: np.ndarray
    diameter: np.ndarray
    sides: np.ndarray
    side: np.ndarray
    functions: np.ndarray
    kernels: dict

    def needed(self, rows, columns):
        """The number of distinct integrals (kind, t_p, t_q) the matrix needs of each pair of a cell
        of the slice `rows` and one of the slice `columns` of `cells` (Sec. 5.6 steps 2, 3): one of
        K^Phi, and per axis of G^A_xx one per half function on the one and on the other cell; of a
        cell with itself those of the rooftops i <= j. int64. Serves `z_matrix`."""
        (x_p, y_p), (x_q, y_q) = self.functions[:, rows, None], self.functions[:, None, columns]
        own = 1 + x_p * (x_p + 1) // 2 + y_p * (y_p + 1) // 2
        return np.where(self.cells[rows, None] == self.cells[None, columns], own,
                        1 + x_p * x_q + y_p * y_q)


def _farthest_pair(mesh, lower, higher):
    """The cell pair (lo, hi), lo <= hi, lo of the ascending cell indices `lower` and hi of
    `higher`, with the largest lateral distance on `Mesh.cells` (`_max_lateral`; of several with
    that distance any one); None if there is no such pair. Serves `z_matrix` (through `_fill_plan`).

    If both are the same cells, only those farthest left and farthest right among the cells with the
    same y0 and y1 are compared: for a fixed cell the reach along x grows towards both ends of such
    a row and the reach along y is the same for all its cells."""
    x0, y0, x1, y1 = np.array([mesh.cells[cell][:4] for cell in higher.tolist()]).T
    if np.array_equal(lower, higher):
        # the rows one after the other, in the first order from the left, in the second to the right
        from_left, to_right = np.lexsort((x0, y1, y0)), np.lexsort((x1, y1, y0))
        first = np.ones(len(higher), dtype=bool)
        first[1:] = (np.diff(y0[from_left]) != 0.0) | (np.diff(y1[from_left]) != 0.0)
        last = np.append(first[1:], True)
        ends = np.unique(np.concatenate((from_left[first], to_right[last])))
        lower = higher = higher[ends]
        x0, y0, x1, y1 = x0[ends], y0[ends], x1[ends], y1[ends]
    found, largest = None, -1.0
    for lo in lower.tolist():
        first = int(np.searchsorted(higher, lo))
        if first == len(higher):
            break
        p = mesh.cells[lo]
        reach = np.hypot(np.maximum(p[2] - x0[first:], x1[first:] - p[0]),
                         np.maximum(p[3] - y0[first:], y1[first:] - p[1]))
        hi = int(higher[first + int(np.argmax(reach))])
        distance = _max_lateral(p, mesh.cells[hi])
        if distance > largest:
            found, largest = (lo, hi), distance
    return found


def _cell_plan(mesh, cells, functions):
    """The `_FillPlan` of the ascending cell indices `cells`, without kernel objects (`kernels` is
    empty). functions: int64 (2, cells of the mesh), as `_FillPlan.functions`. Serves `z_matrix`
    (through `_fill_plan`), and `pymom.ports.b_filament`, `pymom.ports.port_impedance` (the cells of
    their pairs)."""
    cells = cells[np.argsort(mesh.cell_level[cells], kind="stable")]
    level = mesh.cell_level[cells]
    spans = {one: (int(np.searchsorted(level, one)), int(np.searchsorted(level, one, side="right")))
             for one in sorted(set(level.tolist()))}
    corners = np.empty((4, len(cells)), dtype=np.int64)
    for m, cell in enumerate(cells.tolist()):
        # the vertices 0 and 2 of a rectangle, as `_relative_cells`
        vertices = mesh.blocks[mesh.cell_type[cell]].vertices[mesh.cell_row[cell]]
        corners[:, m] = (*vertices[0], *vertices[2])
    lengths = corners[2:] - corners[:2]
    sides, side = np.unique(lengths, return_inverse=True)
    return _FillPlan(cells=cells, spans=spans, corners=corners,
                     diameter=np.array([math.hypot(*one)
                                        for one in (lengths / mesh.grid).T.tolist()]),
                     sides=sides, side=side.reshape(lengths.shape),
                     functions=functions[:, cells], kernels={})


def _fill_plan(mesh, halves, kernels):
    """The `_FillPlan` of a mesh, and the check of every kernel object before any integral. Serves
    `z_matrix`.

    halves: of `_rooftop_halves`. Per ordered pair of levels (observation cell lo, source cell hi,
    lo <= hi, both with a half function) and per kind that some cell pair of these levels needs
    (K^Phi every one, G^A_xx those with a half function along the same axis on both cells), the
    kernel object by `_lookup`, checked (`_check_kernel`) for the cell pair of these levels with the
    largest lateral distance on `Mesh.cells`, whether that pair needs the kind or not.
    """
    functions = np.zeros((2, len(mesh.cells)), dtype=np.int64)
    for axis, sides in halves:
        for cell, *_ in sides:
            functions[("x", "y").index(axis), cell] += 1
    plan = _cell_plan(mesh, np.flatnonzero(functions.sum(axis=0)), functions)
    cells, spans = plan.cells, plan.spans
    for level_p, places_p in spans.items():
        for level_q, places_q in spans.items():
            of_p, of_q = slice(*places_p), slice(*places_q)
            farthest = _farthest_pair(mesh, cells[of_p], cells[of_q])
            if farthest is None:
                continue
            p, q = (mesh.cells[cell] for cell in farthest)
            shared = False
            for axis in range(2):
                on_p = cells[of_p][plan.functions[axis, of_p] > 0]
                on_q = cells[of_q][plan.functions[axis, of_q] > 0]
                shared = shared or (on_p.size > 0 and on_q.size > 0 and on_p[0] <= on_q[-1])
            found = []
            for kind in tables.KINDS:
                kernel = None
                if kind == "k_phi" or shared:
                    kernel = _lookup(kernels, kind, p[4], q[4])
                    _check_kernel(kernel, p, q, kind)
                found.append(kernel)
            plan.kernels[level_p, level_q] = tuple(found)
    return plan


def _relative_corners(key, grid):
    """The observation and the source cell (x0, y0, x1, y1) of translation keys, in metres relative
    to the lower left corner of the observation cell: the lateral coordinates of `_relative_cells`,
    each a difference of grid integers divided once by the grid. key: int64 (6, ...), the key
    without the levels: the sides of the observation cell, of the source cell, the offset of their
    lower left corners. Returns (p, q), float arrays (4, ...). Serves `z_matrix`."""
    p = np.concatenate([np.zeros((2, *key.shape[1:])), key[:2] / grid])
    q = np.concatenate([key[4:] / grid, (key[4:] + key[2:4]) / grid])
    return p, q


@dataclass
class _BlockPairs:
    """The pairs of the P cells of a block with the Q cells of one level (`_block_pairs`). Serves
    `z_matrix`.

    key     : int64 (6, P, Q), the translation keys without the levels, as `_relative_corners`
              takes them
    present : bool (P, Q), True for a pair the block computes (False: it has come with its cells
              exchanged)
    lower   : bool (P, Q), True if the cell of the block is the observation cell, the one with the
              lower index (Sec. 5.6 step 8), False if the other one is
    near    : bool (P, Q), the position "near" of `_classify`, of the pairs present
    gap     : float64 (P, Q), the 3-D distance of the two cells (`_gap`)
    border, closer : bool (P, Q), True if the gap is within BORDER_GAP and within
              FAR_CLOSE_DIAMETERS diameters (`_within`)
    """

    key: np.ndarray
    present: np.ndarray
    lower: np.ndarray
    near: np.ndarray
    gap: np.ndarray
    border: np.ndarray
    closer: np.ndarray


def _block_pairs(mesh, plan, rows, columns):
    """The `_BlockPairs` of the cells `rows` (a slice of `plan.cells`, one level) with the cells
    `columns` (a slice: those of the same level from the first of the block on, or a later level)
    (mom-assembly.md Sec. 5.6 steps 4, 8, 'Which rule', 'Translation classes'). Serves
    `z_matrix`."""
    cells_p, cells_q = plan.cells[rows, None], plan.cells[None, columns]
    z_p, z_q = mesh.cells[plan.cells[rows.start]][4], mesh.cells[plan.cells[columns.start]][4]
    lower = cells_p <= cells_q
    # on one level the cells ascend by index, and a pair with the later cell first has come already
    present = lower if z_p == z_q else np.ones(lower.shape, dtype=bool)
    corners_p, corners_q = plan.corners[:, rows, None], plan.corners[:, None, columns]
    observation = np.where(lower, corners_p, corners_q)
    source = np.where(lower, corners_q, corners_p)
    key = np.concatenate([observation[2:] - observation[:2], source[2:] - source[:2],
                          source[:2] - observation[:2]])
    # step 4, as `_classify`: per axis the end of the first cell and the start of the second one
    p, q = _relative_corners(key, mesh.grid)
    touch = np.all(np.maximum(p[:2], q[:2]) <= np.minimum(p[2:], q[2:]), axis=0)
    dz = abs(z_p - z_q)
    gap = _gap(p, q, dz)
    diameter = np.maximum(plan.diameter[rows, None], plan.diameter[None, columns])
    near = touch & (dz < diameter)
    # a diameter equal to dz but for rounding: `_classify` itself, on the numbers `_pair` gives it
    for m, k in zip(*np.nonzero(touch & (np.abs(dz - diameter) <= _TIE * diameter))):
        lo, hi = sorted((int(cells_p[m, 0]), int(cells_q[0, k])))
        near[m, k] = _classify(*_relative_cells(mesh, lo, hi)[1:])[0]
    return _BlockPairs(key=key, present=present, lower=lower, near=near & present, gap=gap,
                       border=_within(gap, BORDER_GAP, diameter),
                       closer=_within(gap, FAR_CLOSE_DIAMETERS, diameter))


def _check_integrals(rule, integrals, plan, first, second):
    """ValueError (`_checks.finite_value`) if an integral that the matrix uses is nan or inf, naming
    the rule, the kind, the weights and the cell pair. integrals: (8, m), rows of `_BASIC`; first,
    second: the places in `plan.cells` of the observation and the source cell of each pair. K^Phi of
    every pair is used, of G^A_xx the integrals with u where both cells carry a half function along
    x, with v where both carry one along y, with the weights 1 in either case. Serves
    `z_matrix`."""
    bad = ~np.isfinite(integrals)
    if not bad.any():
        return
    shared = (plan.functions[:, first] > 0) & (plan.functions[:, second] > 0)
    for row, (kind, t_p, t_q) in enumerate(_BASIC):
        if kind == "g_a_xx":
            axes = [axis for axis, name in enumerate("xy") if name in t_p + t_q]
            bad[row] &= shared[axes[0]] if axes else shared[0] | shared[1]
    if bad.any():
        pair = int(np.argmax(bad.any(axis=0)))
        row = int(np.argmax(bad[:, pair]))
        kind, t_p, t_q = _BASIC[row]
        _checks.finite_value(f"cell-pair integral ({rule} rule) is nan or inf, {kind!r} with the "
                             f"weights {t_p!r}, {t_q!r} of the cells {plan.cells[first[pair]]} and "
                             f"{plan.cells[second[pair]]}",
                             complex(integrals[row, pair]))


@dataclass
class _ClosePairs:
    """What the fill keeps of the close pairs (Sec. 5.6 'Translation classes', 'Storage'):
    integrals, dict translation key (of `_relative_cells`) -> the eight basic integrals, a complex
    array of its own; and over all pairs the largest `cell_d` of a near one, as `_pair` gives it
    (`_block_integrals`; 0.0 if none), and the set of reports (of the product rule only, Q371).
    Serves `z_matrix`."""

    integrals: dict = field(default_factory=dict)
    max_cell_d: float = 0.0
    reports: set = field(default_factory=set)

    @staticmethod
    def request(kernels):
        """Every basic integral of the kinds that have a kernel object, as `_border_rule` and
        `_pair` take them; kernels: those of an ordered pair of levels (`_FillPlan`)."""
        return tuple((kind, kernel, _WEIGHT_PAIRS[kind])
                     for kind, kernel in zip(tables.KINDS, kernels) if kernel is not None)

    def add_border(self, keys, mesh, kernels, given):
        """The basic integrals of the translation keys not kept yet, each key once, by the border
        rule in arrays of at most _BORDER_BLOCK pairs (Sec. 5.6 'Border rule' h, 'Translation
        classes'); 0 for a kind without kernel object. keys: of `_relative_cells`, all of one
        ordered pair of levels, that of `kernels`; they may repeat. A nan or inf is kept as it is:
        `_check_integrals` finds it where an entry uses it. Serves `z_matrix`."""
        new = [key for key in dict.fromkeys(keys) if key not in self.integrals]
        for start in range(0, len(new), _BORDER_BLOCK):
            block = new[start:start + _BORDER_BLOCK]
            # the keys without the two levels
            p, q = _relative_corners(np.array(block, dtype=np.int64)[:, 2:].T, mesh.grid)
            found = _border_rule(self.request(kernels), p, q, given.get("pair_tol", PAIR_TOL))
            values = np.zeros((len(_BASIC), len(block)), dtype=complex)
            for one, of_pairs in found.items():
                values[_BASIC.index(one)] = of_pairs
            for column, key in enumerate(block):
                self.integrals[key] = values[:, column].copy()

    def of_key(self, key, mesh, lo, hi, kernels, stack, given):
        """The eight basic integrals of the cell pair (lo, hi) with the translation key `key` by the
        product rule: one pass of `_pair` for the first pair of a key, on the relative cells, with
        every basic integral of the kinds that have a kernel object (0 for the others). `_pair`
        checks every value, so a nan or inf in any of them stops the fill, whether an entry uses it
        or not. Serves `z_matrix`."""
        if key in self.integrals:
            return self.integrals[key]
        _, p, q = _relative_cells(mesh, lo, hi)
        try:
            results = _pair(self.request(kernels), stack, p, q, given)
        except ValueError as error:
            raise ValueError(f"{error} (cells {lo} and {hi})") from error
        # the reports are the same for every integral of a pass (`_pair`)
        self.reports.update(next(iter(results.values())).reported)
        self.integrals[key] = np.array(
            [results[one].value if one in results else 0j for one in _BASIC], dtype=complex)
        return self.integrals[key]


def _far_groups(kernels, p, q, points):
    """Many far pairs in groups that one call of `_far_moments` or `_far_block` can take: the same
    numbers of points, and per kernel table the same piece that holds every distance of the pair, or
    none that does (Sec. 5.6 step 5, 'Few distances' d).

    kernels : (kernel object of G^A_xx, of K^Phi) of the pairs, None for one not needed
    p, q    : the cells, float arrays (4, n), as `_relative_corners` gives them
    points  : int64 (r, n), what the rule of these pairs needs: m_x and m_y, or n_f
    Returns a list of (members, numbers, pieces): the indices of the pairs, the column of `points`
    they share, and per kernel object the index of the piece or None; ascending by the numbers of
    points, then by the pieces. Serves `z_matrix` (through `_block_integrals`)."""
    # the least and the largest lateral distance of the two cells, widened against rounding
    least = np.hypot(*np.maximum(np.maximum(p[:2], q[:2]) - np.minimum(p[2:], q[2:]), 0.0))
    largest = np.hypot(*np.maximum(p[2:] - q[:2], q[2:] - p[:2]))
    least, largest = least * (1.0 - _TIE), largest * (1.0 + _TIE)
    pieces = np.full((len(kernels), p.shape[1]), -1, dtype=np.int64)
    for kind, kernel in enumerate(kernels):
        if hasattr(kernel, "_piece_of"):
            pieces[kind] = kernel._piece_of(least, largest)
    # one number per combination, then the pairs sorted by it
    label = np.zeros(p.shape[1], dtype=np.int64)
    for column in (*points, *(pieces + 1)):
        label = label * (int(column.max()) + 1) + column
    order = np.argsort(label, kind="stable")
    groups = []
    for members in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
        one = members[0]
        groups.append((members, tuple(points[:, one].tolist()),
                       tuple(None if piece < 0 else int(piece) for piece in pieces[:, one])))
    return groups


def _side_rules(plan, first, second, points, grid):
    """Sec. 5.6 'Few distances' step b for the far pairs of a block of cells: the points and weights
    of every distinct (m, side of the observation cell, side of the source cell), the sides in grid
    integers, whether along x or along y, formed once (`_axis_rules`) and not kept beyond the block.

    first, second: the places in `plan.cells` of the observation and the source cells; points: m_x,
    m_y (`_far_points`), int64 (2, n). Returns (rules, places): dict m -> (delta, weights) for the
    side pairs with this m, and int64 (2, n), per axis the column of each cell pair in the arrays of
    its m. Serves `z_matrix` (through `_block_integrals`)."""
    count = len(plan.sides)
    # one number per (m, a, c), so that the side pairs of one m stand together
    label = (points * count + plan.side[:, first]) * count + plan.side[:, second]
    found, places = np.unique(label, return_inverse=True)
    of_m, a, c = found // count**2, found // count % count, found % count
    rules = {}
    for m in np.unique(of_m).tolist():
        members = of_m == m
        rules[m] = _axis_rules(plan.sides[a[members]] / grid, plan.sides[c[members]] / grid, m)
    return rules, places.reshape(label.shape) - np.searchsorted(of_m, points)


def _block_integrals(mesh, plan, rows, columns, stack, given, kept):
    """The basic integrals of the pairs of the cells `rows` with the cells `columns` (slices of
    `plan.cells`, each of one level; Sec. 5.6 'Fill by blocks of cells' step 2). First the close
    pairs, from their translation class (`kept`, a `_ClosePairs`): with the border rule those within
    BORDER_GAP diameters, with the product rule the near ones ('Which rule'); then all others by the
    far rule, group by group (`_far_groups`): by the few distances (`_far_moments`) or by the
    product rule (`_far_block`), as `_pair` chooses ('Which far rule'); the product rule for both
    kinds if one kernel object of the two levels has no wavelength. Every integral used is checked
    for nan and inf.

    Returns (integrals, near, far): integrals complex (8, P, Q), a row per entry of `_BASIC` with
    the first weight on the cell of `rows`, 0 for the pairs that are not `present`; the numbers of
    integrals the matrix needs of the near and of the far pairs. Serves `z_matrix`."""
    pairs = _block_pairs(mesh, plan, rows, columns)
    levels = tuple(int(mesh.cell_level[plan.cells[one.start]]) for one in (rows, columns))
    integrals = np.zeros((len(_BASIC), *pairs.lower.shape), dtype=complex)

    def put(name, values, m, k, lower):
        """Takes over the basic integrals `values` (8, len(m)) of the pairs (m, k) from the rule
        `name`, checked. Their first weight belongs to the observation cell, the one with the lower
        index: where that is the cell of the column, the two weights change places (step 2)."""
        first, second = rows.start + m, columns.start + k
        if not lower:
            first, second = second, first
        _check_integrals(name, values, plan, first, second)
        integrals[:, m, k] = values if lower else values[_EXCHANGED, :]

    rule = _rule_of(given)
    close = pairs.near
    if rule == "border":
        close = close | pairs.present & pairs.border
    if pairs.near.any():
        # the largest cell size / d of the near pairs, from the numbers `_pair` takes (D97)
        p, q = _relative_corners(pairs.key[:, pairs.near], mesh.grid)
        size = float(np.max([p[2:] - p[:2], q[2:] - q[:2]]))
        d = min(_level_distance(stack, mesh.cells[plan.cells[one.start]][4])
                for one in (rows, columns))
        kept.max_cell_d = max(kept.max_cell_d, size / d if math.isfinite(d) else 0.0)
    for lower in (True, False):
        m, k = np.nonzero(close & (pairs.lower == lower))
        if not m.size:
            continue
        of_levels = levels if lower else levels[::-1]
        kernels = plan.kernels[of_levels]
        keys = [(*of_levels, *key) for key in pairs.key[:, m, k].T.tolist()]
        if rule == "border":
            kept.add_border(keys, mesh, kernels, given)
            values = [kept.integrals[key] for key in keys]
        else:
            ends = plan.cells[rows][m].tolist(), plan.cells[columns][k].tolist()
            values = [kept.of_key(key, mesh, lo, hi, kernels, stack, given)
                      for key, lo, hi in zip(keys, *(ends if lower else ends[::-1]))]
        put("border" if rule == "border" else "near", np.array(values).T, m, k, lower)
    few = _far_rule_of(given) == "moments"
    # as many pairs at a time as have _FAR_BLOCK integrals, so that a large group is not kept twice
    step = max(1, _FAR_BLOCK // len(_BASIC))
    for lower in (True, False):
        m, k = np.nonzero(pairs.present & ~close & (pairs.lower == lower))
        if not m.size:
            continue
        kernels = plan.kernels[levels if lower else levels[::-1]]
        p, q = _relative_corners(pairs.key[:, m, k], mesh.grid)
        wavelength = _shortest_wavelength(kernels) if few else None
        if wavelength is None:
            points = np.where(pairs.closer[m, k], given.get("n_f_close", N_F_CLOSE),
                              given.get("n_f", N_F))[None]
        else:
            points = _far_points(p, q, pairs.gap[m, k], wavelength, given.get("far_tol", FAR_TOL))
        groups = _far_groups(kernels, p, q, points)
        if wavelength is not None:
            # the lower left corner of the source cell from that of the observation cell, the origin
            offset = q[:2].copy()
            del p, q
            ends = rows.start + m, columns.start + k
            rules, places = _side_rules(plan, *(ends if lower else ends[::-1]), points, mesh.grid)
        for members, numbers, pieces in groups:
            for start in range(0, len(members), step):
                part = members[start:start + step]
                if wavelength is None:
                    values = _far_block(kernels, pieces, p[:, part], q[:, part], *numbers)
                else:
                    values = _far_moments(kernels, pieces, offset[:, part],
                                          [rules[number] for number in numbers], places[:, part],
                                          _BASIC_TERMS)
                put("far", values, m[part], k[part], lower)
    needed = plan.needed(rows, columns)
    near = int(np.sum(needed[pairs.near]))
    return integrals, near, int(np.sum(needed[pairs.present])) - near


def _half_function_matrices(plan, halves):
    """The half functions as five sparse matrices, `plan.cells` x rooftops (Sec. 5.6 'Fill by blocks
    of cells' step 3; `scipy.sparse`, CSR): S with sigma / A; X_0, X_1 with the coefficients of 1
    and of u in the weight t times sigma o(l) / w of the x-directed half functions, "+x" = u: 0, 1
    and "-x" = 1 - u: 1, -1; Y_0, Y_1 likewise with v. halves: of `_rooftop_halves`. Returns (S,
    (X_0, X_1), (Y_0, Y_1)). Serves `z_matrix`."""
    place = {cell: m for m, cell in enumerate(plan.cells.tolist())}
    entries = {name: ([], [], []) for name in ("s", "x0", "x1", "y0", "y1")}

    def add(name, row, column, value):
        for one, entry in zip(entries[name], (row, column, value)):
            one.append(entry)

    for i, (axis, sides) in enumerate(halves):
        for cell, weight, direction, width, sigma, area in sides:
            at = place[cell], i
            add("s", *at, sigma / area)
            if weight[0] == "+":
                add(axis + "1", *at, direction / width)
            else:
                add(axis + "0", *at, direction / width)
                add(axis + "1", *at, -direction / width)
    shape = len(plan.cells), len(halves)
    s, x_0, x_1, y_0, y_1 = (
        scipy.sparse.csr_array((np.array(values, dtype=float),
                                (np.array(row, dtype=np.int64), np.array(column, dtype=np.int64))),
                               shape=shape) for row, column, values in entries.values())
    return s, (x_0, x_1), (y_0, y_1)


def _add_block(matrix, integrals, functions, rows, columns, omega):
    """Adds the pairs of the cells `rows` with the cells `columns` to F, in `matrix` (Sec. 5.6 'Fill
    by blocks of cells' step 3): F += (1/(j omega eps_0)) S_P^T W^Phi S_Q + j omega mu_0 sum_ab
    (X_a,P^T W^x_ab X_b,Q + Y_a,P^T W^y_ab Y_b,Q), a, b = 0 for the weight 1, 1 for u or v; W the
    arrays `integrals` of `_block_integrals`, the pair of a cell with itself taken with the factor
    1/2 (changed in place). functions: of `_half_function_matrices`. Only the rows of F of the
    rooftops on the cells P are formed. Serves `z_matrix`."""
    if rows.start == columns.start:
        own = np.arange(rows.stop - rows.start)
        integrals[:, own, own] *= 0.5
    s, *of_axes = functions
    touched = np.unique(s[rows].indices)

    def left(half_functions):
        """The rows of the rooftops `touched` of the transpose of a matrix, for the cells P."""
        return half_functions[rows][:, touched].T

    def w(kind, t_p, t_q):
        return integrals[_BASIC.index((kind, t_p, t_q))]

    # step 2 of Sec. 5.6: sum of sigma sigma I_Phi / (A A)
    scalar = left(s) @ w("k_phi", "1", "1") @ s[columns]
    # step 3: sum of d d I(t, t') / (w w), t = c_0 + c_1 u and t' = c'_0 + c'_1 u'; then with v
    vector = np.zeros(scalar.shape, dtype=complex)
    # an overflow is found by the check of the finished matrix
    with np.errstate(over="ignore", invalid="ignore"):
        for (one, rising), t in zip(of_axes, ("+x", "+y")):
            for t_q, right in (("1", one), (t, rising)):
                inner = left(one) @ w("g_a_xx", "1", t_q) + left(rising) @ w("g_a_xx", t, t_q)
                vector += inner @ right[columns]
        matrix[touched] += _a_value(omega, vector) + _v_value(omega, scalar)


def _add_transpose(matrix):
    """C = F + F^T in place (Sec. 5.6 'Fill by blocks of cells' step 4), by blocks of _CELL_BLOCK
    rows; C[i, j] and C[j, i] are one number. Serves `z_matrix`."""
    for first in range(0, len(matrix), _CELL_BLOCK):
        rows = slice(first, first + _CELL_BLOCK)
        with np.errstate(over="ignore", invalid="ignore"):
            both = matrix[rows, first:] + matrix[first:, rows].T
        matrix[rows, first:] = both
        matrix[first:, rows] = both.T


def _add_ohmic(matrix, mesh, halves, z_cell):
    """Adds l_ij (`_l_value`) to C[i, j] and C[j, i] for the rooftops i <= j that share a cell and
    an axis; for all others it is 0 (Sec. 5.6 step 7). halves: of `_rooftop_halves`. Serves
    `z_matrix`."""
    on_cell = {}
    for i, (axis, sides) in enumerate(halves):
        for cell, *_ in sides:
            on_cell.setdefault((cell, axis), []).append(i)
    for i, (axis, sides) in enumerate(halves):
        for j in sorted({j for cell, *_ in sides for j in on_cell[cell, axis] if j >= i}):
            l_ij = _l_value(mesh, i, j, z_cell)
            matrix[i, j] += l_ij
            if j != i:
                matrix[j, i] += l_ij


def _strip_matrix(mesh, halves, plan, stack, omega, given):
    """a_ij + v_ij of all unknowns by the Python fill (Sec. 5.6 'Fill by blocks of cells').

    halves: per unknown (axis, half functions), as `_rooftop_halves` gives them; an unknown of
    `pymom.vias.via_matrix` may have no, one or two. plan: their `_FillPlan`; given: the checked
    `orders`. Returns (matrix, near_pairs, far_pairs, kept): a new symmetric complex array, the
    counts of `MatrixResult` and the `_ClosePairs` with its `max_cell_d` and `reports`. Entries that
    are nan or inf are left to `_check_matrix`. Serves `z_matrix`, `pymom.vias.via_matrix`."""
    functions = _half_function_matrices(plan, halves)
    count = len(halves)
    matrix = np.zeros((count, count), dtype=complex)
    kept = _ClosePairs()
    near_pairs = far_pairs = 0
    for level, (start, stop) in plan.spans.items():
        for first in range(start, stop, _CELL_BLOCK):
            rows = slice(first, min(first + _CELL_BLOCK, stop))
            # with the cells from the first of the block on, level by level
            for later, (begin, end) in plan.spans.items():
                if later < level:
                    continue
                columns = slice(max(begin, first), end)
                integrals, near, far = _block_integrals(mesh, plan, rows, columns, stack, given,
                                                        kept)
                near_pairs += near
                far_pairs += far
                _add_block(matrix, integrals, functions, rows, columns, omega)
    _add_transpose(matrix)
    return matrix, near_pairs, far_pairs, kept


def _check_matrix(matrix):
    """ValueError naming the first entry of the finished symmetric matrix that is nan or inf. Serves
    `z_matrix`, `pymom.vias.via_matrix`."""
    bad = ~np.isfinite(matrix)
    if bad.any():
        # the first bad entry row by row has i <= j, as the matrix is symmetric
        i, j = divmod(int(np.argmax(bad)), len(matrix))
        _checks.finite_value(f"C[{i}, {j}] is nan or inf", complex(matrix[i, j]))


def z_matrix(mesh, kernels, stack, omega, *, z_s=0, orders=None, engine="auto"):
    """The matrix C of the method of moments, C[i, j] = a_ij + v_ij + l_ij.

    Implements: AD-126, AD-127c
    Decision: D40, D55, D100, D148, D150, D151, D152, D153, D164, D169

    mom-assembly.md Sec. 5.3, 5.6 steps 2, 3, 7, 8 and 'Fill by blocks of cells' (Q187 (a), Q423).
    C[i, j] equals a_element(i, j).value + v_element(i, j).value + l_element(i, j) (with the same
    z_s and orders) to rounding, 1e-13 of the largest entry (D151; for kernel objects that all carry
    the same `wavelength`: an element computed alone sees those of one kind only); C is symmetric
    exactly. Reports
    the levels with a cell larger than lambda_g / CELLS_PER_WAVELENGTH (Sec. 5.1; D100): in
    `reported`, not a warning, not an error (D24); a level whose touching layers all have an
    index Re sqrt(eps mu) <= 0 gets no such check and the report "lambda_g undefined at level z"
    instead.

    Two ways to fill (Sec. 5.6; D164): the Python code described below, the reference for every
    number, or the C++ of the module pymom_native, many times faster. `engine` chooses: "auto", the
    C++ where it can be used, else Python; "native", the C++ or a ValueError with the reason;
    "python". The two agree to 1e-12 of the largest entry. The C++ cannot be used without the module
    or on a processor without AVX2, FMA3, BMI and BMI2; with the product rule in `orders`; with
    kernel objects other than `pymom.tables.KernelTable`; and it is not used for a small mesh of
    many different side lengths (D169: more than 32 lengths L and L^2 > 10 N), where it would be
    slower. `MatrixResult.engine` names the way taken, `engine_reason` why "auto" took Python. An
    error of the C++ is raised; Python is not tried after it. Two calls with "python" give the same
    matrix bit for bit; two with the C++, which uses all processors, can differ in the last digit.

    First the check of every kernel object, once per ordered pair of levels and kind that some cell
    pair needs, with the largest lateral distance of the cell pairs of these levels (`_fill_plan`).
    Then the cells with a half function, by (level, index), in blocks of _CELL_BLOCK cells of one
    level: the eight basic integrals (`_BASIC`) of each cell of the block with every later cell,
    level by level, relative to the corner of the observation cell, the one with the lower index,
    from the grid integers (`_block_integrals`): the close pairs ('Which rule') once per translation
    class (equal levels, cell sizes and offset in grid integers; 'Translation classes'), with the
    border rule many classes in one array ('Border rule' h); every far pair by itself, many in one
    array, by the few distances ('Few distances'; AD-127c) or the product rule ('Which far rule', as
    `cell_pair_integral`; the product rule for both kinds if one of the two kernel objects of a pair
    of levels has no `wavelength`, the smaller wavelength if they differ). Then their sum into F
    with the sparse matrices of the half functions (`_add_block`). Last C = F + F^T
    (`_add_transpose`) and l_ij (`_add_ohmic`).

    Memory (Sec. 5.6 'Storage'): the matrix, 16 N^2 bytes, the arrays of one block and eight complex
    numbers per translation class of close pairs; together at most 4 matrices from N of about 850 on
    (D148), about 1.3 for large N. More for small N, where the arrays of a block outweigh the
    matrix; most for a strip one cell wide, all of different cells: 8.7 matrices, 23 MB, at N = 408,
    where the arrays of the border rule are the largest, 4.2 at N = 780, 4.0 at N = 850. The C++
    keeps half the matrix; while the full one is copied from it there are 1.5 matrices, and the
    points and weights of the far pairs on top, which are kept for the next call.

    mesh    : `Mesh`
    kernels : mapping (kind, z_p, z_q) -> kernel object, as `a_element` (e.g. from
              `mesh_kernels`); the caller is responsible that the tables match omega
    stack   : `pymom.tl.Stack` (isotropic or uniaxial layers); the levels lie in it, on no end plane
    omega   : angular frequency, rad/s, > 0
    z_s     : surface impedance per cell, or per direction of the current and cell, as `l_element`
              (default 0)
    orders  : None or a dict of settings of the cell-pair rules (`cell_pair_integral`: "pair_rule",
              "pair_tol", "far_rule", "far_tol", the orders of the product rule), applied to every
              pair
    engine  : "auto" (default), "native" or "python": the way to fill (above)
    Returns a `MatrixResult`; its matrix is a new array of the caller; its counts are those of the
    integrals the matrix needs, each cell pair with its own.

    Raises ValueError, before any kernel call, for: an unknown engine; mesh not a `Mesh`; omega not
    a finite real number > 0; a bad stack (as `cell_pair_integral`); kernels not a mapping; a level
    of a rooftop cell beyond or on an end plane; bad orders; a bad z_s (as `l_element`); a needed
    kernel object missing, of the wrong kind, with a wrong `same_level` or `wavelength`, or with
    rho_max below the largest lateral distance of the cell pairs of its levels (the message names
    the pair); "native" where the C++ cannot be used (the reason). After the kernel calls
    (`_checks.finite_value`): an integral that the matrix uses and that is nan or inf (with the
    product rule any of the eight of a close pair), naming the rule, the kind and the cell pair, the
    close pairs of a block first; an entry of the finished matrix that is nan or inf, naming the
    first one with i <= j. MemoryError if the C++ does not get its memory, before any work where the
    system tells how much is free.
    """
    _check_engine(engine)
    _check_mesh(mesh)
    omega = _checks.positive("omega", omega)
    greens._check_stack(stack)
    _check_kernels(kernels)
    for roof in mesh.rooftops:
        for cell in roof[:2]:
            _check_level(stack, mesh.cells[cell][4])
    given = _check_orders(orders)
    z_cell = _check_z_s(mesh, z_s)
    halves = _rooftop_halves(mesh)
    plan = _fill_plan(mesh, halves, kernels)
    reports = set(_wavelength_reports(mesh, stack, omega))
    reason = ""
    if engine != "python":
        from pymom import _native  # here, as `_native` imports this module

        reason = _native.why_not(mesh, kernels, given)
        if reason is None:
            checked = _native.Checked(halves=halves, plan=plan, given=given, z_cell=z_cell,
                                      reports=tuple(sorted(reports)))
            matrix, made = _native.full_matrix(mesh, kernels, stack, omega, checked)
            return MatrixResult(matrix=matrix, near_pairs=made.near_pairs,
                                far_pairs=made.far_pairs, max_cell_d=made.max_cell_d,
                                reported=made.reported, settings=made.settings, engine="native")
        if engine == "native":
            raise ValueError(reason)
    matrix, near_pairs, far_pairs, kept = _strip_matrix(mesh, halves, plan, stack, omega, given)
    _add_ohmic(matrix, mesh, halves, z_cell)
    _check_matrix(matrix)
    reports.update(kept.reports)
    return MatrixResult(matrix=matrix, near_pairs=near_pairs, far_pairs=far_pairs,
                        max_cell_d=kept.max_cell_d, reported=tuple(sorted(reports)),
                        settings=given, engine="python", engine_reason=reason)


# =========================================================================== loop unknowns


@dataclass(frozen=True)
class _LoopUnknowns:
    """T of the loop unknowns in compressed columns (`spec/algorithms/loop-unknowns.md`,
    AR-062a): column j holds the entries start[j] ... start[j + 1] - 1 of row (unknowns of the
    mesh, int32) and sign (+1 or -1, int8); place (N, 2), float64, metres, is the place of each
    column (corner, or middle of two cells); loops = N_l, the number of closed paths (the first
    `loops` columns). Serves no public function yet (WP-10c: `solve`)."""

    start: np.ndarray
    row: np.ndarray
    sign: np.ndarray
    place: np.ndarray
    loops: int


def _loop_unknowns(mesh):
    """The loop unknowns of `mesh` (`spec/algorithms/loop-unknowns.md`, AR-062a): corner loops,
    paths around holes, then the rooftops of a spanning tree. Serves no public function yet
    (WP-10c: `solve`)."""
    _check_mesh(mesh)
    block = mesh.blocks[CELL_TYPES.index("rectangle")]
    cells = [None] * len(mesh.cells)
    for cell, vertices in zip(block.cells.tolist(), block.vertices.tolist()):
        (x0, y0), (x1, y1) = vertices[0], vertices[2]
        cells[cell] = (x0, y0, x1, y1, int(mesh.cell_level[cell]))
    return _loops_of(cells, mesh.rooftops, mesh.grid)


def _root(parent, node):
    """The root of `node` in the union-find forest `parent` (a dict), with the path shortened.
    Serves `_loops_of` (no public function yet)."""
    top = node
    while parent.setdefault(top, top) != top:
        top = parent[top]
    while parent[node] != top:
        parent[node], node = top, parent[node]
    return top


def _loops_of(cells, rooftops, grid):
    """`_loop_unknowns` for cells and rooftops given as lists, so that shapes with missing
    rooftops can be made. cells: (x0, y0, x1, y1, level) with the corners in grid integers, a
    conforming mesh; rooftops: (plus, minus, ...) with the indices of the two cells, the current
    from plus into minus; grid: steps per metre. ValueError if the counts of step 5 do not hold
    (an error of the code, not of the user). Serves `_loop_unknowns` (no public function yet)."""
    roofs = [(int(r[0]), int(r[1])) for r in rooftops]
    count = len(cells)
    total = len(roofs)

    def ends(i):
        """The two ends of the common side of the cells of rooftop i."""
        a, b = cells[roofs[i][0]], cells[roofs[i][1]]
        return ((max(a[0], b[0]), max(a[1], b[1])), (min(a[2], b[2]), min(a[3], b[3])))

    def middle(i):
        low, high = ends(i)
        return ((low[0] + high[0]) / (2.0 * grid), (low[1] + high[1]) / (2.0 * grid))

    between = {frozenset(pair): i for i, pair in enumerate(roofs)}
    columns, places = [], []

    # step 1: the corner loops. The cells around a corner in the order counter-clockwise:
    # south-west, south-east, north-east, north-west of it.
    around = {}
    for c, (x0, y0, x1, y1, level) in enumerate(cells):
        for quadrant, x, y in ((2, x0, y0), (3, x1, y0), (0, x1, y1), (1, x0, y1)):
            around.setdefault((level, y, x), [None] * 4)[quadrant] = c
    inner = set()
    for key in sorted(around):
        four = around[key]
        if None in four:
            continue
        pairs = [(four[k], four[(k + 1) % 4]) for k in range(4)]
        if not all(frozenset(pair) in between for pair in pairs):
            continue
        entries = []
        for first, second in pairs:
            i = between[frozenset((first, second))]
            entries.append((i, 1 if roofs[i] == (first, second) else -1))
        inner.add(key)
        columns.append(entries)
        places.append((key[2] / grid, key[1] / grid))
    corner_loops = len(columns)

    # step 2: a spanning tree of every piece, breadth first
    neighbours = [[] for _ in range(count)]
    for i, (plus, minus) in enumerate(roofs):
        neighbours[plus].append((minus, i))
        neighbours[minus].append((plus, i))
    piece = [-1] * count
    up = [None] * count  # (cell, rooftop) towards the first cell of the piece
    depth = [0] * count
    in_tree = [False] * total
    pieces = 0
    for first in range(count):
        if piece[first] >= 0:
            continue
        piece[first] = pieces
        queue = collections.deque([first])
        while queue:
            cell = queue.popleft()
            for other, i in sorted(neighbours[cell]):
                if piece[other] >= 0:
                    continue
                piece[other] = pieces
                up[other] = (cell, i)
                depth[other] = depth[cell] + 1
                in_tree[i] = True
                queue.append(other)
        pieces += 1

    def way(start, stop):
        """The rooftops of the tree from the cell `start` to the cell `stop`, each with +1 if it
        is passed from its plus into its minus cell, else -1."""
        here, there = [], []
        a, b = start, stop
        while a != b:
            if depth[a] >= depth[b]:
                above, i = up[a]
                here.append((i, 1 if roofs[i][0] == a else -1))
                a = above
            else:
                above, i = up[b]
                there.append((i, 1 if roofs[i][0] == above else -1))
                b = above
        return here + there[::-1]

    # step 3: the paths around holes
    joined = {}
    for i, (plus, minus) in enumerate(roofs):
        if in_tree[i]:
            continue
        level = cells[plus][4]
        nodes = [(level, y, x) if (level, y, x) in inner else ("outside", piece[plus])
                 for x, y in ends(i)]
        a, b = _root(joined, nodes[0]), _root(joined, nodes[1])
        if a != b:
            joined[a] = b
            continue
        columns.append([(i, 1)] + way(minus, plus))
        places.append(middle(i))
    closed = len(columns)

    # step 4: the rooftops of the tree
    for i in range(total):
        if in_tree[i]:
            columns.append([(i, 1)])
            places.append(middle(i))

    # step 5
    if closed != total - count + pieces or len(columns) != total:
        raise ValueError(f"internal error: {corner_loops} corner loops and {closed - corner_loops} "
                         f"paths instead of {total - count + pieces} closed paths, "
                         f"{len(columns)} columns for {total} rooftops")

    start = np.zeros(len(columns) + 1, dtype=np.int64)
    np.cumsum([len(column) for column in columns], out=start[1:])
    row = np.array([i for column in columns for i, _ in column], dtype=np.int32)
    sign = np.array([s for column in columns for _, s in column], dtype=np.int8)
    return _LoopUnknowns(start=start, row=row, sign=sign,
                         place=np.array(places, dtype=np.float64).reshape((len(columns), 2)),
                         loops=closed)


# =========================================================================== solve


@dataclass(frozen=True)
class SolveResult:
    """Result of `solve`.

    Implements: AD-125

    alpha     : the solution of C alpha = b, the shape of b, A (complex NumPy array)
    residual  : max over the columns of ||C alpha - b||_2 / ||b||_2 (a zero column of b
                contributes ||C alpha - b||_2)
    condition : the 1-norm condition estimate 1/rcond of LAPACK ?gecon on the LU factors
                (Higham's estimator, a lower bound); reported, not judged (D24)
    """

    alpha: np.ndarray
    residual: float
    condition: float


def _check_solve_array(name, value, ndims):
    """An array argument of `solve` checked: numeric (integer, real or complex; not a
    bool or object array), of one of the allowed numbers of dimensions, every entry finite;
    returned as a complex128 array (a copy). Serves `solve`."""
    try:
        arr = np.array(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a numeric array, got {value!r}") from None
    if arr.dtype.kind not in "iufc":
        raise ValueError(f"{name} must be a numeric array (integer, real or complex), got "
                         f"dtype {arr.dtype}")
    if arr.ndim not in ndims:
        raise ValueError(f"{name} must have {' or '.join(map(str, ndims))} dimension(s), got "
                         f"shape {arr.shape}")
    arr = arr.astype(complex)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must hold finite numbers (no nan or inf)")
    return arr


def _factorise(c, *, overwrite_a=False, anorm=None):
    """The LU factors of the checked matrix c (complex, N x N, finite) by
    `scipy.linalg.lu_factor`, and its condition estimate (mom-assembly.md Sec. 5.8). Serves
    `solve` and `pymom.sweep.frequency_sweep` (one factorisation for a whole band, AD-125a), and
    the fallback of `pymom._native.native_solve`.

    overwrite_a: the factors take the place of c (column-major c), for the fallback; anorm: the
    1-norm of c where the caller knows it (None: computed here, before c is overwritten).

    A zero diagonal entry of U raises ValueError naming the first one (Q194; SciPy's warning
    suppressed). Returns (lu, piv, condition): condition = 1/rcond of LAPACK ?gecon in the
    1-norm (with the 1-norm of c), inf for rcond = 0.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
        if anorm is None and overwrite_a:
            anorm = float(np.linalg.norm(c, 1))
        lu, piv = scipy.linalg.lu_factor(c, overwrite_a=overwrite_a, check_finite=False)
    zeros = np.flatnonzero(np.diag(lu) == 0.0)
    if zeros.size:
        raise ValueError(f"matrix is exactly singular: pivot {int(zeros[0])} of its LU factors "
                         "is zero")
    gecon = scipy.linalg.lapack.get_lapack_funcs("gecon", (lu,))
    if anorm is None:  # c is then as it was given
        rcond, _ = gecon(lu, float(np.linalg.norm(c, 1)), norm="1")
    else:
        rcond, _ = gecon(lu, anorm, norm="1")
    condition = 1.0 / rcond if rcond > 0.0 else math.inf
    return lu, piv, condition


def _back_substitute(c, lu, piv, rhs, *, product=None):
    """alpha of c alpha = rhs from the LU factors of c (`_factorise`), with its check and its
    residual (mom-assembly.md Sec. 5.8). Serves `solve` and `pymom.sweep.frequency_sweep`, and
    the fallback of `pymom._native.native_solve`.

    product: None (the residual by c @ alpha), or a function that gives C x of one column (the
    fallback, whose c holds the factors; only c.shape is read then).

    c, rhs : complex arrays, N x N and (N,) or (N, k), finite (checked by the caller)
    A nan or inf in alpha raises ValueError naming the first such column. Returns (alpha,
    residual): the shape of rhs, and the `SolveResult.residual`.
    """
    alpha = scipy.linalg.lu_solve((lu, piv), rhs, check_finite=False)
    columns_a = alpha.reshape(c.shape[0], -1)
    columns_b = rhs.reshape(c.shape[0], -1)
    for k in range(columns_a.shape[1]):
        if not np.all(np.isfinite(columns_a[:, k])):
            raise ValueError(f"matrix is numerically singular: column {k} of alpha holds nan "
                             "or inf after the solve")
    residual = 0.0
    for k in range(columns_b.shape[1]):
        image = c @ columns_a[:, k] if product is None else product(columns_a[:, k])
        r = float(np.linalg.norm(image - columns_b[:, k]))
        norm_b = float(np.linalg.norm(columns_b[:, k]))
        value = r / norm_b if norm_b > 0.0 else r
        if math.isnan(value) or value > residual:
            residual = value
    return alpha, residual


def solve(matrix, b):
    """The dense solve of C alpha = b, with its residual and a condition estimate.

    Implements: AD-125

    mom-assembly.md Sec. 5.8 (Q191 (a)): LU factors of C by `scipy.linalg.lu_factor`; an
    exactly zero diagonal entry of U (an exactly singular C) raises ValueError naming the
    first one, before the solve (SciPy's warning suppressed; Q194); then alpha by
    `scipy.linalg.lu_solve`. If alpha holds a nan or inf (a numerically singular C whose
    pivots are not exactly zero, e.g. a subnormal pivot), ValueError naming the first
    non-finite column: a nan result never passes silently. Reported, not judged (D24): the
    relative residual (its maximum over the columns propagates a nan) and 1/rcond of LAPACK
    ?gecon in the 1-norm (with the 1-norm of C) on the LU factors.

    Thread safety: SciPy's singular-pivot warning is suppressed with
    `warnings.catch_warnings`, which changes the process-wide warning filters; `solve` is
    therefore not thread-safe (a concurrent thread may lose or see that warning).

    matrix : C, a square N x N array (N >= 1) of finite numbers (complex or real)
    b      : the right-hand side, shape (N,) or (N, k) with k >= 1, finite numbers
    Returns a `SolveResult`.

    Raises ValueError for: matrix not a square 2-D numeric array with N >= 1 or with a nan or
    inf; b not of shape (N,) or (N, k), k >= 1, or with a nan or inf; an exactly singular C
    (a zero pivot of the LU factors); a non-finite alpha (numerically singular C).
    """
    c = _check_solve_array("matrix", matrix, (2,))
    if c.shape[0] != c.shape[1] or c.shape[0] < 1:
        raise ValueError(f"matrix must be square N x N with N >= 1, got shape {c.shape}")
    rhs = _check_solve_array("b", b, (1, 2))
    if rhs.shape[0] != c.shape[0] or (rhs.ndim == 2 and rhs.shape[1] < 1):
        raise ValueError(f"b must have shape ({c.shape[0]},) or ({c.shape[0]}, k), k >= 1, "
                         f"got {rhs.shape}")
    lu, piv, condition = _factorise(c)
    alpha, residual = _back_substitute(c, lu, piv, rhs)
    return SolveResult(alpha=alpha, residual=residual, condition=condition)
