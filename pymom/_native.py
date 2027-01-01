"""The matrix fill, the solve, the driver values of the kernel tables and the integrals of the port
excitation in C++ (the module pymom_native of native/; D163, WP-10a, WP-10b, WP-10d-1 and WP-10d-2),
a private way in.

The fill serves `pymom.mom.z_matrix` (WP-10c-1; mom-assembly.md Sec. 5.6 "Two ways to fill"), which
makes the checks, the plan and the reports itself and asks here whether the C++ can make the matrix
(`why_not`) and for the full matrix (`full_matrix`). `native_matrix`, called alone, makes them by
the same private functions of `pymom.mom` and leaves the matrix in the C++. Here are the arrays the
C++ reads (cells, kernel tables as polynomials, points and weights, settings), the fill, the
resistance of the metal and the check for nan. Every number is that of the Python code; the C++ sums
in another order, so the two matrices agree within rounding (test limit D164).

The solve serves `pymom.sweep.frequency_sweep` for large boards (WP-10c-2; frequency-sweep.md Sec.
4b): compressed factors in single precision of the matrix of the loop unknowns (AR-062a), alone
(`CompressedFactors`) or with corrections with the exact matrix until Z no longer changes, and
LAPACK in double if that fails (`native_solve`).

The driver values serve `pymom.tables.kernel_table` and `pymom.ports.voltage_kernel_table`
(WP-10d-1; mom-assembly.md Sec. 5.5 "Two ways to make the node values"; memory-layout.md Sec. 7a):
the Sommerfeld integrals of one kernel at many distances (`driver_values`), with every constant of
`pymom.sommerfeld` as it is there at the time of the call.

The port integrals serve `pymom.ports.b_filament` and `pymom.ports.port_impedance` (WP-10d-2;
port-excitation.md Sec. 4.3 "Two ways"): the integrals of the port kernel over every feed cell and
every cell that carries a half function (`port_integrals`), by the loops of the fill with the port
tables in the place of K^Phi (memory-layout.md Sec. 8, I1). `pymom.ports` makes the checks, asks here
whether the C++ can take the case (`why_not_ports`), and forms B, Z_dir, the counts and the reports.
"""

import importlib
import math
import os
import threading
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse.linalg
from numpy.polynomial import chebyshev

from pymom import _checks, greens, mom, sommerfeld, tables, tl
from pymom.kernels import KRHO_MIN

_FEATURES = ("AVX2", "FMA3", "BMI", "BMI2")

COMPRESS_TOL = 3.0e-6
"""Limit of a compressed block of p x q of the matrix scaled to a diagonal of 1: its error is at
most COMPRESS_TOL sqrt(min(p, q)) (Frobenius norm), the same limit for all blocks.

Decision: D165
"""

CHECK_VECTORS = 8
"""Random vectors beyond the rank of a block, used only to check it.

Decision: D165
"""

GOAL_Z = 1.0e-8
"""The corrections stop when the last one changed Z by at most this part of its largest entry.

Decision: D166
"""

GOAL_Z_TIGHT = 1.0e-12
"""The goal of Z for high accuracy, and always below LOW_FREQUENCY.

Decision: D166
"""

LOW_FREQUENCY = 1.0e6
"""Below this frequency in Hz the goal of Z is GOAL_Z_TIGHT.

Decision: D166
"""

GOAL_RESIDUAL = 1.0e-10
"""Without ports the corrections stop at this residual of the scaled system.

Decision: D166
"""

MOST_CORRECTIONS = 12
"""The most corrections; after them without the goal the fallback to LAPACK.

Decision: D166
"""

STALL_ACCEPTED = 1.0e-10
"""Below LOW_FREQUENCY a solve that ends because two corrections one after the other did not halve
the change of Z counts as reached if the last change is at most this part of the largest entry
(`_stalled`): there the goal GOAL_Z_TIGHT lies at the rounding floor of large matrices.

Decision: D166
"""

MOST_LENGTHS = 32
"""Up to this number L of different side lengths of the cells the C++ makes the matrix of any mesh;
above it only if L^2 is at most LENGTH_PAIRS_PER_UNKNOWN N (`refused`; time only).

Decision: D169
"""

LENGTH_PAIRS_PER_UNKNOWN = 10
"""With more than MOST_LENGTHS different side lengths L the C++ makes the matrix of a mesh of N
unknowns only if L^2 is at most this number times N (`refused`; time only: the points and weights
are made for every pair of lengths).

Decision: D169
"""

SEED = 0
"""Start of the random numbers of the compressed solve (recorded with the result if another)."""

BLOCK_SMALL = 288
"""The block of the compressed solve below BLOCK_LARGE_FROM unknowns (time only)."""

BLOCK_LARGE = 384
"""The block of the compressed solve from BLOCK_LARGE_FROM unknowns on (time only)."""

BLOCK_LARGE_FROM = 30000
"""The number of unknowns from which BLOCK_LARGE is used (time only)."""


def _processor():
    """True if the processor has what the module needs, without importing it: its start-up code
    already needs AVX2. A missing name or table of NumPy counts as no. Serves `z_matrix`."""
    try:
        umath = importlib.import_module("numpy._core._multiarray_umath")
        features = umath.__cpu_features__
        return all(features[name] for name in _FEATURES)
    except (ImportError, AttributeError, KeyError):
        return False


def _module():
    """The module pymom_native; RuntimeError with the reason if it cannot be used. Serves
    `z_matrix`."""
    if not _processor():
        raise RuntimeError("pymom_native cannot be used: the processor lacks one of "
                           + ", ".join(_FEATURES))
    try:
        return importlib.import_module("pymom_native")
    except ImportError as error:
        raise RuntimeError(f"pymom_native cannot be used: it is not installed ({error})") from error


def available():
    """True if `native_matrix` can run here: the processor has AVX2, FMA3, BMI and BMI2 and the
    module imports. Serves `z_matrix` (its tests)."""
    try:
        _module()
    except RuntimeError:
        return False
    return True


def _level_pairs(mesh, kernels):
    """Per unordered pair of levels with rooftops and per kind the kernel object of the mapping, or
    None: (z_a, z_b, kind, object for (z_a, z_b), object for (z_b, z_a)). Serves `z_matrix`."""
    levels = mom._rooftop_levels(mesh)
    for a, z_a in enumerate(levels):
        for z_b in levels[a:]:
            for kind in tables.KINDS:
                yield (z_a, z_b, kind, kernels.get((kind, z_a, z_b)),
                       kernels.get((kind, z_b, z_a)))


def _rules_refused(given):
    """None, or why the C++ cannot follow the checked `orders` entries given (a string): a pair rule
    other than "border", a far rule other than "moments". Serves `z_matrix`,
    `pymom.ports.b_filament`, `pymom.ports.port_impedance`."""
    if mom._rule_of(given) != "border":
        return "the C++ has the border rule only; the orders choose the product rule of the pairs"
    if mom._far_rule_of(given) != "moments":
        return "the C++ has the few distances only; the orders choose the product rule of the far " \
               "pairs"
    return None


def _cannot(mesh, kernels, orders):
    """None, or why the C++ cannot make the matrix of these arguments (a string): a pair rule other
    than "border", a far rule other than "moments", a kernel object that is not a `KernelTable` or
    has no `wavelength`, different objects for (z_p, z_q) and (z_q, z_p), more than 255 pieces.
    Serves `z_matrix`."""
    mom._check_mesh(mesh)
    mom._check_kernels(kernels)
    reason = _rules_refused(mom._check_orders(orders))
    if reason is not None:
        return reason
    starts = {}
    for z_a, z_b, kind, one, other in _level_pairs(mesh, kernels):
        where = f"({kind!r}, {z_a!r}, {z_b!r})"
        if z_a != z_b and one is not None and other is not None and one is not other:
            return f"different kernel objects for {where} and with the levels exchanged"
        kernel = one if one is not None else other
        if kernel is None:
            continue
        if not hasattr(kernel, "wavelength"):
            return f"the kernel object for {where} has no wavelength"
        if not isinstance(kernel, tables.KernelTable):
            return f"the kernel object for {where} is not a KernelTable"
        of_levels = starts.setdefault((z_a, z_b), set())
        of_levels.update(kernel.starts)
        if len(of_levels) > 255:
            return f"the kernel tables of the levels of {where} have more than 255 pieces"
    return None


def _side_lengths(mesh):
    """The number of different side lengths, in grid steps, of the cells that carry a half function
    (the entries of `sides` of `mom._FillPlan`). Serves `z_matrix`."""
    inner = mesh.edge_type == mom.EDGE_TYPES.index("inner")
    cells = np.unique(mesh.edge_cells[inner])
    found = set()
    for kind, block in enumerate(mesh.blocks):
        vertices = block.vertices[mesh.cell_row[cells[mesh.cell_type[cells] == kind]]]
        # the vertices 0 and 2 of a rectangle, as `mom._fill_plan`
        found.update((vertices[:, 2] - vertices[:, 0]).ravel().tolist())
    return len(found)


def _too_many_lengths(lengths, unknowns):
    """None, or why cells of `lengths` different side lengths are left to Python (a string): more
    than MOST_LENGTHS lengths L and L^2 > LENGTH_PAIRS_PER_UNKNOWN N (D169). Serves `z_matrix`,
    `pymom.ports.b_filament`, `pymom.ports.port_impedance`."""
    if lengths > MOST_LENGTHS and lengths**2 > LENGTH_PAIRS_PER_UNKNOWN * unknowns:
        return (f"the cells have {lengths} different side lengths, more than {MOST_LENGTHS}, and "
                f"{lengths}^2 is above {LENGTH_PAIRS_PER_UNKNOWN} times the {unknowns} unknowns: "
                "the C++ would take longer than Python")
    return None


def refused(mesh, kernels, orders):
    """None, or why the C++ does not make the matrix of these arguments (a string): what it cannot
    do (`_cannot`), or a mesh with so many different side lengths that the points and weights, made
    for every pair of lengths, take longer than the fill saves: more than MOST_LENGTHS lengths L and
    L^2 > LENGTH_PAIRS_PER_UNKNOWN N (D169). Serves `z_matrix`."""
    reason = _cannot(mesh, kernels, orders)
    if reason is not None:
        return reason
    return _too_many_lengths(_side_lengths(mesh), len(mesh.rooftops))


def why_not(mesh, kernels, orders):
    """None if the C++ makes the matrix of these arguments, else why not: the text of the
    RuntimeError of `_module` or that of `refused`. Serves `z_matrix`."""
    try:
        _module()
    except RuntimeError as error:
        return str(error)
    return refused(mesh, kernels, orders)


@dataclass
class NativeResult:
    """Result of `native_matrix`: handle, the matrix in the C++ (`unknowns`, `multiply`,
    `copy_full`, `entry`, `add_list`, `first_not_finite`); the other fields as in
    `pymom.mom.MatrixResult`. Serves `z_matrix`."""

    handle: object
    near_pairs: int
    far_pairs: int
    max_cell_d: float
    reported: tuple
    settings: dict


@dataclass(frozen=True)
class NativeMatrix:
    """A matrix of the C++ as `pymom.ports._port_excitation` needs it: unknowns, N; settings, the
    entries of `orders` given. It has no entries: whoever needs them refuses it. Serves
    `pymom.sweep.frequency_sweep`."""

    unknowns: int
    settings: dict


class _Empty:
    """The matrix of a mesh without rooftops, without a call of the C++. Serves `z_matrix`."""

    unknowns = 0
    bytes = 0

    def add_list(self, i, j, value):
        """Nothing to add."""

    def first_not_finite(self, threads):
        """None: there is no entry."""
        return None

    def multiply(self, x, threads):
        """C X for X without rows."""
        return np.zeros(x.shape, dtype=complex, order="F")

    def copy_full(self, threads):
        """The 0 x 0 matrix."""
        return np.zeros((0, 0), dtype=complex)


class Prepared:
    """The points and weights of the few distances of one mesh, kept from one call of
    `native_matrix` to the next: they depend on the sides of the cells and the largest numbers of
    points, not on the frequency. For one fill at a time (`full_matrix`). Serves `z_matrix`."""

    def __init__(self):
        self.sides = None   # (grid, side lengths in grid steps)
        self.most = None    # per side class (S, S) the largest m
        self.data = None    # the numbers, on a multiple of 64 bytes
        self.start = None   # int32 (max_points + 1, S * S)


def _aligned(count, line):
    """An uninitialised float array of `count` numbers that starts on a multiple of `line` bytes.
    Serves `z_matrix`."""
    raw = np.empty(count + line // 8)
    first = (-raw.ctypes.data % line) // 8
    return raw[first:first + count]


def _rules(prepared, native, sides, grid, wavelength, tol, room=None):
    """(data, start) of the points and weights of every side class (side of p, side of q) and every
    number of points m that it can need: one more than `mom._far_points` gives at the distance
    max(a, c), at most max_points (the C++ rounds up). Made by `mom._axis_rules`; kept in
    `prepared` and made anew only for another mesh or a larger m; those it held before are given up
    first. room: None, or a function called with the bytes of the new numbers (0 if all are kept)
    before any is made. Serves `z_matrix`."""
    lengths = sides / grid
    count = len(sides)
    a = np.repeat(lengths, count)
    c = np.tile(lengths, count)
    zero = np.zeros(len(a))
    most = mom._far_points(np.stack((zero, zero, a, a)), np.stack((zero, zero, c, c)),
                           np.maximum(a, c), wavelength, tol)[0]
    most = np.minimum(most + 1, native.max_points)
    key = (grid, tuple(sides.tolist()))
    if prepared.sides == key:
        if (most <= prepared.most).all():
            if room is not None:
                room(0)
            return prepared.data, prepared.start
        most = np.maximum(most, prepared.most)
    prepared.sides = prepared.most = prepared.data = prepared.start = None
    lane = native.register
    start = np.full((native.max_points + 1, count * count), -1, dtype=np.int32)
    total = 0
    for m in range(mom.N_MIN_FAR, int(most.max()) + 1):
        classes = np.flatnonzero(most >= m)
        rows = (m + lane - 1) // lane * lane
        start[m, classes] = total + 5 * rows * np.arange(len(classes))
        total += 5 * rows * len(classes)
    if room is not None:
        room(8 * total)
    data = _aligned(total, native.line)
    for m in range(mom.N_MIN_FAR, int(most.max()) + 1):
        classes = np.flatnonzero(most >= m)
        rows = (m + lane - 1) // lane * lane
        delta, weights = mom._axis_rules(a[classes], c[classes], m)
        block = np.zeros((len(classes), 5, rows))
        # the filling: the first point, weight 0
        block[:, 0, :] = delta[0][:, None]
        block[:, 0, :m] = delta.T
        block[:, 1:, :m] = weights.transpose(2, 0, 1)
        at = start[m, classes[0]]
        data[at:at + block.size] = block.ravel()
    prepared.sides, prepared.most, prepared.data, prepared.start = key, most, data, start
    return data, start


def _gauss(native):
    """Gauss points and weights on 0 ... 1 for 1 ... max_nodes points (`mom._gauss01`), as the C++
    reads them: row n for n points, row 0 not used, filled with the point 0.5 and the weight 0.
    Serves `z_matrix`."""
    point = np.full((native.max_nodes + 1, native.gauss_row), 0.5)
    weight = np.zeros((native.max_nodes + 1, native.gauss_row))
    for n in range(1, native.max_nodes + 1):
        point[n, :n], weight[n, :n] = mom._gauss01(n)
    return point, weight


def _powers(series, rho_a, rho_b, start, end):
    """The coefficients of x^0, x^1, ..., x = -1 ... 1 on [start, end], of the Chebyshev series
    `series` on [rho_a, rho_b] that holds [start, end]. A part of a piece is formed again: the
    polynomial is sampled at the Lobatto points of its degree there. Serves `_table_arrays` (no
    public function yet)."""
    series = np.array(series, dtype=complex)
    if (start, end) != (rho_a, rho_b) and len(series) > 1:
        values = [tables._clenshaw(list(series), (2.0 * rho - rho_a - rho_b) / (rho_b - rho_a))
                  for rho in tables._lobatto(start, end, len(series) - 1)]
        series = np.array(tables._coefficients(values), dtype=complex)
    return np.atleast_1d(chebyshev.cheb2poly(series))


def _table_arrays(g_table, k_table, dz, same_level):
    """The arrays of one pair of levels as the C++ reads them: (start, end, rho_max, dz, over_rho,
    far, close). Both kernels on common pieces (the pieces of both are cut at all limits of both);
    Chebyshev series in powers of x on each piece; a table that is None has zeros. A table that ends
    before the other one is continued beyond its end by its last polynomial, only where no unknown
    uses it (`mom._check_kernel` compares each table with the pairs that need it). far[piece,
    power] = re K, im K, re G, im G; close[piece, power, n - 2] = re G, im G, re K, im K of the
    repeated integrals, in the first piece Hat H_n itself, from the second on H_n (mom-assembly.md
    Sec. 5.5 step 9). Serves `z_matrix`."""
    present = [table for table in (g_table, k_table) if table is not None]
    rho_max = max(float(table.rho_max) for table in present)
    start = sorted({0.0} | {s for table in present for s in table.starts if s < rho_max})
    end = start[1:] + [rho_max]
    far, close = {}, {}
    # (table, first place of its two numbers in far, in close)
    for table, at_far, at_close in ((k_table, 0, 2), (g_table, 2, 0)):
        if table is None:
            continue
        columns = table._repeated[2]
        first_series = table._repeated[3]
        for piece, (s, e) in enumerate(zip(start, end)):
            source = max(int(np.searchsorted(table._columns[0], s, side="right")) - 1, 0)
            rho_a, rho_b, coefficients = table.pieces[source][:3]
            far[piece, at_far] = _powers(coefficients, rho_a, rho_b, s, e)
            for n in range(2, 6):
                if piece == 0:
                    series = first_series[n - 2]
                else:
                    series = np.trim_zeros(columns[n - 1][:, source], "b")
                    series = series if len(series) else np.zeros(1, dtype=complex)
                close[piece, n - 2, at_close] = _powers(series, rho_a, rho_b, s, e)
    pieces = len(start)
    far_powers = max(len(value) for value in far.values())
    far_array = np.zeros((pieces, far_powers, 4))
    for (piece, at), value in far.items():
        far_array[piece, :len(value), at] = value.real
        far_array[piece, :len(value), at + 1] = value.imag
    close_powers = max(len(value) for value in close.values())
    close_array = np.zeros((pieces, close_powers, 4, 4))
    for (piece, n, at), value in close.items():
        close_array[piece, :len(value), n, at] = value.real
        close_array[piece, :len(value), n, at + 1] = value.imag
    return (np.array(start), np.array(end), rho_max, dz, same_level, far_array, close_array)


@dataclass
class _Input:
    """The arrays and numbers of one fill; `mesh` is the object of the C++. Serves `z_matrix`."""

    mesh: object
    tables: list
    levels: int
    cells: np.ndarray
    wavelength: float
    sides: np.ndarray


def _mesh_of(native, mesh, stack, halves, plan):
    """(the object of the C++, the cells of `plan` in the order of the mesh, the indices of their
    levels, ascending, and the heights of these): the cells with their levels and the unknown on each
    of their sides, -1 for none. halves: per rooftop its axis and its two half functions, of which
    the cell alone is read (`mom._rooftop_halves`). Serves `z_matrix`, `pymom.ports.b_filament`,
    `pymom.ports.port_impedance`."""
    order = np.argsort(plan.cells)
    cells = plan.cells[order]
    position = {cell: n for n, cell in enumerate(cells.tolist())}
    of_mesh = mesh.cell_level[cells]
    used = np.unique(of_mesh)
    level = np.searchsorted(used, of_mesh).astype(np.int32)
    heights = np.array([mesh.levels[n] for n in used.tolist()], dtype=float)
    distance = np.array([mom._level_distance(stack, z) for z in heights.tolist()], dtype=float)
    corners = np.ascontiguousarray(plan.corners[:, order].T, dtype=np.int64)
    sides = np.full((len(cells), 4), -1, dtype=np.int32)
    for i, (axis, entries) in enumerate(halves):
        for k, (cell, *_) in enumerate(entries):
            sides[position[cell], 2 * (axis == "y") + k] = i
    built = native.Mesh(corners, level, np.ascontiguousarray(cells, dtype=np.int64), sides,
                        len(halves), float(mesh.grid), heights, distance)
    return built, cells, used, heights


def _mesh_input(native, mesh, stack, halves, plan):
    """The cells with a half function in the order of the mesh, their levels, the two cells of every
    rooftop, and the tables of every pair of levels. Serves `z_matrix`."""
    built, cells, used, heights = _mesh_of(native, mesh, stack, halves, plan)
    arrays = []
    for high in range(len(used)):
        for low in range(high + 1):
            pair = (int(used[low]), int(used[high]))
            found = [None, None]
            for key in (pair, pair[::-1]):
                for kind, kernel in enumerate(plan.kernels.get(key, (None, None))):
                    if found[kind] is None:
                        found[kind] = kernel
            arrays.append(_table_arrays(*found, abs(float(heights[high] - heights[low])),
                                        low == high))
    return _Input(mesh=built, tables=arrays, levels=len(used), cells=cells,
                  wavelength=_wavelength(plan), sides=plan.sides)


def _wavelength(plan):
    """The shortest wavelength of the kernel objects of a `mom._FillPlan`, inf without any. Serves
    `z_matrix`."""
    return min((float(kernel.wavelength) for pair in plan.kernels.values() for kernel in pair
                if kernel is not None), default=math.inf)


def _matrix_bytes(unknowns, tile):
    """The bytes of the lower half of the matrix in tiles of `tile` x `tile`. Serves
    `z_matrix`."""
    rows = -(-unknowns // tile)
    return rows * (rows + 1) // 2 * tile * tile * 16


def _available_memory():
    """MemAvailable of /proc/meminfo in bytes, or None if it cannot be read. Serves `z_matrix`,
    and `pymom.sweep.frequency_sweep`."""
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _wave_number(wavelength):
    """2 pi / wavelength, 0 for an infinite one. Serves `z_matrix`."""
    return 2.0 * math.pi / wavelength


def _settings_of(given):
    """(border, law) of the C++: the settings of the border rule, "pair_tol" from the `orders`
    entries given, and the constants of the law of the few distances. Serves `z_matrix`,
    `pymom.ports.b_filament`, `pymom.ports.port_impedance`."""
    return ((given.get("pair_tol", mom.PAIR_TOL), mom.BORDER_DROP, mom.SEGMENT_TOL, mom.U_MAX,
             mom.N_MIN, mom.N_MAX_BORDER, mom.N_EXTRA),
            (mom.FAR_C, mom.FAR_WAVE_C, mom.FAR_WAVE_D, mom.N_MIN_FAR, mom.N_MAX_FAR))


def _raise(error, of_ports=False):
    """The exception of an error of the fill (number, integral, cell p, cell q, value), with the
    message of `z_matrix`; of_ports: of the port integrals, with that of `pymom.ports`, which has
    one integral per pair. Serves `z_matrix`, `pymom.ports.b_filament`,
    `pymom.ports.port_impedance`."""
    number, integral, p, q, value = error
    if number == 1:
        raise MemoryError("the C++ fill could not get its memory")
    if number not in (2, 3):
        raise RuntimeError(f"internal error of the C++ fill ({number}): a close pair without its "
                           "class, or points that the rules do not hold")
    rule = "border" if number == 2 else "far"
    integral = (integral - 1) % len(mom._BASIC)  # the C++ has K first, `mom._BASIC` has K last
    if p > q:
        p, q = q, p
        integral = mom._EXCHANGED[integral]
    kind, t_p, t_q = (*tables.PORT_KINDS, "1", "1") if of_ports else mom._BASIC[integral]
    _checks.finite_value(f"cell-pair integral ({rule} rule) is nan or inf, {kind!r} with the "
                         f"weights {t_p!r}, {t_q!r} of the cells {p} and {q}", value)
    raise RuntimeError(f"the C++ fill reported a finite value as nan or inf: {value!r}")


def _resistance(mesh, halves, z_cell):
    """The list (i, j, l_ij) of the resistance of the metal, each pair i <= j of rooftops that
    share a cell and an axis once (mom-assembly.md Sec. 5.6 step 7; `mom._l_value`); no pair if
    every surface impedance is 0. Serves `z_matrix`."""
    if not np.any(z_cell):
        halves = ()
    on_cell = {}
    for i, (axis, sides) in enumerate(halves):
        for cell, *_ in sides:
            on_cell.setdefault((cell, axis), []).append(i)
    rows, columns, values = [], [], []
    for i, (axis, sides) in enumerate(halves):
        for j in sorted({j for cell, *_ in sides for j in on_cell[cell, axis] if j >= i}):
            rows.append(i)
            columns.append(j)
            values.append(mom._l_value(mesh, i, j, z_cell))
    return (np.array(rows, dtype=np.int64), np.array(columns, dtype=np.int64),
            np.array(values, dtype=complex))


@dataclass(frozen=True)
class Checked:
    """What `z_matrix` has made of its checked arguments before it asks for the C++: halves of
    `mom._rooftop_halves`, plan of `mom._fill_plan`, given the entries of `orders`, z_cell of
    `mom._check_z_s`, reports of `mom._wavelength_reports`. Serves `z_matrix`."""

    halves: tuple
    plan: object
    given: dict
    z_cell: tuple
    reports: tuple


def _check(mesh, kernels, stack, omega, z_s, orders):
    """(omega, `Checked`) of the arguments of `native_matrix`, by the checks of `z_matrix` in their
    order. Serves `pymom.sweep.frequency_sweep`, and `z_matrix` through its tests (it makes them
    itself)."""
    mom._check_mesh(mesh)
    omega = _checks.positive("omega", omega)
    greens._check_stack(stack)
    mom._check_kernels(kernels)
    for roof in mesh.rooftops:
        for cell in roof[:2]:
            mom._check_level(stack, mesh.cells[cell][4])
    given = mom._check_orders(orders)
    z_cell = mom._check_z_s(mesh, z_s)
    halves = mom._rooftop_halves(mesh)
    plan = mom._fill_plan(mesh, halves, kernels)
    reports = tuple(sorted(set(mom._wavelength_reports(mesh, stack, omega))))
    reason = _cannot(mesh, kernels, orders)
    if reason is not None:
        raise ValueError(reason)
    return omega, Checked(halves=halves, plan=plan, given=given, z_cell=z_cell, reports=reports)


def native_matrix(mesh, kernels, stack, omega, *, z_s=0, orders=None, threads=None,
                  prepared=None, checked=None, full_copy=False):
    """The matrix of `pymom.mom.z_matrix` made by the C++, kept there. Arguments as `z_matrix`;
    threads: None (os.cpu_count()) or an integer >= 1; prepared: a `Prepared` to keep the points
    and weights from one call to the next, or None; checked: None, or the `Checked` of `z_matrix`
    or of `_check`: then no argument is checked again (z_s and orders are not read); full_copy: True
    if the memory must also hold the full copy of the matrix (`full_matrix`).

    Raises what `z_matrix` raises for its arguments; ValueError with the reason of `refused`, but
    not for many different side lengths (D169 is about time; `z_matrix` asks `refused`);
    RuntimeError if the module cannot be used (`available`); MemoryError if the matrix, the points
    and weights not kept yet and, with `full_copy`, the full copy do not fit into the memory, before
    any work; ValueError with the message of `z_matrix` for an integral or an entry that is nan or
    inf (which of several bad pairs is named may differ). Returns a `NativeResult`. Serves
    `z_matrix` and `pymom.sweep.frequency_sweep`.
    """
    native = _module()
    if checked is None:
        omega, checked = _check(mesh, kernels, stack, omega, z_s, orders)
    halves, plan, given = checked.halves, checked.plan, checked.given
    threads = (os.cpu_count() or 1) if threads is None else _checks.integer("threads", threads, 1)
    if not halves:
        return NativeResult(handle=_Empty(), near_pairs=0, far_pairs=0, max_cell_d=0.0,
                            reported=checked.reports, settings=given)
    tol = given.get("far_tol", mom.FAR_TOL)

    def room(rules):
        """MemoryError if the matrix, `rules` bytes of new points and weights and the full copy do
        not fit. Serves `z_matrix`."""
        needed = _matrix_bytes(len(halves), native.tile) + rules
        if full_copy:
            needed += 16 * len(halves)**2
        free = _available_memory()
        if free is not None and needed > free:
            hint = "; engine='python' needs a little less" if full_copy else ""
            raise MemoryError(f"the matrix of {len(halves)} unknowns needs {needed} bytes, "
                              f"{free} are available{hint}")

    rules, start = _rules(Prepared() if prepared is None else prepared, native, plan.sides,
                          mesh.grid, _wavelength(plan), tol, room)
    data = _mesh_input(native, mesh, stack, halves, plan)
    point, weight = _gauss(native)
    border, law = _settings_of(given)
    factors = (omega * tl.MU_0, 1.0 / (omega * tl.EPS_0))
    handle, report = native.fill(data.mesh, data.tables, rules, start, point, weight, border, law,
                                 _wave_number(data.wavelength), tol, factors, threads)
    if handle is None:
        _raise(report)
    handle.add_list(*_resistance(mesh, halves, checked.z_cell))
    bad = handle.first_not_finite(threads)
    if bad is not None:
        i, j = bad
        _checks.finite_value(f"C[{i}, {j}] is nan or inf", handle.entry(i, j))
    return NativeResult(handle=handle, near_pairs=report["near_integrals"],
                        far_pairs=report["far_integrals"], max_cell_d=report["largest_cell_d"],
                        reported=checked.reports, settings=given)


class _Kept:
    """The `Prepared` kept from one fill of `z_matrix` to the next, at most one for the process, so
    that a sweep makes the points and weights once. A fill takes it out for its time (`take`; who
    finds none makes a new one) and puts it back only after a success (`put`; after an error or an
    interrupt it is dropped), so two Python threads never fill with the same one. Serves
    `z_matrix`."""

    def __init__(self):
        self.lock = threading.Lock()
        self.prepared = None

    def take(self):
        """The kept `Prepared`, no longer kept, or a new one. Serves `z_matrix`."""
        with self.lock:
            prepared, self.prepared = self.prepared, None
        return Prepared() if prepared is None else prepared

    def put(self, prepared):
        """Keeps `prepared` in place of the one kept, if any. Serves `z_matrix`."""
        with self.lock:
            self.prepared = prepared


_KEPT = _Kept()


def full_matrix(mesh, kernels, stack, omega, checked):
    """(the full matrix, `NativeResult` without its handle) by `native_matrix` for the arguments
    that `z_matrix` has checked (`checked`), with the points and weights of the call before
    (`_Kept`). The matrix is a new array of the caller; the half matrix of the C++ is freed before
    the return. Serves `z_matrix`."""
    prepared = _KEPT.take()
    result = native_matrix(mesh, kernels, stack, omega, prepared=prepared, checked=checked,
                           full_copy=True)
    _KEPT.put(prepared)
    handle, result.handle = result.handle, None
    return handle.copy_full(os.cpu_count() or 1), result


# ------------------------------------------------------------------------- the port integrals


def why_not_ports(port_tables, given, lengths, unknowns):
    """None if the C++ makes the port integrals, else why not (a string): the text of the
    RuntimeError of `_module`; a rule it does not have (`_rules_refused`); a kernel object that has
    no `wavelength`, is not a `pymom.ports.VoltageKernelTable` or has more than 255 pieces; too many
    different side lengths (`_too_many_lengths`, D169). port_tables: the kernel objects in use, by
    their keys; given: the checked entries of `orders`; lengths: the number of different sides of
    the cells of the pairs; unknowns: N. Serves `pymom.ports.b_filament`,
    `pymom.ports.port_impedance`."""
    from pymom import ports  # here, as `ports` imports this module in its functions

    try:
        _module()
    except RuntimeError as error:
        return str(error)
    reason = _rules_refused(given)
    if reason is not None:
        return reason
    for key, table in port_tables.items():
        if not hasattr(table, "wavelength"):
            return f"the kernel object for {key!r} has no wavelength"
        if not isinstance(table, ports.VoltageKernelTable):
            return f"the kernel object for {key!r} is not a VoltageKernelTable"
        if len(table.starts) > 255:
            return f"the port table for {key!r} has more than 255 pieces"
    return _too_many_lengths(lengths, unknowns)


def port_integrals(mesh, stack, of_level, given, plan, feeds, *, prepared=None, threads=None):
    """(values, close) of the port excitation by the C++ (port-excitation.md Sec. 4.3): values,
    complex (feed cells, cells of the mesh), I_P of each feed cell with each cell of `plan`; close,
    bool, True where the border rule made it; 0 and False for the other cells of the mesh.

    of_level: dict level index -> the port table for the cells of that level, for every level of
    `plan`; given: the checked entries of `orders`; plan: `mom._FillPlan` of the cells with a half
    function and of every feed cell; feeds: int64, the feed cells, ascending, all of one level;
    prepared: None, or the `Prepared` of the matrix, taken if it holds the points and weights of the
    side lengths of `plan`; else the one kept from the call before (`_Kept`); threads: None
    (os.cpu_count()) or an integer >= 1; the C++ takes no more than it has tasks. Whether the C++ can
    take the case has been asked before (`why_not_ports`). Raises ValueError with the message of
    `pymom.ports` for an integral that is nan or inf, MemoryError if there is no memory. Serves
    `pymom.ports.b_filament`, `pymom.ports.port_impedance`."""
    native = _module()
    threads = (os.cpu_count() or 1) if threads is None else threads
    halves = [(axis, ((plus,), (minus,))) for plus, minus, axis in mesh.rooftops]
    built, _, used, heights = _mesh_of(native, mesh, stack, halves, plan)
    level = int(mesh.cell_level[feeds[0]])
    arrays = []
    for high in range(len(used)):
        for low in range(high + 1):
            pair = int(used[low]), int(used[high])
            arrays.append(None if level not in pair else _table_arrays(
                None, of_level[pair[0] if pair[1] == level else pair[1]],
                abs(float(heights[high] - heights[low])), low == high))
    wavelength = min(float(table.wavelength) for table in of_level.values())
    tol = given.get("far_tol", mom.FAR_TOL)
    own = prepared is not None and prepared.sides == (mesh.grid, tuple(plan.sides.tolist()))
    if not own:
        prepared = _KEPT.take()
    rules, start = _rules(prepared, native, plan.sides, mesh.grid, wavelength, tol)
    border, law = _settings_of(given)
    values, close, report = native.port_integrals(
        built, arrays, rules, start, *_gauss(native), border, law, _wave_number(wavelength), tol,
        np.ascontiguousarray(feeds, dtype=np.int64), len(mesh.cells), threads)
    if values is None:
        _raise(report, of_ports=True)
    if not own:
        _KEPT.put(prepared)
    return values, close.astype(bool)


# --------------------------------------------------------------------- the Sommerfeld integrals


_KERNELS = {"g_a_xx": 0, "k_phi": 1, "p_phi": 2}
"""The numbers of `Kernel` in integral.hpp, by the kind of the table. Serves `kernel_table` and
`voltage_kernel_table`."""

_ENDS = {"halfspace": 0, "pec": 1, "metal": 2}
"""The numbers of `End` in integral.hpp. Serves `kernel_table` and `voltage_kernel_table`."""

_FAILURES = ("none", "residual", "branch", "not_finite", "panels", "algebraic", "tail",
             "small_node", "path")
"""The names of `Failure` in integral.hpp, at their numbers. Serves `kernel_table` and
`voltage_kernel_table`."""

_LARGEST = {"m_max": 2**53, "k_max": 2**30, "j_max": 2**30}
"""The largest numbers of the driver keywords that the C++ takes (its counters; far above any that
can be reached). Serves `kernel_table` and `voltage_kernel_table`."""


class NodeValue(NamedTuple):
    """A driver value of the C++: value, error (E_S) and scale (N) of `pymom.sommerfeld.S0Result`.
    Serves `kernel_table` and `voltage_kernel_table`."""

    value: complex
    error: float
    scale: float


def integral_available():
    """(True, "") if the C++ can make driver values here, else (False, why): the module and the
    addresses of the Bessel functions of SciPy. The fill and the solve do not need them. Serves
    `kernel_table` and `voltage_kernel_table`."""
    try:
        native = _module()
    except RuntimeError as error:
        return False, str(error)
    return tuple(native.integral_available())


def why_no_values(stack):
    """None if the C++ takes the driver values of tables of this stack, else why not: that of
    `integral_available`, or more layers than it holds. Serves `kernel_table` and
    `voltage_kernel_table`."""
    usable, why = integral_available()
    if not usable:
        return why
    most = _module().max_layers
    if stack.n_layers > most:
        return f"the C++ takes at most {most} layers, the stack has {stack.n_layers}"
    return None


def _driver_arguments(native, stack, omega, kernel, least, *, z, z_source, z_g, z_p, zeta, c_s,
                      retry, a=None, c_h=sommerfeld.C_H, c_retry=sommerfeld.C_RETRY,
                      path_options=None, tail_options=None):
    """(stack, integrand, settings), the arguments of `integrate` of the C++ under the names of
    integral.hpp, for `driver_values`; least: the smallest of the distances (the checks of the tail
    look at rho = 0 only). The checks are those of `sommerfeld.s0` and of its two parts, by the same
    functions. Raises ValueError if one of them fails or a number does not fit the C++. Serves
    `kernel_table` and `voltage_kernel_table`."""
    omega = _checks.positive("omega", omega)
    zeta = _checks.non_negative("zeta", zeta)
    k0, n_max = sommerfeld._scales(stack, omega)
    k_s = k0 * n_max
    a = sommerfeld._default_a(k0, n_max) if a is None else _checks.positive("a", a)
    c_h = _checks.positive("c_h", c_h)
    c_retry = _checks.positive("c_retry", c_retry)
    path = {name: sommerfeld._DEFAULTS[name] for name in sommerfeld._PATH_OPTIONS}
    path.update(sommerfeld._options("path_options", path_options, sommerfeld._PATH_OPTIONS))
    tail = dict(sommerfeld._TAIL_DEFAULTS)
    tail.update(sommerfeld._options("tail_options", tail_options, sommerfeld._TAIL_OPTIONS))
    alpha = 0.5 if c_s is None else sommerfeld.ALPHA_SUBTRACTED  # as `sommerfeld.s0` step 4
    (_, a, k_s, zeta, alpha, c_s, tau, k_max, c_z, c_cut, c_r, tau_s,
     j_max) = sommerfeld._tail_arguments(least, a, k_s, zeta, alpha, c_s, **tail)
    m_max = _checks.integer("m_max", path["m_max"], 1)
    for name, number in (("m_max", m_max), ("k_max", k_max), ("j_max", j_max)):
        if number > _LARGEST[name]:
            raise ValueError(f"{name} = {number!r} is more than the C++ can count")
    if sommerfeld.N_GAUSS != native.panel_points:
        raise ValueError(f"the C++ has {native.panel_points} points per panel")
    z_s = tl._bottom_z_s(stack, omega)
    layers = {name: np.array([getattr(layer, name) for layer in stack.layers], dtype=complex)
              for name in ("eps_t", "eps_z", "mu_t", "mu_z")}
    point, weight = sommerfeld._gauss_legendre(sommerfeld.N_GAUSS)
    return (
        {"height": np.array(stack.heights, dtype=float), **layers, "bottom": _ENDS[stack.bottom],
         "top": _ENDS[stack.top], "z_s": 0j if z_s is None else z_s, "omega": omega,
         "eps_0": tl.EPS_0, "mu_0": tl.MU_0, "k0": k0, "k_s": k_s, "a": a},
        {"kernel": _KERNELS[kernel], "z": z, "z_source": z_source, "z_g": z_g, "z_p": z_p,
         "subtract": c_s is not None, "c_s": 0j if c_s is None else c_s, "zeta": zeta},
        {"path": {"c_h": c_h, "tau": _checks.positive("tau", path["tau"]),
                  "tau_s": _checks.positive("tau_s", path["tau_s"]),
                  "stagnation": sommerfeld.STAGNATION_FACTOR, "c_e": sommerfeld.C_E,
                  "least": sommerfeld.M0_MIN, "most": m_max, "least_node": KRHO_MIN},
         "tail": {"alpha": alpha, "tau": tau, "c_z": c_z,
                  "last_panel": sommerfeld.LAST_PANEL_FRACTION, "c_cut": c_cut,
                  "residual": sommerfeld.RESIDUAL_LIMIT, "c_e": sommerfeld.TAIL_C_E,
                  "bessel_rounding": sommerfeld.BESSEL_ROUNDING_FACTOR, "c_r": c_r,
                  "tau_s": tau_s, "k_max": k_max, "j_max": j_max, "order": sommerfeld.MM_ORDER,
                  "max_panels": sommerfeld.MAX_PANELS},
         "retry": retry, "c_retry": c_retry, "g_p": sommerfeld.G_P,
         "path_floor": sommerfeld.PATH_FLOOR, "separation": sommerfeld.SEPARATION_LIMIT,
         "g_t": sommerfeld.G_T, "point": np.array(point), "weight": np.array(weight)})


def driver_values(stack, omega, kernel, rho, *, z=0.0, z_source=0.0, z_g=0.0, z_p=0.0, zeta=0.0,
                  c_s=None, retry=False, threads=None, **driver):
    """The driver values S_0 of one kernel at the distances `rho` (sommerfeld-driver.md Sec. 4.1
    "In C++"), each as `sommerfeld.s0` makes it, but not to the last digit (D172).

    stack    : `pymom.tl.Stack` for which `why_no_values` gives None, isotropic or uniaxial
    omega    : angular frequency, rad/s
    kernel   : "g_a_xx", "k_phi" (heights z, z_source) or "p_phi" (span z_g to z_p, level z_source)
    rho      : a sequence of distances, m, finite and >= 0; the value of one does not depend on the
               others
    zeta, c_s, retry : as `sommerfeld.s0`
    driver   : its keywords a, c_h, c_retry, path_options, tail_options
    threads  : None (os.cpu_count()) or an integer >= 1
    Returns a list, for each distance a `NodeValue`, or, where the C++ gave up, the name of its
    `Failure`. If the arguments fail a check of `sommerfeld.s0` or do not fit the C++, "argument"
    for all of them: Python then gives the value or its message. Serves `kernel_table` and
    `voltage_kernel_table`."""
    if not rho:
        return []
    native = _module()
    try:
        arguments = _driver_arguments(native, stack, omega, kernel, min(rho), z=z,
                                      z_source=z_source, z_g=z_g, z_p=z_p, zeta=zeta, c_s=c_s,
                                      retry=retry, **driver)
    except ValueError:
        return ["argument"] * len(rho)
    threads = (os.cpu_count() or 1) if threads is None else threads
    found = native.integrate(*arguments, np.array(rho, dtype=float), threads)
    return [NodeValue(value, error, scale) if failure == 0 else _FAILURES[failure]
            for value, error, scale, failure in zip(*(part.tolist() for part in found))]


# --------------------------------------------------------------------------------- the solve


def solve_available():
    """(True, "") if `native_solve` can run here, else (False, why): the module and the addresses
    of BLAS and LAPACK of SciPy. Serves `pymom.sweep.frequency_sweep` and
    `pymom.refine.largest_unknowns`."""
    try:
        native = _module()
    except RuntimeError as error:
        return False, str(error)
    return tuple(native.solve_available())


def half_matrix_bytes(unknowns):
    """The bytes of the half matrix of `unknowns` unknowns in the C++. Serves
    `pymom.sweep.frequency_sweep`."""
    return _matrix_bytes(unknowns, _module().tile)


class CompressedFactors:
    """The compressed factors of one matrix (compressed-solve.md Sec. 1, 2) at the normal limit
    (D165), without the matrix: it is given back as soon as they are made
    (`Factors.release_matrix`). Serves `pymom.sweep.frequency_sweep`.

    factors : the object of the C++, None if they could not be made
    why     : the reason then, else ""
    bytes   : their size, 0 without factors
    """

    def __init__(self, handle, loops):
        """handle : the matrix (`NativeResult.handle`); loops : `mom._loop_unknowns` of its mesh.
        MemoryError if the C++ does not get its memory."""
        native = _module()
        unknowns = handle.unknowns
        block = BLOCK_SMALL if unknowns < BLOCK_LARGE_FROM else BLOCK_LARGE
        with _BLAS:
            ordered = native.Loops(handle, loops.start, loops.row, loops.sign, loops.place, block)
            self.factors, report = native.factorise(
                handle, ordered, (COMPRESS_TOL, CHECK_VECTORS, SEED, os.cpu_count() or 1))
        if self.factors is None:
            self.why, self.bytes = _why_singular(report), 0
        else:
            self.factors.release_matrix()
            self.why, self.bytes = "", self.factors.bytes

    def solve(self, rhs):
        """About C^-1 rhs (N x k, order of the mesh) by the factors alone, without corrections
        (compressed-solve.md Sec. 3)."""
        with _BLAS:
            return self.factors.solve(np.asfortranarray(rhs, dtype=complex))


class _BlasThreads:
    """The threads of the BLAS libraries (SciPy, NumPy) off while a compressed solve runs: our own
    threads call them (Q471). One object for the process, with a lock and a counter around one
    `threadpoolctl.ThreadpoolController`: the first user switches off and keeps the old numbers,
    the last one switches back. `with` gives the libraries that still have more than one thread.
    Serves `pymom.sweep.frequency_sweep`.

    threadpoolctl lets only one Python thread set the numbers of an OpenBLAS with its own threads
    (others are ignored without a word), and the first and the last user may be different
    threads: the ownership is given up around each switch (`_release`). If another thread sets a
    limit of its own during a solve and takes it back after the solve, the libraries stay at one
    thread: threadpoolctl cannot prevent that."""

    def __init__(self):
        self.lock = threading.Lock()
        self.users = 0
        self.controller = None
        self.limiter = None

    def __enter__(self):
        with self.lock:
            if self.users == 0:
                if self.controller is None:
                    threadpoolctl = importlib.import_module("threadpoolctl")
                    found = threadpoolctl.ThreadpoolController()
                    self.controller = found.select(user_api="blas")
                self._release()
                self.limiter = self.controller.limit(limits=1)
                self._release()
            self.users += 1
            try:
                found = self.controller.info()
                if not found:
                    return ("no BLAS library found: its threads are not switched off",)
                return tuple(f"{one['prefix']} has {one['num_threads']} threads"
                             for one in found if one["num_threads"] > 1)
            except BaseException:
                self._leave()
                raise

    def __exit__(self, *exception):
        with self.lock:
            self._leave()

    def _leave(self):
        self.users -= 1
        if self.users == 0:
            limiter, self.limiter = self.limiter, None
            self._release()
            limiter.restore_original_limits()
            self._release()

    def _release(self):
        """Lets any thread set the numbers next (no thread owns the libraries). Serves
        `pymom.sweep.frequency_sweep`."""
        for library in getattr(self.controller, "lib_controllers", ()):
            clear = getattr(library, "clear_controlling_thread", None)
            if clear is not None:
                clear(force=True)


_BLAS = _BlasThreads()


@dataclass
class NativeSolution:
    """Result of `native_solve`. alpha: X, the shape of B, order of the mesh. z: Z_dir - (the
    product formula X^T B + B^T X - X^T C X), k x k, or None without z_dir; residual: the largest
    ||b - C x|| / ||b|| over the columns (||C x|| for b = 0); condition: the estimate of the
    1-norm condition of C, or None if not asked for; fallback: None, or why LAPACK in double made
    the result; corrections, change: of the compressed solve (of the failed one with a fallback);
    notes: BLAS libraries with more than one thread, or that none was found, and the last change of
    Z of a solve below 1 MHz that ended above its goal and is accepted (STALL_ACCEPTED); loops,
    loop_entries: N_l and the entries of T; factors: numbers of the factorisation (empty after a
    failed one); factor_bytes; settings: those that differ from the defaults. Serves
    `pymom.sweep.frequency_sweep`."""

    alpha: np.ndarray
    z: np.ndarray | None
    residual: float
    condition: float | None
    fallback: str | None
    corrections: int
    change: tuple
    notes: tuple
    loops: int
    loop_entries: int
    factors: dict
    factor_bytes: int
    settings: dict


def _condition(native, handle, factors, threads):
    """The estimate of the 1-norm condition of C: the 1-norm of C times that of C^-1 estimated by
    `scipy.sparse.linalg.onenormest` with the factors (C is symmetric, so the adjoint of C^-1 is
    conj(C^-1 conj(x))). The estimator takes NumPy's global random numbers: they start from 0 here
    and are put back after it. Serves `native_solve` (its tests)."""
    def solve(v):
        return factors.solve(np.asfortranarray(v, dtype=complex))

    def adjoint(v):
        return np.conj(solve(np.conj(v)))

    unknowns = handle.unknowns
    inverse = scipy.sparse.linalg.LinearOperator(
        (unknowns, unknowns), matvec=solve, rmatvec=adjoint, matmat=solve, rmatmat=adjoint,
        dtype=complex)
    state = np.random.get_state()
    np.random.seed(0)
    try:
        of_inverse = float(scipy.sparse.linalg.onenormest(inverse))
    finally:
        np.random.set_state(state)
    return float(native.one_norm(handle, threads)) * of_inverse


def _why_singular(error):
    """The text of an error "singular" of the C++. Serves
    `pymom.sweep.frequency_sweep`."""
    what = {1: "a diagonal entry of T^T C T is zero or not finite",
            2: "a diagonal block of the factorisation has no inverse",
            3: "nan or inf in the solution"}
    if error["a"] == 3:  # of the whole solution, no unknown to name
        return what[3]
    return f"{what.get(error['a'], 'singular')} (unknown {error['p']})"


def _stalled(change):
    """True if the corrections with the changes of Z `change` ended because the last two did not
    halve it (compressed-solve.md Sec. 4), not because there were MOST_CORRECTIONS of them. Serves
    `pymom.sweep.frequency_sweep`."""
    return len(change) >= 3 and all(change[n] > 0.5 * change[n - 1] for n in (-1, -2))


def _full_solve(native, handle, b, threads, reason):
    """The fallback: C X = B by LAPACK in double (`mom._factorise` in place of the full copy,
    `mom._back_substitute` with the residual by the half matrix). Returns (X, residual,
    condition). MemoryError naming both reasons if the copy does not fit. Serves
    `pymom.sweep.frequency_sweep`."""
    unknowns = handle.unknowns
    needed = 16 * unknowns * unknowns
    free = _available_memory()
    if free is not None and needed > free:
        raise MemoryError(f"{reason}; the fallback to LAPACK needs {needed} bytes for the full "
                          f"matrix, {free} are available")
    norm = native.one_norm(handle, threads)
    # the full matrix is symmetric, so its transpose is the same matrix column by column
    full = handle.copy_full(threads).T
    lu, piv, condition = mom._factorise(full, overwrite_a=True, anorm=norm)
    if b.ndim == 2 and b.shape[1] == 0:
        return np.zeros(b.shape, dtype=complex, order="F"), 0.0, condition

    def product(column):
        return handle.multiply(np.asfortranarray(column), threads)

    x, residual = mom._back_substitute(full, lu, piv, b, product=product)
    return np.asfortranarray(x), residual, condition


def native_solve(handle, mesh, B, z_dir=None, *, omega, threads=None, high_accuracy=False,
                 condition=False, compress_tol=None, check_vectors=None, goal_z=None,
                 goal_residual=None, most=None, block=None, seed=None):
    """X of C X = B for the matrix `handle` of `native_matrix` (or of its `Matrix`) of `mesh`, by
    the compressed solve in C++: loop unknowns (AR-062a), factors of compressed blocks in single
    precision (D165), corrections with C until Z changes by at most the goal (D166), and LAPACK
    in double if that fails (the text in `fallback`). Below 1 MHz a solve with ports whose change no
    longer halves, the last one at most STALL_ACCEPTED, counts as reached (`notes`).

    B: (N,) or (N, k), finite, order of the mesh; z_dir: the direct term of the ports (k x k) or
    None (no ports: the corrections then stop at the residual); omega: rad/s, > 0; threads: None
    (os.cpu_count()) or >= 1; high_accuracy: the tight goal of Z (also below 1 MHz); condition:
    estimate the condition of C. compress_tol, check_vectors, goal_z, goal_residual, most, block,
    seed: settings of the module (D165, D166).

    Raises ValueError for bad arguments and for an exactly singular C (the message of
    `pymom.mom.solve`), RuntimeError if the solve cannot be used (`solve_available`), MemoryError.
    SciPy's BLAS runs on one thread meanwhile. Returns a `NativeSolution`. Serves
    `pymom.sweep.frequency_sweep` (method "all").
    """
    native = _module()
    usable, why = native.solve_available()
    if not usable:
        raise RuntimeError(f"the compressed solve cannot be used: {why}")
    mom._check_mesh(mesh)
    omega = _checks.positive("omega", omega)
    b = mom._check_solve_array("B", B, (1, 2))
    unknowns = handle.unknowns
    if len(mesh.rooftops) != unknowns or b.shape[0] != unknowns:
        raise ValueError(f"the matrix has {unknowns} unknowns, the mesh {len(mesh.rooftops)}, B "
                         f"{b.shape[0]} rows")
    columns = 1 if b.ndim == 1 else b.shape[1]
    if z_dir is not None:
        z_dir = mom._check_solve_array("z_dir", z_dir, (2,))
        if z_dir.shape != (columns, columns):
            raise ValueError(f"z_dir must be {columns} x {columns}, got {z_dir.shape}")
    threads = (os.cpu_count() or 1) if threads is None else _checks.integer("threads", threads, 1)
    tight = high_accuracy or omega < 2.0 * math.pi * LOW_FREQUENCY
    given = {"compress_tol": compress_tol, "check_vectors": check_vectors, "goal_z": goal_z,
             "goal_residual": goal_residual, "most": most, "block": block, "seed": seed}
    defaults = {"compress_tol": COMPRESS_TOL, "check_vectors": CHECK_VECTORS,
                "goal_z": GOAL_Z_TIGHT if tight else GOAL_Z, "goal_residual": GOAL_RESIDUAL,
                "most": MOST_CORRECTIONS, "seed": SEED,
                "block": BLOCK_SMALL if unknowns < BLOCK_LARGE_FROM else BLOCK_LARGE}
    used = {name: defaults[name] if value is None else value for name, value in given.items()}
    if omega < 2.0 * math.pi * LOW_FREQUENCY:  # always below 1 MHz (D166)
        used["goal_z"] = min(used["goal_z"], GOAL_Z_TIGHT)
    settings = {name: value for name, value in used.items() if value != defaults[name]}
    if high_accuracy:
        settings["high_accuracy"] = True
    if unknowns == 0:
        return NativeSolution(alpha=np.zeros(b.shape, dtype=complex, order="F"),
                              z=None if z_dir is None else z_dir, residual=0.0, condition=None,
                              fallback=None, corrections=0, change=(), notes=(), loops=0,
                              loop_entries=0, factors={}, factor_bytes=0, settings=settings)
    loops = mom._loop_unknowns(mesh)
    rhs = np.asfortranarray(b)
    reason, x, z, numbers, estimate = None, None, None, {}, None
    corrections, change, residual, factor_bytes = 0, (), 0.0, 0
    with _BLAS as notes:
        ordered = native.Loops(handle, loops.start, loops.row, loops.sign, loops.place,
                               used["block"])
        factors, report = native.factorise(
            handle, ordered, (used["compress_tol"], used["check_vectors"], used["seed"], threads))
        if factors is None:
            reason = _why_singular(report)
        else:
            numbers, factor_bytes = report, factors.bytes
            x, z, refined = native.refine(
                handle, factors, (used["goal_z"], used["goal_residual"], used["most"], threads),
                rhs, z_dir)
            if x is None:
                reason = _why_singular(refined)
            else:
                corrections, change = refined["corrections"], tuple(refined["change"])
                residual = max(refined["residual"], default=0.0)
                reached = refined["reached"]
                if (not reached and z_dir is not None and _stalled(change)
                        and omega < 2.0 * math.pi * LOW_FREQUENCY
                        and change[-1] <= STALL_ACCEPTED):
                    reached = True
                    notes = (*notes, f"the goal {used['goal_z']:.3g} of the change of Z was not "
                                     f"met: the change no longer halves, last {change[-1]:.2e}, at "
                                     f"most STALL_ACCEPTED = {STALL_ACCEPTED:.3g} (D166)")
                if not reached:
                    last = f", last {change[-1]:.2e}" if change else ""
                    reason = (f"the goal was not met after {corrections} corrections{last}")
                elif condition:
                    estimate = _condition(native, handle, factors, threads)
        del factors, ordered
    if reason is not None:
        reason = f"compressed solve: {reason}; solved by LAPACK in double"
        x, residual, estimate = _full_solve(native, handle, b, threads, reason)
        if not condition:
            estimate = None
        z = None
        if z_dir is not None:
            solution = x.reshape(unknowns, columns)
            z = z_dir - rhs.reshape(unknowns, columns).T @ solution
    elif z is not None:
        z = z_dir - z
    return NativeSolution(alpha=x, z=z, residual=residual, condition=estimate, fallback=reason,
                          corrections=corrections, change=change, notes=notes,
                          loops=loops.loops, loop_entries=len(loops.row), factors=numbers,
                          factor_bytes=factor_bytes, settings=settings)
