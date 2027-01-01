"""Kernel tables in the lateral distance for one pair of conductor levels (ladder rung 6).

Rung 6, WP-06b, WP-08g: tables of G^A_xx and K^Phi in rho on 0 <= rho <= rho_max (AD-145a;
spec/algorithms/mom-assembly.md Sec. 5.5 steps 1-8; D38, D52, D56, D93, D131, D132). Since WP-08g
a table is piecewise Chebyshev: start pieces [0, s], [s, 2s], [2s, 4s], ... up to rho_max, each
cut into equal parts no longer than c_lambda lambda_s; per piece the Chebyshev interpolant through
the Lobatto points of degree n = n_start, 2 n_start, ..., n_max, then halving of the piece up to
max_split times; the accepted series is chopped and evaluated by Clenshaw's recurrence. For
z_m = z_n the pieces interpolate h = rho K = C_s/(2 pi) + rho F, F the regular part of WP-06a
(`greens.regular_g_a_xx`, `regular_k_phi`), and `KernelTable.regular` returns
F = (h - C_s/(2 pi))/rho, F(0) from one driver call at rho = 0; `KernelTable.value` adds
K_s = C_s/(2 pi rho). For z_m != z_n they interpolate the full kernel h = K (`greens.g_a_xx`,
`k_phi` at z = z_m, z' = z_n), K_s = 0. Every sample is one driver call through those functions;
no Sommerfeld integral is evaluated here.
WP-08h: the port kernel table of `pymom.ports` (AA-028a) is built by the same rule (D134;
mom-assembly.md Sec. 5.5 "Port tables"): the piece builder `_chebyshev`, the scale, wavelength
and start pieces, the guards and the settings record of the six table settings, the look-ups
and the rho checks are private helpers shared by `kernel_table` and
`pymom.ports.voltage_kernel_table` and by the two table classes. `PORT_KINDS` names its kind.
WP-08j-1: `KernelTable.repeated_integrals` (AD-145c; Sec. 5.5 step 9, D136) gives the repeated
integrals of rho K from the series of the pieces, for the border rule of `pymom.mom`; no driver
call. Its private helpers (`_repeated_columns`, `_repeated_array_of`) serve the port table too.
WP-08n (D150): the matrix fill of `pymom.mom` takes the kernel at the distances of many cell pairs
as two real arrays, all distances in one known piece or each in its own (`_value_parts_of`,
`KernelTable._value_parts`, `KernelTable._piece_of`): the interpolant and the recurrence are those
of `value_array`, the kernel of one level is h/rho.
Conventions (spec/conventions.md): e^{j omega t}, SI units, both kernels in 1/m. Input checks:
`pymom._checks` (Q148).
"""

import bisect
import functools
import inspect
import math
from dataclasses import dataclass, field

import numpy as np

from pymom import _checks, greens, tl

TAU_TAB = 1.0e-6
"""Default tolerance tau_tab, relative to the full kernel |K_s + F|, of the pointwise tolerance
of a sample of a K table (mom-assembly.md Sec. 5.5 step 6; D52). Input of `kernel_table` (user
accuracy control); the default of the other-level port table and, through its K^Phi table, the
setting of the same-level port table (`pymom.ports.voltage_kernel_table`, mom-assembly.md
Sec. 5.5 "Port tables"; D134).

Implements: AD-145a
Decision: D38, D131, D134
"""
C_N = 1.0e-11
"""Default factor c_N of the absolute floor c_N N of the pointwise tolerance of a sample (D52),
N the scale the driver returns for that sample (mom-assembly.md Sec. 5.5 step 6). Input of
`kernel_table`; the default of the other-level port table and, through its K^Phi table, the
setting of the same-level port table (`pymom.ports.voltage_kernel_table`; D134).

Implements: AD-145a
Decision: D52, D56, D134
"""
N_START = 8
"""Default first degree n of the Chebyshev interpolant of a piece (mom-assembly.md Sec. 5.5
step 6); n doubles from it up to n_max. Input of `kernel_table`; the default of the other-level
port table and, through its K^Phi table, the setting of the same-level port table
(`pymom.ports.voltage_kernel_table`; D134).

Implements: AD-145a
Decision: D131, D134
"""
N_MAX = 64
"""Default largest degree of a piece before it is halved (mom-assembly.md Sec. 5.5 step 6);
n_max = n_start * 2**k. Input of `kernel_table`; the default of the other-level port table and,
through its K^Phi table, the setting of the same-level port table
(`pymom.ports.voltage_kernel_table`; D134).

Implements: AD-145a
Decision: D131, D134
"""
MAX_SPLIT = 12
"""Default number of halvings of a start piece; a piece at this depth that fails at n_max is
accepted and counted, accuracy inf (mom-assembly.md Sec. 5.5 step 6; D24, D93). Input of
`kernel_table`; the default of the other-level port table and, through its K^Phi table, the
setting of the same-level port table (`pymom.ports.voltage_kernel_table`; D134).

Implements: AD-145a
Decision: D131, D134
"""
C_LAMBDA = 1.0
"""Default factor c_lambda: each span of the start pieces is cut into equal parts no longer than
c_lambda lambda_s, lambda_s the shortest guided wavelength of the stack (mom-assembly.md Sec. 5.5
step 4). Input of `kernel_table`; the default of the other-level port table and, through its
K^Phi table, the setting of the same-level port table (`pymom.ports.voltage_kernel_table`;
D134).

Implements: AD-145a
Decision: D131, D134
"""
ESTIMATE_TAIL = 3
"""Number of trailing Chebyshev coefficients whose largest modulus is the error estimate of a
piece, max(|c_{n-2}|, |c_{n-1}|, |c_n|) (mom-assembly.md Sec. 5.5 step 6). Not a keyword.

Implements: AD-145a
Decision: D131
"""
CHOP_FACTOR = 0.5
"""Factor of the chop budget of an accepted piece: trailing coefficients are dropped while
est + the sum of their moduli <= CHOP_FACTOR times the smallest tau-only tolerance of the piece's
nodes (mom-assembly.md Sec. 5.5 step 6; Q349 (b), Q350 (a)). Not a keyword.

Implements: AD-145a
Decision: D131
"""
MAX_SPLIT_LIMIT = 20
"""Guard on `max_split`, checked before any driver call. A guard against a run that does not end
in practice, not an accuracy setting.

Implements: AD-145a
Decision: D131
"""
N_MAX_LIMIT = 1024
"""Guard on `n_max`, checked before any driver call (a piece of degree n costs n + 1 samples and
an O(n^2) coefficient sum). Not an accuracy setting.

Implements: AD-145a
Decision: D131
"""
MAX_START_PIECES = 100000
"""Guard on the number of start pieces (mom-assembly.md Sec. 5.5 step 4), checked before any
driver call; a small lambda_s (a dense layer at a high frequency) or a small c_lambda over a large
rho_max reaches it. Not an accuracy setting.

Implements: AD-145a
Decision: D131
"""

KINDS = ("g_a_xx", "k_phi")
"""The two kernels a table can hold (WP-06b Sec. 4.1)."""
PORT_KINDS = ("p_phi",)
"""Kinds of kernel objects that `pymom.mom.cell_pair_integral` accepts but `pymom.mom.mesh_kernels`
does not build: the port kernel table `pymom.ports.VoltageKernelTable` (WP-07a, Q198)."""

_SAME_LEVEL_KEYWORDS = ("a", "c_h", "path_options", "tail_options")
"""Driver keywords of `greens.regular_g_a_xx`, `regular_k_phi` (z_m = z_n). Serves
`kernel_table`."""
_TWO_LEVEL_KEYWORDS = ("a", "c_h", "c_retry", "path_options", "tail_options")
"""Driver keywords of `greens.g_a_xx`, `k_phi` (z_m != z_n). Serves `kernel_table`."""


# ======================================================================= the rho checks


def _check_rho(rho, rho_max):
    """rho checked: a finite real number >= 0 (`_checks.non_negative`, nan raises) and
    <= rho_max. Serves `KernelTable.regular`, `value` and `pymom.ports.VoltageKernelTable.regular`,
    `value` (the look-ups of `kernel_table` and `pymom.ports.voltage_kernel_table`)."""
    rho = _checks.non_negative("rho", rho)
    if rho > rho_max:
        raise ValueError(f"rho = {rho!r} is beyond the table's rho_max = {rho_max!r}")
    return rho


def _check_rho_array(rho, rho_max):
    """rho checked once for the array: a 1-D array of finite real numbers >= 0 (nan raises) and
    <= rho_max, returned as a float64 array. Serves `KernelTable.regular_array`, `value_array`
    and `pymom.ports.VoltageKernelTable.regular_array`, `value_array` (the look-ups of
    `kernel_table` and `pymom.ports.voltage_kernel_table`), and the `repeated_integrals` of
    both."""
    arr = np.asarray(rho)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"rho must be an array of real numbers, got dtype {arr.dtype}")
    arr = arr.astype(float)
    if arr.ndim != 1:
        raise ValueError(f"rho must be a 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("rho must hold finite real numbers (no nan or inf)")
    if arr.size and arr.min() < 0.0:
        raise ValueError(f"rho must be >= 0, got {arr.min()!r}")
    if arr.size and arr.max() > rho_max:
        raise ValueError(f"rho = {arr.max()!r} is beyond the table's rho_max = "
                         f"{rho_max!r}")
    return arr


def _check_value_rho(rho, rho_max, same_level):
    """`_check_rho_array` for a look-up of the kernel itself: for one level (z_m = z_n) rho = 0 is
    refused too, K_s diverges there. Returns the float64 array. Serves `KernelTable.value_array`
    and `pymom.mom.z_matrix` (through `KernelTable._value_parts`)."""
    rho = _check_rho_array(rho, rho_max)
    if same_level and rho.size and rho.min() == 0.0:
        raise ValueError("rho = 0 with z_m = z_n: the static part C_s/(2 pi rho) diverges; "
                         "use regular_array for F(0)")
    return rho


# ================================================================ the Chebyshev pieces


def _lobatto(rho_a, rho_b, n):
    """The n + 1 Lobatto points of degree n on [rho_a, rho_b]: rho_j = rho_a + (rho_b - rho_a)
    (cos(pi j/n) + 1)/2, j = 0 ... n, with rho_0 = rho_b and rho_n = rho_a exactly (the grid
    cos(j pi/n) of AT2017 p. 3, mapped; mom-assembly.md Sec. 5.5 step 5). The angle is formed as
    math.pi * j / n with integers j, n, so that node j of degree n and node 2j of degree 2n are
    the same float. Serves `kernel_table` and `pymom.ports.voltage_kernel_table` (through
    `_chebyshev`) and `KernelTable.rhos`, `pymom.ports.VoltageKernelTable.rhos` (through
    `_sampled_rhos`)."""
    nodes = []
    for j in range(n + 1):
        if j == 0:
            nodes.append(rho_b)
        elif j == n:
            nodes.append(rho_a)
        else:
            nodes.append(rho_a + (rho_b - rho_a) * (math.cos(math.pi * j / n) + 1.0) / 2.0)
    return nodes


@functools.lru_cache(maxsize=None)
def _cosines(n):
    """cos(pi m/n) for m = 0 ... 2n - 1, each formed as math.cos(math.pi * m / n), kept per n
    (the factors of the DCT-I sum of `_coefficients`, looked up by m = (j k) mod 2n). Serves
    `kernel_table` and `pymom.ports.voltage_kernel_table` (through `_coefficients`)."""
    return tuple(math.cos(math.pi * m / n) for m in range(2 * n))


def _coefficients(h):
    """The Chebyshev coefficients c_0 ... c_n of the interpolant through the samples h_0 ... h_n
    at the Lobatto points of degree n = len(h) - 1 (mom-assembly.md Sec. 5.5 step 5; the series
    of AT2017 eq. (1), truncated; the DCT-I sum): c_k = (2/n) sum_{j=0..n} w_j h_j
    cos(pi ((j k) mod 2n)/n), w_0 = w_n = 1/2, else 1; then c_0 and c_n halved. The sum runs
    j = 0 ... n in order (sequential, CLAUDE.md); j k is reduced modulo 2n in integers before the
    angle is formed. Returns a list of complex. Serves `kernel_table` and
    `pymom.ports.voltage_kernel_table` (through `_chebyshev`)."""
    n = len(h) - 1
    cosines = _cosines(n)
    coefficients = []
    for k in range(n + 1):
        total = 0j
        for j in range(n + 1):
            w = 0.5 if j == 0 or j == n else 1.0
            total += w * h[j] * cosines[(j * k) % (2 * n)]
        c_k = (2.0 / n) * total
        if k == 0 or k == n:
            c_k = c_k / 2.0
        coefficients.append(c_k)
    return coefficients


def _clenshaw(coefficients, x):
    """sum_k c_k T_k(x) by Clenshaw's recurrence (mom-assembly.md Sec. 5.5 step 7):
    b_m = b_{m+1} = 0, b_k = 2x b_{k+1} - b_{k+2} + c_k for k = m - 1 ... 1,
    p = x b_1 - b_2 + c_0, m = len(coefficients). x a float and coefficients the c_k of one piece,
    or x a NumPy float array and coefficients an array of shape (m, len(x)), column e the c_k of
    element e (then the same recurrence elementwise; D95). Serves `KernelTable.regular`,
    `value`, `regular_array`, `value_array` and those of `pymom.ports.VoltageKernelTable`
    (through `_evaluate`, `_evaluate_array`), and the `repeated_integrals` of both (through
    `_first_piece_series`, `_repeated_array_of`)."""
    b_1 = 0j
    b_2 = 0j
    for k in range(len(coefficients) - 1, 0, -1):
        b_1, b_2 = 2.0 * x * b_1 - b_2 + coefficients[k], b_1
    return x * b_1 - b_2 + coefficients[0]


def _evaluate(pieces, starts, rho):
    """The interpolant h at the checked rho: the piece is the last with rho_a <= rho (bisect on
    `starts`; rho_max falls in the last piece), x = (2 rho - rho_a - rho_b)/(rho_b - rho_a),
    Clenshaw on its coefficients (mom-assembly.md Sec. 5.5 step 7). Serves `KernelTable.regular`,
    `value` and `pymom.ports.VoltageKernelTable.regular`, `value` (through `_regular_of`,
    `_value_of`): the look-ups of `kernel_table` and `pymom.ports.voltage_kernel_table`."""
    i = max(bisect.bisect_right(starts, rho) - 1, 0)
    rho_a, rho_b, coefficients = pieces[i][:3]
    x = (2.0 * rho - rho_a - rho_b) / (rho_b - rho_a)
    return _clenshaw(coefficients, x)


def _look_up_columns(pieces):
    """The pieces as arrays for `_evaluate_array`: (starts, ends, coefficients), starts and ends
    float arrays with the rho_a and rho_b of the pieces, coefficients a complex array of shape
    (m, number of pieces), m the largest number of kept coefficients of a piece; column i holds
    the c_0, c_1, ... of piece i, then zeros: the coefficients of degree above the chop of that
    piece. Serves `KernelTable.regular_array`, `value_array` and those of
    `pymom.ports.VoltageKernelTable` (through their `_columns`)."""
    starts = np.array([piece[0] for piece in pieces], dtype=float)
    ends = np.array([piece[1] for piece in pieces], dtype=float)
    coefficients = np.zeros((max(len(piece[2]) for piece in pieces), len(pieces)), dtype=complex)
    for i, piece in enumerate(pieces):
        coefficients[:len(piece[2]), i] = piece[2]
    return starts, ends, coefficients


def _piece_index(starts, rho):
    """Per element of an array rho the index of the piece that contains it, the last one with rho_a
    <= rho (mom-assembly.md Sec. 5.5 step 7). starts: the rho_a of the pieces. Serves the array
    look-ups of `kernel_table` and `pymom.ports.voltage_kernel_table` (through `_evaluate_array`)
    and `pymom.mom.z_matrix` (through `_value_parts_of`)."""
    return np.maximum(np.searchsorted(starts, rho, side="right") - 1, 0)


def _evaluate_array(columns, rho):
    """`_evaluate` at the checked array rho: columns = (starts, ends, coefficients) of
    `_look_up_columns`; the piece of each element (the last with rho_a <= rho), x with the rho_a,
    rho_b of that piece, then one pass of Clenshaw's recurrence over all elements, each with the
    coefficients of its own piece (D95: the same recurrence, sequential in k; not bit for bit the
    scalar form). An element whose piece has fewer than m coefficients runs its first steps on
    zeros, b_k = 0 there. Serves `KernelTable.regular_array`, `value_array` and those of
    `pymom.ports.VoltageKernelTable` (through `_regular_array_of`, `_value_array_of`): the
    look-ups of `kernel_table` and `pymom.ports.voltage_kernel_table`."""
    starts, ends, coefficients = columns
    index = _piece_index(starts, rho)
    rho_a, rho_b = starts[index], ends[index]
    x = (2.0 * rho - rho_a - rho_b) / (rho_b - rho_a)
    return _clenshaw(coefficients[:, index], x)


def _divide(num, den):
    """num / den for a complex array num and a float array den, real and imaginary part divided
    separately (the real divisions of the scalar forms; a complex division of NumPy would scale
    by a reciprocal). Serves `KernelTable.regular_array`, `value_array`, `repeated_integrals`
    and those of `pymom.ports.VoltageKernelTable` (through `_regular_array_of`,
    `_repeated_array_of`): the look-ups of `kernel_table` and
    `pymom.ports.voltage_kernel_table`."""
    out = np.empty(num.shape, dtype=complex)
    out.real = num.real / den
    out.imag = num.imag / den
    return out


def _regular_of(pieces, starts, c_s, same_level, f_zero, rho):
    """The tabulated regular part at a checked rho (mom-assembly.md Sec. 5.5 step 7; D95), the
    look-up shared by both table classes: for one level (z_m = z_n; z_level = z_p for a port
    table) `f_zero` at rho = 0 and F = (p - c)/rho for rho > 0, c = c_s/(2 pi), p the interpolant
    in the piece that contains rho (`_evaluate`); for two levels (a port level outside the span)
    p. Serves `KernelTable.regular`, `value` and `pymom.ports.VoltageKernelTable.regular`,
    `value` (the tables of `kernel_table` and `pymom.ports.voltage_kernel_table`)."""
    if same_level and rho == 0.0:
        return f_zero
    p = _evaluate(pieces, starts, rho)
    if not same_level:
        return p
    return (p - c_s / (2.0 * math.pi)) / rho


def _value_of(pieces, starts, c_s, same_level, rho):
    """The kernel at a checked rho, rho > 0 for one level: c_s/(2 pi rho) + `_regular_of` for one
    level, the interpolant p for two levels (mom-assembly.md Sec. 5.5 step 7), the look-up shared
    by both table classes. Serves `KernelTable.value` and `pymom.ports.VoltageKernelTable.value`
    (the tables of `kernel_table` and `pymom.ports.voltage_kernel_table`)."""
    if not same_level:
        return _evaluate(pieces, starts, rho)
    return c_s / (2.0 * math.pi * rho) + _regular_of(pieces, starts, c_s, True, None, rho)


def _regular_array_of(columns, c_s, same_level, f_zero, rho):
    """`_regular_of` at a checked array rho, elementwise (D95 as amended): columns of
    `_look_up_columns`; the interpolant by `_evaluate_array`, for one level
    (p - c_s/(2 pi))/rho by `_divide` at the elements rho > 0 and `f_zero` at an element
    rho = 0. Serves `KernelTable.regular_array`, `value_array` and those of
    `pymom.ports.VoltageKernelTable` (the tables of `kernel_table` and
    `pymom.ports.voltage_kernel_table`)."""
    if not same_level:
        return _evaluate_array(columns, rho)
    out = np.empty(rho.shape, dtype=complex)
    positive = rho > 0.0
    p = _evaluate_array(columns, rho[positive])
    out[positive] = _divide(p - c_s / (2.0 * math.pi), rho[positive])
    if not positive.all():
        out[~positive] = f_zero
    return out


def _value_array_of(columns, c_s, same_level, rho):
    """`_value_of` at a checked array rho with no element 0 for one level, elementwise
    (columns of `_look_up_columns`): for one level C_s/(2 pi rho) part by part (the real
    divisions of `_value_of`; a complex division of NumPy would scale by a reciprocal and
    differ by an ulp of K_s) + `_regular_array_of`; for two levels the interpolant. Serves `KernelTable.value_array` and
    `pymom.ports.VoltageKernelTable.value_array` (the tables of `kernel_table` and
    `pymom.ports.voltage_kernel_table`)."""
    if not same_level:
        return _evaluate_array(columns, rho)
    c_s_complex = complex(c_s)
    den = 2.0 * math.pi * rho
    k_s = np.empty(rho.shape, dtype=complex)
    k_s.real = c_s_complex.real / den
    k_s.imag = c_s_complex.imag / den
    return k_s + _regular_array_of(columns, c_s, True, None, rho)


def _clenshaw_part(rows, count, x):
    """The real or the imaginary part of sum_k c_k T_k(x), k < count, by the recurrence of
    `_clenshaw`, on a float array x of any shape: rows(k) gives that part of c_k, one number or an
    array of the shape of x. Every operation is elementwise and in the order of `_clenshaw` for an
    array, so an element depends neither on the others nor on the shape. Serves
    `pymom.mom.z_matrix` (through `_value_parts_of`)."""
    two_x = 2.0 * x
    b_1, b_2, product = np.zeros(x.shape), np.zeros(x.shape), np.empty(x.shape)
    for k in range(count - 1, 0, -1):
        # b_k = 2x b_{k+1} - b_{k+2} + c_k, written over b_{k+2}
        np.multiply(two_x, b_1, out=product)
        np.subtract(product, b_2, out=b_2)
        b_2 += rows(k)
        b_1, b_2 = b_2, b_1
    return x * b_1 - b_2 + rows(0)


def _value_parts_of(columns, same_level, rho, piece):
    """The kernel at a checked float array rho of any shape (no element 0 for one level) as two
    float arrays (real part, imaginary part): h/rho for one level, h for two levels, h the
    interpolant (mom-assembly.md Sec. 5.5 step 7, Sec. 5.6 step 5; D150). columns of
    `_look_up_columns`. piece: the index of the piece that holds every rho, or None: then the piece
    of each element is looked up as in `_evaluate_array`. x and the recurrence are those of
    `_evaluate_array`, on each part by itself (`_clenshaw_part`); the two ways give the same digits
    for the same rho (the zeros that fill up a shorter piece leave b_k = 0). Serves
    `pymom.mom.z_matrix` (through `KernelTable._value_parts`)."""
    starts, ends, coefficients = columns
    count = len(coefficients)
    if piece is None:
        index = _piece_index(starts, rho)
    else:
        index = piece
        # the coefficients kept for this piece, without the zeros that fill up its column
        count = int(np.max(np.flatnonzero(coefficients[:, piece]), initial=0)) + 1
    rho_a, rho_b = starts[index], ends[index]
    x = (2.0 * rho - rho_a - rho_b) / (rho_b - rho_a)
    parts = []
    for part in (coefficients.real, coefficients.imag):
        h = _clenshaw_part(lambda k, part=part: part[k][index], count, x)
        parts.append(h / rho if same_level else h)
    return tuple(parts)


def _times_rho(coefficients, rho_a, rho_b):
    """The Chebyshev coefficients on [rho_a, rho_b] of rho times the series `coefficients`: rho =
    (rho_a + rho_b)/2 + x (rho_b - rho_a)/2 and x T_k = (T_{k+1} + T_{|k-1|})/2 (mom-assembly.md
    Sec. 5.5 step 9, z_m != z_n). Returns a list one longer. Serves
    `KernelTable.repeated_integrals` and `pymom.ports.VoltageKernelTable.repeated_integrals`
    (through `_repeated_columns`)."""
    middle, half = (rho_a + rho_b) / 2.0, (rho_b - rho_a) / 2.0
    product = [0j] * (len(coefficients) + 1)
    for k, c_k in enumerate(coefficients):
        product[k] += middle * c_k
        product[k + 1] += half * c_k / 2.0
        product[abs(k - 1)] += half * c_k / 2.0
    return product


def _integral_series(coefficients, rho_a, rho_b, start):
    """The Chebyshev coefficients on [rho_a, rho_b] of start + the integral from rho_a to rho of
    the series `coefficients`, term by term: C_k = (rho_b - rho_a)/2 (c_{k-1} - c_{k+1})/(2k),
    k >= 1, with 2 c_0 in place of c_0 for k = 1, and C_0 so that the value at rho_a (x = -1,
    T_k(-1) = (-1)^k) is `start` (mom-assembly.md Sec. 5.5 step 9; border-rule.md (1); a standard
    formula, checked by the test). Returns a list one longer. Serves
    `KernelTable.repeated_integrals` and `pymom.ports.VoltageKernelTable.repeated_integrals`
    (through `_repeated_columns`)."""
    half = (rho_b - rho_a) / 2.0
    c = [2.0 * coefficients[0], *coefficients[1:], 0j, 0j]
    series = [0j]
    for k in range(1, len(coefficients) + 1):
        series.append(half * (c[k - 1] - c[k + 1]) / (2.0 * k))
    at_start = 0j
    for k in range(1, len(series)):
        at_start += series[k] if k % 2 == 0 else -series[k]
    series[0] = start - at_start
    return series


def _first_piece_series(h, rho_1):
    """The Chebyshev coefficients on the first piece [0, rho_1] of Hat H_n(rho) =
    int_0^1 h(rho w) (1 - w)^{n-1}/(n-1)! dw, n = 2 ... 5, h the series of rho K there
    (mom-assembly.md Sec. 5.5 step 9; border-rule.md (1)): formed directly from this definition,
    not as H_n/rho^n, which loses its digits at rho << rho_1. Hat H_n is a polynomial of the
    degree g of h; it is interpolated at the Lobatto points of degree g + 1 (`_lobatto`,
    `_coefficients`), each sample by Gauss-Legendre with g // 2 + 3 points, exact for the degree
    g + n - 1 <= g + 4 in w. Returns a complex array (4, g + 2), row n - 2. Serves
    `KernelTable.repeated_integrals` and `pymom.ports.VoltageKernelTable.repeated_integrals`
    (through `_repeated_columns`)."""
    degree = len(h) - 1
    x, weights = np.polynomial.legendre.leggauss(degree // 2 + 3)
    w = (x + 1.0) / 2.0
    weights = weights / 2.0
    values = [_clenshaw(h, 2.0 * rho * w / rho_1 - 1.0)
              for rho in _lobatto(0.0, rho_1, degree + 1)]
    rows = []
    for n in range(2, 6):
        factor = weights * (1.0 - w) ** (n - 1) / math.factorial(n - 1)
        rows.append(_coefficients([sum((factor * value).tolist(), 0j) for value in values]))
    return np.array(rows, dtype=complex)


def _repeated_columns(pieces, same_level):
    """The series of the repeated integrals of rho K of one table (mom-assembly.md Sec. 5.5
    step 9; D136): (starts, ends, coefficients, first). starts, ends as `_look_up_columns`;
    coefficients a complex array of shape (5, m, number of pieces): [n - 1, :, i] the Chebyshev
    coefficients on piece i of H_n(rho) = int_0^rho h(s) (rho - s)^{n-1}/(n-1)! ds, n = 1 ... 5,
    filled with zeros, h = rho K the series of the piece for one level and rho times it for two
    levels (`_times_rho`); H_n is the integral of H_{n-1} (H_0 = h) with the value at the end of
    the piece before as its constant (0 at rho = 0; `_integral_series`). first: the series of
    Hat H_2 ... Hat H_5 on the first piece (`_first_piece_series`). Serves
    `KernelTable.repeated_integrals` and `pymom.ports.VoltageKernelTable.repeated_integrals`
    (through their `_repeated`)."""
    starts = np.array([piece[0] for piece in pieces], dtype=float)
    ends = np.array([piece[1] for piece in pieces], dtype=float)
    first = None
    end_values = [0j] * 5
    series = []
    for rho_a, rho_b, coefficients, *_ in pieces:
        h = list(coefficients) if same_level else _times_rho(coefficients, rho_a, rho_b)
        if first is None:
            first = _first_piece_series(h, rho_b)
        of_piece = []
        for n in range(5):
            h = _integral_series(h, rho_a, rho_b, end_values[n])
            end_values[n] = sum(h, 0j)
            of_piece.append(h)
        series.append(of_piece)
    length = max(len(of_piece[4]) for of_piece in series)
    columns = np.zeros((5, length, len(pieces)), dtype=complex)
    for i, of_piece in enumerate(series):
        for n in range(5):
            columns[n, :len(of_piece[n]), i] = of_piece[n]
    return starts, ends, columns, first


def _repeated_array_of(columns, rho):
    """Hat H_n(rho) = H_n(rho)/rho^n, n = 2 ... 5, at a checked array rho >= 0, columns of
    `_repeated_columns` (mom-assembly.md Sec. 5.5 step 9): the piece of each element (the last
    with rho_a <= rho), in the first piece the series of Hat H_n itself, in the others that of
    H_n divided by rho^n, each by one pass of Clenshaw's recurrence per n (`_clenshaw`; D53).
    Returns a complex array (4, len(rho)), row n - 2. Serves `KernelTable.repeated_integrals`
    and `pymom.ports.VoltageKernelTable.repeated_integrals`."""
    starts, ends, coefficients, first = columns
    piece = np.maximum(np.searchsorted(starts, rho, side="right") - 1, 0)
    x = (2.0 * rho - starts[piece] - ends[piece]) / (ends[piece] - starts[piece])
    in_first = piece == 0
    beyond = ~in_first
    result = np.empty((4, len(rho)), dtype=complex)
    for n in range(2, 6):
        result[n - 2, in_first] = _clenshaw(first[n - 2], x[in_first])
        h_n = _clenshaw(coefficients[n - 1][:, piece[beyond]], x[beyond])
        result[n - 2, beyond] = _divide(h_n, rho[beyond] ** n)
    return result


def _sampled_rhos(pieces, n_max):
    """The distinct rho a table sampled, sorted, recomputed from its pieces: the Lobatto points
    of each accepted piece at its degree n (the lower degrees are nested in it) and of each
    halved piece at n_max (mom-assembly.md Sec. 5.5 steps 5, 6). The halved pieces are
    rebuilt from the accepted ones in their order (ascending, each start piece depth first): two
    neighbours of the same depth d > 0 are the halves of one piece of depth d - 1. Serves
    `KernelTable.rhos`, `nodes` and `pymom.ports.VoltageKernelTable.rhos`, `nodes` (the tables
    of `kernel_table` and `pymom.ports.voltage_kernel_table`)."""
    rhos = set()
    open_pieces = []
    for rho_a, rho_b, _, n, depth, _, _ in pieces:
        rhos.update(_lobatto(rho_a, rho_b, n))
        open_pieces.append((rho_a, rho_b, depth))
        while (len(open_pieces) >= 2 and open_pieces[-1][2] > 0
               and open_pieces[-1][2] == open_pieces[-2][2]):
            _, right_b, depth_r = open_pieces.pop()
            left_a, _, _ = open_pieces.pop()
            rhos.update(_lobatto(left_a, right_b, n_max))
            open_pieces.append((left_a, right_b, depth_r - 1))
    return tuple(sorted(rhos))


def _scale(stack, z_m, z_n):
    """The scale s of the start pieces (mom-assembly.md Sec. 5.5 step 4; D131 (ii)):
    min(d(z_m), d(z_n)), for z_m != z_n also |z_m - z_n|, d of a level by D97 (the distance to
    the nearest interface or end plane other than one at z; math.inf if none), by the same
    expression as `pymom.mom._level_distance` (a copy: `tables` cannot import `mom`). Every
    distance is the stretched one of `greens._distance` (Sec. 5.4 "Distances across uniaxial
    layers"; D182). math.inf when no distance is finite. Serves `kernel_table` and
    `pymom.ports.voltage_kernel_table`
    (mom-assembly.md Sec. 5.5 "Port tables"; D134): for the same-level port table
    (z_m = z_n = z_p, the scale of its K^Phi table) and for the other-level port table with
    (z_m, z_n) = (z_e, z_level), z_e the end of the span nearest z_level, so that s =
    min(d(z_e), d(z_level), zeta), zeta = |z_level - z_e| (Q362 (a))."""
    def level_distance(z):
        d = math.inf
        for h in stack.heights:
            if math.isfinite(h) and h != z:
                d = min(d, greens._distance(stack, h, z))
        return d

    s = min(level_distance(z_m), level_distance(z_n))
    if z_m != z_n:
        s = min(s, greens._distance(stack, z_m, z_n))
    return s


def _wavelength(stack, omega):
    """The shortest guided wavelength lambda_s = 2 pi / (k_0 n) with the index n of
    `greens._index` over all layers of the stack, k_0 = omega sqrt(mu_0 eps_0) (mom-assembly.md
    Sec. 5.5 step 4; D131 (ii), D182); math.inf if n is <= 0. Serves `kernel_table` and
    `pymom.ports.voltage_kernel_table`."""
    index = greens._index(stack)
    if index <= 0.0:
        return math.inf
    k_0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    return 2.0 * math.pi / (k_0 * index)


def _start_pieces(rho_max, scale, wavelength, c_lambda):
    """The start pieces (mom-assembly.md Sec. 5.5 step 4; D131 (ii), (vi)): spans with ends 0,
    then s, 2s, 4s, ... while < rho_max (each end twice the previous), then rho_max; one span
    [0, rho_max] if s >= rho_max or s = inf. Each span [a, b] cut into
    m = max(1, ceil((b - a)/(c_lambda lambda_s))) equal parts (m = 1 for lambda_s = inf), inner
    ends a + (b - a) i/m, outer ends a and b exactly. Returns a list of (a, b), ascending.
    Raises ValueError, before any piece is listed, if their number exceeds MAX_START_PIECES or s is
    not > 0 (the doubling would never end).
    Serves `kernel_table` and `pymom.ports.voltage_kernel_table`."""
    if not scale > 0.0:
        raise ValueError(f"the scale of the start pieces must be > 0, got {scale!r}")
    if scale >= rho_max:
        ends = [0.0, rho_max]
    else:
        ends = [0.0]
        end = scale
        while end < rho_max:
            ends.append(end)
            end = 2.0 * end
        ends.append(rho_max)
    length = c_lambda * wavelength
    counts = []
    total = 0
    for a, b in zip(ends[:-1], ends[1:]):
        ratio = (b - a) / length if length > 0.0 else math.inf
        if not ratio <= MAX_START_PIECES:
            total = math.inf
            break
        m = max(1, math.ceil(ratio))
        counts.append(m)
        total += m
        if total > MAX_START_PIECES:
            break
    if total > MAX_START_PIECES:
        raise ValueError(
            f"more than MAX_START_PIECES = {MAX_START_PIECES!r} start pieces: rho_max = "
            f"{rho_max!r}, lambda_s = {wavelength!r}, c_lambda = {c_lambda!r} (each piece no "
            "longer than c_lambda lambda_s; D131 (vi))")
    spans = []
    for (a, b), m in zip(zip(ends[:-1], ends[1:]), counts):
        cuts = [a] + [a + (b - a) * i / m for i in range(1, m)] + [b]
        spans += list(zip(cuts[:-1], cuts[1:]))
    return spans


def _check_settings(tau_tab, c_n, n_start, n_max, max_split, c_lambda):
    """The six table settings checked, in this order, before any driver call (WP-08g Sec. 4.2;
    D131 (vi)): tau_tab a finite real number > 0; c_n finite >= 0; n_start an integer >= 2;
    n_max an integer n_start * 2**k (k >= 0), <= N_MAX_LIMIT; max_split an integer 0 ...
    MAX_SPLIT_LIMIT; c_lambda finite > 0. Returns the checked values (floats and ints) in that
    order; raises ValueError naming the setting. Serves `kernel_table` (through
    `_kernel_table`) and `pymom.ports.voltage_kernel_table` (the keywords of the other level,
    the k_table's fields for the same level; D134)."""
    tau_tab = _checks.positive("tau_tab", tau_tab)
    c_n = _checks.non_negative("c_n", c_n)
    n_start = _checks.integer("n_start", n_start, 2)
    n_max = _checks.integer("n_max", n_max, n_start)
    ratio = n_max // n_start
    if n_max % n_start != 0 or ratio & (ratio - 1) != 0:
        raise ValueError(f"n_max must be n_start * 2**k (k >= 0), got n_max = {n_max!r}, "
                         f"n_start = {n_start!r}")
    if n_max > N_MAX_LIMIT:
        raise ValueError(f"n_max must be <= N_MAX_LIMIT = {N_MAX_LIMIT!r}, got {n_max!r}")
    max_split = _checks.integer("max_split", max_split, 0)
    if max_split > MAX_SPLIT_LIMIT:
        raise ValueError(f"max_split must be <= MAX_SPLIT_LIMIT = {MAX_SPLIT_LIMIT!r}, "
                         f"got {max_split!r}")
    c_lambda = _checks.positive("c_lambda", c_lambda)
    return tau_tab, c_n, n_start, n_max, max_split, c_lambda


def _non_default_settings(tau_tab, c_n, n_start, n_max, max_split, c_lambda):
    """The record of the six table settings in `settings` (D50): a dict of those that differ
    from their defaults TAU_TAB, C_N, N_START, N_MAX, MAX_SPLIT, C_LAMBDA, in this order.
    Serves `kernel_table` (through `_kernel_table`) and `pymom.ports.voltage_kernel_table` (the
    other level)."""
    settings = {}
    if tau_tab != TAU_TAB:
        settings["tau_tab"] = tau_tab
    if c_n != C_N:
        settings["c_n"] = c_n
    if n_start != N_START:
        settings["n_start"] = n_start
    if n_max != N_MAX:
        settings["n_max"] = n_max
    if max_split != MAX_SPLIT:
        settings["max_split"] = max_split
    if c_lambda != C_LAMBDA:
        settings["c_lambda"] = c_lambda
    return settings


@dataclass(frozen=True)
class _Pieces:
    """The accepted pieces and the report numbers of one run of `_chebyshev`. Serves
    `kernel_table` and `pymom.ports.voltage_kernel_table`."""

    pieces: tuple
    starts: tuple
    max_node_error: float
    floor_pieces: int
    max_floor_ratio: float
    max_split_reached: int
    depth_limit_pieces: int
    accuracy: float


class _NodeValues:
    """The driver values of one table, each distance once, by the way `engine` asks for
    (mom-assembly.md Sec. 5.5 "Two ways to make the node values"; D172). Serves `kernel_table` and
    `pymom.ports.voltage_kernel_table`.

    what   : the words a reason begins with: the table, its kind and its heights
    stack  : of the table
    single : rho -> the result of the Python driver (`sommerfeld.S0Result`)
    many   : a list of rho -> a list of the C++, `_native.NodeValue` or the name of its failure
    cache  : rho -> result, the distances of the table
    in_cpp : True if the C++ is asked first. Python then makes only the values at which it gives up
    """

    def __init__(self, what, engine, stack, single, many):
        """ValueError with the reason if `engine` is "native" and the C++ cannot be used. "python"
        does not touch the C++."""
        self.what, self.single, self.many = what, single, many
        self.cache = {}
        self.in_cpp = False
        self.reason = ""  # why "auto" does not use the C++
        self.given_up = []  # (rho, name of the failure) of the values that Python made
        if engine == "python":
            return
        from pymom import _native  # here, as `_native` imports this module

        why = _native.why_no_values(stack)
        self.in_cpp = why is None
        if why is not None:
            self.reason = f"{what}: {why}"
            if engine == "native":
                raise ValueError(self.reason)

    def ask(self, rhos):
        """The C++ makes the values at the distances `rhos` that are not known, in one call; nothing
        if Python makes them. Where it gives up, Python makes the value at once or raises its
        error."""
        if not self.in_cpp:
            return
        new = [rho for rho in dict.fromkeys(rhos) if rho not in self.cache]
        for rho, found in zip(new, self.many(new), strict=True):
            if isinstance(found, str):
                self.given_up.append((rho, found))
                found = self.single(rho)
            self.cache[rho] = found

    def __call__(self, rho):
        """The driver result at rho, evaluated once per float."""
        res = self.cache.get(rho)
        if res is None:
            res = self.cache[rho] = self.single(rho)
        return res

    def way(self):
        """(engine, engine_reason) of the finished table: "native" if the C++ made every value."""
        if not self.in_cpp:
            return "python", self.reason
        if self.given_up:
            rho, name = self.given_up[0]
            return "python", (f"{self.what}: the C++ gave up at {len(self.given_up)} of "
                              f"{len(self.cache)} distances, first at rho = {rho!r} m ({name})")
        return "native", ""


def _chebyshev(direct, cache, spans, same_level, c_s, tau_tab, c_n, n_start, n_max, max_split,
               ask=None):
    """The pieces of mom-assembly.md Sec. 5.5 steps 5, 6 with the report of step 8 (AD-145a;
    D52, D93, D131, D132), for checked settings and the start pieces `spans` (ascending).

    Serves `kernel_table` and `pymom.ports.voltage_kernel_table` (the port table with |P^Phi|
    in place of |K|: for z_level = z_p, F = F_P and c_s the C_s of K^Phi at z_p; for a level
    outside the span F = P^Phi and c_s = 0; mom-assembly.md Sec. 5.5 "Port tables", D134).
    direct(rho) returns the driver result (value F, error E, scale N; for z_m = z_n the regular part
    with its C_s) at rho > 0, evaluated once per float and kept in `cache` (rho -> result); ask:
    None, or a function that is given all nodes of a degree before their samples are formed
    (`_NodeValues.ask`). For z_m = z_n the result at rho = 0 is in `cache` already (F(0), C_s = c_s)
    and the sample there is h = c = c_s/(2 pi) exactly, no call. h = c + rho F for z_m = z_n, h = F
    for z_m != z_n. Pointwise tolerance of a sample at rho > 0, |K| = |K_s + F| (K_s = c_s/(2 pi
    rho), 0 for z_m != z_n): t = max(tau_tab |K|, c_n N) + 2 E and the tau-only t' = tau_tab |K| + 2
    E, both times rho for z_m = z_n; t = t' = tau_tab |c| at rho = 0 (z_m = z_n). A floor sample:
    c_n N > tau_tab |K|, its ratio c_n N/|K| (inf at |K| = 0). Per piece [a, b] at depth d: degree n
    from n_start, coefficients by `_coefficients`, est the largest |c_k| of the last ESTIMATE_TAIL,
    tol the smallest t of the nodes; accepted when est <= tol; else n doubles up to n_max (the
    samples of n reused), then the piece is halved at a + (b - a) 0.5 below max_split (both halves
    from n_start, the left first) and accepted at max_split (counted, D24). Chop of an accepted
    piece: m coefficients kept, m from n + 1 down while m > 1 and est + sum_{i=m-1..n} |c_i| (summed
    from i = n down) <= CHOP_FACTOR min t'. Each piece is stored as (rho_a, rho_b, (c_0, ...,
    c_{m-1}), n, depth, est + the dropped sum, tol). Returns a `_Pieces`: the pieces in ascending
    rho_a, their starts, the largest E at the nodes of the accepted pieces (rho = 0 included for z_m
    = z_n), the floor and depth counts, max_floor_ratio = the largest floor ratio of a floor piece /
    tau_tab, and accuracy = max(tau_tab, the largest floor ratio of a floor piece) (D132), math.inf
    with a piece at the limit (D93).
    """
    c = c_s / (2.0 * math.pi) if same_level else 0.0
    zero_tol = tau_tab * abs(c)

    def sample(rho):
        """(h, t, t', floor ratio or None) at a node."""
        if same_level and rho == 0.0:
            return c, zero_tol, zero_tol, None
        res = direct(rho)
        if same_level:
            k_abs = abs(c_s / (2.0 * math.pi * rho) + res.value)
            h = c + rho * res.value
        else:
            k_abs = abs(res.value)
            h = res.value
        relative = tau_tab * k_abs
        floor = c_n * res.scale
        t = max(relative, floor) + 2.0 * res.error
        t_prime = relative + 2.0 * res.error
        if same_level:
            t = rho * t
            t_prime = rho * t_prime
        ratio = None
        if floor > relative:
            ratio = floor / k_abs if k_abs > 0.0 else math.inf
        return h, t, t_prime, ratio

    pieces = []
    node_rhos = set()
    floor_pieces = 0
    depth_limit_pieces = 0
    max_floor_rel = 0.0
    max_split_reached = 0
    for span_a, span_b in spans:
        pending = [(span_a, span_b, 0)]
        while pending:
            rho_a, rho_b, depth = pending.pop()
            n = n_start
            while True:
                nodes = _lobatto(rho_a, rho_b, n)
                if ask is not None:
                    ask(nodes)
                samples = [sample(rho) for rho in nodes]
                coefficients = _coefficients([s[0] for s in samples])
                est = max(abs(c_k) for c_k in coefficients[-ESTIMATE_TAIL:])
                tol = min(s[1] for s in samples)
                passes = est <= tol
                if passes or n >= n_max:
                    break
                n = 2 * n
            if not passes and depth < max_split:
                rho_mid = rho_a + (rho_b - rho_a) * 0.5
                pending.append((rho_mid, rho_b, depth + 1))
                pending.append((rho_a, rho_mid, depth + 1))
                continue
            budget = CHOP_FACTOR * min(s[2] for s in samples)
            m = n + 1
            dropped = 0.0
            while m > 1:
                longer = dropped + abs(coefficients[m - 1])
                if not est + longer <= budget:
                    break
                dropped = longer
                m -= 1
            pieces.append((rho_a, rho_b, tuple(coefficients[:m]), n, depth, est + dropped,
                           tol))
            node_rhos.update(nodes)
            max_split_reached = max(max_split_reached, depth)
            if not passes:
                depth_limit_pieces += 1
            else:
                ratios = [s[3] for s in samples if s[3] is not None]
                if ratios:
                    floor_pieces += 1
                    max_floor_rel = max(max_floor_rel, max(ratios))
    if same_level:
        node_rhos.add(0.0)
    max_node_error = max(cache[rho].error for rho in node_rhos)
    if depth_limit_pieces > 0:
        accuracy = math.inf
    else:
        accuracy = max(tau_tab, max_floor_rel)
    return _Pieces(
        pieces=tuple(pieces), starts=tuple(p[0] for p in pieces), max_node_error=max_node_error,
        floor_pieces=floor_pieces, max_floor_ratio=max_floor_rel / tau_tab,
        max_split_reached=max_split_reached, depth_limit_pieces=depth_limit_pieces,
        accuracy=accuracy)


# ==================================================================== the K table (AD-145a)


@dataclass(frozen=True)
class KernelTable:
    """A kernel table in the lateral distance for one pair of levels (result of
    `kernel_table`).

    Implements: AD-145a
    Decision: D38, D52, D56, D93, D131, D132

    kind      : "g_a_xx" or "k_phi"
    z_m, z_n  : the two levels, m (the table was built for (z = z_m | z' = z_n))
    rho_max   : upper end of the range, m
    same_level: z_m == z_n (the pieces hold h = rho K, `regular` returns F, `value` adds K_s)
    c_s       : the C_s the regular part used (WP-06a; complex) for z_m = z_n, 0.0 otherwise
    pieces    : the accepted pieces in ascending rho_a, each (rho_a, rho_b, coefficients, n,
                depth, estimate, tolerance): the chopped Chebyshev coefficients c_0 ... c_{m-1}
                (a tuple of complex) of h on [rho_a, rho_b] (h = C_s/(2 pi) + rho F for
                z_m = z_n, h = K otherwise), the degree n it was accepted at, its depth (the
                halvings of its start piece), the error estimate est + the moduli dropped by the
                chop, and the tolerance min_j t_j of its nodes (mom-assembly.md Sec. 5.5 step 6)
    starts    : the rho_a of `pieces` in the same order, built once with the table for the
                piece lookup of `regular` and `value`
    f_zero    : F(0), the driver value at rho = 0 (complex), for z_m = z_n; None otherwise
    tau_tab, c_n, n_start, n_max, max_split, c_lambda : the settings the table was built with
    scale     : s of the start pieces (D97; math.inf if no distance is finite)
    wavelength: lambda_s, the shortest guided wavelength of the stack (math.inf if undefined)
    Report (mom-assembly.md Sec. 5.5 step 8; WP-08g Sec. 4.1 step 10):
    max_node_error    : the largest E the driver returned at a node of an accepted piece (its
                        Lobatto points at its n) and, for z_m = z_n, at rho = 0
    driver_calls      : the number of driver calls (each rho evaluated once; rho = 0 included)
    floor_pieces      : pieces accepted by the estimate with a floor sample among their nodes
                        (c_N N > tau_tab |K|); a piece accepted at the limit is not counted
    max_floor_ratio   : the largest c_N N/(tau_tab |K|) of a floor sample of a floor piece; 0
                        if none
    max_split_reached : the largest depth of an accepted piece
    depth_limit_pieces: pieces accepted at n_max and max_split without passing (D24)
    accuracy          : max(tau_tab, the largest c_N N/|K| of a floor sample of a floor piece)
                        (D132); math.inf if depth_limit_pieces > 0 (D93)
    settings          : the keywords given with a non-default value (D50); the driver
                        keywords compared with the defaults of the called kernel function
    engine            : the way the driver values were made: "native" (the C++), or "python" if one
                        or more are of the Python driver
    engine_reason     : why, if `engine` is "python" without having been asked for: why the C++
                        could not be used, or the number of distances at which it gave up, the first
                        one and the name of its failure; else ""

    The same-level port table of `pymom.ports.voltage_kernel_table` takes its settings
    (tau_tab, c_n, n_start, n_max, max_split, c_lambda and the driver keywords in `settings`)
    and its C_s from a K^Phi table (D134); it reads no value, piece or accuracy of it.
    """

    kind: str
    z_m: float
    z_n: float
    rho_max: float
    same_level: bool
    c_s: complex
    pieces: tuple
    starts: tuple
    f_zero: object
    tau_tab: float
    c_n: float
    n_start: int
    n_max: int
    max_split: int
    c_lambda: float
    scale: float
    wavelength: float
    max_node_error: float
    driver_calls: int
    floor_pieces: int
    max_floor_ratio: float
    max_split_reached: int
    depth_limit_pieces: int
    accuracy: float
    settings: dict = field(default_factory=dict)
    engine: str = "python"
    engine_reason: str = ""

    @functools.cached_property
    def rhos(self):
        """The distinct rho the table sampled, a sorted tuple (each one driver call): the
        Lobatto points of every accepted piece at its n and of every halved piece at n_max
        (mom-assembly.md Sec. 5.5 steps 5, 6), recomputed from `pieces` once per table.

        Implements: AD-145a
        """
        return _sampled_rhos(self.pieces, self.n_max)

    @property
    def nodes(self):
        """The number of distinct rho sampled (= `driver_calls`), len(`rhos`).

        Implements: AD-145a
        """
        return len(self.rhos)

    def regular(self, rho):
        """The tabulated regular part at rho: z_m = z_n F(rho) = (h(rho) - C_s/(2 pi))/rho for
        rho > 0 and F(0) = `f_zero` at rho = 0; z_m != z_n the kernel K(rho) = h(rho).

        Implements: AD-145a

        h(rho) = sum_k c_k T_k(x) by Clenshaw's recurrence in the piece that contains rho (the
        last with rho_a <= rho), x = (2 rho - rho_a - rho_b)/(rho_b - rho_a) (AD-145a;
        mom-assembly.md Sec. 5.5 step 7; the shared look-up `_regular_of`).

        rho : lateral distance, m, 0 <= rho <= rho_max
        Returns a complex, 1/m.

        Raises ValueError if rho is not a finite real number >= 0 (nan included) or
        rho > rho_max.
        """
        rho = _check_rho(rho, self.rho_max)
        return _regular_of(self.pieces, self.starts, self.c_s, self.same_level, self.f_zero, rho)

    def value(self, rho):
        """The kernel at rho: K = C_s/(2 pi rho) + `regular`(rho) (z_m = z_n) or h(rho)
        (z_m != z_n).

        Implements: AD-145a

        mom-assembly.md Sec. 5.5 step 7 (the shared look-up `_value_of`). rho > 0 when
        z_m = z_n (K_s diverges at 0), rho >= 0 otherwise; rho <= rho_max.
        Returns a complex, 1/m.

        Raises ValueError for the inputs `regular` rejects, and for rho = 0 when z_m = z_n.
        """
        rho = _check_rho(rho, self.rho_max)
        if self.same_level and rho == 0.0:
            raise ValueError("rho = 0 with z_m = z_n: the static part C_s/(2 pi rho) diverges; "
                             "use regular(0) for F(0)")
        return _value_of(self.pieces, self.starts, self.c_s, self.same_level, rho)

    @functools.cached_property
    def _columns(self):
        """The piece starts, the piece ends and the coefficients, one column per piece, filled
        with zeros (`_look_up_columns`), as NumPy arrays, built once per table on first
        use. Serves `regular_array`, `value_array`, and `pymom.mom.z_matrix` (through
        `_value_parts`, `_piece_of`)."""
        return _look_up_columns(self.pieces)

    def regular_array(self, rho):
        """The tabulated regular part at a 1-D array of rho (the nodes of one quadrature rule):
        `regular` elementwise.

        Implements: AD-145a
        Decision: D53, D95

        The same pieces (the piece lookup of `regular`: the last start <= rho) and the same
        Clenshaw recurrence as `regular`, in one pass over all elements, each with the
        coefficients of its piece (WP-06c Sec. 4.2; D95 as amended: equal to `regular` up to
        rounding, not bit for bit); for z_m = z_n `f_zero` at an element rho = 0 (the shared
        look-up `_regular_array_of`).

        rho : 1-D array of lateral distances, m, 0 <= rho <= rho_max
        Returns a complex NumPy array of the shape of rho, 1/m.

        Raises ValueError, checked once for the array: not a 1-D array of real numbers; a
        value nan, inf, < 0 or > rho_max.
        """
        rho = _check_rho_array(rho, self.rho_max)
        return _regular_array_of(self._columns, self.c_s, self.same_level, self.f_zero,
                                 rho)

    def value_array(self, rho):
        """The kernel at a 1-D array of rho: `value` elementwise, K = C_s/(2 pi rho) +
        `regular_array` (z_m = z_n) or the interpolant h (z_m != z_n).

        Implements: AD-145a
        Decision: D53, D95

        As `value`, on an array (WP-06c Sec. 4.2; the shared look-up `_value_array_of`). rho > 0
        when z_m = z_n; rho <= rho_max.
        Returns a complex NumPy array of the shape of rho, 1/m.

        Raises ValueError for the inputs `regular_array` rejects, and for a rho = 0 when
        z_m = z_n.
        """
        rho = _check_value_rho(rho, self.rho_max, self.same_level)
        return _value_array_of(self._columns, self.c_s, self.same_level, rho)

    def _value_parts(self, rho, piece):
        """The kernel at a float array rho of any shape as (real part, imaginary part), two float
        arrays (`_value_parts_of`): `value_array` for the many distances of the matrix fill (D150).
        piece: an index into `pieces` if every rho lies in that piece (`_piece_of`), else None. The
        errors of `value_array`, checked once for the array. Serves `pymom.mom.z_matrix`."""
        _check_value_rho(rho.ravel(), self.rho_max, self.same_level)
        return _value_parts_of(self._columns, self.same_level, rho, piece)

    def _piece_of(self, lo, hi):
        """Per element of two 1-D float arrays, the least and the largest of some distances each:
        the index of the piece that holds both, so all between them, -1 if there is none. A distance
        at the end of a piece belongs to the next one, as in the look-ups; rho_max to the last.
        Serves `pymom.mom.z_matrix`."""
        starts, ends, _ = self._columns
        first = np.searchsorted(starts, lo, side="right") - 1
        last = np.searchsorted(starts, hi, side="right") - 1
        held = (first >= 0) & (first == last) & (hi <= ends[last])
        return np.where(held, first, -1)

    @functools.cached_property
    def _repeated(self):
        """The series of the repeated integrals of rho K (`_repeated_columns`), built once per
        table on first use. Serves `repeated_integrals`."""
        return _repeated_columns(self.pieces, self.same_level)

    def repeated_integrals(self, rho):
        """The repeated integrals of h = rho K at a 1-D array of rho,
        Hat H_n(rho) = rho^{-n} int_0^rho h(s) (rho - s)^{n-1}/(n-1)! ds
        = int_0^1 h(rho w) (1 - w)^{n-1}/(n-1)! dw, n = 2 ... 5.

        Implements: AD-145c
        Decision: D136

        mom-assembly.md Sec. 5.5 step 9 (`_repeated_columns`, `_repeated_array_of`): the
        Chebyshev series of the pieces (for z_m != z_n times rho) integrated term by term, the
        constants carried over the piece borders; on the first piece the series of Hat H_n
        itself. Finite at rho = 0 on every level: h(0)/n!, h(0) the first piece's series at its
        start (0 for z_m != z_n). No driver call: the error of the table is taken over.

        rho : 1-D array of lateral distances, m, 0 <= rho <= rho_max
        Returns a complex NumPy array of shape (4, len(rho)), row n - 2 = Hat H_n(rho); h has no
        unit (K in 1/m).

        Raises ValueError, checked once for the array: not a 1-D array of real numbers; a
        value nan, inf, < 0 or > rho_max.
        """
        rho = _check_rho_array(rho, self.rho_max)
        return _repeated_array_of(self._repeated, rho)


_ENGINES = ("auto", "native", "python")
"""The values of the argument `engine` (mom-assembly.md Sec. 5.5 'Two ways to make the node values',
Sec. 5.6 'Two ways to fill'): the C++ where it can be used, else Python; the C++ or an error;
Python. Serves the functions named at `_check_engine`."""


def _check_engine(engine):
    """ValueError unless `engine` is a `str`, one of _ENGINES. Serves `kernel_table`,
    `pymom.ports.voltage_kernel_table`, `pymom.ports.port_kernels`, `pymom.mom.mesh_kernels`,
    `pymom.mom.z_matrix`, `pymom.sweep.frequency_sweep`, `pymom.deembed.calibrate`,
    `pymom.deembed.calibrate_band`, `pymom.refine.refine_circuit`."""
    if not isinstance(engine, str) or engine not in _ENGINES:
        raise ValueError(f"engine must be one of {_ENGINES!r}, got {engine!r}")


def _kernel_function(kind, same_level):
    """The kernel function a table calls, looked up in `pymom.greens` at call time. Serves
    `kernel_table`."""
    if same_level:
        name = "regular_g_a_xx" if kind == "g_a_xx" else "regular_k_phi"
    else:
        name = kind
    return getattr(greens, name)


def kernel_table(kind, stack, omega, z_m, z_n, rho_max, *, tau_tab=TAU_TAB, c_n=C_N,
                 n_start=N_START, n_max=N_MAX, max_split=MAX_SPLIT, c_lambda=C_LAMBDA,
                 engine="auto", **driver):
    """Kernel table of G^A_xx or K^Phi in rho for the levels (z_m | z_n), piecewise Chebyshev.

    Implements: AD-145a
    Decision: D38, D52, D56, D93, D131, D132, D172, D182

    mom-assembly.md Sec. 5.5 steps 1-8 (WP-08g Sec. 4.1). Each sample is one call of
    `greens.regular_g_a_xx` / `regular_k_phi` (z_m = z_n: F, with its C_s) or `greens.g_a_xx`
    / `k_phi` at (z = z_m, z' = z_n) (z_m != z_n: the full kernel, K_s = 0), with the
    `driver` keywords passed on unchanged; each rho is evaluated once (cached by the float).
    Tabulated: h = rho K = C_s/(2 pi) + rho F for z_m = z_n (F(0) and C_s from one driver call
    at rho = 0, made first; h(0) = C_s/(2 pi) exactly), h = K for z_m != z_n. Start pieces:
    [0, s], [s, 2s], [2s, 4s], ... up to rho_max (one span if s >= rho_max or s = inf),
    s = min(d(z_m), d(z_n)) and |z_m - z_n| for z_m != z_n (d by D97), each span cut into
    max(1, ceil(len/(c_lambda lambda_s))) equal parts, lambda_s = 2 pi/(k_0 n), n the largest
    index of all layers (max Re sqrt(eps mu); in uniaxial layers the largest of Re sqrt(eps_t mu_t),
    Re sqrt(eps_z mu_t), Re sqrt(eps_t mu_z)). Distances across uniaxial layers, in s and in the
    zeta of the driver, are stretched per layer (sommerfeld-driver.md Sec. 4.2). Per piece the
    Chebyshev interpolant through the Lobatto
    points of degree n = n_start, 2 n_start, ..., n_max (nested: a doubling evaluates only the
    new nodes); accepted when the largest of the last three |c_k| <= the smallest pointwise
    tolerance of its nodes, max(tau_tab |K_s + F|, c_n N) + 2 E (D52; times rho for
    z_m = z_n, tau_tab |C_s/(2 pi)| at rho = 0); at n_max halved, up to max_split times; at
    that limit accepted and counted in `depth_limit_pieces` (D24, D93). An accepted piece is
    chopped to CHOP_FACTOR times its tau-only tolerance (no floor term).

    Two ways to make the driver values (Sec. 5.5 "Two ways to make the node values"; D172): the
    Python driver as above, the reference for every number, or the C++ of the module pymom_native,
    many times faster, which takes all new nodes of a degree in one call. `engine` chooses: "auto",
    the C++ where it can be used, else Python; "native", the C++ or a ValueError with the reason;
    "python". The C++ cannot be used without the module or on a processor without AVX2, FMA3, BMI
    and BMI2, without the Bessel functions of SciPy at the interface it knows, and for more than 32
    layers. The two ways agree within the driver's error estimates, not digit by digit: a table is
    as good as its stated accuracy in both. At a distance where the C++ gives up Python makes the
    value or raises its error, also with "native". `KernelTable.engine` names the way taken.

    kind      : "g_a_xx" or "k_phi"
    stack     : `pymom.tl.Stack`, isotropic or uniaxial layers
    omega     : angular frequency, rad/s, > 0
    z_m, z_n  : the two levels, m (observation, source)
    rho_max   : upper end of the range, m, > 0
    tau_tab   : tolerance relative to the full kernel, > 0 (default TAU_TAB, D38, D131)
    c_n       : floor factor, >= 0 (default C_N, D52, D56)
    n_start   : first degree of a piece, integer >= 2 (default N_START, D131)
    n_max     : largest degree, an integer n_start * 2**k, k >= 0, <= N_MAX_LIMIT (default
                N_MAX, D131)
    max_split : halvings of a start piece, integer 0 ... MAX_SPLIT_LIMIT (default MAX_SPLIT,
                D131)
    c_lambda  : start pieces no longer than c_lambda lambda_s, finite > 0 (default C_LAMBDA,
                D131)
    engine    : "auto" (default), "native" or "python": the way to make the driver values (above)
    driver    : a, c_h, path_options, tail_options, and c_retry for z_m != z_n only: passed
                unchanged to the kernel function (its defaults apply when not given)
    Returns a `KernelTable` with the report of Sec. 5.5 step 8.

    Raises ValueError before any driver call for: an unknown engine; "native" where the C++ cannot
    be used (the reason); kind not one of the two; stack not a `pymom.tl.Stack` or with a
    layer in which nothing decays (Re sqrt(eps_t/eps_z) or Re sqrt(mu_t/mu_z) not > 0); omega not a
    finite real number > 0; z_m or z_n not a finite real number, or beyond a `pec`
    plane; rho_max not a finite real number > 0; tau_tab not a finite real number > 0; c_n not a
    finite real number >= 0; n_start not an integer >= 2; n_max not an integer n_start * 2**k or
    above N_MAX_LIMIT; max_split not an integer in 0 ... MAX_SPLIT_LIMIT; c_lambda not a finite real
    number > 0; a driver keyword the called function does not take (max_depth and initial_intervals
    among them, the settings of the parabola bisection before WP-08g); more than MAX_START_PIECES
    start pieces. After a driver call: its errors, passed on; no partial table is returned.
    """
    return _kernel_table(kind, stack, omega, z_m, z_n, rho_max, tau_tab, c_n, n_start, n_max,
                         max_split, c_lambda, driver, None, engine)


def _kernel_table(kind, stack, omega, z_m, z_n, rho_max, tau_tab, c_n, n_start, n_max,
                  max_split, c_lambda, driver, share, engine="auto"):
    """Body of `kernel_table` (share None) and of `_kernel_tables` (share a dict: the K^Phi
    table fills it, the G^A_xx table reads it; mom-assembly.md Sec. 5.5 'Sharing between the
    two tables of a level pair'). Serves `kernel_table` and `_kernel_tables`.

    Arguments as `kernel_table`, positional; driver is the dict of its driver keywords. share
    is None (one table alone) or a dict rho -> G^A_xx `S0Result` (D119): a K^Phi table calls
    `greens._regular_pair` / `greens._space_pair` at each rho and stores the G^A_xx result
    (when it did not fail); a G^A_xx table takes a stored result and calls its kernel
    function alone at a rho not stored. `cache` holds only the rho this table samples, so
    `driver_calls` counts those. The K^Phi table built with share keeps the path values of
    its pair calls across rho in `path_cache`, one dict per call of this function
    (mom-assembly.md Sec. 5.5 "Path values across rho"; D121). The guards of the six settings
    and their record are the helpers `_check_settings` and `_non_default_settings`, shared with
    `pymom.ports.voltage_kernel_table`.

    With the C++ (`engine`) every table is made by itself: share and the path values belong to the
    Python way (mom-assembly.md Sec. 5.5 "Two ways to make the node values").
    """
    _check_engine(engine)
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS!r}, got {kind!r}")
    greens._check_stack(stack)
    omega = _checks.positive("omega", omega)
    z_m = _checks.real("z_m", z_m)
    z_n = _checks.real("z_n", z_n)
    stack.layer_of(z_m)
    stack.layer_of(z_n)
    rho_max = _checks.positive("rho_max", rho_max)
    tau_tab, c_n, n_start, n_max, max_split, c_lambda = _check_settings(
        tau_tab, c_n, n_start, n_max, max_split, c_lambda)
    same_level = z_m == z_n
    allowed = _SAME_LEVEL_KEYWORDS if same_level else _TWO_LEVEL_KEYWORDS
    unknown = sorted(k for k in driver if k not in allowed)
    if unknown:
        where = "z_m = z_n" if same_level else "z_m != z_n"
        raise ValueError(f"driver keyword(s) {unknown!r} not taken by the kernel function for "
                         f"{where}; allowed: {list(allowed)!r}")
    function = _kernel_function(kind, same_level)
    scale = _scale(stack, z_m, z_n)
    wavelength = _wavelength(stack, omega)
    spans = _start_pieces(rho_max, scale, wavelength, c_lambda)

    settings = _non_default_settings(tau_tab, c_n, n_start, n_max, max_split, c_lambda)
    defaults = inspect.signature(function).parameters
    for key, val in driver.items():
        if key not in defaults or val != defaults[key].default:
            settings[key] = val
    if engine != "auto":
        settings["engine"] = engine

    path_cache = {} if share is not None and kind == "k_phi" else None
    zeta = 0.0 if same_level else greens._distance(stack, z_m, z_n)  # as `greens._space_kernel`

    def single(rho):
        """The driver result of Python at rho."""
        if share is not None and kind == "k_phi" and not direct.in_cpp:
            if same_level:
                res_g, res = greens._regular_pair(stack, omega, rho, z_m, **driver,
                                                  path_cache=path_cache)
            else:
                res_g, res = greens._space_pair(stack, omega, rho, z_m, z_n, **driver,
                                                path_cache=path_cache)
            if res_g is not None:
                share[rho] = res_g
            return res
        if share is not None and rho in share:
            return share[rho]
        if same_level:
            return function(stack, omega, rho, z_m, **driver)
        return function(stack, omega, rho, z_m, z_n, **driver)

    def many(rhos):
        """The driver values of the C++ at the distances `rhos` (`_native.driver_values`)."""
        from pymom import _native  # here, as `_native` imports this module

        return _native.driver_values(stack, omega, kind, rhos, z=z_m, z_source=z_n,
                                     zeta=zeta,
                                     c_s=c_s if same_level else None, retry=not same_level,
                                     **driver)

    direct = _NodeValues(f"kernel table {kind} ({z_m!r} | {z_n!r})", engine, stack, single, many)
    c_s = 0.0
    f_zero = None
    if same_level:
        if direct.in_cpp:  # the driver value brings it in Python; the same function there
            c_s = complex(greens._static_constant("a" if kind == "g_a_xx" else "phi", stack, z_m))
        direct.ask([0.0])
        res_zero = direct(0.0)
        if not direct.in_cpp:
            c_s = res_zero.c_s
        f_zero = res_zero.value

    run = _chebyshev(direct, direct.cache, spans, same_level, c_s, tau_tab, c_n, n_start, n_max,
                     max_split, direct.ask)
    way, reason = direct.way()

    return KernelTable(
        kind=kind, z_m=z_m, z_n=z_n, rho_max=rho_max, same_level=same_level, c_s=c_s,
        pieces=run.pieces, starts=run.starts, f_zero=f_zero, tau_tab=tau_tab, c_n=c_n,
        n_start=n_start, n_max=n_max, max_split=max_split, c_lambda=c_lambda, scale=scale,
        wavelength=wavelength, max_node_error=run.max_node_error, driver_calls=len(direct.cache),
        floor_pieces=run.floor_pieces, max_floor_ratio=run.max_floor_ratio,
        max_split_reached=run.max_split_reached, depth_limit_pieces=run.depth_limit_pieces,
        accuracy=run.accuracy, settings=settings, engine=way, engine_reason=reason)


def _kernel_tables(stack, omega, z_m, z_n, rho_max, *, engine="auto", **options):
    """(g_table, k_table): both tables of one level pair, the K^Phi table built first, the
    G^A_xx table from its stored G^A_xx driver results (mom-assembly.md Sec. 5.5 'Sharing
    between the two tables of a level pair'; sommerfeld-driver.md Sec. 4.2 'Values at
    coinciding nodes'). Each is equal, field for field, to the `kernel_table` call with the
    same arguments (D119).

    Serves `pymom.mom.mesh_kernels`. options as `kernel_table`'s keywords: tau_tab, c_n,
    n_start, n_max, max_split, c_lambda (module defaults when not given), the rest are the
    driver keywords (an unknown one, max_depth or initial_intervals included, raises as in
    `kernel_table`). Errors as `kernel_table`; when both tables fail, the K^Phi table's error
    is raised. The K^Phi table keeps the path values of its pair calls across rho during its
    own build (mom-assembly.md Sec. 5.5 "Path values across rho"; D121). engine: as `kernel_table`;
    with the C++ the two tables share nothing.
    """
    tau_tab = options.pop("tau_tab", TAU_TAB)
    c_n = options.pop("c_n", C_N)
    n_start = options.pop("n_start", N_START)
    n_max = options.pop("n_max", N_MAX)
    max_split = options.pop("max_split", MAX_SPLIT)
    c_lambda = options.pop("c_lambda", C_LAMBDA)
    driver = options
    share = {}
    k_table = _kernel_table("k_phi", stack, omega, z_m, z_n, rho_max, tau_tab, c_n, n_start,
                            n_max, max_split, c_lambda, driver, share, engine)
    g_table = _kernel_table("g_a_xx", stack, omega, z_m, z_n, rho_max, tau_tab, c_n, n_start,
                            n_max, max_split, c_lambda, driver, share, engine)
    return g_table, k_table
