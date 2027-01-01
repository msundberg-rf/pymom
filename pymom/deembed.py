"""Short-open calibration (SOC) of edge-fed lines (ladder rung 6, the ports).

Rung 6, WP-07e-1a: spec/algorithms/port-excitation.md Sec. 4.6 items b-f on small complex
arrays, no MoM (Q269 (a)). RO2005 (4) gives the short and open standards from the first two
columns of the three-port Y^S of the 2L standard (`soc_short_open`, AK-004) and RO2005 (5) the
error box (`soc_error_box`, AK-005). pymom's filament ports are driven by current, so the
procedure uses the even/odd form of item b, algebraically equal: the cut current of the
standard from the coefficient vectors X (`cut_current`) and the box from the filament Z' and
the cut currents (`error_box`, both AK-005a). Item e de-embeds an M-port circuit
(`deembed_z`, AK-005b); item f gives the ABCD of a de-embedded two-port (`abcd_from_z`), the
line parameters of a check line (`line_parameters`) and the two-line self-check
(`self_check`, all AK-005c).

Rung 6, WP-07e-1b: the MoM integration (Sec. 4.6 items a-f, "Input", D106-D112). The geometry
of the standard, the check lines and the circuit's feed lines and the cut (`FeedLine`,
`feed_line_cells`, `standard_mesh`, `check_line_mesh`, `cut_rooftops`, AK-005d); the
calibration of one kind of feed line, solved with the pipeline of AD-153 (`feed_length`,
`scale_frequency`, `calibrate`, AK-005e); the de-embedding of a circuit with the feed-line
check and the coupling report (`feed_kind`, `check_feed_line`, `coupling_report`, `deembed`,
AK-005f).

WP-09a-1 (Q299 (a)): every coordinate `feed_line_cells` computes is put on the grid of the
mesh (`pymom.mom.GRID` by default, D114); the standard and the check lines are built on the
calibration's grid (`grid` of `standard_mesh`, `check_line_mesh`, `calibrate`); `deembed`
builds the feed lines on the circuit mesh's grid and refuses a calibration made on another
grid. The coupling band of `coupling_report` is not put on the grid (a D109 report threshold).

WP-09b-2 (Q399, Q400): the cells across a feed line may be unequal: `across` of `FeedLine` and
`FeedKind`, offsets from the port point, the same list in the standard, the check lines and the
circuit's feed line. `width` stays the drawn width W in D107 and D109.

WP-08b-2 (Q407 (b), Sec. 4.6 item g): the error box is a smooth function of the frequency.
`calibrate_band` calibrates at a few nodes of the band, checks the interpolation by doubling them,
and returns a `BandCalibration`, which `deembed` takes beside `Calibration` (AK-005h).

WP-12a (metal-loss.md Sec. 6): `z_s` may be metal data (`pymom.metal.Metal`, or a dict of them by
level). `calibrate` takes Z_s of every cell of the standard and the check lines at each of its
frequencies, from the metal of the port's level; `deembed` compares the metal of that level by
value.

Conventions (Sec. 4.4, 4.6 items c, d): V = Z I, I positive into the port; the error box
[a b; c d] is the ABCD from the port (V_1, I_1 into the box) to the reference plane (V_r, I_r
out of the box, into the DUT); the cut current is counted into the port-1 half. SI units.

The algebra of WP-07e-1a has no accuracy setting; beta_max of `line_parameters` is an input (the
caller's bound of D106), not a setting. The settings of WP-07e-1b are the module constants
L_FRACTION (D106), K_L (D107), HALF_WAVE_BAND (D108), D_C_FACTOR (D109), SCALE_BETA_L (D111),
WHOLE_CELL_SNAP (D112), those of WP-08b-2 CAL_CHANGE and CAL_NODES (D146); the user
settings k_l, d_c_factor, table_options, orders, z_s are recorded in the results when they differ
from the defaults (D50). Every input is checked at the public entry point (`pymom._checks` or the
private array check of this module) before any arithmetic, every
refusal is a ValueError naming the argument or quantity, and every complex result is checked
finite after the arithmetic (an overflow from finite inputs is a ValueError). The float reports
(asymmetry ratios, condition number, delta_gamma, delta_z, beta_ell_1) are returned as computed,
inf included (D24 pattern: reported, not judged). Scalars are computed as Python complex
numbers; 2 x 2 and M x M linear algebra by NumPy.
"""

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from pymom import _checks, greens, metal, mom, tl
from pymom import ports as pymom_ports
from pymom.ports import FilamentPort


@dataclass(frozen=True)
class ErrorBox:
    """Error box of one kind of feed line: the ABCD from the port to the reference plane.

    Implements: AK-005, AK-005a

    Result of `soc_error_box` (AK-005, RO2005 (5)) and `error_box` (AK-005a, the even/odd form
    of port-excitation.md Sec. 4.6 item b); input of `deembed_z` (AK-005b).

    a, b, c, d  : the entries of [V_1; I_1] = [a b; c d] [V_r; I_r] (complex; b in Ohm, c in S)
    asymmetry_z : |Z'11 - Z'22| / |Z'11| of the standard (float or None)
    asymmetry_i : |I_c^(1) + I_c^(2)| / |I_c^(1) - I_c^(2)| of the standard (float or None)
    Both are 0 for an exact mirror (item b), and None from `soc_error_box` and between the nodes
    of a `BandCalibration` (interpolated, AK-005h).
    """

    a: complex
    b: complex
    c: complex
    d: complex
    asymmetry_z: float | None
    asymmetry_i: float | None


@dataclass(frozen=True)
class Deembedded:
    """Result of `deembed_z`: the impedance matrix between the reference planes.

    Implements: AK-005b

    z_d       : Z_D = (A - Z_M C)^-1 (Z_M D - B), a complex M x M NumPy array, Ohm
    condition : the 2-norm condition number of A - Z_M C (`numpy.linalg.cond`, after the solve)
    asymmetry : max|Z_D - Z_D^T| / max|Z_D| (Q281 (d)); 0.0 when Z_D = 0 exactly
    """

    z_d: np.ndarray
    condition: float
    asymmetry: float


@dataclass(frozen=True)
class LineParameters:
    """Result of `line_parameters`: the line parameters of one de-embedded line.

    Implements: AK-005c

    available : True iff 0 < Im w < pi (w = arccosh((A + D)/2), Im w >= 0) and, when a bound
                beta_max is given, beta_max * ell < pi (Q282 (a))
    gamma     : propagation constant w / ell (complex, 1/m), or None if not available
    z_c       : characteristic impedance B / sinh(w) (complex, Ohm), or None
    eps_eff   : -(gamma / k0)^2 (complex), or None
    gain      : Re gamma < 0 (bool; reported, not forced), or None
    """

    available: bool
    gamma: complex | None
    z_c: complex | None
    eps_eff: complex | None
    gain: bool | None


@dataclass(frozen=True)
class SelfCheck:
    """Result of `self_check`: the two-line self-check (Q271 (a)).

    Implements: AK-005c

    delta_gamma : |gamma_1 - gamma_2| / |gamma_2| (float), or None
    delta_z     : |Z_c,1 - Z_c,2| / |Z_c,2| (float), or None
    shift       : the apparent shift s = (ell_1 - gamma_1 ell_1 / gamma_d) / 2 of the reference
                  plane (complex, m), or None
    beta_ell_1  : Im gamma_1 * ell_1 (float), or None
    All four are None when either line is unavailable.
    """

    delta_gamma: float | None
    delta_z: float | None
    shift: complex | None
    beta_ell_1: float | None


def _check_array(name, value, shape):
    """`value` checked: a numeric (int, float or complex; not bool) array of finite numbers of
    the given shape, returned as a complex NumPy array (a copy). An entry None of `shape` admits
    any length >= 1 on that axis. Serves `soc_short_open`, `cut_current`, `error_box`,
    `abcd_from_z` and `line_parameters`."""
    text = "(" + ", ".join("N" if n is None else str(n) for n in shape)
    text += ",)" if len(shape) == 1 else ")"
    if None in shape:
        text += " with N >= 1"
    try:
        a = np.asarray(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be a numeric array of shape {text}, got {value!r} "
                         f"({err})") from None
    ok = a.dtype.kind in "iufc" and a.ndim == len(shape)
    if ok:
        for n, size in zip(shape, a.shape):
            if (n is None and size < 1) or (n is not None and size != n):
                ok = False
    if not ok:
        raise ValueError(f"{name} must be a numeric array of shape {text}, got dtype {a.dtype}, "
                         f"shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must hold finite numbers (no nan or inf)")
    return np.array(a, dtype=complex)


def _check_square(name, value):
    """`value` checked: a numeric 2-D square array of finite numbers with M >= 1 rows, returned
    as a complex M x M NumPy array (a copy), as `pymom.ports._check_port_matrix`. Serves
    `deembed_z`."""
    try:
        a = np.asarray(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be a numeric M x M array, got {value!r} ({err})") from None
    if a.dtype.kind not in "iufc" or a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 1:
        raise ValueError(f"{name} must be a numeric M x M array with M >= 1, got dtype {a.dtype}, "
                         f"shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must hold finite numbers (no nan or inf)")
    return np.array(a, dtype=complex)


def _modulus(value):
    """|value| of a complex number as a float, inf on overflow (the builtin abs raises
    OverflowError there). Serves the reports of `error_box`, `self_check`, and `calibrate_band`."""
    return math.hypot(value.real, value.imag)


def _finite_box(what, a, b, c, d):
    """Raise ValueError naming `what` if a, b, c or d is not finite. Serves `soc_error_box`,
    `error_box`, `calibrate_band` and `BandCalibration.box` (after the arithmetic)."""
    for label, value in (("a", a), ("b", b), ("c", c), ("d", d)):
        _checks.finite_value(f"{what}: {label} is not finite", value)


def soc_short_open(y_s):
    """Short and open standards of SOC from the three-port standard, RO2005 (4).

    Implements: AK-004

    port-excitation.md Sec. 4.6 item b: Y^E_11 = Y^S_11 - Y^S_12, Y^E_21 = Y^S_31 - Y^S_32,
    Y^M_11 = Y^S_11 + Y^S_12 (RO2005 (4), p. 2894). E: the L-half with the cut shorted; M: with
    the cut open. Y^S_3k is the cut current counted into the port-1 half (item d).

    y_s : complex array (3, 2), the first two columns of Y^S of the 2L standard, S
    Returns the tuple of complex (ye11, ye21, ym11), S.

    Raises ValueError for y_s not a numeric array of finite numbers of shape (3, 2), and (after
    the arithmetic) for a result that is not finite.
    """
    y = _check_array("y_s", y_s, (3, 2))
    y11, y12 = complex(y[0, 0]), complex(y[0, 1])
    y31, y32 = complex(y[2, 0]), complex(y[2, 1])
    ye11 = y11 - y12
    ye21 = y31 - y32
    ym11 = y11 + y12
    for label, value in (("Y^E_11", ye11), ("Y^E_21", ye21), ("Y^M_11", ym11)):
        _checks.finite_value(f"{label} of RO2005 (4) is not finite (overflow)", value)
    return ye11, ye21, ym11


def soc_error_box(ye11, ye21, ym11):
    """SOC error box from the short and open standards, RO2005 (5).

    Implements: AK-005

    port-excitation.md Sec. 4.6 item c: a = Y^E_21 (Y^M_11 - Y^E_11)^-1, b = -(Y^E_21)^-1,
    c = Y^M_11 Y^E_21 (Y^M_11 - Y^E_11)^-1, d = -Y^E_11 (Y^E_21)^-1 (RO2005 (5), p. 2894), each
    inverse of a scalar as one division; ad - bc = 1 identically. The box is the ABCD from the
    port to the reference plane (items c, d).

    ye11, ye21, ym11 : the output of `soc_short_open`, S
    Returns an `ErrorBox` with asymmetry_z, asymmetry_i None.

    Raises ValueError for an argument that is not a finite number (`_checks.finite_number`),
    for Y^E_21 = 0 exactly, for Y^M_11 = Y^E_11 exactly, and (after the arithmetic) for a
    non-finite a, b, c or d.
    """
    ye11 = _checks.finite_number("ye11", ye11)
    ye21 = _checks.finite_number("ye21", ye21)
    ym11 = _checks.finite_number("ym11", ym11)
    if ye21 == 0:
        raise ValueError("ye21 is zero: Y^E_21 = 0 exactly, the error box of RO2005 (5) "
                         "does not exist")
    open_minus_short = ym11 - ye11
    if open_minus_short == 0:
        raise ValueError("Y^M_11 - Y^E_11 is zero: ym11 = ye11 exactly, the error box of "
                         "RO2005 (5) does not exist")
    a = ye21 / open_minus_short
    b = -1 / ye21
    c = ym11 * a
    d = -ye11 / ye21
    _finite_box("the error box of RO2005 (5) overflows", a, b, c, d)
    return ErrorBox(a, b, c, d, None, None)


def cut_current(x, cut):
    """Cut current of the SOC standard under unit current at port 1 and at port 2.

    Implements: AK-005a

    port-excitation.md Sec. 4.6 item b: I_c^(j) = sum over the cut of s_i X_ij, summed
    sequentially in the order given; the current through the cut into the port-1 half (item d).

    x   : complex array (N, 2), N >= 1: column j = the alpha under unit filament current at
          port j (`PortImpedance.x` of the standard), A
    cut : a non-empty sequence of pairs (i, s_i), each pair a list, tuple or NumPy array of
          two entries; an (n, 2) integer NumPy array is accepted, its rows as the pairs: i the
          index of a rooftop directed across the cut whose common edge is a segment of the
          cut, s_i = +1 when T_i points from the port-2 half into the port-1 half, -1 otherwise
    Returns the complex array (2,) (I_c^(1), I_c^(2)), A.

    Raises ValueError for x not a numeric array of finite numbers of shape (N, 2), N >= 1; cut
    empty or not a sequence of pairs (a NumPy array not of shape (n, 2), n >= 1); an index i
    that is not an integer (`_checks.integer`: NumPy integers accepted, bool refused) or not
    0 <= i < N; a repeated index; a sign s_i that
    is not the Python or NumPy integer +1 or -1 (bool and float refused); and (after the sum) a
    non-finite result.
    """
    x = _check_array("x", x, (None, 2))
    rows = x.shape[0]
    if isinstance(cut, np.ndarray):
        if cut.ndim != 2 or cut.shape[0] == 0 or cut.shape[1] != 2:
            raise ValueError(f"cut must be a non-empty sequence of pairs (i, s_i); as a NumPy "
                             f"array of shape (n, 2), n >= 1, got shape {cut.shape}")
        cut = list(cut)
    if not isinstance(cut, Sequence) or isinstance(cut, (str, bytes)) or len(cut) == 0:
        raise ValueError(f"cut must be a non-empty sequence of pairs (i, s_i), got {cut!r}")
    pairs = []
    for k, pair in enumerate(cut):
        if isinstance(pair, np.ndarray) and pair.shape == (2,):
            pair = tuple(pair)
        if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
            raise ValueError(f"cut must be a sequence of pairs (i, s_i), got cut[{k}] = {pair!r}")
        pairs.append(pair)
    seen = set()
    for k, pair in enumerate(pairs):
        i = _checks.integer(f"cut[{k}] index", pair[0], 0)
        if i >= rows:
            raise ValueError(f"cut[{k}] index must be < N = {rows}, got {pair[0]!r}")
        if i in seen:
            raise ValueError(f"cut[{k}] index {i} is repeated in cut")
        seen.add(i)
        sign = pair[1]
        if (not isinstance(sign, (int, np.integer)) or isinstance(sign, (bool, np.bool_))
                or sign not in (1, -1)):
            raise ValueError(f"cut[{k}] sign must be the integer +1 or -1, got {sign!r}")
    current = [0j, 0j]
    for i, sign in pairs:
        for j in range(2):
            current[j] += int(sign) * complex(x[i, j])
    for j in range(2):
        _checks.finite_value(f"the cut current I_c^({j + 1}) is not finite (overflow)",
                             current[j])
    return np.array(current, dtype=complex)


def error_box(z_std, i_c):
    """SOC error box from the filament Z' of the standard and its cut currents.

    Implements: AK-005a

    port-excitation.md Sec. 4.6 item b, even/odd form (algebraically equal to RO2005 (4), (5)):
    with the symmetrised standard Z^E = (Z'11 + Z'22)/2 - (Z'12 + Z'21)/2,
    Z^M = (Z'11 + Z'22)/2 + (Z'12 + Z'21)/2 and I_A = I_c^(1) - I_c^(2),
    a = I_A Z^M / (Z^E - Z^M), b = -Z^E / I_A, c = I_A / (Z^E - Z^M), d = -1 / I_A.

    z_std : complex (2, 2), the filament Z' of the 2L standard (AD-153; V = Z' I), Ohm
    i_c   : complex (2,), the result of `cut_current` for the standard
    Returns an `ErrorBox` with asymmetry_z = |Z'11 - Z'22| / |Z'11| and
    asymmetry_i = |I_c^(1) + I_c^(2)| / |I_c^(1) - I_c^(2)| (reports, as computed).

    Raises ValueError for z_std not a numeric array of finite numbers of shape (2, 2), i_c not
    one of shape (2,), Z'11 = 0 exactly (asymmetry_z undefined), I_A = 0 exactly, Z^E = Z^M
    exactly, and (after the arithmetic) a non-finite a, b, c or d.
    """
    z = _check_array("z_std", z_std, (2, 2))
    i = _check_array("i_c", i_c, (2,))
    z11, z12 = complex(z[0, 0]), complex(z[0, 1])
    z21, z22 = complex(z[1, 0]), complex(z[1, 1])
    i1, i2 = complex(i[0]), complex(i[1])
    i_a = i1 - i2
    if i_a == 0:
        raise ValueError("I_A = I_c^(1) - I_c^(2) is zero exactly: the error box of item b "
                         "does not exist")
    diagonal = (z11 + z22) / 2
    off_diagonal = (z12 + z21) / 2
    z_e = diagonal - off_diagonal
    z_m = diagonal + off_diagonal
    short_minus_open = z_e - z_m
    if short_minus_open == 0:
        raise ValueError("Z^E - Z^M is zero: Z^E = Z^M exactly, the error box of item b does "
                         "not exist")
    if z11 == 0:
        raise ValueError("z_std[0, 0] is zero: Z'11 = 0 exactly, asymmetry_z is undefined")
    a = i_a * z_m / short_minus_open
    b = -z_e / i_a
    c = i_a / short_minus_open
    d = -1 / i_a
    _finite_box("the error box of item b overflows", a, b, c, d)
    asymmetry_z = _modulus(z11 - z22) / _modulus(z11)
    asymmetry_i = _modulus(i1 + i2) / _modulus(i_a)
    return ErrorBox(a, b, c, d, asymmetry_z, asymmetry_i)


def deembed_z(z_m, boxes):
    """Impedance matrix between the reference planes of an M-port circuit.

    Implements: AK-005b

    port-excitation.md Sec. 4.6 item e: with A = diag(a_p), B = diag(b_p), C = diag(c_p),
    D = diag(d_p) of the ports' error boxes, each in the orientation port -> plane,
    V_ext = A V_r + B I_r, I_ext = C V_r + D I_r and V_ext = Z_M I_ext give
    Z_D = (A - Z_M C)^-1 (Z_M D - B), computed by one `numpy.linalg.solve(A - Z_M C,
    Z_M D - B)` (no explicit inverse). Not symmetrised (the asymmetry is reported).

    z_m   : complex (M, M), M >= 1, the circuit's port impedance matrix (DUT plus feed lines), Ohm
    boxes : a sequence of M `ErrorBox`, port p's box at index p
    Returns a `Deembedded` (z_d; condition of A - Z_M C; max|Z_D - Z_D^T| / max|Z_D|).

    Raises ValueError, before the solve, for z_m not a numeric M x M array of finite numbers
    with M >= 1; boxes not a sequence of length M; an element not an `ErrorBox` or with a
    non-finite a, b, c or d (`_checks.finite_number`); A - Z_M C or Z_M D - B not finite
    (overflow, before the solve). After it: A - Z_M C singular (`numpy.linalg.LinAlgError`); a
    non-finite Z_D.
    """
    z = _check_square("z_m", z_m)
    count = z.shape[0]
    if not isinstance(boxes, Sequence) or isinstance(boxes, (str, bytes)) or len(boxes) != count:
        raise ValueError(f"boxes must be a sequence of M = {count} ErrorBox, got {boxes!r}")
    for p, box in enumerate(boxes):
        if not isinstance(box, ErrorBox):
            raise ValueError(f"boxes[{p}] must be an ErrorBox, got {box!r}")
    a = np.zeros(count, dtype=complex)
    b = np.zeros(count, dtype=complex)
    c = np.zeros(count, dtype=complex)
    d = np.zeros(count, dtype=complex)
    for p, box in enumerate(boxes):
        a[p] = _checks.finite_number(f"boxes[{p}].a", box.a)
        b[p] = _checks.finite_number(f"boxes[{p}].b", box.b)
        c[p] = _checks.finite_number(f"boxes[{p}].c", box.c)
        d[p] = _checks.finite_number(f"boxes[{p}].d", box.d)
    lhs = np.diag(a) - z @ np.diag(c)
    rhs = z @ np.diag(d) - np.diag(b)
    if not (np.all(np.isfinite(lhs)) and np.all(np.isfinite(rhs))):
        raise ValueError("A - Z_M C or Z_M D - B is not finite (overflow) for these inputs")
    try:
        z_d = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        raise ValueError("A - Z_M C is singular (numpy.linalg.LinAlgError): Z_D of item e does "
                         "not exist for this circuit and these boxes") from None
    if not np.all(np.isfinite(z_d)):
        raise ValueError("Z_D of item e is not finite (overflow, or A - Z_M C not finite) for "
                         "these inputs")
    condition = float(np.linalg.cond(lhs))
    largest = float(np.max(np.abs(z_d)))
    if largest == 0.0:
        asymmetry = 0.0
    else:
        asymmetry = float(np.max(np.abs(z_d - z_d.T))) / largest
    return Deembedded(z_d, condition, asymmetry)


def _abcd(z):
    """[[A, B], [C, D]] of a checked complex 2 x 2 Z by Sec. 4.6 item f, each entry by one
    division by Z21; refuses Z21 = 0 exactly (before the arithmetic) and a non-finite entry
    (after it). Serves `abcd_from_z` and `line_parameters`."""
    z11, z12 = complex(z[0, 0]), complex(z[0, 1])
    z21, z22 = complex(z[1, 0]), complex(z[1, 1])
    if z21 == 0:
        raise ValueError("Z21 is zero exactly: the ABCD of item f does not exist")
    entry_a = z11 / z21
    entry_b = (z11 * z22 - z12 * z21) / z21
    entry_c = 1 / z21
    entry_d = z22 / z21
    for label, value in (("A", entry_a), ("B", entry_b), ("C", entry_c), ("D", entry_d)):
        _checks.finite_value(f"the ABCD of item f overflows: {label} is not finite", value)
    return np.array([[entry_a, entry_b], [entry_c, entry_d]], dtype=complex)


def abcd_from_z(z):
    """ABCD of a two-port from its impedance matrix.

    Implements: AK-005c

    port-excitation.md Sec. 4.6 item f (Q281 (a)): with V = Z I, I_1 into port 1 and the
    output current out of port 2, A = Z11/Z21, B = (Z11 Z22 - Z12 Z21)/Z21, C = 1/Z21,
    D = Z22/Z21, each entry by one division by Z21 as printed.

    z : complex (2, 2), Ohm
    Returns the complex array (2, 2) [[A, B], [C, D]].

    Raises ValueError for z not a numeric array of finite numbers of shape (2, 2), Z21 = 0
    exactly, and (after the arithmetic) a non-finite entry.
    """
    return _abcd(_check_array("z", z, (2, 2)))


def line_parameters(z_d, ell, k0, beta_max=None):
    """Propagation constant, characteristic impedance and eps_eff of a de-embedded line.

    Implements: AK-005c

    port-excitation.md Sec. 4.6 item f (Q281 (a), (b); Q282 (a)): A, D, B from `abcd_from_z`,
    w = arccosh((A + D)/2) (`numpy.arccosh` of a complex), w -> -w if Im w < 0. Available iff
    0 < Im w < pi (strict, on the float value) and (beta_max is None or beta_max * ell < pi);
    then gamma = w / ell, Z_c = B / sinh(w), eps_eff = -(gamma / k0)^2 and gain = (Re gamma < 0),
    reported, not forced. Otherwise only available = False. No unwrapping over frequency.

    z_d      : complex (2, 2), the de-embedded line (V = Z_D I), Ohm
    ell      : the line's length between the reference planes, m (> 0)
    k0       : free-space wavenumber, rad/m (> 0)
    beta_max : None or the upper bound beta_g of D106, rad/m (> 0); passed by the caller
    Returns a `LineParameters`.

    Raises ValueError for z_d as `abcd_from_z` refuses z; ell or k0 not a finite real number
    > 0 (`_checks.positive`); beta_max neither None nor a finite real number > 0; and (after
    the arithmetic) a non-finite gamma, Z_c or eps_eff.
    """
    z = _check_array("z_d", z_d, (2, 2))
    ell = _checks.positive("ell", ell)
    k0 = _checks.positive("k0", k0)
    if beta_max is not None:
        beta_max = _checks.positive("beta_max", beta_max)
    abcd = _abcd(z)
    w = complex(np.arccosh(complex((abcd[0, 0] + abcd[1, 1]) / 2)))
    if w.imag < 0:
        w = -w
    available = 0.0 < w.imag < math.pi
    if beta_max is not None and not beta_max * ell < math.pi:
        available = False
    if not available:
        return LineParameters(False, None, None, None, None)
    gamma = w / ell
    z_c = complex(abcd[0, 1]) / complex(np.sinh(w))
    ratio = gamma / k0
    eps_eff = -(ratio * ratio)
    for label, value in (("gamma", gamma), ("Z_c", z_c), ("eps_eff", eps_eff)):
        _checks.finite_value(f"the line parameter {label} of item f is not finite (overflow)",
                             value)
    return LineParameters(True, gamma, z_c, eps_eff, gamma.real < 0)


def self_check(line_1, ell_1, line_2, ell_2):
    """Two-line self-check of the calibration (Q271 (a)).

    Implements: AK-005c

    port-excitation.md Sec. 4.6 item f: with gamma_k ell_k = gamma_k * ell_k,
    delta_gamma = |gamma_1 - gamma_2| / |gamma_2|, delta_Z = |Z_c,1 - Z_c,2| / |Z_c,2|,
    gamma_d = (gamma_2 ell_2 - gamma_1 ell_1) / (ell_2 - ell_1) (free of a common shift), the
    apparent shift s = (ell_1 - gamma_1 ell_1 / gamma_d) / 2 (complex, m) and
    beta_ell_1 = Im gamma_1 * ell_1. All None when either line is unavailable.

    line_1, line_2 : `LineParameters` of the check lines (ell_1 = L, ell_2 = 2L in pymom)
    ell_1, ell_2   : their lengths between the reference planes, m, 0 < ell_1 < ell_2
    Returns a `SelfCheck`.

    Raises ValueError for line_1 or line_2 not a `LineParameters`; ell_1 or ell_2 not a finite
    real number > 0; ell_2 <= ell_1; if both lines are available: a gamma or z_c that is not a
    finite number, gamma_2 = 0 exactly, Z_c,2 = 0 exactly, gamma_d = 0 exactly (only with a
    hand-made `LineParameters`), and (after the arithmetic) a non-finite gamma_d or shift.
    """
    for name, line in (("line_1", line_1), ("line_2", line_2)):
        if not isinstance(line, LineParameters):
            raise ValueError(f"{name} must be a LineParameters, got {line!r}")
    ell_1 = _checks.positive("ell_1", ell_1)
    ell_2 = _checks.positive("ell_2", ell_2)
    if not ell_2 > ell_1:
        raise ValueError(f"ell_2 must be > ell_1, got ell_1 = {ell_1!r}, ell_2 = {ell_2!r}")
    if not (line_1.available and line_2.available):
        return SelfCheck(None, None, None, None)
    gamma_1 = _checks.finite_number("line_1.gamma", line_1.gamma)
    z_c_1 = _checks.finite_number("line_1.z_c", line_1.z_c)
    gamma_2 = _checks.finite_number("line_2.gamma", line_2.gamma)
    z_c_2 = _checks.finite_number("line_2.z_c", line_2.z_c)
    if gamma_2 == 0:
        raise ValueError("line_2.gamma is zero exactly: delta_gamma is undefined")
    if z_c_2 == 0:
        raise ValueError("line_2.z_c is zero exactly: delta_z is undefined")
    gamma_ell_1 = gamma_1 * ell_1
    gamma_ell_2 = gamma_2 * ell_2
    gamma_d = (gamma_ell_2 - gamma_ell_1) / (ell_2 - ell_1)
    if gamma_d == 0:
        raise ValueError("gamma_d = (gamma_2 ell_2 - gamma_1 ell_1) / (ell_2 - ell_1) is zero "
                         "exactly: the apparent shift is undefined")
    _checks.finite_value("gamma_d of item f is not finite (overflow)", gamma_d)
    delta_gamma = _modulus(gamma_1 - gamma_2) / _modulus(gamma_2)
    delta_z = _modulus(z_c_1 - z_c_2) / _modulus(z_c_2)
    shift = (ell_1 - gamma_ell_1 / gamma_d) / 2
    _checks.finite_value("the apparent shift s of item f is not finite (overflow)", shift)
    beta_ell_1 = gamma_1.imag * ell_1
    return SelfCheck(delta_gamma, delta_z, shift, beta_ell_1)


# ================================================== WP-07e-1b: settings (D50, D106-D112)


L_FRACTION = 5
"""The calibration length L = lambda_g / L_FRACTION at f_max before rounding down to whole
cells (port-excitation.md Sec. 4.6, D106; lambda_g over all layers of the stack).

Implements: AK-005e
Decision: D106
"""
K_L = 5.0
"""Default of the setting `k_l`: L_min = k_l max(h, W), rounded up to whole cells
(port-excitation.md Sec. 4.6, D107; provisional, T7 reports a measured value).

Implements: AK-005e
Decision: D107
"""
HALF_WAVE_BAND = 0.1
"""The half-wave proximity band in units of pi: |Im gamma ell - n pi| <= HALF_WAVE_BAND pi for
some n >= 1 is reported (port-excitation.md Sec. 4.6, D108).

Implements: AK-005e
Decision: D108
"""
D_C_FACTOR = 3.0
"""Default of the setting `d_c_factor`: the coupling distance d_c = d_c_factor max(h, W) by
which the feed region is widened across the line on both sides (Sec. 4.6 a.5, D109;
provisional).

Implements: AK-005f
Decision: D109
"""
SCALE_BETA_L = 0.1
"""beta_g L at the scale-check frequency f_s (Sec. 4.6 item f, D111; beta_g = k_0 n_g, the bound
of D106).

Implements: AK-005e
Decision: D111
"""
WHOLE_CELL_SNAP = 1e-9
"""Whole-cell counts of D106 and D107: a ratio r within WHOLE_CELL_SNAP * r of an integer m
counts as m before floor (D106) or ceil (D107) (D112, Q284 (a)).

Implements: AK-005e
Decision: D112
"""
CAL_CHANGE = 1e-3
"""Limit of the change delta of the error box at a doubling of the nodes: a, b, c, d each relative
to its largest modulus over the nodes of the new set (Sec. 4.6 item g 3).

Implements: AK-005h
Decision: D146
"""
CAL_NODES = (5, 9, 17, 33)
"""The numbers of nodes n + 1 of the nested sets of `calibrate_band` (Sec. 4.6 item g 1). With at
most CAL_NODES[1] output frequencies each of them is calibrated directly (item g 4).

Implements: AK-005h
Decision: D146
"""
C_0 = 1 / math.sqrt(tl.MU_0 * tl.EPS_0)
"""Speed of light in vacuum, m/s, from the vacuum constants of conventions Sec. 2 (D69:
`tl.MU_0`, `tl.EPS_0`); not the SI value 299792458, from which it differs by about 6e-13
relative (WP-07e-1b Sec. 4.3).

Implements: AK-005e
Decision: D69
"""

_DIRECTIONS = ("+x", "-x", "+y", "-y")


def _check_across(across, cells_across):
    """The offsets `across` checked (AK-005d, Q399): None, or cells_across + 1 finite real numbers,
    strictly increasing, the first < 0 < the last; returned as None or a tuple of float. Serves
    `FeedLine`, `FeedKind`."""
    if across is None:
        return None
    try:
        items = tuple(across)
    except TypeError:
        raise ValueError(f"across must be None or a sequence of offsets, got {across!r}") from None
    values = tuple(_checks.real(f"across[{j}]", v) for j, v in enumerate(items))
    if len(values) != cells_across + 1:
        raise ValueError(f"across must hold cells_across + 1 = {cells_across + 1} offsets, got "
                         f"{len(values)}")
    if not all(a < b for a, b in zip(values, values[1:])):
        raise ValueError(f"across must be strictly increasing, got {across!r}")
    if not values[0] < 0.0 < values[-1]:
        raise ValueError(f"across must run from below 0 to above 0 (the port point), got "
                         f"{across!r}")
    return values


# ============================================================ WP-07e-1b: data types


@dataclass(frozen=True)
class FeedLine:
    """The declaration of a port's feed line (port-excitation.md Sec. 4.6 "Input", Q239 (a)).

    Implements: AK-005d
    Decision: D106, D107

    port         : the `pymom.ports.FilamentPort` at the centre of the end cell row (half a
                   cell from the line end), the strip centred on it across the line (Q288 (a))
    direction    : "+x", "-x", "+y" or "-y": from the port into the circuit (Q275 (a))
    width        : the strip width W, m (> 0); with `across` still the drawn width (Q400)
    cells_across : n_perp, the number of cells across the strip (integer >= 1)
    cell_length  : the cell length Delta along the line, m (> 0)
    length_cells : None (L by D106, D107) or a user L in whole cells (integer >= 1, refused
                   below L_min by `feed_length`; Q289 (a))
    across       : None (equal cells across the strip) or the offsets of the cell sides across it
                   from the port point, m: cells_across + 1 numbers, strictly increasing, the
                   first < 0 < the last, ascending along +x or +y whatever the direction (Q399)

    Raises ValueError for: port not a `FilamentPort`; direction not one of the four strings;
    width or cell_length not a finite real number > 0 (`_checks.positive`); cells_across not an
    integer >= 1 (`_checks.integer`); length_cells neither None nor an integer >= 1; across
    neither None nor offsets as above. Stored as float (width, cell_length), int (cells_across,
    length_cells) and a tuple of float (across).
    """

    port: object
    direction: str
    width: float
    cells_across: int
    cell_length: float
    length_cells: object = None
    across: object = None

    def __post_init__(self):
        if not isinstance(self.port, FilamentPort):
            raise ValueError(f"port must be a pymom.ports.FilamentPort, got {self.port!r}")
        if not (isinstance(self.direction, str) and self.direction in _DIRECTIONS):
            raise ValueError(f"direction must be one of {list(_DIRECTIONS)!r}, got "
                             f"{self.direction!r}")
        object.__setattr__(self, "width", _checks.positive("width", self.width))
        object.__setattr__(self, "cells_across",
                           _checks.integer("cells_across", self.cells_across, 1))
        object.__setattr__(self, "cell_length",
                           _checks.positive("cell_length", self.cell_length))
        if self.length_cells is not None:
            object.__setattr__(self, "length_cells",
                               _checks.integer("length_cells", self.length_cells, 1))
        object.__setattr__(self, "across", _check_across(self.across, self.cells_across))


@dataclass(frozen=True)
class FeedKind:
    """The kind of feed line of port-excitation.md Sec. 4.6 a.1 without the stack (the stack is
    compared separately by `deembed`): two ports with equal kinds share one calibration.

    Implements: AK-005f
    Decision: D106, D107

    width, cells_across, cell_length : as `FeedLine`
    length_cells : N, the resolved L in whole cells (integer >= 1; `feed_length`)
    z_p, z_g, s, r_0 : of the port (`FilamentPort`)
    across : as `FeedLine`. Offsets that are mirror images, and None against the equal offsets
             written out, are different kinds (Q399)
    Position and direction of the port are not part of it (lateral invariance). Hashable,
    compared with ==.

    Raises ValueError for: width or cell_length not a finite real number > 0; cells_across or
    length_cells not an integer >= 1; z_p or z_g not a finite real number, z_g >= z_p; s or r_0
    neither None nor a finite real number > 0; across as `FeedLine`.
    """

    width: float
    cells_across: int
    cell_length: float
    length_cells: int
    z_p: float
    z_g: float
    s: object = None
    r_0: object = None
    across: object = None

    def __post_init__(self):
        object.__setattr__(self, "width", _checks.positive("width", self.width))
        object.__setattr__(self, "cells_across",
                           _checks.integer("cells_across", self.cells_across, 1))
        object.__setattr__(self, "cell_length",
                           _checks.positive("cell_length", self.cell_length))
        object.__setattr__(self, "length_cells",
                           _checks.integer("length_cells", self.length_cells, 1))
        z_p = _checks.real("z_p", self.z_p)
        z_g = _checks.real("z_g", self.z_g)
        if not z_g < z_p:
            raise ValueError(f"a feed kind needs z_g < z_p, got z_g = {self.z_g!r}, "
                             f"z_p = {self.z_p!r}")
        object.__setattr__(self, "z_p", z_p)
        object.__setattr__(self, "z_g", z_g)
        for name in ("s", "r_0"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, _checks.positive(name, val))
        object.__setattr__(self, "across", _check_across(self.across, self.cells_across))


@dataclass(frozen=True)
class SocGeometry:
    """The SOC standard or a check line, built in the local frame (AK-005d).

    Implements: AK-005d

    mesh  : the `pymom.mom.Mesh` (strip along x, centred on y = 0 and x = 0, level z_p)
    ports : tuple of two `FilamentPort`, port 1 at x < 0, port 2 at x > 0, each at the centre
            of its end cell row
    cut   : tuple of (i, s_i) of the cut rooftops (`cut_rooftops`), the `cut` argument of
            `cut_current`; () for a check line
    """

    mesh: object
    ports: tuple
    cut: tuple


@dataclass(frozen=True)
class FeedLineCells:
    """A circuit port's feed line as `feed_line_cells` builds it (AK-005d).

    Implements: AK-005d

    cells : tuple of cells (x0, y0, x1, y1, z) in the global frame, along-index outer (from
            the line end to the reference plane), across-index inner (ascending coordinate)
    axis  : "x" or "y", the axis along the line
    plane : the coordinate of the reference plane on that axis, m
    end   : the coordinate of the line end on that axis, m

    Every lateral coordinate, the plane and the end lie on the grid `feed_line_cells` was given
    (Q299 (a), D114). Circuit cells that continue the line at the plane must use `plane`
    exactly as their side coordinate (N6): the comparison of a.4 is exact (`check_feed_line`),
    and a rooftop across the plane needs equal coordinates (`pymom.mom.Mesh`).
    """

    cells: tuple
    axis: str
    plane: float
    end: float


@dataclass(frozen=True)
class CalibrationPoint:
    """The calibration of one kind of feed line at one frequency (AK-005e).

    Implements: AK-005e
    Decision: D108

    freq       : the frequency, Hz
    box        : the `ErrorBox` of the standard (item b)
    z_std      : the standard's 2 x 2 filament Z' (complex NumPy array, Ohm)
    line_1, line_2 : `LineParameters` of the check lines (ell_1 = L, ell_2 = 2L)
    check_1, check_2 : `Deembedded` of the check lines (E at both ports, item e)
    self_check : the `SelfCheck` of the two lines (Q271 (a))
    half_wave  : tuple of str, the D108 reports
    reported   : sorted tuple of str: the `reported` of the three `PortImpedance`, the three
                 `MatrixResult` and, with metal data, the three `metal.CellImpedances`, prefixed
                 "standard: ", "check line 1: ", "check line 2: "
    settings   : the standard's `PortImpedance.settings` (D50)
    """

    freq: float
    box: object
    z_std: object
    line_1: object
    line_2: object
    check_1: object
    check_2: object
    self_check: object
    half_wave: tuple
    reported: tuple
    settings: object


@dataclass(frozen=True)
class Calibration:
    """The calibration of one kind of feed line over a sweep (AK-005e).

    Implements: AK-005e
    Decision: D106, D107, D111

    kind     : the `FeedKind`
    stack    : the `pymom.tl.Stack` it was computed on
    length   : L = length_cells * cell_length, m
    n_g      : the largest index of the layers, max Re sqrt(eps mu) (D106; uniaxial ones: D182)
    f_max    : the f_max of D106, Hz
    ell_1, ell_2 : L and 2 L, m (the check lines between the planes)
    points   : tuple of `CalibrationPoint`, ascending freq
    f_s      : the scale-check frequency (D111), Hz, or None without scale check
    scale_box : the `ErrorBox` of the standard at f_s, or None
    scale_error : scale_box.d - 1 (complex; reported, not judged, D24, D111), or None
    scale_reported : sorted tuple of str as `CalibrationPoint.reported`, prefix
                 "scale check: ", or ()
    feed_cells : the number of cells of port 1's feed area in the standard (D61)
    settings : the non-default user settings k_l, table_options, orders, z_s (D50; the number, the
               `metal.Metal` or the dict as given), "engine", and "grid" (the grid of the standard
               and the check lines) when it differs from `pymom.mom.GRID` (D114, Q299 (a))
    engine   : the way the matrices (`mom.MatrixResult`), the tables (`tables.KernelTable`) and the
               integrals of the port excitation (`pymom.ports.PortImpedance`) were
               made: "native" (the C++), or "python" if any of them, those of the scale check
               included, was made by the Python code, a table also in part
    engine_reason : why the first of those took Python without being asked to; else ""
    """

    kind: object
    stack: object
    length: float
    n_g: float
    f_max: float
    ell_1: float
    ell_2: float
    points: tuple
    f_s: object
    scale_box: object
    scale_error: object
    scale_reported: tuple
    feed_cells: int
    settings: dict
    engine: str = "python"
    engine_reason: str = ""


@dataclass(frozen=True)
class BandCalibration:
    """The calibration of one kind of feed line over a band (AK-005h), result of `calibrate_band`.

    Implements: AK-005h
    Decision: D146

    points : a `Calibration`: the first one, with the points of all calls, ascending in
             frequency (the nodes; for a direct result the output frequencies). Its scale-check
             fields are those of the first call, `engine` and `engine_reason` those of all calls
             together, also of nodes that were dropped
    band   : (f_1, f_F), the first and the last output frequency, Hz
    change : delta of the last doubling (port-excitation.md Sec. 4.6 item g 3), or None for a
             direct result, also after a doubling that was given up
    direct : bool: every output frequency calibrated directly, nothing interpolated

    The self-check (`CalibrationPoint.self_check`) and the half-wave reports (D108,
    `CalibrationPoint.half_wave`) exist at the nodes only.
    """

    points: object
    band: tuple
    change: object
    direct: bool

    def box(self, f):
        """The error box at the frequency f.

        Implements: AK-005h

        port-excitation.md Sec. 4.6 item g 2: at a node (or an output frequency of a direct
        result) the calibrated `ErrorBox` itself, its asymmetries included; between the nodes
        a, b, c, d by the polynomial through all nodes, the asymmetries None.

        f : one finite number > 0, Hz
        Returns an `ErrorBox`.

        Raises ValueError for f not a finite real number > 0; f outside the band (no
        extrapolation); f not one of the points of a direct result; an interpolated entry that
        is not finite.
        """
        f = _checks.positive("f", f)
        for point in self.points.points:
            if point.freq == f:
                return point.box
        if self.direct:
            raise ValueError(f"f = {f!r} Hz is not one of the calibrated frequencies: this "
                             "BandCalibration is direct, nothing is interpolated (Sec. 4.6 g 4)")
        if not self.band[0] <= f <= self.band[1]:
            raise ValueError(f"f = {f!r} Hz is outside the calibrated band {self.band[0]!r} to "
                             f"{self.band[1]!r} Hz (no extrapolation)")
        return _interpolated_box(self.points.points, f)


@dataclass(frozen=True)
class Deembedding:
    """Result of `deembed`: a circuit between the reference planes of its ports (AK-005f).

    Implements: AK-005f
    Decision: D60, D109

    freqs     : (F,) float NumPy array, Hz
    z_d, s_d  : (F, M, M) complex NumPy arrays: Z_D (Ohm) and S_D = s_matrix(Z_D, z0) (D60)
    z0        : the reference impedance, Ohm
    condition, asymmetry : (F,) float NumPy arrays, from `deembed_z` (reported, D24)
    kinds     : per port (tuple of length M), the `FeedKind` or None (no feed line)
    planes    : per port, the `FeedLineCells` or None
    coupling  : per port, the sorted tuple of the cell indices reported by `coupling_report`,
                or None
    d_c       : per port, the coupling distance d_c, m, or None
    reported  : tuple of str: "port <p>: feed line not continued beyond the reference plane"
                (N6), p the index into `ports`; then, with metal data, the reports of
                `metal.cell_impedances` for the circuit, each once
    settings  : the non-default user settings k_l, d_c_factor, table_options, orders, z_s (D50),
                and "grid" (the circuit mesh's grid) when it differs from `pymom.mom.GRID` (D114,
                Q299 (a))
    """

    freqs: np.ndarray
    z_d: np.ndarray
    s_d: np.ndarray
    z0: float
    condition: np.ndarray
    asymmetry: np.ndarray
    kinds: tuple
    planes: tuple
    coupling: tuple
    d_c: tuple
    reported: tuple
    settings: dict


# ======================================================== WP-07e-1b: private helpers


def _check_feed(feed):
    """Raise ValueError unless `feed` is a `FeedLine`. Serves `feed_line_cells`,
    `check_feed_line`, `coupling_report`, `feed_length`, `feed_kind`, `calibrate`, `deembed`."""
    if not isinstance(feed, FeedLine):
        raise ValueError(f"feed must be a pymom.deembed.FeedLine, got {feed!r}")


def _check_kind(kind):
    """Raise ValueError unless `kind` is a `FeedKind`. Serves `standard_mesh`,
    `check_line_mesh`, `scale_frequency`."""
    if not isinstance(kind, FeedKind):
        raise ValueError(f"kind must be a pymom.deembed.FeedKind, got {kind!r}")


def _n_g(stack):
    """n_g = max over `stack.layers` of Re sqrt(eps mu), in uniaxial layers of the three products
    of D182 (`greens._index`; D106: all layers of the stack, not only those touching the level).
    Raises ValueError for stack not a `tl.Stack`, n_g <= 0.
    Serves `feed_length`, `feed_kind`, `scale_frequency`, `calibrate`, `deembed`."""
    if not isinstance(stack, tl.Stack):
        raise ValueError(f"stack must be a pymom.tl.Stack, got {stack!r}")
    index = greens._index(stack)
    if not index > 0.0:
        raise ValueError(f"n_g = max Re sqrt(eps mu) = {index!r} <= 0: lambda_g of D106 "
                         "is undefined for this stack")
    return index


def _floor_snap(ratio):
    """floor of a ratio > 0 by D112: m = round(ratio) if |ratio - m| <= WHOLE_CELL_SNAP *
    ratio, else math.floor(ratio). Serves `feed_length` (N_106)."""
    m = round(ratio)
    if abs(ratio - m) <= WHOLE_CELL_SNAP * ratio:
        return m
    return math.floor(ratio)


def _ceil_snap(ratio):
    """ceil of a ratio > 0 by D112: m = round(ratio) if |ratio - m| <= WHOLE_CELL_SNAP *
    ratio, else math.ceil(ratio). Serves `feed_length` (N_min)."""
    m = round(ratio)
    if abs(ratio - m) <= WHOLE_CELL_SNAP * ratio:
        return m
    return math.ceil(ratio)


def _same_stack(a, b):
    """True iff the stacks a and b are equal by value: `layers`, `heights`, `bottom`, `top`,
    `ground` (`tl.Stack` has no __eq__); False if b is not a `tl.Stack`. Serves `deembed` (I1)."""
    if not isinstance(b, tl.Stack):
        return False
    return (a.layers == b.layers and a.heights == b.heights and a.bottom == b.bottom
            and a.top == b.top and a.ground == b.ground)


def _check_freqs(freqs):
    """`freqs` checked: a 1-D sequence or array of F >= 1 finite real numbers > 0, strictly
    increasing; returned as a tuple of float. Serves `calibrate`, `calibrate_band`, `deembed`."""
    if isinstance(freqs, (str, bytes)):
        raise ValueError(f"freqs must be a sequence of frequencies, got {freqs!r}")
    try:
        items = tuple(freqs)
    except TypeError:
        raise ValueError(f"freqs must be a sequence of frequencies, got {freqs!r}") from None
    if not items:
        raise ValueError("freqs must hold at least one frequency")
    values = tuple(_checks.positive(f"freqs[{i}]", f) for i, f in enumerate(items))
    for i in range(1, len(values)):
        if not values[i] > values[i - 1]:
            raise ValueError(f"freqs must be strictly increasing, got freqs[{i - 1}] = "
                             f"{values[i - 1]!r}, freqs[{i}] = {values[i]!r}")
    return values


def _check_f_max(f_max, freqs):
    """f_max checked: None (max(freqs) returned) or a finite real number > 0 that is >=
    max(freqs). Serves `calibrate`, `deembed`."""
    if f_max is None:
        return max(freqs)
    f_max = _checks.positive("f_max", f_max)
    if f_max < max(freqs):
        raise ValueError(f"f_max = {f_max!r} is below the largest frequency {max(freqs)!r}")
    return f_max


def _check_mapping(name, value):
    """`value` checked: None or a dict (a Mapping); returned as a new dict ({} for None). The
    entries are checked by `mom.mesh_kernels` / `tables.kernel_table` (table_options) and
    `mom.z_matrix` (orders). Serves `calibrate`, `deembed`."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be None or a dict, got {value!r}")
    return dict(value)


def _no_engine(table_options):
    """ValueError for "engine" among the checked table options: it is an argument of the call
    itself. Serves `calibrate`, `calibrate_band` and `pymom.refine.refine_circuit`."""
    if "engine" in table_options:
        raise ValueError("table_options: 'engine' is an argument of the call itself, not an option")


def _settings(k_l, table_options, orders, z_s, d_c_factor=None, engine="auto"):
    """The non-default user settings (D50, WP-07e-1b Sec. 4.1): k_l != K_L, d_c_factor !=
    D_C_FACTOR (when given), table_options and orders not None and not {}, z_s not the number 0,
    engine (of `calibrate`) not "auto"; values as given. An explicit option equal to the library
    default (e.g. table_options={"tau_tab": <the default>}) counts as given: it is recorded, and
    `deembed` compares the dicts as given, so calibration and circuit must pass the options in the
    same form. Serves `calibrate`, `deembed`."""
    settings = {}
    if k_l != K_L:
        settings["k_l"] = k_l
    if d_c_factor is not None and d_c_factor != D_C_FACTOR:
        settings["d_c_factor"] = d_c_factor
    if table_options:
        settings["table_options"] = dict(table_options)
    if orders:
        settings["orders"] = dict(orders)
    if not (isinstance(z_s, numbers.Number) and z_s == 0):
        settings["z_s"] = z_s
    if engine != "auto":
        settings["engine"] = engine
    return settings


def _identity_box():
    """The identity box a = d = 1, b = c = 0 of a port without feed line (Q286 (a)). Serves
    `deembed`."""
    return ErrorBox(1 + 0j, 0j, 0j, 1 + 0j, None, None)


def _near_multiple(x):
    """n = round(x) if n >= 1 and |x - n| <= HALF_WAVE_BAND (D108), else None. Serves
    `calibrate` through `_half_wave_report`."""
    n = round(x)
    if n >= 1 and abs(x - n) <= HALF_WAVE_BAND:
        return n
    return None


def _half_wave_report(line_1, line_2, ell_1, ell_2, length):
    """The D108 reports of one calibration point: for each check line k in order,
    "check line k: line parameters unavailable", or with x = Im gamma_k ell_k / pi near a
    multiple n >= 1, "check line k: Im γℓ = x π near n π"; then the standard with beta = Im
    gamma of line 1 (of line 2 if line 1 is unavailable; nothing if both are), x = 2 beta L /
    pi: "standard: 2βL = x π near n π" (x to three decimals). Serves `calibrate`."""
    found = []
    for k, line, ell in ((1, line_1, ell_1), (2, line_2, ell_2)):
        if not line.available:
            found.append(f"check line {k}: line parameters unavailable")
            continue
        x = line.gamma.imag * ell / math.pi
        n = _near_multiple(x)
        if n is not None:
            found.append(f"check line {k}: Im γℓ = {x:.3f} π near {n} π")
    source = line_1 if line_1.available else (line_2 if line_2.available else None)
    if source is not None:
        beta = source.gamma.imag
        x = 2 * beta * length / math.pi
        n = _near_multiple(x)
        if n is not None:
            found.append(f"standard: 2βL = {x:.3f} π near {n} π")
    return tuple(found)


def _prefixed(prefix, *results):
    """The `reported` strings of the given results, each prefixed. Serves `calibrate`."""
    return [prefix + text for result in results for text in result.reported]


def _table_ways(kernels, port_tables):
    """(engine, engine_reason) of every table of the two dicts, for `mom._engine_of`. Serves
    `calibrate`."""
    return [(table.engine, table.engine_reason)
            for table in (*kernels.values(), *port_tables.values())]


def _solve_two_port(geometry, kernels, port_tables, stack, omega, z_s, orders, engine="auto"):
    """The one internal solve of a standard or a check line (Q272; WP-08's even/odd route
    replaces it): `mom.z_matrix` on the geometry's mesh, then `pymom.ports.port_impedance` with
    its two ports. Returns (PortImpedance, MatrixResult). Serves `calibrate`."""
    matrix = mom.z_matrix(geometry.mesh, kernels, stack, omega, z_s=z_s, orders=orders,
                          engine=engine)
    impedance = pymom_ports.port_impedance(geometry.mesh, geometry.ports, matrix, kernels,
                                           port_tables, stack, omega, engine=engine)
    return impedance, matrix


def _line_geometry(kind, n, with_cut, grid):
    """The straight line of n cells along x in the local frame (AK-005d): x_k = (2 k - n) half,
    y_j = (2 j - n_perp) across, or kind.across[j] when the kind has offsets (Q399), cells
    along-index outer, the mesh on `grid` steps per metre
    (`mom.Mesh(cells, grid=grid)`, which puts the coordinates on the grid, Q299 (a)); ports at
    -+((n - 1) half), y = 0 (cell interiors, not put on the grid). Serves `standard_mesh`,
    `check_line_mesh`."""
    half = kind.cell_length / 2
    across = kind.width / (2 * kind.cells_across)
    xs = [(2 * k - n) * half for k in range(n + 1)]
    ys = [(2 * j - kind.cells_across) * across for j in range(kind.cells_across + 1)]
    if kind.across is not None:
        ys = kind.across
    cells = [(xs[k], ys[j], xs[k + 1], ys[j + 1], kind.z_p)
             for k in range(n) for j in range(kind.cells_across)]
    mesh = mom.Mesh(cells, grid=grid)
    offset = (n - 1) * half
    line_ports = (FilamentPort(-offset, 0.0, kind.z_p, kind.z_g, kind.s, kind.r_0),
                  FilamentPort(offset, 0.0, kind.z_p, kind.z_g, kind.s, kind.r_0))
    cut = cut_rooftops(mesh) if with_cut else ()
    return SocGeometry(mesh, line_ports, cut)


def _uv(cell, axis):
    """(u0, v0, u1, v1) of a cell: u along the axis of a line, v across. Serves
    `coupling_report`, `deembed`."""
    if axis == "x":
        return cell[0], cell[1], cell[2], cell[3]
    return cell[1], cell[0], cell[3], cell[2]


def _beyond(cell, axis, sigma, plane):
    """True iff the cell lies entirely beyond the reference plane (sigma = +1: u0 >= plane;
    sigma = -1: u1 <= plane). Serves `coupling_report`, `deembed`."""
    u0, _, u1, _ = _uv(cell, axis)
    return u0 >= plane if sigma > 0 else u1 <= plane


# ================================================================ WP-07e-1b: geometry


def feed_line_cells(feed, n_cells, *, grid=mom.GRID):
    """The circuit's feed line of a port from the line end to the reference plane.

    Implements: AK-005d
    Decision: D114

    port-excitation.md Sec. 4.6 a.4, "Input" (Q280 (a), Q288 (a)): half = cell_length / 2,
    across = width / (2 n_perp), sigma = +1 for "+x"/"+y", -1 for "-x"/"-y". For a line along x
    cell (k, j), 0 <= k < n_cells, 0 <= j < n_perp: x between x_p + sigma ((2 k - 1) half) and
    x_p + sigma ((2 k + 1) half) (min, max), y between y_p + (2 j - n_perp) across and
    y_p + (2 j + 2 - n_perp) across, z = z_p; along y the same with x and y exchanged. With the
    offsets v_0 < ... < v_n_perp of `feed.across` (Q399) y between y_p + v_j and y_p + v_(j+1).
    plane = x_p + sigma ((2 n_cells - 1) half), end = x_p - sigma half (resp. y). Every computed
    u0, u1, v0, v1, the plane and the end are then put on the grid (`mom._on_grid`: round(v
    grid) / grid, ties to even; Q299 (a), D114), as `pymom.mom.Mesh` puts the cells; z is not.

    feed    : `FeedLine`
    n_cells : N, the number of rows (integer >= 1)
    grid    : the grid in steps per metre (an integer 1 ... 2**53; default `pymom.mom.GRID`):
              the grid of the mesh the feed line is compared with
    Returns a `FeedLineCells`.

    Raises ValueError for feed not a `FeedLine`; n_cells not an integer >= 1; grid not an
    integer 1 ... 2**53 (`mom._check_grid`); a coordinate beyond the grid range (|v grid| >=
    2**51, `mom._on_grid`).
    """
    _check_feed(feed)
    n_rows = _checks.integer("n_cells", n_cells, 1)
    grid = mom._check_grid(grid)

    def on_grid(name, v):
        return mom._on_grid(f"feed line {name}", v, grid)[1]

    half = feed.cell_length / 2
    n_across = feed.cells_across
    across = feed.width / (2 * n_across)
    sigma = 1.0 if feed.direction[0] == "+" else -1.0
    axis = feed.direction[1]
    if axis == "x":
        u_p, v_p = feed.port.x, feed.port.y
    else:
        u_p, v_p = feed.port.y, feed.port.x
    z = feed.port.z_p
    cells = []
    for k in range(n_rows):
        first = u_p + sigma * ((2 * k - 1) * half)
        second = u_p + sigma * ((2 * k + 1) * half)
        u0, u1 = min(first, second), max(first, second)
        u0, u1 = on_grid(f"row {k} u0", u0), on_grid(f"row {k} u1", u1)
        for j in range(n_across):
            v0 = v_p + (2 * j - n_across) * across
            v1 = v_p + (2 * j + 2 - n_across) * across
            if feed.across is not None:
                v0, v1 = v_p + feed.across[j], v_p + feed.across[j + 1]
            v0, v1 = on_grid(f"cell ({k}, {j}) v0", v0), on_grid(f"cell ({k}, {j}) v1", v1)
            cells.append((u0, v0, u1, v1, z) if axis == "x" else (v0, u0, v1, u1, z))
    plane = on_grid("plane", u_p + sigma * ((2 * n_rows - 1) * half))
    end = on_grid("end", u_p - sigma * half)
    return FeedLineCells(tuple(cells), axis, plane, end)


def cut_rooftops(mesh):
    """The cut of a standard: the rooftops across x = 0 and their signs.

    Implements: AK-005d

    port-excitation.md Sec. 4.6 item b (Q241): the rooftops i of `mesh.rooftops` with axis "x"
    whose common side lies on x = 0 (`mesh.cells[plus][2] == 0.0`), in index order; s_i = +1 if
    the cell S_i^+ lies in the port-2 half (its x0 >= 0.0), else -1 (from the geometry, not
    D42's global rule). y-directed rooftops that touch x = 0 are never members.

    mesh : `pymom.mom.Mesh`
    Returns a tuple of (i, s_i), the `cut` argument of `cut_current`.

    Raises ValueError for mesh not a `Mesh`.
    """
    mom._check_mesh(mesh)
    members = []
    for i, (plus, _, axis) in enumerate(mesh.rooftops):
        if axis == "x" and mesh.cells[plus][2] == 0.0:
            sign = 1 if mesh.cells[plus][0] >= 0.0 else -1
            members.append((i, sign))
    return tuple(members)


def standard_mesh(kind, *, grid=mom.GRID):
    """The SOC standard of a kind of feed line: the plain 2L line in the local frame.

    Implements: AK-005d
    Decision: D114

    port-excitation.md Sec. 4.6 a.1-a.3, item b: n = 2 N cells along (N = kind.length_cells),
    x_k = (2 k - n) half, y_j = (2 j - n_perp) across (half = cell_length / 2, across = width /
    (2 n_perp)) or, when the kind has offsets, y_j = kind.across[j] (Q399), z = z_p, cells
    along-index outer, the mesh on `grid` (`mom.Mesh(cells, grid=grid)`, Q299 (a)); ports
    `FilamentPort(-+((n - 1) half), 0.0, z_p, z_g, s, r_0)`
    (port 1 at x < 0); the cut by `cut_rooftops`. The halves are exact mirrors (a.2; ties to
    even keep the mirror on the grid), also with offsets that are not symmetric about y = 0.

    kind : `FeedKind`
    grid : the grid in steps per metre (an integer 1 ... 2**53; default `pymom.mom.GRID`)
    Returns a `SocGeometry`.

    Raises ValueError for kind not a `FeedKind`; grid not an integer 1 ... 2**53
    (`mom._check_grid`); the refusals of `pymom.mom.Mesh` (a cell beyond the grid range or
    degenerate on the grid).
    """
    _check_kind(kind)
    grid = mom._check_grid(grid)
    return _line_geometry(kind, 2 * kind.length_cells, True, grid)


def check_line_mesh(kind, k, *, grid=mom.GRID):
    """Check line k of a kind of feed line: k N cells between the reference planes.

    Implements: AK-005d
    Decision: D114

    port-excitation.md Sec. 4.6 item f (Q271 (a)): n = (k + 2) N cells along, by the rule of
    `standard_mesh` (the mesh on `grid`), centred on x = 0; cut = ().

    kind : `FeedKind`
    k    : 1 or 2 (ell_1 = L, ell_2 = 2 L)
    grid : the grid in steps per metre (an integer 1 ... 2**53; default `pymom.mom.GRID`)
    Returns a `SocGeometry`.

    Raises ValueError for kind not a `FeedKind`; k not the integer 1 or 2; grid not an integer
    1 ... 2**53 (`mom._check_grid`); the refusals of `pymom.mom.Mesh` (a cell beyond the grid
    range or degenerate on the grid).
    """
    _check_kind(kind)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k not in (1, 2):
        raise ValueError(f"k must be the integer 1 or 2 (the check line), got {k!r}")
    grid = mom._check_grid(grid)
    return _line_geometry(kind, (int(k) + 2) * kind.length_cells, False, grid)


# ============================================================ WP-07e-1b: calibration


def feed_length(feed, stack, f_max, *, k_l=K_L):
    """The calibration length N in whole cells of a port's feed line.

    Implements: AK-005e
    Decision: D106, D107, D112, D182

    port-excitation.md Sec. 4.6 D106, D107, D112: n_g = max over the layers of Re sqrt(eps
    mu) (uniaxial ones: the largest of Re sqrt(eps_t mu_t), Re sqrt(eps_z mu_t),
    Re sqrt(eps_t mu_z); D182); lambda_g = C_0 / (f_max n_g); N_106 = floor(lambda_g / (L_FRACTION
    Delta)); N_min =
    ceil(k_l max(h, W) / Delta), h = z_p - z_g, computed as `k_l * max(h, width) /
    cell_length`; floor and ceil by D112 (a ratio within WHOLE_CELL_SNAP of an integer,
    relative, counts as that integer). N = length_cells if given (refused below N_min), else
    max(N_106, N_min).

    feed  : `FeedLine`
    stack : `pymom.tl.Stack` (isotropic or uniaxial layers)
    f_max : the top frequency of the sweep, Hz (> 0)
    k_l   : the factor of L_min (> 0; default K_L, D107)
    Returns N (int >= 1).

    Raises ValueError for feed not a `FeedLine`; stack not a `tl.Stack`, n_g <= 0; f_max or k_l not
    a finite real number > 0; a needed ratio that is not finite
    (lambda_g / (L_FRACTION Delta) only without length_cells);
    length_cells < N_min (the message names both).
    """
    _check_feed(feed)
    n_g = _n_g(stack)
    f_max = _checks.positive("f_max", f_max)
    k_l = _checks.positive("k_l", k_l)
    h = feed.port.z_p - feed.port.z_g
    lambda_g = C_0 / (f_max * n_g)
    ratio_106 = lambda_g / (L_FRACTION * feed.cell_length)
    ratio_min = k_l * max(h, feed.width) / feed.cell_length
    needed = [("k_l max(h, W) / Delta", ratio_min)]
    if feed.length_cells is None:
        needed.insert(0, ("lambda_g / (L_FRACTION Delta)", ratio_106))
    for name, ratio in needed:
        if not math.isfinite(ratio):
            raise ValueError(f"the ratio {name} of D106/D107 is not finite: {ratio!r}")
    n_min = _ceil_snap(ratio_min)
    if feed.length_cells is not None:
        if feed.length_cells < n_min:
            raise ValueError(f"length_cells = {feed.length_cells!r} is below N_min = {n_min!r} "
                             "(L_min = k_l max(h, W), D107)")
        return feed.length_cells
    return max(_floor_snap(ratio_106), n_min)


def feed_kind(feed, stack, f_max, *, k_l=K_L):
    """The kind of a port's feed line with its resolved length.

    Implements: AK-005f
    Decision: D106, D107, D112

    port-excitation.md Sec. 4.6 a.1: `FeedKind(width, cells_across, cell_length, N, z_p, z_g,
    s, r_0, across)` with N = `feed_length(feed, stack, f_max, k_l=k_l)`.

    Returns a `FeedKind`. Raises ValueError as `feed_length`.
    """
    n_cells = feed_length(feed, stack, f_max, k_l=k_l)
    port = feed.port
    return FeedKind(feed.width, feed.cells_across, feed.cell_length, n_cells, port.z_p,
                    port.z_g, port.s, port.r_0, feed.across)


def scale_frequency(kind, stack):
    """The scale-check frequency f_s of a kind of feed line.

    Implements: AK-005e
    Decision: D111

    port-excitation.md Sec. 4.6 item f, D111: beta_g L = SCALE_BETA_L with beta_g = k_0 n_g:
    f_s = SCALE_BETA_L * C_0 / (2 * math.pi * length * n_g), length = length_cells *
    cell_length (in these operation orders), n_g as `feed_length`.

    kind  : `FeedKind`
    stack : `pymom.tl.Stack` (isotropic or uniaxial layers)
    Returns f_s, Hz.

    Raises ValueError for kind not a `FeedKind`; stack as `feed_length`.
    """
    _check_kind(kind)
    n_g = _n_g(stack)
    length = kind.length_cells * kind.cell_length
    return SCALE_BETA_L * C_0 / (2 * math.pi * length * n_g)


def calibrate(feed, stack, freqs, *, f_max=None, k_l=K_L, table_options=None, orders=None,
              z_s=0, scale_check=True, grid=mom.GRID, engine="auto"):
    """The SOC calibration of one kind of feed line over a sweep.

    Implements: AK-005e, AS-071b
    Decision: D24, D106, D107, D108, D111, D112, D114, D155, D164

    port-excitation.md Sec. 4.6 items b-f (WP-07e-1b Sec. 4.5): the kind (`feed_kind`, f_max =
    max(freqs) if None); the standard and the check lines of k = 1, 2 (`standard_mesh`,
    `check_line_mesh`), built once, on `grid` (Q299 (a): the grid of the circuit mesh the
    calibration will serve; `deembed` refuses it on another grid). With `scale_check` first
    the standard at f_s (`scale_frequency`): its tables (`mom.mesh_kernels` on the standard,
    `pymom.ports.port_kernels`), the solve, the box, and d - 1 (reported, not judged; D24,
    D111). Then per frequency, ascending: one set of tables built on check line 2 and reused
    for the standard and check line 1 (a table with a larger rho_max serves); the three solves;
    the box `error_box(Z', cut_current(X, cut))`; check line k de-embedded with E at both
    ports (item e) and its `line_parameters(Z_D, ell_k, k0, beta_max=k0 * n_g)` (Q282 (a),
    omega = 2 * math.pi * f, k0 = omega / C_0); `self_check`; the D108 reports.

    As a guide (item f, [R]): delta_gamma and delta_Z are meaningful above about beta ell_1 =
    0.3; beta ell_1 is reported with them (`SelfCheck.beta_ell_1`), not judged. When a sweep is
    calibrated in pieces, pass the same f_max to `calibrate` and `deembed` (N7): L depends on
    f_max.

    feed          : `FeedLine` of a port (its length_cells, if given, overrides D106)
    stack         : `pymom.tl.Stack` (isotropic or uniaxial layers, a bottom `pec` or metal plane at
                    the port's z_g)
    freqs         : the frequencies, Hz, finite, > 0, strictly increasing, F >= 1
    f_max         : the f_max of D106 (>= max(freqs)), or None for max(freqs)
    k_l           : the factor of L_min (D107; default K_L)
    table_options : None or a dict of `mom.mesh_kernels` options (tau_tab, ...)
    orders        : None or a dict of orders (`mom.z_matrix`)
    z_s           : the metal of the feed line (metal-loss.md Sec. 6): a `pymom.metal.Metal`, or a
                    dict level (m) -> `Metal` with a key for the port's level z_p (others allowed):
                    Z_s of every cell at each frequency (`metal.cell_impedances`), at f_s in the
                    scale check. Or one surface impedance for all cells and frequencies. A per-cell
                    z_s is refused (I6: the standard and the check lines have their own cells)
    scale_check   : bool, solve the standard at f_s (D111)
    grid          : the grid of the meshes in steps per metre (an integer 1 ... 2**53; default
                    `pymom.mom.GRID`, D114); recorded as settings["grid"] when not the default
    engine        : the way every matrix is made, as `mom.z_matrix`, every table, as
                    `mom.mesh_kernels`, and every port excitation, as `pymom.ports.port_impedance`:
                    "auto" (the C++ where it can be used), "native" or "python";
                    the way taken in `Calibration.engine`.
                    `deembed` does not compare it with that of the circuit: the ways agree (D164)
    Returns a `Calibration`.

    Raises ValueError, before any table: an unknown engine; the refusals of `feed_length`; freqs not
    finite, > 0, strictly increasing or empty; f_max not positive or below max(freqs); table_options
    or orders neither None nor a dict, or "engine" in table_options; z_s not one finite number with
    Re z_s >= 0, a `metal.Metal` or a dict of them with one for the port's level; scale_check not a
    bool; grid not an integer 1 ... 2**53 (`mom._check_grid`); stack.bottom neither "pec" nor
    "metal", or the port's z_g not `stack.heights[0]` (Q210 (a)). The values of table_options and
    orders are checked by `mom.mesh_kernels` and `mom.z_matrix` (their messages passed on); the
    errors of the solves and of the algebra are passed on.
    """
    mom._check_engine(engine)
    freqs = _check_freqs(freqs)
    f_max = _check_f_max(f_max, freqs)
    k_l = _checks.positive("k_l", k_l)
    options = _check_mapping("table_options", table_options)
    _no_engine(options)
    order_options = _check_mapping("orders", orders)
    if not isinstance(scale_check, bool):
        raise ValueError(f"scale_check must be a bool, got {scale_check!r}")
    grid = mom._check_grid(grid)
    kind = feed_kind(feed, stack, f_max, k_l=k_l)
    z_s = metal._check_z_s(z_s, (kind.z_p,), grid)
    if not (stack.bottom in ("pec", "metal") and feed.port.z_g == stack.heights[0]):
        raise ValueError(f"the port's z_g = {feed.port.z_g!r} is not on the bottom pec plane or "
                         "bottom metal plane of the stack (Q210 (a), port-excitation.md Sec. 4.5)")
    n_g = _n_g(stack)
    length = kind.length_cells * kind.cell_length
    ell_1 = length
    ell_2 = 2 * length
    standard = standard_mesh(kind, grid=grid)
    short = check_line_mesh(kind, 1, grid=grid)
    long = check_line_mesh(kind, 2, grid=grid)
    feed_cells = None

    f_s = scale_box = scale_error = None
    scale_reported = ()
    made = []  # engine, engine_reason of the tables, `MatrixResult`s and `PortImpedance`s as made
    if scale_check:
        f_s = scale_frequency(kind, stack)
        omega_s = 2 * math.pi * f_s
        kernels_s = mom.mesh_kernels(standard.mesh, stack, omega_s, engine=engine, **options)
        port_tables_s = pymom_ports.port_kernels(standard.mesh, standard.ports, kernels_s, stack,
                                                 omega_s, engine=engine)
        made.extend(_table_ways(kernels_s, port_tables_s))
        loss_s = metal._at(standard.mesh, z_s, omega_s)
        pz_s, mr_s = _solve_two_port(standard, kernels_s, port_tables_s, stack, omega_s,
                                     loss_s.values, orders, engine)
        made.extend((one.engine, one.engine_reason) for one in (mr_s, pz_s))
        feed_cells = len(pz_s.feed_cells[0])
        scale_box = error_box(pz_s.z, cut_current(pz_s.x, standard.cut))
        scale_error = scale_box.d - 1
        scale_reported = tuple(sorted(_prefixed("scale check: ", pz_s, mr_s, loss_s)))

    points = []
    for f in freqs:
        omega = 2 * math.pi * f
        k0 = omega / C_0
        kernels = mom.mesh_kernels(long.mesh, stack, omega, engine=engine, **options)
        port_tables = pymom_ports.port_kernels(long.mesh, long.ports, kernels, stack, omega,
                                               engine=engine)
        made.extend(_table_ways(kernels, port_tables))
        loss_std, loss_1, loss_2 = (metal._at(line.mesh, z_s, omega)
                                    for line in (standard, short, long))
        pz_std, mr_std = _solve_two_port(standard, kernels, port_tables, stack, omega,
                                         loss_std.values, orders, engine)
        pz_1, mr_1 = _solve_two_port(short, kernels, port_tables, stack, omega, loss_1.values,
                                     orders, engine)
        pz_2, mr_2 = _solve_two_port(long, kernels, port_tables, stack, omega, loss_2.values,
                                     orders, engine)
        made.extend((one.engine, one.engine_reason)
                    for one in (mr_std, pz_std, mr_1, pz_1, mr_2, pz_2))
        if feed_cells is None:
            feed_cells = len(pz_std.feed_cells[0])
        box = error_box(pz_std.z, cut_current(pz_std.x, standard.cut))
        check_1 = deembed_z(pz_1.z, [box, box])
        check_2 = deembed_z(pz_2.z, [box, box])
        line_1 = line_parameters(check_1.z_d, ell_1, k0, beta_max=k0 * n_g)
        line_2 = line_parameters(check_2.z_d, ell_2, k0, beta_max=k0 * n_g)
        checked = self_check(line_1, ell_1, line_2, ell_2)
        half_wave = _half_wave_report(line_1, line_2, ell_1, ell_2, length)
        reported = (_prefixed("standard: ", pz_std, mr_std, loss_std)
                    + _prefixed("check line 1: ", pz_1, mr_1, loss_1)
                    + _prefixed("check line 2: ", pz_2, mr_2, loss_2))
        points.append(CalibrationPoint(f, box, pz_std.z, line_1, line_2, check_1, check_2,
                                       checked, half_wave, tuple(sorted(reported)),
                                       pz_std.settings))
    settings = _settings(k_l, options, order_options, z_s, engine=engine)
    if grid != mom.GRID:
        settings["grid"] = grid
    return Calibration(kind, stack, length, n_g, f_max, ell_1, ell_2, tuple(points), f_s,
                       scale_box, scale_error, scale_reported, feed_cells, settings,
                       *mom._engine_of(made))


# ============================================================ WP-08b-2: calibration over a band


def _band_nodes(f_1, f_last, count):
    """The `count` = n + 1 nodes on [f_1, f_last] (Sec. 4.6 item g 1): x_j = (f_1 + f_last)/2 -
    (f_last - f_1)/2 cos(pi j / n), the ends the given values themselves. Raises ValueError if
    they are not strictly increasing (a band of a few units in the last place). Serves
    `calibrate_band`."""
    n = count - 1
    centre = (f_1 + f_last) / 2
    half = (f_last - f_1) / 2
    inner = [centre - half * math.cos(math.pi * j / n) for j in range(1, n)]
    nodes = (f_1, *inner, f_last)
    if not all(a < b for a, b in zip(nodes, nodes[1:])):
        raise ValueError(f"the band {f_1!r} to {f_last!r} Hz is too narrow for {count} different "
                         "nodes in floating point")
    return nodes


def _interpolated_box(points, f):
    """a, b, c, d at f by the polynomial through all `points` (Sec. 4.6 item g 2, AD-126a):
    q(f) = sum_m L_m(f) q(x_m), L_m(f) = prod_{k != m} (f - x_k)/(x_m - x_k); asymmetries None.
    f is no node. Serves `BandCalibration.box`, `calibrate_band`."""
    xs = [point.freq for point in points]
    a = b = c = d = 0j
    for m, point in enumerate(points):
        weight = 1.0
        for k, x_k in enumerate(xs):
            if k != m:
                weight *= (f - x_k) / (xs[m] - x_k)
        a += weight * point.box.a
        b += weight * point.box.b
        c += weight * point.box.c
        d += weight * point.box.d
    _finite_box(f"error box interpolated at f = {f!r} Hz", a, b, c, d)
    return ErrorBox(a, b, c, d, None, None)


def _band_change(old, new):
    """delta of a doubling (Sec. 4.6 item g 3): the largest |old interpolation - new value| at
    the new nodes, each of a, b, c, d relative to its largest modulus over all nodes of the new
    set (old and new); 0 for an entry that is 0 at all of them. Serves `calibrate_band`."""
    change = 0.0
    guesses = [_interpolated_box(old, point.freq) for point in new]
    for name in ("a", "b", "c", "d"):
        largest = max(_modulus(getattr(point.box, name)) for point in (*old, *new))
        if largest == 0.0:
            continue
        for guess, point in zip(guesses, new):
            difference = _modulus(getattr(guess, name) - getattr(point.box, name))
            change = max(change, difference / largest)
    return change


def calibrate_band(feed, stack, freqs, *, f_max=None, k_l=K_L, table_options=None, orders=None,
                   z_s=0, grid=mom.GRID, engine="auto"):
    """The SOC calibration of one kind of feed line over a band, from a few frequencies.

    Implements: AK-005h
    Decision: D146, D164

    port-excitation.md Sec. 4.6 item g. The feed line is short and has no resonance in the band,
    so its error box is a smooth function of f. It is calibrated (`calibrate`) at CAL_NODES[0]
    nodes on [f_1, f_F], the first and the last of `freqs`, and the nodes are doubled until the
    interpolated box changes by at most CAL_CHANGE at the new nodes (`BandCalibration.change`);
    a doubling calibrates the new nodes only. The error left is about change**2 or, if larger,
    the noise of the tables.

    Direct instead, every output frequency calibrated and nothing interpolated: with at most
    CAL_NODES[1] output frequencies, and when a doubling fails and the next set would have at
    least as many nodes as there are output frequencies (those that are nodes already are kept,
    the other nodes dropped).

    Every call of `calibrate` gets the same f_max (the length L depends on it) and the same k_l,
    table_options, orders, z_s, grid and engine; metal data as z_s are taken at every node; the
    scale check (D111) runs in the first one only. Pass the same f_max to `deembed`.

    feed  : as `calibrate`
    stack : as `calibrate`; its material values do not depend on the frequency
    freqs : the output frequencies, Hz, finite, > 0, strictly increasing, F >= 1
    f_max : as `calibrate`, None for f_F
    k_l, table_options, orders, z_s, grid, engine : as `calibrate`
    Returns a `BandCalibration`.

    Raises ValueError: an unknown engine; freqs as `calibrate`; the refusals of `calibrate`; a
    change above CAL_CHANGE at CAL_NODES[-1] nodes (the message names the change and the band); a
    band too narrow for the nodes in floating point; an interpolated entry that is not finite.
    """
    mom._check_engine(engine)
    freqs = _check_freqs(freqs)
    f_1, f_last = freqs[0], freqs[-1]
    band = (f_1, f_last)
    f_max = f_last if f_max is None else f_max
    passed = {"f_max": f_max, "k_l": k_l, "table_options": table_options, "orders": orders,
              "z_s": z_s, "grid": grid, "engine": engine}
    if len(freqs) <= CAL_NODES[1]:
        return BandCalibration(calibrate(feed, stack, freqs, scale_check=True, **passed), band,
                               None, True)

    first = calibrate(feed, stack, _band_nodes(f_1, f_last, CAL_NODES[0]), scale_check=True,
                      **passed)
    points = first.points
    ways = [(first.engine, first.engine_reason)]  # of all calls, in their order

    def all_calls(points):
        """`first` with these points and the way of all calls. Serves `calibrate_band`."""
        engine, reason = mom._engine_of(ways)
        return replace(first, points=points, engine=engine, engine_reason=reason)

    for step in range(1, len(CAL_NODES)):
        odd = _band_nodes(f_1, f_last, CAL_NODES[step])[1::2]
        more = calibrate(feed, stack, odd, scale_check=False, **passed)
        ways.append((more.engine, more.engine_reason))
        new = more.points
        change = _band_change(points, new)
        points = tuple(sorted(points + new, key=lambda point: point.freq))
        if change <= CAL_CHANGE:
            return BandCalibration(all_calls(points), band, change, False)
        if step + 1 < len(CAL_NODES) and CAL_NODES[step + 1] >= len(freqs):
            known = {point.freq: point for point in points}
            rest = tuple(f for f in freqs if f not in known)
            more = calibrate(feed, stack, rest, scale_check=False, **passed)
            ways.append((more.engine, more.engine_reason))
            for point in more.points:
                known[point.freq] = point
            points = tuple(known[f] for f in freqs)
            return BandCalibration(all_calls(points), band, None, True)
    raise ValueError(f"the error box of the feed line still changes by {change:.3g} (relative; "
                     f"limit {CAL_CHANGE!r}) at {CAL_NODES[-1]} calibration nodes on the band "
                     f"{f_1!r} to {f_last!r} Hz: it is not smooth there, e.g. a resonance of the "
                     "feed line")


# ============================================================ WP-07e-1b: de-embedding


def check_feed_line(mesh, feed, n_cells):
    """The feed-line check of a circuit port (a.4, Q280 (a)).

    Implements: AK-005f

    port-excitation.md Sec. 4.6 a.4: every cell of `feed_line_cells(feed, n_cells,
    grid=mesh.grid).cells` (the feed line on the mesh's grid, Q299 (a)) is a cell of `mesh`
    (tuple == with some `mesh.cells[k]`, exact, no tolerance). Extra cells alongside the feed
    line are not refused here; `coupling_report` (D109) reports them (N14).

    mesh    : `pymom.mom.Mesh` of the circuit
    feed    : `FeedLine`
    n_cells : N (integer >= 1)
    Returns None.

    Raises ValueError for mesh not a `Mesh`; feed not a `FeedLine`; n_cells not an integer
    >= 1; a feed-line coordinate beyond the grid range of the mesh (`feed_line_cells`); a
    feed-line cell that is not a cell of the mesh (the message names the port and the first
    missing cell).
    """
    mom._check_mesh(mesh)
    line = feed_line_cells(feed, n_cells, grid=mesh.grid)
    present = set(mesh.cells)
    for cell in line.cells:
        if cell not in present:
            raise ValueError(f"feed line of the port at ({feed.port.x!r}, {feed.port.y!r}) is "
                             f"not in the mesh as feed_line_cells builds it (a.4, Q280 (a)): "
                             f"missing cell {cell!r}")


def coupling_report(mesh, feed, n_cells, *, d_c_factor=D_C_FACTOR):
    """The coupling report of a port's feed line (a.5, D109, Q285 (a)).

    Implements: AK-005f
    Decision: D109

    port-excitation.md Sec. 4.6 a.5: d_c = d_c_factor max(h, W), h = z_p - z_g; the feed
    region is the closed rectangle from `end` to `plane` along the line (`feed_line_cells` on
    the mesh's grid, Q299 (a)) and from the strip centre - (W/2 + d_c) to + (W/2 + d_c) across
    (this band is not put on the grid: a D109 report threshold, not a geometric identity).
    Reported: the cells of `mesh` (any level) whose closed rectangle meets the region, except
    the feed line's cells and the cells of the feed strip's connected conductor (level z_p,
    adjacency by `mesh.rooftops`, transitive) that lie entirely beyond the plane (sigma = +1:
    u0 >= plane; sigma = -1: u1 <= plane). A part of that conductor on the port's side of the
    plane (a stub, a conductor that comes back) is reported.

    mesh       : `pymom.mom.Mesh` of the circuit
    feed       : `FeedLine`
    n_cells    : N (integer >= 1)
    d_c_factor : the factor of D109 (> 0; default D_C_FACTOR)
    Returns (sorted tuple of cell indices, d_c in m).

    Raises ValueError for mesh not a `Mesh`; feed not a `FeedLine`; n_cells not an integer
    >= 1; d_c_factor not a finite real number > 0; the feed line not in the mesh
    (`check_feed_line`: without it the exclusion of the strip's own conductor is undefined).
    """
    mom._check_mesh(mesh)
    line = feed_line_cells(feed, n_cells, grid=mesh.grid)
    d_c_factor = _checks.positive("d_c_factor", d_c_factor)
    check_feed_line(mesh, feed, n_cells)
    h = feed.port.z_p - feed.port.z_g
    d_c = d_c_factor * max(h, feed.width)
    axis = line.axis
    sigma = 1.0 if feed.direction[0] == "+" else -1.0
    centre = feed.port.y if axis == "x" else feed.port.x
    u_lo, u_hi = min(line.end, line.plane), max(line.end, line.plane)
    v_lo = centre - (feed.width / 2 + d_c)
    v_hi = centre + (feed.width / 2 + d_c)
    strip = set(line.cells)
    own = [k for k, cell in enumerate(mesh.cells) if cell in strip]
    neighbours = {}
    for plus, minus, _ in mesh.rooftops:
        neighbours.setdefault(plus, []).append(minus)
        neighbours.setdefault(minus, []).append(plus)
    conductor = set(own)
    todo = list(own)
    while todo:
        k = todo.pop()
        for other in neighbours.get(k, ()):
            if other not in conductor:
                conductor.add(other)
                todo.append(other)
    found = []
    for k, cell in enumerate(mesh.cells):
        if cell in strip:
            continue
        if k in conductor and _beyond(cell, axis, sigma, line.plane):
            continue
        u0, v0, u1, v1 = _uv(cell, axis)
        if u0 <= u_hi and u1 >= u_lo and v0 <= v_hi and v1 >= v_lo:
            found.append(k)
    return tuple(sorted(found)), d_c


def _boxes_at(cal, f):
    """The error boxes a `Calibration` or `BandCalibration` has at f, as a list: the box of each
    point at exactly f, or the box of an interpolated `BandCalibration` for f_1 <= f <= f_F
    (AK-005f, AK-005h). Serves `deembed`."""
    if isinstance(cal, BandCalibration):
        if not cal.direct:
            return [cal.box(f)] if cal.band[0] <= f <= cal.band[1] else []
        cal = cal.points
    return [point.box for point in cal.points if point.freq == f]


def deembed(z, freqs, mesh, ports, feeds, calibrations, stack, *, z0=50.0, f_max=None,
            k_l=K_L, d_c_factor=D_C_FACTOR, table_options=None, orders=None, z_s=0):
    """De-embed a circuit's port impedance matrices to its reference planes.

    Implements: AK-005f, AK-005h, AS-071b
    Decision: D24, D60, D109, D155

    port-excitation.md Sec. 4.6 a.1, a.4, a.5, e (WP-07e-1b Sec. 4.6): per port p with a feed
    line its kind (`feed_kind` with this f_max and k_l), the feed-line check
    (`check_feed_line`), the plane (`feed_line_cells` on `mesh.grid`, Q299 (a)), the coupling report
    (`coupling_report`) and the report "port <p>: feed line not continued beyond the reference
    plane" when no rooftop of the mesh joins a cell of the last feed-line row to a cell beyond
    the plane (p the index into `ports`). The calibrations of each port's kind must have this
    stack (by value) and these table_options, orders and z_s (Q287 (a); a key missing from a
    calibration's settings means the default; k_l acts through N, which is in the kind; the engine
    of a calibration is not compared: the two ways to fill agree, D164; of metal data by level, here
    and in the calibration, that of the port's level counts: metal-loss.md Sec. 6), and the circuit
    mesh's grid (Q299 (a): settings.get("grid", `pymom.mom.GRID`) == mesh.grid). For a
    `BandCalibration` kind, stack, settings and `feed_cells` are those of its `points`. Per
    frequency and port exactly one calibration point of the port's kind at exactly that frequency,
    or one interpolated `BandCalibration` whose band contains it (f_1 <= f <= f_F, AK-005h; a direct
    one counts by its points); then the circuit's feed area of each port (D61) must lie in its
    feed-line cells and have the matched calibration's `feed_cells` count (a.1). Per frequency: the
    boxes (the identity box for a port without feed line, Q286 (a)), `deembed_z` (E in the
    orientation port -> plane for every port, item e) and S_D = `pymom.ports.s_matrix(Z_D, z0)`
    (D60).

    A circuit with a per-cell z_s cannot be de-embedded yet: a calibration has one z_s, or one
    metal (I6).

    z            : complex (F, M, M), the circuit's port impedance matrices Z_M (Ohm), one per
                   frequency
    freqs        : the F frequencies, Hz (as `calibrate`)
    mesh         : `pymom.mom.Mesh` of the circuit
    ports        : the sequence of M `FilamentPort` given to `port_impedance` for the circuit
    feeds        : a sequence of M entries, each a `FeedLine` whose port equals ports[p], or None
    calibrations : a sequence of `Calibration` and `BandCalibration`
    stack        : `pymom.tl.Stack` of the circuit
    z0           : the reference impedance of S_D, Ohm (> 0)
    f_max, k_l   : as `calibrate` (pass the same values)
    d_c_factor   : the factor of D109 (default D_C_FACTOR)
    table_options, orders, z_s : the circuit's solver settings, compared with the calibrations';
                   z_s: one number, a `pymom.metal.Metal`, or a dict level (m) -> `Metal` with a key
                   for every level of the mesh
    Returns a `Deembedding`.

    Raises ValueError, before `deembed_z`: freqs as `calibrate`; ports not a non-empty sequence
    of `FilamentPort`; z not a finite numeric array of shape (F, M, M); feeds not a sequence of
    M entries each a `FeedLine` or None, or `feeds[p].port != ports[p]`; calibrations not a
    sequence of `Calibration` or `BandCalibration`; z0, k_l, d_c_factor not a finite real number
    > 0; f_max as `calibrate`; table_options, orders neither None nor a dict; mesh not a `Mesh`;
    z_s as `calibrate`, or a dict without one of the levels of the mesh; stack as `feed_length`;
    `check_feed_line` failing (its message prefixed with `port <p>: `, D113); a calibration of a
    port's kind with another stack or other table_options, orders or z_s; a calibration of a port's
    kind made on another grid than `mesh.grid` (its settings key "grid", absent =
    `pymom.mom.GRID`; the message names the port, both grids and "grid"); no calibration point of a
    port's kind at a frequency, or more than one (an interpolated band counts as one); a port point
    or feed size beyond the grid range of the mesh (`pymom.ports._feed_area`, naming which); the
    circuit's feed area of a port not inside its feed-line cells or with a cell count other than
    the calibration's `feed_cells`.
    After: the refusals of `deembed_z` and `s_matrix`, passed on.
    """
    freqs = _check_freqs(freqs)
    if isinstance(ports, (str, bytes)) or not isinstance(ports, Sequence) or len(ports) < 1:
        raise ValueError(f"ports must be a non-empty sequence of FilamentPort, got {ports!r}")
    port_list = tuple(ports)
    for p, port in enumerate(port_list):
        if not isinstance(port, FilamentPort):
            raise ValueError(f"ports[{p}] must be a pymom.ports.FilamentPort, got {port!r}")
    count = len(port_list)
    z_m = _check_array("z", z, (len(freqs), count, count))
    if (isinstance(feeds, (str, bytes)) or not isinstance(feeds, Sequence)
            or len(feeds) != count):
        raise ValueError(f"feeds must be a sequence of M = {count} entries (FeedLine or None), "
                         f"got {feeds!r}")
    for p, feed in enumerate(feeds):
        if feed is None:
            continue
        if not isinstance(feed, FeedLine):
            raise ValueError(f"feeds[{p}] must be a pymom.deembed.FeedLine or None, got "
                             f"{feed!r}")
        if feed.port != port_list[p]:
            raise ValueError(f"feeds[{p}].port is not ports[{p}]: the feed line must be declared "
                             f"on the circuit's port (a.1, I9), got {feed.port!r} and "
                             f"{port_list[p]!r}")
    if (isinstance(calibrations, (str, bytes)) or not isinstance(calibrations, Sequence)):
        raise ValueError(f"calibrations must be a sequence of Calibration or BandCalibration, "
                         f"got {calibrations!r}")
    for n, cal in enumerate(calibrations):
        if not isinstance(cal, (Calibration, BandCalibration)):
            raise ValueError(f"calibrations[{n}] must be a pymom.deembed.Calibration or "
                             f"BandCalibration, got {cal!r}")
    z0 = _checks.positive("z0", z0)
    f_max = _check_f_max(f_max, freqs)
    k_l = _checks.positive("k_l", k_l)
    d_c_factor = _checks.positive("d_c_factor", d_c_factor)
    options = _check_mapping("table_options", table_options)
    order_options = _check_mapping("orders", orders)
    mom._check_mesh(mesh)
    z_s = metal._check_z_s(z_s, mesh.levels, mesh.grid)
    if any(feed is not None for feed in feeds):
        _n_g(stack)
    kinds = [None if feed is None else feed_kind(feed, stack, f_max, k_l=k_l)
             for feed in feeds]

    # (the Calibration with kind, stack, settings and feed_cells, the given calibration)
    pairs = [(cal.points if isinstance(cal, BandCalibration) else cal, cal)
             for cal in calibrations]
    used = [None if kind is None else [pair for pair in pairs if pair[0].kind == kind]
            for kind in kinds]
    for p, cals in enumerate(used):
        if cals is None:
            continue
        for cal, _ in cals:
            if not _same_stack(stack, cal.stack):
                raise ValueError(f"port {p}: a calibration of its kind {kinds[p]!r} was made on "
                                 "another stack (compared by value, I1)")
            settings = cal.settings if isinstance(cal.settings, Mapping) else {}
            cal_options = dict(settings.get("table_options") or {})
            cal_orders = dict(settings.get("orders") or {})
            of_port, cal_z_s = (metal._of_level(value, kinds[p].z_p, mesh.grid)
                                for value in (z_s, settings.get("z_s", 0)))
            if cal_options != options or cal_orders != order_options or cal_z_s != of_port:
                raise ValueError(f"port {p}: a calibration of its kind {kinds[p]!r} was made "
                                 "with other solver settings (table_options, orders or z_s "
                                 "differ from deembed's, Q287 (a))")
            cal_grid = settings.get("grid", mom.GRID)
            if cal_grid != mesh.grid:
                raise ValueError(f"port {p}: a calibration of its kind {kinds[p]!r} was made "
                                 f"on the grid {cal_grid!r} (steps per metre), the circuit "
                                 f"mesh is on the grid {mesh.grid!r} (Q299 (a), D114)")

    planes, coupling, d_c, reported = [], [], [], []
    for p, feed in enumerate(feeds):
        if feed is None:
            for values in (planes, coupling, d_c):
                values.append(None)
            continue
        kind = kinds[p]
        try:
            check_feed_line(mesh, feed, kind.length_cells)
        except ValueError as error:
            raise ValueError(f"port {p}: {error}") from error
        line = feed_line_cells(feed, kind.length_cells, grid=mesh.grid)
        near, distance = coupling_report(mesh, feed, kind.length_cells, d_c_factor=d_c_factor)
        planes.append(line)
        coupling.append(near)
        d_c.append(distance)
        sigma = 1.0 if feed.direction[0] == "+" else -1.0
        last_row = set(line.cells[-feed.cells_across:])
        strip = set(line.cells)
        continued = False
        for plus, minus, _ in mesh.rooftops:
            for a, b in ((plus, minus), (minus, plus)):
                cell_a, cell_b = mesh.cells[a], mesh.cells[b]
                if (cell_a in last_row and cell_b not in strip
                        and _beyond(cell_b, line.axis, sigma, line.plane)):
                    continued = True
        if not continued:
            reported.append(f"port {p}: feed line not continued beyond the reference plane")

    matched = []
    for p, cals in enumerate(used):
        if cals is None:
            matched.append(None)
            continue
        per_freq = []
        for f in freqs:
            found = [(cal, box) for cal, given in cals for box in _boxes_at(given, f)]
            if len(found) != 1:
                what = "no calibration point" if not found else "more than one calibration point"
                raise ValueError(f"port {p}: {what} of its kind at f = {f!r} Hz (kind "
                                 f"{kinds[p]!r})")
            per_freq.append(found[0])
        matched.append(per_freq)

    index_of = {cell: k for k, cell in enumerate(mesh.cells)}
    for p, per_freq in enumerate(matched):
        if per_freq is None:
            continue
        line_cells = {index_of[cell] for cell in planes[p].cells}
        area = pymom_ports._feed_area(mesh, port_list[p])[0]
        counts = sorted({cal.feed_cells for cal, _ in per_freq})
        if not set(area) <= line_cells or any(len(area) != n for n in counts):
            raise ValueError(f"port {p}: the circuit's feed area (cells {area!r}) differs from "
                             f"the standard's: it must lie in the feed-line cells and have "
                             f"{counts!r} cells (a.1, D61, I9)")

    z_d = np.zeros((len(freqs), count, count), dtype=complex)
    s_d = np.zeros((len(freqs), count, count), dtype=complex)
    condition = np.zeros(len(freqs))
    asymmetry = np.zeros(len(freqs))
    for i in range(len(freqs)):
        boxes = []
        for p in range(count):
            if matched[p] is None:
                boxes.append(_identity_box())
            else:
                boxes.append(matched[p][i][1])
        result = deembed_z(z_m[i], boxes)
        z_d[i] = result.z_d
        s_d[i] = pymom_ports.s_matrix(result.z_d, z0)
        condition[i] = result.condition
        asymmetry[i] = result.asymmetry
    # the texts do not depend on the frequency, and all of them come at the highest one
    reported.extend(metal._at(mesh, z_s, 2 * math.pi * freqs[-1]).reported)
    settings = _settings(k_l, options, order_options, z_s, d_c_factor)
    if mesh.grid != mom.GRID:
        settings["grid"] = mesh.grid
    return Deembedding(np.array(freqs, dtype=float), z_d, s_d, z0, condition, asymmetry,
                       tuple(kinds), tuple(planes), tuple(coupling), tuple(d_c),
                       tuple(reported), settings)
