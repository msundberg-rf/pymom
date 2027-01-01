"""Shared input checks of the public entry points (Q148 (i), WP-04c Sec. 4 item 2).

Rule: each public entry point checks its inputs once,
with these helpers, and uses the value they return from then on; private helpers and inner
loops (per node, per kernel call, per matrix element) do not check and trust the entry point.
Every helper raises `ValueError` (never TypeError or OverflowError) naming the argument.

Private module: no register ID. Each function names the public functions it serves.
"""

import cmath
import math
import numbers
import operator

import numpy as np


def real(name, value, *, finite=True):
    """A real number, returned as a `float`.

    Serves `pymom.sommerfeld.path_integral`, `tail` (and its argument helper),
    `partial_integral` and `s0`, through `positive` and `non_negative` too; and
    `pymom.greens.lateral_distance` (x, y, xp, yp), `g_a_xx` and `k_phi` (z, zp), and the
    WP-06a functions `static_part_a`, `static_part_phi`, `regular_g_a_xx`, `regular_k_phi`
    (z); and `pymom.tables.kernel_table` (z_m, z_n); and `pymom.mom.Mesh` and
    `cell_pair_integral` (the cell coordinates), `rooftop` and `charge_doublet` (x, y); and
    `pymom.ports.voltage_kernel_spectral` (z_g, z_p, zp) and `voltage_kernel_table` (z_g, z_p,
    z_level); and, through `positive`, `pymom.ports.s_matrix` (z0); and `pymom.deembed.FeedKind`
    (z_p, z_g), and, through `positive`, the `pymom.deembed` users listed there; and
    `pymom.tl.Ground` (roughness); and `pymom.metal.Metal` (edge, roughness) and, through
    `pymom.metal._check_z_s`, `pymom.metal.cell_impedances` and the functions that take metal data
    (the levels in z_s); and `pymom.circuit.mesh_circuit` and, through `pymom.circuit._line_ends`,
    `pymom.refine.refine_circuit` (the levels of the metal); and `pymom.mesher.edge_shift`
    (fractions) and `mesh_outlines` (the points and levels of the metal, the fixed pieces); and
    `pymom.sweep.SweepCurrents.at` (f); and, through `positive`, the users in `pymom.tl`, `metal`,
    `circuit`, `mesher`, `refine` and `sweep` listed there.

    Rejected: Python complex and numpy.complexfloating, bool and numpy.bool_, and every value
    `math` does not take as a real number (a string, None); a TypeError, ValueError or
    OverflowError of the check (an int too large for a float, a `Decimal('sNaN')`) becomes a
    ValueError that names the argument. finite=True: nan and +-inf
    rejected; finite=False: +-inf admitted, nan rejected (c_cut of `tail`). Returns
    float(value), so a `Decimal`, a `Fraction` or a NumPy float leaves as a `float`.
    """
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        ok = False
    else:
        try:
            ok = math.isfinite(value) if finite else not math.isnan(value)
        except (TypeError, ValueError, OverflowError):
            ok = False
    if not ok:
        kind = "a finite real number" if finite else "a real number (not nan)"
        raise ValueError(f"{name} must be {kind}, got {value!r}")
    return float(value)


def positive(name, value):
    """A finite real number > 0 (`real`), returned as a `float`.

    Serves `pymom.sommerfeld.path_integral` (omega, a, c_h, tau, tau_s), the argument helper
    of `tail` (tau, c_z, c_r, tau_s) and `s0` (omega, a, c_h, c_retry); and `pymom.greens.g_a_xx`,
    `k_phi`, `regular_g_a_xx`, `regular_k_phi` (omega) and `static_part_a`, `static_part_phi`
    (rho); and `pymom.tables.kernel_table` (omega, rho_max, tau_tab, c_lambda); and
    `pymom.mom.charge_doublet`, `a_element`, `v_element`, `mesh_kernels`, `z_matrix` (omega); and
    `pymom.ports.voltage_kernel_spectral` (omega) and `voltage_kernel_table` (omega, rho_max;
    tau_tab, c_lambda through `pymom.tables._check_settings`) and `pymom.ports.s_matrix` (z0); and the `pymom.deembed`
    functions `line_parameters` (ell, k0, beta_max), `self_check` (ell_1, ell_2), `FeedLine`
    and `FeedKind` (width, cell_length; FeedKind also s, r_0), `feed_length` (f_max, k_l),
    `coupling_report` (d_c_factor), `calibrate` (k_l; freqs and f_max through
    `pymom.deembed._check_freqs`, `_check_f_max`) and `deembed` (z0, k_l, d_c_factor; freqs
    and f_max as `calibrate`); and `pymom.tl.Ground` (sigma, t) and `pymom.tl.ground_impedance`
    (omega); and `pymom.metal.Metal` (sigma, t), `surface_impedance`, `stopping_ratio`,
    `stopping_distance`, `cell_impedances` (omega), `strip_attenuation` (w, z_0, omega) and
    `edge_factor` (a, w, delta); and `pymom.circuit.LineEnd` (length, width) and `mesh_circuit`
    (f_max, k_l, h); and `pymom.mesher.mesh_outlines` (h, edge_cut, height); and
    `pymom.refine.largest_unknowns` (memory) and `refine_circuit` (tol, h); and
    `pymom.sweep.frequency_sweep` (freqs, tol, z0).
    """
    x = real(name, value)
    if not x > 0.0:
        raise ValueError(f"{name} must be a finite real number > 0, got {value!r}")
    return x


def non_negative(name, value):
    """A finite real number >= 0 (`real`), returned as a `float`.

    Serves `pymom.sommerfeld.path_integral` (rho), the argument helper of `tail` (rho, zeta,
    k_s) and `s0` (rho, zeta); and `pymom.tables.kernel_table` (c_n) and
    `pymom.tables.KernelTable.regular`, `value` (rho); and `pymom.ports.voltage_kernel_table`
    (c_n, through `pymom.tables._check_settings`) and `pymom.ports.VoltageKernelTable.regular`, `value` (rho, through
    `pymom.tables._check_rho`).
    """
    x = real(name, value)
    if not x >= 0.0:
        raise ValueError(f"{name} must be a finite real number >= 0, got {value!r}")
    return x


def integer(name, value, minimum):
    """An integer >= minimum, returned as an `int`.

    Serves `pymom.sommerfeld.path_integral` (m_max, minimum 1), the argument helper of
    `tail` (k_max, minimum 2; j_max, minimum 4) and `pymom.tables.kernel_table` (n_start,
    minimum 2; n_max, minimum n_start; max_split, minimum 0) and `pymom.mom.rooftop`,
    `charge_doublet`, `a_element`, `v_element`, `l_element` (i, j, minimum 0) and `b_element`
    (i, minimum 0; n_b, minimum 1) and `cell_pair_integral`, `a_element`, `v_element`,
    `z_matrix` (the `orders` values, minimum 1) and `pymom.ports.voltage_kernel_table`
    (n_start, minimum 2; n_max, minimum n_start; max_split, minimum 0; through
    `pymom.tables._check_settings`) and the `pymom.deembed` functions
    `cut_current` (each index i, minimum 0), `feed_line_cells` (n_cells, minimum 1), `FeedLine`
    and `FeedKind` (cells_across, length_cells, minimum 1), and `pymom.mom._check_grid` (grid,
    minimum 1: for `pymom.mom.Mesh`, the `grid` arguments of `pymom.deembed.feed_line_cells`,
    `standard_mesh`, `check_line_mesh`, `calibrate` and `pymomview.results.read_results`). Any
    integral type is accepted through `operator.index` (NumPy integers included); bool and
    numpy.bool_ are not.
    """
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError("bool")
        n = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}") from None
    if n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return n


def medium(name, value):
    """A finite, non-zero complex number (a media parameter), returned as a `complex`.

    Serves `pymom.tl.Layer` (eps_t, eps_z, mu_t, mu_z; Q148 (iv)). Accepted: every
    `numbers.Number` except bool and numpy.bool_ (int, float, complex, `Decimal`, `Fraction`
    and the NumPy numeric scalars). Rejected: bool, numpy.bool_, a string, None and anything
    else; nan or inf in either part; 0. Active media (Im eps > 0) are not rejected (Q148 (iv)).
    """
    ok = isinstance(value, numbers.Number) and not isinstance(value, (bool, np.bool_))
    if ok:
        try:
            c = complex(value)
        except (TypeError, ValueError, OverflowError):
            ok = False
        else:
            ok = cmath.isfinite(c) and c != 0
    if not ok:
        raise ValueError(f"{name} must be a finite, non-zero number, got {value!r}")
    return c


def finite_number(name, value):
    """A finite number, real or complex (zero admitted), returned as a `complex`.

    Serves `pymom.sommerfeld.tail` (through its argument helper) and `pymom.sommerfeld.s0`
    (the constant C_s of the subtracted term, WP-06a Sec. 4.1); and `pymom.mom.l_element`,
    `z_matrix` (each surface impedance z_s) and `b_element` (each value returned by e_field);
    and `pymom.ports.voltage_kernel_spectral` (k_rho, WP-07a Sec. 4.1); and the `pymom.deembed`
    functions `soc_error_box` (ye11, ye21, ym11), `deembed_z` (a, b, c, d of each box),
    `self_check` (gamma, z_c of each line) and, through `pymom.metal._check_z_s`,
    `calibrate` and `deembed` (z_s).
    Accepted: every
    `numbers.Number` except bool and numpy.bool_ (int, float, complex, `Decimal`, `Fraction`
    and the NumPy numeric scalars). Rejected: bool, numpy.bool_, a string, None, a list and
    anything else that is not a number; nan or inf in either part.
    """
    c = None
    if isinstance(value, numbers.Number) and not isinstance(value, (bool, np.bool_)):
        try:
            c = complex(value)
        except (TypeError, ValueError, OverflowError):
            c = None
    if c is None or not cmath.isfinite(c):
        raise ValueError(f"{name} must be a finite number (real or complex), got {value!r}")
    return c


def finite_value(what, value):
    """Raise ValueError naming `what` if the float or complex `value` is nan or +-inf.

    Serves `pymom.sommerfeld.path_integral` (I_M and A_M after each sum, Q148 (iv)) and `tail`
    (each partial integral and its absolute-value integral, Q159): an f that returns nan or
    inf raises a clear error there. Also serves `pymom.mom.cell_pair_integral`, `a_element`
    and `v_element` (each value after its sum, WP-06c Sec. 4a), and `z_matrix` (every basic
    integral it uses, and the entries of the finished matrix; WP-08n Sec. 4a). And the
    `pymom.deembed` functions `soc_short_open` (Y^E_11, Y^E_21, Y^M_11), `soc_error_box` and
    `error_box` (a, b, c, d, through `pymom.deembed._finite_box`), `cut_current` (I_c^(1),
    I_c^(2)), `abcd_from_z` and
    `line_parameters` (the ABCD, through `pymom.deembed._abcd`; line_parameters also gamma,
    Z_c, eps_eff) and `self_check` (gamma_d, s). `what` says where, e.g. "f returned nan or
    inf on the path".
    """
    if not cmath.isfinite(value):
        raise ValueError(f"{what}: got {value!r}")


def count_guard(count, limit, what):
    """Resource guard (D90 pattern, WP-04b-fix item 21): raise ValueError if count > limit.

    Serves `pymom.sommerfeld.tail` and `partial_integral` through `_tail_panels`, once per
    panel step (MAX_PANELS, which stays in `pymom.sommerfeld`). `what` is the message, or a
    callable of no argument that returns it; a callable is called only when the guard raises,
    so that a guard inside a loop formats nothing while the count is below the limit.
    """
    if count > limit:
        text = what() if callable(what) else what
        raise ValueError(f"{text} ({count!r} > {limit!r})")
