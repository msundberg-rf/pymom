"""Port kernel P^Phi of a vertical filament and its kernel table (ladder rung 6, the ports).

Rung 6, WP-07a: the spectral port kernel P~^Phi(k_rho; z_g, z_p | z') of
spec/algorithms/port-excitation.md Sec. 4.2 (first bold line) for any layer stack
(`voltage_kernel_spectral`, AA-028), and its table in the lateral distance by Sec. 5 step 1
(`voltage_kernel_table`, `VoltageKernelTable`, AA-028a). Since WP-08h the table is piecewise
Chebyshev by the rule of the K tables (mom-assembly.md Sec. 5.5 steps 4-8 and "Port tables";
D134), with the private helpers of `pymom.tables`: for a span that ends on the source level
(z_level = z_p) the pieces hold rho P^Phi = C_s/(2 pi) + rho F_P, C_s that of K^Phi at z_p, with
the settings of the K^Phi table of the matrix; for a level outside the span they hold P^Phi
itself. The table has the interface of `pymom.tables.KernelTable`, so that
`pymom.mom.cell_pair_integral` takes it unchanged (Sec. 4.3, rule). No public space-domain
function (Q201): every node value is one `sommerfeld.s0` call on a private spectral function
(the regular part F_P for the same level, P^Phi otherwise).
Conventions (spec/conventions.md Sec. 2, 4, 6, 7): e^{j omega t}, SI units; P~^Phi in m,
P^Phi in 1/m like K^Phi. Input checks: `pymom._checks` (Q148), at the public entry points
only.

Rung 6, WP-07b: the filament port of port-excitation.md Sec. 4.1-4.4 (`FilamentPort`,
AD-150), spread over a feed area of whole cells (D57, D61); the port tables a set of ports
needs (`port_kernels`, AD-152a); its excitation vector b (`b_filament`, AD-149, AD-152); and
the port impedance matrix Z = Z_dir - B^T C^-1 B with the full direct term
(`port_impedance`, AD-153, D58) and the per-port report of Sec. 5 step 5 (D62). `ports.py`
calls `mom._pair` (one pass per translation class, WP-08f A1) and `mom.solve` as module
attributes. The far cell pairs take the few distances, as those of the matrix, many in one array
(`_few_distances`; WP-10d-2, D173). The integrals I_P come from this Python code or from the C++
(`pymom._native.port_integrals`), chosen by `engine` as for the matrix (`_integrals`); B, Z_dir, the
counts and the reports are formed here from either.

Rung 6, WP-07c: from Z (any M x M array, e.g. `PortImpedance.z`) the port currents with loaded
generators (`loaded_currents`, AD-154 as corrected by D59, AD-155), the input impedance of
every port with all ports loaded (`input_impedance`, AD-156) and the scattering matrix for one
real reference impedance Z_0 at every port (`s_matrix`, AD-156a, D60), port-excitation.md Sec.
4.4. Plain arrays in and out (Q255); no accuracy setting.
"""

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from pymom import _checks, greens, mom, sommerfeld, tables, tl
from pymom.sommerfeld import C_H, C_RETRY
from pymom.tables import C_LAMBDA, C_N, MAX_SPLIT, N_MAX, N_START, TAU_TAB

_UNSET = object()
"""Marker of a table setting not given. Serves `voltage_kernel_table` (Q202: with `k_table`
any given setting raises, also one equal to its default)."""

_OTHER_LEVEL_DRIVER = {"a": None, "c_h": C_H, "c_retry": C_RETRY, "path_options": None,
                       "tail_options": None}
"""The driver keywords of the other-level node values and their defaults (those of
`sommerfeld.s0` and `greens.k_phi`). Serves `voltage_kernel_table` (the keyword check and
the settings, D50)."""


# ============================================================ the spectral kernel (AA-028)


def _voltage_kernel(stack, omega, krho, z_g, z_p, zp):
    """The cut-point sum of P~^Phi for checked arguments (no check per call, TEMPLATE Sec. 4a).

    Serves `voltage_kernel_spectral` (after its checks) and the private node-value functions
    of `voltage_kernel_table` (`_same_level_value`, `_voltage_value`). port-excitation.md Sec. 4.2, first bold
    line: the span [z_g, z_p] is cut at every interface strictly inside it and at z' if
    z_g < z' < z_p; a piece lies in the layer `Stack.layer_of` of its lower end (D4); the sum
    over the pieces from the bottom up of (eps_t/eps_z) [V_i^e(top|z') - V_i^e(bottom|z')] /
    (k_z^e)^2, with k_z^e from one `tl._line_constants("e", ...)` call and V_i^e once per cut
    point from that one set of e constants and one set of impedances (`tl._loads`, `tl._v_i_with`;
    tlgf.md Sec. 4, steps 1-4 once per k_rho; the TE mode is not made); then multiplied once by
    -j (omega eps_0), omega eps_0 formed as in `kernels._k_from_v`. V_i^e on a metal plane is not 0
    and stays in the sum (Sec. 4.5). Raises ValueError for a piece with (k_z^e)^2 == 0 (Q200),
    before any V_i^e is computed.
    """
    cuts = {z_g, z_p}
    for h in stack.heights[1:-1]:
        if z_g < h < z_p:
            cuts.add(h)
    if z_g < zp < z_p:
        cuts.add(zp)
    cuts = sorted(cuts)
    constants = tl._line_constants("e", stack, omega, krho)
    kz_list = constants[0]
    pieces = []
    for bottom, top in zip(cuts[:-1], cuts[1:]):
        n = stack.layer_of(bottom)
        kz2 = kz_list[n - 1] ** 2
        if kz2 == 0:
            raise ValueError(
                f"(k_z^e)^2 = 0 in layer {n} at k_rho = {krho!r}: a removable zero of P~^Phi, "
                "not evaluated (Q200)")
        layer = stack.layers[n - 1]
        pieces.append((bottom, top, layer.eps_t / layer.eps_z, kz2))
    loads = tl._loads(stack, constants, tl._bottom_z_s(stack, omega))
    volts = {z: tl._v_i_with(stack, constants, loads, z, zp) for z in cuts}
    total = 0j
    for bottom, top, ratio, kz2 in pieces:
        total += ratio * (volts[top] - volts[bottom]) / kz2
    return -1j * (omega * tl.EPS_0) * total


def _check_span(stack, z_g, z_p):
    """z_g and z_p checked: finite real numbers (`_checks.real`) in the stack
    (`Stack.layer_of`, D65) with z_g < z_p; returned as floats. Serves
    `voltage_kernel_spectral` and `voltage_kernel_table`, and `port_kernels`, `b_filament`,
    `port_impedance` (through `_check_spans` and `_excitation_checks`)."""
    z_g = _checks.real("z_g", z_g)
    z_p = _checks.real("z_p", z_p)
    stack.layer_of(z_g)
    stack.layer_of(z_p)
    if not z_g < z_p:
        raise ValueError(f"the span needs z_g < z_p, got z_g = {z_g!r}, z_p = {z_p!r}")
    return z_g, z_p


def voltage_kernel_spectral(stack, omega, krho, z_g, z_p, zp):
    """Spectral port kernel P~^Phi(k_rho; z_g, z_p | z') of a filament from z_g up to z_p.

    Implements: AA-028

    From the z u term of (28), MM1997 p. 512 (E~_z of a horizontal current), integrated over
    the span with the first equation of AA-022 and AA-018 (port-excitation.md Sec. 4.2):
    P~^Phi = -j omega eps_0 sum_n (eps_t,n/eps_z,n) [V_i^e(z_top,n|z') - V_i^e(z_bot,n|z')] /
    (k_z,n^e)^2, the sum over the pieces of the span cut at every interface strictly inside
    it and at z' if z_g < z' < z_p; each piece in the layer of its lower end (D4). k_z^e from
    the constants of the TM mode (AA-017 with nu^e, so uniaxial layers are accepted), V_i^e once per
    cut point from that one set of constants and one set of impedances (AA-062a; `tl._v_i_with`;
    tlgf.md Sec. 4, steps 1-4 once per k_rho); on a `pec` plane V_i^e = 0
    (Q176), on a metal plane it is the voltage at the surface impedance (WP-12b), so a span from
    the bottom plane needs no special case. Finite at k_rho = 0 (no floor on k_rho). Near
    (k_z^e)^2 = 0 the quotient is evaluated as written (port-excitation.md Sec. 7, row "quotient";
    no series).

    stack : `pymom.tl.Stack` (uniaxial layers allowed)
    omega : angular frequency, rad/s, > 0
    krho  : spectral variable k_rho, a finite real or complex number, rad/m
    z_g, z_p : lower and upper end of the span, m, z_g < z_p, inside the stack (D65)
    zp    : source height z', m, inside the stack
    Returns P~^Phi in m, complex.

    Raises ValueError, before anything is computed, for: stack not a `pymom.tl.Stack`; omega
    not a finite real number > 0; k_rho not a finite number or a bool; z_g, z_p or z' not a
    finite real number or beyond a `pec` plane; z_g >= z_p. ValueError for a piece with
    (k_z^e)^2 == 0 exactly (a lossless layer at k_rho = k_n/sqrt(nu^e) on the real axis,
    Q200), naming the layer and k_rho.
    """
    if not isinstance(stack, tl.Stack):
        raise ValueError(f"stack must be a pymom.tl.Stack, got {stack!r}")
    omega = _checks.positive("omega", omega)
    krho = _checks.finite_number("krho", krho)
    z_g, z_p = _check_span(stack, z_g, z_p)
    zp = _checks.real("zp", zp)
    stack.layer_of(zp)
    return _voltage_kernel(stack, omega, krho, z_g, z_p, zp)


# ================================================================= the table (AA-028a)


def _same_level_value(stack, omega, rho, z_g, z_p, c_s, driver):
    """One node value of the same-level table (z_level = z_p), the regular part
    F_P = S_0{P~^Phi - C_s/k_rho} (port-excitation.md Sec. 5 step 1; sommerfeld-driver.md
    Sec. 4.3; D134 (i)): one `sommerfeld.s0` call on `_voltage_kernel` with z' = z_p, zeta = 0,
    the C_s of K^Phi at z_p (`c_s`, the k_table's), retry not set and the driver keywords of the
    K^Phi table passed on.

    Serves `voltage_kernel_table` (z_level = z_p). Returns the `S0Result` (value F_P, error E,
    scale N).
    """
    def f(krho):
        return _voltage_kernel(stack, omega, krho, z_g, z_p, z_p)

    return sommerfeld.s0(f, stack, omega, rho, 0.0, c_s=c_s, **driver)


def _voltage_value(stack, omega, rho, z_g, z_p, z_level, zeta, driver):
    """One node value of P^Phi = S_0{P~^Phi} for a level outside the span: one
    `sommerfeld.s0` call on `_voltage_kernel` with z' = z_level, zeta the distance from
    z_level to the span and retry set (Q199 (a), as `greens.k_phi`).

    Serves `voltage_kernel_table` (z_level outside [z_g, z_p]). Returns the `S0Result`.
    """
    def f(krho):
        return _voltage_kernel(stack, omega, krho, z_g, z_p, z_level)

    return sommerfeld.s0(f, stack, omega, rho, zeta, retry=True, **driver)


def _check_not_pec(stack, name, z):
    """A height that must not lie on a `pec` or metal plane (as `pymom.mom._check_level`). Serves
    `voltage_kernel_table` (z_p and z_level), `port_kernels` and `port_impedance` (through
    `_check_spans`)."""
    plane = tl._plane_at(stack, z)
    if plane is not None:
        raise ValueError(f"{name} = {z!r} lies on a {plane} plane")


@dataclass(frozen=True)
class VoltageKernelTable:
    """A port kernel table P^Phi(rho; z_g, z_p | z_level) in the lateral distance (result of
    `voltage_kernel_table`), piecewise Chebyshev, with the interface of
    `pymom.tables.KernelTable` that `pymom.mom.cell_pair_integral` uses (not a subclass of it).

    Implements: AA-028a
    Decision: D52, D93, D95, D131, D132, D134

    kind      : "p_phi" (`pymom.tables.PORT_KINDS`)
    z_g, z_p  : the span of the filament, m; z_level: the conductor level, m
    rho_max   : upper end of the range, m
    same_level: z_level == z_p (the pieces hold h = rho P^Phi = C_s/(2 pi) + rho F_P, `regular`
                returns F_P, `value` adds K_s = C_s/(2 pi rho)); False: they hold P^Phi itself
                (no singular part)
    c_s       : the C_s of K^Phi at z_p, taken from the k_table (same level); 0.0 otherwise
    pieces    : the accepted pieces in ascending rho_a, each (rho_a, rho_b, coefficients, n,
                depth, estimate, tolerance), as `pymom.tables.KernelTable` (mom-assembly.md Sec.
                5.5 step 6): the chopped Chebyshev coefficients of h on [rho_a, rho_b]
    starts    : the rho_a of `pieces` in the same order (the piece lookup)
    f_zero    : F_P(0), the driver value at rho = 0 (complex), for the same level; None
                otherwise (Q358 (a))
    tau_tab, c_n, n_start, n_max, max_split, c_lambda : the settings the table was built with
                (those of the k_table for the same level, Q202, Q359 (a))
    scale     : s of the start pieces: d(z_p) for the same level (the K^Phi table's), min(d(z_e),
                d(z_level), zeta) otherwise, z_e the end of the span nearest z_level (Q362 (a))
    wavelength: lambda_s, the shortest guided wavelength of the stack (math.inf if undefined)
    Report (mom-assembly.md Sec. 5.5 step 8, as `pymom.tables.KernelTable`), with |P^Phi| in
    place of |K| (|C_s/(2 pi rho) + F_P| for the same level):
    max_node_error    : the largest E the driver returned at a node of an accepted piece and,
                        for the same level, at rho = 0
    driver_calls      : the number of driver calls, one per distinct rho (rho = 0 included for
                        the same level)
    floor_pieces, max_floor_ratio, max_split_reached, depth_limit_pieces : as `KernelTable`
    accuracy  : the table's own, max(tau_tab, the largest c_N N/|P^Phi| of a floor sample of a
                floor piece) (D132), math.inf if depth_limit_pieces > 0 (D93); no term of the
                K^Phi table (D134 (v))
    settings  : the keywords given with a non-default value (D50). Same level: a copy of
                `k_table.settings` (the settings it inherited); other level: the six table
                settings and the driver keywords given with a non-default value. In both cases
                "engine" is this table's own, if not "auto"
    engine, engine_reason : the way the driver values were made, as `pymom.tables.KernelTable`

    The table holds no omega, no stack and no reference to the K^Phi table: that the k_table
    belongs to the same stack and omega is the caller's responsibility (AA-028a assumptions).
    """

    kind: str
    z_g: float
    z_p: float
    z_level: float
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
        (mom-assembly.md Sec. 5.5 steps 5, 6; `tables._sampled_rhos`), recomputed from `pieces`
        once per table; rho = 0 is among them (the start of the first piece).

        Implements: AA-028a
        """
        return tables._sampled_rhos(self.pieces, self.n_max)

    @property
    def nodes(self):
        """The number of distinct rho sampled (= `driver_calls`), len(`rhos`).

        Implements: AA-028a
        """
        return len(self.rhos)

    def regular(self, rho):
        """The tabulated regular part at rho: same level F_P(rho) = (h(rho) - C_s/(2 pi))/rho
        for rho > 0 and F_P(0) = `f_zero`; other level P^Phi(rho) = h(rho) (K_s = 0).

        Implements: AA-028a

        h by Clenshaw's recurrence in the piece that contains rho (mom-assembly.md Sec. 5.5 step
        7; the look-up of `pymom.tables.KernelTable`, shared: `tables._regular_of`), so that the
        near rule's c + R F (c = C_s/(2 pi)) is P^Phi in form (Sec. 5.6 step 6). rho : m,
        0 <= rho <= rho_max. Returns a complex, 1/m. Raises ValueError if rho is not a finite
        real number >= 0 or rho > rho_max.
        """
        rho = tables._check_rho(rho, self.rho_max)
        return tables._regular_of(self.pieces, self.starts, self.c_s, self.same_level,
                                  self.f_zero, rho)

    def value(self, rho):
        """P^Phi at rho: same level C_s/(2 pi rho) + `regular`(rho); other level h(rho).

        Implements: AA-028a

        port-excitation.md Sec. 5 step 1; mom-assembly.md Sec. 5.5 step 7 (`tables._value_of`).
        rho : m, > 0 for the same level (K_s diverges at 0), >= 0 otherwise; <= rho_max.
        Returns a complex, 1/m. Raises ValueError for the inputs `regular` rejects and for
        rho = 0 on the same level.
        """
        rho = tables._check_rho(rho, self.rho_max)
        if self.same_level and rho == 0.0:
            raise ValueError("rho = 0 with z_level = z_p: the static part C_s/(2 pi rho) "
                             "diverges; use regular(0) for F_P(0)")
        return tables._value_of(self.pieces, self.starts, self.c_s, self.same_level, rho)

    @functools.cached_property
    def _columns(self):
        """The piece starts, the piece ends and the coefficients, one column per piece, filled
        with zeros (`tables._look_up_columns`), as NumPy arrays, built once per table on first
        use. Serves `regular_array` and `value_array`."""
        return tables._look_up_columns(self.pieces)

    def regular_array(self, rho):
        """`regular` at a 1-D array of rho (the nodes of one quadrature rule), elementwise.

        Implements: AA-028a
        Decision: D53, D95

        The piece lookup and Clenshaw recurrence of `regular` in one pass over all elements, each
        with the coefficients of its piece (`tables._regular_array_of`; D95 as amended: equal to
        `regular` up to rounding); for the same level `f_zero` at an element rho = 0. Returns a
        complex NumPy array, 1/m. Raises ValueError, checked once for the array: not a 1-D array
        of real numbers; a value nan, inf, < 0 or > rho_max.
        """
        rho = tables._check_rho_array(rho, self.rho_max)
        return tables._regular_array_of(self._columns, self.c_s, self.same_level, self.f_zero,
                                        rho)

    def value_array(self, rho):
        """`value` at a 1-D array of rho, elementwise.

        Implements: AA-028a
        Decision: D53, D95

        Same level C_s/(2 pi rho) part by part + `regular_array`; other level the interpolant
        (`tables._value_array_of`). Raises ValueError for the inputs `regular_array` rejects
        and for a rho = 0 on the same level.
        """
        rho = tables._check_rho_array(rho, self.rho_max)
        if self.same_level and rho.size and rho.min() == 0.0:
            raise ValueError("rho = 0 with z_level = z_p: the static part C_s/(2 pi rho) "
                             "diverges; use regular_array for F_P(0)")
        return tables._value_array_of(self._columns, self.c_s, self.same_level, rho)

    @functools.cached_property
    def _repeated(self):
        """The series of the repeated integrals of rho P^Phi (`tables._repeated_columns`), built
        once per table on first use. Serves `repeated_integrals`."""
        return tables._repeated_columns(self.pieces, self.same_level)

    def repeated_integrals(self, rho):
        """The repeated integrals of h = rho P^Phi at a 1-D array of rho,
        Hat H_n(rho) = int_0^1 h(rho w) (1 - w)^{n-1}/(n-1)! dw, n = 2 ... 5, as
        `pymom.tables.KernelTable.repeated_integrals`.

        Implements: AA-028a, AD-145c
        Decision: D136

        mom-assembly.md Sec. 5.5 step 9 ("Also for the port tables"; the shared
        `tables._repeated_columns`, `tables._repeated_array_of`): h = C_s/(2 pi) + rho F_P for
        the same level, rho times the tabulated P^Phi for another level. rho : m, 0 <= rho <=
        rho_max (0 allowed on every level). Returns a complex array of shape (4, len(rho)),
        row n - 2 = Hat H_n(rho), no unit. Raises ValueError for the inputs `regular_array`
        rejects.
        """
        rho = tables._check_rho_array(rho, self.rho_max)
        return tables._repeated_array_of(self._repeated, rho)


def voltage_kernel_table(stack, omega, z_g, z_p, z_level, rho_max, *, k_table=None,
                         tau_tab=_UNSET, c_n=_UNSET, n_start=_UNSET, n_max=_UNSET,
                         max_split=_UNSET, c_lambda=_UNSET, engine="auto", **driver):
    """Port kernel table of P^Phi(rho; z_g, z_p | z_level) in rho, piecewise Chebyshev.

    Implements: AA-028a
    Decision: D52, D93, D95, D131, D132, D134, D172, D182

    port-excitation.md Sec. 5 step 1 with mom-assembly.md Sec. 5.5 steps 4-8 and "Port tables"
    (start pieces, Lobatto nodes, coefficients, estimate, doubling, halving, chop, floor, limit,
    look-up and report: the rule of the K tables, by the private helpers of `pymom.tables`, with
    |P^Phi| in place of |K| in the node tolerance). P^Phi = S_0{P~^Phi} (AA-035) with P~^Phi of
    `voltage_kernel_spectral` at z' = z_level. Every sample is one driver call, each rho once.

    Same level (z_level == z_p): the pieces hold h = rho P^Phi = C_s/(2 pi) + rho F_P, C_s that
    of K^Phi at z_p (`k_table.c_s`), each node F_P = S_0{P~^Phi - C_s/k_rho} by one regular-part
    `sommerfeld.s0` call (zeta = 0, that C_s, retry not set, the driver keywords in
    `k_table.settings`); F_P(0) by one call at rho = 0, made first (Q358 (a)), h(0) = C_s/(2 pi)
    exactly. Node tolerance rho (max(tau_tab |P^Phi|, c_n N) + 2 E), |P^Phi| = |C_s/(2 pi rho) +
    F_P|, tau_tab |C_s/(2 pi)| at rho = 0. `k_table` is the `tables.KernelTable` of K^Phi at
    (z_p | z_p) (the table of C): the table takes from it tau_tab, c_n, n_start, n_max,
    max_split, c_lambda, the driver keywords and C_s (Q202, Q359 (a)), none of which can be
    given; its values, pieces and accuracy are not used. Scale s = d(z_p) (D97), the K^Phi
    table's: at its rho_max the start pieces are those of the K^Phi table.
    Other level (z_level outside the closed span [z_g, z_p]): the pieces hold P^Phi, one `s0`
    call per node with zeta the distance from z_level to the nearest end z_e of the span
    (stretched in uniaxial layers, `greens._distance`; D182) and retry set (Q199); K_s = 0; scale s
    = min(d(z_e), d(z_level), zeta) (Q362 (a)); the six table
    settings from the keywords, defaults those of `tables.kernel_table` (D131 (v)).
    Stated accuracy: max(tau_tab, the largest floor ratio of a floor piece), inf with a piece at
    the limit (D132, D93; the table's own, D134 (v)).
    `engine` chooses between the two ways to make the driver values, as `tables.kernel_table`
    (mom-assembly.md Sec. 5.5 "Two ways to make the node values"; D172). It is this table's own: the
    way of `k_table` does not matter and is not copied.

    stack   : `pymom.tl.Stack`, isotropic or uniaxial layers
    omega   : angular frequency, rad/s, > 0
    z_g, z_p: the span, m, z_g < z_p inside the stack; z_p not on a `pec` or metal plane (z_g may
              be)
    z_level : the conductor level, m: == z_p, or outside [z_g, z_p]; not on a `pec` or metal plane
    rho_max : upper end of the range, m, > 0
    k_table : the K^Phi table (same level only; kind "k_phi", z_m = z_n = z_p, its rho_max
              >= rho_max, its c_s the C_s of K^Phi at z_p of `stack`); must be None for another
              level
    tau_tab, c_n, n_start, n_max, max_split, c_lambda : other level only (defaults
              `tables.TAU_TAB`, `C_N`, `N_START`, `N_MAX`, `MAX_SPLIT`, `C_LAMBDA`), checked as
              `tables.kernel_table` checks them; with k_table any of them given raises, also at
              its default value (Q202)
    engine  : "auto" (default), "native" or "python", for both levels, with k_table too
    driver  : other level only: a, c_h, c_retry, path_options, tail_options, passed to `s0`
              unchanged (its defaults apply when not given); with k_table any given raises
    Returns a `VoltageKernelTable`.

    Raises ValueError before any driver call for: an unknown engine; "native" where the C++ cannot
    be used (the reason); stack not a `pymom.tl.Stack` or with a layer in which nothing
    decays (as `tables.kernel_table`); omega or rho_max not a finite real number > 0; z_g, z_p or
    z_level not a finite real number or beyond a `pec` or metal
    plane; z_g >= z_p; z_p or z_level on such a plane; z_level inside the span or == z_g (Sec. 4.5:
    not derived; opposite sign of the singular part); k_table missing for the same level or given
    for another, not a `tables.KernelTable`, not of kind "k_phi", not at (z_p | z_p) or with rho_max
    < rho_max; with k_table, any table setting or driver keyword given (the factor, depth and
    start-grid keywords of the table before WP-08h among them), a k_table whose c_s differs from the
    C_s of K^Phi at z_p of `stack` (`greens._static_constant`; a k_table of another stack), or a
    k_table whose six settings fail the guards below (an altered table); without it, tau_tab not a
    finite real number > 0, c_n not finite >= 0, n_start not an integer >= 2, n_max not an integer
    n_start * 2**k or above `tables.N_MAX_LIMIT`, max_split not an integer 0 ...
    `tables.MAX_SPLIT_LIMIT`, c_lambda not finite > 0, or an unknown driver keyword (the keywords of
    the table before WP-08h among them); more than `tables.MAX_START_PIECES` start pieces (the
    message names c_lambda). After a driver call: its errors, passed on; no partial table is
    returned. That k_table belongs to the same stack and omega is checked only through its c_s: a
    k_table of a stack with the same media at z_p, or of another omega, is not detected (the table
    holds neither stack nor omega; WP-07a Sec. 4a).
    """
    tables._check_engine(engine)
    greens._check_stack(stack)
    omega = _checks.positive("omega", omega)
    z_g, z_p = _check_span(stack, z_g, z_p)
    z_level = _checks.real("z_level", z_level)
    stack.layer_of(z_level)
    _check_not_pec(stack, "z_p", z_p)
    _check_not_pec(stack, "z_level", z_level)
    same_level = z_level == z_p
    if not same_level and z_g <= z_level <= z_p:
        raise ValueError(
            f"z_level = {z_level!r} lies in the span [z_g, z_p] = [{z_g!r}, {z_p!r}]: only "
            "z_level = z_p or a level outside the span is derived (port-excitation.md "
            "Sec. 4.5)")
    rho_max = _checks.positive("rho_max", rho_max)
    given = {name: val for name, val in (("tau_tab", tau_tab), ("c_n", c_n),
                                         ("n_start", n_start), ("n_max", n_max),
                                         ("max_split", max_split), ("c_lambda", c_lambda))
             if val is not _UNSET}

    if same_level:
        if k_table is None:
            raise ValueError("z_level == z_p needs k_table, the K^Phi table at (z_p | z_p) "
                             "(port-excitation.md Sec. 5 step 1, D134)")
        if not isinstance(k_table, tables.KernelTable):
            raise ValueError(f"k_table must be a pymom.tables.KernelTable, got {k_table!r}")
        if k_table.kind != "k_phi":
            raise ValueError(f"k_table must be of kind 'k_phi', got {k_table.kind!r}")
        if not (k_table.z_m == z_p and k_table.z_n == z_p):
            raise ValueError(f"k_table is built for ({k_table.z_m!r} | {k_table.z_n!r}), not "
                             f"for (z_p | z_p) = ({z_p!r} | {z_p!r})")
        if not k_table.rho_max >= rho_max:
            raise ValueError(f"k_table.rho_max = {k_table.rho_max!r} is below rho_max = "
                             f"{rho_max!r}")
        if given or driver:
            raise ValueError(
                f"with k_table the table settings are those of k_table (Q202); given: "
                f"{sorted(list(given) + list(driver))!r}")
        c_s_phi = greens._static_constant("phi", stack, z_p)
        if c_s_phi != k_table.c_s:
            raise ValueError(
                f"k_table.c_s = {k_table.c_s!r} differs from the C_s of K^Phi at z_p of this "
                f"stack, {c_s_phi!r}: k_table belongs to another stack (WP-07b Sec. 4b)")
        tau_tab, c_n, n_start, n_max, max_split, c_lambda = tables._check_settings(
            k_table.tau_tab, k_table.c_n, k_table.n_start, k_table.n_max, k_table.max_split,
            k_table.c_lambda)
        driver = {key: val for key, val in k_table.settings.items()
                  if key in tables._SAME_LEVEL_KEYWORDS}
        settings = dict(k_table.settings)
        settings.pop("engine", None)
        c_s = k_table.c_s
        scale = tables._scale(stack, z_p, z_p)
    else:
        if k_table is not None:
            raise ValueError(f"k_table is for z_level == z_p only; z_level = {z_level!r} lies "
                             f"outside the span [{z_g!r}, {z_p!r}]")
        tau_tab, c_n, n_start, n_max, max_split, c_lambda = tables._check_settings(
            given.get("tau_tab", TAU_TAB), given.get("c_n", C_N),
            given.get("n_start", N_START), given.get("n_max", N_MAX),
            given.get("max_split", MAX_SPLIT), given.get("c_lambda", C_LAMBDA))
        unknown = sorted(k for k in driver if k not in _OTHER_LEVEL_DRIVER)
        if unknown:
            raise ValueError(f"driver keyword(s) {unknown!r} not taken; allowed: "
                             f"{list(_OTHER_LEVEL_DRIVER)!r}")
        settings = tables._non_default_settings(tau_tab, c_n, n_start, n_max, max_split,
                                                c_lambda)
        for key, val in driver.items():
            if val != _OTHER_LEVEL_DRIVER[key]:
                settings[key] = val
        z_e = z_p if z_level > z_p else z_g
        zeta = greens._distance(stack, z_e, z_level)
        c_s = 0.0
        scale = tables._scale(stack, z_e, z_level)
    wavelength = tables._wavelength(stack, omega)
    spans = tables._start_pieces(rho_max, scale, wavelength, c_lambda)

    if engine != "auto":
        settings["engine"] = engine

    def single(rho):
        """The driver result of Python at rho."""
        if same_level:
            return _same_level_value(stack, omega, rho, z_g, z_p, c_s, driver)
        return _voltage_value(stack, omega, rho, z_g, z_p, z_level, zeta, driver)

    def many(rhos):
        """The driver values of the C++ at the distances `rhos` (`_native.driver_values`)."""
        from pymom import _native  # here, as `_native` imports `pymom.mom` and `pymom.tables`

        return _native.driver_values(stack, omega, "p_phi", rhos, z_g=z_g, z_p=z_p,
                                     z_source=z_level, zeta=0.0 if same_level else zeta,
                                     c_s=c_s if same_level else None, retry=not same_level,
                                     **driver)

    direct = tables._NodeValues(f"port table p_phi ({z_g!r}, {z_p!r} | {z_level!r})", engine, stack,
                                single, many)
    f_zero = None
    if same_level:
        direct.ask([0.0])
        f_zero = direct(0.0).value

    run = tables._chebyshev(direct, direct.cache, spans, same_level, c_s, tau_tab, c_n, n_start,
                            n_max, max_split, direct.ask)
    way, reason = direct.way()

    return VoltageKernelTable(
        kind="p_phi", z_g=z_g, z_p=z_p, z_level=z_level, rho_max=rho_max,
        same_level=same_level, c_s=c_s, pieces=run.pieces, starts=run.starts, f_zero=f_zero,
        tau_tab=tau_tab, c_n=c_n, n_start=n_start, n_max=n_max, max_split=max_split,
        c_lambda=c_lambda, scale=scale, wavelength=wavelength,
        max_node_error=run.max_node_error, driver_calls=len(direct.cache),
        floor_pieces=run.floor_pieces, max_floor_ratio=run.max_floor_ratio,
        max_split_reached=run.max_split_reached, depth_limit_pieces=run.depth_limit_pieces,
        accuracy=run.accuracy, settings=settings, engine=way, engine_reason=reason)


# =================================================== filament ports (WP-07b: AD-149 ... AD-153)


GMD_SQUARE = 0.447
"""The geometric mean distance of a square from itself, in units of its side
(port-excitation.md Sec. 4.4). Enters only the reported estimate of what D58 leaves out
(`PortImpedance.reactance_estimate`); not an accuracy setting (WP-07b Sec. 5).

Implements: AD-153
Decision: D62
"""


@dataclass(frozen=True)
class FilamentPort:
    """A vertical filament of unit current (1 A, upwards) from z_g to z_p at the lateral
    point rho_e = (x, y), spread over a feed area of whole cells on the level z_p (D57, D61).

    Implements: AD-150
    Decision: D57, D61, D62

    port-excitation.md Sec. 4.1, 4.3. Geometry only: nothing about a stack or a mesh is
    checked here (`b_filament`, `port_kernels` and `port_impedance` do that).

    x, y : the point rho_e, m, finite real numbers
    z_p  : the conductor level, m (the upper end of the filament)
    z_g  : the reference, m, z_g < z_p (the lower end); `port_impedance` needs the bottom
           `pec` or metal plane of the stack (Sec. 4.5, Q210)
    s    : the feed size, m, > 0, or None (D61: the feed area is the cells whose centroid lies
           in the closed axis-parallel square of side s centred on rho_e, both put on the
           mesh's grid, Q405; without s, or if that set is empty, the cells whose closed
           rectangle contains rho_e)
    r_0  : the probe radius, m, > 0, or None (D62: only the reported estimate uses it)

    Raises ValueError for: x, y, z_p or z_g not a finite real number (a bool included,
    `_checks.real`); z_g >= z_p; s or r_0 given and not a finite real number > 0. The stored
    values are floats (s, r_0 None when not given).
    """

    x: float
    y: float
    z_p: float
    z_g: float
    s: object = None
    r_0: object = None

    def __post_init__(self):
        values = {name: _checks.real(name, getattr(self, name))
                  for name in ("x", "y", "z_p", "z_g")}
        if not values["z_g"] < values["z_p"]:
            raise ValueError(f"a filament port needs z_g < z_p, got z_g = {self.z_g!r}, "
                             f"z_p = {self.z_p!r}")
        for name in ("s", "r_0"):
            val = getattr(self, name)
            values[name] = None if val is None else _checks.positive(name, val)
        for name, val in values.items():
            object.__setattr__(self, name, val)


def _port_point(mesh, port):
    """The port point rho_e on the mesh's grid (Q299 (a)): (k_x, x, k_y, y), grid integers and m.
    Serves `b_filament`, `port_impedance` and `pymom.deembed.deembed` (`_feed_area`)."""
    k_x, x = mom._on_grid("the port point x", port.x, mesh.grid)
    k_y, y = mom._on_grid("the port point y", port.y, mesh.grid)
    return k_x, x, k_y, y


def _centred_cells(mesh, port):
    """The cells of level z_p whose centroid lies in the closed axis-parallel square of side s
    centred on rho_e (D61, Q405; the test of `_feed_area`), ascending; [] without s, or if there is
    none: the feed area then follows the mesh. Serves `b_filament`, `port_impedance`,
    `pymom.deembed.deembed` (`_feed_area`) and `pymom.refine.refine_circuit`."""
    k_x, x, k_y, y = _port_point(mesh, port)
    level = [k for k, c in enumerate(mesh.cells) if c[4] == port.z_p]
    chosen = []
    if port.s is not None:
        s = mom._on_grid("the feed size s", port.s, mesh.grid)[0]
        for k in level:
            x0, y0, x1, y1 = (round(v * mesh.grid) for v in mesh.cells[k][:4])  # exact (D114)
            if abs(x0 + x1 - 2 * k_x) <= s and abs(y0 + y1 - 2 * k_y) <= s:
                chosen.append(k)
    return chosen


def _feed_area(mesh, port):
    """The feed area of a port on a mesh (D61 by the rule of Q207). Serves `b_filament`,
    `port_impedance` and `pymom.deembed.deembed`.

    Only the cells on level z_p are considered. First, the cells whose closed rectangle
    contains rho_e (`mom._inside_closed`); none → ValueError (Q207 (d)), with or without s.
    With s: the cells whose centroid lies in the closed axis-parallel square of side s centred on
    rho_e, border included: |x0 + x1 - 2 x_e| <= s and |y0 + y1 - 2 y_e| <= s, in grid integers, so
    the answer does not depend on where the mesh lies (Q405). Without s, or if that set is empty:
    the cells containing rho_e (one inside a cell, two on an edge, up to four on a corner, three
    at an L corner). Returns (cells sorted ascending as a tuple, A_e the sum of their areas
    `mom._area` in that order, sqrt(A_e)).

    The port point rho_e (Q299 (a)) and the feed size s (Q405) are put on the mesh's grid
    (`mom._on_grid` with `mesh.grid`) before the containment and centroid tests; one beyond the
    grid range raises its ValueError naming the port point or the feed size.
    """
    _, x, _, y = _port_point(mesh, port)
    z = port.z_p
    level = [k for k, c in enumerate(mesh.cells) if c[4] == z]
    containing = [k for k in level if mom._inside_closed(mesh.cells[k], x, y)]
    if not containing:
        raise ValueError(f"the port point ({x!r}, {y!r}) lies in no cell of level z_p = {z!r} "
                         "(D61, Q207 (d))")
    chosen = _centred_cells(mesh, port)
    if not chosen:
        chosen = containing
    cells = tuple(sorted(chosen))
    area = 0.0
    for k in cells:
        area += mom._area(mesh, k)
    return cells, area, math.sqrt(area)


def _check_ports(ports):
    """`ports` checked: a non-empty sequence of `FilamentPort`; returned as a tuple. Serves
    `port_kernels`, `port_impedance` and `pymom.sweep.frequency_sweep`."""
    if isinstance(ports, (str, bytes)) or not isinstance(ports, Sequence):
        raise ValueError(f"ports must be a sequence of FilamentPort, got {ports!r}")
    ports = tuple(ports)
    if not ports:
        raise ValueError("ports must hold at least one FilamentPort")
    for n, port in enumerate(ports):
        if not isinstance(port, FilamentPort):
            raise ValueError(f"ports[{n}] must be a pymom.ports.FilamentPort, got {port!r}")
    return ports


def _check_spans(stack, spans):
    """Every span (z_g, z_p) checked as `voltage_kernel_table` checks one: both in the stack,
    z_g < z_p (`_check_span`), z_p not on a `pec` or metal plane. Serves `port_kernels` and
    `port_impedance`."""
    for z_g, z_p in spans:
        _check_span(stack, z_g, z_p)
        _check_not_pec(stack, "z_p", z_p)


def _check_port_levels(mesh, stack, spans):
    """The rooftop levels of the mesh (`mom._rooftop_levels`) checked against the stack
    (`mom._check_level`), then: every z_p of the spans is a rooftop level, and no rooftop
    level lies below a z_p (Q210 (b): inside the span a via through a clearance hole,
    port-excitation.md Sec. 4.5). Serves `port_kernels`, `b_filament` (one span, WP-07b fix
    C1) and `port_impedance`. Returns the levels (sorted)."""
    levels = mom._rooftop_levels(mesh)
    for z in levels:
        mom._check_level(stack, z)
    for _, z_p in spans:
        if z_p not in levels:
            raise ValueError(f"z_p = {z_p!r} is not a level of the mesh that carries a rooftop "
                             f"(levels {list(levels)!r})")
        below = [z for z in levels if z < z_p]
        if below:
            raise ValueError(f"rooftop level(s) {below!r} below the port level z_p = {z_p!r}: "
                             "not modelled (port-excitation.md Sec. 4.5, Q210 (b))")
    return levels


def _check_k_tables(mesh, spans, kernels):
    """`kernels` checked as `port_kernels` needs it: a mapping holding ("k_phi", z_p, z_p) for
    every span's z_p, each a `tables.KernelTable` of kind "k_phi" at (z_p | z_p) with rho_max
    >= the corner distance of the bounding box of level z_p with itself (`mom._level_box`,
    `mom._max_lateral`, AD-145b). Serves `port_kernels` and `port_impedance`."""
    if not isinstance(kernels, Mapping):
        raise ValueError(f"kernels must be a mapping (kind, z_m, z_n) -> table, got {kernels!r}")
    for _, z_p in spans:
        key = ("k_phi", z_p, z_p)
        if key not in kernels:
            raise ValueError(f"kernels has no entry {key!r} (the K^Phi table of the matrix at "
                             "the port level, D63)")
        k_table = kernels[key]
        if not isinstance(k_table, tables.KernelTable):
            raise ValueError(f"kernels[{key!r}] must be a pymom.tables.KernelTable, got "
                             f"{k_table!r}")
        if k_table.kind != "k_phi" or not (k_table.z_m == z_p and k_table.z_n == z_p):
            raise ValueError(f"kernels[{key!r}] is of kind {k_table.kind!r} at "
                             f"({k_table.z_m!r} | {k_table.z_n!r}), not 'k_phi' at "
                             f"({z_p!r} | {z_p!r})")
        box = mom._level_box(mesh, z_p)
        need = mom._max_lateral(box, box)
        if not k_table.rho_max >= need:
            raise ValueError(f"kernels[{key!r}].rho_max = {k_table.rho_max!r} is below the "
                             f"rho_max {need!r} of level z_p = {z_p!r} (AD-145b)")


def port_kernels(mesh, ports, kernels, stack, omega, *, engine="auto"):
    """The port kernel tables a set of filament ports needs, keyed as `b_filament` and
    `port_impedance` look them up.

    Implements: AD-152a
    Decision: D134

    port-excitation.md Sec. 5 step 1 with the rho_max rule of mom-assembly.md Sec. 5.5 step 3
    (AD-145b), restricted by Q210: for each distinct span (z_g, z_p) of the ports (ascending)
    and each level z of `mesh` that carries a rooftop (ascending):
    - z == z_p: `voltage_kernel_table(stack, omega, z_g, z_p, z, rho_max,
      k_table=kernels[("k_phi", z_p, z_p)])` with rho_max = that k_table's own rho_max: a
      piecewise Chebyshev table of rho P^Phi with its own pieces, whose settings (tau_tab, c_n,
      n_start, n_max, max_split, c_lambda, the driver keywords) and C_s are those of the K^Phi
      table of the matrix (D134; Q202, Q359 (a)); at that rho_max its start pieces are the
      K^Phi table's;
    - z > z_p: `voltage_kernel_table(stack, omega, z_g, z_p, z, rho_max)`, a piecewise
      Chebyshev table of P^Phi (D134) with the default table settings (Q210 (c)) and rho_max
      the distance of the farthest corners of the
      bounding boxes of the cells on z_p and on z (`mom._level_box`, `mom._max_lateral`);
    - z < z_p: refused (Q210 (b)), before any table is built.

    mesh    : `pymom.mom.Mesh`
    ports   : a non-empty sequence of `FilamentPort`
    kernels : mapping holding ("k_phi", z_p, z_p) for every span's z_p (e.g. from
              `mom.mesh_kernels`, the tables of C); other keys are ignored
    stack   : `pymom.tl.Stack` (isotropic or uniaxial layers)
    omega   : angular frequency, rad/s, > 0
    engine  : "auto" (default), "native" or "python": the way every table is made
              (`voltage_kernel_table`), whatever that of `kernels`
    Returns a dict ("p_phi", z_g, z_p, z) -> `VoltageKernelTable`.

    Raises ValueError, before the first table is built, for: an unknown engine; mesh not a `Mesh`;
    ports not a non-empty sequence of `FilamentPort`; a bad stack (as `greens._check_stack`); omega
    not a finite real number > 0; a span with z_g or z_p outside the stack or z_p on a `pec` or
    metal plane; a rooftop level beyond or on such a plane (`mom._check_level`); a z_p that is not a
    rooftop level of the mesh; a rooftop level below a z_p; kernels not a mapping, without ("k_phi",
    z_p, z_p), or that entry not a `tables.KernelTable` of kind "k_phi" at (z_p | z_p) with rho_max
    >= the corner distance of level z_p's bounding box with itself. While building: the errors of
    `voltage_kernel_table` (driver errors among them), passed on; no partial dict is returned. That
    kernels belong to the same stack and omega is checked only through the C_s of the k_table
    (`voltage_kernel_table`, WP-07b Sec. 4b).
    """
    tables._check_engine(engine)
    mom._check_mesh(mesh)
    ports = _check_ports(ports)
    greens._check_stack(stack)
    omega = _checks.positive("omega", omega)
    spans = sorted({(port.z_g, port.z_p) for port in ports})
    _check_spans(stack, spans)
    levels = _check_port_levels(mesh, stack, spans)
    _check_k_tables(mesh, spans, kernels)
    boxes = {z: mom._level_box(mesh, z) for z in levels}
    built = {}
    for z_g, z_p in spans:
        k_table = kernels[("k_phi", z_p, z_p)]
        for z in levels:
            if z == z_p:
                built[("p_phi", z_g, z_p, z)] = voltage_kernel_table(
                    stack, omega, z_g, z_p, z, k_table.rho_max, k_table=k_table, engine=engine)
            else:
                rho_max = mom._max_lateral(boxes[z_p], boxes[z])
                built[("p_phi", z_g, z_p, z)] = voltage_kernel_table(
                    stack, omega, z_g, z_p, z, rho_max, engine=engine)
    return built


@dataclass(frozen=True)
class FilamentExcitation:
    """Result of `b_filament`.

    Implements: AD-149, AD-152

    b          : the excitation vector, an N complex NumPy array, V (unit filament current)
    feed_cells : the cells of the feed area (sorted tuple of cell indices, D61)
    feed_area  : A_e, m^2
    side       : the equivalent side sqrt(A_e), m (Q215)
    near, far  : the number of distinct port cell-pair integrals I_P of near and of far cell
                 pairs (each once per call; the position of the pair, not the rule that computed
                 it, as `mom.MatrixResult`)
    max_cell_d : the largest `cell_d` of the near integrals; 0.0 if none
    reported   : sorted tuple of strings: the cell-pair reports (D55; product rule only, Q371)
                 and "feed area follows the mesh" for a port without s (port-excitation.md
                 Sec. 4.3)
    settings   : the `orders` entries given, and under "port_tables" the non-default settings
                 of the port tables used, {key: copy of the table's `settings`} for each
                 table whose `settings` is not empty (D50; absent if there is none)
    engine     : the way the integrals I_P were made: "native" (the C++) or "python" (D173)
    engine_reason : why `engine` "auto" took Python, else ""
    """

    b: np.ndarray
    feed_cells: tuple
    feed_area: float
    side: float
    near: int
    far: int
    max_cell_d: float
    reported: tuple
    settings: dict
    engine: str = "python"
    engine_reason: str = ""


@dataclass(frozen=True)
class PortImpedance:
    """Result of `port_impedance`.

    Implements: AD-153
    Decision: D58, D62

    z          : Z = Z_dir - B^T C^-1 B, an M x M complex NumPy array, Ohm (not symmetrised)
    z_dir      : the direct term Z_dir, M x M, Ohm (port-excitation.md Sec. 4.4)
    b          : B, the N x M matrix of the excitation vectors (column m: port m), V
    x          : X = C^-1 B, the N x M matrix of the coefficient vectors (column m: the alpha
                 of port m driven by its unit filament current; Sec. 4.4, Sec. 5 step 3), A;
                 the alpha of `mom.solve` from which z is formed (WP-V1, Q257 (a))
    feed_cells, feed_area, side : per port (tuples of length M), as `FilamentExcitation`
    z_dir_jj   : per port, Z_dir,jj (Ohm)
    amplification : per port, |Z_dir,jj| / |Z_jj| (math.inf if Z_jj == 0): the relative
                 error of Z_dir,jj is multiplied by it in Z_jj (Sec. 4.4)
    reactance_estimate : per port, the estimate (omega mu_0 h / (2 pi)) ln(GMD_SQUARE side /
                 r_0) of what D58 leaves out, Ohm, h = z_p - z_g, when r_0 is given, else None;
                 an estimate (D62), **not added** to z
    asymmetry  : max |Z - Z^T| (Ohm; reported, Sec. 5 step 4)
    residual, condition : of the `mom.solve` call (all M columns)
    near, far  : the number of distinct port cell-pair integrals of near and of far cell pairs,
                 as `FilamentExcitation`
    max_cell_d : the largest `cell_d` of the near integrals; 0.0 if none
    reported   : sorted tuple of strings: cell-pair reports (D55; product rule only, Q371) and
                 "feed area follows the mesh" for each port without s
    settings   : the `orders` used, those recorded in the matrix's settings, and under
                 "port_tables" the non-default settings of the port tables used, as
                 `FilamentExcitation` (D50)
    engine, engine_reason : of the integrals of B and Z_dir, as `FilamentExcitation`; the way of the
                 matrix stands in `mom.MatrixResult`
    """

    z: np.ndarray
    z_dir: np.ndarray
    b: np.ndarray
    x: np.ndarray
    feed_cells: tuple
    feed_area: tuple
    side: tuple
    z_dir_jj: tuple
    amplification: tuple
    reactance_estimate: tuple
    asymmetry: float
    residual: float
    condition: float
    near: int
    far: int
    max_cell_d: float
    reported: tuple
    settings: dict
    engine: str = "python"
    engine_reason: str = ""


def _rooftop_cells(mesh):
    """The cells of the rooftops (each cell once, ascending). Serves `b_filament` and
    `port_impedance` (through `_excitation_checks`)."""
    return sorted({cell for roof in mesh.rooftops for cell in roof[:2]})


def _check_pair_table(mesh, port_tables, key, a, b, checked):
    """The port table under `key` checked for the cell pair (a, b) in the observation-cell
    order (lower index first) by `mom._check_kernel` (kind "p_phi", same_level, rho_max),
    once per (key, lower, higher) in `checked`; a missing key raises ValueError. Serves
    `b_filament` and `port_impedance` (through `_excitation_checks`)."""
    lo, hi = min(a, b), max(a, b)
    if (key, lo, hi) in checked:
        return
    if key not in port_tables:
        raise ValueError(f"port_tables has no entry {key!r} (see port_kernels)")
    mom._check_kernel(port_tables[key], mesh.cells[lo], mesh.cells[hi], "p_phi")
    checked.add((key, lo, hi))


def _excitation_checks(mesh, ports, port_tables, stack, direct):
    """The checks of `b_filament` (one port) and `port_impedance` that need the mesh, before
    any integral: each port's span in the stack with z_g < z_p (`_check_span`) and z_p not on
    a `pec` or metal plane (`mom._check_level`); the level of every rooftop cell
    (`mom._check_level`); port_tables a mapping; each port's feed area (`_feed_area`); every
    needed port table present and checked for each of its cell pairs (`_check_pair_table`): for b
    the pairs (feed cell, rooftop cell) with the table of the rooftop cell's level; if `direct`,
    also the pairs (feed cell of port j, feed cell of port k) with the table of port j's span at
    port k's level (Z_dir). Serves `b_filament` and `port_impedance`. Returns the feed areas
    (one per port, as `_feed_area`)."""
    for port in ports:
        _check_span(stack, port.z_g, port.z_p)
        mom._check_level(stack, port.z_p)
    roof_cells = _rooftop_cells(mesh)
    for cell in roof_cells:
        mom._check_level(stack, mesh.cells[cell][4])
    if not isinstance(port_tables, Mapping):
        raise ValueError(f"port_tables must be a mapping ('p_phi', z_g, z_p, z) -> table, got "
                         f"{port_tables!r}")
    feeds = [_feed_area(mesh, port) for port in ports]
    checked = set()
    for port, feed in zip(ports, feeds):
        for e in feed[0]:
            for p in roof_cells:
                key = ("p_phi", port.z_g, port.z_p, mesh.cells[p][4])
                _check_pair_table(mesh, port_tables, key, e, p, checked)
    if direct:
        for port_j, feed_j in zip(ports, feeds):
            for port_k, feed_k in zip(ports, feeds):
                key = ("p_phi", port_j.z_g, port_j.z_p, port_k.z_p)
                for e in feed_j[0]:
                    for e2 in feed_k[0]:
                        _check_pair_table(mesh, port_tables, key, e, e2, checked)
    return feeds


@dataclass(frozen=True)
class _PortPairs:
    """The cell pairs of one call, one span for all its ports (`_port_pairs`). Serves `b_filament`
    and `port_impedance`.

    plan  : `mom._FillPlan` of the cells that carry a half function and of every feed cell (its
            functions 0, its kernels empty)
    span  : (z_g, z_p) of the ports
    feeds : int64 (F,), the feed cells of all ports, ascending, each once
    row, cell : int64 (n,), the pairs (feeds[row], cell) whose integral the call needs, each
            unordered pair once: of two feed cells the pair in the row of the lower index
    """

    plan: object
    span: tuple
    feeds: np.ndarray
    row: np.ndarray
    cell: np.ndarray

    def key(self, mesh, level):
        """The key of the port table for the cells of the level index `level`."""
        return ("p_phi", *self.span, mesh.levels[level])

    def geometry(self, mesh, which):
        """The pairs `which` (an index array into `row`, `cell`) with the cell of lower index as
        observation cell (the order of C, `mom._element_terms`): (first, second, key), the places of
        the two cells in `plan.cells` and int64 (6, m), the translation keys without the levels, as
        `mom._relative_corners` takes them."""
        a, b = self.feeds[self.row[which]], self.cell[which]
        place = np.zeros(len(mesh.cells), dtype=np.int64)
        place[self.plan.cells] = np.arange(len(self.plan.cells))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        first, second = place[lo], place[hi]
        p, q = self.plan.corners[:, first], self.plan.corners[:, second]
        return first, second, np.concatenate([p[2:] - p[:2], q[2:] - q[:2], q[:2] - p[:2]])


def _port_pairs(mesh, ports, feeds, direct):
    """The `_PortPairs` of checked ports with one span and their feed areas (`_feed_area`): each
    feed cell with each cell of a rooftop (b, Sec. 4.3) and, if `direct`, with each feed cell
    (Z_dir, Sec. 4.4), also one without a rooftop. Serves `b_filament` and `port_impedance`."""
    cells = np.array(sorted({cell for feed in feeds for cell in feed[0]}), dtype=np.int64)
    is_feed, used = (np.zeros(len(mesh.cells), dtype=bool) for _ in range(2))
    is_feed[cells] = True
    used[_rooftop_cells(mesh)] = True
    of_mesh = np.flatnonzero(used | is_feed)
    if direct:
        used |= is_feed
    columns = np.flatnonzero(used)
    row, cell = (np.repeat(np.arange(len(cells)), len(columns)), np.tile(columns, len(cells)))
    # two feed cells (e, e') with e' < e have come in the row of e', if e is one of the columns
    once = ~(is_feed[cell] & (cell < cells[row]) & used[cells[row]])
    plan = mom._cell_plan(mesh, of_mesh, np.zeros((2, len(mesh.cells)), dtype=np.int64))
    return _PortPairs(plan=plan, span=(ports[0].z_g, ports[0].z_p), feeds=cells, row=row[once],
                      cell=cell[once])


def _few_distances(mesh, pairs, table, first, second, key, gap, given):
    """I_P of many far cell pairs by the few distances (mom-assembly.md Sec. 5.6 'Few distances',
    AD-127c), as the matrix fill takes them (`mom._block_integrals`): the numbers of points of each
    pair, the pairs in groups of equal numbers, points and weights once per pair of sides. Every
    operation acts on each pair by itself (D150). first, second, key: of `_PortPairs.geometry`; gap:
    their 3-D distances. Serves `b_filament` and `port_impedance`. Returns a complex array."""
    p, q = mom._relative_corners(key, mesh.grid)
    points = mom._far_points(p, q, gap, mom._shortest_wavelength((table,)),
                             given.get("far_tol", mom.FAR_TOL))
    rules, places = mom._side_rules(pairs.plan, first, second, points, mesh.grid)
    values = np.zeros(len(gap), dtype=complex)
    for members, numbers, pieces in mom._far_groups((table,), p, q, points):
        values[members] = mom._far_moments((table,), pieces, q[:2, members],
                                           [rules[number] for number in numbers],
                                           places[:, members], ((0, "1", "1"),))[0]
    return values


def _python_integrals(mesh, stack, port_tables, given, pairs):
    """I_P of every pair of `pairs` by the Python code, weights "1", the cell of lower index as
    observation cell: the pair relative to the lower-left corner of that cell, from the grid
    integers, once per (port table, translation key) (mom-assembly.md Sec. 5.6 'Translation
    classes'; port-excitation.md Sec. 4.3 'Translation classes'). The far pairs by the few distances
    in arrays (`_few_distances`), where the rules of `mom._pair` ('Which rule', 'Which far rule')
    choose them; every other pair by one `mom._pair` pass per class. Serves `b_filament` and
    `port_impedance` (one call for b and Z_dir, Sec. 4.3 'Rule'). Returns (values, close, reports):
    complex (n,); bool (n,), True where the gap is within BORDER_GAP diameters; the set of reports
    (D55)."""
    values = np.zeros(len(pairs.row), dtype=complex)
    close = np.zeros(len(pairs.row), dtype=bool)
    reports = set()
    few = mom._rule_of(given) == "border" and mom._far_rule_of(given) == "moments"
    level_of = mesh.cell_level[pairs.cell]
    for level in np.unique(level_of).tolist():
        # the table of the level of the cell p (Sec. 4.3)
        table = port_tables[pairs.key(mesh, level)]
        which = np.flatnonzero(level_of == level)
        first, second, key = pairs.geometry(mesh, which)
        # one pair per translation key: the levels of the two cells, then `key`
        levels = mesh.cell_level[pairs.plan.cells[np.array([first, second])]]
        _, one, of_class = np.unique(np.concatenate([levels, key]), axis=1, return_index=True,
                                     return_inverse=True)
        first, second, key = first[one], second[one], key[:, one]
        gap = mom._gap(*mom._relative_corners(key, mesh.grid),
                       abs(mesh.levels[level] - pairs.span[1]))
        diameter = np.maximum(pairs.plan.diameter[first], pairs.plan.diameter[second])
        near = mom._within(gap, mom.BORDER_GAP, diameter)
        found = np.zeros(len(one), dtype=complex)
        far = ~near
        if not few or mom._shortest_wavelength((table,)) is None:
            far[:] = False
        for n in np.flatnonzero(~far).tolist():
            lo, hi = (int(pairs.plan.cells[place[n]]) for place in (first, second))
            _, p, q = mom._relative_cells(mesh, lo, hi)
            res = mom._pair(((table.kind, table, (("1", "1"),)),), stack, p, q, given)[
                (table.kind, "1", "1")]
            found[n] = res.value
            reports.update(res.reported)
        if far.any():
            found[far] = _few_distances(mesh, pairs, table, first[far], second[far], key[:, far],
                                        gap[far], given)
            for n in np.flatnonzero(~np.isfinite(found)).tolist():
                lo, hi = (pairs.plan.cells[place[n]] for place in (first, second))
                _checks.finite_value(f"cell-pair integral (far rule) is nan or inf, {table.kind!r} "
                                     f"with the weights '1', '1' of the cells {lo} and {hi}",
                                     complex(found[n]))
        values[which] = found[of_class.ravel()]
        close[which] = near[of_class.ravel()]
    return values, close, reports


@dataclass(frozen=True)
class _Integrals:
    """I_P of the pairs of a `_PortPairs`, however made (`_integrals`): values, complex (n,); close,
    bool (n,), True for a gap within BORDER_GAP diameters; reports, the set of the cell-pair reports
    (D55); engine, engine_reason as `FilamentExcitation`. Serves `b_filament` and
    `port_impedance`."""

    values: np.ndarray
    close: np.ndarray
    reports: set
    engine: str
    engine_reason: str


def _integrals(mesh, stack, port_tables, given, pairs, engine, prepared=None):
    """The `_Integrals` of `pairs` by the way that `engine` chooses, with the meaning of
    `mom.z_matrix` (port-excitation.md Sec. 4.3 'Two ways'): "auto", the C++ where it can be used,
    else Python; "native", the C++ or a ValueError with the reason; "python". An error of the C++ is
    raised, Python is not tried after it. prepared: as `_native.port_integrals`. Serves `b_filament`
    and `port_impedance`."""
    reason = ""
    if engine != "python":
        from pymom import _native  # here, as `_native` imports `pymom.mom`

        # the port table for the cells of each level (Sec. 4.3), the level of a feed cell without a
        # rooftop too: every port lies on a level with rooftops (`_check_port_levels`)
        of_level = {level: port_tables[pairs.key(mesh, level)] for level in pairs.plan.spans}
        reason = _native.why_not_ports(
            {pairs.key(mesh, level): table for level, table in of_level.items()}, given,
            len(pairs.plan.sides), len(mesh.rooftops))
        if reason is None:
            values, close = _native.port_integrals(mesh, stack, of_level, given, pairs.plan,
                                                   pairs.feeds, prepared=prepared)
            return _Integrals(values=values[pairs.row, pairs.cell],
                              close=close[pairs.row, pairs.cell], reports=set(), engine="native",
                              engine_reason="")
        if engine == "native":
            raise ValueError(reason)
    values, close, reports = _python_integrals(mesh, stack, port_tables, given, pairs)
    return _Integrals(values=values, close=close, reports=reports, engine="python",
                      engine_reason=reason)


def _integral_rows(mesh, pairs, values):
    """`values`, I_P of `pairs`, as they are looked up: a dict feed cell e -> the list of I_P(e, p)
    over all cells p of the mesh (0 where the call needs none). Of two feed cells the one value
    stands in both orders, so that Z_dir is symmetric. Serves `b_filament` and `port_impedance`."""
    rows = np.zeros((len(pairs.feeds), len(mesh.cells)), dtype=complex)
    place = np.full(len(mesh.cells), -1, dtype=np.int64)
    place[pairs.feeds] = np.arange(len(pairs.feeds))
    other = place[pairs.cell]
    both = other >= 0
    rows[other[both], pairs.feeds[pairs.row[both]]] = values[both]
    rows[pairs.row, pairs.cell] = values
    return dict(zip(pairs.feeds.tolist(), rows.tolist()))


def _b_column(mesh, integrals, omega, port, feed):
    """The excitation vector of one port for checked arguments (port-excitation.md Sec. 4.3):
    for each rooftop i, total = sum over the feed cells e (ascending) of the sum over p in
    (S_i^+, S_i^-) with sigma = +1, -1 of sigma I_P(e, p) / A_p, added in this order; then
    b_i = (total / A_e) / (j omega eps_0). integrals: I_P, of `_integral_rows`. Serves
    `b_filament` and `port_impedance`. Returns an N complex array."""
    cells, feed_area, _ = feed
    column = np.zeros(len(mesh.rooftops), dtype=complex)
    for i, (plus, minus, _) in enumerate(mesh.rooftops):
        total = 0j
        for e in cells:
            for p, sigma in ((plus, 1.0), (minus, -1.0)):
                total += sigma * integrals[e][p] / mom._area(mesh, p)
        column[i] = (total / feed_area) / (1j * omega * tl.EPS_0)
    return column


def _z_direct(integrals, omega, feeds):
    """The direct term Z_dir for checked arguments (port-excitation.md Sec. 4.4): for all j, k,
    total = sum over e in e_j, then e' in e_k (ascending) of I_P(e, e') with the table of the
    ports' span at their level; Z_dir,jk = (total / (A_j A_k)) / (j omega eps_0). integrals: I_P, of
    `_integral_rows`. Serves `port_impedance`. Returns an M x M complex array."""
    count = len(feeds)
    z_dir = np.zeros((count, count), dtype=complex)
    for j in range(count):
        for k in range(count):
            total = 0j
            for e in feeds[j][0]:
                for e2 in feeds[k][0]:
                    total += integrals[e][e2]
            z_dir[j, k] = (total / (feeds[j][1] * feeds[k][1])) / (1j * omega * tl.EPS_0)
    return z_dir


def _near_pairs(mesh, stack, pairs, close):
    """(number, max_cell_d) of the near pairs of `pairs` (mom-assembly.md Sec. 5.6 step 4, the
    position as `mom._classify` gives it, not the rule) and the largest cell size / d of them (D97;
    0.0 if there is none), from the numbers `mom._pair` takes. close: bool (n,), the pairs within
    BORDER_GAP diameters: every near pair is one of them, its gap being the distance of the levels.
    Serves `b_filament` and `port_impedance`."""
    count, max_cell_d = 0, 0.0
    which = np.flatnonzero(close)
    level_of = mesh.cell_level[pairs.cell[which]]
    d_p = mom._level_distance(stack, pairs.span[1])
    for level in np.unique(level_of).tolist():
        z = mesh.levels[level]
        first, second, key = pairs.geometry(mesh, which[level_of == level])
        p, q = mom._relative_corners(key, mesh.grid)
        touch = np.all(np.maximum(p[:2], q[:2]) <= np.minimum(p[2:], q[2:]), axis=0)
        dz = abs(z - pairs.span[1])
        diameter = np.maximum(pairs.plan.diameter[first], pairs.plan.diameter[second])
        near = touch & (dz < diameter)
        # a diameter equal to dz but for rounding: `_classify` itself, on the numbers of `_pair`
        for n in np.flatnonzero(touch & (np.abs(dz - diameter) <= mom._TIE * diameter)).tolist():
            lo, hi = (int(pairs.plan.cells[place[n]]) for place in (first, second))
            near[n] = mom._classify(*mom._relative_cells(mesh, lo, hi)[1:])[0]
        d = min(d_p, mom._level_distance(stack, z))
        if near.any() and math.isfinite(d):
            size = float(np.max([p[2:, near] - p[:2, near], q[2:, near] - q[:2, near]]))
            max_cell_d = max(max_cell_d, size / d)
        count += int(np.count_nonzero(near))
    return count, max_cell_d


def _pair_report(mesh, stack, pairs, found, ports, numbered):
    """The counts and reports of the distinct port cell-pair integrals (as `mom.z_matrix`; found:
    their `_Integrals`), plus "feed area follows the mesh" for each port without s
    (port-excitation.md Sec. 4.3), naming the port by its index in `ports` if `numbered`
    (`port_impedance`), without an index otherwise (`b_filament`, one port whose index it does
    not know). Serves `b_filament` and `port_impedance`. Returns (near, far, max_cell_d, sorted
    reports)."""
    near, max_cell_d = _near_pairs(mesh, stack, pairs, found.close)
    reports = set(found.reports)
    for n, port in enumerate(ports):
        if port.s is None:
            name = f"port {n}" if numbered else "the port"
            reports.add(f"{name}: no feed size s, the feed area follows the mesh (D61)")
    return near, len(pairs.row) - near, max_cell_d, tuple(sorted(reports))


def _result_settings(mesh, given, port_tables, pairs):
    """The `settings` of a result (D50): a copy of the orders given, plus "port_tables": {key:
    copy of the table's `settings`} for each port table used (ascending keys) whose `settings` is
    not empty (a kernel object without `settings` has none); the entry is absent when no table has one.
    Serves `b_filament` and `port_impedance`."""
    settings = dict(given)
    used = {}
    for level in np.unique(mesh.cell_level[pairs.cell]).tolist():
        key = pairs.key(mesh, level)
        table_settings = getattr(port_tables[key], "settings", None)
        if table_settings:
            used[key] = dict(table_settings)
    if used:
        settings["port_tables"] = used
    return settings


def b_filament(mesh, port, port_tables, stack, omega, *, orders=None, engine="auto"):
    """The excitation vector b of a filament port spread over its feed area.

    Implements: AD-149, AD-152
    Decision: D57, D61, D169, D173

    port-excitation.md Sec. 4.2, 4.3 (AD-149 by reciprocity, AD-152 in the project form): with
    the feed area e of D61 (`_feed_area`; cells e, area A_e) and for each rooftop i with cells
    p in (S_i^+, S_i^-), sigma_i^p = +1, -1 and A_p (mom-assembly.md Sec. 5.6 step 1,
    div T_i = sigma/A_p):
        b_i = (1/(j omega eps_0)) (1/A_e) sum_{e} sum_{p} sigma_i^p I_P(e, p) / A_p,
    I_P(e, p) the cell-pair integral of `mom.cell_pair_integral` (weights "1", rule and settings by
    `orders`: by default the border rule for close cells, the far rule beyond, D135;
    lo/hi the cell of lower/higher index: the observation-cell order of C, `mom._element_terms`),
    computed relative to lo's lower-left corner from the grid integers, one pass per translation
    class (mom-assembly.md Sec. 5.6 'Translation classes'; D128), table =
    port_tables[("p_phi", z_g, z_p, level of p)]; each distinct I_P once per call.
    Operation order: total = sum over e (ascending), then over p = S_i^+, S_i^- of
    sigma (I_P / A_p); b_i = (total / A_e) / (1j omega tl.EPS_0). (AD-151, the field of the
    port in the rooftop, is rung 7 and not implemented here, Q208.)

    Two ways to make the I_P (Sec. 4.3 'Two ways'; D173): the Python code, the reference for every
    number, or the C++ of the module pymom_native, which agrees with it to 1e-12 of the largest
    integral. `engine` chooses, with the meaning of `mom.z_matrix`: "auto", the C++ where it can be
    used, else Python; "native", the C++ or a ValueError with the reason; "python". The C++ cannot be
    used without the module or on a processor without AVX2, FMA3, BMI and BMI2; with the product rule
    in `orders`; with kernel objects other than `VoltageKernelTable`; and it is not used for a small
    mesh of many different side lengths (D169). `FilamentExcitation.engine` names the way taken,
    `engine_reason` why "auto" took Python. An error of the C++ is raised; Python is not tried after
    it.

    mesh        : `pymom.mom.Mesh`
    port        : `FilamentPort` (z_g need not lie on a plane here, Q217)
    port_tables : mapping ("p_phi", z_g, z_p, z) -> port kernel object (the interface of
                  `tables.KernelTable`, kind "p_phi"; e.g. from `port_kernels`), for every
                  level z of a rooftop cell
    stack       : `pymom.tl.Stack` (isotropic or uniaxial layers)
    omega       : angular frequency, rad/s, > 0
    orders      : None or a dict of settings of the cell-pair rules (`mom.cell_pair_integral`:
                  "pair_rule", "pair_tol", the orders of the far and near rule); for a Z use
                  those of C (Sec. 4.3 "Rule"; `port_impedance` does)
    engine      : "auto" (default), "native" or "python": the way to make the integrals (above)
    Returns a `FilamentExcitation`.

    Raises ValueError, before any cell-pair integral is computed, for: an unknown engine; "native"
    where the C++ cannot be used (the reason); mesh not a `Mesh`; port not
    a `FilamentPort`; a bad stack; omega not a finite real number > 0; bad orders (as
    `cell_pair_integral`); z_g or z_p outside the stack, or z_p on a `pec` or metal plane; a rooftop
    cell's level beyond or on such a plane; a z_p that is not a rooftop level of the mesh, or
    a rooftop level below z_p (Q210 (b), as `port_kernels`); port_tables not a mapping or
    without a needed
    key; a needed table without the kernel interface, not of kind "p_phi", with a wrong
    same_level or rho_max below a cell pair's lateral reach (`mom._check_kernel`); a port point
    or feed size beyond the grid range of the mesh (|v * mesh.grid| >= 2**51, `mom._on_grid`; the
    message names which); rho_e (on the mesh's grid, Q299 (a)) in no cell of level z_p (D61).
    After the integrals: a nan or inf cell-pair integral
    (`_checks.finite_value`). That the tables belong to this omega and stack is the
    caller's responsibility (not checkable, as WP-07a Sec. 4a).
    """
    mom._check_engine(engine)
    mom._check_mesh(mesh)
    if not isinstance(port, FilamentPort):
        raise ValueError(f"port must be a pymom.ports.FilamentPort, got {port!r}")
    greens._check_stack(stack)
    omega = _checks.positive("omega", omega)
    given = mom._check_orders(orders)
    feed = _excitation_checks(mesh, (port,), port_tables, stack, False)[0]
    _check_port_levels(mesh, stack, [(port.z_g, port.z_p)])
    pairs = _port_pairs(mesh, (port,), (feed,), False)
    found = _integrals(mesh, stack, port_tables, given, pairs, engine)
    column = _b_column(mesh, _integral_rows(mesh, pairs, found.values), omega, port, feed)
    near, far, max_cell_d, reported = _pair_report(mesh, stack, pairs, found, (port,), False)
    return FilamentExcitation(b=column, feed_cells=feed[0], feed_area=feed[1], side=feed[2],
                              near=near, far=far, max_cell_d=max_cell_d, reported=reported,
                              settings=_result_settings(mesh, given, port_tables, pairs),
                              engine=found.engine, engine_reason=found.engine_reason)


def _is_native(matrix):
    """True for a `pymom._native.NativeMatrix`, a matrix without entries in Python. Serves
    `port_impedance` and `pymom.sweep.frequency_sweep`."""
    from pymom import _native  # here, as `pymom.mom` does

    return isinstance(matrix, _native.NativeMatrix)


def _check_matrix(mesh, matrix):
    """The `matrix` argument of `port_impedance` checked: a `mom.MatrixResult` whose `matrix`
    is a finite N x N array with N = the number of rooftops of `mesh`, N >= 1, and whose
    `settings` pass `mom._check_orders`; or, from `pymom.sweep.frequency_sweep` only, a
    `pymom._native.NativeMatrix`, whose N and settings are looked at in the same way (its entries
    stay in the C++, which has checked them). Serves `port_impedance` and
    `pymom.sweep.frequency_sweep`. Returns the orders given."""
    native = _is_native(matrix)
    if not native and not isinstance(matrix, mom.MatrixResult):
        raise ValueError(f"matrix must be a pymom.mom.MatrixResult, got {matrix!r}")
    count = len(mesh.rooftops)
    if count < 1:
        raise ValueError("the mesh has no rooftop (N = 0)")
    if native:
        if matrix.unknowns != count:
            raise ValueError(f"the matrix has {matrix.unknowns} unknowns, the mesh {count}")
        return mom._check_orders(matrix.settings)
    c = np.asarray(matrix.matrix)
    if c.dtype.kind not in "iufc" or c.shape != (count, count):
        raise ValueError(f"matrix.matrix must be a numeric {count} x {count} array (N = the "
                         f"rooftops of the mesh), got dtype {c.dtype}, shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("matrix.matrix must hold finite numbers (no nan or inf)")
    return mom._check_orders(matrix.settings)


@dataclass(frozen=True)
class _PortExcitation:
    """Result of `_port_excitation`: everything of `PortImpedance` that needs no solution of
    C. Serves `port_impedance` and `pymom.sweep.frequency_sweep`.

    b, z_dir : B (N x M) and Z_dir (M x M), as `PortImpedance`
    feeds    : per port (feed cells, A_e, sqrt(A_e)) (`_feed_area`)
    estimates : per port `PortImpedance.reactance_estimate`
    near, far, max_cell_d, reported, settings, engine, engine_reason : as `PortImpedance`
    """

    b: np.ndarray
    z_dir: np.ndarray
    feeds: list
    estimates: list
    near: int
    far: int
    max_cell_d: float
    reported: tuple
    settings: dict
    engine: str
    engine_reason: str


def _port_excitation(mesh, ports, matrix, kernels, port_tables, stack, omega, *, engine="auto",
                     prepared=None):
    """B, Z_dir and the per-port reports of `port_impedance` (port-excitation.md Sec. 5 steps 2
    and 5) with all its checks, without the solve. Serves `port_impedance` and
    `pymom.sweep.frequency_sweep` (at a fill, AD-126a). Arguments and errors as
    `port_impedance` up to the solve; matrix may also be a `pymom._native.NativeMatrix`, as only N
    and the settings are used. engine: checked, as `port_impedance`; prepared: None, or the
    `pymom._native.Prepared` of that matrix. Returns a `_PortExcitation`."""
    mom._check_mesh(mesh)
    ports = _check_ports(ports)
    greens._check_stack(stack)
    omega = _checks.positive("omega", omega)
    heights = stack.heights
    for n, port in enumerate(ports):
        if not (stack.bottom in ("pec", "metal") and port.z_g == heights[0]):
            raise ValueError(f"ports[{n}].z_g = {port.z_g!r} is not on the bottom pec plane or "
                             "bottom metal plane of the stack (Q210 (a), port-excitation.md "
                             "Sec. 4.5)")
    levels_p = sorted({port.z_p for port in ports})
    if len(levels_p) != 1:
        raise ValueError(f"all ports must share one z_p (Q210 (a)), got {levels_p!r}")
    given = _check_matrix(mesh, matrix)
    spans = sorted({(port.z_g, port.z_p) for port in ports})
    _check_spans(stack, spans)
    _check_port_levels(mesh, stack, spans)
    _check_k_tables(mesh, spans, kernels)
    feeds = _excitation_checks(mesh, ports, port_tables, stack, True)
    for z_g, z_p in spans:
        same = port_tables[("p_phi", z_g, z_p, z_p)]
        k_c_s = kernels[("k_phi", z_p, z_p)].c_s
        if not same.c_s == k_c_s:
            raise ValueError(f"port_tables[('p_phi', {z_g!r}, {z_p!r}, {z_p!r})].c_s = "
                             f"{same.c_s!r} differs from kernels[('k_phi', {z_p!r}, {z_p!r})]"
                             f".c_s = {k_c_s!r}, the C_s of the K^Phi table of C "
                             "(port-excitation.md Sec. 5 step 1; D134)")

    pairs = _port_pairs(mesh, ports, feeds, True)
    found = _integrals(mesh, stack, port_tables, given, pairs, engine, prepared)
    integrals = _integral_rows(mesh, pairs, found.values)
    b = np.zeros((len(mesh.rooftops), len(ports)), dtype=complex)
    for m, (port, feed) in enumerate(zip(ports, feeds)):
        b[:, m] = _b_column(mesh, integrals, omega, port, feed)
    z_dir = _z_direct(integrals, omega, feeds)
    estimates = []
    for port, feed in zip(ports, feeds):
        if port.r_0 is None:
            estimates.append(None)
        else:
            h = port.z_p - port.z_g
            estimates.append(omega * tl.MU_0 * h / (2.0 * math.pi)
                             * math.log(GMD_SQUARE * feed[2] / port.r_0))
    near, far, max_cell_d, reported = _pair_report(mesh, stack, pairs, found, ports, True)
    return _PortExcitation(b=b, z_dir=z_dir, feeds=feeds, estimates=estimates, near=near,
                           far=far, max_cell_d=max_cell_d, reported=reported,
                           settings=_result_settings(mesh, given, port_tables, pairs),
                           engine=found.engine, engine_reason=found.engine_reason)


def port_impedance(mesh, ports, matrix, kernels, port_tables, stack, omega, *, engine="auto"):
    """The port impedance matrix Z = Z_dir - B^T C^-1 B of a set of filament ports.

    Implements: AD-153
    Decision: D57, D58, D61, D62, D169, D173

    port-excitation.md Sec. 4.4, Sec. 5 steps 2-5: B (N x M) by the code of `b_filament`,
    column m for port m; Z_dir,jk = (1/(j omega eps_0)) sum_{e in e_j} sum_{e' in e_k}
    I_P(e, e') / (A_j A_k) for all j, k (the full matrix), with the table of port j's span at
    port k's level; one I_P cache shared by all ports and Z_dir (each distinct integral once
    per call) and one pass per translation class (b_filament); I_P with the settings recorded in
    `matrix.settings` ("pair_rule", "pair_tol" and the orders among them: the rule of C, Sec. 4.3
    "Rule"). Then **one** `mom.solve(matrix.matrix,
    B)` for the M columns, X its alpha, and Z = Z_dir - B^T X (in this operation order:
    `z_dir - b.T @ alpha`); X is returned as the field `x` (WP-V1, Q257 (a)). No
    symmetrisation:
    max |Z - Z^T| is reported (Sec. 5 step 4). Per port (Sec. 5 step 5): feed cells, A_e,
    sqrt(A_e), Z_dir,jj, |Z_dir,jj|/|Z_jj|, and with r_0 the D62 estimate
    omega * tl.MU_0 * h / (2 pi) * ln(GMD_SQUARE * side / r_0) (in this operation order, h =
    z_p - z_g), reported and **not added** to Z.

    mesh        : `pymom.mom.Mesh`
    ports       : non-empty sequence of `FilamentPort`, all with z_g on the bottom `pec` or metal
                  plane of the stack and the same z_p (Q210 (a))
    matrix      : the `mom.MatrixResult` of `mom.z_matrix` for this mesh, stack and omega
    kernels     : the tables of C (as `port_kernels`): used only for the C_s check, that the
                  same-level port table's c_s equals the c_s of kernels[("k_phi", z_p, z_p)]
                  exactly (the singular part C_s/(2 pi rho) of the kernel of b and Z_dir is the
                  one of C at z_p, in the border rule and the near rule alike;
                  port-excitation.md Sec. 5 step 1;
                  D134 (vi)); the settings of the port tables are not compared with the K^Phi
                  table's (they are reported in `settings`)
    port_tables : the port tables (from `port_kernels`), as `b_filament`
    stack       : `pymom.tl.Stack` (isotropic or uniaxial layers)
    omega       : angular frequency, rad/s, > 0
    engine      : "auto" (default), "native" or "python": the way to make the integrals of B and
                  Z_dir, as `b_filament`, whatever that of `matrix`; the solve is not affected
    Returns a `PortImpedance`.

    Raises ValueError, before any cell-pair integral is computed, for: the errors of `b_filament`
    for every port (with the Z_dir cell pairs), a port point or feed size beyond the grid
    range of the mesh among them (|v * mesh.grid| >= 2**51, naming which); ports not a non-empty
    sequence of `FilamentPort`; a z_g not on the bottom `pec` or metal plane of the stack; ports on
    more than one z_p; a rooftop level below z_p or a z_p without rooftops (as
    `port_kernels`); matrix not a `MatrixResult`, its matrix not a finite N x N array with N
    the rooftops of the mesh (N >= 1), or its settings not valid orders; kernels as
    `port_kernels`; the same-level port table's c_s not equal to the c_s of kernels[("k_phi",
    z_p, z_p)] (the message names the key and both values). After the integrals: a nan or inf cell-pair integral, a singular C or a non-finite
    solution (`mom.solve`), passed on. That the tables and the matrix belong to this omega and
    stack cannot be checked (WP-07a Sec. 4a).
    """
    mom._check_engine(engine)
    if _is_native(matrix):  # it has no entries to solve with
        raise ValueError(f"matrix must be a pymom.mom.MatrixResult, got {matrix!r}")
    excitation = _port_excitation(mesh, ports, matrix, kernels, port_tables, stack, omega,
                                  engine=engine)
    b, z_dir = excitation.b, excitation.z_dir
    feeds, estimates = excitation.feeds, excitation.estimates
    solved = mom.solve(matrix.matrix, b)
    z = z_dir - b.T @ solved.alpha
    amplification = []
    for j in range(len(ports)):
        z_jj = abs(z[j, j])
        amplification.append(abs(z_dir[j, j]) / z_jj if z_jj > 0.0 else math.inf)
    return PortImpedance(
        z=z, z_dir=z_dir, b=b, x=solved.alpha, feed_cells=tuple(feed[0] for feed in feeds),
        feed_area=tuple(feed[1] for feed in feeds), side=tuple(feed[2] for feed in feeds),
        z_dir_jj=tuple(complex(z_dir[j, j]) for j in range(len(ports))),
        amplification=tuple(amplification), reactance_estimate=tuple(estimates),
        asymmetry=float(np.max(np.abs(z - z.T))), residual=solved.residual,
        condition=solved.condition, near=excitation.near, far=excitation.far,
        max_cell_d=excitation.max_cell_d, reported=excitation.reported,
        settings=excitation.settings, engine=excitation.engine,
        engine_reason=excitation.engine_reason)


# ============================================ loaded ports and S (WP-07c: AD-154 ... AD-156a)


def _check_port_matrix(z):
    """`z` checked: a numeric (int, float or complex) 2-D square array of finite numbers with
    M >= 1 rows, returned as a complex M x M NumPy array (a copy). Serves `loaded_currents`,
    `input_impedance` and `s_matrix` (WP-07c Sec. 4, Q148)."""
    try:
        a = np.asarray(z)
    except (TypeError, ValueError) as err:
        raise ValueError(f"z must be a numeric M x M array, got {z!r} ({err})") from None
    if a.dtype.kind not in "iufc" or a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 1:
        raise ValueError(f"z must be a numeric M x M array with M >= 1, got dtype {a.dtype}, "
                         f"shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("z must hold finite numbers (no nan or inf)")
    return np.array(a, dtype=complex)


def _check_port_vector(name, value, count):
    """The vector `name` (`z_load` or `u`) checked: a numeric (int, float or complex) array of
    shape (count,) of finite numbers, returned as a complex NumPy array (a copy). Serves
    `loaded_currents` and `input_impedance` (WP-07c Sec. 4, Q148)."""
    try:
        a = np.asarray(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be a numeric array of shape ({count},), got {value!r} "
                         f"({err})") from None
    if a.dtype.kind not in "iufc" or a.shape != (count,):
        raise ValueError(f"{name} must be a numeric array of shape ({count},) (M = the rows of "
                         f"z), got dtype {a.dtype}, shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must hold finite numbers (no nan or inf)")
    return np.array(a, dtype=complex)


def _currents(z, z_load, u):
    """I = (Z_L + Z)^-1 U, Z_L = diag(z_load), by one `numpy.linalg.solve` of (Z_L + Z) I = U
    (AD-155; AD-154 in the form corrected by D59). Inputs already checked. A singular
    Z_L + Z raises ValueError, as does a nan or inf in Z_L + Z or in the result (overflow for
    finite huge inputs). Serves `loaded_currents` and `input_impedance`."""
    loaded = np.diag(z_load) + z
    if not np.all(np.isfinite(loaded)):
        raise ValueError("Z_L + Z overflows: an entry of the matrix is not finite for these "
                         "inputs")
    try:
        current = np.linalg.solve(loaded, u)
    except np.linalg.LinAlgError:
        raise ValueError("Z_L + Z is singular (numpy.linalg.LinAlgError): the port currents "
                         "of AD-155 do not exist for these loads") from None
    if not np.all(np.isfinite(current)):
        raise ValueError("Z_L + Z overflows: the port currents of AD-155 are not finite for "
                         "these inputs")
    return current


def loaded_currents(z, z_load, u):
    """Port currents with loaded generators: I = (Z_L + Z)^-1 U.

    Implements: AD-154, AD-155
    Decision: D59

    port-excitation.md Sec. 4.4 "Loaded ports": each port m is driven by a generator of
    voltage U_m with the internal impedance Z_L,m; U = Z_L I + V = (Z_L + Z) I (AD-154 in the
    form corrected by D59), V = Z I. I is the solution of (Z_L + Z) I = U by one
    `numpy.linalg.solve` (no explicit inverse), Z_L = diag(z_load).

    z      : the port impedance matrix, M x M (e.g. `PortImpedance.z`), Ohm, M >= 1
    z_load : the generator impedances Z_L,m, M numbers, Ohm
    u      : the generator voltages U_m, M numbers, V
    Returns I, an M complex NumPy array, A, positive into the port (Sec. 4.4).

    Raises ValueError, before the solve, for: z not a numeric 2-D square array of finite
    numbers with M >= 1; z_load or u not a numeric array of finite numbers of shape (M,).
    After it: Z_L + Z singular (`numpy.linalg.LinAlgError`); a nan or inf in Z_L + Z or in I
    (overflow, finite huge inputs). No accuracy setting (none recorded, D50).
    """
    z = _check_port_matrix(z)
    count = z.shape[0]
    z_load = _check_port_vector("z_load", z_load, count)
    u = _check_port_vector("u", u, count)
    return _currents(z, z_load, u)


def input_impedance(z, z_load, u):
    """Input impedance of every port with all ports loaded: Z_IN,i = V_i / I_i.

    Implements: AD-156
    Decision: D59

    AD-156: I = (Z_L + Z)^-1 U as `loaded_currents` (AD-155), V = Z I, and for each port i
    Z_IN,i = V_i / I_i. An exactly zero I_i raises ValueError naming the port (Q254 (a)); a
    tiny I_i gives a large Z_IN,i, as the formula says.

    z, z_load, u : as `loaded_currents`
    Returns Z_IN, an M complex NumPy array, Ohm (entry i: port i, counted from 0).

    Raises ValueError for the inputs `loaded_currents` rejects (before the solve), for a
    singular Z_L + Z, a nan or inf in Z_L + Z or in I, for a port current I_i == 0 (after the
    solve; the message names the port by its index i (conventions.md Sec. 9)) and for a nan or inf
    in Z_IN (after forming it). No accuracy setting (none recorded, D50).
    """
    z = _check_port_matrix(z)
    count = z.shape[0]
    z_load = _check_port_vector("z_load", z_load, count)
    u = _check_port_vector("u", u, count)
    current = _currents(z, z_load, u)
    voltage = z @ current
    for i in range(count):
        if current[i] == 0:
            raise ValueError(f"port {i}: carries no current (I[{i}] == 0): its "
                             "input impedance V_i / I_i (AD-156) does not exist (Q254)")
    z_in = np.empty(count, dtype=complex)
    for i in range(count):
        z_in[i] = voltage[i] / current[i]
    if not np.all(np.isfinite(z_in)):
        raise ValueError("Z_IN = V / I (AD-156) is not finite: Z_L + Z overflows for these "
                         "inputs")
    return z_in


def s_matrix(z, z0):
    """Scattering matrix for one real reference impedance Z_0 at every port.

    Implements: AD-156a
    Decision: D60

    port-excitation.md Sec. 4.4 "Scattering matrix" (D60): with a = (V + Z_0 I)/(2 sqrt(Z_0)),
    b = (V - Z_0 I)/(2 sqrt(Z_0)), V = Z I and I positive into the port, b = S a with
    S = (Z - Z_0 1)(Z + Z_0 1)^-1. Computed without an explicit inverse as the solution of
    (Z + Z_0 1)^T S^T = (Z - Z_0 1)^T by one `numpy.linalg.solve`. Not symmetrised (as AD-153:
    S = S^T is reported by the tests, not forced).

    z  : the port impedance matrix, M x M, Ohm, M >= 1
    z0 : the reference impedance Z_0, a finite real number > 0, Ohm (not a bool)
    Returns S, an M x M complex NumPy array.

    Raises ValueError, before the solve, for: z as `loaded_currents`; z0 not a finite real
    number > 0 (`_checks.positive`). After it: Z + Z_0 1 singular (`numpy.linalg.LinAlgError`;
    never for a passive Z), and a nan or inf in Z - Z_0 1, Z + Z_0 1 or S
    (overflow, finite huge inputs).
    No accuracy setting (none recorded, D50).
    """
    z = _check_port_matrix(z)
    z0 = _checks.positive("z0", z0)
    unit = np.eye(z.shape[0])
    numerator = z - z0 * unit
    denominator = z + z0 * unit
    if not (np.all(np.isfinite(numerator)) and np.all(np.isfinite(denominator))):
        raise ValueError("Z + Z_0 1 overflows: an entry of Z - Z_0 1 or Z + Z_0 1 is not "
                         "finite for this z and z0")
    try:
        s_transposed = np.linalg.solve(denominator.T, numerator.T)
    except np.linalg.LinAlgError:
        raise ValueError("Z + Z_0 1 is singular (numpy.linalg.LinAlgError): S of D60 does not "
                         "exist for this z and z0") from None
    if not np.all(np.isfinite(s_transposed)):
        raise ValueError("Z + Z_0 1 overflows: S of D60 is not finite for this z and z0")
    return s_transposed.T
