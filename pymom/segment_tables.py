"""Kernel tables of vertical segments in the lateral distance (ladder rung 7).

Rung 7, WP-13b (spec/algorithms/via-assembly.md Sec. 3; docs/derivations/via-assembly.md Sec. 6;
D177, D178): the kernels K^Phi, G^A_zz and C^Phi averaged over the heights of a field and a source
segment (`pymom.kernels.k_phi_average`, `g_a_zz_average`, `c_phi_average`), as functions of the
lateral distance rho on 0 <= rho <= rho_max (AD-145d), and their repeated integrals for the plane
rules of `pymom.vias` (AD-145e).

One value (`_node_function`) is one Sommerfeld integral S_0 of `pymom.sommerfeld.s0` with something
taken off or added first and put back in closed form:
- k_rho^2 f -> C != 0 at large k_rho: C/(k_rho^2 + kappa^2) is taken off, c K_0(kappa rho) added,
  c = C/(2 pi), with a kappa for which the two do not cancel at low frequency (D184). So Kbar has a
  logarithm at rho = 0; up to rho = s the table holds F = Kbar + c ln(rho/s), beyond s Kbar itself.
- C^Phi: the known function B g is added and its integral taken off. The kernel is 0 or nearly 0 in
  many boards, and an integral that stops relative to itself would never end (D177).

The pieces are those of `pymom.tables` for two levels (`tables._chebyshev`; D131).
Conventions (spec/conventions.md): e^{j omega t}, SI units; Kbar of K^Phi and G^A_zz in 1/m, of
C^Phi in 1/m^2. Python only. Input checks: `pymom._checks` (Q148), at the public entry points.
"""

import functools
import inspect
import math
from dataclasses import dataclass, field as dataclass_field
from typing import NamedTuple

import numpy as np
from scipy.special import k0 as bessel_k0, k1 as bessel_k1

from pymom import _checks, _segments, greens, kernels, sommerfeld, tables, tl

J_MAX_SEGMENTS = 80
"""Largest number of doublings of the tail at rho = 0 (`j_max` of `pymom.sommerfeld.tail`) for the
tables of segments, in place of `sommerfeld.J_MAX`: the tail starts near k_0 and has to go far
beyond 1/l, further at low frequency and for thin segments. Only a limit: where fewer are enough the
value is the same. Overridden by `tail_options={"j_max": ...}`.

Implements: AD-145d
Decision: D178
"""

KINDS = ("k_phi", "g_a_zz", "c_phi")
"""The kernels a segment table can hold (via-assembly.md Sec. 3)."""


# ================================================================ what is tabulated


def _large_k_constant(kind, stack, field, source, w, v):
    """C, the limit of k_rho^2 f at large k_rho (via-assembly.md Sec. 3 'Logarithm'), for two
    `Place` that are not both levels. Exact: with a constant right to 1e-8 the integral at rho = 0
    does not end. Serves `segment_table`."""
    layer = stack.layers[source.n - 1]
    if field == source:
        length = source.z_b - source.z_a
        if kind == "k_phi":
            return 1.0 / (layer.eps_t * length)
        if kind == "g_a_zz":
            return layer.mu_t / ((w + v + 1) * length)
        return 0j
    if kind != "k_phi":
        return 0j
    level, segment = (field, source) if field.z_a == field.z_b else (source, field)
    if level.z_a != level.z_b or level.z_a not in (segment.z_a, segment.z_b):
        return 0j
    # a level at an end of the segment: its static wave, averaged over the segment
    layer = stack.layers[segment.n - 1]
    length = segment.z_b - segment.z_a
    return _level_constant(stack, level) / (2.0 * length * (layer.eps_t / layer.eps_z) ** 0.5)


def _level_constant(stack, level):
    """C_s of a level: 2/(sqrt(eps_t eps_z) below + above) on an interface, 1/sqrt(eps_t eps_z)
    inside a layer. Serves `segment_table`."""
    def mean(layer):
        return (layer.eps_t * layer.eps_z) ** 0.5

    above = mean(stack.layers[level.n - 1])
    if level.n >= 2 and level.z_a == stack.heights[level.n - 1]:
        return 2.0 / (mean(stack.layers[level.n - 2]) + above)
    return 1.0 / above


def _is_zero(kind, stack, field, source):
    """True for a table that is exactly 0 (via-assembly.md Sec. 3 item 4): C^Phi in one isotropic
    material without a `metal` end (D175), K^Phi and C^Phi with a level on a `pec` plane as the
    field, K^Phi also as the source. Serves `segment_table`."""
    if kind == "g_a_zz":
        return False
    if kernels._is_level_on_pec(stack, field):
        return True
    if kind == "k_phi":
        return kernels._is_level_on_pec(stack, source)
    return kernels._one_material(stack)


def _spectral_function(kind, stack, omega, field, source, w, v):
    """f(k_rho), the average of the kernel over the two `Place` (vertical-kernels.md Sec. 7), from
    the parts of `pymom.kernels.k_phi_average`, `c_phi_average` and `g_a_zz_average`: the arguments
    are checked once, the lines of the modes formed once per k_rho. Serves `segment_table`."""
    source_layer = stack.layers[source.n - 1]

    def k_phi(krho):
        v_h, v_e = (_segments.mean_v_i(line, field, source)
                    for line in kernels._line_pair(stack, omega, krho))
        return kernels._k_from_v(v_h, v_e, omega, krho)

    def c_phi(krho):
        w_h, w_e = (_segments.mean_w(line, field, source, v)
                    for line in kernels._line_pair(stack, omega, krho))
        return kernels._c_from_w(w_h, w_e, omega, krho, source_layer)

    def g_a_zz(krho):
        line = tl._line(stack, tl._line_constants("e", stack, omega, krho),
                        tl._bottom_z_s(stack, omega))
        i_v = _segments.mean_i_v(line, field, source, w, v)
        return kernels._g_zz_from_i(i_v, omega, stack.layers[field.n - 1], source_layer)

    return {"k_phi": k_phi, "c_phi": c_phi, "g_a_zz": g_a_zz}[kind]


class _NodeValue(NamedTuple):
    """The tabulated function at one distance: its value, and the error estimate E and the scale N
    of the driver (`sommerfeld.S0Result`). Serves `segment_table`."""

    value: complex
    error: float
    scale: float


def _x_k1(x):
    """x K_1(x), 1 at x = 0. Serves `segment_table`."""
    return 1.0 if x == 0.0 else x * float(bessel_k1(x))


def _node_function(kind, stack, omega, field, source, w, v, constant, scale, driver):
    """rho -> `_NodeValue` of the tabulated function: F(rho) for rho <= s, Kbar(rho) beyond
    (via-assembly.md Sec. 3 'Value at rho', 'Tabulated'; D177). constant: C; scale: s; driver: the
    keywords of `sommerfeld.s0`. Serves `segment_table`. Across a gap zeta is the stretched distance
    `greens._distance` over it (D182).

    kappa = 1/(the longer of the two lengths), with a logarithm at least sqrt(2 |C|/|f(k_0 (1 + j))|)
    (D184): at low frequency f is constant on the path, and C/kappa^2 is then at most half of it.
    Were the two equal, only rounding would be left and the integral would never end. The value does
    not depend on kappa.

    f at the complex nodes of the path is kept while the path is the same for every rho,
    k_0 rho <= c_h (integration-path.md Sec. 4 step 3)."""
    spectral = _spectral_function(kind, stack, omega, field, source, w, v)
    k_0 = sommerfeld._scales(stack, omega)[0]
    kappa = 1.0 / max(field.z_b - field.z_a, source.z_b - source.z_a)
    if constant != 0:
        on_path = abs(spectral(k_0 * (1.0 + 1.0j)))
        if on_path > 0.0:
            kappa = max(kappa, math.sqrt(2.0 * abs(constant) / on_path))
    c = constant / (2.0 * math.pi)
    gap = 0.0  # also for places that touch or are equal
    if source.z_a > field.z_b:
        gap = greens._distance(stack, field.z_b, source.z_a)
    elif field.z_a > source.z_b:
        gap = greens._distance(stack, source.z_b, field.z_a)
    known = 0.0  # B
    if constant != 0:
        zeta = 0.0

        def integrand(krho):
            return spectral(krho) - constant / (krho**2 + kappa**2)
    elif kind == "c_phi":
        zeta = 0.0
        known = k_0**2 * abs(stack.layers[source.n - 1].mu_t)

        def integrand(krho):
            return spectral(krho) + known * (kappa**2 / (krho**2 + kappa**2) ** 2
                                             + k_0**2 / (krho**2 + k_0**2) ** 2)
    else:
        zeta = gap
        integrand = spectral

    kept = {}

    def on_same_path(krho):
        """`integrand`, each node of the path evaluated once per table."""
        if type(krho) is not complex:
            return integrand(krho)
        if krho not in kept:
            kept[krho] = integrand(krho)
        return kept[krho]

    c_h = driver.get("c_h", sommerfeld.C_H)

    def node_value(rho):
        found = sommerfeld.s0(on_same_path if k_0 * rho <= c_h else integrand, stack, omega, rho,
                              zeta, retry=zeta > 0.0, c_s=None if zeta > 0.0 else 0.0, **driver)
        value = found.value
        if constant != 0:
            if rho == 0.0:
                value += c * (math.log(2.0 / (kappa * scale)) - float(np.euler_gamma))
            elif rho <= scale:
                value += c * (float(bessel_k0(kappa * rho)) + math.log(rho / scale))
            else:
                value += c * float(bessel_k0(kappa * rho))
        elif known != 0.0:
            value -= known / (4.0 * math.pi) * (_x_k1(kappa * rho) + _x_k1(k_0 * rho))
        return _NodeValue(value, found.error, found.scale)

    return node_value


# ================================================================ the table


def _as_array(rho, rho_max):
    """(rho as a checked 1-D float array, the shape given): finite, >= 0, <= rho_max; ValueError
    otherwise (`tables._check_rho_array`). Serves `SegmentTable.value`, `repeated_integrals`."""
    rho = np.asarray(rho)
    return tables._check_rho_array(rho.ravel(), rho_max), rho.shape


def _of_shape(values, shape):
    """A complex number for the shape (), else the array `values` in that shape. Serves as
    `_as_array`."""
    return complex(values[0]) if shape == () else values.reshape(shape)


def _logarithm_integrals(c, scale, x):
    """The integrals from 0 to x of c ln(rho/s): (H_1, H_2, J, P_2) with H_1 = int rho c ln, H_2 =
    int H_1, J = int c ln, P_2 = int J, in closed form (via-assembly.md Sec. 3 'Repeated
    integrals'), x > 0 a number or an array. Serves `SegmentTable.repeated_integrals`."""
    log = np.log(x / scale)
    return (c * x**2 / 2.0 * (log - 0.5), c * x**3 / 6.0 * (log - 5.0 / 6.0), c * x * (log - 1.0),
            c * x**2 / 2.0 * (log - 1.5))


def _first_piece_integrals(coefficients, rho_1):
    """The Chebyshev coefficients on [0, rho_1] of q_1(X) = int_0^1 u F(uX) du, q_2 = int_0^1
    u (1 - u) F(uX) du, p_2 = int_0^1 (1 - u) F(uX) du, F the series `coefficients` there
    (via-assembly.md Sec. 3): polynomials of the degree of F, made at its Lobatto points by a
    Gauss-Legendre rule that is exact for them. Not from H_n/X^n, which loses all digits for
    X << rho_1. Returns a complex array (3, m). Serves `SegmentTable.repeated_integrals`."""
    degree = max(len(coefficients) - 1, 1)
    x, weights = np.polynomial.legendre.leggauss(degree // 2 + 2)
    u, weights = (x + 1.0) / 2.0, weights / 2.0
    values = [tables._clenshaw(coefficients, 2.0 * rho * u / rho_1 - 1.0) * np.ones(len(u))
              for rho in tables._lobatto(0.0, rho_1, degree)]
    return np.array([tables._coefficients([sum((factor * value).tolist(), 0j) for value in values])
                     for factor in (weights * u, weights * u * (1.0 - u), weights * (1.0 - u))])


@dataclass(frozen=True)
class SegmentTable:
    """The kernel Kbar(rho) of one pair of places in height (result of `segment_table`).

    Implements: AD-145d, AD-145e
    Decision: D52, D56, D93, D131, D132, D177

    kind      : "k_phi", "g_a_zz" or "c_phi"
    field, source : the places as given: a segment (z_a, z_b) or a level z, m
    field_weight, source_weight : w and v, 0 for the weight 1, 1 for u = (z - z_a)/(z_b - z_a)
    rho_max   : upper end of the range, m
    log_constant : C, the limit of k_rho^2 f at large k_rho; Kbar falls off its logarithm
                -C/(2 pi) ln rho at rho = 0; 0 without a logarithm
    scale     : s of the start pieces, m: up to s the pieces hold F = Kbar + C/(2 pi) ln(rho/s),
                beyond s Kbar
    pieces, starts : the accepted pieces as in `pymom.tables.KernelTable` (two levels: no factor
                rho); none for a table that is exactly 0
    tau_tab, c_n, n_start, n_max, max_split, c_lambda : the settings the table was built with
    wavelength: lambda_s, the shortest guided wavelength of the stack, m
    Report, as `pymom.tables.KernelTable`, with the tabulated function in place of K:
    max_node_error, driver_calls, floor_pieces, max_floor_ratio, max_split_reached,
    depth_limit_pieces
    accuracy  : max(tau_tab, the largest c_N N/|F| of a floor sample of a floor piece) (D132); for
                "c_phi" tau_tab, relative to the larger of |Cbar| and the scale N of the driver
                (D177); math.inf if depth_limit_pieces > 0 (D93)
    settings  : the keywords given with a value other than the default (D50)
    """

    kind: str
    field: object
    source: object
    field_weight: int
    source_weight: int
    rho_max: float
    log_constant: complex
    scale: float
    pieces: tuple
    starts: tuple
    tau_tab: float
    c_n: float
    n_start: int
    n_max: int
    max_split: int
    c_lambda: float
    wavelength: float
    max_node_error: float
    driver_calls: int
    floor_pieces: int
    max_floor_ratio: float
    max_split_reached: int
    depth_limit_pieces: int
    accuracy: float
    settings: dict = dataclass_field(default_factory=dict)

    @functools.cached_property
    def _columns(self):
        """The pieces as arrays (`tables._look_up_columns`). Serves `value`."""
        return tables._look_up_columns(self.pieces)

    def value(self, rho):
        """Kbar at rho, a number or an array of any shape.

        Implements: AD-145d

        The interpolant of the piece that contains rho (the last with rho_a <= rho), less
        C/(2 pi) ln(rho/s) for rho < s (via-assembly.md Sec. 3 'Tabulated').

        rho : lateral distance, m, 0 <= rho <= rho_max; > 0 for a table with a logarithm
        Returns a complex number or a complex array of the shape of rho; 1/m, of "c_phi" 1/m^2.

        Raises ValueError for: rho not real numbers, nan, inf, < 0 or > rho_max; rho = 0 with a
        logarithm.
        """
        rho, shape = _as_array(rho, self.rho_max)
        if self.log_constant != 0 and rho.size and rho.min() == 0.0:
            raise ValueError("rho = 0: the kernel has a logarithm there (log_constant = "
                             f"{self.log_constant!r})")
        if not self.pieces:
            return _of_shape(np.zeros(len(rho), dtype=complex), shape)
        values = tables._evaluate_array(self._columns, rho)
        if self.log_constant != 0:
            below = rho < self.scale
            values[below] -= (self.log_constant / (2.0 * math.pi)
                              * np.log(rho[below] / self.scale))
        return _of_shape(values, shape)

    @functools.cached_property
    def _integral_columns(self):
        """(starts, ends, coefficients, first): the Chebyshev coefficients on every piece of H_1,
        H_2 and P_2 of what the piece holds, a complex array (3, m, number of pieces) filled with
        zeros, and those of q_1, q_2, p_2 on the first piece (`_first_piece_integrals`). The
        constants of the integration are the values at the end of the piece before; at rho = s, where
        the pieces change from F to Kbar, less the integrals of the logarithm up to s. Serves
        `repeated_integrals`."""
        c = self.log_constant / (2.0 * math.pi)
        # H_1, H_2, J, P_2 at the start of the piece
        at_start = [0j] * 4
        series = []
        for rho_a, rho_b, coefficients, *_ in self.pieces:
            if rho_a == self.scale:
                closed = _logarithm_integrals(c, self.scale, self.scale)
                at_start = [complex(value - one) for value, one in zip(at_start, closed)]
            h_1 = tables._integral_series(tables._times_rho(coefficients, rho_a, rho_b), rho_a,
                                          rho_b, at_start[0])
            h_2 = tables._integral_series(h_1, rho_a, rho_b, at_start[1])
            j = tables._integral_series(coefficients, rho_a, rho_b, at_start[2])
            p_2 = tables._integral_series(j, rho_a, rho_b, at_start[3])
            at_start = [sum(one, 0j) for one in (h_1, h_2, j, p_2)]  # x = 1: every T_k is 1
            series.append((h_1, h_2, p_2))
        length = max(len(one) for of_piece in series for one in of_piece)
        columns = np.zeros((3, length, len(series)), dtype=complex)
        for i, of_piece in enumerate(series):
            for n, one in enumerate(of_piece):
                columns[n, :len(one), i] = one
        starts, ends, _ = self._columns
        _, rho_1, coefficients, *_ = self.pieces[0]
        return starts, ends, columns, _first_piece_integrals(coefficients, rho_1)

    def repeated_integrals(self, rho):
        """(Hhat_1, Hhat_2, P_2) at rho = X, a number or an array of any shape:
        Hhat_1 = (1/X) int_0^X s Kbar ds, Hhat_2 = (1/X^2) int_0^X s Kbar (X - s) ds,
        P_2 = int_0^X Kbar (X - s) ds.

        Implements: AD-145e
        Decision: D177

        via-assembly.md Sec. 3 'Repeated integrals': the series of the pieces integrated term by
        term, below s less the integrals of the logarithm in closed form; on the first piece from
        q_1, q_2, p_2. No driver call. 0 at X = 0.

        rho : m, 0 <= rho <= rho_max
        Returns three complex numbers, or three complex arrays of the shape of rho. Hhat_1 and
        Hhat_2 have the unit of Kbar times m, P_2 that of Kbar times m^2.

        Raises ValueError for rho not real numbers, nan, inf, < 0 or > rho_max.
        """
        rho, shape = _as_array(rho, self.rho_max)
        result = np.zeros((3, len(rho)), dtype=complex)
        if self.pieces:
            starts, ends, columns, first = self._integral_columns
            piece = tables._piece_index(starts, rho)
            x = (2.0 * rho - starts[piece] - ends[piece]) / (ends[piece] - starts[piece])
            in_first = piece == 0
            beyond = ~in_first
            powers = (rho, rho**2, None)  # what H_1, H_2, P_2 are divided by
            for n, power in enumerate(powers):
                result[n, in_first] = (tables._clenshaw(first[n], x[in_first])
                                       * rho[in_first] ** (2 if n == 2 else 1))
                values = tables._clenshaw(columns[n][:, piece[beyond]], x[beyond])
                result[n, beyond] = (values if power is None
                                     else tables._divide(values, power[beyond]))
            if self.log_constant != 0:
                # by the piece: rho = s = rho_max lies in one that holds F
                holds_f = (starts[piece] < self.scale) & (rho > 0.0)
                h_1, h_2, _, p_2 = _logarithm_integrals(self.log_constant / (2.0 * math.pi),
                                                        self.scale, rho[holds_f])
                result[0, holds_f] -= h_1 / rho[holds_f]
                result[1, holds_f] -= h_2 / rho[holds_f] ** 2
                result[2, holds_f] -= p_2
        return tuple(_of_shape(one, shape) for one in result)


_DRIVER_KEYWORDS = tables._TWO_LEVEL_KEYWORDS
"""The keywords of `sommerfeld.s0` a segment table takes. Serves `segment_table`,
`pymom.vias.via_kernels`."""


def _checked_places(kind, stack, field, source, w, v):
    """The two `Place` of a table after all checks of `kernels._places`, and: "g_a_zz" takes two
    segments, the others at least one; no level on a `metal` plane; no layer in which nothing decays
    (`greens._check_stack`). Serves `segment_table`."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS!r}, got {kind!r}")
    greens._check_stack(stack)
    places = kernels._places(stack, field, source, w, v)
    levels = [place for place in places if place.z_a == place.z_b]
    if len(levels) == 2 or (levels and kind == "g_a_zz"):
        raise ValueError(f"a table of {kind!r} takes "
                         f"{'two segments' if kind == 'g_a_zz' else 'at least one segment'}, got "
                         f"field = {field!r}, source = {source!r}")
    for level in levels:
        if tl._plane_at(stack, level.z_a) == "metal":
            raise ValueError(f"level z = {level.z_a!r} lies on a metal plane")
    if kind != "g_a_zz" and w != 0:
        raise ValueError(f"field_weight must be 0 for {kind!r}, got {w!r}")
    if kind == "k_phi" and v != 0:
        raise ValueError(f"source_weight must be 0 for {kind!r}, got {v!r}")
    return places


def segment_table(kind, stack, omega, field, source, rho_max, *, field_weight=0, source_weight=0,
                  tau_tab=tables.TAU_TAB, c_n=tables.C_N, n_start=tables.N_START,
                  n_max=tables.N_MAX, max_split=tables.MAX_SPLIT, c_lambda=tables.C_LAMBDA,
                  **driver):
    """Table in rho of a kernel averaged over a field and a source segment.

    Implements: AD-145d
    Decision: D38, D52, D56, D93, D131, D132, D177, D178, D182, D184

    Kbar(rho) = S_0{f}, f the average `pymom.kernels.k_phi_average` ("k_phi"), `g_a_zz_average`
    ("g_a_zz") or `c_phi_average` ("c_phi"). Procedure: spec/algorithms/via-assembly.md Sec. 3. The
    logarithm at rho = 0 is taken off with its exact constant C and held in closed form up to s, the
    smallest distance != 0 between an end of the two places and an end or an interface (stretched in
    uniaxial layers, as zeta across a gap: `greens._distance`), at most rho_max. "c_phi" is made of
    f + B g, B = k_0^2 |mu_t(source)|, so that the integral ends also
    where the kernel is 0 or nearly 0. Start pieces, nodes, estimate and chop as
    `pymom.tables.kernel_table` for two levels; rho = 0 is an ordinary node.
    A table that is exactly 0 has no pieces and makes no call of the driver.

    kind      : "k_phi", "g_a_zz" or "c_phi"
    stack     : `pymom.tl.Stack`; uniaxial and magnetic layers and every end included
    omega     : angular frequency, rad/s, > 0
    field, source : each a segment (z_a, z_b) inside one layer, or a level z, m; at least one
                segment, for "g_a_zz" two; equal or apart (they may touch), no level inside a
                segment
    rho_max   : upper end of the range, m, > 0
    field_weight, source_weight : 0 (weight 1) or 1 (weight u, 0 at the lower and 1 at the upper
                end); of the field for "g_a_zz" only, of the source for "g_a_zz" and "c_phi" only
    tau_tab, c_n, n_start, n_max, max_split, c_lambda : as `pymom.tables.kernel_table`
    driver    : a, c_h, path_options, tail_options, c_retry of `pymom.sommerfeld.s0`; c_retry acts
                only on tables across a gap; tail_options may hold j_max in place of J_MAX_SEGMENTS
    Returns a `SegmentTable`.

    Raises ValueError before any call of the driver for: an unknown kind; a bad stack or omega;
    places or weights that are not as above; a level on a `metal` plane; rho_max not a finite real
    number > 0; a bad table setting; an unknown driver keyword or tail option; more than
    tables.MAX_START_PIECES start pieces. After a call: its errors, passed on.
    """
    places = _checked_places(kind, stack, field, source, field_weight, source_weight)
    omega = _checks.positive("omega", omega)
    rho_max = _checks.positive("rho_max", rho_max)
    chosen = tables._check_settings(tau_tab, c_n, n_start, n_max, max_split, c_lambda)
    unknown = sorted(key for key in driver if key not in _DRIVER_KEYWORDS)
    if unknown:
        raise ValueError(f"driver keyword(s) {unknown!r} not taken by a segment table; allowed: "
                         f"{list(_DRIVER_KEYWORDS)!r}")
    tail_options = sommerfeld._options("tail_options", driver.get("tail_options"),
                                       sommerfeld._TAIL_OPTIONS)
    settings = tables._non_default_settings(*chosen)
    defaults = inspect.signature(sommerfeld.s0).parameters
    settings.update((key, value) for key, value in driver.items()
                    if value != defaults[key].default)
    driver = {**driver, "tail_options": {"j_max": J_MAX_SEGMENTS, **tail_options}}

    w, v = int(field_weight), int(source_weight)
    zero = _is_zero(kind, stack, *places)
    constant = 0j if zero else complex(_large_k_constant(kind, stack, *places, w, v))
    ends = {height for place in places for height in (place.z_a, place.z_b)}
    heights = ends | {height for height in stack.heights if math.isfinite(height)}
    scale = min(rho_max, *(greens._distance(stack, a, b) for a in ends for b in heights if a != b))
    wavelength = tables._wavelength(stack, omega)
    tau_tab, c_n, n_start, n_max, max_split, c_lambda = chosen
    if zero:
        run, calls = tables._Pieces((), (), 0.0, 0, 0.0, 0, 0, tau_tab), 0
    else:
        spans = tables._start_pieces(rho_max, scale, wavelength, c_lambda)
        direct = tables._NodeValues(
            "", "python", stack,
            _node_function(kind, stack, omega, *places, w, v, constant, scale, driver), None)
        run = tables._chebyshev(direct, direct.cache, spans, False, 0.0, tau_tab, c_n, n_start,
                                n_max, max_split)
        calls = len(direct.cache)
    accuracy = run.accuracy
    if kind == "c_phi" and run.depth_limit_pieces == 0:
        accuracy = tau_tab  # relative to the larger of the value and N (D177)
    return SegmentTable(
        kind=kind, field=field, source=source, field_weight=w, source_weight=v, rho_max=rho_max,
        log_constant=constant, scale=scale, pieces=run.pieces, starts=run.starts, tau_tab=tau_tab,
        c_n=c_n, n_start=n_start, n_max=n_max, max_split=max_split, c_lambda=c_lambda,
        wavelength=wavelength, max_node_error=run.max_node_error, driver_calls=calls,
        floor_pieces=run.floor_pieces, max_floor_ratio=run.max_floor_ratio,
        max_split_reached=run.max_split_reached, depth_limit_pieces=run.depth_limit_pieces,
        accuracy=accuracy, settings=settings)
