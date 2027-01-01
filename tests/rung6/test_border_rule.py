"""Rung 6, WP-08j-1, WP-08o: the border rule for the cell-pair integral of two close rectangles
(AD-127b), many cell pairs in one array (D153).

Oracles and tolerances: WP-08j-1 Sec. 6.2, the register entry
AD-127b and decisions D135-D137. Rules: spec/algorithms/mom-assembly.md Sec. 5.6 "Border rule",
"Which rule"; equations: docs/derivations/border-rule.md.

"Self term" (D137 (ii)): the "1", "1" integral of the larger cell with itself, same kind, the
one-level kernel at its level (a port table: that table), times the ratio of the smaller to the
larger area; the same scale for the linear weights.

Independence:
- `_exact`: polynomial kernels K = 1 and K = R^2 against tensor Gauss of the test; `_unit_square`:
  a closed form. Independent.
- `_product` (the near rule of steps 5, 6 at high orders) and `_difference` (`mom_refs.
  difference_rule`, the integral over rho' - rho) share the kernel table with the code, no step
  of the rule. Independent.
- `_exchange`, `_tolerance`: the border rule against itself; not independent.
- `_node_number`: the node numbers against a count of the test's own, from the text of steps b to e.
- `_block_independent`: many pairs in one array against each pair alone; `_before`: against values
  printed by the code before WP-08o; not independent.
- `_range`, `_choice`, `_geometry`, `_limits`, `_report`, `_nonfinite`, `_rho_clip`: which rule
  runs, its settings, its segments, calls and refusals; `==`.

Kernel objects: the SP tables of tests/rung6/test_mom.py (2.5 GHz, 0.8 mm substrate, 0.5 mm cells),
a port table on them, and the synthetic objects of tests/rung6/mom_refs.py. Every accuracy check
prints "R6LOG {json}" (run with -s).
"""

import collections
import functools
import inspect
import itertools
import math
import typing

import mom_refs as R
import numpy as np
import pytest
import test_assembly as A
import test_mom as M

from pymom import mom, ports, tables

REL_EXACT = 1.0e-12
"""K = 1 and K = R^2 relative to A_p A_q max K over the pair, the unit square with K = 1/R
relative; with pair_tol 1e-12 (AD-127b (i), (ii)).

Decision: D137 (i)
"""
REL_BORDER = 1.0e-7
"""The default border rule against the product rule at high orders, the difference rule, and p, q
exchanged, relative to the self term (AD-127b (iii), (v)).

Decision: D137 (ii)
"""

REL_BEFORE = 1.0e-12
"""The basic integrals against those printed before WP-08o, relative to the self term.

Decision: D153
"""

MM = M.MM
H = M.HALF
Z_SP, Z_SP2 = M.Z_SP, M.Z_SP2
SP, VAC = M.SP, M.VAC
OMEGA25 = M.OMEGA25
PAIRS = M.PASS_PAIRS
"""All 25 weight pairs."""
log = M.log


def pair_values(request, stack, p, q, orders=None):
    """Every integral of the request by one pass of `mom._pair` for the `orders` entries given:
    (dict (kind, t_p, t_q) -> value, one of its `PairResult`)."""
    results = mom._pair(request, stack, p, q, mom._check_orders(orders))
    return {key: res.value for key, res in results.items()}, next(iter(results.values()))


def is_border(res, tol=mom.PAIR_TOL):
    """The `PairResult` is one of the border rule at the tolerance tol."""
    return res.orders == {"pair_tol": tol} and res.pieces == 0 and res.reported == ()


def columns(*cells):
    """Cells (x0, y0, x1, y1, z) as the border rule takes them: x0, y0, x1, y1, float (4, n)."""
    return np.array([cell[:4] for cell in cells], dtype=float).T


def geometry(p, q, tol):
    """`mom._border_geometry` of a single pair, an array of one: (R, C)."""
    pair, rho, weights = mom._border_geometry(columns(p), columns(q), tol)
    assert np.array_equal(pair, np.zeros(len(rho)))
    return rho, weights


def area(cell):
    return (cell[2] - cell[0]) * (cell[3] - cell[1])


def self_term(kernel, p, q):
    """|I("1", "1")| of the larger cell with itself times the smaller over the larger area (D137
    (ii)), `kernel` the one-level object at its level (default border rule; a scale)."""
    large, small = (p, q) if area(p) >= area(q) else (q, p)
    value = mom.cell_pair_integral(kernel, SP, large, "1", large, "1").value
    return abs(value) * area(small) / area(large)


def sp_self_terms(p, q):
    """`self_term` of both kinds with the SP table at the level of the larger cell."""
    z = (p if area(p) >= area(q) else q)[4]
    return {kind: self_term(M.sp_table(kind, z, z), p, q) for kind in M.PASS_KINDS}


# ==================================================================== exact integrals


def exact_integral(p, t_p, q, t_q, k):
    """int_p int_q t_p k(dx^2 + dy^2) t_q for a polynomial k of degree <= 1 in R^2, by tensor
    Gauss-Legendre with four points per coordinate (exact: degree <= 3 per coordinate)."""
    x, w = np.polynomial.legendre.leggauss(4)
    s, w = (x + 1.0) / 2.0, w / 2.0

    def weight(t, x, y):
        across = {"x": x, "y": y}[t[1]] if t != "1" else None
        return 1.0 if t == "1" else across if t[0] == "+" else 1.0 - across

    total = 0.0
    for (a, wa), (b, wb), (c, wc), (d, wd) in itertools.product(zip(s, w), repeat=4):
        dx = q[0] + (q[2] - q[0]) * c - (p[0] + (p[2] - p[0]) * a)
        dy = q[1] + (q[3] - q[1]) * d - (p[1] + (p[3] - p[1]) * b)
        total += wa * wb * wc * wd * weight(t_p, a, b) * weight(t_q, c, d) * k(dx**2 + dy**2)
    return total * area(p) * area(q)


EXACT_CELL = (0.0, 0.0, 1.0, 0.7, 0.0)
EXACT_CASES = {
    "same": (EXACT_CELL, EXACT_CELL),
    "edge": (EXACT_CELL, (1.0, 0.0, 2.3, 0.7, 0.0)),
    "edge-below": (EXACT_CELL, (0.0, -0.4, 1.0, 0.0, 0.0)),
    "corner": (EXACT_CELL, (-0.5, 0.7, 0.0, 1.9, 0.0)),
    "part-of-side": (EXACT_CELL, (1.0, 0.2, 1.6, 0.5, 0.0)),
    "overlap-two-levels": (EXACT_CELL, (0.3, -0.25, 1.5, 0.45, -0.2)),
    "strip-1:20": ((0.0, 0.0, 1.0, 0.05, 0.0), (0.1, 0.05, 0.15, 1.05, 0.0)),
    "gap": (EXACT_CELL, (1.13, 0.31, 1.9, 1.4, 0.0)),
    "gap-1/1000": (EXACT_CELL, (1.001, 0.1, 2.0, 0.6, 0.0)),
    "edge-rounded": (EXACT_CELL, (math.nextafter(1.0, 2.0), 0.0, 2.3, 0.7, 0.0)),
}
"""Name -> (p, q). "gap-1/1000": segments of a length above U_MAX in tau; "edge-rounded": a common
edge up to rounding (d = 2e-16, below SEGMENT_TOL)."""


@pytest.mark.parametrize("name", EXACT_CASES)
def test_AD_127b_exact(name):
    """AD-127b (i): K = 1 and K = R^2 (closed Hat H_n), all 25 weight pairs, on equal and unequal
    rectangles that coincide, share an edge (also up to rounding), a corner or part of a side,
    overlap on two levels, lie apart (also by 1/1000 of a cell), and 1:20 strips, against the exact
    polynomial integrals; pair_tol 1e-12; error <= REL_EXACT A_p A_q max K (max K = R_max^2 for
    K = R^2)."""
    p, q = EXACT_CASES[name]
    same_level = p[4] == q[4]
    kernels = {"g_a_xx": (R.ConstantKernel("g_a_xx", same_level, 10.0), lambda r2: 1.0, 1.0),
               "k_phi": (R.SquareKernel("k_phi", same_level, 10.0), lambda r2: r2,
                         mom._max_lateral(p, q) ** 2)}
    request = tuple((kind, kernel, PAIRS) for kind, (kernel, _, _) in kernels.items())
    values, res = pair_values(request, VAC, p, q, {"pair_tol": 1.0e-12})
    assert is_border(res, 1.0e-12)
    for kind, (_, k, k_max) in kernels.items():
        errors = {pair: abs(values[(kind, *pair)] - exact_integral(p, pair[0], q, pair[1], k))
                  / (area(p) * area(q) * k_max) for pair in PAIRS}
        worst = max(errors, key=errors.get)
        log("AD_127b_exact", f"{name}-{'1' if kind == 'g_a_xx' else 'R^2'}", err=errors[worst],
            at=worst, tol=REL_EXACT)
        assert errors[worst] <= REL_EXACT, (name, kind, worst, errors[worst])


def test_AD_127b_unit_square():
    """AD-127b (ii): K = 1/R (C_s = 2 pi, F = 0), the unit square with itself, constant weights:
    4 ln(1 + sqrt 2) - (4/3)(sqrt 2 - 1); pair_tol 1e-12, rel REL_EXACT."""
    square = (0.0, 0.0, 1.0, 1.0, 0.0)
    kernel = R.ConstantKernel("k_phi", True, 10.0, f=0.0, c_s=2.0 * math.pi)
    res = mom.cell_pair_integral(kernel, VAC, square, "1", square, "1",
                                 orders={"pair_tol": 1.0e-12})
    want = 4.0 * math.log(1.0 + math.sqrt(2.0)) - 4.0 / 3.0 * (math.sqrt(2.0) - 1.0)
    err = M.rel(res.value, want)
    log("AD_127b_unit_square", "1/R", err=err, tol=REL_EXACT)
    assert err <= REL_EXACT


# ============================================================ slab tables, two references


PRODUCT_HIGH = {"n_o": 32, "n_u": 24, "n_r": 20, "near_weights": "ray_moments"}
"""The product rule at high orders (WP-08j-1 Sec. 6.2); the second form of its near rule (D117,
D118: equal to the default form to 1e-13) because it is the cheaper one."""
P_CELL = (0.0, 0.0, H, H, Z_SP)
PRODUCT_CASES = {
    "same": (P_CELL, P_CELL),
    "edge": (P_CELL, (H, 0.0, 2 * H, H, Z_SP)),
    "corner": (P_CELL, (H, H, 2 * H, 2 * H, Z_SP)),
}


def worst_error(values, refs, scales):
    """The largest |value - ref| / scale of the kind, and its key."""
    errors = {key: abs(values[key] - refs[key]) / scales[key[0]] for key in refs}
    worst = max(errors, key=errors.get)
    return errors[worst], worst


@pytest.mark.parametrize("name", PRODUCT_CASES)
def test_AD_127b_product(name):
    """AD-127b (iii): SP tables, both kinds, 25 weight pairs, the same cell, a common edge and a
    common corner: the default border rule against the product rule at 32 / 24 / 20, within
    REL_BORDER of the self term."""
    p, q = PRODUCT_CASES[name]
    values, res = pair_values(M.full_request(p, q), SP, p, q)
    refs, near = pair_values(M.full_request(p, q), SP, p, q, PRODUCT_HIGH)
    assert is_border(res) and res.rule == near.rule == "near"
    assert near.orders == {"n_o": 32, "n_u": 24, "n_r": 20}
    err, worst = worst_error(values, refs, sp_self_terms(p, q))
    log("AD_127b_product", name, err=err, at=worst, tol=REL_BORDER)
    assert err <= REL_BORDER, (name, worst, err)


DIFFERENCE_CASES = {
    "part-of-side": (P_CELL, (H, 0.25 * H, 1.5 * H, 0.75 * H, Z_SP), "near"),
    "two-levels-shifted": (P_CELL, (0.3 * H, 0.4 * H, 1.3 * H, 1.4 * H, Z_SP2), "near"),
    "gap-0.1": (P_CELL, (1.1 * H, 0.0, 2.1 * H, H, Z_SP), "far"),
    "gap-0.5": (P_CELL, (1.5 * H, 0.2 * H, 2.5 * H, 1.2 * H, Z_SP), "far"),
    "strips-1:20": ((0.0, 0.0, H, H / 20, Z_SP), (0.0, H / 20, H, H / 10, Z_SP), "near"),
}
"""Name -> (p, q, position of the pair): the cases the product rule cannot give (WP-08j-1 Sec.
6.2)."""
D_SP = {Z_SP: Z_SP, Z_SP2: Z_SP2}
"""d of the two SP levels (D97): the distance to the `pec` plane at 0 (0.8 mm) and, for 0.4 mm, to
either interface (0.4 mm)."""


@pytest.mark.parametrize("name", DIFFERENCE_CASES)
def test_AD_127b_difference(name):
    """AD-127b (iii): SP tables, both kinds, 25 weight pairs, a neighbour along part of a side, a
    shifted cell on another level, gaps of 0.1 and 0.5 of a cell ("far" pairs), 1:20 strips: the
    default border rule against the difference rule of the tests (sigma of cell-pair-difference.md
    Sec. 4), within REL_BORDER of the self term."""
    p, q, position = DIFFERENCE_CASES[name]
    request = M.full_request(p, q)
    values, res = pair_values(request, SP, p, q)
    assert is_border(res) and res.rule == position
    sigma = min(D_SP[p[4]], D_SP[q[4]])
    if p[4] != q[4]:
        sigma = min(sigma, abs(p[4] - q[4]))
    refs = {(kind, *pair): value for kind, kernel, _ in request
            for pair, value in R.difference_rule(kernel, p, q, PAIRS, sigma).items()}
    err, worst = worst_error(values, refs, sp_self_terms(p, q))
    log("AD_127b_difference", name, err=err, at=worst, tol=REL_BORDER)
    assert err <= REL_BORDER, (name, worst, err)


SPAN = 0.02 * MM


@functools.lru_cache(maxsize=None)
def span_table():
    """The same-level port table of a filament of 0.02 mm that ends on the level 0.8 mm (SP, 2.5
    GHz)."""
    return ports.voltage_kernel_table(SP, OMEGA25, Z_SP - SPAN, Z_SP, Z_SP, M.SP_RHO_MAX,
                                      k_table=M.sp_table("k_phi", Z_SP, Z_SP))


@pytest.mark.parametrize("name", ["same", "edge", "corner", "gap-0.1"])
def test_AD_127b_difference_port(name):
    """AD-127b (iii) with a port table whose span, 0.02 mm, is 1/25 of the cell and 1/40 of d:
    no length of the kernel enters the border rule. Against the difference rule with sigma = the
    span (cell-pair-difference.md Sec. 4, third term), within REL_BORDER of the self term."""
    p, q = {**PRODUCT_CASES, "gap-0.1": DIFFERENCE_CASES["gap-0.1"][:2]}[name]
    table = span_table()
    values, res = pair_values((("p_phi", table, PAIRS),), SP, p, q)
    assert is_border(res)
    refs = {("p_phi", *pair): value
            for pair, value in R.difference_rule(table, p, q, PAIRS, SPAN).items()}
    err, worst = worst_error(values, refs, {"p_phi": self_term(table, p, q)})
    log("AD_127b_difference_port", name, err=err, at=worst, tol=REL_BORDER)
    assert err <= REL_BORDER, (name, worst, err)


@pytest.mark.parametrize("name", [*PRODUCT_CASES, "unequal", "two-levels-shifted"])
def test_AD_127b_exchange(name):
    """AD-127b (v): I(p, q; t_p, t_q) = I(q, p; t_q, t_p) on the pairs of `_product`, on an unequal
    pair (a 1:2 neighbour of another width) and on two levels, both kinds, 25 weight pairs, within
    REL_BORDER of the self term. Not independent."""
    cases = {**PRODUCT_CASES, "unequal": (P_CELL, (H, -0.3 * H, 3 * H, 0.5 * H, Z_SP)),
             "two-levels-shifted": DIFFERENCE_CASES["two-levels-shifted"][:2]}
    p, q = cases[name]
    values, res = pair_values(M.full_request(p, q), SP, p, q)
    exchanged, res_2 = pair_values(M.full_request(q, p), SP, q, p)
    assert is_border(res) and is_border(res_2)
    refs = {(kind, t_p, t_q): exchanged[kind, t_q, t_p] for kind, t_p, t_q in values}
    err, worst = worst_error(values, refs, sp_self_terms(p, q))
    log("AD_127b_exchange", name, err=err, at=worst, tol=REL_BORDER)
    assert err <= REL_BORDER, (name, worst, err)


# ======================================================================= the tolerance


UNIT = (0.0, 0.0, 1.0, 1.0, 0.0)
FREE = R.StaticKernel("k_phi", True, 10.0, ((1.0, 0.0),))
THIN = R.StaticKernel("k_phi", True, 10.0, ((1.0, 0.0), (-1.0, 2.0e-3)))
TOLERANCE_CASES = {
    "corner-two-levels": (R.StaticKernel("k_phi", False, 10.0, ((1.0, 0.1),)), FREE,
                          (1.0, 1.0, 2.0, 2.0, -0.1)),
    "gap-cell/h-1000": (THIN, THIN, (1.1, 0.0, 2.1, 1.0, 0.0)),
}
"""Name -> (kernel, the one-level kernel of the self term, q), p the unit square: two levels 0.1
apart touching at a corner in plan, K = 1/sqrt(R^2 + 0.1^2); a gap of 0.1 with K = 1/R -
1/sqrt(R^2 + (2h)^2), h = 1e-3."""


@pytest.mark.parametrize("name", TOLERANCE_CASES)
def test_AD_127b_tolerance(name):
    """AD-127b (iv): the error of the border rule at pair_tol 1e-4, 1e-6 and at the default, against
    pair_tol 1e-11, is at most the tolerance given, relative to the self term (D137 (v)), 25 weight
    pairs, on the two hard cases of WP-08j-1 Sec. 6.2. Not independent (the reference is the same
    rule); it tests the node number, the added node among them. More nodes for a smaller
    tolerance."""
    kernel, own, q = TOLERANCE_CASES[name]
    scale = abs(mom.cell_pair_integral(own, VAC, UNIT, "1", UNIT, "1").value)
    request = (("k_phi", kernel, PAIRS),)
    refs, _ = pair_values(request, VAC, UNIT, q, {"pair_tol": 1.0e-11})
    errors = {}
    counts = []
    for tol in (1.0e-4, 1.0e-6, mom.PAIR_TOL):
        orders = None if tol == mom.PAIR_TOL else {"pair_tol": tol}
        values, res = pair_values(request, VAC, UNIT, q, orders)
        assert is_border(res, tol)
        errors[tol], _ = worst_error(values, refs, {"k_phi": scale})
        counts.append(len(geometry(UNIT, q, tol)[0]))
    log("AD_127b_tolerance", name, errors=errors, nodes=counts)
    assert counts[0] < counts[1] < counts[2]
    for tol, err in errors.items():
        assert err <= tol, (name, tol, err)


# ========================================================== the size A and the node number


class CountedSegment(typing.NamedTuple):
    """One segment of `counted_segments`: size = A of step d; needed = ln(max(A/eps, 1))/(2 ln r)
    of step e before rounding up; span = tau_1 - tau_0; panels m and points per panel (0, 0 for a
    segment left out)."""

    size: float
    needed: float
    span: float
    panels: int
    points: int


def counted_segments(p, q, eps, weights=(0, 1, 2)):
    """Steps b to e of 'Border rule' (mom-assembly.md Sec. 5.6), written out from the text and from
    (3), (4) and the table of border-rule.md, with the constants of D136 as numbers: the list of
    `CountedSegment` of a cell pair. Points of the plane are complex numbers x + jy, so nu = j u,
    a . b = Re(conj(a) b), a x b = Im(conj(a) b); one segment, one t and one (n, a, b) at a time.
    No helper of `pymom.mom` is used. weights: the basis functions of step d (0: 1, 1: x - x_c,
    2: y - y_c); less than all three only to find what decides a size."""

    def dot(a, b):
        return (a.conjugate() * b).real

    def sides(cell):
        x0, y0, x1, y1, _ = cell
        corners = [complex(x0, y0), complex(x1, y0), complex(x1, y1), complex(x0, y1)]
        return [(v, (w - v) / abs(w - v), abs(w - v))
                for v, w in zip(corners, corners[1:] + corners[:1])]

    def phi(point, cell):
        return (1.0, point.real - (cell[0] + cell[2]) / 2.0,
                point.imag - (cell[1] + cell[3]) / 2.0)

    def slope(vector):
        """vector . grad phi of the three basis functions."""
        return (0.0, vector.real, vector.imag)

    def border(big_d, rho, factor, u_i, u_j):
        """(3) at one D: {(n, a, b): C_n}; factor = s_+- f, (u_i, u_j) the perpendicular pair."""
        xi = dot(big_d, 1j * u_j) / (u_i.conjugate() * u_j).imag
        phi_a, phi_b = phi(rho, p), phi(rho + big_d, q)
        slope_d, v_a = slope(big_d), slope(xi * u_i)
        common = factor * xi * dot(big_d, 1j * u_i)
        terms = {}
        for a, b in itertools.product(weights, repeat=2):
            a_a, a_b, v_b = slope_d[a], slope_d[b], v_a[b] + slope_d[b]
            terms[3, a, b] = common * phi_a[a] * phi_b[b]
            terms[4, a, b] = common * ((a_a - v_a[a]) * phi_b[b] - phi_a[a] * (a_b + v_b))
            terms[5, a, b] = common * (2.0 * v_a[a] * v_b - a_a * v_b + v_a[a] * a_b - a_a * a_b)
        return terms

    def parallel(big_d, d, sign, v, u, x_0, x_1):
        """(4) at one D: {(n, a, b): C_n}, the x-integral by Simpson's rule (quadratic in x)."""
        slope_d = slope(big_d)
        terms = {}
        for a, b in itertools.product(weights, repeat=2):
            of_n = [0.0, 0.0, 0.0]
            for x, w in ((x_0, 1.0 / 6.0), ((x_0 + x_1) / 2.0, 4.0 / 6.0), (x_1, 1.0 / 6.0)):
                phi_a, phi_b = phi(v + x * u, p)[a], phi(v + x * u + big_d, q)[b]
                of_n[0] += w * phi_a * phi_b
                of_n[1] += w * (slope_d[a] * phi_b - phi_a * slope_d[b])
                of_n[2] -= w * slope_d[a] * slope_d[b]
            for n in (2, 3, 4):
                terms[n, a, b] = -sign * d**2 * (x_1 - x_0) * of_n[n - 2]
        return terms

    lengths = [max(cell[2] - cell[0], cell[3] - cell[1]) for cell in (p, q)]
    small, large = sorted((area(p), area(q)))

    def counted(d, t_0, t_1, terms):
        """Steps d, e for one segment, terms(t) its factors."""
        span = math.asinh(t_1 / abs(d)) - math.asinh(t_0 / abs(d))
        largest = max(abs(c) / (math.factorial(n) * (lengths[0] if a else 1.0)
                                * (lengths[1] if b else 1.0) * small * math.sqrt(large))
                      for t in (t_0, (t_0 + t_1) / 2.0, t_1)
                      for (n, a, b), c in terms(t).items())
        size = span * largest
        if size < 0.1 * eps:
            return CountedSegment(size, 0.0, span, 0, 0)
        panels = math.ceil(span / 6)
        y = math.pi / (span / panels)
        needed = math.log(max(size / eps, 1.0)) / (2.0 * math.log(y + math.sqrt(1.0 + y**2)))
        return CountedSegment(size, needed, span, panels,
                              min(max(math.ceil(needed), 2), 40) + 1)

    of_p, of_q = sides(p), sides(q)
    tiny = 1.0e-12 * max(lengths)
    result = []
    for i, (v, u, length) in enumerate(of_p):
        for j, (w, u_2, length_2) in enumerate(of_q):
            perpendicular = dot(u, u_2) == 0.0
            d, along = dot(w - v, 1j * u), dot(w - v, u)
            if abs(d) > tiny:    # w_j - e_i, f = d: + (i, j) or - (i, j - 1); rho' = w_j
                s, u_j = (1.0, u_2) if perpendicular else (-1.0, of_q[j - 1][1])
                result.append(counted(d, along - length, along, lambda t: border(
                    d * 1j * u + t * u, w - (d * 1j * u + t * u), s * d, u, u_j)))
            d_2, along_2 = dot(w - v, 1j * u_2), dot(w - v, u_2)
            if abs(d_2) > tiny:    # f_j - v_i, f = -d: - (i, j) or + (i - 1, j); rho = v_i
                s, u_i = (-1.0, u) if perpendicular else (1.0, of_p[i - 1][1])
                result.append(counted(d_2, along_2, along_2 + length_2, lambda t: border(
                    d_2 * 1j * u_2 + t * u_2, v, -s * d_2, u_i, u_2)))
            if not perpendicular and abs(d) > tiny:
                sign = 1.0 if dot(u, u_2) > 0.0 else -1.0
                b_0, b_1 = sorted((along, along + sign * length_2))
                cuts = sorted((b_0 - length, b_0, b_1 - length, b_1))
                for t_0, t_1 in zip(cuts, cuts[1:]):
                    if t_1 - t_0 > tiny:
                        result.append(counted(d, t_0, t_1, lambda t: parallel(
                            d * 1j * u + t * u, d, sign, v, u, max(0.0, b_0 - t),
                            min(length, b_1 - t))))
    return result


def counted_nodes(segments):
    return sum(segment.panels * segment.points for segment in segments)


def assert_no_tie(segments, eps):
    """No number that steps d, e round up or compare lies within 1e-6 of its limit, so that rounding
    decides no node number."""
    for s in segments:
        assert abs(s.size / (0.1 * eps) - 1.0) > 1.0e-6
        if s.points:
            assert abs(s.needed - round(s.needed)) > 1.0e-6 or s.needed == 0.0
            assert s.span < 3.0 or abs(s.span / 6 - round(s.span / 6)) > 1.0e-6


def branches_met(p, q, eps):
    """The branches of steps d, e a pair meets, from the test's own count: "panels" a segment of
    several panels (longer than U_MAX), "N_MIN" one raised to N_MIN, "N_MAX" one cut to N_MAX,
    "dropped" one left out by BORDER_DROP, "linear" a node number decided by a linear weight
    (another number with the constant weights alone)."""
    segments = counted_segments(p, q, eps)
    kept = [segment for segment in segments if segment.points]
    met = {"panels": any(s.panels > 1 for s in kept),
           "N_MIN": any(math.ceil(s.needed) < 2 for s in kept),
           "N_MAX": any(math.ceil(s.needed) > 40 for s in kept),
           "dropped": len(kept) < len(segments),
           "linear": (counted_nodes(segments)
                      != counted_nodes(counted_segments(p, q, eps, weights=(0,))))}
    return {name for name, is_met in met.items() if is_met}


NODE_CASES = {
    "small-cell-on-a-side": ((0.0, 0.0, 1.0, 1.0, 0.0), (1.0, 0.3, 1.1, 0.4, 0.0), 1.0e-4,
                             {"N_MIN", "linear"}),
    "gap-1/1000": ((0.0, 0.0, 1.0, 1.0, 0.0), (1.001, 0.1, 1.4, 0.9, 0.0), 1.0e-4,
                   {"panels", "N_MIN", "dropped"}),
    "tall-cells-gap": ((0.0, 0.0, 0.4, 3.0, 0.0), (0.401, 0.0, 0.701, 1.0, 0.0), 1.0e-4,
                       {"panels", "N_MIN", "dropped"}),
    "small-cell-long-strip": ((0.0, 0.0, 0.01, 0.01, 0.0), (0.011, -0.44, 0.061, 1.06, 0.0),
                              1.0e-4, {"panels", "N_MIN", "linear"}),
    "coarse": ((0.0, 0.0, 0.3, 0.05, 0.0), (0.4, 0.02, 0.8, 0.03, 0.0), 1.0e-2, {"N_MIN"}),
    "default-eps-gap": ((0.0, 0.0, 0.3, 1.0, 0.0), (0.301, 0.2, 0.901, 0.4, 0.0), 1.0e-8,
                        {"panels", "N_MIN"}),
    "default-eps-strips": ((0.0, 0.0, 3.0, 0.02, 0.0), (0.0, 0.02, 3.0, 0.04, 0.0), 1.0e-8,
                           set()),
    "default-eps-two-levels": ((0.0, 0.0, 0.02, 1.0, 0.0), (-0.15, -0.03, 0.85, 0.97, -0.01),
                               1.0e-8, {"panels", "N_MIN"}),
    "tiny-cell": ((0.0, 0.0, 1.0, 1.0, 0.0), (1.1, 0.3, 1.10001, 0.30001, 0.0), 1.0e-12,
                  {"N_MAX", "linear"}),
}
"""Name -> (p, q, eps, the branches of `branches_met`)."""
NODES_GIVEN = {"small-cell-on-a-side": 199, "gap-1/1000": 171}
"""Node numbers of a count made outside this file and outside the code (fix round 1)."""


@pytest.mark.parametrize("name", NODE_CASES)
def test_AD_127b_node_number(name):
    """Sec. 5.6 'Border rule' b to e, D136: the number of nodes of `_border_geometry` `==` the
    test's own count (`counted_segments`; constants as numbers: SEGMENT_TOL 1e-12, BORDER_DROP
    0.1, U_MAX 6, N_MIN 2, N_MAX 40, N_EXTRA 1), for both orders of p and q. The branches each
    pair meets, checked by the own count (`branches_met`):

    - small-cell-on-a-side (1:10, eps 1e-4): N_MIN; a linear weight decides
    - gap-1/1000 (unequal sides and areas, 1e-4): several panels, N_MIN, segments dropped
    - tall-cells-gap (unequal sides and areas, 1e-4): three panels, N_MIN, segments dropped
    - small-cell-long-strip (1e-4): three panels, N_MIN; a linear weight decides
    - coarse (eps 1e-2): N_MIN for most segments
    - default-eps-gap (unequal, 1e-8): three panels, N_MIN
    - default-eps-strips (1:150, 1e-8): none; segments of one panel longer than 5, which a
      smaller U_MAX divides
    - default-eps-two-levels (1e-8): two panels, N_MIN
    - tiny-cell (size ratio 1e5, 1e-12): N_MAX; a linear weight decides (a count, no accuracy)

    No pair is decided by the middle of a segment: none was found (session note). No rounding: no
    number that is rounded up or compared lies within 1e-6 of its limit."""
    p, q, eps, branches = NODE_CASES[name]
    for first, second in ((p, q), (q, p)):
        segments = counted_segments(first, second, eps)
        assert_no_tie(segments, eps)
        assert branches_met(first, second, eps) == branches
        nodes = len(geometry(first, second, eps)[0])
        assert nodes == counted_nodes(segments), (name, nodes, counted_nodes(segments))
        assert nodes == NODES_GIVEN.get(name, nodes)
    log("AD_127b_node_number", name, nodes=nodes, eps=eps, branches=sorted(branches),
        segments=len(segments), dropped=sum(s.points == 0 for s in segments),
        panels=max(s.panels for s in segments))


# ============================================================ many cell pairs in one array


BEFORE = (
    ("11", (100, 100), (0, 0, 100, 100), 144, (
     2.3166408816897806e-13-9.332099257067932e-19j, 1.1583204408448903e-13-4.666049628533966e-19j,
     1.1583204408448903e-13-4.666049628533966e-19j, 6.57285086872468e-14-2.33860233345152e-19j,
     1.1583204408448903e-13-4.666049628533966e-19j, 1.1583204408448903e-13-4.666049628533966e-19j,
     6.57285086872468e-14-2.3386023334515205e-19j, 8.623756991416193e-14+1.407001911958108e-15j)),
    ("11", (400, 20), (0, 0, 400, 20), 184, (
     1.0394427083839406e-13-5.751644046310247e-19j, 5.197213541919703e-14-2.8758220231551235e-19j,
     5.197213541919703e-14-2.8758220231551235e-19j, 3.2148638691894514e-14-1.4554412865476091e-19j,
     5.197213541919703e-14-2.8758220231551235e-19j, 5.197213541919703e-14-2.8758220231551235e-19j,
     2.7556614919479868e-14-1.4380505117914605e-19j, 3.859987694590693e-14+6.30755795951071e-16j)),
    ("11", (200, 170), (200, 0, 330, 170), 168, (
     3.6662614895424814e-13-6.6012170967158116e-18j, 2.2731711736001233e-13-3.347083108602091e-18j,
     1.5207612681385313e-13-3.2706088154999103e-18j, 9.157723475071826e-14-1.6586932777589166e-18j,
     1.8331307447712405e-13-3.3006085483579058e-18j, 1.8331307447712407e-13-3.3006085483579058e-18j,
     9.615384800468571e-14-1.6539682988107336e-18j,
     1.3353223381788438e-13+2.2094597048622604e-15j)),
    ("11", (210, 100), (-300, 100, 0, 250), 210, (
     2.4871198126968895e-13-7.898294192590818e-18j, 1.0602589184657686e-13-3.897315411722266e-18j,
     1.4963596017637683e-13-4.0238756868392905e-18j, 6.29396078085092e-14-1.9864309485309466e-18j,
     1.3085336151374564e-13-3.962934157884477e-18j, 1.1463385007524364e-13-3.928281536233763e-18j,
     6.026326354038896e-14-1.971925788018031e-18j, 8.851797338396395e-14+1.4868990954823935e-15j)),
    ("11", (200, 200), (200, 60, 263, 120), 267, (
     9.427597432842063e-14-1.3490647682934268e-18j, 6.00612404919765e-14-6.839561508072593e-19j,
     4.215232000203473e-14-6.716257792478993e-19j, 2.635030208879912e-14-3.4057552532635655e-19j,
     4.588798267246119e-14-6.737722823486843e-19j, 4.732874858903126e-14-6.747305917646516e-19j,
     2.3669050551418565e-14-3.3736677155346213e-19j,
     3.4542945770832723e-14+5.693501401385034e-16j)),
    ("11", (400, 20), (0, 20, 400, 51), 250, (
     9.883422675166845e-14-8.894298429372921e-19j, 4.9417113375834226e-14-4.447149214686461e-19j,
     4.941711337583423e-14-4.447149214686461e-19j, 2.935323784628097e-14-2.2497483148588386e-19j,
     5.2536724336008025e-14-4.449428796863961e-19j, 4.4825887006277356e-14-4.443594114049377e-19j,
     2.353562735279997e-14-2.2230864357987473e-19j, 3.651050321111281e-14+5.986224780363439e-16j)),
    ("11", (300, 200), (301, 40, 507, 160), 330, (
     4.834750695801499e-13-1.2555585612092175e-17j, 3.0692908771675385e-13-6.411423462042386e-18j,
     1.9287119929166506e-13-6.186435508868709e-18j, 1.1831417112360245e-13-3.159019952017197e-18j,
     2.4173753479007496e-13-6.2777928060460874e-18j, 2.41737534790075e-13-6.277792806046088e-18j,
     1.2426747336833726e-13-3.1430760665647854e-18j,
     1.7375692523904227e-13+2.9001587954200956e-15j)),
    ("11", (300, 20), (120, -231, 140, -1), 342, (
     1.6642134983805733e-14-2.4512247727414476e-19j, 7.871331527260795e-15-1.2220329824360043e-19j,
     8.332110324856947e-15-1.225802021177815e-19j, 3.978148512324466e-15-6.114065085251432e-20j,
     8.022338152824141e-15-1.2241326735787655e-19j, 1.0751580511190856e-14-1.2433953662201517e-19j,
     5.144850420270191e-15-6.210251388522076e-20j, 6.0933580816451375e-15+1.0047971369673427e-16j)),
    ("11", (50, 40), (-70, -400, 430, -3), 379, (
     1.1730939228688856e-13-3.303357804660624e-18j, 5.938424030513823e-14-1.6542983997030488e-18j,
     4.489710203282946e-14-1.620649678765729e-18j, 2.301938651549186e-14-8.122531858067155e-19j,
     5.6120771462304756e-14-1.6481339060833577e-18j, 7.630997814121813e-14-1.6883672878896607e-18j,
     3.618778567128751e-14-8.425338582466668e-19j, 4.1997453574942813e-14+7.027681057495856e-16j)),
    ("11", (150, 300), (190, -80, 420, 130), 298, (
     5.838993036959857e-13-1.8250573347901147e-17j, 3.244589610713457e-13-9.20942061683476e-18j,
     2.4393103370324396e-13-8.9955209653244e-18j, 1.3386051762529775e-13-4.5404424020841395e-18j,
     2.6045466636017155e-13-9.036647874666405e-18j, 3.121844970055043e-13-9.185237254758582e-18j,
     1.421547860024645e-13-4.558065643397622e-18j, 2.079999606546225e-13+3.491825509189965e-15j)),
    ("21", (400, 370), (0, 0, 400, 370), 144, (
     2.4346669166854988e-12-1.1997959362970882e-16j, 1.2173334583427494e-12-5.998979681485441e-17j,
     1.2173334583427494e-12-5.998979681485441e-17j, 6.261114835156082e-13-3.021735926309424e-17j,
     1.2173334583427494e-12-5.998979681485441e-17j, 1.2173334583427494e-12-5.998979681485441e-17j,
     6.239143129695611e-13-3.0187531649779304e-17j, 8.622597992137835e-13+1.4523878162535244e-14j)),
    ("21", (400, 20), (170, -90, 190, 250), 307, (
     6.4569218619337005e-15-3.0323406630011977e-19j, 3.196973543847148e-15-1.5124585713415238e-19j,
     3.229845913717089e-15-1.5163435413102018e-19j, 1.6017902153513365e-15-7.566243091800716e-20j,
     3.233606916043027e-15-1.516796256111995e-19j, 3.1327252605682492e-15-1.5049929059819158e-19j,
     1.5710595024846202e-15-7.530651783972851e-20j, 2.2943051812738696e-15+3.856092335481823e-17j)),
    ("21", (60, 50), (-180, -210, 420, 190), 345, (
     7.912975339598243e-14-3.932135040620831e-18j, 3.9737924051430397e-14-1.968586815905484e-18j,
     3.737111288130708e-14-1.937332762614136e-18j, 1.888492469310728e-14-9.714471418249725e-19j,
     3.9494567515464954e-14-1.9651419699458412e-18j, 4.0197824629395496e-14-1.973959742931834e-18j,
     2.0138081835977694e-14-9.874491911096155e-19j, 2.8008109188255223e-14+4.719518141996846e-16j)),
    ("21", (350, 280), (350, 280, 610, 590), 210, (
     5.773825632910982e-13-3.876842050829976e-17j, 3.122270988185488e-13-1.9791213130681013e-17j,
     2.714671035711256e-13-1.908512544851686e-17j, 1.4783372634688015e-13-9.76124648893174e-18j,
     3.069020294489566e-13-1.9698648560991964e-17j, 2.6842744774087e-13-1.9034829431699347e-17j,
     1.4370282763444772e-13-9.689903341313075e-18j,
     1.9922692296549962e-13+3.4151621685681367e-15j)),
    ("21", (250, 90), (290, 30, 700, 260), 295, (
     1.7161939062927086e-13-1.0680069983784343e-17j, 9.211324336834809e-14-5.442513419331146e-18j,
     7.527606818416786e-14-5.169042044959401e-18j, 4.0649466499837943e-14-2.6382965461891894e-18j,
     8.650491087460636e-14-5.350750431495196e-18j, 8.398793255517465e-14-5.312263736964799e-18j,
     4.246333259859924e-14-2.663445937836993e-18j, 5.964933618291734e-14+1.0174922370848912e-15j)),
    ("12", (330, 280), (70, -110, 390, 210), 348, (
     1.0669696018299937e-12-5.202183711966055e-17j, 5.457003919939655e-13-2.6166254706868576e-17j,
     5.216960374641684e-13-2.586068276804543e-17j, 2.7204042393136384e-13-1.3072230901069591e-17j,
     5.189636093048281e-13-2.5827147419184788e-17j, 5.503695621267052e-13-2.622295212793724e-17j,
     2.7206158920304897e-13-1.307284549613625e-17j, 3.78157724360646e-13+6.366536033410152e-15j)),
    ("12", (30, 500), (-240, 100, 260, 130), 308, (
     2.4199535584128947e-14-1.2218820490540442e-18j, 1.2098136442155082e-14-6.109181414154776e-19j,
     1.213230660458782e-14-6.113613429458073e-19j, 6.0816105209706844e-15-3.0587941647811337e-19j,
     1.1233860033342783e-14-5.996604972891808e-19j, 1.21442504754114e-14-6.115605844503072e-19j,
     5.652085533861921e-15-3.0032429946573906e-19j, 8.555705185391308e-15+1.4427773424564107e-16j)),
    ("12", (600, 500), (180, 140, 240, 190), 348, (
     9.497750472092709e-14-4.8627983552104596e-18j, 4.4932800216184325e-14-2.396979515515098e-18j,
     4.7691827776452214e-14-2.4344284224362964e-18j, 2.2699629106286566e-14-1.2018284803914584e-18j,
     4.5364583275089685e-14-2.403487747390433e-18j, 4.766866231169928e-14-2.433945693113342e-18j,
     2.286854219094235e-14-1.2043229582481518e-18j, 3.35451365296366e-14+5.660653753328096e-16j)),
    ("12", (200, 300), (-410, 300, 0, 430), 206, (
     2.590330000523856e-13-1.6123596261866613e-17j, 1.232212209284076e-13-7.959136792264566e-18j,
     1.4289675963476753e-13-8.277897916084566e-18j, 6.840884835690131e-14-4.0934448006858795e-18j,
     1.3690989320521158e-13-8.177397663989818e-18j, 1.2640832603259142e-13-8.012651253769486e-18j,
     6.709607446837379e-14-4.068358304296582e-18j, 9.003058793153643e-14+1.5357238554121042e-15j)),
    ("12", (120, 440), (161, -30, 350, 470), 326, (
     5.026293293758392e-13-2.6662287222152003e-17j, 2.5770048554845756e-13-1.3415750681794519e-17j,
     2.411481064314524e-13-1.319699200899772e-17j, 1.2402437397780685e-13-6.645733290345034e-18j,
     2.5131466468791956e-13-1.3331143611076003e-17j, 2.513146646879196e-13-1.3331143611076006e-17j,
     1.29983010303934e-13-6.726546416594947e-18j, 1.7705919985959194e-13+2.993039275978325e-15j)),
)
"""Cell pairs and what the code before WP-08o gave for them at the default tolerance, printed (repr)
on the base commit 54dcb95 before any change to pymom/: the levels of p and q ("1" 0.8 mm, "2" 0.4
mm), the sides of p, whose lower left corner is the origin, x0, y0, x1, y1 of q (micrometres), the
number of nodes, and the eight basic integrals in the order of `mom._BASIC` with the SP tables. They
are values of the tables: a package that changes the tables reprints them."""
BEFORE_LEVELS = {"1": Z_SP, "2": Z_SP2}


@pytest.mark.parametrize("levels", ("11", "21", "12"))
def test_AD_127b_before(levels):
    """D153 (WP-08o): the pairs of `BEFORE` of one ordered pair of levels in one array: the same
    cell, common edges and corners, a part of a side, strips, gaps down to 1/300 of a cell, whose
    segments have two panels, overlaps on two levels; sides to 1:20, size ratios to 10. The number
    of nodes of each pair `==` the printed one, the eight basic integrals within REL_BEFORE of the
    self term of the printed ones. No node number is decided by rounding (`assert_no_tie`). Not
    independent."""
    cases = [case for case in BEFORE if case[0] == levels]
    z_p, z_q = (BEFORE_LEVELS[one] for one in levels)
    p_cells = [(0.0, 0.0, *(side * M.UM for side in sides), z_p) for _, sides, *_ in cases]
    q_cells = [(*(value * M.UM for value in corners), z_q) for _, _, corners, *_ in cases]
    panels = []
    for p, q in zip(p_cells, q_cells):
        segments = counted_segments(p, q, mom.PAIR_TOL)
        assert_no_tie(segments, mom.PAIR_TOL)
        panels.append(max(segment.panels for segment in segments))
    pair, _, _ = mom._border_geometry(columns(*p_cells), columns(*q_cells), mom.PAIR_TOL)
    assert np.bincount(pair).tolist() == [case[3] for case in cases]
    request = tuple((kind, M.sp_table(kind, z_p, z_q), mom._WEIGHT_PAIRS[kind])
                    for kind in tables.KINDS)
    found = mom._border_rule(request, columns(*p_cells), columns(*q_cells), mom.PAIR_TOL)
    assert set(found) == set(mom._BASIC)
    errors = {}
    for k, (p, q, case) in enumerate(zip(p_cells, q_cells, cases)):
        scales = sp_self_terms(p, q)
        for one, value in zip(mom._BASIC, case[4]):
            errors[case[1], case[2], one] = abs(found[one][k] - value) / scales[one[0]]
    worst = max(errors, key=errors.get)
    log("AD_127b_before", levels, pairs=len(cases), err=errors[worst], at=worst, panels=panels,
        tol=REL_BEFORE)
    assert errors[worst] <= REL_BEFORE, (worst, errors[worst])
    assert levels != "11" or max(panels) > 1


SEED = 20261227
POSITIONS = ("same", "side", "corner", "overlap", "gap", "small gap", "gap 0", "inside")


def seeded_pair(rng, position):
    """Two cells (x0, y0, x1, y1), the lower left corner of the first at the origin, longest sides 1
    mm to 1 um and, in each cell, 1:1 to 1:1000; position: one of POSITIONS, the second cell on
    either side of the first one: "same" cell; a part of a "side" in common; a "corner"; an
    "overlap"; a "gap" of 0.01 to 1 or, "small gap", 1e-6 to 1e-3 longest sides; "gap 0", side by
    side up to the last digit of a coordinate; "inside", two sides on one line."""
    def cell():
        sides = 10.0 ** rng.uniform(-3.0, 0.0) * np.array([1.0, 10.0 ** rng.uniform(-3.0, 0.0)])
        return (MM * sides)[rng.permutation(2)].tolist()

    a, b = cell()
    c, d = (a, b) if position == "same" else cell()
    longest = max(a, b, c, d)
    across = rng.uniform(-d, b)    # a common part along y
    x, y = {"same": (0.0, 0.0), "side": (a, across), "corner": (a, b), "gap 0": (a, across),
            "overlap": (rng.uniform(-c, a), across), "inside": (0.0, across),
            "gap": (a + longest * 10.0 ** rng.uniform(-2.0, 0.0), across),
            "small gap": (a + longest * 10.0 ** rng.uniform(-6.0, -3.0), across)}[position]
    if position == "gap 0":
        x = math.nextafter(x, rng.choice([0.0, 1.0]))
    if rng.random() < 0.5:    # the other side along x: x0 -> a - c - x0
        x = a - c - x
    if rng.random() < 0.5:    # x and y exchanged
        return (0.0, 0.0, b, a), (y, x, y + d, x + c)
    return (0.0, 0.0, a, b), (x, y, x + c, y + d)


@pytest.mark.parametrize("levels", ("one", "two"))
def test_AD_127b_block_independent(monkeypatch, levels):
    """AD-127b (vi), D153: 100 seeded cell pairs (`seeded_pair`: sides to 1:1000, size ratios to
    1000) with the tables of one level, 100 with those of two levels, in arrays of 1, 7 and 64 and,
    in another order, of 64: nodes, distances, weights and the eight basic integrals of each pair
    `==` those of the pair alone. So no pair takes a number of another one, whatever segments,
    panels and node numbers stand beside it. A division by zero or an invalid operation, as by the
    distance of a segment that is left out, raises. A pair without any node, among others, gives 0.
    Not independent."""
    rng = np.random.default_rng(SEED + (levels == "two"))
    names = [POSITIONS[k % len(POSITIONS)] for k in range(100)]
    pairs = [seeded_pair(rng, name) for name in names]
    order = rng.permutation(len(pairs)).tolist()
    z = (Z_SP, Z_SP) if levels == "one" else (Z_SP2, Z_SP)
    request = tuple((kind, M.sp_table(kind, *z), mom._WEIGHT_PAIRS[kind]) for kind in tables.KINDS)

    def results(members):
        """Per pair of one array: (distances, weights, the basic integrals)."""
        p, q = (columns(*cells) for cells in zip(*(pairs[k] for k in members)))
        pair, rho, weights = mom._border_geometry(p, q, mom.PAIR_TOL)
        assert np.all(np.diff(pair) >= 0)
        found = mom._border_rule(request, p, q, mom.PAIR_TOL)
        assert all(value.shape == (len(members),) for value in found.values())
        return [(rho[pair == one], weights[..., pair == one],
                 [complex(found[basic][one]) for basic in mom._BASIC])
                for one in range(len(members))]

    def in_arrays(size, members):
        found = {}
        for start in range(0, len(members), size):
            part = members[start:start + size]
            found.update(zip(part, results(part), strict=True))
        return found

    def assert_equal(found, alone, size):
        assert set(found) == set(alone)
        for k, (rho, weights, values) in found.items():
            assert np.array_equal(rho, alone[k][0]), (names[k], pairs[k], size)
            assert np.array_equal(weights, alone[k][1]), (names[k], pairs[k], size)
            assert values == alone[k][2], (names[k], pairs[k], size)

    everything = list(range(len(pairs)))
    with np.errstate(divide="raise", invalid="raise"):
        alone = in_arrays(1, everything)
        for size, members in ((7, everything), (64, everything), (64, order)):
            assert_equal(in_arrays(size, members), alone, size)
        # pairs without any node between others that have some: the largest size of a pair decides
        sizes = [max(s.size for s in counted_segments((*p, 0.0), (*q, 0.0), mom.PAIR_TOL))
                 for p, q in pairs]
        monkeypatch.setattr(mom, "BORDER_DROP", float(np.median(sizes)) / mom.PAIR_TOL)
        fewer = in_arrays(1, everything)
        assert_equal(in_arrays(7, everything), fewer, 7)
    empty = [len(rho) == 0 for rho, _, _ in fewer.values()]
    assert empty == [size < np.median(sizes) for size in sizes]
    assert all(fewer[k][2] == [0j] * 8 for k in everything if empty[k])
    # guards: many node numbers; segments left out in one pair and there in the next: 24 of the 56
    # for the same cell, 42 for a common corner, 49 for a side on the line of another
    counts = [len(rho) for rho, _, _ in alone.values()]
    of_pair = np.bincount(mom._border_segments(*(columns(*cells) for cells in zip(*pairs))).pair)
    assert len(set(counts)) > 30 and set(of_pair.tolist()) == {24, 42, 49, 56}
    log("AD_127b_block_independent", levels, pairs=len(pairs), nodes=(min(counts), max(counts)),
        segments=(min(of_pair), max(of_pair)), without_node=sum(empty))


def test_AD_127b_limits():
    """Sec. 5.6 'Border rule' b, h: a border with |d|, or a piece of two parallel sides, not longer
    than SEGMENT_TOL (1e-12) times the longest side of the two cells of its own pair is left out.
    Lengths in units of a side. (i) 1.1 times the limit of a pair of unit cells: the segment is
    there, and all segments `==` those of the pair alone if pairs 1000 times larger, whose limit is
    900 times that length, stand before and after it. (ii) A distance of 1e-13 between a cell of
    1e-3 and one of 1, either of them the observation cell: above the limit of the small cell,
    below that of the pair, so left out: the segments of a common side. (iii) A piece of 0.9 times
    the limit, not 0, is left out: the segments of sides of equal length."""
    unit = (0.0, 0.0, 1.0, 1.0)
    large = ((0.0, 0.0, 1.0e3, 1.0e3), (1.0e3, 200.0, 1.9e3, 900.0))

    def beside(gap):
        return unit, (1.0 + gap, 0.25, 2.0 + gap, 0.75)

    def taller(more):
        """A gap of half a side; the sides along y differ by `more` in length."""
        return unit, (1.5, 0.0, 2.5, 1.0 + more)

    def segments(*pairs):
        """Per pair of one array its segments, a dict field -> values."""
        found = mom._border_segments(*(columns(*cells) for cells in zip(*pairs)))
        return [{name: values[..., found.pair == k]
                 for name, values in zip(found._fields[1:], found[1:])} for k in range(len(pairs))]

    def count(pair):
        return len(segments(pair)[0]["d"])

    def lengths(pair):
        """The lengths of the parallel pieces."""
        found, = segments(pair)
        return (found["t_1"] - found["t_0"])[found["parallel"]]

    # (i)
    assert np.min(np.abs(segments(beside(1.1e-12))[0]["d"])) < 1.2e-12
    assert np.sum(lengths(taller(1.1e-12)) < 1.2e-12) == 4    # e_i, f_j along y: 2 x 2
    for pair in (beside(1.1e-12), taller(1.1e-12)):
        alone, = segments(pair)
        _, among, _ = segments(large, pair, large)
        for name, values in alone.items():
            assert np.array_equal(among[name], values), (pair, name)
    # just below the limit
    assert count(beside(0.9e-12)) == count(beside(0.0)) < count(beside(1.1e-12))
    # (ii)
    small, gap = 1.0e-3, 1.0e-13
    for g in (0.0, gap):
        first = (0.0, 0.0, small, small), (small + g, -0.3, small + 1.0, 0.7)
        second = unit, (-small - g, 0.3, -g, 0.3 + small)
        for pair in (first, second):
            found, = segments(pair)
            assert np.min(np.abs(found["d"])) > 1.0e-12, (g, pair)
            # as `_block_independent`: 49 of the 56 for a side on the line of another
            assert len(found["d"]) == 49, (g, pair)
    # (iii)
    assert count(taller(0.9e-12)) == count(taller(0.0))
    assert np.min(lengths(taller(0.9e-12))) > 1.0e-12
    log("AD_127b_limits", "unit cells", beside=count(beside(1.1e-12)), touching=count(beside(0.0)),
        taller=count(taller(1.1e-12)), equal=count(taller(0.0)))


# ================================================================ which rule, settings


def constant(kind="k_phi", same_level=True, rho_max=100.0):
    return R.ConstantKernel(kind, same_level, rho_max, 1.0, 0.5 if same_level else 0.0)


def counted_rules(monkeypatch):
    """Wraps the three rules of `mom` by recorders; returns the list of (rule, tol or None) in call
    order."""
    calls = []
    for rule in ("border", "near", "far"):
        original = getattr(mom, f"_{rule}_rule")

        def wrapper(*args, _rule=rule, _original=original):
            calls.append((_rule, args[3] if _rule == "border" else None))
            return _original(*args)

        monkeypatch.setattr(mom, f"_{rule}_rule", wrapper)
    return calls


def test_AD_127b_range(monkeypatch):
    """D135, D150, "Which rule": by default a pair takes the border rule while its gap (3-D
    distance) is at most one larger cell diameter, touching or not, the far rule beyond (n_f = 6 up
    to two diameters, 4 beyond); a pair exactly on a limit belongs to the closer range, one just
    above it to the farther; `rule` stays the position of the pair (step 4). Exact in floats: 3 x 4
    cells, diameter 5. "n_f_close" and "n_f" act beyond the range with "pair_rule" "border". The
    counts, max_cell_d and lambda_g reports of `z_matrix` do not depend on the rule."""
    calls = counted_rules(monkeypatch)
    cell = (0.0, 0.0, 3.0, 4.0, 0.0)
    one, two = constant(), constant(same_level=False)
    border, close, distant = {"pair_tol": 1.0e-8}, {"n_f": 6}, {"n_f": 4}

    def beside(gap, height=4.0):
        return (3.0 + gap, 0.0, 6.0 + gap, height, 0.0)

    def above(gap, dz):
        return (3.0 + gap, 0.0, 6.0 + gap, 4.0, dz)

    cases = {
        "touching": (one, beside(0.0), "near", border),
        "small gap": (one, beside(1.0e-3), "far", border),
        "one-cell gap": (one, beside(3.0), "far", border),
        "just below one diameter": (one, beside(5.0 * (1.0 - 1.0e-9)), "far", border),
        "one diameter": (one, beside(5.0), "far", border),
        "just above one diameter": (one, beside(5.0 * (1.0 + 1.0e-9)), "far", close),
        "just below two diameters": (one, beside(10.0 * (1.0 - 1.0e-9)), "far", close),
        "two diameters": (one, beside(10.0), "far", close),
        "just above two diameters": (one, beside(10.0 * (1.0 + 1.0e-9)), "far", distant),
        "the larger diameter counts": (one, beside(5.5, 8.0), "far", border),
        "levels, just below": (two, (0.0, 0.0, 3.0, 4.0, 5.0 * (1.0 - 1.0e-9)), "near", border),
        "levels, one diameter": (two, (0.0, 0.0, 3.0, 4.0, 5.0), "far", border),
        "levels, just above": (two, (0.0, 0.0, 3.0, 4.0, 5.0 * (1.0 + 1.0e-9)), "far", close),
        "3-D gap below": (two, above(3.0, 3.99), "far", border),
        "3-D gap one diameter": (two, above(3.0, 4.0), "far", border),
        "3-D gap above": (two, above(3.0, 4.0 * (1.0 + 1.0e-9)), "far", close),
    }
    for name, (kernel, q, position, orders) in cases.items():
        for given in (None, {"pair_rule": "border"}):
            calls.clear()
            for a, b in ((cell, q), (q, cell)):
                res = mom.cell_pair_integral(kernel, VAC, a, "1", b, "1", orders=given)
                assert (res.rule, res.orders) == (position, orders), (name, given, res)
                assert res.pieces == 0 and res.reported == ()
            want = ("border", 1.0e-8) if orders is border else ("far", None)
            assert calls == [want, want], (name, given, calls)
    far_orders = {"pair_rule": "border", "n_f_close": 3, "n_f": 2}
    for gap, want in ((3.0, border), (5.0, border), (5.0 * (1.0 + 1.0e-9), {"n_f": 3}),
                      (10.0, {"n_f": 3}), (10.0 * (1.0 + 1.0e-9), {"n_f": 2})):
        res = mom.cell_pair_integral(one, VAC, cell, "1", beside(gap), "1", orders=far_orders)
        assert res.orders == want, (gap, res.orders)
    # counts of a fill: positions, whatever the rule
    kernels = A.constant_kernels([Z_SP2, Z_SP])
    for mesh in (A.P6_2L, A.P6_2L_U):
        by_default = mom.z_matrix(mesh, kernels, SP, OMEGA25, engine="python")
        product = mom.z_matrix(mesh, kernels, SP, OMEGA25, orders=A.ORDERS_C, engine="python")
        for name in ("near_pairs", "far_pairs", "max_cell_d", "reported"):
            assert getattr(by_default, name) == getattr(product, name), name
        assert by_default.far_pairs > 0 and by_default.settings == {}
    log("AD_127b_range", "constant kernels", cases=len(cases))


class _Raising(R.ConstantKernel):
    """A constant kernel object whose methods raise: a call shows that a check came late."""

    def _raise(self, rho):
        raise AssertionError("kernel called")

    regular = value = regular_array = value_array = repeated_integrals = _raise


NEAR_KEYS = {"n_o": 2, "n_u": 2, "n_r": 2, "n_o_thin": 2, "n_u_thin": 2,
             "near_weights": "ray_moments"}
FAR_KEYS = {"n_f_close": 2, "n_f": 2}


def expected_rule(pair_rule, has_tol, key):
    """The table of "Which rule" (D135), written out: the rule of a close pair, or None if the
    combination is refused; key: a setting of the product rule or None."""
    if key in NEAR_KEYS and (pair_rule == "border" or has_tol):
        return None
    if has_tol and pair_rule == "product":
        return None
    if pair_rule is not None:
        return pair_rule
    if has_tol:
        return "border"
    return "product" if key in NEAR_KEYS else "border"


def test_AD_127b_choice(monkeypatch):
    """D135, D136: every combination of "pair_rule" (absent, "border", "product"), "pair_tol"
    (absent, given) and one setting of the product rule (absent, each of the eight): the rule of a
    touching pair, or a ValueError that names both keys before any kernel call; "n_f_close" and
    "n_f" alone leave the border rule (Q403, WP-08k). Bad values of the two keys are refused; the
    ends of PAIR_TOL_RANGE are accepted. `z_matrix`, `a_element`, `v_element`, `b_filament` take
    the same choice, record the settings given, and `port_impedance` takes those of the matrix."""
    assert mom.PAIR_RULE == "border" and mom.PAIR_RULES == ("border", "product")
    calls = counted_rules(monkeypatch)
    raising = _Raising("k_phi", True, 100.0)
    cell, q = (0.0, 0.0, 1.0, 1.0, 0.0), (1.0, 0.0, 2.0, 1.0, 0.0)
    settings = {**NEAR_KEYS, **FAR_KEYS}
    # "far_rule", "far_tol": `test_AD_127c_choice`
    assert {"pair_rule", "pair_tol", "far_rule", "far_tol", *settings} == set(mom.ORDER_KEYS)
    seen = {"border": 0, "product": 0, None: 0}
    for pair_rule, has_tol, key in itertools.product((None, *mom.PAIR_RULES), (False, True),
                                                     (None, *settings)):
        orders = {} if key is None else {key: settings[key]}
        orders.update({} if pair_rule is None else {"pair_rule": pair_rule})
        orders.update({"pair_tol": 1.0e-5} if has_tol else {})
        want = expected_rule(pair_rule, has_tol, key)
        seen[want] += 1
        calls.clear()
        if want is None:
            with pytest.raises(ValueError, match="orders: ") as info:
                mom.cell_pair_integral(raising, VAC, cell, "1", q, "1", orders=orders)
            named = [name for name in orders if repr(name) in str(info.value)]
            assert len(named) == 2, (orders, str(info.value))
            assert calls == []
            continue
        res = mom.cell_pair_integral(constant(), VAC, cell, "1", q, "1", orders=orders)
        if want == "border":
            assert calls == [("border", 1.0e-5 if has_tol else 1.0e-8)], orders
        else:
            assert calls == [("near", None)], orders
        assert set(res.orders) == ({"pair_tol"} if want == "border" else {"n_o", "n_u", "n_r"})
    assert min(seen.values()) > 0
    for key, values in (("pair_rule", ("Border", "near", "", b"border", 1, None, ["border"])),
                        ("pair_tol", (0.99e-12, 1.01e-2, 0.0, -1.0e-8, math.nan, math.inf, "1e-8",
                                      True, None, 1.0e-8 + 0j))):
        for value in values:
            with pytest.raises(ValueError, match=rf"orders\['{key}'\] must"):
                mom.cell_pair_integral(raising, VAC, cell, "1", q, "1", orders={key: value})
    for tol in (*mom.PAIR_TOL_RANGE, np.float64(1.0e-6)):
        res = mom.cell_pair_integral(constant(), VAC, cell, "1", q, "1",
                                     orders={"pair_tol": tol})
        assert is_border(res, float(tol))
    # the callers: the same choice, the settings recorded
    mesh = M.grid_mesh(H, [(0, 0), (1, 0), (2, 0)], z=Z_SP)
    kernels = {(kind, Z_SP, Z_SP): M.sp_table(kind, Z_SP, Z_SP) for kind in tables.KINDS}
    port = ports.FilamentPort(H / 2, H / 2, Z_SP, 0.0)
    key = ("p_phi", 0.0, Z_SP, Z_SP)
    port_tables = {key: ports.voltage_kernel_table(SP, OMEGA25, 0.0, Z_SP, Z_SP, M.SP_RHO_MAX,
                                                   k_table=kernels["k_phi", Z_SP, Z_SP])}
    for orders, want in ((None, ("border", 1.0e-8)), ({"pair_tol": 1.0e-5}, ("border", 1.0e-5)),
                         ({"pair_rule": "product", "n_o": 2, "n_u": 2, "n_r": 2}, ("near", None))):
        given = orders or {}
        calls.clear()
        matrix = mom.z_matrix(mesh, kernels, SP, OMEGA25, orders=orders, engine="python")
        results = [matrix, mom.a_element(mesh, 0, 1, kernels, SP, OMEGA25, orders=orders),
                   mom.v_element(mesh, 0, 1, kernels, SP, OMEGA25, orders=orders),
                   ports.b_filament(mesh, port, port_tables, SP, OMEGA25, orders=orders),
                   ports.port_impedance(mesh, (port,), matrix, kernels, port_tables, SP, OMEGA25)]
        assert all(res.settings == given for res in results), orders
        assert {call for call in calls if call[0] != "far"} == {want}, (orders, set(calls))
    refused = {"pair_tol": 1.0e-6, "n_o": 4}
    late = {(kind, Z_SP, Z_SP): _Raising(kind, True, 1.0) for kind in tables.KINDS}
    for call in (lambda: mom.z_matrix(mesh, late, SP, OMEGA25, orders=refused, engine="python"),
                 lambda: mom.a_element(mesh, 0, 1, late, SP, OMEGA25, orders=refused),
                 lambda: mom.v_element(mesh, 0, 1, late, SP, OMEGA25, orders=refused),
                 lambda: ports.b_filament(mesh, port, {key: _Raising("p_phi", True, 1.0)}, SP,
                                          OMEGA25, orders=refused)):
        with pytest.raises(ValueError, match="orders: 'n_o' .* 'pair_tol'"):
            call()


# ================================================================ one geometry per pair


class _Recording(R.ConstantKernel):
    """A constant kernel object that keeps the arrays `repeated_integrals` was called with."""

    def __init__(self, kind, same_level, rho_max):
        super().__init__(kind, same_level, rho_max)
        self.seen = []

    def repeated_integrals(self, rho):
        self.seen.append(np.array(rho))
        return super().repeated_integrals(rho)


def test_AD_127b_geometry(monkeypatch):
    """The geometry of a close pair is formed without the kernel, once per pass, for both kinds
    (D135; Sec. 5.6 'Border rule', D137): in `z_matrix` on P6-2L the pairs of all `_border_geometry`
    calls together are the translation classes closer than one diameter, each once (WP-08o), with
    the cells and the tolerance only; after each call both kinds, of one pair of levels, get exactly
    its distances R; R real, C real of shape (4, 3, 3, K); at most 250 nodes per pair. And one
    integral alone equals (`==`) the same integral of the full request: M_ab is one value per cell
    pair."""
    calls = []
    original = mom._border_geometry
    assert list(inspect.signature(original).parameters) == ["p", "q", "tol"]
    levels = [Z_SP2, Z_SP]
    kernels = {(kind, z_m, z_n): _Recording(kind, z_m == z_n, 10.0) for kind in tables.KINDS
               for z_m in levels for z_n in levels if z_m <= z_n}

    def looked_up():
        return {key: len(kernel.seen) for key, kernel in kernels.items()}

    def recording(*args):
        result = original(*args)
        calls.append((args, result, looked_up()))
        return result

    monkeypatch.setattr(mom, "_border_geometry", recording)
    mom.z_matrix(A.P6_2L, kernels, SP, OMEGA25, engine="python")
    keys = {mom._relative_cells(A.P6_2L, lo, hi)
            for lo in range(len(A.P6_2L.cells)) for hi in range(lo, len(A.P6_2L.cells))}
    close = collections.Counter((p[:4], q[:4], *sorted((p[4], q[4]))) for _, p, q in keys
                                if mom._classify(p, q)[1] < mom._classify(p, q)[2])
    found = collections.Counter()
    counts = []
    ends = [before for _, _, before in calls[1:]] + [looked_up()]
    for ((p, q, tol), (pair, rho, weights), before), after in zip(calls, ends):
        assert tol == mom.PAIR_TOL and p.shape == q.shape == (4, p.shape[1])
        assert rho.dtype == float and weights.dtype == float
        assert rho.shape == pair.shape and weights.shape == (4, 3, 3, len(rho))
        assert np.all(np.diff(pair) >= 0)
        counts.extend(np.bincount(pair, minlength=p.shape[1]).tolist())
        (_, z_m, z_n), other = [key for key in kernels if after[key] != before[key]]
        assert other[1:] == (z_m, z_n)
        for kind in tables.KINDS:
            key = (kind, z_m, z_n)
            assert after[key] == before[key] + 1
            assert np.array_equal(kernels[key].seen[before[key]], rho)
        found.update((tuple(one), tuple(two), z_m, z_n)
                     for one, two in zip(p.T.tolist(), q.T.tolist()))
    assert found == close and not any(calls[0][2].values())
    log("AD_127b_geometry", "P6-2L", passes=len(calls), pairs=sum(found.values()),
        nodes=sorted(counts))
    assert len(calls) < sum(found.values()) == len(counts)
    assert max(counts) <= 250
    p, q, _ = DIFFERENCE_CASES["part-of-side"]
    request = M.full_request(p, q)
    calls.clear()
    full, _ = pair_values(request, SP, p, q)
    assert len(calls) == 1
    for kind, table, _ in request:
        for pair in PAIRS:
            alone, _ = pair_values(((kind, table, (pair,)),), SP, p, q)
            assert alone[(kind, *pair)] == full[(kind, *pair)], (kind, pair)


# ============================================================ reports and robustness


def test_AD_127b_report():
    """Q371: a close pair with cell size / d above CELL_D_REPORT = 300 is not reported by the border
    rule, neither by `cell_pair_integral` nor by `z_matrix`; the product rule reports it. cell_d
    and max_cell_d are the same."""
    side = 1.0 * MM
    stack = M._stack_with_d(side / 301.0)
    cell, q = (0.0, 0.0, side, side, 0.0), (side, 0.0, 2 * side, side, 0.0)
    product = {"pair_rule": "product", "n_o_thin": 2, "n_u_thin": 2, "n_r": 2}
    for given, reported in ((None, 0), ({"pair_tol": 1.0e-6}, 0), (product, 1)):
        res = mom.cell_pair_integral(constant(), stack, cell, "1", q, "1", orders=given)
        assert res.rule == "near" and res.cell_d > mom.CELL_D_REPORT
        assert len(res.reported) == reported, (given, res.reported)
        mesh = mom.Mesh([cell, q])
        filled = mom.z_matrix(mesh, A.constant_kernels([0.0]), stack, M.OMEGA1, orders=given,
                              engine="python")
        found = [text for text in filled.reported if text.startswith("near pair with cell size")]
        assert len(found) == reported and filled.max_cell_d == res.cell_d


class _OneBad(R.ConstantKernel):
    """A constant kernel object with one bad entry in `repeated_integrals`: row n - 2 of the
    middle node."""

    def __init__(self, kind, bad, n):
        super().__init__(kind, True, 100.0)
        self.bad, self.n = bad, n

    def repeated_integrals(self, rho):
        out = super().repeated_integrals(rho)
        out[self.n - 2, len(rho) // 2] = self.bad
        return out


def test_AD_127b_nonfinite():
    """Sec. 4a: a nan or inf in any of Hat H_2 ... Hat H_5 at one node is a ValueError that names
    the border rule, from `cell_pair_integral` and, for the second kind of the pass, from
    `z_matrix`; and every refusal of `cell_pair_integral` and `z_matrix` comes before the first
    kernel call (a kernel object whose methods raise)."""
    cell, q = (0.0, 0.0, 1.0, 1.0, 0.0), (1.0, 0.0, 2.0, 1.0, 0.0)
    message = r"cell-pair integral \(border rule\) is nan or inf"
    for bad, n in itertools.product((math.nan, math.inf), range(2, 6)):
        with pytest.raises(ValueError, match=message), np.errstate(invalid="ignore"):
            mom.cell_pair_integral(_OneBad("k_phi", bad, n), VAC, cell, "1", q, "1")
    mesh = mom.Mesh([cell, q])
    kernels = {**A.constant_kernels([0.0]), ("k_phi", 0.0, 0.0): _OneBad("k_phi", math.nan, 3)}
    with pytest.raises(ValueError, match=message):
        mom.z_matrix(mesh, kernels, VAC, M.OMEGA1, engine="python")
    good = dict(kernel=_Raising("k_phi", True, 100.0), stack=VAC, p=cell, t_p="1", q=q, t_q="1",
                orders=None)
    without = R.ConstantKernel("k_phi", True, 100.0)
    without.repeated_integrals = None
    for change in (dict(p=(0, 0, 0, 1, 0)), dict(q=(0, 0, 1, math.nan, 0)), dict(t_p="x"),
                   dict(t_q=1), dict(stack="vac"), dict(orders={"pair_tol": 1.0}),
                   dict(orders={"pair_rule": "border", "n_o": 2}),
                   dict(orders={"pair_rule": "product", "pair_tol": 1.0e-6}),
                   dict(kernel=_Raising("k_phi", False, 100.0)),
                   dict(kernel=_Raising("k_phi", True, 1.0)), dict(kernel=without)):
        a = {**good, **change}
        with pytest.raises(ValueError):
            mom.cell_pair_integral(a["kernel"], a["stack"], a["p"], a["t_p"], a["q"], a["t_q"],
                                   orders=a["orders"])
    late = {key: _Raising(key[0], True, 100.0) for key in kernels}
    for bad_orders in ({"pair_tol": math.nan}, {"pair_rule": None}):
        with pytest.raises(ValueError):
            mom.z_matrix(mesh, late, VAC, M.OMEGA1, orders=bad_orders, engine="python")


def test_AD_127b_rho_clip():
    """Step f, Sec. 4a: a distance above the kernel's rho_max by at most RHO_CLIP (relative) is
    taken as rho_max, more is a RuntimeError before the kernel call, which names the pair, also
    among others in one array (WP-08o). The private rule with a rho_max next to the largest distance
    of the pair (the public functions refuse a rho_max below the corner distance)."""
    p, q = (0.0, 0.0, 1.0, 1.0, 0.0), (1.0, 0.0, 2.0, 1.0, 0.0)
    reach = float(np.max(geometry(p, q, 1.0e-8)[0]))
    assert reach <= mom._max_lateral(p, q)
    pairs = (("1", "1"),)
    values = {}
    for factor in (1.0, 1.0 - 0.5 * mom.RHO_CLIP):
        kernel = _Recording("k_phi", True, reach * factor)
        values[factor] = mom._border_rule((("k_phi", kernel, pairs),), columns(p), columns(q),
                                          1.0e-8)["k_phi", "1", "1"]
        assert values[factor].shape == (1,)
        assert np.max(kernel.seen[0]) == reach * factor
    assert abs(values[1.0][0] - 1.0) <= 1.0e-7
    assert abs(values[1.0 - 0.5 * mom.RHO_CLIP][0] - values[1.0][0]) <= 1.0e-11
    late = _Raising("k_phi", True, reach * (1.0 - 2.0 * mom.RHO_CLIP))
    with pytest.raises(RuntimeError, match="rho_max"):
        mom._border_rule((("k_phi", late, pairs),), columns(p), columns(q), 1.0e-8)
    # between two pairs whose distances are smaller: the message names the pair and its distance
    cells_p, cells_q = columns(p, p, p), columns(p, q, p)
    with pytest.raises(RuntimeError) as error:
        mom._border_rule((("k_phi", late, pairs),), cells_p, cells_q, 1.0e-8)
    assert (f"distance {reach!r} between the cells {p[:4]!r} and {q[:4]!r} lies above"
            in str(error.value))
