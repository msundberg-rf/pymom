"""Rung 6, WP-06c: mesh, rooftops, charge doublets, cell-pair integrals, a_ij and v_ij
(AD-123, AD-123a, AD-124, AD-127, AD-127a, AD-128).

Oracles and tolerances: WP-06c Sec. 6 and the register
entries. The vacuum reference (D98 = Q184 (a)) and the closed-form kernel objects are in
tests/rung6/mom_refs.py. k0 = omega sqrt(mu0 eps0) with `tl.MU_0`, `tl.EPS_0` in every
closed-form oracle.

Stacks (Sec. 6): VAC (one vacuum layer between half-spaces, d = inf, 1 GHz, cells lambda/20
and lambda/200); SP (4.34 (1 - 0.02j), 0.8 mm on `pec` at z = 0, air; levels 0.8 mm (d = 0.8
mm) and 0.4 mm; 2.5 GHz; 0.5 mm cells; tables at tau_tab = 1e-6, rho_max = 2.2 mm); MASK
(Sec. 10: FR4 0.8 mm on `pec`, solder mask 3.5 (1 - 0.025j) 20 um, air; level 0.8 mm, d =
20 um; slow tests only, PYMOM_SLOW_TAIL_REFS=1, `make slow-refs`).

Independence: `_vacuum` and `_127a_vacuum` (same cell, common edge) against the D98 reference;
`_field_guard` against a formula without integration by parts; the near-vs-far and
two-level checks compare two different rules; `_two_orders` is an error indicator only
(not independent, AD-127a (iii)). Every accuracy check prints "R6LOG {json}" (run with -s).

WP-08a (the moment form; Sec. 6.2, 6.3):
`_127a_shared_pass` (a, D116 (i)), `_127a_unchanged` (b, D116 (iii), literals printed by the
base commit) and `_127a_ray_moments` (d, D118); a and d are not independent (the same nodes on
both sides). The private rules are called through `near_one` and `far_one` (one-entry
requests).

WP-08d (translation classes; Sec. 6.2 d):
`_127a_translation` (`cell_pair_integral` at exactly translated cells equal, `==`).

WP-08j-1 (the border rule, AD-127b, tests in tests/rung6/test_border_rule.py): `_127a_vacuum`,
`_two_levels`, `_two_orders`, `_mask_two_levels`, `_mask_far` and `_127_symmetry` run under both
values of "pair_rule"; `_127a_orders` and `_mask_two_orders` pin the product rule. The other tests of
AD-127, AD-128 without orders run with the default, the border rule.

WP-08k (one kernel look-up per far cell pair and kind;
Sec. 6.2): `_127a_far_rule`, against a sum written out here with the scalar `value`. GUARD_ORDERS
and FAR_REF name the product rule: the far settings alone no longer choose it.

WP-08n (the far rule on many cell pairs, `_far_block`; Sec. 6): `_127a_far_block` against
`_far_rule`, `_127a_block_independent` against each pair alone; neither is independent (the same
rule and tables): `_127a_far_rule` is.
"""

import functools
import json
import math
import os
import time

import mom_refs as R
import numpy as np
import pytest

from pymom import mom, tables, tl

REL_123 = 1.0e-15
"""AD-123 tolerance."""
REL_124 = 1.0e-12
"""AD-124 tolerance."""
REL_127 = 1.0e-6
"""AD-127 tolerance (vacuum, D98 reference)."""
REL_128 = 1.0e-6
"""AD-128 tolerance (vacuum, D98 reference)."""
REL_GUARD = 1.0e-10
"""AD-128 field-guard tolerance."""
REL_OMEGA = 1.0e-12
"""AD-128 omega v_ij constant: rounding only (WP-06c Sec. 6)."""
REL_TABLES = 1.0e-5
"""AD-128 elements through driver-built tables."""
REL_127A = 1.0e-6
"""AD-127a tolerance; the near-rule comparisons (Decision: D96)."""
REL_PASS = 1.0e-13
"""Shared pass against each integral alone and against the base commit's values: per kind max
|difference| <= REL_PASS max |I| (Decision: D116)."""
TABLE_LITERAL_FACTOR = 10
"""Literals printed before WP-08g (Chebyshev K tables) of integrals, matrices, b, Z_dir and Z
built on tables: per array max |value - ref| <= TABLE_LITERAL_FACTOR tau_tab max |ref|, tau_tab
of the case (Z relative to max |ref Z_dir|); integer counts exact (Decision: D133)."""
REL_FAR_BLOCK = 1.0e-12
"""The far rule on many cell pairs against that of one pair, per pair and kind relative to its
largest integral (Decision: D150)."""
REL_RAY = 1.0e-13
"""Ray moments against the default form: per kind max |difference| <= REL_RAY max |I|
(Decision: D118)."""

MM = 1.0e-3
UM = 1.0e-6
OMEGA1 = 2.0 * math.pi * 1.0e9
OMEGA25 = 2.0 * math.pi * 2.5e9
K1 = R.k0_of(OMEGA1)
LAMBDA1 = 2.0 * math.pi / K1
SIZES = {"l20": LAMBDA1 / 20.0, "l200": LAMBDA1 / 200.0}

SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"
slow = pytest.mark.skipif(not SLOW_REFS, reason="MASK tables at tau_tab = 1e-6 and 32/24/12 "
                          "near rules: run only with PYMOM_SLOW_TAIL_REFS=1 (make slow-refs)")


def log(test, case, **extra):
    rec = {"test": test, "case": case}
    rec.update(extra)
    print("R6LOG " + json.dumps(rec, default=str))


def rel(value, ref):
    return abs(value - ref) / abs(ref)


def layer(eps):
    return tl.Layer(eps, eps, 1.0, 1.0)


VAC = tl.Stack([tl.Layer(1, 1, 1, 1)], [], "halfspace", "halfspace")
Z_SP = 0.8 * MM
Z_SP2 = 0.4 * MM
SP = tl.Stack([layer(4.34 * (1 - 0.02j)), layer(1.0)], [Z_SP], "pec", "halfspace", z_bottom=0.0)
SP_RHO_MAX = 2.2 * MM
Z_MASK = 0.8 * MM
MASK = tl.Stack([layer(4.34 * (1 - 0.02j)), layer(3.5 * (1 - 0.025j)), layer(1.0)],
                [Z_MASK, Z_MASK + 20.0 * UM], "pec", "halfspace", z_bottom=0.0)
MASK_RHO_MAX = 8.5 * MM


def vac_kernels(k=K1):
    return {("g_a_xx", 0.0, 0.0): R.ClosedFormKernel("g_a_xx", k, 1.0),
            ("k_phi", 0.0, 0.0): R.ClosedFormKernel("k_phi", k, 1.0)}


@functools.lru_cache(maxsize=None)
def sp_table(kind, z_m, z_n):
    t0 = time.process_time()
    t = tables.kernel_table(kind, SP, OMEGA25, z_m, z_n, SP_RHO_MAX, tau_tab=1.0e-6)
    log("build", f"SP {kind} ({z_m}|{z_n})", cpu=time.process_time() - t0, nodes=t.nodes)
    return t


@functools.lru_cache(maxsize=None)
def mask_table(kind, z_m, z_n):
    t0 = time.process_time()
    t = tables.kernel_table(kind, MASK, OMEGA25, z_m, z_n, MASK_RHO_MAX, tau_tab=1.0e-6)
    log("build", f"MASK {kind} ({z_m}|{z_n})", cpu=time.process_time() - t0, nodes=t.nodes)
    return t


@functools.lru_cache(maxsize=None)
def vac_table(kind, rho_max):
    t0 = time.process_time()
    t = tables.kernel_table(kind, VAC, OMEGA1, 0.0, 0.0, rho_max, tau_tab=1.0e-6)
    log("build", f"VAC {kind} rho_max {rho_max}", cpu=time.process_time() - t0, nodes=t.nodes)
    return t


# =========================================================================== meshes


def grid_mesh(a, cells, swap=False, z=0.0):
    """A mesh of square cells of side a at integer positions (ix, iy); swap exchanges x and y
    (the y-y version of an x-x case)."""
    out = []
    for ix, iy in cells:
        if swap:
            ix, iy = iy, ix
        out.append((ix * a, iy * a, (ix + 1) * a, (iy + 1) * a, z))
    return mom.Mesh(out)


def roof(mesh, plus, minus):
    for n, (p, q, _) in enumerate(mesh.rooftops):
        if (p, q) == (plus, minus):
            return n
    raise KeyError((plus, minus))


# name: (cells, (S^+, S^-) of i, (S^+, S^-) of j), in cell units, x-directed
PAIRS = {
    "self": ([(0, 0), (1, 0)], (0, 1), (0, 1)),
    "adjacent": ([(0, 0), (1, 0), (2, 0)], (0, 1), (1, 2)),
    "diagonal": ([(0, 0), (1, 0), (1, 1), (2, 1)], (0, 1), (2, 3)),
    "ten": ([(0, 0), (1, 0), (10, 0), (11, 0)], (0, 1), (2, 3)),
    "perpendicular": ([(0, 0), (1, 0), (1, 1)], (0, 1), (1, 2)),
}
A_PAIRS = ("self", "adjacent", "diagonal", "ten")
V_PAIRS = A_PAIRS + ("perpendicular",)


def pair_case(name, size, swap):
    cells, ri, rj = PAIRS[name]
    mesh = grid_mesh(SIZES[size], cells, swap)
    return mesh, roof(mesh, *ri), roof(mesh, *rj)


# ===================================================================== AD-123, 123a, 124


def test_AD_123_values():
    """AD-123 oracle for an x- and a y-directed rooftop on unequal cells: 0 at the outer
    edges, 1/w on the common edge, 1/(2w) at the cell centres, 0 outside S_i, independent of
    the transverse coordinate, flux 1 through the common edge from S^+ into S^-; rel 1e-15 of
    the expected value (of the peak 1/w where the expected value is 0)."""
    for swap in (False, True):
        a1, a2, w = 1.5 * MM, 0.75 * MM, 0.6 * MM
        cells = [(0.0, 0.0, a1, w, 0.0), (a1, 0.0, a1 + a2, w, 0.0)]
        if swap:
            cells = [(c[1], c[0], c[3], c[2], c[4]) for c in cells]
        mesh = mom.Mesh(cells)
        assert mesh.rooftops == ((0, 1, "y" if swap else "x"),)
        comp = 1 if swap else 0

        def t(along, across):
            x, y = (across, along) if swap else (along, across)
            v = mom.rooftop(mesh, 0, x, y)
            assert v[1 - comp] == 0.0
            return v[comp]

        for across in (0.0, 0.17 * w, w / 2, w):
            checks = [(t(0.0, across), 0.0), (t(a1 + a2, across), 0.0),
                      (t(a1, across), 1.0 / w), (t(a1 / 2, across), 0.5 / w),
                      (t(a1 + a2 / 2, across), 0.5 / w)]
            for got, want in checks:
                scale = abs(want) if want != 0.0 else 1.0 / w
                assert abs(got - want) <= REL_123 * scale, (swap, across, got, want)
        for along, across in ((-0.1 * MM, w / 2), (a1 + a2 + 0.1 * MM, w / 2), (a1, w * 1.01),
                              (a1, -0.01 * w)):
            assert t(along, across) == 0.0
        s, wt = np.polynomial.legendre.leggauss(4)
        flux = sum(wk * w / 2 * t(a1, w / 2 * (sk + 1)) for sk, wk in zip(s, wt))
        assert abs(flux - 1.0) <= REL_123, flux
        log("rooftop", "y" if swap else "x", flux=flux)


def test_AD_123a_mesh():
    """AD-123a oracle: a 3 x 2 grid with unequal columns (count, order, S^+, S^-, direction,
    by hand), two levels give no rooftop between them, and non-conforming, overlapping and
    degenerate cells raise. WP-09a-1 Sec. 6.3 item 4: every mesh built here also passes the
    record invariants (`mom_refs.record_invariants`, Sec. 6.2 k)."""
    xs = (0.0, 1.0, 3.0, 4.0)
    ys = (0.0, 1.0, 2.0)
    # cells listed row-major from the top row, so that the index order differs from the order
    # of the rooftops
    order = [(c, r) for r in (1, 0) for c in (2, 0, 1)]
    cells = [(xs[c], ys[r], xs[c + 1], ys[r + 1], 0.0) for c, r in order]
    idx = {cr: n for n, cr in enumerate(order)}
    mesh = mom.Mesh(cells)
    want = (
        # x-directed: (z, y0 of the side, x of the side)
        (idx[(0, 0)], idx[(1, 0)], "x"), (idx[(1, 0)], idx[(2, 0)], "x"),
        (idx[(0, 1)], idx[(1, 1)], "x"), (idx[(1, 1)], idx[(2, 1)], "x"),
        # y-directed: (z, x0 of the side, y of the side)
        (idx[(0, 0)], idx[(0, 1)], "y"), (idx[(1, 0)], idx[(1, 1)], "y"),
        (idx[(2, 0)], idx[(2, 1)], "y"))
    assert mesh.rooftops == want
    assert mesh.n_x == 4
    assert all(isinstance(v, float) for c in mesh.cells for v in c)
    R.record_invariants(mesh)

    two = mom.Mesh(cells + [c[:4] + (-1.0,) for c in cells])
    shift = len(cells)
    want_two = (tuple((p + shift, q + shift, ax) for p, q, ax in want if ax == "x")
                + tuple(r for r in want if r[2] == "x")
                + tuple((p + shift, q + shift, ax) for p, q, ax in want if ax == "y")
                + tuple(r for r in want if r[2] == "y"))
    assert two.rooftops == want_two and two.n_x == 8
    R.record_invariants(two)

    bad = {
        "non-conforming": [(0, 0, 1, 2, 0), (1, 0, 2, 1, 0), (1, 1, 2, 2, 0)],
        "partial": [(0, 0, 1, 1, 0), (1, 0.5, 2, 1.5, 0)],
        "overlap": [(0, 0, 1, 1, 0), (0.5, 0, 1.5, 1, 0)],
        "same": [(0, 0, 1, 1, 0), (0, 0, 1, 1, 0)],
        "degenerate": [(0, 0, 0, 1, 0)],
        "inverted": [(1, 0, 0, 1, 0)],
        "nan": [(0, 0, 1, float("nan"), 0)],
        "short": [(0, 0, 1, 1)],
    }
    for name, cs in bad.items():
        with pytest.raises(ValueError):
            mom.Mesh(cs)
        log("mesh_raises", name)
    # different levels: overlap and partial contact are allowed, no rooftop
    levels = mom.Mesh([(0, 0, 1, 1, 0), (0.5, 0, 1.5, 1, 1.0)])
    assert levels.rooftops == ()
    R.record_invariants(levels)
    # a corner contact is no rooftop and no error
    corner = mom.Mesh([(0, 0, 1, 1, 0), (1, 1, 2, 2, 0)])
    assert corner.rooftops == ()
    R.record_invariants(corner)


def test_AD_124_doublet():
    """AD-124 oracle: |int Pi_i over S_i| <= 1e-12 int |Pi_i|; Pi_i constant on S^+, S^- and
    equal to -1/(j omega) times a central finite difference of T_i; j omega int_{S^+} Pi_i =
    -(flux through the common edge, S^+ into S^-) = -1. A point on the common edge or the
    outer border raises (WP-09a-1 Sec. 6.3 item 1: those points are taken from `mesh.cells`,
    the coordinates on the grid; a1 + a2 lies an ulp beyond the snapped 2.25 mm)."""
    omega = OMEGA1
    a1, a2, w = 1.5 * MM, 0.75 * MM, 0.6 * MM
    for swap in (False, True):
        cells = [(0.0, 0.0, a1, w, 0.0), (a1, 0.0, a1 + a2, w, 0.0)]
        if swap:
            cells = [(c[1], c[0], c[3], c[2], c[4]) for c in cells]
        mesh = mom.Mesh(cells)

        def at(along, across):
            return (across, along) if swap else (along, across)

        comp = 1 if swap else 0
        integral = 0j
        absolute = 0.0
        for lo, hi in ((0.0, a1), (a1, a1 + a2)):
            values = []
            for fa in (0.1, 0.5, 0.9):
                for fc in (0.2, 0.7):
                    along, across = lo + fa * (hi - lo), fc * w
                    pi = mom.charge_doublet(mesh, 0, *at(along, across), omega)
                    values.append(pi)
                    h = 1e-3 * (hi - lo)
                    tp = mom.rooftop(mesh, 0, *at(along + h, across))[comp]
                    tm = mom.rooftop(mesh, 0, *at(along - h, across))[comp]
                    fd = -((tp - tm) / (2 * h)) / (1j * omega)
                    assert abs(pi - fd) <= REL_124 * abs(pi), (swap, along, pi, fd)
            assert all(v == values[0] for v in values)
            area = (hi - lo) * w
            integral += values[0] * area
            absolute += abs(values[0]) * area
            if lo == 0.0:
                plus_charge = 1j * omega * values[0] * area
        assert abs(integral) <= REL_124 * absolute
        assert abs(plus_charge - (-1.0)) <= REL_124
        assert mom.charge_doublet(mesh, 0, *at(a1 + a2 + 0.1 * MM, w / 2), omega) == 0j
        # along and across coordinates of the cells as stored (on the grid)
        lo_a, hi_a, lo_c, hi_c = (1, 3, 0, 2) if swap else (0, 2, 1, 3)
        common, outer_lo = mesh.cells[0][hi_a], mesh.cells[0][lo_a]
        outer_hi = mesh.cells[1][hi_a]
        side_lo, side_hi = mesh.cells[0][lo_c], mesh.cells[0][hi_c]
        for along, across in ((common, w / 2), (outer_lo, w / 2), (outer_hi, w / 2),
                              (a1 / 2, side_lo), (a1 / 2, side_hi)):
            with pytest.raises(ValueError):
                mom.charge_doublet(mesh, 0, *at(along, across), omega)
        log("doublet", "y" if swap else "x", integral=abs(integral), plus_charge=plus_charge)


def test_AD_124_doublet_inputs():
    """Input checks of rooftop and charge_doublet (Sec. 4.3)."""
    mesh = mom.Mesh([(0, 0, 1, 1, 0), (1, 0, 2, 1, 0)])
    for args in ((1, 0.5, 0.5), (-1, 0.5, 0.5), (True, 0.5, 0.5), (0, float("nan"), 0.5),
                 (0, 0.5, 1j)):
        with pytest.raises(ValueError):
            mom.rooftop(mesh, *args)
    for omega in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            mom.charge_doublet(mesh, 0, 0.5, 0.5, omega)
    with pytest.raises(ValueError):
        mom.rooftop("mesh", 0, 0.5, 0.5)


# ========================================================================== vacuum


A_CASES = [(n, s, sw) for n in A_PAIRS for s in SIZES for sw in (False, True)]
V_CASES = [(n, s, sw) for n in V_PAIRS for s in SIZES for sw in (False, True)]


def _ids(cases):
    return [f"{n}-{s}-{'yy' if sw else 'xx'}" for n, s, sw in cases]


@pytest.mark.parametrize("name,size,swap", A_CASES, ids=_ids(A_CASES))
def test_AD_127_vacuum(name, size, swap):
    """a_ij in vacuum with the closed-form kernel object against the D98 reference: self,
    adjacent overlapping, diagonal, ten apart; x-x and y-y; lambda/20 and lambda/200;
    rel 1e-6 (AD-127)."""
    mesh, i, j = pair_case(name, size, swap)
    res = mom.a_element(mesh, i, j, vac_kernels(), VAC, OMEGA1)
    ref = R.ref_a(K1, OMEGA1, mesh, i, j)
    err = rel(res.value, ref)
    log("AD_127_vacuum", f"{name}-{size}-{swap}", err=err, tol=REL_127,
        near=res.near_pairs, far=res.far_pairs)
    assert err <= REL_127


def test_AD_127_perpendicular():
    """An x-y pair sharing a cell: a_ij exactly 0, without any kernel call (a counting kernel
    object)."""
    for size in SIZES:
        for swap in (False, True):
            mesh, i, j = pair_case("perpendicular", size, swap)
            counter = R.Counting(R.ClosedFormKernel("g_a_xx", K1, 1.0))
            kernels = {("g_a_xx", 0.0, 0.0): counter}
            for a, b in ((i, j), (j, i)):
                res = mom.a_element(mesh, a, b, kernels, VAC, OMEGA1)
                assert res.value == 0j and res.near_pairs == 0 and res.far_pairs == 0
            assert counter.calls == 0


def test_AD_127_perpendicular_inputs():
    """An x-y pair: the checks of a_element (kernels a mapping, levels in the stack and not on
    a `pec` plane) run before the 0 is returned, still without any kernel call (Sec. 4.3;
    review cr-WP-06c 1)."""
    mesh, i, j = pair_case("perpendicular", "l200", False)
    counter = R.Counting(R.ClosedFormKernel("g_a_xx", K1, 1.0))
    good = {("g_a_xx", 0.0, 0.0): counter}
    on_pec = tl.Stack([tl.Layer(1, 1, 1, 1)], [], "pec", "halfspace", z_bottom=0.0)
    beyond = tl.Stack([tl.Layer(1, 1, 1, 1)], [], "pec", "halfspace", z_bottom=1.0)
    for kernels, stack in ((None, VAC), ([], VAC), ("kernels", VAC), (good, on_pec),
                           (good, beyond)):
        for a, b in ((i, j), (j, i)):
            with pytest.raises(ValueError):
                mom.a_element(mesh, a, b, kernels, stack, OMEGA1)
    assert mom.a_element(mesh, i, j, good, VAC, OMEGA1).value == 0j
    assert counter.calls == 0


@pytest.mark.parametrize("name,size,swap", V_CASES, ids=_ids(V_CASES))
def test_AD_128_vacuum(name, size, swap):
    """v_ij in vacuum with the closed-form kernel object against the D98 reference (the
    derived form, D41): the five pairs, x-x and y-y, lambda/20 and lambda/200; rel 1e-6
    (AD-128)."""
    mesh, i, j = pair_case(name, size, swap)
    res = mom.v_element(mesh, i, j, vac_kernels(), VAC, OMEGA1)
    ref = R.ref_v(K1, OMEGA1, mesh, i, j)
    err = rel(res.value, ref)
    log("AD_128_vacuum", f"{name}-{size}-{swap}", err=err, tol=REL_128,
        near=res.near_pairs, far=res.far_pairs)
    assert err <= REL_128


def unequal_mesh(a):
    """Cells on a grid xs = 0, a, 1.5 a and ys = 0, 0.5 a, 1.5 a: rooftop A-B in the lower row
    (cells a x 0.5 a and 0.5 a x 0.5 a: lengths along the current differ, width 0.5 a), C-D
    in the upper row (a x a and 0.5 a x a: width a). Returns (mesh, i = A-B, j = C-D)."""
    xs = (0.0, a, 1.5 * a)
    ys = (0.0, 0.5 * a, 1.5 * a)
    cells = [(xs[c], ys[r], xs[c + 1], ys[r + 1], 0.0) for r in (0, 1) for c in (0, 1)]
    mesh = mom.Mesh(cells)
    return mesh, roof(mesh, 0, 1), roof(mesh, 2, 3)


def test_AD_127_unequal():
    """a_ij in vacuum on unequal cells (different lengths along and widths across the current,
    D40, AD-123a) against the D98 reference (`ref_a`, written from the rooftop definition);
    lambda/20; rel 1e-6 (AD-127; review finding 4)."""
    mesh, i, j = unequal_mesh(SIZES["l20"])
    for a, b in ((i, i), (i, j)):
        res = mom.a_element(mesh, a, b, vac_kernels(), VAC, OMEGA1)
        ref = R.ref_a(K1, OMEGA1, mesh, a, b)
        err = rel(res.value, ref)
        log("AD_127_unequal", f"{a}-{b}", err=err, tol=REL_127)
        assert err <= REL_127


def test_AD_128_unequal():
    """v_ij in vacuum on the unequal cells of `test_AD_127_unequal` (four different areas)
    against the D98 reference (`ref_v`, D41); lambda/20; rel 1e-6 (AD-128; review finding
    4)."""
    mesh, i, j = unequal_mesh(SIZES["l20"])
    res = mom.v_element(mesh, i, j, vac_kernels(), VAC, OMEGA1)
    ref = R.ref_v(K1, OMEGA1, mesh, i, j)
    err = rel(res.value, ref)
    log("AD_128_unequal", f"{i}-{j}", err=err, tol=REL_128)
    assert err <= REL_128


GUARD_PAIRS = {
    "diagonal2": ([(0, 0), (1, 0), (2, 2), (3, 2)], (0, 1), (2, 3)),
    "ten": PAIRS["ten"],
}
GUARD_ORDERS = {"pair_rule": "product", "n_f": 20, "n_f_close": 20}
"""Far orders of the guard (writer's choice): the guard tests the formula, not the default
quadrature."""
GUARD_N = 16
"""Order of the tensor Gauss-Legendre rule of the field guard (writer's choice; against
n = 24 in the session note)."""
GUARD_CASES = [(n, s) for n in GUARD_PAIRS for s in SIZES]


@pytest.mark.parametrize("name,size", GUARD_CASES, ids=[f"{n}-{s}" for n, s in GUARD_CASES])
def test_AD_128_field_guard(name, size):
    """Disjoint pairs: a_ij + v_ij against -int T_i . E(T_j) dS, E = -j omega A - grad V with
    the closed-form gradient, no integration by parts, tensor Gauss-Legendre of order GUARD_N
    (AD-128, q59 F1); rel 1e-10."""
    cells, ri, rj = GUARD_PAIRS[name]
    mesh = grid_mesh(SIZES[size], cells)
    i, j = roof(mesh, *ri), roof(mesh, *rj)
    kern = vac_kernels()
    a = mom.a_element(mesh, i, j, kern, VAC, OMEGA1, orders=GUARD_ORDERS)
    v = mom.v_element(mesh, i, j, kern, VAC, OMEGA1, orders=GUARD_ORDERS)
    assert a.near_pairs == 0 and v.near_pairs == 0
    assert a.settings == GUARD_ORDERS
    guard = R.field_guard(K1, OMEGA1, mesh, i, j, GUARD_N)
    err = rel(a.value + v.value, guard)
    log("AD_128_field_guard", f"{name}-{size}", err=err, tol=REL_GUARD,
        guard_conv=rel(guard, R.field_guard(K1, OMEGA1, mesh, i, j, 24)))
    assert err <= REL_GUARD


def test_AD_128_omega():
    """omega v_ij constant from 1 GHz down to 1 MHz (five frequencies) for the static kernel
    object (k = 0); rel 1e-12 (rounding only)."""
    freqs = (1.0e9, 1.0e8, 1.0e7, 3.0e6, 1.0e6)
    worst = 0.0
    for name in V_PAIRS:
        mesh, i, j = pair_case(name, "l200", False)
        kern = vac_kernels(0.0)
        values = [2 * math.pi * f * mom.v_element(mesh, i, j, kern, VAC, 2 * math.pi * f).value
                  for f in freqs]
        for val in values[1:]:
            worst = max(worst, rel(val, values[0]))
            assert rel(val, values[0]) <= REL_OMEGA, (name, val, values[0])
    log("AD_128_omega", "all", worst=worst, tol=REL_OMEGA)


TABLE_CASES = [(kind, n, s) for s in SIZES for kind, names in (("a", A_PAIRS), ("v", V_PAIRS))
               for n in names]


@pytest.mark.parametrize("kind,name,size", TABLE_CASES,
                         ids=[f"{k}-{n}-{s}" for k, n, s in TABLE_CASES])
def test_AD_128_tables(kind, name, size):
    """The pairs of `_vacuum` (x-x), kernels from `tables.kernel_table` on VAC (tau_tab =
    1e-6, rho_max 13 cells), against the D98 reference; rel 1e-5 (AD-128)."""
    a = SIZES[size]
    rho_max = 13.0 * a
    kern = {("g_a_xx", 0.0, 0.0): vac_table("g_a_xx", rho_max),
            ("k_phi", 0.0, 0.0): vac_table("k_phi", rho_max)}
    mesh, i, j = pair_case(name, size, False)
    if kind == "a":
        val = mom.a_element(mesh, i, j, kern, VAC, OMEGA1).value
        ref = R.ref_a(K1, OMEGA1, mesh, i, j)
    else:
        val = mom.v_element(mesh, i, j, kern, VAC, OMEGA1).value
        ref = R.ref_v(K1, OMEGA1, mesh, i, j)
    err = rel(val, ref)
    log("AD_128_tables", f"{kind}-{name}-{size}", err=err, tol=REL_TABLES)
    assert err <= REL_TABLES


# ==================================================================== AD-127a vacuum


WEIGHT_SET = (("1", "1"), ("+x", "+x"), ("+x", "-x"), ("-x", "-x"), ("+y", "-y"))
"""Constant, linear-linear and linear-reversed weights (Sec. 10), and a pair across."""
V127A = {
    "same": ((0, 0), (0, 0), "ref"),
    "edge": ((0, 0), (1, 0), "ref"),
    "corner": ((0, 0), (1, 1), "far"),
    "gap": ((0, 0), (2, 0), "far"),
    "same-1x2": ((0, 0), (0, 0), "ref"),
    "edge-1x2": ((0, 0), (1, 0), "ref"),
}
"""Cell pairs in units of the cell (a x a; a x 2a for the "-1x2" cases, review finding 5)."""
V127A_CASES = [(n, s) for n in V127A for s in SIZES]
FAR_REF = {"pair_rule": "product", "n_f": 40, "n_f_close": 40}
"""The far rule at n_f = 40 (AD-127a (i))."""
PRODUCT = {"pair_rule": "product"}
"""The product rule with its default orders (WP-08j-1 Sec. 6.1)."""
both_rules = pytest.mark.parametrize("pair_rule", mom.PAIR_RULES)
"""Runs a test under the border rule and the product rule (WP-08j-1 Sec. 6.1)."""


def _cellof(ij, a, z=0.0, b=None):
    b = a if b is None else b
    return (ij[0] * a, ij[1] * b, (ij[0] + 1) * a, (ij[1] + 1) * b, z)


def near_one(kernel, p, t_p, q, t_q, d, n_o, n_u, n_r):
    """The near rule for one integral (WP-08a Sec. 6.3): a one-entry request with
    `kernel.kind`, form "per_weight". Returns (value, pieces)."""
    values, pieces = mom._near_rule(((kernel.kind, kernel, ((t_p, t_q),)),), p, q, d, n_o, n_u,
                                    n_r, "per_weight")
    return values[kernel.kind, t_p, t_q], pieces


def far_one(kernel, p, t_p, q, t_q, n_f):
    """The far rule for one integral (WP-08a Sec. 6.3): a one-entry request with
    `kernel.kind`. Returns the value."""
    values = mom._far_rule(((kernel.kind, kernel, ((t_p, t_q),)),), p, q, n_f)
    return values[kernel.kind, t_p, t_q]


@both_rules
@pytest.mark.parametrize("name,size", V127A_CASES, ids=[f"{n}-{s}" for n, s in V127A_CASES])
def test_AD_127a_vacuum(name, size, pair_rule):
    """AD-127a (i): same cell and common edge against the D98 reference (square cells and 1:2
    cells); corner and one-cell gap against the far rule at n_f = 40; constant and linear
    weights; rel 1e-6. Under both rules; for the one-cell gap (closer than one diameter) the value
    judged is that of the border rule, or of the near rule for the product rule."""
    a = SIZES[size]
    pij, qij, how = V127A[name]
    b = 2.0 * a if name.endswith("-1x2") else a
    p, q = _cellof(pij, a, b=b), _cellof(qij, a, b=b)
    ker = R.ClosedFormKernel("k_phi", K1, 1.0)
    for tp, tq in WEIGHT_SET:
        res = mom.cell_pair_integral(ker, VAC, p, tp, q, tq, orders={"pair_rule": pair_rule})
        if how == "ref":
            assert res.rule == "near"
            ref = R.ref_cell_pair(K1, p, tp, q, tq)
            val = res.value
        elif name == "corner":
            assert res.rule == "near"
            val = res.value
            ref = far_one(ker, p, tp, q, tq, 40)
        else:
            assert res.rule == "far"
            far = mom.cell_pair_integral(ker, VAC, p, tp, q, tq, orders=FAR_REF)
            assert far.orders == {"n_f": 40}
            ref = far.value
            val = res.value
            if pair_rule == "product":
                val, _ = near_one(ker, p, tp, q, tq, math.inf, mom.N_O, mom.N_U, mom.N_R)
        err = rel(val, ref)
        log("AD_127a_vacuum", f"{name}-{size}-{tp}{tq}-{pair_rule}", err=err, tol=REL_127A)
        assert err <= REL_127A


# ======================================================================== AD-127a SP

SP_WEIGHTS = (("k_phi", "1", "1"), ("g_a_xx", "1", "1"), ("g_a_xx", "+x", "+x"),
              ("g_a_xx", "+x", "-x"), ("g_a_xx", "-x", "+x"), ("g_a_xx", "-x", "-x"),
              ("g_a_xx", "+y", "-y"))
SP_IDS = [f"{k}-{a}{b}" for k, a, b in SP_WEIGHTS]
HALF = 0.5 * MM


@pytest.mark.parametrize("kind,tp,tq", SP_WEIGHTS, ids=SP_IDS)
def test_AD_127a_near_vs_far(kind, tp, tq):
    """AD-127a (ii), SP: one cell between (gap of one cell in x): the near rule (private
    helper, the classification bypassed, orders of a near pair at cell/d < 1) against
    `cell_pair_integral` (far, n_f = 40 via orders); rel 1e-6 (D96)."""
    p = (0.0, 0.0, HALF, HALF, Z_SP)
    q = (2 * HALF, 0.0, 3 * HALF, HALF, Z_SP)
    ker = sp_table(kind, Z_SP, Z_SP)
    far = mom.cell_pair_integral(ker, SP, p, tp, q, tq, orders=FAR_REF)
    assert far.rule == "far" and far.orders == {"n_f": 40}
    near, pieces = near_one(ker, p, tp, q, tq, Z_SP, mom.N_O, mom.N_U, mom.N_R)
    err = rel(near, far.value)
    log("AD_127a_near_vs_far", f"{kind}-{tp}{tq}", err=err, tol=REL_127A, pieces=pieces)
    assert err <= REL_127A


@both_rules
@pytest.mark.parametrize("kind,tp,tq", SP_WEIGHTS, ids=SP_IDS)
def test_AD_127a_two_levels(kind, tp, tq, pair_rule):
    """AD-127a (ii), SP: coincident 0.5 mm cells at 0.8 and 0.4 mm (near by step 4): border rule
    and near rule against the far rule at n_f = 48 (bounded two-level kernel); rel 1e-6 (D96)."""
    p = (0.0, 0.0, HALF, HALF, Z_SP)
    q = (0.0, 0.0, HALF, HALF, Z_SP2)
    ker = sp_table(kind, Z_SP, Z_SP2)
    res = mom.cell_pair_integral(ker, SP, p, tp, q, tq, orders={"pair_rule": pair_rule})
    assert res.rule == "near"
    far = far_one(ker, p, tp, q, tq, 48)
    err = rel(res.value, far)
    log("AD_127a_two_levels", f"{kind}-{tp}{tq}-{pair_rule}", err=err, tol=REL_127A,
        pieces=res.pieces,
        cell_d=res.cell_d)
    assert err <= REL_127A


@both_rules
@pytest.mark.parametrize("kind,tp,tq", SP_WEIGHTS, ids=SP_IDS)
def test_AD_127a_two_orders(kind, tp, tq, pair_rule):
    """AD-127a (iii), SP: I(p, q) against I(q, p) (weights moved with their cells) for equal
    and unequal (1:2) neighbours, under both rules; rel 1e-6 (D96). Not independent: an error
    indicator."""
    p = (0.0, 0.0, HALF, HALF, Z_SP)
    ker = sp_table(kind, Z_SP, Z_SP)
    for label, q in (("equal", (HALF, 0.0, 2 * HALF, HALF, Z_SP)),
                     ("unequal", (HALF, 0.0, 3 * HALF, HALF, Z_SP))):
        one = mom.cell_pair_integral(ker, SP, p, tp, q, tq, orders={"pair_rule": pair_rule})
        two = mom.cell_pair_integral(ker, SP, q, tq, p, tp, orders={"pair_rule": pair_rule})
        assert one.rule == two.rule == "near"
        err = rel(one.value, two.value)
        log("AD_127a_two_orders", f"{label}-{kind}-{tp}{tq}-{pair_rule}", err=err, tol=REL_127A)
        assert err <= REL_127A


def sp_symmetry_mesh():
    """Level 0.8 mm: x-cells 0.5, 0.5, 1.0 mm long (unequal), one cell above the second; level
    0.4 mm: two 0.5 mm cells. Every pair of cells within rho_max = 2.2 mm."""
    h = HALF
    return mom.Mesh([
        (0.0, 0.0, h, h, Z_SP), (h, 0.0, 2 * h, h, Z_SP), (2 * h, 0.0, 4 * h, h, Z_SP),
        (h, h, 2 * h, 2 * h, Z_SP),
        (0.0, 0.0, h, h, Z_SP2), (h, 0.0, 2 * h, h, Z_SP2)])


@both_rules
def test_AD_127_symmetry(pair_rule):
    """a_element(i, j) == a_element(j, i) and the same for v, exactly, on mixed pairs (equal
    and unequal cells, two levels, SP) (Sec. 5.6 step 8, canonical order), under both rules: with
    the border rule both orders of the sum give the same number on this mesh, so only the
    product rule sees a missing canonical order."""
    mesh = sp_symmetry_mesh()
    kern = {(k, za, zb): sp_table(k, za, zb) for k in tables.KINDS
            for za, zb in ((Z_SP, Z_SP), (Z_SP, Z_SP2))}
    n = len(mesh.rooftops)
    assert n == 4 and mesh.n_x == 3
    checked = 0
    for i in range(n):
        for j in range(i + 1, n):
            for fn in (mom.a_element, mom.v_element):
                one = fn(mesh, i, j, kern, SP, OMEGA25, orders={"pair_rule": pair_rule}).value
                two = fn(mesh, j, i, kern, SP, OMEGA25, orders={"pair_rule": pair_rule}).value
                assert one == two, (fn.__name__, i, j, one, two)
                checked += 1
    log("AD_127_symmetry", f"SP-{pair_rule}", pairs=checked)


# ==================================================== AD-127a moment form (WP-08a)


ORDERS_PASS = {"n_o": 4, "n_u": 4, "n_r": 4, "n_f_close": 3, "n_f": 2}
"""Orders of the moment-form tests (WP-08a Sec. 6.2 a, b, d): cheap routing, not accuracy;
every case asserts the rule (and the far orders) it is built for."""
PASS_KINDS = ("g_a_xx", "k_phi")
PASS_PAIRS = tuple(sorted((tp, tq) for tp in mom.WEIGHTS for tq in mom.WEIGHTS))
"""All 25 weight pairs of WEIGHTS x WEIGHTS in sorted() order (WP-08a "Request")."""
PASS_CASES = {
    "same": ((0.0, 0.0, HALF, HALF, Z_SP), (0.0, 0.0, HALF, HALF, Z_SP), "near", None),
    "edge": ((0.0, 0.0, HALF, HALF, Z_SP), (HALF, 0.0, 2 * HALF, HALF, Z_SP), "near", None),
    "edge-1x2": ((0.0, 0.0, HALF, HALF, Z_SP), (HALF, 0.0, 3 * HALF, HALF, Z_SP), "near",
                 None),
    "corner": ((0.0, 0.0, HALF, HALF, Z_SP), (HALF, HALF, 2 * HALF, 2 * HALF, Z_SP), "near",
               None),
    "levels": ((0.0, 0.0, HALF, HALF, Z_SP), (0.0, 0.0, HALF, HALF, Z_SP2), "near", None),
    "gap": ((0.0, 0.0, HALF, HALF, Z_SP), (2 * HALF, 0.0, 3 * HALF, HALF, Z_SP), "far",
            {"n_f": 3}),
    "distant": ((0.0, 0.0, HALF / 2, HALF / 2, Z_SP),
                (2 * HALF, 0.0, 5 * HALF / 2, HALF / 2, Z_SP), "far", {"n_f": 2}),
}
"""Test a (WP-08a Sec. 6.2 a): name -> (p, q, rule, far orders); p observes. "gap": one cell
between (n_f_close); "distant": gap 0.75 mm >= 2 diameters 0.71 mm (n_f)."""
UNCHANGED_CASES = {
    "edge-1x2-L": ((0.0, 0.0, HALF, HALF, Z_SP2), (HALF, 0.0, 3 * HALF, HALF, Z_SP2)),
    "corner-L": ((0.0, 0.0, HALF, HALF, Z_SP2), (HALF, HALF, 2 * HALF, 2 * HALF, Z_SP2)),
}
"""Test b (WP-08a Sec. 6.2 b): two near pairs on the level Z_SP2 (d = 0.4 mm, first cut at
0.8 mm, below the largest lateral distance 1.58 / 1.41 mm: two radial pieces per ray)."""


def full_request(p, q):
    """Both kinds with their SP tables for (z_p | z_q), each with all 25 weight pairs, the
    kinds and the pairs in sorted() order (WP-08a "Request")."""
    return tuple((kind, sp_table(kind, p[4], q[4]), PASS_PAIRS) for kind in PASS_KINDS)


def kind_deviation(values, refs, kind):
    """Per kind: (max |value - ref| / max |ref|, max |value - ref|) over the 25 weight pairs."""
    diff = max(abs(values[kind, tp, tq] - refs[kind, tp, tq]) for tp, tq in PASS_PAIRS)
    scale = max(abs(refs[kind, tp, tq]) for tp, tq in PASS_PAIRS)
    return diff / scale, diff


def test_AD_127a_shared_pass():
    """AD-127a oracle (iv), D116 (i) (WP-08a Sec. 6.2 a): on SP, for a same-cell, common-edge
    (equal and 1:2), corner, two-level, one-cell-gap and a distant pair, one `_pair` pass with
    both kinds and all 25 weight pairs gives per kind values within REL_PASS of the largest
    |I| of `cell_pair_integral` for each integral alone; rule, orders, cell_d, pieces and
    reports equal. Not independent: `cell_pair_integral` runs the same pass with a one-entry
    request (it shows that each kind and weight pair reaches its own sum)."""
    given = mom._check_orders(ORDERS_PASS)
    for case, (p, q, rule, far_orders) in PASS_CASES.items():
        request = full_request(p, q)
        first = mom.cell_pair_integral(request[0][1], SP, p, "1", q, "1", orders=ORDERS_PASS)
        assert first.rule == rule, (case, first.rule)
        if rule == "far":
            assert first.orders == far_orders, (case, first.orders)
        shared = mom._pair(request, SP, p, q, given)
        assert sorted(shared) == sorted((kind, tp, tq) for kind in PASS_KINDS
                                        for tp, tq in PASS_PAIRS)
        single = {}
        for kind, table, _ in request:
            for tp, tq in PASS_PAIRS:
                one = mom.cell_pair_integral(table, SP, p, tp, q, tq, orders=ORDERS_PASS)
                res = shared[kind, tp, tq]
                assert (res.rule, res.orders, res.cell_d, res.pieces, res.reported) == (
                    one.rule, one.orders, one.cell_d, one.pieces, one.reported), (case, kind)
                single[kind, tp, tq] = one.value
        values = {key: res.value for key, res in shared.items()}
        devs = {kind: kind_deviation(values, single, kind) for kind in PASS_KINDS}
        log("AD_127a_shared_pass", case, rel={k: v[0] for k, v in devs.items()},
            abs={k: v[1] for k, v in devs.items()}, tol=REL_PASS, rule=rule,
            pieces=first.pieces)
        for kind in PASS_KINDS:
            assert devs[kind][0] <= REL_PASS, (case, kind, devs[kind])


# Reference values printed (repr of real and imaginary part) by
# cell_pair_integral(sp_table(kind, Z_SP2, Z_SP2), SP, p, t_p, q, t_q, orders=ORDERS_PASS) at the
# WP-08a base commit 6f5ca16fa23b814cbb4476d5f91dce3193564b27 before any change to pymom/
# (pieces = 2 in both cases; script not published). They are values of the SP
# tables as well as of the near rule: a package that changes the kernel tables reprints them
# from its own base commit (D116 (iii)).
REF_UNCHANGED = {
    ('edge-1x2-L', 'g_a_xx', '1', '1'): complex(7.012128531133137e-12, -3.530894311555513e-16),
    ('edge-1x2-L', 'g_a_xx', '1', '+x'): complex(1.832737402997804e-12, -1.513358183308816e-16),
    ('edge-1x2-L', 'g_a_xx', '1', '-x'): complex(5.179391128135333e-12, -2.0175361282466967e-16),
    ('edge-1x2-L', 'g_a_xx', '1', '+y'): complex(3.5060642655665683e-12, -1.7654471557777565e-16),
    ('edge-1x2-L', 'g_a_xx', '1', '-y'): complex(3.5060642655665687e-12, -1.7654471557777563e-16),
    ('edge-1x2-L', 'g_a_xx', '+x', '1'): complex(4.659840470088331e-12, -1.922216543680413e-16),
    ('edge-1x2-L', 'g_a_xx', '+x', '+x'): complex(1.16848655284589e-12, -8.151987065063827e-17),
    ('edge-1x2-L', 'g_a_xx', '+x', '-x'): complex(3.4913539172424396e-12, -1.1070178371740306e-16),
    ('edge-1x2-L', 'g_a_xx', '+x', '+y'): complex(2.3299202350441645e-12, -9.611082718402066e-17),
    ('edge-1x2-L', 'g_a_xx', '+x', '-y'): complex(2.3299202350441645e-12, -9.611082718402069e-17),
    ('edge-1x2-L', 'g_a_xx', '-x', '1'): complex(2.352288061044807e-12, -1.608677767875099e-16),
    ('edge-1x2-L', 'g_a_xx', '-x', '+x'): complex(6.642508501519141e-13, -6.981594768024334e-17),
    ('edge-1x2-L', 'g_a_xx', '-x', '-x'): complex(1.6880372108928928e-12, -9.105182910726657e-17),
    ('edge-1x2-L', 'g_a_xx', '-x', '+y'): complex(1.1761440305224027e-12, -8.043388839375495e-17),
    ('edge-1x2-L', 'g_a_xx', '-x', '-y'): complex(1.1761440305224031e-12, -8.043388839375496e-17),
    ('edge-1x2-L', 'g_a_xx', '+y', '1'): complex(3.5060642655665683e-12, -1.765447155777756e-16),
    ('edge-1x2-L', 'g_a_xx', '+y', '+x'): complex(9.16368701498902e-13, -7.566790916544081e-17),
    ('edge-1x2-L', 'g_a_xx', '+y', '-x'): complex(2.5896955640676656e-12, -1.0087680641233481e-16),
    ('edge-1x2-L', 'g_a_xx', '+y', '+y'): complex(1.9063857086320427e-12, -8.962980918145648e-17),
    ('edge-1x2-L', 'g_a_xx', '+y', '-y'): complex(1.5996785569345248e-12, -8.691490639631916e-17),
    ('edge-1x2-L', 'g_a_xx', '-y', '1'): complex(3.5060642655665683e-12, -1.765447155777756e-16),
    ('edge-1x2-L', 'g_a_xx', '-y', '+x'): complex(9.163687014989023e-13, -7.56679091654408e-17),
    ('edge-1x2-L', 'g_a_xx', '-y', '-x'): complex(2.589695564067666e-12, -1.0087680641233481e-16),
    ('edge-1x2-L', 'g_a_xx', '-y', '+y'): complex(1.5996785569345248e-12, -8.691490639631915e-17),
    ('edge-1x2-L', 'g_a_xx', '-y', '-y'): complex(1.906385708632043e-12, -8.962980918145646e-17),
    ('edge-1x2-L', 'k_phi', '1', '1'): complex(1.8422007001973775e-12, 3.5126051059557656e-14),
    ('edge-1x2-L', 'k_phi', '1', '+x'): complex(5.027644628511678e-13, 9.513408412957104e-15),
    ('edge-1x2-L', 'k_phi', '1', '-x'): complex(1.3394362373462099e-12, 2.5612642646600555e-14),
    ('edge-1x2-L', 'k_phi', '1', '+y'): complex(9.211003500986887e-13, 1.7563025529778828e-14),
    ('edge-1x2-L', 'k_phi', '1', '-y'): complex(9.211003500986887e-13, 1.7563025529778822e-14),
    ('edge-1x2-L', 'k_phi', '+x', '1'): complex(1.2065143197426631e-12, 2.308176624833106e-14),
    ('edge-1x2-L', 'k_phi', '+x', '+x'): complex(3.1796233323607824e-13, 6.007298436456224e-15),
    ('edge-1x2-L', 'k_phi', '+x', '-x'): complex(8.885519865065842e-13, 1.707446781187484e-14),
    ('edge-1x2-L', 'k_phi', '+x', '+y'): complex(6.032571598713313e-13, 1.154088312416553e-14),
    ('edge-1x2-L', 'k_phi', '+x', '-y'): complex(6.032571598713313e-13, 1.1540883124165529e-14),
    ('edge-1x2-L', 'k_phi', '-x', '1'): complex(6.356863804547146e-13, 1.2044284811226594e-14),
    ('edge-1x2-L', 'k_phi', '-x', '+x'): complex(1.8480212961508943e-13, 3.5061099765008778e-15),
    ('edge-1x2-L', 'k_phi', '-x', '-x'): complex(4.508842508396252e-13, 8.538174834725717e-15),
    ('edge-1x2-L', 'k_phi', '-x', '+y'): complex(3.178431902273573e-13, 6.022142405613299e-15),
    ('edge-1x2-L', 'k_phi', '-x', '-y'): complex(3.1784319022735737e-13, 6.022142405613298e-15),
    ('edge-1x2-L', 'k_phi', '+y', '1'): complex(9.21100350098689e-13, 1.756302552977883e-14),
    ('edge-1x2-L', 'k_phi', '+y', '+x'): complex(2.513822314255839e-13, 4.756704206478552e-15),
    ('edge-1x2-L', 'k_phi', '+y', '-x'): complex(6.697181186731047e-13, 1.2806321323300276e-14),
    ('edge-1x2-L', 'k_phi', '+y', '+y'): complex(4.973144279765269e-13, 9.502759696009677e-15),
    ('edge-1x2-L', 'k_phi', '+y', '-y'): complex(4.237859221221618e-13, 8.060265833769151e-15),
    ('edge-1x2-L', 'k_phi', '-y', '1'): complex(9.211003500986887e-13, 1.756302552977883e-14),
    ('edge-1x2-L', 'k_phi', '-y', '+x'): complex(2.513822314255839e-13, 4.756704206478551e-15),
    ('edge-1x2-L', 'k_phi', '-y', '-x'): complex(6.697181186731048e-13, 1.2806321323300276e-14),
    ('edge-1x2-L', 'k_phi', '-y', '+y'): complex(4.237859221221617e-13, 8.060265833769151e-15),
    ('edge-1x2-L', 'k_phi', '-y', '-y'): complex(4.973144279765268e-13, 9.502759696009676e-15),
    ('corner-L', 'g_a_xx', '1', '1'): complex(2.8633951687811973e-12, -1.7644284579664461e-16),
    ('corner-L', 'g_a_xx', '1', '+x'): complex(1.1432010428726914e-12, -8.335871346516486e-17),
    ('corner-L', 'g_a_xx', '1', '-x'): complex(1.720194125908504e-12, -9.308413233147977e-17),
    ('corner-L', 'g_a_xx', '1', '+y'): complex(1.1432010428726916e-12, -8.335871346516482e-17),
    ('corner-L', 'g_a_xx', '1', '-y'): complex(1.7201941259085041e-12, -9.308413233147978e-17),
    ('corner-L', 'g_a_xx', '+x', '1'): complex(1.7756425230673817e-12, -9.427470545512884e-17),
    ('corner-L', 'g_a_xx', '+x', '+x'): complex(7.057211577670161e-13, -4.458674549544483e-17),
    ('corner-L', 'g_a_xx', '+x', '-x'): complex(1.069921365300365e-12, -4.968795995968401e-17),
    ('corner-L', 'g_a_xx', '+x', '+y'): complex(6.882655861416341e-13, -4.415986334319724e-17),
    ('corner-L', 'g_a_xx', '+x', '-y'): complex(1.087376936925747e-12, -5.01148421119316e-17),
    ('corner-L', 'g_a_xx', '-x', '1'): complex(1.087752645713815e-12, -8.216814034151574e-17),
    ('corner-L', 'g_a_xx', '-x', '+x'): complex(4.374798851056755e-13, -3.877196796972e-17),
    ('corner-L', 'g_a_xx', '-x', '-x'): complex(6.502727606081389e-13, -4.3396172371795736e-17),
    ('corner-L', 'g_a_xx', '-x', '+y'): complex(4.549354567310575e-13, -3.919885012196759e-17),
    ('corner-L', 'g_a_xx', '-x', '-y'): complex(6.328171889827567e-13, -4.2969290219548165e-17),
    ('corner-L', 'g_a_xx', '+y', '1'): complex(1.7756425230673821e-12, -9.427470545512884e-17),
    ('corner-L', 'g_a_xx', '+y', '+x'): complex(6.882655861416341e-13, -4.4159863343197243e-17),
    ('corner-L', 'g_a_xx', '+y', '-x'): complex(1.087376936925747e-12, -5.011484211193159e-17),
    ('corner-L', 'g_a_xx', '+y', '+y'): complex(7.057211577670161e-13, -4.458674549544483e-17),
    ('corner-L', 'g_a_xx', '+y', '-y'): complex(1.069921365300365e-12, -4.9687959959684016e-17),
    ('corner-L', 'g_a_xx', '-y', '1'): complex(1.087752645713815e-12, -8.216814034151575e-17),
    ('corner-L', 'g_a_xx', '-y', '+x'): complex(4.549354567310575e-13, -3.919885012196759e-17),
    ('corner-L', 'g_a_xx', '-y', '-x'): complex(6.328171889827567e-13, -4.296929021954816e-17),
    ('corner-L', 'g_a_xx', '-y', '+y'): complex(4.374798851056756e-13, -3.877196796972e-17),
    ('corner-L', 'g_a_xx', '-y', '-y'): complex(6.50272760608139e-13, -4.339617237179574e-17),
    ('corner-L', 'k_phi', '1', '1'): complex(7.772518657421935e-13, 1.4649361776220978e-14),
    ('corner-L', 'k_phi', '1', '+x'): complex(3.15719921040028e-13, 5.928920610594059e-15),
    ('corner-L', 'k_phi', '1', '-x'): complex(4.615319447021653e-13, 8.72044116562692e-15),
    ('corner-L', 'k_phi', '1', '+y'): complex(3.1571992104002796e-13, 5.928920610594059e-15),
    ('corner-L', 'k_phi', '1', '-y'): complex(4.615319447021653e-13, 8.720441165626917e-15),
    ('corner-L', 'k_phi', '+x', '1'): complex(4.759512186257466e-13, 8.992887956229013e-15),
    ('corner-L', 'k_phi', '+x', '+x'): complex(1.9291452354093513e-13, 3.6255004318987055e-15),
    ('corner-L', 'k_phi', '+x', '-x'): complex(2.8303669508481135e-13, 5.367387524330309e-15),
    ('corner-L', 'k_phi', '+x', '+y'): complex(1.8825715751975319e-13, 3.5384828693653327e-15),
    ('corner-L', 'k_phi', '+x', '-y'): complex(2.876940611059932e-13, 5.454405086863682e-15),
    ('corner-L', 'k_phi', '-x', '1'): complex(3.0130064711644693e-13, 5.656473819991962e-15),
    ('corner-L', 'k_phi', '-x', '+x'): complex(1.2280539749909286e-13, 2.303420178695353e-15),
    ('corner-L', 'k_phi', '-x', '-x'): complex(1.78495249617354e-13, 3.3530536412966125e-15),
    ('corner-L', 'k_phi', '-x', '+y'): complex(1.2746276352027475e-13, 2.3904377412287257e-15),
    ('corner-L', 'k_phi', '-x', '-y'): complex(1.7383788359617198e-13, 3.2660360787632373e-15),
    ('corner-L', 'k_phi', '+y', '1'): complex(4.759512186257466e-13, 8.992887956229013e-15),
    ('corner-L', 'k_phi', '+y', '+x'): complex(1.8825715751975324e-13, 3.5384828693653327e-15),
    ('corner-L', 'k_phi', '+y', '-x'): complex(2.876940611059932e-13, 5.454405086863681e-15),
    ('corner-L', 'k_phi', '+y', '+y'): complex(1.9291452354093508e-13, 3.625500431898706e-15),
    ('corner-L', 'k_phi', '+y', '-y'): complex(2.8303669508481125e-13, 5.367387524330309e-15),
    ('corner-L', 'k_phi', '-y', '1'): complex(3.013006471164469e-13, 5.656473819991962e-15),
    ('corner-L', 'k_phi', '-y', '+x'): complex(1.274627635202748e-13, 2.3904377412287257e-15),
    ('corner-L', 'k_phi', '-y', '-x'): complex(1.7383788359617208e-13, 3.2660360787632385e-15),
    ('corner-L', 'k_phi', '-y', '+y'): complex(1.228053974990928e-13, 2.3034201786953525e-15),
    ('corner-L', 'k_phi', '-y', '-y'): complex(1.7849524961735397e-13, 3.3530536412966113e-15),
}


def test_AD_127a_unchanged():
    """AD-127a oracle (iv), D116 (iii) (WP-08a Sec. 6.2 b): on two near pairs on the level
    Z_SP2 with two radial pieces per ray, one `_pair` pass per case with both kinds and all 25
    weight pairs agrees with the values printed by the base commit. Since WP-08g (Chebyshev K
    tables, D133 (ii)) per case and kind max |value - ref| <= TABLE_LITERAL_FACTOR tau_tab
    max |ref|, tau_tab of the case's SP tables; the deviation is logged as a fraction of the
    bound."""
    given = mom._check_orders(ORDERS_PASS)
    for case, (p, q) in UNCHANGED_CASES.items():
        request = full_request(p, q)
        shared = mom._pair(request, SP, p, q, given)
        assert all(res.rule == "near" and res.pieces > 1 for res in shared.values()), case
        values = {key: res.value for key, res in shared.items()}
        refs = {(kind, tp, tq): REF_UNCHANGED[case, kind, tp, tq]
                for kind in PASS_KINDS for tp, tq in PASS_PAIRS}
        devs = {kind: kind_deviation(values, refs, kind) for kind in PASS_KINDS}
        tol = {kind: TABLE_LITERAL_FACTOR * table.tau_tab for kind, table, _ in request}
        log("AD_127a_unchanged", case, rel={k: v[0] for k, v in devs.items()},
            abs={k: v[1] for k, v in devs.items()}, tol=tol,
            of_bound={k: v[0] / tol[k] for k, v in devs.items()},
            pieces=next(iter(shared.values())).pieces)
        for kind in PASS_KINDS:
            assert devs[kind][0] <= tol[kind], (case, kind, devs[kind])


def test_AD_127a_ray_moments():
    """AD-127a oracle (v), D118 (WP-08a Sec. 6.2 d): the near_weights form "ray_moments"
    against the default "per_weight" on the seven cases of test a and the two of test b, both
    kinds and all 25 weight pairs in one `_pair` pass each: near cases per kind max |b - a| <=
    REL_RAY max |a|, rule, orders, cell_d, pieces and reports equal; far cases (the far pass
    ignores the entry) equal values. Not independent: the same nodes (it checks the moments,
    the slopes and the signs of the weights)."""
    default = mom._check_orders(ORDERS_PASS)
    moments = mom._check_orders({**ORDERS_PASS, "near_weights": "ray_moments"})
    cases = {name: (p, q) for name, (p, q, _, _) in PASS_CASES.items()}
    cases.update(UNCHANGED_CASES)
    for case, (p, q) in cases.items():
        request = full_request(p, q)
        a = mom._pair(request, SP, p, q, default)
        b = mom._pair(request, SP, p, q, moments)
        assert list(a) == list(b)
        for key, res in a.items():
            assert (b[key].rule, b[key].orders, b[key].cell_d, b[key].pieces,
                    b[key].reported) == (res.rule, res.orders, res.cell_d, res.pieces,
                                         res.reported), (case, key)
        rule = next(iter(a.values())).rule
        if rule == "far":
            assert all(b[key].value == res.value for key, res in a.items()), case
            log("AD_127a_ray_moments", case, rule=rule, equal=True)
            continue
        va = {key: res.value for key, res in a.items()}
        vb = {key: res.value for key, res in b.items()}
        devs = {kind: kind_deviation(vb, va, kind) for kind in PASS_KINDS}
        per_integral = {kind: max(abs(vb[kind, tp, tq] - va[kind, tp, tq])
                                  / abs(va[kind, tp, tq])
                                  for tp, tq in PASS_PAIRS if va[kind, tp, tq] != 0)
                        for kind in PASS_KINDS}
        log("AD_127a_ray_moments", case, rule=rule, rel={k: v[0] for k, v in devs.items()},
            per_integral=per_integral, tol=REL_RAY, pieces=next(iter(a.values())).pieces)
        for kind in PASS_KINDS:
            assert devs[kind][0] <= REL_RAY, (case, kind, devs[kind])


FAR_RULE_P = (0.0, 0.0, 3.0 * MM, 1.0 * MM, 0.0)
FAR_RULE_Q = (4.0 * MM, 2.0 * MM, 5.5 * MM, 6.0 * MM, 0.0)
"""The cells of `test_AD_127a_far_rule` (WP-08k Sec. 6.2): unequal, not square, offset in x, y."""
FAR_RULE_K = {"g_a_xx": 150.0, "k_phi": 260.0}
"""k of the closed-form kernel of each kind, rad/m (writer's choice): k rho about 1, different per
kind, so that values of the wrong kind are seen."""
FAR_RULE_PAIRS = {
    "g_a_xx": PASS_PAIRS,
    "k_phi": (("+x", "-y"), ("+x", "1"), ("+y", "+x"), ("-x", "-x"), ("-y", "+y"), ("1", "-x"),
              ("1", "1")),
}
"""The weight pairs asked for per kind: all 25, and seven."""
FAR_RULE_CALLS = (
    (None, 3, [81]), (None, 4, [256]), (None, 6, [1296]), (None, 9, [6561]),
    (20, 3, [18, 18, 18, 18, 9]), (20, 4, [16] * 16), (1, 3, [9] * 9), (1, 4, [16] * 16),
)
"""(`_FAR_BLOCK` or None for its default, n_f, lengths of the `value_array` calls per kind)."""


class _RecordingClosedForm(R.ClosedFormKernel):
    """A closed-form kernel object that keeps the shapes `value_array` was called with."""

    def __init__(self, kind, k, rho_max):
        super().__init__(kind, k, rho_max)
        self.shapes = []

    def value_array(self, rho):
        self.shapes.append(np.shape(rho))
        return super().value_array(rho)


def far_rule_by_hand(kernel, p, q, pairs, n):
    """Sec. 5.6 steps 1, 5 written out: for each weight pair the sum over the four node indices of
    the n x n Gauss-Legendre points of p and of q, with the scalar `value` of the kernel."""
    s, w = np.polynomial.legendre.leggauss(n)
    s, w = [(float(v) + 1.0) / 2.0 for v in s], [float(v) / 2.0 for v in w]
    # the weights as functions of the local coordinates in [0, 1]
    local = {"1": lambda u, v: 1.0, "+x": lambda u, v: u, "-x": lambda u, v: 1.0 - u,
             "+y": lambda u, v: v, "-y": lambda u, v: 1.0 - v}
    a_p, b_p, a_q, b_q = p[2] - p[0], p[3] - p[1], q[2] - q[0], q[3] - q[1]
    out = dict.fromkeys(pairs, 0j)
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for e in range(n):
                    rho = math.hypot(p[0] + a_p * s[a] - q[0] - a_q * s[c],
                                     p[1] + b_p * s[b] - q[1] - b_q * s[e])
                    term = (kernel.value(rho) * w[a] * w[b] * w[c] * w[e]
                            * a_p * b_p * a_q * b_q)
                    for t_p, t_q in pairs:
                        out[t_p, t_q] += (term * local[t_p](s[a], s[b])
                                          * local[t_q](s[c], s[e]))
    return out


def test_AD_127a_far_rule(monkeypatch):
    """AD-127a, Sec. 5.6 steps 1, 5 and 'Sharing within a cell pair' (WP-08k Sec. 6.2): `_far_rule`
    on two unequal cells with both kinds, each with its own weight pairs and its own k, against the
    sum over the four node indices (`far_rule_by_hand`): the weight pairs asked for and no others,
    per kind within REL_PASS of the largest value; the `value_array` calls per kind, one 1-D array
    of all n_f^4 distances up to `_FAR_BLOCK`, else blocks of whole observation nodes, at least
    one (`==`); the values for n_f 3 and 4 with every block size."""
    p, q = FAR_RULE_P, FAR_RULE_Q
    refs = {(kind, n): far_rule_by_hand(R.ClosedFormKernel(kind, k, 1.0), p, q,
                                        FAR_RULE_PAIRS[kind], n)
            for kind, k in FAR_RULE_K.items() for n in (3, 4)}
    assert mom._FAR_BLOCK == 32768
    worst = 0.0
    for block, n_f, lengths in FAR_RULE_CALLS:
        with monkeypatch.context() as patch:
            if block is not None:
                patch.setattr(mom, "_FAR_BLOCK", block)
            kernels = {kind: _RecordingClosedForm(kind, k, 1.0) for kind, k in FAR_RULE_K.items()}
            values = mom._far_rule(tuple((kind, kernels[kind], FAR_RULE_PAIRS[kind])
                                         for kind in FAR_RULE_K), p, q, n_f)
        assert set(values) == {(kind, *pair) for kind, pairs in FAR_RULE_PAIRS.items()
                               for pair in pairs}
        for kind, kernel in kernels.items():
            assert kernel.shapes == [(m,) for m in lengths], (block, n_f, kind)
            if (kind, n_f) not in refs:
                continue
            ref = refs[kind, n_f]
            scale = max(abs(v) for v in ref.values())
            dev = max(abs(values[(kind, *pair)] - v) for pair, v in ref.items()) / scale
            worst = max(worst, dev)
            assert dev <= REL_PASS, (block, n_f, kind, dev)
    log("AD_127a_far_rule", "closed form", worst=worst, tol=REL_PASS)


def block_pairs(rng, count, two_levels):
    """`count` seeded pairs of cells for the far rule, as `_far_block` takes them: p, q of shape (4,
    count), p with its lower left corner at the origin, sides 0.03 to 0.45 mm (uniform in the
    logarithm, so that many pairs lie within one piece of a table), the farthest corners at most
    SP_RHO_MAX apart; on one level a gap of at least 0.02 mm, on two the cells may overlap."""
    pairs = []
    while len(pairs) < count:
        a_p, b_p, a_q, b_q = 0.03 * MM * 15.0 ** rng.uniform(0.0, 1.0, 4)
        x, y = rng.uniform(-2.0, 2.0, 2) * MM
        p, q = (0.0, 0.0, a_p, b_p), (x, y, x + a_q, y + b_q)
        least, largest = lateral_range(p, q)
        if largest < SP_RHO_MAX and (two_levels or least > 0.02 * MM):
            pairs.append((*p, *q))
    both = np.array(pairs).T
    return both[:4], both[4:]


def lateral_range(p, q):
    """The least and the largest lateral distance of a point of p and one of q."""
    gaps = [max(p[k], q[k]) - min(p[k + 2], q[k + 2]) for k in (0, 1)]
    spans = [max(p[k + 2] - q[k], q[k + 2] - p[k]) for k in (0, 1)]
    return math.hypot(*(max(gap, 0.0) for gap in gaps)), math.hypot(*spans)


def piece_by_hand(table, p, q):
    """The index of the piece of the table that holds every distance of the pair, or None."""
    least, largest = lateral_range(p, q)
    for i, piece in enumerate(table.pieces):
        if piece[0] <= least and largest < piece[1]:
            return i
    return None


@functools.lru_cache(maxsize=None)
def split_table(z_m, z_n):
    """The G^A_xx table of the SP stack at n_max = 8: more and shorter pieces than `sp_table`."""
    return tables.kernel_table("g_a_xx", SP, OMEGA25, z_m, z_n, SP_RHO_MAX, tau_tab=1.0e-6, n_max=8)


BASIC = {("g_a_xx", "1", "1"), ("g_a_xx", "+x", "1"), ("g_a_xx", "1", "+x"), ("g_a_xx", "+x", "+x"),
         ("g_a_xx", "+y", "1"), ("g_a_xx", "1", "+y"), ("g_a_xx", "+y", "+y"), ("k_phi", "1", "1")}
"""The eight basic integrals (mom-assembly.md Sec. 5.6 'Fill by blocks of cells')."""


def one_by_one(kernels, p, q, n_f):
    """The basic integrals of each pair by `_far_rule`, (8, m) in the order of `mom._BASIC`; 0 for a
    kind without a kernel object."""
    request = tuple((kernel.kind, kernel, tuple(one[1:] for one in mom._BASIC
                                                if one[0] == kernel.kind))
                    for kernel in kernels if kernel is not None)
    out = np.zeros((8, p.shape[1]), dtype=complex)
    for m in range(p.shape[1]):
        values = mom._far_rule(request, (*p[:, m], 0.0), (*q[:, m], 0.0), n_f)
        out[:, m] = [values.get(one, 0j) for one in mom._BASIC]
    return out


def block_deviation(found, ref):
    """The largest |difference| of a basic integral, relative to the largest integral of its pair
    and kind."""
    worst = 0.0
    for kind in PASS_KINDS:
        rows = [k for k, one in enumerate(mom._BASIC) if one[0] == kind]
        scale = np.max(np.abs(ref[rows]), axis=0)
        difference = np.max(np.abs(found[rows] - ref[rows]), axis=0)
        assert np.all(difference[scale == 0.0] == 0.0)
        worst = max(worst, float(np.max(difference[scale > 0.0] / scale[scale > 0.0], initial=0.0)))
    return worst


@pytest.mark.parametrize("two_levels", (False, True), ids=("one-level", "two-levels"))
def test_AD_127a_far_block(two_levels):
    """AD-127a, D150 (WP-08n Sec. 4.2, 6; mom-assembly.md Sec. 5.6 step 5): the eight basic
    integrals of 60 seeded cell pairs by `_far_block` against `_far_rule` pair by pair, n_f = 3, 4,
    6, within REL_FAR_BLOCK of the largest integral of the pair and kind. The SP tables of both
    kinds, and the G^A_xx one with other pieces than that of K^Phi; the pairs in groups with the
    same pieces, found by hand, and all together with no piece given. A kind without a kernel object
    gives 0. Kernel objects without `_value_parts` get the distances in 1-D arrays of at most
    _FAR_BLOCK. Not independent (`_far_rule`, checked by `test_AD_127a_far_rule`)."""
    assert set(mom._BASIC) == BASIC and len(mom._BASIC) == 8
    levels = (Z_SP2, Z_SP) if two_levels else (Z_SP, Z_SP)
    rng = np.random.default_rng(20261227)
    p, q = block_pairs(rng, 60, two_levels)
    g_a, k_phi = (sp_table(kind, *levels) for kind in ("g_a_xx", "k_phi"))
    split = split_table(*levels)
    assert [one[0] for one in split.pieces] != [one[0] for one in k_phi.pieces]
    for name, kernels in (("same pieces", (g_a, k_phi)), ("other pieces", (split, k_phi)),
                          ("no G^A", (None, k_phi))):
        groups = {}
        for m in range(p.shape[1]):
            held = tuple(None if kernel is None else piece_by_hand(kernel, p[:, m], q[:, m])
                         for kernel in kernels)
            groups.setdefault(held, []).append(m)
        assert any(None not in held for held in groups) or kernels[0] is None
        assert len({held[1] is None for held in groups}) == 2
        if name == "other pieces":
            assert any(held[0] is None and held[1] is not None for held in groups)
            assert any(None not in held and held[0] != held[1] for held in groups)
        for n_f in (3, 4, 6):
            ref = one_by_one(kernels, p, q, n_f)
            worst = block_deviation(mom._far_block(kernels, (None, None), p, q, n_f), ref)
            for held, members in groups.items():
                found = mom._far_block(kernels, held, p[:, members], q[:, members], n_f)
                assert found.shape == (8, len(members)) and found.dtype == complex
                worst = max(worst, block_deviation(found, ref[:, members]))
                if kernels[0] is None:
                    assert not found[[one[0] == "g_a_xx" for one in mom._BASIC]].any()
            log("AD_127a_far_block", f"{name}, n_f {n_f}, {levels}", worst=worst, tol=REL_FAR_BLOCK,
                groups=len(groups))
            assert worst <= REL_FAR_BLOCK, (name, n_f)
    if not two_levels:
        kernels = tuple(_RecordingClosedForm(kind, FAR_RULE_K[kind], 1.0) for kind in PASS_KINDS)
        found = mom._far_block(kernels, (None, None), p, q, 5)
        assert mom._FAR_BLOCK // 5**4 == 52
        for kernel in kernels:
            assert kernel.shapes == [(52 * 5**4,), (8 * 5**4,)]
        assert block_deviation(found, one_by_one(kernels, p, q, 5)) <= REL_FAR_BLOCK


class _Lengths:
    """A `KernelTable` for `_far_block` that records the number of distances of every array it
    gets."""

    def __init__(self, table):
        self.table, self.kind, self.lengths = table, table.kind, []

    def _value_parts(self, rho, piece):
        self.lengths.append(rho.size)
        return self.table._value_parts(rho, piece)


def test_AD_127a_block_independent(monkeypatch):
    """AD-127a, D150 (WP-08n Sec. 4.2, 6): no digit of a pair depends on the other pairs of the
    array, nor on the size of the arrays: the basic integrals of 23 seeded pairs alone `==` those in
    arrays of 2, of 7 and of all, in another order, and with other values of _FAR_BLOCK, which cut a
    pair between its observation nodes: for n_f = 9 into 50 and 31 (4096), for n_f = 3 into single
    ones (1). One level and two, the piece given and looked up. The arrays that reach the kernel
    objects hold every distance once, at most _FAR_BLOCK of them, or one whole observation node
    (n_f^2 distances) where that is more; the two cuts of n_f = 9 by hand."""
    rng = np.random.default_rng(20261228)
    cuts = {(9, 4096): [50 * 81, 31 * 81], (3, 1): [9] * 9}
    for levels in ((Z_SP, Z_SP), (Z_SP2, Z_SP)):
        p, q = block_pairs(rng, 23, levels[0] != levels[1])
        kernels = tuple(_Lengths(sp_table(kind, *levels)) for kind in PASS_KINDS)
        held = [piece_by_hand(kernels[0].table, p[:, m], q[:, m]) for m in range(23)]
        largest = max(set(held) - {None}, key=held.count)
        inside = [m for m in range(23) if held[m] == largest]
        assert len(inside) > 3 and [one[0] for one in kernels[0].table.pieces] == [
            one[0] for one in kernels[1].table.pieces]
        for n_f, count in ((3, 23), (4, 23), (6, 23), (9, 8)):
            for members, piece in ((list(range(count)), None),
                                   ([m for m in inside if m < count], largest)):
                pieces = (piece, piece)
                alone = np.concatenate([mom._far_block(kernels, pieces, p[:, [m]], q[:, [m]], n_f)
                                        for m in members], axis=1)
                assert np.isfinite(alone).all() and (alone != 0.0).all()
                shuffled = rng.permutation(len(members))
                for block in (None, 4096, 3 * n_f**4, *([1] if n_f == 3 else [])):
                    with monkeypatch.context() as patch:
                        if block is not None:
                            patch.setattr(mom, "_FAR_BLOCK", block)
                        sizes = (2, 7, len(members)) if block is None else (len(members),)
                        for size in sizes:
                            for start in range(0, len(members), size):
                                part = members[start:start + size]
                                found = mom._far_block(kernels, pieces, p[:, part], q[:, part], n_f)
                                assert np.array_equal(found, alone[:, start:start + size]), (
                                    levels, n_f, piece, block, size)
                        other = [members[m] for m in shuffled]
                        for kernel in kernels:
                            kernel.lengths.clear()
                        found = mom._far_block(kernels, pieces, p[:, other], q[:, other], n_f)
                        for kernel in kernels:
                            assert sum(kernel.lengths) == len(other) * n_f**4
                            assert max(kernel.lengths) <= max(mom._FAR_BLOCK, n_f**2), (n_f, block)
                            if (n_f, block) in cuts:
                                assert kernel.lengths == cuts[n_f, block] * len(other)
                        assert np.array_equal(found, alone[:, shuffled]), (
                            levels, n_f, piece, block)
    log("AD_127a_block_independent", "SP", equal=True)


def test_AD_127a_translation():
    """AD-127a under mom-assembly.md Sec. 5.6 'Translation classes' (WP-08d Sec. 6.2 d; S1):
    the value depends on the relative geometry only. Vacuum, closed-form g_a_xx kernel;
    cells with every coordinate a multiple of U = 2**-12 m (dyadic: a translation by multiples
    of U is exact): a near pair (common edge) and a far pair (gap 4U in x, 1U in y), each
    shifted by (37U, -11U), weights ("+x", "-x") and ("1", "1"): `cell_pair_integral` of the
    shifted pair equals that of the pair at the origin, every field of the `PairResult`."""
    u = 2.0**-12
    kern = R.ClosedFormKernel("g_a_xx", R.k0_of(OMEGA25), 1.0)
    p = (0.0, 0.0, 2 * u, 2 * u, 0.0)
    cases = {"near": (p, (2 * u, 0.0, 5 * u, 2 * u, 0.0)),
             "far": (p, (6 * u, 3 * u, 8 * u, 5 * u, 0.0))}
    sx, sy = 37 * u, -11 * u

    def shifted(c):
        return (c[0] + sx, c[1] + sy, c[2] + sx, c[3] + sy, c[4])

    for rule, (pc, qc) in cases.items():
        for tp, tq in (("+x", "-x"), ("1", "1")):
            base = mom.cell_pair_integral(kern, VAC, pc, tp, qc, tq)
            moved = mom.cell_pair_integral(kern, VAC, shifted(pc), tp, shifted(qc), tq)
            log("AD_127a_translation", f"{rule} {tp}{tq}", rule=base.rule,
                orders=base.orders, equal=moved == base)
            assert base.rule == rule
            assert moved == base, (rule, tp, tq, moved, base)


# ================================================================== orders, classes


def _stack_with_d(d):
    """Vacuum with an interface at -d (the level z = 0 has d of the level = d)."""
    return tl.Stack([tl.Layer(1, 1, 1, 1), tl.Layer(1, 1, 1, 1)], [-d], "halfspace",
                    "halfspace")


CHEAP = {"n_f": 1, "n_f_close": 1}


def test_AD_127a_orders():
    """The choice of orders and pieces (D55, D96, D97) with a constant-F kernel object:
    cell/d = 19.9 and 20.1 give 16/12/12 and 32/24/12; 301 is reported; d = inf gives one
    piece; two levels take the smaller d; the far orders switch at a gap of 2 diameters.
    Exact boundaries: cell/d = 20.0 below the switch, 300.0 not reported; cell size the
    largest side of an unequal, non-square pair; the far gap of two levels includes |dz|. The
    product rule throughout (PRODUCT, or its settings given; WP-08j-1 Sec. 6.1)."""
    s = 1.0 * MM
    cell = (0.0, 0.0, s, s, 0.0)
    ker = R.ConstantKernel("k_phi", True, 1.0, 1.0, 0.5)
    for ratio, want, report in ((19.9, (16, 12, 12), False), (20.1, (32, 24, 12), False),
                                (301.0, (32, 24, 12), True)):
        d = s / ratio
        res = mom.cell_pair_integral(ker, _stack_with_d(d), cell, "1", cell, "1",
                                     orders=PRODUCT)
        assert res.rule == "near"
        assert res.orders == dict(zip(("n_o", "n_u", "n_r"), want))
        assert res.cell_d == s / d
        assert bool(res.reported) == report
        cuts = sum(1 for k in range(20) if 2 * d * 4 ** k < s * math.sqrt(2))
        assert res.pieces == cuts + 1, (ratio, res.pieces, cuts)
        log("AD_127a_orders", f"cell/d {ratio}", orders=res.orders, pieces=res.pieces,
            reported=res.reported)
    res = mom.cell_pair_integral(ker, VAC, cell, "1", cell, "1", orders=PRODUCT)
    assert res.pieces == 1 and res.cell_d == 0.0 and res.orders == {"n_o": 16, "n_u": 12,
                                                                     "n_r": 12}
    # overrides
    res = mom.cell_pair_integral(ker, VAC, cell, "1", cell, "1", orders={"n_o": 3, "n_u": 2,
                                                                         "n_r": 2})
    assert res.orders == {"n_o": 3, "n_u": 2, "n_r": 2}
    # two levels: z = 0 (d = 0.6 mm) and z = -0.2 mm (d = 0.4 mm): the smaller d
    stack = tl.Stack([tl.Layer(1, 1, 1, 1), tl.Layer(1, 1, 1, 1)], [-0.6 * MM], "halfspace",
                     "halfspace")
    lower = (0.0, 0.0, s, s, -0.2 * MM)
    two = R.ConstantKernel("k_phi", False, 1.0, 1.0)
    res = mom.cell_pair_integral(two, stack, cell, "1", lower, "1", orders={"n_o": 2,
                                                                          "n_u": 2})
    d_small = min(abs(-0.6 * MM - 0.0), abs(-0.6 * MM - (-0.2 * MM)))
    assert res.rule == "near" and res.cell_d == s / d_small
    # far orders: gap just below / above 2 diameters
    diam = s * math.sqrt(2)
    for factor, n_f in ((1 - 1e-9, 6), (1 + 1e-9, 4)):
        g = 2 * diam * factor
        q = (s + g, 0.0, 2 * s + g, s, 0.0)
        res = mom.cell_pair_integral(ker, VAC, cell, "1", q, "1", orders=PRODUCT)
        assert res.rule == "far" and res.orders == {"n_f": n_f} and res.pieces == 0
        res = mom.cell_pair_integral(ker, VAC, cell, "1", q, "1",
                                     orders={"n_f": 2, "n_f_close": 3})
        assert res.orders == {"n_f": 3 if n_f == 6 else 2}
    # exact boundaries (ratios exact in floats; review finding 2): cell/d = 20.0 takes the
    # orders for cell/d <= 20, cell/d = 300.0 is not reported; cheap orders, the choice is
    # read from them (n_o 2 / n_u 2 below the switch, 3 / 3 above)
    cheap = {"n_o": 2, "n_u": 2, "n_r": 2, "n_o_thin": 3, "n_u_thin": 3}
    big = R.ConstantKernel("k_phi", True, 200.0, 1.0, 0.5)
    for side, want, report in ((5.0, (2, 2, 2), False), (75.0, (3, 3, 2), False)):
        square = (0.0, 0.0, side, side, 0.0)
        res = mom.cell_pair_integral(big, _stack_with_d(0.25), square, "1", square, "1",
                                     orders=cheap)
        assert res.cell_d == side / 0.25 and res.cell_d in (20.0, 300.0)
        assert res.orders == dict(zip(("n_o", "n_u", "n_r"), want)), (side, res.orders)
        assert bool(res.reported) == report, (side, res.reported)
    # cell size = the largest side of the two cells (D97): p 1 x 0.5, q 2 x 0.5 (the largest
    # side in q), d = 0.08: 2 / d = 25 > 20, but 1 / d and 0.5 / d < 20 (review finding 3a)
    d = 0.08
    p = (0.0, 0.0, 1.0, 0.5, 0.0)
    q = (1.0, 0.0, 3.0, 0.5, 0.0)
    for a, b in ((p, q), (q, p)):
        res = mom.cell_pair_integral(big, _stack_with_d(d), a, "1", b, "1", orders=cheap)
        assert res.rule == "near" and res.cell_d == 2.0 / d
        assert res.orders == {"n_o": 3, "n_u": 3, "n_r": 2}, res.orders
    # far pair on two levels, coincident 3 x 4 footprints (diameter 5): the gap is |dz|
    # (D97 "3-D distance"; review finding 3b): 1.5 diameters -> n_f 6, 2.5 -> n_f 4
    two_big = R.ConstantKernel("k_phi", False, 200.0, 1.0)
    upper = (0.0, 0.0, 3.0, 4.0, 0.0)
    for dz, n_f in ((7.5, 6), (12.5, 4)):
        res = mom.cell_pair_integral(two_big, VAC, upper, "1", upper[:4] + (-dz,), "1",
                                     orders=PRODUCT)
        assert res.rule == "far" and res.orders == {"n_f": n_f}, (dz, res.orders)


def test_AD_127a_classification():
    """Sec. 5.6 step 4: footprints touching at an edge, at a corner, overlapping -> near;
    apart -> far; two levels with |dz| just below / above the larger diameter, and equal to
    it (far)."""
    s = 1.0
    ker = R.ConstantKernel("k_phi", True, 10.0, 1.0, 0.5)
    two = R.ConstantKernel("k_phi", False, 10.0, 1.0)
    p = (0.0, 0.0, s, s, 0.0)
    small = {"n_o": 2, "n_u": 2, "n_r": 2, "n_f": 2, "n_f_close": 2}
    cases = {
        "edge": ((s, 0.0, 2 * s, s, 0.0), "near"),
        "corner": ((s, s, 2 * s, 2 * s, 0.0), "near"),
        "same": (p, "near"),
        "apart": ((1.5 * s, 0.0, 2.5 * s, s, 0.0), "far"),
        "apart-y": ((0.0, s * (1 + 1e-12), s, 2 * s, 0.0), "far"),
    }
    for name, (q, want) in cases.items():
        assert mom.cell_pair_integral(ker, VAC, p, "1", q, "1", orders=small).rule == want, name
    diam = math.sqrt(2) * 2 * s   # the larger cell: 2 x 2
    big = (-0.5 * s, -0.5 * s, 1.5 * s, 1.5 * s)
    for dz, want in ((diam * (1 - 1e-9), "near"), (diam * (1 + 1e-9), "far")):
        q = big + (-dz,)
        res = mom.cell_pair_integral(two, VAC, p, "1", q, "1", orders=small)
        assert res.rule == want, (dz, res.rule)
    # |dz| equal to the larger diameter, exact in floats (3 x 4 cell, diagonal 5): far
    # (review finding 2)
    flat = (0.0, 0.0, 3.0, 4.0, 0.0)
    res = mom.cell_pair_integral(two, VAC, flat, "1", flat[:4] + (-5.0,), "1", orders=small)
    assert res.rule == "far", res.rule
    # two levels, near: no static term c for z_p != z_q, even if the object carries C_s != 0
    # (Sec. 5.6 step 6): F = 1 gives A_p A_q (rel 1e-6, default near orders of the product rule)
    odd = R.ConstantKernel("k_phi", False, 10.0, 1.0, 0.5)
    q = big + (-0.5 * s,)
    res = mom.cell_pair_integral(odd, VAC, p, "1", q, "1", orders=PRODUCT)
    want = (s * s) * (4 * s * s)
    assert res.rule == "near" and rel(res.value, want) <= REL_127A, res.value


def test_AD_127a_inputs():
    """Input checks of cell_pair_integral, a_element, v_element before any kernel call
    (Sec. 4.3)."""
    ker = R.Counting(R.ConstantKernel("k_phi", True, 1.0, 1.0, 0.5))
    p = (0.0, 0.0, 1e-3, 1e-3, 0.0)
    bad_calls = [
        dict(p=(0, 0, 0, 1, 0)), dict(t_p="x"), dict(t_q=1), dict(stack="vac"),
        dict(orders={"n_x": 2}), dict(orders={"n_o": 0}), dict(orders=[("n_o", 2)]),
        dict(kernel=R.ConstantKernel("k_phi", False, 1.0)),
        dict(kernel=R.ConstantKernel("g_xx", True, 1.0)),
        dict(kernel=R.ConstantKernel("k_phi", True, 1.0e-3)),
        dict(kernel=object()),
        dict(stack=tl.Stack([tl.Layer(1, 1, 1, 1)], [], "pec", "halfspace", z_bottom=0.0)),
        dict(stack=tl.Stack([tl.Layer(1, 1, 1, 1)], [], "pec", "halfspace", z_bottom=1.0)),
    ]
    for change in bad_calls:
        args = dict(kernel=ker, stack=VAC, p=p, t_p="1", q=p, t_q="1", orders=None)
        args.update(change)
        with pytest.raises(ValueError):
            mom.cell_pair_integral(args["kernel"], args["stack"], args["p"], args["t_p"],
                                   args["q"], args["t_q"], orders=args["orders"])
    assert ker.calls == 0
    mesh, i, j = pair_case("ten", "l200", False)
    good = vac_kernels()
    counted = {key: R.Counting(val) for key, val in good.items()}
    short = {("g_a_xx", 0.0, 0.0): R.ClosedFormKernel("g_a_xx", K1, 1e-3),
             ("k_phi", 0.0, 0.0): R.ClosedFormKernel("k_phi", K1, 1e-3)}
    for fn in (mom.a_element, mom.v_element):
        for args in ((mesh, 9, j, counted, VAC, OMEGA1), (mesh, i, j, counted, VAC, 0.0),
                     (mesh, i, j, {}, VAC, OMEGA1), (mesh, i, j, short, VAC, OMEGA1),
                     (mesh, i, j, [], VAC, OMEGA1), ("m", i, j, counted, VAC, OMEGA1),
                     (mesh, i, j, {("k_phi", 0.0, 0.0): good[("g_a_xx", 0.0, 0.0)],
                                   ("g_a_xx", 0.0, 0.0): good[("k_phi", 0.0, 0.0)]},
                      VAC, OMEGA1)):
            with pytest.raises(ValueError):
                fn(*args)
    assert all(c.calls == 0 for c in counted.values())


class _Odd(R.ConstantKernel):
    """A constant-F kernel object whose rho_max or same_level is replaced as given."""

    def __init__(self, **attrs):
        super().__init__("k_phi", True, 1.0, 1.0, 0.5)
        self.__dict__.update(attrs)


def test_AD_127a_kernel_attributes():
    """_check_kernel (Sec. 4.1 `kernels`, Q148): a rho_max that is not a real number or nan,
    or a same_level that is not a bool, raises ValueError (not TypeError) before any kernel
    call (review cr-WP-06c 2); rho_max exactly equal to the farthest-corner distance is
    accepted (review finding 7)."""
    p = (0.0, 0.0, 1e-3, 1e-3, 0.0)
    for attrs in (dict(rho_max=1e-3 + 0j), dict(rho_max=1.0 + 0j), dict(rho_max="1"),
                  dict(rho_max=None), dict(rho_max=float("nan")), dict(rho_max=True),
                  dict(same_level=1), dict(same_level="yes"), dict(same_level=None)):
        ker = R.Counting(_Odd(**attrs))
        with pytest.raises(ValueError):
            mom.cell_pair_integral(ker, VAC, p, "1", p, "1")
        assert ker.calls == 0, attrs
    mesh, i, j = pair_case("ten", "l200", False)
    odd = {("g_a_xx", 0.0, 0.0): _Odd(kind="g_a_xx", rho_max=1.0 + 0j),
           ("k_phi", 0.0, 0.0): _Odd(rho_max=1.0 + 0j)}
    for fn in (mom.a_element, mom.v_element):
        with pytest.raises(ValueError):
            fn(mesh, i, j, odd, VAC, OMEGA1)
    # 3 x 4 cell: farthest-corner distance 5.0, exact in floats
    cell = (0.0, 0.0, 3.0, 4.0, 0.0)
    ker = R.ConstantKernel("k_phi", True, 5.0, 1.0, 0.5)
    res = mom.cell_pair_integral(ker, VAC, cell, "1", cell, "1",
                                 orders={"n_o": 2, "n_u": 2, "n_r": 2})
    assert res.rule == "near"
    with pytest.raises(ValueError):
        mom.cell_pair_integral(R.ConstantKernel("k_phi", True, math.nextafter(5.0, 0.0), 1.0,
                                                0.5), VAC, cell, "1", cell, "1")


# ======================================================================= slow: MASK

MASK_W = (("k_phi", "1", "1"), ("g_a_xx", "+x", "+x"), ("g_a_xx", "+x", "-x"),
          ("g_a_xx", "-x", "-x"))
MASK_IDS = [f"{k}-{a}{b}" for k, a, b in MASK_W]


@slow
@pytest.mark.parametrize("kind,tp,tq", MASK_W, ids=MASK_IDS)
def test_AD_127a_mask_two_orders(kind, tp, tq):
    """MASK, 2 mm cells (cell/d = 100, 32/24/12): I(p, q) against I(q, p) for equal and
    unequal (1:2) neighbours, product rule; rel 1e-6 (D96)."""
    s = 2.0 * MM
    p = (0.0, 0.0, s, s, Z_MASK)
    ker = mask_table(kind, Z_MASK, Z_MASK)
    for label, q in (("equal", (s, 0.0, 2 * s, s, Z_MASK)),
                     ("unequal", (s, 0.0, 3 * s, s, Z_MASK))):
        one = mom.cell_pair_integral(ker, MASK, p, tp, q, tq, orders=PRODUCT)
        two = mom.cell_pair_integral(ker, MASK, q, tq, p, tp, orders=PRODUCT)
        assert one.orders == {"n_o": 32, "n_u": 24, "n_r": 12}
        err = rel(one.value, two.value)
        log("AD_127a_mask_two_orders", f"{label}-{kind}-{tp}{tq}", err=err, tol=REL_127A,
            cell_d=one.cell_d, pieces=one.pieces)
        assert err <= REL_127A


@slow
@both_rules
@pytest.mark.parametrize("kind,tp,tq", MASK_W, ids=MASK_IDS)
def test_AD_127a_mask_two_levels(kind, tp, tq, pair_rule):
    """MASK, coincident 2 mm cells at 0.8 and 0.4 mm (near, cell/d = 100): border rule and near
    rule against the far rule at n_f = 48; rel 1e-6 (D96)."""
    s = 2.0 * MM
    z2 = 0.4 * MM
    p = (0.0, 0.0, s, s, Z_MASK)
    q = (0.0, 0.0, s, s, z2)
    ker = mask_table(kind, Z_MASK, z2)
    res = mom.cell_pair_integral(ker, MASK, p, tp, q, tq, orders={"pair_rule": pair_rule})
    assert res.rule == "near"
    far = far_one(ker, p, tp, q, tq, 48)
    err = rel(res.value, far)
    log("AD_127a_mask_two_levels", f"{kind}-{tp}{tq}-{pair_rule}", err=err, tol=REL_127A,
        cell_d=res.cell_d, orders=res.orders)
    assert err <= REL_127A


@slow
@both_rules
@pytest.mark.parametrize("kind,tp,tq", MASK_W, ids=MASK_IDS)
def test_AD_127a_mask_far(kind, tp, tq, pair_rule):
    """MASK, corner pair of 0.5 mm cells (cell/d = 25): border rule and near rule against the far
    rule at n_f = 32; rel 1e-6 (D96)."""
    p = (0.0, 0.0, HALF, HALF, Z_MASK)
    q = (HALF, HALF, 2 * HALF, 2 * HALF, Z_MASK)
    ker = mask_table(kind, Z_MASK, Z_MASK)
    res = mom.cell_pair_integral(ker, MASK, p, tp, q, tq, orders={"pair_rule": pair_rule})
    assert res.rule == "near"
    far = far_one(ker, p, tp, q, tq, 32)
    err = rel(res.value, far)
    log("AD_127a_mask_far", f"{kind}-{tp}{tq}-{pair_rule}", err=err, tol=REL_127A,
        orders=res.orders)
    assert err <= REL_127A
