"""Rung 6, WP-06d: ohmic part, excitation element, the tables of a mesh, the matrix and the
solve (AD-125, AD-126, AD-129, AD-130, AD-145b).

Oracles and tolerances: WP-06d Sec. 6 and the register
entries. Stacks, closed-form kernel objects and the log helper are imported from
tests/rung6/test_mom.py and tests/rung6/mom_refs.py (not copied). k0 = omega sqrt(mu0 eps0)
with `tl.MU_0`, `tl.EPS_0` in every closed-form oracle.

Meshes (Sec. 6): P6, a 3 x 2 patch of 0.5 mm cells at 0.8 mm on SP (7 rooftops); P6-2L, P6
plus a 2 x 1 patch of 0.5 mm cells at 0.4 mm under it (8 rooftops); P6-2L-U, P6-2L with
unequal columns (0.5 / 0.75 / 0.5 mm on top, 0.5 / 0.75 mm below; the unequal-column mesh of
`test_AD_126_elements`). The SP tables (tau_tab = 1e-6) are built once per module by
`mom.mesh_kernels` for P6-2L-U, whose boxes contain those of P6 and P6-2L.

Independence: `test_AD_129_closed_forms` and the AD-130 tests compare with closed forms and a
Gauss-Legendre rule of `rooftop` values; `test_AD_126_elements` is a construction check (the
same integrals (`_pair`) on both sides, summed separately); `test_AD_126_pair_orders` is an error
indicator (as WP-06c). Every accuracy check prints "R6LOG {json}" (run with -s).

WP-08a (the moment form; Sec. 6.2): `_126_one_pass`
(c, one pass per cell pair), `_126_near_weights` (e, the form, its recording and check) and
`_126_nonfinite` (f, every value of a pass checked), with constant kernel objects on P6 and
P6-2L.

WP-08d (translation classes; Sec. 6.2, 6.3):
`_126_one_pass` (a, one pass per translation class), `_126_translation` (b, on the 12-cell
mesh Q4x3 with two cell sizes; the classes counted from the cells' grid integers) and
`_126_shift_unchanged` (c, the P6-2L-U matrix against literals printed by the base commit,
D120).

WP-08c-2 (path values kept across rho; Sec. 6.2):
`_145b_path_cache_pair` (a, the pair calls with one cache over a rho sequence) and
`_145b_path_cache_tables` (b, case c: SP at 2.5 GHz, rho_max RHO_CACHE, tau_tab TAU_CACHE,
against the tables alone, the base commit literals REFS_C and the kernel evaluation counts;
D121).

WP-08i (the lean fill; Sec. 6.2): `_126_plan` (the plan
per cell pair against the term lists of the elements) and `_126_rooftops_read_once` (the edge
records read per rooftop, not per pair).

WP-08l (the fill in arrays; Sec. 6): `_126_arrays_identical` (the whole result `==` a plain loop
over the cell pairs without classes), `_126_fill_memory` (its peak memory, D148),
`_126_large_grid` (the classes at the end of the grid range), `_126_kernel_check_order` and
`_126_missing_integral` (what stops the fill); `_126_plan` rewritten for the new form of the plan.

WP-08n (the fill in blocks of cells; Sec. 6): `_126_blocks` (the matrix against its elements
computed one by one, for several sizes of the blocks), `_126_tie` (a gap exactly on a limit between
two rules, by hand) and `_126_symmetric`. The tests that compared C with its elements by `==` do so
to REL_BLOCKS (D151); the counts, max_cell_d and the reports stay `==`. All of these check the
construction, with the same rules and tables on both sides; independent are the values printed
before (`_126_shift_unchanged`) and the far rule by hand (`test_AD_127a_far_rule`).

WP-08j-2 (few distances; review): `_126_far_parts` (a group of far pairs in parts), the group
"joints" of `_126_blocks`, and the few distances in `_126_fill_memory`.
"""

import cmath
import collections
import functools
import math
import time
import tracemalloc
import warnings

import mom_refs as R
import numpy as np
import pytest
import scipy.linalg
import test_mom as M

from pymom import greens, kernels, mom, tables, tl

REL_125 = 1.0e-10
"""AD-125 tolerance (residual, recovery)."""
REL_125_MAX = 1.0e-12
"""Fix round S3: the reported residual against the max over the columns recomputed by the
test (the same operations), relative (WP-06d fix round, design session)."""
REL_126_SYM = 1.0e-14
"""AD-126 (ii) tolerance, relative to the largest element."""
REL_126_RECIPROCITY = 1.0e-8
"""AD-126 (i) tolerance."""
REL_126_ORDERS = 1.0e-6
"""AD-126 (iii) tolerance."""
REL_129 = 1.0e-13
"""AD-129 tolerance."""
REL_130 = 1.0e-13
"""AD-130 tolerance."""
REL_145B = 1.0e-15
"""AD-145b tolerance (rho_max)."""
REL_TABLE_UNCHANGED = 1.0e-13
"""Tables of WP-08c-1 against the values printed by the base commit: per table max |value -
ref| <= REL_TABLE_UNCHANGED max |ref| (Decision: D119)."""
REL_SHIFT = 1.0e-13
"""WP-08d against the values printed by the base commit: per array max |value - ref| <=
REL_SHIFT max |ref| (Decision: D120)."""
REL_BESSEL = 1.0e-13
"""WP-08f, J_0 of real argument by `scipy.special.j0`: table values against literals printed
before WP-08f, |value - ref| <= REL_BESSEL max |ref regular| (Decision: D129); since WP-08g the
second term of the D133 (i) bound (Decision: D133)."""
REL_ROW_GUARD = 1.0e-2
"""`test_AD_126_elements_row` (i): the two weight orders must differ by more than this (WP-08a Sec. 13.1)."""
COND_LOW = 0.1
"""Lower bound of `test_AD_125_condition`, times cond_1 (Decision: D102)."""
COND_HIGH = 1.0e-10
"""Upper bound of `test_AD_125_condition`: cond_1 (1 + COND_HIGH) (Decision: D102)."""
ORDER_FAIL = 1.0e-3
"""`test_AD_130_order`: the relative error at n_b = 2 must exceed this (WP-06d Sec. 6)."""

REL_BLOCKS = 1.0e-13
"""The matrix of the fill against its elements computed one by one, relative to the largest entry
(Decision: D151)."""
FILL_MATRICES = 4
"""`test_AD_126_fill_memory`: largest peak of one fill in matrices of 16 N^2 bytes (Decision:
D148)."""

MM = M.MM
H = 0.5 * MM
Z_SP, Z_SP2 = M.Z_SP, M.Z_SP2
SP, VAC = M.SP, M.VAC
OMEGA1, OMEGA25 = M.OMEGA1, M.OMEGA25
log, rel = M.log, M.rel
SP_TAU = 1.0e-6
"""tau_tab of the SP tables (WP-06c Sec. 6 stacks)."""
VAC_TAU = 1.0e-2
"""Coarse tau_tab of the cheap tables of `test_AD_145b_keys` (writer's choice: fast)."""
TAU_SHARED = 1.0e-5
"""tau_tab of the case of `test_AD_145b_shared` and `test_AD_145b_unchanged` (P6-2L on SP at
2.5 GHz; WP-08c-1 Sec. 6.2)."""
TAU_FALLBACK = 1.0e-3
"""tau_tab of the table pair of `test_AD_145b_pair_fallback` (WP-08c-1 Sec. 6.2 d)."""
TAU_CACHE = 1.0e-3
"""tau_tab of the WP-08c-2 cases (SP at 2.5 GHz, rho_max RHO_CACHE; WP-08c-2 Sec. 6.2)."""
RHO_CACHE = 0.06
"""rho_max of the WP-08c-2 cases: k0 rho_max > c_h, so the tables sample rho on both sides of
c_h/k0 (WP-08c-2 Sec. 6.2)."""
SEED = 20261203
"""Seed of every random sample (writer's choice)."""
B_SCALE = 1.0e9
"""Scale of the random right-hand sides of `test_AD_125_residual` (V; writer's choice): large,
so that a residual not divided by ||b|| is far above the tolerance."""


# =========================================================================== meshes


def grid_cells(xs, ys, z):
    """The cells of the grid with column edges xs and row edges ys at level z, row by row."""
    return [(xs[ix], ys[iy], xs[ix + 1], ys[iy + 1], z)
            for iy in range(len(ys) - 1) for ix in range(len(xs) - 1)]


P6_CELLS = grid_cells((0.0, H, 2 * H, 3 * H), (0.0, H, 2 * H), Z_SP)
P6 = mom.Mesh(P6_CELLS)
P6_2L = mom.Mesh(P6_CELLS + grid_cells((0.0, H, 2 * H), (0.0, H), Z_SP2))
P6_2L_U = mom.Mesh(grid_cells((0.0, H, 2.5 * H, 3.5 * H), (0.0, H, 2 * H), Z_SP)
                   + grid_cells((0.0, H, 2.5 * H), (0.0, H), Z_SP2))
ZS_U = [complex(0.01 * (k + 1), 0.003 * (k + 1)) for k in range(len(P6_2L_U.cells))]
"""A non-zero per-cell Z_s of P6-2L-U, Ohm (writer's choice; Re >= 0, all different)."""


def cell_row(lengths, w, z=0.0, swap=False):
    """Cells in a row along x with the given lengths and width w; swap exchanges x and y."""
    out = []
    x = 0.0
    for a in lengths:
        c = (x, 0.0, x + a, w, z)
        if swap:
            c = (c[1], c[0], c[3], c[2], z)
        out.append(c)
        x += a
    return out


def constant_kernels(levels, rho_max=10.0):
    """`mom_refs.ConstantKernel` objects (F = 1, C_s = 0) for every kind and every pair
    z_m <= z_n of the given levels (their values do not matter where they are used)."""
    levels = sorted(levels)
    return {(kind, z_m, z_n): R.ConstantKernel(kind, z_m == z_n, rho_max)
            for kind in tables.KINDS for a, z_m in enumerate(levels) for z_n in levels[a:]}


def closed_form_kernels(z, k, rho_max=1.0):
    """The closed-form vacuum kernel objects of mom_refs, keyed for level z (their values do
    not matter where they are used for checks only)."""
    return {(kind, z, z): R.ClosedFormKernel(kind, k, rho_max) for kind in tables.KINDS}


# ========================================================================= fixtures


@pytest.fixture(scope="module")
def sp_kernels():
    """The SP tables of P6-2L-U (six tables), built once per module by `mesh_kernels`."""
    t0 = time.process_time()
    kern = mom.mesh_kernels(P6_2L_U, SP, OMEGA25, tau_tab=SP_TAU)
    log("build", "SP mesh_kernels P6-2L-U", cpu=time.process_time() - t0,
        nodes={str(k): t.nodes for k, t in kern.items()},
        rho_max={str(k): t.rho_max for k, t in kern.items()})
    return kern


def _fill(name, mesh, kern, **kw):
    t0 = time.process_time()
    res = mom.z_matrix(mesh, kern, SP, OMEGA25, **kw, engine="python")
    log("fill", name, cpu=time.process_time() - t0, n=len(mesh.rooftops),
        near=res.near_pairs, far=res.far_pairs, max_cell_d=res.max_cell_d)
    return res


@pytest.fixture(scope="module")
def p6_matrix(sp_kernels):
    return _fill("P6", P6, sp_kernels)


@pytest.fixture(scope="module")
def p6_2l_matrix(sp_kernels):
    return _fill("P6-2L", P6_2L, sp_kernels)


@pytest.fixture(scope="module")
def p6_2lu_matrix(sp_kernels):
    return _fill("P6-2L-U", P6_2L_U, sp_kernels, z_s=ZS_U)


# ============================================================================ AD-129


def gl_ohmic(mesh, i, j, z_cell, n=16):
    """sum_p Z_s(p) int_p T_i . T_j dS over the cells of S_i by an n-point Gauss-Legendre
    product rule of `mom.rooftop` values (exact for these polynomials)."""
    s, w = np.polynomial.legendre.leggauss(n)
    s = (s + 1.0) / 2.0
    w = w / 2.0
    total = 0j
    for cell in mesh.rooftops[i][:2]:
        x0, y0, x1, y1, _ = mesh.cells[cell]
        part = 0.0
        for sx, wx in zip(s, w):
            for sy, wy in zip(s, w):
                x = x0 + (x1 - x0) * sx
                y = y0 + (y1 - y0) * sy
                ti = mom.rooftop(mesh, i, x, y)
                tj = mom.rooftop(mesh, j, x, y)
                part += (x1 - x0) * wx * (y1 - y0) * wy * (ti[0] * tj[0] + ti[1] * tj[1])
        total += z_cell[cell] * part
    return total


@pytest.mark.parametrize("swap", [False, True], ids=["x", "y"])
def test_AD_129_closed_forms(swap):
    """AD-129 oracle: self term with equal and unequal cell lengths, collinear neighbours
    sharing one cell, against the closed forms (a_- + a_+) Z_s/(3 w), a_s Z_s/(6 w) and a
    16-point Gauss-Legendre product rule of `rooftop` values; a pair whose cells have different
    Z_s; rel 1e-13."""
    w = 0.6 * MM
    a1, a2, a3 = 1.5 * MM, 0.75 * MM, 1.1 * MM
    z0 = 0.02 + 0.01j
    cases = []
    equal = mom.Mesh(cell_row([a1, a1], w, swap=swap))
    cases.append(("self equal", equal, 0, 0, z0, 2 * a1 * z0 / (3 * w)))
    unequal = mom.Mesh(cell_row([a1, a2], w, swap=swap))
    cases.append(("self unequal", unequal, 0, 0, z0, (a1 + a2) * z0 / (3 * w)))
    row = mom.Mesh(cell_row([a1, a2, a3], w, swap=swap))
    assert [r[:2] for r in row.rooftops] == [(0, 1), (1, 2)]
    cases.append(("neighbours", row, 0, 1, z0, a2 * z0 / (6 * w)))
    cases.append(("neighbours reversed", row, 1, 0, z0, a2 * z0 / (6 * w)))
    z_per = [0.03 + 0.0j, 0.01 + 0.02j, 0.05 + 0.004j]
    cases.append(("self two Z_s", row, 1, 1, z_per, (z_per[1] * a2 + z_per[2] * a3) / (3 * w)))
    cases.append(("neighbours per cell", row, 0, 1, z_per, z_per[1] * a2 / (6 * w)))
    for name, mesh, i, j, z_s, closed in cases:
        got = mom.l_element(mesh, i, j, z_s=z_s)
        z_cell = z_s if isinstance(z_s, list) else [z_s] * len(mesh.cells)
        ref = gl_ohmic(mesh, i, j, z_cell)
        err_closed = rel(got, closed)
        err_gl = rel(got, ref)
        log("AD_129_closed_forms", f"{'y' if swap else 'x'} {name}", err_closed=err_closed,
            err_gl=err_gl, tol=REL_129)
        assert isinstance(got, complex)
        assert err_closed <= REL_129, (name, got, closed)
        assert err_gl <= REL_129, (name, got, ref)


def test_AD_129_zero():
    """AD-129: exactly 0 for disjoint, perpendicular (sharing a cell) and different-level
    pairs; with z_s = 0 everywhere (default, scalar and per cell) every element is 0."""
    a = 0.5 * MM
    disjoint = mom.Mesh([(0.0, 0.0, a, a, 0.0), (a, 0.0, 2 * a, a, 0.0),
                         (3 * a, 0.0, 4 * a, a, 0.0), (4 * a, 0.0, 5 * a, a, 0.0)])
    assert len(disjoint.rooftops) == 2
    corner = mom.Mesh([(0.0, 0.0, a, a, 0.0), (a, 0.0, 2 * a, a, 0.0),
                       (a, a, 2 * a, 2 * a, 0.0)])
    assert [r[2] for r in corner.rooftops] == ["x", "y"]
    assert set(corner.rooftops[0][:2]) & set(corner.rooftops[1][:2]) == {1}
    levels = mom.Mesh([(0.0, 0.0, a, a, Z_SP), (a, 0.0, 2 * a, a, Z_SP),
                       (0.0, 0.0, a, a, Z_SP2), (a, 0.0, 2 * a, a, Z_SP2)])
    assert len(levels.rooftops) == 2
    for name, mesh in (("disjoint", disjoint), ("perpendicular", corner),
                       ("levels", levels)):
        for i, j in ((0, 1), (1, 0)):
            got = mom.l_element(mesh, i, j, z_s=0.07 + 0.01j)
            assert got == 0 and isinstance(got, complex), (name, i, j, got)
    n = len(P6.rooftops)
    for i in range(n):
        for j in range(n):
            for z_s in (None, 0, 0.0, [0.0] * len(P6.cells), np.zeros(len(P6.cells))):
                got = (mom.l_element(P6, i, j) if z_s is None
                       else mom.l_element(P6, i, j, z_s=z_s))
                assert got == 0, (i, j, z_s, got)


def test_AD_129_z_s_checks():
    """Sec. 4.3: `l_element` and `z_matrix` with a scalar and with a per-cell `z_s` (list and
    NumPy array, NumPy scalars); wrong length, nan, inf, bool, a string, a 2-D array not of shape
    (2, cells), a list of two lists, a dict and Re < 0 raise ValueError (`z_matrix` before any
    kernel call: counting kernel objects); the default gives l_ij = 0."""
    mesh = mom.Mesh(cell_row([1.0 * MM, 1.5 * MM, 0.5 * MM], 0.7 * MM))
    n = len(mesh.cells)
    one = mom.l_element(mesh, 1, 1, z_s=0.04 + 0.01j)
    assert one == mom.l_element(mesh, 1, 1, z_s=[0.04 + 0.01j] * n)
    assert one == mom.l_element(mesh, 1, 1, z_s=np.full(n, 0.04 + 0.01j))
    assert one == mom.l_element(mesh, 1, 1, z_s=np.complex128(0.04 + 0.01j))
    assert mom.l_element(mesh, 0, 0, z_s=np.float64(0.5)) == mom.l_element(mesh, 0, 0, z_s=0.5)
    assert mom.l_element(mesh, 0, 1) == 0
    bad = [[0.1] * (n - 1), [0.1] * (n + 1), math.nan, math.inf, complex(0.1, math.nan),
           [0.1, math.inf, 0.1], True, np.bool_(False), [0.1, True, 0.1], -0.01,
           complex(-1e-3, 1.0), [0.1, 0.1, -0.1], "0.1", np.zeros((n, 1)), None, [[0.1]] * n,
           # per direction (AS-071b): an array (2, cells) only, every entry checked
           [[0.1] * n] * 2, [np.full(n, 0.1)] * 2, np.zeros((2, n + 1)), np.zeros((1, n)),
           np.zeros((3, n)), np.array([[0.1] * n, [0.1, -0.1, 0.1]]),
           np.array([[0.1] * n, [0.1, 0.1, math.nan]]), np.zeros((2, n), dtype=bool),
           {0.0: 0.1, 1.0: 0.1, 2.0: 0.1}]
    for z_s in bad:
        with pytest.raises(ValueError):
            mom.l_element(mesh, 0, 0, z_s=z_s)
    k = R.k0_of(OMEGA1)
    counting = {key: R.Counting(ker) for key, ker in closed_form_kernels(0.0, k).items()}
    for z_s in bad:
        with pytest.raises(ValueError):
            mom.z_matrix(mesh, counting, VAC, OMEGA1, z_s=z_s, engine="python")
    assert sum(c.calls for c in counting.values()) == 0
    kern = closed_form_kernels(0.0, k)
    base = mom.z_matrix(mesh, kern, VAC, OMEGA1, engine="python")
    zs = [0.02, 0.03 + 0.01j, 0.05]
    lossy = mom.z_matrix(mesh, kern, VAC, OMEGA1, z_s=zs, engine="python")
    for i in range(2):
        for j in range(2):
            assert lossy.matrix[i, j] == base.matrix[i, j] + mom.l_element(mesh, i, j, z_s=zs)


def _direction_mesh():
    """Nine unequal cells, 3 x 3: rooftops 0 to 5 along x, 6 to 11 along y."""
    return mom.Mesh(grid_cells([0.0, 1.5 * MM, 2.25 * MM, 3.35 * MM],
                               [0.0, 0.6 * MM, 1.0 * MM, 1.9 * MM], 0.0))


def test_AD_129_directions():
    """`z_s` as an array (2, cells) with two different rows (AS-071b): the rooftops along x take row
    0, those along y row 1, against the closed forms of AD-129, in `l_element` and in `z_matrix`."""
    mesh = _direction_mesh()
    dx, dy = (1.5 * MM, 0.75 * MM, 1.1 * MM), (0.6 * MM, 0.4 * MM, 0.9 * MM)
    along_x = [complex(0.01 * (k + 1), 0.003 * k) for k in range(9)]
    along_y = [complex(0.2 + 0.05 * k, 0.4 - 0.02 * k) for k in range(9)]
    z_s = np.array([along_x, along_y])
    closed = {}
    for j in range(3):  # row j: cells 3 j to 3 j + 2, rooftops 2 j and 2 j + 1 along x
        c, i = 3 * j, 2 * j
        for n in (0, 1):
            closed[i + n, i + n] = ((along_x[c + n] * dx[n] + along_x[c + n + 1] * dx[n + 1])
                                    / (3 * dy[j]))
        closed[i, i + 1] = along_x[c + 1] * dx[1] / (6 * dy[j])
    for k in range(3):  # column k: cells k, k + 3, k + 6, rooftops 6 + 2 k and 7 + 2 k along y
        i = 6 + 2 * k
        for n in (0, 1):
            c = k + 3 * n
            closed[i + n, i + n] = ((along_y[c] * dy[n] + along_y[c + 3] * dy[n + 1])
                                    / (3 * dx[k]))
        closed[i, i + 1] = along_y[k + 3] * dy[1] / (6 * dx[k])
    kern = closed_form_kernels(0.0, R.k0_of(OMEGA1))
    base = mom.z_matrix(mesh, kern, VAC, OMEGA1, engine="python").matrix
    lossy = mom.z_matrix(mesh, kern, VAC, OMEGA1, z_s=z_s, engine="python").matrix
    worst = 0.0
    for i in range(12):
        for j in range(12):
            got = mom.l_element(mesh, i, j, z_s=z_s)
            ref = closed.get((min(i, j), max(i, j)), 0.0)
            if ref == 0.0:
                assert got == 0.0, (i, j, got)
            else:
                worst = max(worst, rel(got, ref))
            assert lossy[i, j] == base[i, j] + got, (i, j)
    log("AD_129_directions", "3 x 3", worst=worst, tol=REL_129)
    assert worst <= REL_129


L_NUMBER = {
    (0, 0): (0.024999999999999994+0.012499999999999997j),
    (0, 1): (0.004166666666666665+0.0020833333333333324j),
    (1, 1): (0.020555555555555556+0.010277777777777778j),
    (2, 2): (0.03749999999999999+0.018749999999999996j),
    (2, 3): (0.006249999999999997+0.0031249999999999984j),
    (3, 3): (0.030833333333333327+0.015416666666666664j),
    (4, 4): (0.016666666666666666+0.008333333333333333j),
    (4, 5): (0.002777777777777777+0.0013888888888888885j),
    (5, 5): (0.013703703703703704+0.006851851851851852j),
    (6, 6): (0.0044444444444444444+0.0022222222222222222j),
    (6, 7): (0.0008888888888888889+0.00044444444444444447j),
    (7, 7): (0.0057777777777777775+0.0028888888888888888j),
    (8, 8): (0.008888888888888892+0.004444444444444446j),
    (8, 9): (0.0017777777777777785+0.0008888888888888893j),
    (9, 9): (0.011555555555555558+0.005777777777777779j),
    (10, 10): (0.00606060606060606+0.00303030303030303j),
    (10, 11): (0.001212121212121212+0.000606060606060606j),
    (11, 11): (0.007878787878787877+0.003939393939393939j),}
"""l_ij, i <= j, of `_direction_mesh` with z_s = 0.02 + 0.01j, printed (repr) by the code before
WP-12a (commit 4ace47a); all others are 0."""
Z_PER_CELL = [0.03, 0.01 + 0.02j, 0.05 + 0.004j, 0.07 + 0.01j, 0.011 + 0.013j, 0.023, 0.041 + 0.03j,
              0.017 + 0.001j, 0.029 + 0.037j]
L_PER_CELL = {
    (0, 0): (0.029166666666666667+0.00833333333333333j),
    (0, 1): (0.0020833333333333324+0.004166666666666665j),
    (1, 1): (0.03472222222222223+0.010777777777777775j),
    (2, 2): (0.09437499999999999+0.02062499999999999j),
    (2, 3): (0.003437499999999998+0.0040624999999999975j),
    (3, 3): (0.027958333333333328+0.008124999999999995j),
    (4, 4): (0.0275+0.016944444444444443j),
    (4, 5): (0.0023611111111111103+0.00013888888888888883j),
    (5, 5): (0.016537037037037038+0.015351851851851854j),
    (6, 6): (0.010222222222222223+0.0008888888888888889j),
    (6, 7): (0.0031111111111111114+0.00044444444444444447j),
    (7, 7): (0.014422222222222222+0.006888888888888888j),
    (8, 8): (0.004622222222222224+0.007644444444444447j),
    (8, 9): (0.0009777777777777781+0.001155555555555556j),
    (9, 9): (0.008755555555555558+0.002711111111111112j),
    (10, 10): (0.011878787878787876+0.0007272727272727271j),
    (10, 11): (0.0013939393939393935+0j),
    (11, 11): (0.010696969696969694+0.010090909090909088j),}
"""The same with one number per cell, `Z_PER_CELL`."""


def test_AD_129_number_unchanged():
    """l_ij for a number, a list per cell, and arrays with two equal rows: bit for bit the values
    printed before the direction came in, and equal to each other."""
    mesh = _direction_mesh()
    number = 0.02 + 0.01j
    for printed, given in (
            (L_NUMBER, (number, [number] * 9, np.full(9, number), np.full((2, 9), number))),
            (L_PER_CELL, (Z_PER_CELL, np.array(Z_PER_CELL), np.array([Z_PER_CELL] * 2)))):
        for z_s in given:
            for i in range(12):
                for j in range(12):
                    ref = printed.get((min(i, j), max(i, j)), 0.0)
                    assert mom.l_element(mesh, i, j, z_s=z_s) == ref, (i, j)


def test_AD_126_argument_checks():
    """Sec. 4, Sec. 4a (fix round S6): `z_matrix` refuses, before any kernel call (counting
    kernel objects on a two-level VAC mesh), a missing kernel for the cross-level pair (needed
    only after the same-level pairs), a kernel rho_max too short for a cross-level pair, a
    kernel of the wrong kind, and bad orders."""
    a = 0.5 * MM
    z_lo, z_hi = 0.0, 1.0 * MM
    mesh = mom.Mesh([(0.0, 0.0, a, a, z_lo), (a, 0.0, 2 * a, a, z_lo),
                     (0.0, 0.0, a, a, z_hi), (a, 0.0, 2 * a, a, z_hi)])
    assert len(mesh.rooftops) == 2
    reach = math.hypot(2 * a, a)

    cross_a, cross_v = ("g_a_xx", z_lo, z_hi), ("k_phi", z_lo, z_hi)
    full = constant_kernels((z_lo, z_hi))
    missing = {key: ker for key, ker in full.items() if key not in (cross_a, cross_v)}
    short = {**full, cross_v: R.ConstantKernel("k_phi", False, 0.5 * reach)}
    wrong = {**full, cross_a: R.ConstantKernel("k_phi", False, 10.0)}
    cases = [("missing cross kernel", missing, None), ("rho_max short", short, None),
             ("wrong kind", wrong, None), ("bad orders n_f", full, {"n_f": 0}),
             ("bad orders key", full, {"n_q": 4}), ("bad orders type", full, [("n_f", 4)])]
    good = mom.z_matrix(mesh, full, VAC, OMEGA1, engine="python")
    assert good.matrix.shape == (2, 2)
    for name, plain, orders in cases:
        kern = {key: R.Counting(ker) for key, ker in plain.items()}
        with pytest.raises(ValueError):
            mom.z_matrix(mesh, kern, VAC, OMEGA1, orders=orders, engine="python")
        calls = sum(c.calls for c in kern.values())
        log("AD_126_argument_checks", name, calls=calls)
        assert calls == 0, name


# ============================================================================ AD-130


@pytest.mark.parametrize("swap", [False, True], ids=["x", "y"])
def test_AD_130_uniform(swap):
    """AD-130 oracle: a uniform field E_0 along the function gives b_i = E_0 a (equal cells),
    E_0 (a_- + a_+)/2 (unequal); a uniform perpendicular field gives exactly 0; a field
    E_0 (x - x_c)/a linear about the common edge x_c gives |b| <= 1e-13 |E_0| a (equal cells)."""
    a, a2, w = 0.8 * MM, 1.3 * MM, 0.6 * MM
    e0 = 3.0 - 1.5j

    def along(value):
        return (0.0, value) if swap else (value, 0.0)

    def across(value):
        return (value, 0.0) if swap else (0.0, value)

    def coord(x, y):
        return y if swap else x

    equal = mom.Mesh(cell_row([a, a], w, z=0.2 * MM, swap=swap))
    unequal = mom.Mesh(cell_row([a, a2], w, z=0.2 * MM, swap=swap))
    seen = []

    def field(x, y, z):
        seen.append(z)
        return along(e0)

    got = mom.b_element(equal, 0, field)
    assert seen and all(z == 0.2 * MM and isinstance(z, float) for z in seen)
    assert len(seen) == 2 * mom.N_B ** 2
    assert got.settings == {}
    err = rel(got.value, e0 * a)
    log("AD_130_uniform", f"{'y' if swap else 'x'} equal", err=err, tol=REL_130)
    assert err <= REL_130
    got = mom.b_element(unequal, 0, lambda x, y, z: along(e0))
    err = rel(got.value, e0 * (a + a2) / 2)
    log("AD_130_uniform", f"{'y' if swap else 'x'} unequal", err=err, tol=REL_130)
    assert err <= REL_130
    for mesh in (equal, unequal):
        assert mom.b_element(mesh, 0, lambda x, y, z: across(e0)).value == 0
    got = mom.b_element(equal, 0, lambda x, y, z: along(e0 * (coord(x, y) - a) / a))
    bound = abs(got.value) / (abs(e0) * a)
    log("AD_130_uniform", f"{'y' if swap else 'x'} linear", ratio=bound, tol=REL_130)
    assert bound <= REL_130


def test_AD_130_order():
    """D99, D50: n_b given is used, on unequal cells a and 1.5 a with the field
    E_0 (x/a)^3 along the function (a quartic integrand): exact from n_b = 3 (rel 1e-13), not
    at n_b = 2 (rel error > 1e-3); against the closed form b = E_0 a (1/5 + (2.5^5/20 - 0.425)
    / 1.5); `settings` records n_b when it differs from N_B."""
    a, w = 0.8 * MM, 0.5 * MM
    e0 = 2.0 + 0.5j
    mesh = mom.Mesh(cell_row([a, 1.5 * a], w))
    # int_0^a (x/a)(x/a)^3 dx = a/5; int_a^2.5a ((2.5a - x)/(1.5a)) (x/a)^3 dx
    # = (a/1.5) [2.5 u^4/4 - u^5/5]_1^2.5 = (a/1.5)(2.5^5/20 - (2.5/4 - 1/5))
    closed = e0 * a * (1.0 / 5.0 + (2.5 ** 5 / 20.0 - (2.5 / 4.0 - 1.0 / 5.0)) / 1.5)

    def field(x, y, z):
        return (e0 * (x / a) ** 3, 0.0)

    for n_b in (2, 3, 4, mom.N_B, 9, None):
        res = mom.b_element(mesh, 0, field, n_b=n_b)
        err = rel(res.value, closed)
        log("AD_130_order", f"n_b={n_b}", err=err)
        if n_b == 2:
            assert err > ORDER_FAIL
        else:
            assert err <= REL_130, (n_b, err)
        want = {} if n_b in (None, mom.N_B) else {"n_b": n_b}
        assert res.settings == want


def test_AD_130_field_checks():
    """Sec. 4.3: `e_field` returning nan, inf, a wrong shape, a non-number, or not callable,
    raises ValueError; n_b not an integer >= 1 raises ValueError."""
    mesh = mom.Mesh(cell_row([1.0 * MM, 1.0 * MM], 0.5 * MM))
    bad_fields = [lambda x, y, z: (math.nan, 0.0), lambda x, y, z: (0.0, math.inf),
                  lambda x, y, z: (complex(1.0, math.nan), 0.0),
                  lambda x, y, z: (1.0, 0.0, 0.0), lambda x, y, z: 1.0,
                  lambda x, y, z: (1.0,), lambda x, y, z: "ab", lambda x, y, z: (None, 0.0),
                  lambda x, y, z: (True, 0.0), lambda x, y, z: np.array([1.0, np.nan])]
    for f in bad_fields:
        with pytest.raises(ValueError):
            mom.b_element(mesh, 0, f)

    calls = []

    def late_nan(x, y, z):
        calls.append(1)
        return (math.nan if len(calls) == 40 else 1.0, 0.0)

    with pytest.raises(ValueError, match="e_field"):
        mom.b_element(mesh, 0, late_nan)
    for f in (None, 1.0, (1.0, 0.0)):
        with pytest.raises(ValueError):
            mom.b_element(mesh, 0, f)
    for n_b in (0, -1, 1.5, True, "3"):
        with pytest.raises(ValueError):
            mom.b_element(mesh, 0, lambda x, y, z: (1.0, 0.0), n_b=n_b)
    assert mom.b_element(mesh, 0, lambda x, y, z: np.array([1.0, 0.0])).value != 0


def test_AD_130_overflow():
    """Sec. 4a (fix round C3): finite node values whose sum overflows (two 2 m cells, E_x =
    1e308 V/m everywhere, b = E_0 a = 2e308) raise ValueError after the sum; at 1e307 the same
    call gives b = E_0 a (rel 1e-13)."""
    mesh = mom.Mesh(cell_row([2.0, 2.0], 2.0))
    with pytest.raises(ValueError, match="b_i"):
        mom.b_element(mesh, 0, lambda x, y, z: (1.0e308, 0.0))
    got = mom.b_element(mesh, 0, lambda x, y, z: (1.0e307, 0.0)).value
    assert rel(got, 2.0e307) <= REL_130


# =========================================================================== AD-145b


def box_distance(xa0, ya0, xa1, ya1, xb0, yb0, xb1, yb1):
    """The distance of the farthest corners of two boxes, written out by hand."""
    return math.hypot(max(xa1 - xb0, xb1 - xa0), max(ya1 - yb0, yb1 - ya0))


def test_AD_145b_keys(monkeypatch):
    """AD-145b oracle on P6 and P6-2L (VAC, coarse tau_tab): exactly the keys of Sec. 5.5
    step 1 in the order same-level first, same_level as z_m == z_n, z_m, z_n, rho_max the
    corner distance of the bounding boxes (by hand; rel 1e-15), the settings passed through
    (D50; c_retry to the two-level tables only); option names checked before the first
    table."""
    top = (0.0, 0.0, 3 * H, 2 * H)
    low = (0.0, 0.0, 2 * H, H)
    t0 = time.process_time()
    one = mom.mesh_kernels(P6, VAC, OMEGA25, tau_tab=VAC_TAU)
    two = mom.mesh_kernels(P6_2L, VAC, OMEGA25, tau_tab=VAC_TAU, c_retry=1.0e5)
    log("AD_145b_keys", "build", cpu=time.process_time() - t0)
    assert list(one) == [("g_a_xx", Z_SP, Z_SP), ("k_phi", Z_SP, Z_SP)]
    assert list(two) == [("g_a_xx", Z_SP2, Z_SP2), ("k_phi", Z_SP2, Z_SP2),
                         ("g_a_xx", Z_SP, Z_SP), ("k_phi", Z_SP, Z_SP),
                         ("g_a_xx", Z_SP2, Z_SP), ("k_phi", Z_SP2, Z_SP)]
    hand = {(Z_SP, Z_SP): box_distance(*top, *top), (Z_SP2, Z_SP2): box_distance(*low, *low),
            (Z_SP2, Z_SP): box_distance(*low, *top)}
    assert hand[(Z_SP2, Z_SP)] != hand[(Z_SP2, Z_SP2)]
    for result in (one, two):
        for (kind, z_m, z_n), table in result.items():
            assert isinstance(table, tables.KernelTable)
            assert (table.kind, table.z_m, table.z_n) == (kind, z_m, z_n)
            assert table.same_level is (z_m == z_n)
            err = rel(table.rho_max, hand[(z_m, z_n)])
            log("AD_145b_keys", f"{kind} ({z_m}|{z_n})", err=err, tol=REL_145B)
            assert err <= REL_145B
            want = {"tau_tab": VAC_TAU}
            if result is two and z_m != z_n:
                want["c_retry"] = 1.0e5
            assert table.settings == want
    assert mom.mesh_kernels(mom.Mesh([(0.0, 0.0, H, H, 0.0)]), VAC, OMEGA25) == {}
    # WP-09a-2 Sec. 6.2: P6 plus one lone cell on level Z_SP2 (no rooftop there): the levels
    # with an inner edge only, so exactly the keys of `one`
    lone = mom.mesh_kernels(mom.Mesh(P6_CELLS + [(0.0, 0.0, H, H, Z_SP2)]), VAC, OMEGA25,
                            tau_tab=VAC_TAU)
    assert list(lone) == [("g_a_xx", Z_SP, Z_SP), ("k_phi", Z_SP, Z_SP)]
    # fix round S1: a lower patch that sticks out of the upper box (2H ... 4H, -H ... 0), so
    # that the two-level rho_max (5H) differs from both same-level values
    out = (2 * H, -H, 4 * H, 0.0)
    shifted = mom.Mesh(P6_CELLS + grid_cells((2 * H, 3 * H, 4 * H), (-H, 0.0), Z_SP2))
    hand_out = {(Z_SP, Z_SP): box_distance(*top, *top),
                (Z_SP2, Z_SP2): box_distance(*out, *out),
                (Z_SP2, Z_SP): box_distance(*out, *top)}
    assert hand_out[(Z_SP2, Z_SP)] not in (hand_out[(Z_SP, Z_SP)], hand_out[(Z_SP2, Z_SP2)])
    t0 = time.process_time()
    three = mom.mesh_kernels(shifted, VAC, OMEGA25, tau_tab=VAC_TAU)
    log("AD_145b_keys", "build shifted", cpu=time.process_time() - t0)
    assert list(three) == list(two)
    for (kind, z_m, z_n), table in three.items():
        err = rel(table.rho_max, hand_out[(z_m, z_n)])
        log("AD_145b_keys", f"shifted {kind} ({z_m}|{z_n})", err=err, tol=REL_145B)
        assert err <= REL_145B

    calls = []

    def counting_table(*args, **kwargs):
        calls.append(args)
        raise AssertionError("kernel_table called")

    monkeypatch.setattr(tables, "kernel_table", counting_table)
    monkeypatch.setattr(tables, "_kernel_tables", counting_table)
    for mesh, opts in ((P6, {"c_retry": 1.0e5}), (P6, {"foo": 1}), (P6_2L, {"tau": 1e-3}),
                       (P6_2L, {"tau_tab": 1e-3, "zeta": 0.0})):
        with pytest.raises(ValueError):
            mom.mesh_kernels(mesh, VAC, OMEGA25, **opts)
    for args in ((P6, VAC, 0.0), (P6, VAC, math.nan), (P6, "stack", OMEGA25),
                 ("mesh", VAC, OMEGA25), (P6, SP, OMEGA25 * 1j)):
        with pytest.raises(ValueError):
            mom.mesh_kernels(*args)
    on_pec = mom.Mesh([(0.0, 0.0, H, H, 0.0), (H, 0.0, 2 * H, H, 0.0)])
    with pytest.raises(ValueError):
        mom.mesh_kernels(on_pec, SP, OMEGA25)
    assert calls == []


def test_AD_145b_options():
    """AD-145b oracle (i), Sec. 4.3.3 / WP-08c-1 Sec. 13.1: the table options given to
    `mesh_kernels` (each different from its `tables` default) reach both tables of a level
    pair, recorded in `settings` (D50) and equal to `tables.kernel_table` with the same
    options, every field (D119 (i); not independent: checks the option pass-through)."""
    opts = {"tau_tab": VAC_TAU, "n_max": 32, "c_n": 1.0e-10, "max_split": 10}
    t0 = time.process_time()
    result = mom.mesh_kernels(P6, VAC, OMEGA25, **opts)
    log("AD_145b_options", "build", cpu=time.process_time() - t0)
    assert list(result) == [("g_a_xx", Z_SP, Z_SP), ("k_phi", Z_SP, Z_SP)]
    for (kind, z_m, z_n), table in result.items():
        assert table.settings == opts
        want = tables.kernel_table(kind, VAC, OMEGA25, z_m, z_n, table.rho_max, **opts)
        assert table == want


# ============================================================= AD-145b sharing (WP-08c-1)

# WP-08c-1 Sec. 6.2 b: the tables of mom.mesh_kernels(P6_2L, SP, OMEGA25, tau_tab=1e-5) as
# printed at the base commit e8802a8 (design/top-level) before any change to pymom/, by the
# throwaway script (not published). Per key: "ints" = (len(intervals),
# driver_calls, max_depth_reached, floor_intervals, depth_limit_intervals); "regular" =
# regular(rho) at rho_max (0, 1, 2, 3, 5, 8, 13, 21, 34)/34. Kept, not reprinted, by WP-08g
# (Q356 (a), D133 (i)): "ints", "accuracy" and "max_node_error" are of the parabola tables and
# are no longer compared ("accuracy" enters the bound as acc_ref).
REFS_B = {
    ('g_a_xx', 0.0004, 0.0004): {
        "ints": (15, 61, 1, 0, 0),
        "c_s": (0.5+0j),
        "max_node_error": 9.498679874693913e-10,
        "accuracy": 1.0300000000000001e-05,
        "regular": (
            complex(-99.1686475831584, -0.006839650858106302),
            complex(-99.09719362623636, -0.006534865185802707),
            complex(-98.86355158979683, -0.006243751597696721),
            complex(-98.46772147383987, -0.005966310093788339),
            complex(-97.20107776214664, -0.005452117409019997),
            complex(-94.29534473600816, -0.004777242417816777),
            complex(-87.57692166008142, -0.0038831408770268775),
            complex(-75.19456113751491, -0.0029188499870650315),
            complex(-57.82287665618688, -0.0020914572064629116),
        ),
    },
    ('k_phi', 0.0004, 0.0004): {
        "ints": (15, 61, 1, 0, 0),
        "c_s": (0.11516130874839005+0.002303226174967801j),
        "max_node_error": 2.1856856268364917e-10,
        "accuracy": 1.0300000000000001e-05,
        "regular": (
            complex(-18.3392768142754, -0.4069735622851235),
            complex(-18.332622428087802, -0.4066756733990592),
            complex(-18.306607104502547, -0.4058202186428057),
            complex(-18.261230843519634, -0.40440719801636316),
            complex(-18.113499722325173, -0.39994567538680675),
            complex(-17.76687953137621, -0.38974952188562956),
            complex(-16.934737005088117, -0.3660238207712811),
            complex(-15.27667488531417, -0.3212291155347084),
            complex(-12.586233708662505, -0.25493628621918657),
        ),
    },
    ('g_a_xx', 0.0008, 0.0008): {
        "ints": (15, 61, 1, 0, 0),
        "c_s": (0.5+0j),
        "max_node_error": 1.9190908512969643e-10,
        "accuracy": 1.0300000000000001e-05,
        "regular": (
            complex(-49.38163331333977, -0.009573152006985068),
            complex(-49.36891908473944, -0.009327002222858705),
            complex(-49.30239542424285, -0.009091107947557282),
            complex(-49.182062331850034, -0.0088654691810808),
            complex(-48.78247702243567, -0.008444769722455888),
            complex(-47.826233459067865, -0.007887024330620713),
            complex(-45.476406770670096, -0.007136513212968949),
            complex(-40.67799249827735, -0.00631199359189735),
            complex(-32.92117217508313, -0.0055990690523509724),
        ),
    },
    ('k_phi', 0.0008, 0.0008): {
        "ints": (18, 73, 2, 0, 0),
        "c_s": (0.1872164522688163+0.003043143830886378j),
        "max_node_error": 2.1525445408007654e-10,
        "accuracy": 1.0300000000000001e-05,
        "regular": (
            complex(-23.54948434986414, -0.3303656836323194),
            complex(-23.537034627747985, -0.3302020145855604),
            complex(-23.494156187145894, -0.3296420006559019),
            complex(-23.420849028057862, -0.32868564184334353),
            complex(-23.184446744970984, -0.3256027958434953),
            complex(-22.629495849688126, -0.31835775762114427),
            complex(-21.286665859113768, -0.300765372102693),
            complex(-18.599199760803515, -0.26522897928554445),
            complex(-14.415229033130153, -0.2086833007786455),
        ),
    },
    ('g_a_xx', 0.0004, 0.0008): {
        "ints": (55, 221, 3, 0, 0),
        "c_s": 0.0,
        "max_node_error": 6.530077087778657e-11,
        "accuracy": 1.0300000000000001e-05,
        "regular": (
            complex(132.84245880927304, -0.005730646758033647),
            complex(131.18147428761262, -0.0057136121582254465),
            complex(126.45407067853407, -0.005663918972819713),
            complex(119.32945980647122, -0.005585442378049551),
            complex(101.26792089040121, -0.005364449644069814),
            complex(74.136422156944, -0.0049557366837014415),
            complex(42.48431689516904, -0.004295722170051636),
            complex(18.739612152082564, -0.00354768906408473),
            complex(6.402079581455358, -0.0029500207711985024),
        ),
    },
    ('k_phi', 0.0004, 0.0008): {
        "ints": (62, 249, 3, 0, 0),
        "c_s": 0.0,
        "max_node_error": 2.4334116207590784e-11,
        "accuracy": 1.0300000000000001e-05,
        "regular": (
            complex(47.452620211410846, 0.7947688522606179),
            complex(46.8326966586226, 0.7846788125901782),
            complex(45.068594023444405, 0.755963442201284),
            complex(42.41083293769538, 0.7126940804358832),
            complex(35.67927213733582, 0.6030507315105315),
            complex(25.59353732748765, 0.43854992738391524),
            complex(13.920590076921135, 0.24733797799998555),
            complex(5.395372737272896, 0.1055884022887393),
            complex(1.350815375912893, 0.03479595205582015),
        ),
    },
}
REFS_B_POINTS = (0, 1, 2, 3, 5, 8, 13, 21, 34)
"""The nine points of REFS_B, in units of rho_max/34."""


def counted(counts, name, original):
    """`original` wrapped (functools.wraps) so that each call adds 1 to counts[name]; the
    result is passed on unchanged."""

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        counts[name] += 1
        return original(*args, **kwargs)

    return wrapper


@pytest.fixture(scope="module")
def shared_2l():
    """mesh_kernels(P6_2L, SP, OMEGA25, tau_tab=TAU_SHARED, engine="python": only the Python way
    shares; WP-10d-1), built once per module, with
    `greens.regular_g_a_xx` and `greens.g_a_xx` wrapped by counters (they only count).
    Returns (tables, counts, cpu seconds)."""
    counts = {"regular_g_a_xx": 0, "g_a_xx": 0}
    with pytest.MonkeyPatch.context() as mp:
        for name in counts:
            mp.setattr(greens, name, counted(counts, name, getattr(greens, name)))
        t0 = time.process_time()
        kern = mom.mesh_kernels(P6_2L, SP, OMEGA25, tau_tab=TAU_SHARED, engine="python")
        cpu = time.process_time() - t0
    return kern, dict(counts), cpu


def test_AD_145b_shared(shared_2l):
    """AD-145b oracle (ii), D119 (i): the tables of a level pair built together (`mesh_kernels`
    through `tables._kernel_tables`) equal, every field (`==`), the `kernel_table` calls alone
    with the same arguments. Every G^A_xx rho of this case is a K^Phi rho, so no G^A_xx kernel
    function is called alone during the build. Since WP-08g the two kinds of this case sample
    the same rho; the guard that one K^Phi table samples rho the G^A_xx table does not is in
    `test_AD_145b_path_cache_tables` (case c)."""
    together, counts, cpu_together = shared_2l
    assert list(together) == [("g_a_xx", Z_SP2, Z_SP2), ("k_phi", Z_SP2, Z_SP2),
                              ("g_a_xx", Z_SP, Z_SP), ("k_phi", Z_SP, Z_SP),
                              ("g_a_xx", Z_SP2, Z_SP), ("k_phi", Z_SP2, Z_SP)]
    t0 = time.process_time()
    alone = {(kind, z_m, z_n): tables.kernel_table(kind, SP, OMEGA25, z_m, z_n, table.rho_max,
                                                   tau_tab=TAU_SHARED, engine="python")
             for (kind, z_m, z_n), table in together.items()}
    cpu_alone = time.process_time() - t0
    log("AD_145b_shared", "build", cpu_together=cpu_together, cpu_alone=cpu_alone,
        driver_calls={str(k): t.driver_calls for k, t in together.items()}, alone_calls=counts)
    for key, table in together.items():
        assert table == alone[key], key
    assert counts == {"regular_g_a_xx": 0, "g_a_xx": 0}


def literal_deviation(table, ref, rho_max, at_zero=None):
    """D133 (i): the table's `regular` at the nine points rho_max k/34 (REFS_B_POINTS) against
    a literal printed before WP-08g. At rho > 0 the bound is (acc_new + acc_ref) |K_ref| +
    REL_BESSEL max |ref regular|, |K_ref| = |C_s/(2 pi rho) + F_ref| for one level (C_s of the
    literal) and |F_ref| for two levels; at rho = 0 for one level REL_BESSEL max |ref regular|
    (the same driver call) or `at_zero` if given, for two levels the bound of rho > 0. Returns the
    largest |F_new - F_ref| / bound over the points."""
    size = max(abs(w) for w in ref["regular"])
    worst = 0.0
    for k, f_ref in zip(REFS_B_POINTS, ref["regular"]):
        rho = rho_max * k / 34
        f_new = table.regular(rho)
        if table.same_level and rho == 0.0:
            bound = REL_BESSEL * size if at_zero is None else at_zero
        else:
            k_ref = f_ref + (ref["c_s"] / (2.0 * math.pi * rho) if table.same_level else 0.0)
            bound = (table.accuracy + ref["accuracy"]) * abs(k_ref) + REL_BESSEL * size
        worst = max(worst, abs(f_new - f_ref) / bound if bound > 0.0 else
                    (0.0 if f_new == f_ref else math.inf))
    return worst


def test_AD_145b_unchanged(shared_2l):
    """AD-145b oracle (ii), D119 (ii), D133 (i): the tables built together against the values
    printed before WP-08g (REFS_B, kept, not reprinted): c_s `==`; the nine `regular` values
    within the D133 (i) bound (`literal_deviation`, logged as a fraction of the bound), at rho = 0
    of one level within 2 `max_node_error` of the table since WP-10d-1 (D171). The
    integer report fields, accuracy and max_node_error of the literals are not compared since
    WP-08g (the nodes differ)."""
    together, _, _ = shared_2l
    assert list(together) == list(REFS_B)
    for key, table in together.items():
        ref = REFS_B[key]
        of_bound = literal_deviation(table, ref, table.rho_max, 2.0 * table.max_node_error)
        log("AD_145b_unchanged", str(key), of_bound=of_bound, c_s_equal=table.c_s == ref["c_s"],
            driver_calls=table.driver_calls, ref_driver_calls=ref["ints"][1],
            accuracy=table.accuracy, ref_accuracy=ref["accuracy"])
        assert table.c_s == ref["c_s"], key
        assert of_bound <= 1.0, (key, of_bound)


def kernel_counts(monkeypatch):
    """Counters around `kernels.v_i`, `kernels._v_i_pair`, `kernels.spectral_kernels` and
    `kernels.g_a_vv_spectral` (monkeypatch; the kernel functions look up both names, `v_i` and
    `_v_i_pair`, in `pymom.kernels`, so those names are wrapped, not the ones of `pymom.tl`)."""
    counts = {"v_i": 0, "_v_i_pair": 0, "spectral_kernels": 0, "g_a_vv_spectral": 0}
    for name in counts:
        monkeypatch.setattr(kernels, name, counted(counts, name, getattr(kernels, name)))
    return counts


def test_AD_145b_pair(monkeypatch):
    """D119 (iii), AA-050a: the pair of driver results at one rho equals (`==`, every field of
    `S0Result`) the two single calls, same level (`_regular_pair`, each with its own C_s) and
    two levels (`_space_pair`, zeta and retry). At rho = 3 mm, same level, V_i^h is not
    recomputed: the pair evaluates G~^A_vv alone at no node, and the two single calls make more
    `v_i` calls than the pair by exactly the G^A_xx node count. Miss path: at rho = 30 mm,
    (0.4 | 0.8) mm, the G^A_xx call needs nodes the K^Phi call stopped before; they are
    evaluated alone and the pair still equals the single calls."""
    for rho in (0.0, 1e-3, 3e-3, 3e-2):
        assert greens._regular_pair(SP, OMEGA25, rho, Z_SP) == (
            greens.regular_g_a_xx(SP, OMEGA25, rho, Z_SP),
            greens.regular_k_phi(SP, OMEGA25, rho, Z_SP)), rho
    for rho in (0.0, 1e-3, 3e-2):
        assert greens._space_pair(SP, OMEGA25, rho, Z_SP2, Z_SP) == (
            greens.g_a_xx(SP, OMEGA25, rho, Z_SP2, Z_SP),
            greens.k_phi(SP, OMEGA25, rho, Z_SP2, Z_SP)), rho

    counts = kernel_counts(monkeypatch)
    pair = greens._regular_pair(SP, OMEGA25, 3e-3, Z_SP)
    in_pair = dict(counts)
    for name in counts:
        counts[name] = 0
    single = (greens.regular_g_a_xx(SP, OMEGA25, 3e-3, Z_SP),
              greens.regular_k_phi(SP, OMEGA25, 3e-3, Z_SP))
    in_single = dict(counts)
    log("AD_145b_pair", "same level 3 mm", pair=in_pair, single=in_single)
    assert pair == single
    assert in_pair["spectral_kernels"] > 0
    assert in_pair["_v_i_pair"] == in_pair["spectral_kernels"]
    assert in_pair["v_i"] == in_pair["g_a_vv_spectral"]
    assert in_pair["g_a_vv_spectral"] == 0
    g_nodes = in_single["g_a_vv_spectral"]  # one G~^A_vv evaluation per node of the G^A_xx call
    assert g_nodes > 0
    assert in_single["v_i"] - in_pair["v_i"] == g_nodes

    for name in counts:
        counts[name] = 0
    pair = greens._space_pair(SP, OMEGA25, 3e-2, Z_SP2, Z_SP)
    in_pair = dict(counts)
    log("AD_145b_pair", "two levels 30 mm (miss)", pair=in_pair)
    assert in_pair["g_a_vv_spectral"] > 0
    assert in_pair["_v_i_pair"] == in_pair["spectral_kernels"]
    assert in_pair["v_i"] == in_pair["g_a_vv_spectral"]
    assert pair == (greens.g_a_xx(SP, OMEGA25, 3e-2, Z_SP2, Z_SP),
                    greens.k_phi(SP, OMEGA25, 3e-2, Z_SP2, Z_SP))


def test_AD_145b_pair_fallback(monkeypatch):
    """mom-assembly.md Sec. 5.5 "Sharing", D119 (i): a G^A_xx failure in the pair is held
    back. With a nan G~^A_vv from the pair helper, (1) `_regular_pair` returns (None, res_k),
    res_k equal to `regular_k_phi`; (2) `_kernel_tables` returns two tables equal to the two
    `kernel_table` calls, the G^A_xx table computing every rho alone (`regular_g_a_xx` called
    once per its driver call); all with engine "python" (WP-10d-1)."""
    original = kernels.spectral_kernels

    @functools.wraps(original)
    def nan_g(*args, **kwargs):
        _, k = original(*args, **kwargs)
        return complex("nan"), k

    monkeypatch.setattr(kernels, "spectral_kernels", nan_g)
    res_g, res_k = greens._regular_pair(SP, OMEGA25, 3e-3, Z_SP)
    assert res_g is None
    assert res_k == greens.regular_k_phi(SP, OMEGA25, 3e-3, Z_SP)

    rho_max = 2.0 * MM
    counts = {"regular_g_a_xx": 0}
    monkeypatch.setattr(greens, "regular_g_a_xx",
                        counted(counts, "regular_g_a_xx", greens.regular_g_a_xx))
    options = {"tau_tab": TAU_FALLBACK, "engine": "python"}
    g_table, k_table = tables._kernel_tables(SP, OMEGA25, Z_SP, Z_SP, rho_max, **options)
    calls = counts["regular_g_a_xx"]
    log("AD_145b_pair_fallback", "tables", regular_g_a_xx_calls=calls,
        driver_calls=(g_table.driver_calls, k_table.driver_calls))
    assert calls == g_table.driver_calls > 0
    assert g_table == tables.kernel_table("g_a_xx", SP, OMEGA25, Z_SP, Z_SP, rho_max, **options)
    assert k_table == tables.kernel_table("k_phi", SP, OMEGA25, Z_SP, Z_SP, rho_max, **options)


# ======================================================= AD-145b path values (WP-08c-2)

# WP-08c-2 Sec. 6.2 b (v): the tables of case c (`tables._kernel_tables(SP, OMEGA25, z_m, z_n,
# RHO_CACHE, tau_tab=TAU_CACHE)`) as printed at the base commit d98152b (design/top-level)
# before any change to pymom/, by the throwaway script
# (not published). Keys and fields as REFS_B: "ints" = (len(intervals),
# driver_calls, max_depth_reached, floor_intervals, depth_limit_intervals); "regular" =
# regular(rho) at RHO_CACHE (0, 1, 2, 3, 5, 8, 13, 21, 34)/34. Kept, not reprinted, by WP-08g,
# judged as REFS_B (D133 (i)).
REFS_C = {
    ('g_a_xx', 0.0008, 0.0008): {
        "ints": (86, 345, 4, 0, 0),
        "c_s": (0.5+0j),
        "max_node_error": 1.9996416836437686e-10,
        "accuracy": 0.00103,
        "regular": (
            complex(-49.38163331333977, -0.009573152006985068),
            complex(-33.31390357944937, -0.00562446929216272),
            complex(-20.49116080419088, -0.005057807377583203),
            complex(-14.361114676431392, -0.004926001268320024),
            complex(-8.85852743271201, -0.004813229374015276),
            complex(-5.592163921909213, -0.004642899107379683),
            complex(-3.4562551795758094, -0.0042300347484375625),
            complex(-2.1444263543371522, -0.0032857677219576714),
            complex(-1.3267685817177988, -0.0014864446868564666),
        ),
    },
    ('k_phi', 0.0008, 0.0008): {
        "ints": (96, 385, 6, 0, 0),
        "c_s": (0.1872164522688163+0.003043143830886378j),
        "max_node_error": 4.857730802656803e-11,
        "accuracy": 0.00103,
        "regular": (
            complex(-23.54948434986414, -0.3303656836323194),
            complex(-14.621318561185385, -0.2115154167357986),
            complex(-8.293117715223643, -0.12137231171756416),
            complex(-5.613006643121782, -0.08062678400175502),
            complex(-3.384576362377935, -0.045767213383648045),
            complex(-2.1167419232738833, -0.02604320058629761),
            complex(-1.3005384889504514, -0.014239280674284925),
            complex(-0.8019598997050753, -0.008981742534307316),
            complex(-0.493722713372482, -0.00833945345565105),
        ),
    },
    ('g_a_xx', 0.0004, 0.0008): {
        "ints": (47, 189, 6, 0, 0),
        "c_s": 0.0,
        "max_node_error": 3.915672422935899e-11,
        "accuracy": 0.00103,
        "regular": (
            complex(132.84245880927304, -0.005730646758033647),
            complex(6.743735277348103, -0.002970730316693768),
            complex(1.0798297172760059, -0.0025553747594961548),
            complex(0.3434654693161993, -0.0024723998933669808),
            complex(0.08085718368166614, -0.0024103154015267334),
            complex(0.02237480434944612, -0.002323898919226649),
            complex(0.00626720186685375, -0.0021169799595669907),
            complex(0.0014524510787826941, -0.0016443763995101371),
            complex(-0.00023877576419507638, -0.0007439125306875093),
        ),
    },
    ('k_phi', 0.0004, 0.0008): {
        "ints": (47, 189, 6, 0, 0),
        "c_s": 0.0,
        "max_node_error": 1.4545398669573298e-11,
        "accuracy": 0.00103,
        "regular": (
            complex(47.452620211410846, 0.7947688522606179),
            complex(1.4509812803656825, 0.03666561036480537),
            complex(0.0857802876181563, 0.008185164030553471),
            complex(0.008466494126759148, 0.0054622770990433184),
            complex(-0.0037916609297666093, 0.0045674831326507),
            complex(-0.003080528845134504, 0.004135391073700916),
            complex(-0.0008614036622061341, 0.003438953101389982),
            complex(0.0010363021656628166, 0.002045702012381725),
            complex(0.0014432690500850495, -0.0001336690086020014),
        ),
    },
}

PATH_CACHE_COUNTS = {
    (Z_SP, Z_SP): {("spectral_kernels", "complex"): 2688, ("g_a_vv_spectral", "complex"): 0,
                   ("spectral_kernels", "float"): 23963, ("g_a_vv_spectral", "float"): 16},
    (Z_SP2, Z_SP): {("spectral_kernels", "complex"): 2688, ("g_a_vv_spectral", "complex"): 3072,
                    ("spectral_kernels", "float"): 31520, ("g_a_vv_spectral", "float"): 5568},
}
"""TLGF evaluations of one build of case c by kernel and k_rho type (WP-08c-2 Sec. 6.2 b
(ii)), reprinted from the WP-08g build (Chebyshev K tables; D133 (iii), not judged by a bound;
the WP-08c-2 values were 9216, 9984, 131595, 16736 and 2496, 6144, 62160, 11168)."""


def typed_counts(monkeypatch):
    """Counters around `kernels.spectral_kernels` and `kernels.g_a_vv_spectral` (monkeypatch)
    by the type of the k_rho argument: n[(name, "complex")] (path nodes), n[(name, "float")]
    (tail nodes). The result is passed on unchanged."""
    n = collections.Counter()
    for name in ("spectral_kernels", "g_a_vv_spectral"):
        original = getattr(kernels, name)

        def wrapper(stack, omega, krho, z, zp, _name=name, _original=original):
            n[(_name, type(krho).__name__)] += 1
            return _original(stack, omega, krho, z, zp)

        monkeypatch.setattr(kernels, name, functools.wraps(original)(wrapper))
    return n


def test_AD_145b_path_cache_pair(monkeypatch):
    """AD-145b oracle (iii), D121 (i) (WP-08c-2 Sec. 6.2 a): the pair calls with one cache over
    a rho sequence equal (`==`) the single calls; at a rho whose path nodes are kept, no
    kernel is evaluated at a path node; only the nodes of a rho whose path used h = k0 enter
    (rho = 5e-2 m: h = c_h/rho), and they enter after both calls; tail nodes as without the
    cache. (iii): nodes also enter when the G^A_xx call raised (nan G~^A_vv)."""
    n = typed_counts(monkeypatch)

    def run(call, rhos, expected_complex):
        cache = {}
        for rho, want_complex in zip(rhos, expected_complex):
            n.clear()
            res = call(rho, cache)
            with_cache = dict(n)
            n.clear()
            call(rho, None)
            without = dict(n)
            single = call(rho, "single")
            log("AD_145b_path_cache_pair", f"{call.__name__} rho={rho!r}", with_cache=str(
                with_cache), without=str(without), len_cache=len(cache))
            assert res == single, rho
            assert with_cache.get(("spectral_kernels", "complex"), 0) == want_complex, rho
            assert with_cache.get(("g_a_vv_spectral", "complex"), 0) == 0, rho
            for key in (("spectral_kernels", "float"), ("g_a_vv_spectral", "float")):
                assert with_cache.get(key, 0) == without.get(key, 0), (rho, key)
            assert len(cache) == 192, rho
            assert all(type(key) is complex for key in cache), rho

    def same(rho, cache):
        if cache == "single":
            return (greens.regular_g_a_xx(SP, OMEGA25, rho, Z_SP),
                    greens.regular_k_phi(SP, OMEGA25, rho, Z_SP))
        return greens._regular_pair(SP, OMEGA25, rho, Z_SP, path_cache=cache)

    def two(rho, cache):
        if cache == "single":
            return (greens.g_a_xx(SP, OMEGA25, rho, Z_SP2, Z_SP),
                    greens.k_phi(SP, OMEGA25, rho, Z_SP2, Z_SP))
        return greens._space_pair(SP, OMEGA25, rho, Z_SP2, Z_SP, path_cache=cache)

    run(same, (1e-3, 3e-3, 5e-2, 3e-3), (192, 0, 192, 0))
    run(two, (1e-3, 3e-3, 5e-2), (192, 0, 192))

    # (iii) the G^A_xx call raises (held back): the nodes of the K^Phi call still enter.
    original = kernels.spectral_kernels

    @functools.wraps(original)
    def nan_g(*args, **kwargs):
        _, k = original(*args, **kwargs)
        return complex("nan"), k

    monkeypatch.setattr(kernels, "spectral_kernels", nan_g)
    cache = {}
    n.clear()
    res_g, _ = greens._regular_pair(SP, OMEGA25, 1e-3, Z_SP, path_cache=cache)
    log("AD_145b_path_cache_pair", "nan G, rho=1e-3", counts=str(dict(n)), len_cache=len(cache))
    assert res_g is None
    assert len(cache) == 192


def test_AD_145b_path_cache_tables(monkeypatch):
    """AD-145b oracle (iii), D121 (i), (ii) (WP-08c-2 Sec. 6.2 b), case c: the tables built
    together with the path cache equal the tables alone (every field) and the literals REFS_C
    printed before WP-08g (c_s `==`, values within the D133 (i) bound, `literal_deviation`);
    the kernel evaluation counts of the build are those of PATH_CACHE_COUNTS (reprinted from
    the WP-08g build, D133 (iii)); every pair call of one build gets the same dict, each level
    pair and each build a new one, with 192 complex keys at the end, as many pair calls as the
    K^Phi table has driver calls; a second build counts the same. Engine "python": the C++ has no
    path cache (WP-10d-1)."""
    n = typed_counts(monkeypatch)
    seen = []
    for name in ("_regular_pair", "_space_pair"):
        original = getattr(greens, name)

        def wrapper(*args, _original=original, **kwargs):
            seen.append(kwargs["path_cache"])
            return _original(*args, **kwargs)

        monkeypatch.setattr(greens, name, functools.wraps(original)(wrapper))

    def build(z_m, z_n):
        n.clear()
        del seen[:]
        t0 = time.process_time()
        g, k = tables._kernel_tables(SP, OMEGA25, z_m, z_n, RHO_CACHE, tau_tab=TAU_CACHE,
                                     engine="python")
        cpu = time.process_time() - t0
        counts = {key: n.get(key, 0) for key in PATH_CACHE_COUNTS[(z_m, z_n)]}
        dicts = list(seen)
        return {"g_a_xx": g, "k_phi": k}, counts, dicts, cpu

    together, caches = {}, {}
    for z_m, z_n in ((Z_SP, Z_SP), (Z_SP2, Z_SP)):
        built, counts, dicts, cpu = build(z_m, z_n)
        log("AD_145b_path_cache_tables", f"build {(z_m, z_n)!r}", cpu=cpu, counts=str(counts),
            pair_calls=len(dicts), len_cache=len(dicts[0]))
        assert counts == PATH_CACHE_COUNTS[(z_m, z_n)], (z_m, z_n)
        assert dicts and all(d is dicts[0] for d in dicts), (z_m, z_n)
        assert len(dicts[0]) == 192
        assert all(type(key) is complex for key in dicts[0])
        assert len(dicts) == built["k_phi"].driver_calls
        caches[(z_m, z_n)] = dicts[0]
        for kind, table in built.items():
            together[(kind, z_m, z_n)] = table
    assert caches[(Z_SP, Z_SP)] is not caches[(Z_SP2, Z_SP)]

    built, counts, dicts, cpu = build(Z_SP2, Z_SP)
    log("AD_145b_path_cache_tables", "second build (Z_SP2, Z_SP)", cpu=cpu, counts=str(counts))
    assert counts == PATH_CACHE_COUNTS[(Z_SP2, Z_SP)]
    assert dicts[0] is not caches[(Z_SP2, Z_SP)]
    assert len(dicts[0]) == 192
    for kind, table in built.items():
        assert table == together[(kind, Z_SP2, Z_SP)], kind

    t0 = time.process_time()
    for (kind, z_m, z_n), table in together.items():
        assert table == tables.kernel_table(kind, SP, OMEGA25, z_m, z_n, RHO_CACHE,
                                            tau_tab=TAU_CACHE, engine="python"), (kind, z_m, z_n)
    log("AD_145b_path_cache_tables", "alone", cpu=time.process_time() - t0)

    # The guard moved from test_AD_145b_shared (WP-08g Sec. 6.3): on (Z_SP | Z_SP) the K^Phi
    # table samples rho the G^A_xx table does not (stored results left unread), on
    # (Z_SP2 | Z_SP) the G^A_xx table samples rho the K^Phi table does not (G^A_xx alone).
    calls = {key: table.driver_calls for key, table in together.items()}
    log("AD_145b_path_cache_tables", "driver calls", calls=str(calls))
    assert calls[("k_phi", Z_SP, Z_SP)] > calls[("g_a_xx", Z_SP, Z_SP)]
    assert calls[("g_a_xx", Z_SP2, Z_SP)] > calls[("k_phi", Z_SP2, Z_SP)]

    assert list(together) == list(REFS_C)
    for key, table in together.items():
        ref = REFS_C[key]
        of_bound = literal_deviation(table, ref, RHO_CACHE)
        log("AD_145b_path_cache_tables", f"REFS_C {key!r}", of_bound=of_bound,
            driver_calls=table.driver_calls, ref_driver_calls=ref["ints"][1],
            accuracy=table.accuracy, ref_accuracy=ref["accuracy"])
        assert table.c_s == ref["c_s"], key
        assert of_bound <= 1.0, (key, of_bound)


# ============================================================================ AD-126


def _element_matrix(mesh, kern, stack, omega, *, z_s=0, orders=None):
    """The oracle of the tests of the fill: C with every element i <= j computed by itself,
    a_element + v_element + l_element, and the list of the results of `a_element`, `v_element`."""
    n = len(mesh.rooftops)
    c = np.zeros((n, n), dtype=complex)
    results = []
    for i in range(n):
        for j in range(i, n):
            a = mom.a_element(mesh, i, j, kern, stack, omega, orders=orders)
            v = mom.v_element(mesh, i, j, kern, stack, omega, orders=orders)
            c[i, j] = c[j, i] = a.value + v.value + mom.l_element(mesh, i, j, z_s=z_s)
            results += [a, v]
    return c, results


def _assert_matrix(test, name, matrix, ref):
    """`matrix` equals `ref` within REL_BLOCKS of the largest entry of `ref`."""
    assert matrix.dtype == complex and matrix.shape == ref.shape
    if not ref.size:
        return
    dev = float(np.max(np.abs(matrix - ref)) / np.max(np.abs(ref)))
    log(test, name, dev=dev, tol=REL_BLOCKS)
    assert dev <= REL_BLOCKS, name


def test_AD_126_elements(sp_kernels, p6_2lu_matrix):
    """Sec. 4 (Q187): on P6-2L-U (SP tables, two levels, unequal columns, a non-zero per-cell Z_s)
    every C[i, j], i <= j, equals a_element(i, j).value + v_element(i, j).value + l_element(i, j)
    within REL_BLOCKS of the largest entry (D151); max_cell_d and the cell-pair reports `==` those
    of the element results. Not independent: the same integrals (`_pair`) on both sides, summed
    separately (a construction check)."""
    res = p6_2lu_matrix
    n = len(P6_2L_U.rooftops)
    assert res.matrix.shape == (n, n) and res.matrix.dtype == complex
    assert len({c[4] for c in P6_2L_U.cells}) == 2
    t0 = time.process_time()
    c, results = _element_matrix(P6_2L_U, sp_kernels, SP, OMEGA25, z_s=ZS_U)
    _assert_matrix("AD_126_elements", "P6-2L-U", res.matrix, c)
    log("AD_126_elements", "P6-2L-U", cpu=time.process_time() - t0, n=n)
    assert res.max_cell_d == max(one.max_cell_d for one in results)
    assert set(res.reported) == {text for one in results for text in one.reported}
    assert res.settings == {}


def test_AD_126_elements_row():
    """WP-08a Sec. 13.1 (WP-08a-1 (a)): a row of four x-cells in vacuum (lengths 0.5, 0.5, 0.75,
    0.5 mm; the two interior cells carry both x weights and are not mirror images along x).
    (i) Guard: for p = cell 1, q = cell 2 and kind g_a_xx the integrals with weights
    ("+x", "-x") and ("-x", "+x") differ by more than REL_ROW_GUARD of the larger modulus.
    (ii) Every C[i, j], i <= j, equals a_element + v_element + l_element within REL_BLOCKS of the
    largest entry (D151). Not independent (the same integrals (`_pair`) on both sides, summed
    separately): a construction check of the weight routing."""
    mesh = mom.Mesh(cell_row((H, H, 1.5 * H, H), H))
    kern = closed_form_kernels(0.0, R.k0_of(OMEGA25))
    p, q = mesh.cells[1], mesh.cells[2]
    ab = mom.cell_pair_integral(kern[("g_a_xx", 0.0, 0.0)], VAC, p, "+x", q, "-x").value
    ba = mom.cell_pair_integral(kern[("g_a_xx", 0.0, 0.0)], VAC, p, "-x", q, "+x").value
    diff = abs(ab - ba) / max(abs(ab), abs(ba))
    log("AD_126_elements_row", "row of four", guard=diff, tol=REL_ROW_GUARD)
    assert diff > REL_ROW_GUARD
    res = mom.z_matrix(mesh, kern, VAC, OMEGA25, engine="python")
    assert len(mesh.rooftops) == 3
    _assert_matrix("AD_126_elements_row", "row of four", res.matrix,
                   _element_matrix(mesh, kern, VAC, OMEGA25)[0])


def test_AD_126_symmetry(p6_matrix, p6_2l_matrix, p6_2lu_matrix):
    """AD-126 (ii): C == C.T on P6 (one level), P6-2L (two levels) and P6-2L-U (unequal
    columns): exactly (by construction) and within rel 1e-14 of the largest element."""
    for name, res in (("P6", p6_matrix), ("P6-2L", p6_2l_matrix), ("P6-2L-U", p6_2lu_matrix)):
        c = res.matrix
        err = float(np.max(np.abs(c - c.T)) / np.max(np.abs(c)))
        log("AD_126_symmetry", name, err=err, tol=REL_126_SYM)
        assert err <= REL_126_SYM
        assert np.array_equal(c, c.T)


@pytest.mark.parametrize("kind", tables.KINDS)
def test_AD_126_kernel_reciprocity(sp_kernels, kind):
    """AD-126 (i): SP tables built by the driver for (0.4 | 0.8 mm) (from `mesh_kernels`) and
    for (0.8 | 0.4 mm) (`kernel_table`, the same rho_max and tau_tab) agree in `value` at 50
    points in [0, rho_max] (fixed seed); rel 1e-8."""
    forward = sp_kernels[(kind, Z_SP2, Z_SP)]
    t0 = time.process_time()
    reverse = tables.kernel_table(kind, SP, OMEGA25, Z_SP, Z_SP2, forward.rho_max,
                                  tau_tab=SP_TAU)
    cpu = time.process_time() - t0
    rng = np.random.default_rng(SEED)
    rhos = rng.uniform(0.0, forward.rho_max, 50)
    err = max(rel(reverse.value(float(r)), forward.value(float(r))) for r in rhos)
    log("AD_126_kernel_reciprocity", kind, err=err, tol=REL_126_RECIPROCITY, cpu=cpu,
        nodes=(forward.nodes, reverse.nodes))
    assert err <= REL_126_RECIPROCITY


@pytest.mark.parametrize("kind", tables.KINDS)
def test_AD_126_pair_orders(sp_kernels, kind):
    """AD-126 (iii): a near pair of unequal cells (sides a and 1.5 a along x, common edge) on
    SP, all 25 weight pairs, `cell_pair_integral` in both orders (weights moved with their
    cells); rel 1e-6. Not independent: an error indicator of the near rule."""
    p = (0.0, 0.0, H, H, Z_SP)
    q = (H, 0.0, 2.5 * H, H, Z_SP)
    ker = sp_kernels[(kind, Z_SP, Z_SP)]
    worst = 0.0
    t0 = time.process_time()
    for tp in mom.WEIGHTS:
        for tq in mom.WEIGHTS:
            one = mom.cell_pair_integral(ker, SP, p, tp, q, tq)
            two = mom.cell_pair_integral(ker, SP, q, tq, p, tp)
            assert one.rule == two.rule == "near"
            worst = max(worst, rel(two.value, one.value))
    log("AD_126_pair_orders", kind, err=worst, tol=REL_126_ORDERS,
        cpu=time.process_time() - t0)
    assert worst <= REL_126_ORDERS


def test_AD_126_counts(p6_matrix):
    """Sec. 4: near_pairs, far_pairs on P6 against a count by hand; `settings` records the
    `orders` given.

    Cells c0 c1 c2 (row 0) and c3 c4 c5 (row 1). K^Phi (weight "1"): every unordered pair of
    cells with repetition, 21; far are the four pairs that do not touch, (c0, c2), (c3, c5),
    (c0, c5), (c2, c3): 17 near, 4 far. G^A: the x-rooftops give the cell-weight items
    c0 +x, c1 -x, c1 +x, c2 -x, c3 +x, c4 -x, c4 +x, c5 -x (8), every unordered pair with
    repetition, 36; the far ones are the item pairs on the four far cell pairs, one each: 32
    near, 4 far. The y-rooftops give one item per cell (6): 21 pairs, 17 near, 4 far. In all
    66 near, 12 far (78 distinct integrals)."""
    assert p6_matrix.near_pairs == 17 + 32 + 17
    assert p6_matrix.far_pairs == 4 + 4 + 4
    assert p6_matrix.settings == {}
    assert p6_matrix.reported == ()
    mesh = mom.Mesh(cell_row([H, H], H))
    kern = closed_form_kernels(0.0, R.k0_of(OMEGA1))
    for orders in ({"n_f": 5}, {"n_o": 8, "n_r": 10}):
        res = mom.z_matrix(mesh, kern, VAC, OMEGA1, orders=orders, engine="python")
        assert res.settings == orders
        assert (res.near_pairs, res.far_pairs) == (3 + 3, 0)


def test_AD_126_max_cell_d():
    """Sec. 4 `MatrixResult.max_cell_d` (fix round S5): the largest cell_d of the near
    integrals only. SP stack, constant kernel objects: a rooftop of two 5 mm cells at 1.6 mm
    (d = 0.8 mm, near cell_d 5/0.8 = 6.25) and one of two 0.05 mm cells at 0.1 mm (d = 0.1
    mm, near cell_d 0.5), 20 mm apart; the far cross-level pairs have cell_d = 5/0.1 = 50.
    max_cell_d must be 5 mm / 0.8 mm (rel 1e-15)."""
    big, small = 5.0 * MM, 0.05 * MM
    z_up, z_low = 1.6 * MM, 0.1 * MM
    mesh = mom.Mesh([(0.0, 0.0, big, big, z_up), (big, 0.0, 2 * big, big, z_up),
                     (20 * MM, 0.0, 20 * MM + small, small, z_low),
                     (20 * MM + small, 0.0, 20 * MM + 2 * small, small, z_low)])
    assert len(mesh.rooftops) == 2
    res = mom.z_matrix(mesh, constant_kernels((z_low, z_up), rho_max=1.0), SP, OMEGA25,
                       engine="python")
    near_d = big / abs(z_up - Z_SP)
    far_d = big / abs(z_low - 0.0)
    log("AD_126_max_cell_d", "SP", max_cell_d=res.max_cell_d, near=near_d, far=far_d,
        pairs=(res.near_pairs, res.far_pairs))
    assert res.far_pairs > 0 and far_d > 5 * near_d
    assert rel(res.max_cell_d, near_d) <= REL_145B


@pytest.mark.parametrize("name", ("upper level nearer", "lower level nearer"))
def test_AD_126_max_cell_d_levels(name):
    """D97, WP-08o (review, finding 1): `max_cell_d` where a pair of cells on two levels decides:
    the largest side of the two cells over the smaller d of the two levels, d the distance to the
    `pec` plane at 0 or to the interface at 0.8 mm (SP). Two cells per level, one level over the
    other, constant kernel objects.

    - upper level nearer: 1 mm cells at 0.5 mm, d = 0.3 mm, 0.5 mm cells at 0.7 mm, d = 0.1 mm: the
      levels alone 1/0.3 = 3.33 and 0.5/0.1 = 5, across 1/0.1 = 10.
    - lower level nearer: 0.5 mm cells at 0.2 mm, d = 0.2 mm, 1 mm cells at 0.4 mm, d = 0.4 mm: the
      levels alone 2.5 and 2.5, across 1/0.2 = 5.

    With the cells of the lower level first and with those of the upper level first, so that the
    larger cell is the observation cell and the source cell; both pair rules; `==` the largest
    max_cell_d of the elements computed alone."""
    (z_low, low, z_up, up), want = {
        "upper level nearer": ((0.5 * MM, 1.0 * MM, 0.7 * MM, 0.5 * MM), 10.0),
        "lower level nearer": ((0.2 * MM, 0.5 * MM, 0.4 * MM, 1.0 * MM), 5.0)}[name]
    levels = [[(k * side, 0.0, (k + 1) * side, side, z) for k in range(2)]
              for z, side in ((z_low, low), (z_up, up))]
    kern = constant_kernels((z_low, z_up))
    larger_first = set()
    for cells in (levels[0] + levels[1], levels[1] + levels[0]):
        mesh = mom.Mesh(cells)
        assert len(mesh.rooftops) == 2
        larger_first.add(cells[0][3] > cells[2][3])
        for orders in (None, ORDERS_C):
            res = mom.z_matrix(mesh, kern, SP, OMEGA25, orders=orders, engine="python")
            _, elements = _element_matrix(mesh, kern, SP, OMEGA25, orders=orders)
            log("AD_126_max_cell_d_levels", name, max_cell_d=res.max_cell_d, want=want)
            assert round(res.max_cell_d, 9) == want
            assert res.max_cell_d == max(one.max_cell_d for one in elements)
    assert larger_first == {True, False}


def test_AD_126_reports():
    """Sec. 4 `MatrixResult.reported` (WP-08i fix round 1; D55, D24): the cell-pair report of a
    near pair reaches the result of `z_matrix`. SP stack, constant kernel objects, cheap orders
    (the thin ones included): one rooftop of two 40 mm cells at 0.1 mm (d = 0.1 mm to the ground,
    near cell size / d = 400 > CELL_D_REPORT) gives the D55 string, once; at 0.2 mm (200) none."""
    orders = {**ORDERS_C, "n_o_thin": 2, "n_u_thin": 2}
    size = 40.0 * MM
    for z, want in ((0.1 * MM, ("near pair with cell size / d = 400 > 300 "
                                "(outside the measured range, D55)",)),
                    (0.2 * MM, ())):
        mesh = mom.Mesh(cell_row([size, size], size, z=z))
        res = mom.z_matrix(mesh, constant_kernels([z]), SP, OMEGA25, orders=orders, engine="python")
        found = tuple(s for s in res.reported if "lambda_g" not in s)
        log("AD_126_reports", f"z = {z}", reported=res.reported, max_cell_d=res.max_cell_d)
        assert res.near_pairs > 0
        assert found == want


def test_AD_126_lambda_g():
    """D100: two cells (one rooftop), closed-form kernel objects: on VAC (1 GHz) square cells
    lambda_0/9 long are reported, lambda_0/11 are not; on SP at 2.5 GHz cells of 8 mm are
    reported (lambda_g/10 = 5.8 mm with sqrt(4.34 (1 - 0.02j)), the denser side of the
    interface) although they are below lambda_0/10 = 12 mm; the string names lambda_g/10."""
    lam0 = 2.0 * math.pi / R.k0_of(OMEGA1)
    for size, want in ((lam0 / 9.0, True), (lam0 / 11.0, False)):
        mesh = mom.Mesh(cell_row([size, size], size))
        res = mom.z_matrix(mesh, closed_form_kernels(0.0, R.k0_of(OMEGA1)), VAC, OMEGA1,
                           engine="python")
        found = [s for s in res.reported if "lambda_g" in s]
        log("AD_126_lambda_g", f"VAC {size}", reported=found)
        assert bool(found) is want
        if want:
            assert f"{lam0 / 10.0:.6g}" in found[0] and f"{size:.6g}" in found[0]
    size = 8.0 * MM
    k25 = R.k0_of(OMEGA25)
    lam_g10 = 2.0 * math.pi / (k25 * cmath.sqrt(4.34 * (1 - 0.02j)).real) / 10.0
    assert lam_g10 < size < 2.0 * math.pi / k25 / 10.0
    mesh = mom.Mesh(cell_row([size, size], size, z=Z_SP))
    res = mom.z_matrix(mesh, closed_form_kernels(Z_SP, k25), SP, OMEGA25, engine="python")
    found = [s for s in res.reported if "lambda_g" in s]
    log("AD_126_lambda_g", "SP 8 mm", reported=found, lam_g10=lam_g10)
    assert len(found) == 1
    assert f"{lam_g10:.6g}" in found[0] and f"{Z_SP!r}" in found[0]
    # fix round S2: a non-square cell, long side lambda_0/9 (above lambda_0/10) along the
    # current, short side lambda_0/11 (below): reported (D97 largest side); also rotated
    kern = closed_form_kernels(0.0, R.k0_of(OMEGA1))
    for swap in (False, True):
        mesh = mom.Mesh(cell_row([lam0 / 9.0, lam0 / 9.0], lam0 / 11.0, swap=swap))
        found = [s for s in mom.z_matrix(mesh, kern, VAC, OMEGA1,
                                         engine="python").reported if "lambda_g" in s]
        log("AD_126_lambda_g", f"VAC non-square swap={swap}", reported=found)
        assert len(found) == 1 and f"{lam0 / 9.0:.6g}" in found[0]
    # fix round S4: two levels 1 m apart (far pairs only), cells lambda_0/9 on one level and
    # lambda_0/11 on the other: one report naming the level with the large cells
    z_a, z_b = 0.0, 1.0
    for big_z, small_z in ((z_b, z_a), (z_a, z_b)):
        cells = (cell_row([lam0 / 9.0] * 2, lam0 / 9.0, z=big_z)
                 + cell_row([lam0 / 11.0] * 2, lam0 / 11.0, z=small_z))
        res = mom.z_matrix(mom.Mesh(cells), constant_kernels((z_a, z_b)), VAC, OMEGA1,
                           engine="python")
        found = [s for s in res.reported if "lambda_g" in s]
        log("AD_126_lambda_g", f"VAC two levels big at {big_z}", reported=found)
        assert res.near_pairs > 0 and res.far_pairs > 0
        assert len(found) == 1
        assert f"level z = {big_z!r} m" in found[0]
        assert f"level z = {small_z!r} m" not in found[0]


def test_AD_126_lambda_g_undefined():
    """D100 (fix round C2): a level in a layer with eps_t = -2 (accepted by `Layer`;
    Re sqrt(eps_t mu_t) = 0) gets no lambda_g/10 check and one report "lambda_g undefined at
    level z", no exception; closed-form kernel objects. A cell of 1 m (far above any
    lambda/10) is not reported as too large."""
    stack = tl.Stack([tl.Layer(-2.0, -2.0, 1.0, 1.0)], [], "halfspace", "halfspace")
    assert cmath.sqrt(stack.layers[0].eps_t * stack.layers[0].mu_t).real == 0.0
    for size in (H, 1.0):
        mesh = mom.Mesh(cell_row([size, size], size))
        res = mom.z_matrix(mesh, closed_form_kernels(0.0, R.k0_of(OMEGA1), rho_max=10.0),
                           stack, OMEGA1, engine="python")
        found = [s for s in res.reported if "lambda_g" in s]
        log("AD_126_lambda_g_undefined", f"{size}", reported=found)
        assert len(found) == 1
        assert "lambda_g undefined at level z = 0.0 m" in found[0]


# ====================================================== AD-126 moment form (WP-08a)


ORDERS_C = {"n_o": 2, "n_u": 2, "n_r": 2, "n_f_close": 2, "n_f": 2}
"""Cheap orders of the moment-form tests c, e, f (WP-08a Sec. 6.2): routing only."""


def _recording(monkeypatch):
    """Wraps `mom._near_rule`, `mom._far_rule` and `mom._far_block` by recorders. Returns the lists:
    "near", "far" with (p, q, the kinds of the request) per call of `_near_rule`, `_far_rule`;
    "form" with the near form; "block" with (the corners x0, y0, x1, y1 of p, then those of q, the
    kinds of the kernel objects) for every cell pair given to `_far_block`, after a check that each
    of the eight integrals of every pair came back (K = 1: none is 0)."""
    calls = {"near": [], "far": [], "form": [], "block": []}
    near_rule, far_rule, far_block = mom._near_rule, mom._far_rule, mom._far_block

    def near(request, p, q, d, n_o, n_u, n_r, form):
        calls["near"].append((p, q, tuple(entry[0] for entry in request)))
        calls["form"].append(form)
        return near_rule(request, p, q, d, n_o, n_u, n_r, form)

    def far(request, p, q, n_f):
        calls["far"].append((p, q, tuple(entry[0] for entry in request)))
        return far_rule(request, p, q, n_f)

    def block(kern, pieces, p, q, n_f):
        values = far_block(kern, pieces, p, q, n_f)
        assert values.shape == (8, p.shape[1]) and (values != 0.0).all()
        kinds = tuple(kernel.kind for kernel in kern)
        calls["block"] += [(tuple(pair), kinds) for pair in np.concatenate([p, q]).T.tolist()]
        return values

    monkeypatch.setattr(mom, "_near_rule", near)
    monkeypatch.setattr(mom, "_far_rule", far)
    monkeypatch.setattr(mom, "_far_block", block)
    return calls


def _far_cell_pairs(mesh):
    """What `_recording` must hold under "block" after a fill by the product rule: every far cell
    pair of the matrix (`_plan_cell_pairs`, `_classify`) once, on its relative cells, with both
    kinds; a Counter."""
    return collections.Counter(
        ((*p[:4], *q[:4]), ("g_a_xx", "k_phi"))
        for _, p, q in (mom._relative_cells(mesh, lo, hi) for lo, hi in _plan_cell_pairs(mesh)
                        if not mom._classify(mesh.cells[lo], mesh.cells[hi])[0]))


def test_AD_126_one_pass(monkeypatch):
    """AD-126 oracle (v) (WP-08a Sec. 6.2 c; Q187 (b), Q313 (b); WP-08d Sec. 6.3 a; WP-08n):
    `z_matrix` runs one near pass per near translation class (Sec. 5.6 'Translation classes') and
    takes every far cell pair once by `_far_block`, each with both kinds and all eight basic
    integrals, and none by `_far_rule`: P6 5 near passes and 4 far cell pairs (66 near, 12 far
    integrals), P6-2L 13 near passes and 6 far cell pairs (96 near, 16 far integrals); every
    recorded observation cell at the origin; constant kernel objects, cheap orders."""
    calls = _recording(monkeypatch)
    for name, mesh, levels, want in (("P6", P6, [Z_SP], (5, 4, 66, 12)),
                                     ("P6-2L", P6_2L, [Z_SP2, Z_SP], (13, 6, 96, 16))):
        for record in calls.values():
            record.clear()
        res = mom.z_matrix(mesh, constant_kernels(levels), SP, OMEGA25, orders=ORDERS_C,
                           engine="python")
        log("AD_126_one_pass", name, near=len(calls["near"]), far=len(calls["block"]),
            near_pairs=res.near_pairs, far_pairs=res.far_pairs)
        assert len(calls["near"]) == want[0]
        assert len({call[:2] for call in calls["near"]}) == want[0]
        assert len(calls["block"]) == want[1] and not calls["far"]
        assert collections.Counter(calls["block"]) == _far_cell_pairs(mesh)
        assert all(call[2] == ("g_a_xx", "k_phi") for call in calls["near"])
        assert all(call[0][:2] == (0.0, 0.0) for call in calls["near"] + calls["block"])
        assert (res.near_pairs, res.far_pairs) == want[2:]


class _Raising(R.ConstantKernel):
    """A constant kernel object whose methods raise: a call shows that a check came late."""

    def regular(self, rho):
        raise AssertionError("kernel called")

    def value(self, rho):
        raise AssertionError("kernel called")

    def regular_array(self, rho):
        raise AssertionError("kernel called")

    def value_array(self, rho):
        raise AssertionError("kernel called")

    def repeated_integrals(self, rho):
        raise AssertionError("kernel called")


def test_AD_126_near_weights(monkeypatch):
    """AD-126 oracle (v), D117 (WP-08a Sec. 6.2 e; Q315 (a)): on P6 with constant kernel
    objects, (1) every near pass of `z_matrix` takes the default form "per_weight" and the
    settings have no "near_weights"; (2) "ray_moments" given reaches every near pass of
    `z_matrix`, `a_element`, `v_element` and `cell_pair_integral`, is recorded in the settings,
    and C[i, j] equals a_element + v_element + l_element under it (D151); (3) a bad
    "near_weights" value is refused before any kernel call."""
    kern = constant_kernels([Z_SP])
    calls = _recording(monkeypatch)
    # 1: the default
    res = mom.z_matrix(P6, kern, SP, OMEGA25, orders=ORDERS_C, engine="python")
    assert calls["form"] and set(calls["form"]) == {"per_weight"}
    assert "near_weights" not in res.settings and res.settings == ORDERS_C
    assert mom.NEAR_WEIGHTS == "per_weight"
    # 2: selection and recording
    moments = {**ORDERS_C, "near_weights": "ray_moments"}
    calls["form"].clear()
    res = mom.z_matrix(P6, kern, SP, OMEGA25, orders=moments, engine="python")
    assert calls["form"] and set(calls["form"]) == {"ray_moments"}
    assert res.settings == moments
    calls["form"].clear()
    c, results = _element_matrix(P6, kern, SP, OMEGA25, orders=moments)
    _assert_matrix("AD_126_near_weights", "P6, ray_moments", res.matrix, c)
    assert all(one.settings == moments for one in results)
    assert calls["form"] and set(calls["form"]) == {"ray_moments"}
    calls["form"].clear()
    p, q, _, _ = M.PASS_CASES["edge"]
    one = mom.cell_pair_integral(kern[("k_phi", Z_SP, Z_SP)], SP, p, "1", q, "1",
                                 orders={"near_weights": "ray_moments"})
    assert one.rule == "near" and calls["form"] == ["ray_moments"]
    log("AD_126_near_weights", "P6", settings=res.settings)
    # 3: the check, before any kernel call
    raising = {key: _Raising(key[0], True, 10.0) for key in kern}
    for bad in ("fast", "Per_weight", 1, None):
        with pytest.raises(ValueError, match=r"orders\['near_weights'\] must be one of"):
            mom.cell_pair_integral(raising[("k_phi", Z_SP, Z_SP)], SP, p, "1", q, "1",
                                   orders={"near_weights": bad})
        with pytest.raises(ValueError, match=r"orders\['near_weights'\] must be one of"):
            mom.z_matrix(P6, raising, SP, OMEGA25, orders={"near_weights": bad}, engine="python")
    with pytest.raises(ValueError, match="must be an integer"):
        mom.cell_pair_integral(raising[("k_phi", Z_SP, Z_SP)], SP, p, "1", q, "1",
                               orders={"n_o": "per_weight"})
    with pytest.raises(ValueError, match="must be an integer"):
        mom.z_matrix(P6, raising, SP, OMEGA25, orders={"n_o": "per_weight"}, engine="python")


class _NanValue(R.ConstantKernel):
    """A constant kernel object whose `value_array` (far rule) returns nan; its regular part
    (near rule) stays finite."""

    def value_array(self, rho):
        return np.full(np.shape(rho), math.nan, dtype=complex)


def test_AD_126_nonfinite():
    """WP-08a Sec. 4a, Sec. 6.2 f: every value of a pass is checked for nan or inf, the message
    naming the rule; the bad kind ("k_phi") is the second of the request. P6 with constant kernel
    objects: a nan regular part (near) and a nan `value_array` (far). WP-08i fix round 1, WP-08n
    Sec. 4a: finite integrals (else the message names the rule) whose a_ij, or v_ij, overflows, on
    one rooftop in vacuum, found in the finished matrix: a_ij with F = 1e306 on cells of 1 m (the
    sum of I/(w_p w_q) is F (1 m)^2, times omega mu_0 = 8e3 at 1 GHz); v_ij with K = C_s/(2 pi rho),
    C_s = 1e303, on cells of 0.5 mm (the sum of sigma sigma I/(A A) about 4e305, times 1/(omega
    eps_0) = 2e4 at 1 MHz)."""
    kern = constant_kernels([Z_SP])
    near_bad = {**kern, ("k_phi", Z_SP, Z_SP): R.ConstantKernel("k_phi", True, 10.0,
                                                                f=math.nan)}
    with pytest.raises(ValueError, match=r"cell-pair integral \(near rule\) is nan or inf"):
        mom.z_matrix(P6, near_bad, SP, OMEGA25, orders=ORDERS_C, engine="python")
    far_bad = {**kern, ("k_phi", Z_SP, Z_SP): _NanValue("k_phi", True, 10.0)}
    with pytest.raises(ValueError, match=r"cell-pair integral \(far rule\) is nan or inf"):
        mom.z_matrix(P6, far_bad, SP, OMEGA25, orders=ORDERS_C, engine="python")
    kern = constant_kernels([0.0])
    a_big = {**kern, ("g_a_xx", 0.0, 0.0): R.ConstantKernel("g_a_xx", True, 10.0, f=1.0e306)}
    with pytest.raises(ValueError, match=r"^C\[0, 0\] is nan or inf"):
        mom.z_matrix(mom.Mesh(cell_row([1.0, 1.0], 1.0)), a_big, VAC, OMEGA1, orders=ORDERS_C,
                     engine="python")
    v_big = {**kern, ("k_phi", 0.0, 0.0): R.ConstantKernel("k_phi", True, 10.0, f=0.0,
                                                           c_s=1.0e303)}
    with pytest.raises(ValueError, match=r"^C\[0, 0\] is nan or inf"):
        mom.z_matrix(mom.Mesh(cell_row([H, H], H)), v_big, VAC, OMEGA1 / 1000.0,
                     orders=ORDERS_C, engine="python")


class _Step(R.ConstantKernel):
    """A constant kernel object whose `value_array` (far rule) is f_far for rho > limit."""

    def __init__(self, kind, limit, f_far):
        super().__init__(kind, True, 100.0)
        self.limit, self.f_far = limit, f_far

    def value_array(self, rho):
        return np.where(np.asarray(rho) > self.limit, complex(self.f_far), self.f)


def test_AD_126_nonfinite_off_diagonal():
    """AD-126 (WP-08n Sec. 4a): an overflow off the diagonal, with finite integrals and a finite
    diagonal, is found in the finished matrix, and the message names the first bad entry row by row,
    with i < j. Three rooftops of cells of 1 m in vacuum, 1 GHz: rooftop 0 in the middle, 1 on the
    left, 2 on the right, 2 m apart. G^A_xx = 1e306 beyond a distance, else 1 (the sum of
    I/(w_p w_q) is up to 1e306 m^2, times omega mu_0 = 8e3): beyond 6.5 m only C[1, 2] and C[2, 1]
    overflow, beyond 1 m every entry off the diagonal."""
    mesh = mom.Mesh([(x, y, x + 1.0, y + 1.0, 0.0) for x, y in (
        (0.0, 0.0), (1.0, 0.0), (-4.0, 0.1), (-3.0, 0.1), (4.0, 0.2), (5.0, 0.2))])
    assert [one[:2] for one in mesh.rooftops] == [(0, 1), (2, 3), (4, 5)]
    k_phi = R.ConstantKernel("k_phi", True, 100.0)
    for limit, first in ((6.5, (1, 2)), (1.0, (0, 1))):
        kern = {("k_phi", 0.0, 0.0): k_phi, ("g_a_xx", 0.0, 0.0): _Step("g_a_xx", limit, 1.0e306)}
        for orders in (ORDERS_C, {"pair_rule": "border"}):
            with pytest.raises(ValueError, match=rf"^C\[{first[0]}, {first[1]}\] is nan or inf"):
                mom.z_matrix(mesh, kern, VAC, OMEGA1, orders=orders, engine="python")
        # guard: finite with a smaller value, so nothing else is wrong
        kern["g_a_xx", 0.0, 0.0] = _Step("g_a_xx", limit, 1.0e300)
        c = mom.z_matrix(mesh, kern, VAC, OMEGA1, orders=ORDERS_C, engine="python").matrix
        large = np.argwhere(np.abs(c) > 1.0e302).tolist()
        assert large[0] == list(first) and all(i != j for i, j in large)


# =============================================== AD-126 translation classes (WP-08d)


Q4X3 = mom.Mesh(grid_cells((0.0, H, 2 * H, 3.5 * H, 4.5 * H), (0.0, H, 2 * H, 3 * H), 0.0))
"""Test b (WP-08d Sec. 6.2): 12 cells on one level in rows of four, columns H, H, 1.5 H, H
(two cell sizes)."""
TWO_AXES = mom.Mesh([(0.0, 0.0, H, H, 0.0), (H, 0.0, 2 * H, H, 0.0),
                   (4 * H, 0.0, 5 * H, H, 0.0), (4 * H, H, 5 * H, 2 * H, 0.0)])
"""Two separate rooftops, one along x and one along y (WP-08i): the four cell pairs between
them share no axis."""
MIXED_2L = mom.Mesh([P6_2L_U.cells[k] for k in (6, 0, 4, 7, 1, 5, 3, 2)])
"""The cells of P6-2L-U in another order (WP-08n): a cell of the upper level is the observation cell
of some pairs and the source cell of others."""
CROSSED = mom.Mesh([(0.0, 0.0, H, H, Z_SP), (0.0, 0.0, H, H, Z_SP2), (0.0, H, H, 2 * H, Z_SP),
                    (H, 0.0, 2 * H, H, Z_SP2), (2.5 * H, 0.0, 3.5 * H, H, Z_SP),
                    (2.5 * H, H, 3.5 * H, 2 * H, Z_SP)])
"""Only y currents on the upper level (cells 0, 2, 4, 5), only x currents on the lower one (1, 3)
(WP-08n)."""
X_LATER = mom.Mesh([(0.0, 0.0, H, H, Z_SP), (0.0, H, H, 2 * H, Z_SP), (0.0, 0.0, H, H, Z_SP2),
                    (H, 0.0, 2 * H, H, Z_SP2), (2 * H, 0.0, 3 * H, H, Z_SP),
                    (3 * H, 0.0, 4 * H, H, Z_SP)])
"""x currents on the lower level (cells 2, 3) and on the upper one (4, 5), where only the y currents
have lower indices (0, 1): no pair with its observation cell on the upper level and its source cell
on the lower one needs G^A_xx (WP-08n)."""
# near_pairs, far_pairs of mom.z_matrix(Q4X3, closed_form_kernels(0.0, R.k0_of(OMEGA25)), VAC,
# OMEGA25, orders=ORDERS_C), printed at the WP-08d base commit
# 776547a05d85522ffd1ddfe44c185118dd41e88f before any change to pymom/ (script
# not published).
REF_Q4X3_COUNTS = (219, 166)


def _grid_key(mesh, lo, hi):
    """Test b (ii): the translation key of the cell pair (lo observation, hi source) built by
    the test from the cell tuples (not by `mom._relative_cells`): (z of lo, z of hi, sides of
    lo, sides of hi, offset of hi's lower-left corner from lo's), each lateral coordinate as
    the grid integer round(v * mom.GRID)."""
    a = [round(v * mom.GRID) for v in mesh.cells[lo][:4]]
    b = [round(v * mom.GRID) for v in mesh.cells[hi][:4]]
    return (mesh.cells[lo][4], mesh.cells[hi][4], a[2] - a[0], a[3] - a[1], b[2] - b[0],
            b[3] - b[1], b[0] - a[0], b[1] - a[1])


def _plan_cell_pairs(mesh):
    """Serves `test_AD_126_translation`, `test_AD_126_translation_offset` and
    `test_AD_126_plan`: the cell pairs (lo, hi) over every rooftop pair i <= j, the terms of
    a_ij and v_ij, built from the private term lists as in WP-08d Sec. 6.2 b (ii), each with
    its weight pairs: a dict (lo, hi) -> {kind: set of (t_lo, t_hi)}, a kind only if needed."""
    n = len(mesh.rooftops)
    v_weights = mom._v_rules(mesh)[0]
    pairs = {}
    for i in range(n):
        for j in range(i, n):
            rules = [("k_phi", v_weights)]
            if not mom._perpendicular(mesh, i, j):
                rules.append(("g_a_xx", mom._a_rules(mesh, i, j)[0]))
            for kind, weights_of in rules:
                for lo, t_lo, _, hi, t_hi, _ in mom._element_terms(mesh, i, j, weights_of):
                    pairs.setdefault((lo, hi), {}).setdefault(kind, set()).add((t_lo, t_hi))
    return pairs


def _of_kinds(kernels):
    """The basic integrals (kind, t_p, t_q) of the kinds with a kernel object."""
    return {one for one in mom._BASIC if kernels[tables.KINDS.index(one[0])] is not None}


@pytest.mark.parametrize("name", ("Q4x3", "P6-2L", "one rooftop per axis", "mixed", "crossed",
                                  "x later"))
def test_AD_126_plan(monkeypatch, name):
    """AD-126 (WP-08i Sec. 6.2, WP-08l, WP-08n; mom-assembly.md Sec. 5.6 steps 2 to 5, 8, 'Which
    rule', 'Fill by blocks of cells'): what the fill knows of the cells and of their pairs.

    `_fill_plan`: the cells with a half function by (level, index), the span of each level, the grid
    integers and the diameter of the cells, the number of half functions per axis; the number of
    integrals of each cell pair (`needed`) against the terms of the elements over all i <= j
    (`_plan_cell_pairs`); a kernel object for exactly the levels and kinds that some cell pair
    needs. `_block_pairs`, blocks of 3 cells: every cell pair once, the cell with the lower index as
    observation cell, key and cells of `_relative_cells`, position and rule of `_classify`.
    `_block_integrals`: the pairs of all arrays of `_border_rule` together are the keys of the close
    pairs, each once although it occurs in several blocks (WP-08o), as relative cells, at most
    _BORDER_BLOCK (here 4) in one array, with the kernel objects of the levels and all basic
    integrals of their kinds; what is kept of a key are the numbers of its own pair; the largest
    cell size / d is that of the near pairs."""
    mesh, levels = {"Q4x3": (Q4X3, [0.0]), "P6-2L": (P6_2L, [Z_SP2, Z_SP]),
                    "one rooftop per axis": (TWO_AXES, [0.0]),
                    "mixed": (MIXED_2L, [Z_SP2, Z_SP]), "crossed": (CROSSED, [Z_SP2, Z_SP]),
                    "x later": (X_LATER, [Z_SP2, Z_SP])}[name]
    kern = constant_kernels(levels)
    plan = mom._fill_plan(mesh, mom._rooftop_halves(mesh), kern)
    want = {pair: {(kind, *weights) for kind, pairs in entry.items() for weights in pairs}
            for pair, entry in _plan_cell_pairs(mesh).items()}
    # the cells
    carry = sorted({cell for pair in want for cell in pair},
                   key=lambda cell: (mesh.cells[cell][4], cell))
    assert plan.cells.tolist() == carry
    assert (carry == sorted(carry)) == (len(levels) == 1)
    ends = [sum(mesh.cells[cell][4] <= z for cell in carry) for z in sorted(levels)]
    assert [plan.spans[one] for one in range(len(levels))] == list(zip([0, *ends], ends))
    place = {cell: m for m, cell in enumerate(carry)}
    for m, cell in enumerate(carry):
        ints = [round(v * mom.GRID) for v in mesh.cells[cell][:4]]
        assert plan.corners[:, m].tolist() == ints
        assert plan.diameter[m] == math.hypot((ints[2] - ints[0]) / mom.GRID,
                                              (ints[3] - ints[1]) / mom.GRID)
        of_cell = [rooftop for rooftop in mesh.rooftops if cell in rooftop[:2]]
        along_x = sum(1 for one, two, *_ in of_cell
                      if mesh.cells[one][1] == mesh.cells[two][1]
                      and mesh.cells[one][0] != mesh.cells[two][0])
        assert plan.functions[:, m].tolist() == [along_x, len(of_cell) - along_x]
    # the needs of the pairs, the kernel objects of the levels
    everything = slice(0, len(carry))
    needed = plan.needed(everything, everything)
    for (lo, hi), entry in want.items():
        assert needed[place[lo], place[hi]] == len(entry), (lo, hi)
    kinds = {}
    for (lo, hi), entry in want.items():
        of_levels = tuple(sorted(levels).index(mesh.cells[cell][4]) for cell in (lo, hi))
        kinds.setdefault(of_levels, set()).update(one[0] for one in entry)
    assert set(plan.kernels) == set(kinds)
    for of_levels, found in plan.kernels.items():
        pair = sorted(sorted(levels)[one] for one in of_levels)
        assert found == tuple(kern[kind, *pair] if kind in kinds[of_levels] else None
                              for kind in tables.KINDS)
    # the pairs of the blocks
    calls = []

    def integral(one, p, q):
        """A number that tells the integral and the cells apart, for one pair or for many."""
        return (mom._BASIC.index(one) + 1) * (p[2] + 2 * p[3] + 3 * q[0] + 5 * q[1] + 7 * q[2]
                                              + 11 * q[3])

    def recorded(request, p, q, tol):
        assert p.shape == q.shape == (4, p.shape[1]) and 0 < p.shape[1] <= 4
        assert tol == mom.PAIR_TOL
        calls.append((request, p, q))
        return {(kind, *pair): integral((kind, *pair), p, q) + 0j
                for kind, _, pairs in request for pair in pairs}

    monkeypatch.setattr(mom, "_border_rule", recorded)
    monkeypatch.setattr(mom, "_BORDER_BLOCK", 4)
    found, close_keys = [], {}
    kept = mom._ClosePairs()
    near_count = far_count = 0
    for level, (start, stop) in plan.spans.items():
        for first in range(start, stop, 3):
            rows = slice(first, min(first + 3, stop))
            for later in range(level, len(levels)):
                columns = slice(first if later == level else plan.spans[later][0],
                                plan.spans[later][1])
                pairs = mom._block_pairs(mesh, plan, rows, columns)
                corners = mom._relative_corners(pairs.key, mesh.grid)
                for m, k in zip(*np.nonzero(pairs.present)):
                    ends = carry[rows.start + m], carry[columns.start + k]
                    lo, hi = sorted(ends)
                    found.append((lo, hi))
                    assert pairs.lower[m, k] == (ends[0] == lo)
                    key, p, q = mom._relative_cells(mesh, lo, hi)
                    assert (*pairs.key[:, m, k].tolist(),) == key[2:] == _grid_key(mesh, lo, hi)[2:]
                    assert [tuple(one[:, m, k].tolist()) for one in corners] == [p[:4], q[:4]]
                    near, gap, diameter = mom._classify(p, q)
                    assert pairs.near[m, k] == near
                    assert pairs.border[m, k] == mom._within(gap, mom.BORDER_GAP, diameter)
                    assert pairs.closer[m, k] == mom._within(gap, mom.FAR_CLOSE_DIAMETERS, diameter)
                    if near or pairs.border[m, k]:
                        close_keys.setdefault(key, []).append((lo, hi))
                assert not pairs.near[~pairs.present].any()
                _, near, far = mom._block_integrals(mesh, plan, rows, columns, SP, {}, kept)
                near_count, far_count = near_count + near, far_count + far
    assert sorted(found) == sorted(want) and len(set(found)) == len(found)
    of_position = [sum(len(entry) for (lo, hi), entry in want.items()
                       if mom._classify(mesh.cells[lo], mesh.cells[hi])[0] == near)
                   for near in (True, False)]
    assert [near_count, far_count] == of_position
    # the pairs of all arrays: the translation classes of the close pairs, each once
    assert set(kept.integrals) == set(close_keys)
    assert sum(p.shape[1] for _, p, _ in calls) == len(close_keys)
    # kept per class: eight complex numbers, nothing else (Sec. 5.6 'Storage')
    assert set(vars(kept)) == {"integrals", "max_cell_d", "reports"}
    assert all(type(one) is np.ndarray and one.shape == (8,) and one.dtype == complex
               and one.base is None for one in kept.integrals.values())
    # by the cells and the kernel objects: two orders of two levels can have the same ones
    want_arrays, cell_d = collections.Counter(), []
    for key, members in close_keys.items():
        _, p, q = mom._relative_cells(mesh, *members[0])
        kernels = plan.kernels[key[:2]]
        want_arrays[p[:4], q[:4], tuple(id(one) for one in kernels)] += 1
        assert kept.integrals[key].tolist() == [
            integral(one, p, q) if one in _of_kinds(kernels) else 0.0 for one in mom._BASIC]
        if mom._classify(p, q)[0]:
            d = min(abs(h - z) for z in (p[4], q[4]) for h in SP.heights if h != z)
            cell_d.append(max(p[2] - p[0], p[3] - p[1], q[2] - q[0], q[3] - q[1]) / d)
    found_arrays = collections.Counter()
    for request, p, q in calls:
        of_kind = {kind: kernel for kind, kernel, _ in request}
        kernels = tuple(of_kind.get(kind) for kind in tables.KINDS)
        assert {(kind, *pair) for kind, _, pairs in request for pair in pairs} == _of_kinds(kernels)
        found_arrays.update((tuple(one), tuple(two), tuple(id(kernel) for kernel in kernels))
                            for one, two in zip(p.T.tolist(), q.T.tolist()))
    assert found_arrays == want_arrays
    assert kept.max_cell_d == max(cell_d) and kept.reports == set()
    no_axis = sum(1 for entry in want.values() if entry == {("k_phi", "1", "1")})
    log("AD_126_plan", name, cell_pairs=len(want), close=sum(map(len, close_keys.values())),
        classes=len(close_keys), no_axis=no_axis)
    # guards: classes with several members, cell pairs without a shared axis
    assert len(close_keys) < sum(map(len, close_keys.values()))
    assert no_axis == {"one rooftop per axis": 4, "crossed": 8, "x later": 8}.get(name, 0)
    without = {of_levels for of_levels, one in plan.kernels.items() if None in one}
    assert without == {"crossed": {(0, 1), (1, 0)}, "x later": {(1, 0)}}.get(name, set())


def test_AD_126_near_rounding():
    """AD-126 (WP-08n Sec. 4.3, review; mom-assembly.md Sec. 5.6 step 4): `near` has no margin, so
    where the two levels lie exactly one cell diameter apart, rounding decides it, and the fill must
    decide as `_classify` does for the relative cells of the pair. Two rooftops of cells 300 m x 400
    m nm on two levels 500 m nm apart (m = 374), the second moved by (97504, 63329) nm. near_pairs
    and far_pairs for three orders of the cells, by both rules, against the pairs of `_classify`
    counted here and against their numbers when written; then, pair by pair, the same for 60 seeded
    sizes and places. Guard: the diameter formed from the sides of each cell alone decides
    otherwise."""
    def two_rooftops(m, moved, order):
        corners = [(k * 300 * m, 0, 0) for k in (0, 1)]
        corners += [(moved[0] + k * 300 * m, moved[1], 500 * m) for k in (0, 1)]
        cells = [(x / 1e9, y / 1e9, (x + 300 * m) / 1e9, (y + 400 * m) / 1e9, z / 1e9)
                 for x, y, z in corners]
        return mom.Mesh([cells[k] for k in order]), 500 * m / 1e9

    def near_of(mesh):
        return {(lo, hi): mom._classify(*mom._relative_cells(mesh, lo, hi)[1:])[0]
                for lo, hi in _plan_cell_pairs(mesh)}

    for order, want in (((0, 1, 2, 3), (16, 4)), ((2, 3, 0, 1), (14, 6)), ((0, 2, 1, 3), (18, 2))):
        mesh, z = two_rooftops(374, (97504, 63329), order)
        near = near_of(mesh)
        count = {pair: sum(map(len, kinds.values())) for pair, kinds in
                 _plan_cell_pairs(mesh).items()}
        assert want == tuple(sum(count[pair] for pair in near if near[pair] == one)
                             for one in (True, False))
        for orders in ({"pair_rule": "border"}, ORDERS_C):
            res = mom.z_matrix(mesh, constant_kernels([0.0, z]), VAC, OMEGA25, orders=orders,
                               engine="python")
            assert (res.near_pairs, res.far_pairs) == want, (order, orders)
    rng = np.random.default_rng(SEED)
    otherwise = 0
    for _ in range(60):
        m = int(rng.integers(50, 1000))
        moved = tuple(int(one) for one in rng.integers(0, 300 * m, 2))
        mesh, z = two_rooftops(m, moved, rng.permutation(4))
        plan = mom._fill_plan(mesh, mom._rooftop_halves(mesh), constant_kernels([0.0, z]))
        near = near_of(mesh)
        pairs = mom._block_pairs(mesh, plan, slice(0, 2), slice(2, 4))
        alone = z < math.hypot(300 * m / 1e9, 400 * m / 1e9)
        for a in range(2):
            for b in range(2):
                pair = tuple(sorted((int(plan.cells[a]), int(plan.cells[2 + b]))))
                assert pairs.near[a, b] == near[pair], (m, moved, pair)
                otherwise += near[pair] != (alone and mom._classify(
                    *mom._relative_cells(mesh, *pair)[1:])[1] <= z)
    log("AD_126_near_rounding", "60 places", otherwise=otherwise)
    assert otherwise > 5


def test_AD_126_rooftops_read_once(monkeypatch):
    """AD-126 (WP-08i Sec. 6.2): `z_matrix` on Q4x3 with z_s = 0 reads the half functions
    (`_halves`) per rooftop, not per pair: at most 2 N calls plus the two of `_l_value` for each
    pair i <= j of parallel rooftops that share a cell; that bound is below the number of
    pairs (guard)."""
    mesh = Q4X3
    n = len(mesh.rooftops)
    shared = sum(1 for i in range(n) for j in range(i, n)
                 if not mom._perpendicular(mesh, i, j)
                 and set(mesh.rooftops[i][:2]) & set(mesh.rooftops[j][:2]))
    bound = 2 * n + 2 * shared
    assert bound < n * (n + 1) // 2
    counts = collections.Counter()
    monkeypatch.setattr(mom, "_halves", counted(counts, "halves", mom._halves))
    mom.z_matrix(mesh, constant_kernels([0.0]), VAC, OMEGA25, orders=ORDERS_C, engine="python")
    log("AD_126_rooftops_read_once", "Q4x3", calls=counts["halves"], bound=bound, n=n)
    assert n <= counts["halves"] <= bound


def test_AD_126_translation(monkeypatch):
    """AD-126 oracle (vi) (WP-08d Sec. 6.2 b; S1, Q320 (a); WP-08n): on Q4x3 (12 cells, one level,
    two cell sizes; vacuum, closed-form kernels, cheap orders) (i) `z_matrix` runs 13 near passes
    with both kinds, their (p, q) distinct, every observation cell at the origin, and takes each far
    cell pair once by `_far_block`, all eight integrals; (ii) the keys the test builds from the
    cells' grid integers, over every cell pair of the plan (the terms of a_ij and v_ij, i <= j),
    give 13 near classes, and 23 far ones with more cell pairs than classes (`_classify` on the
    absolute cells); (iii) every C[i, j], i <= j, equals a_element + v_element + l_element (each
    element computed directly, Q319 (a)) within REL_BLOCKS of the largest entry (D151); (iv)
    near_pairs, far_pairs equal the values of the base commit. (iii) is not independent (the same
    integrals (`_pair`) on both sides, summed separately): a construction check of the class
    pass."""
    mesh = Q4X3
    assert len(mesh.cells) == 12 and len({c[4] for c in mesh.cells}) == 1
    assert mesh.grid == mom.GRID
    kern = closed_form_kernels(0.0, R.k0_of(OMEGA25))
    calls = _recording(monkeypatch)
    t0 = time.process_time()
    res = mom.z_matrix(mesh, kern, VAC, OMEGA25, orders=ORDERS_C, engine="python")
    cpu_fill = time.process_time() - t0
    # (i) one near pass per class, every far pair once, the observation cell at the origin
    passes = len(calls["near"])
    assert passes == 13 and len({call[:2] for call in calls["near"]}) == passes
    assert collections.Counter(calls["block"]) == _far_cell_pairs(mesh) and not calls["far"]
    assert all(call[2] == ("g_a_xx", "k_phi") for call in calls["near"])
    assert all(call[0][:2] == (0.0, 0.0) for call in calls["near"] + calls["block"])
    # (ii) the classes counted from the grid integers of the cells
    pairs = _plan_cell_pairs(mesh)
    keys = {"near": set(), "far": set()}
    for lo, hi in pairs:
        near = mom._classify(mesh.cells[lo], mesh.cells[hi])[0]
        keys["near" if near else "far"].add(_grid_key(mesh, lo, hi))
    classes = (len(keys["near"]), len(keys["far"]))
    assert classes == (13, 23) and len(calls["block"]) > 23
    # (iii) C = a + v + l, each element computed directly
    t0 = time.process_time()
    _assert_matrix("AD_126_translation", "Q4x3", res.matrix,
                   _element_matrix(mesh, kern, VAC, OMEGA25, orders=ORDERS_C)[0])
    cpu_elements = time.process_time() - t0
    # (iv) the integral counts of the base commit
    log("AD_126_translation", "Q4x3", passes=passes, classes=classes, cell_pairs=len(pairs),
        near_pairs=res.near_pairs, far_pairs=res.far_pairs, n=len(mesh.rooftops),
        cpu_fill=cpu_fill, cpu_elements=cpu_elements)
    assert (res.near_pairs, res.far_pairs) == REF_Q4X3_COUNTS


S6 = 0.37 * MM
S6X3 = mom.Mesh(grid_cells(tuple(S6 + k * H for k in range(7)),
                           tuple(S6 + k * H for k in range(4)), 0.0))
"""Test b offset (WP-08d Sec. 14.1): 18 cells of side H on one level, the grid shifted by
0.37 mm off the origin so that float differences of `mesh.cells` coordinates are not exact."""


def test_AD_126_translation_offset():
    """AD-126 oracle (vi) (WP-08d Sec. 14.1; Sec. 6a, S1, D114): on S6X3 (18 cells of side H,
    one level, off the origin; vacuum, closed-form kernels, cheap orders) (i) guard, independent
    of `_relative_cells`: grouping the cell pairs of the plan by (`_classify` near flag, grid
    key) gives 5 near and 23 far classes, and some class has members with different float
    differences of `mesh.cells` in x and some in y (the mesh tells grid integers from float
    differences); (ii) every C[i, j], i <= j, equals a_element + v_element + l_element within
    REL_BLOCKS of the largest entry (D151; not independent: with (i) a check of the integer path of
    the fill)."""
    mesh = S6X3
    assert len(mesh.cells) == 18 and len({c[4] for c in mesh.cells}) == 1
    kern = closed_form_kernels(0.0, R.k0_of(OMEGA25))
    n = len(mesh.rooftops)
    # (i) guard
    pairs = _plan_cell_pairs(mesh)
    groups = {}
    for lo, hi in pairs:
        near = mom._classify(mesh.cells[lo], mesh.cells[hi])[0]
        groups.setdefault((near, _grid_key(mesh, lo, hi)), []).append((lo, hi))
    classes = (sum(1 for g in groups if g[0]), sum(1 for g in groups if not g[0]))
    assert classes == (5, 23)
    spread_x = sum(1 for m in groups.values()
                   if len({mesh.cells[h][0] - mesh.cells[lo][0] for lo, h in m}) > 1)
    spread_y = sum(1 for m in groups.values()
                   if len({mesh.cells[h][1] - mesh.cells[lo][1] for lo, h in m}) > 1)
    assert spread_x >= 1 and spread_y >= 1
    # (ii) C = a + v + l
    t0 = time.process_time()
    res = mom.z_matrix(mesh, kern, VAC, OMEGA25, orders=ORDERS_C, engine="python")
    cpu_fill = time.process_time() - t0
    _assert_matrix("AD_126_translation_offset", "S6X3", res.matrix,
                   _element_matrix(mesh, kern, VAC, OMEGA25, orders=ORDERS_C)[0])
    # (iii) log
    log("AD_126_translation_offset", "S6X3", classes=classes, classes_spread_x=spread_x,
        classes_spread_y=spread_y, cell_pairs=len(pairs), near_pairs=res.near_pairs,
        far_pairs=res.far_pairs, n=n, cpu_fill=cpu_fill)


# ======================================================= AD-126 the fill in arrays (WP-08l)


def _plain_fill(mesh, kernels, stack, omega, *, z_s=0, orders=None):
    """The oracle of `test_AD_126_arrays_identical`: C, near_pairs, far_pairs, max_cell_d and
    `reported` from a plain loop over the cell pairs of the elements (`_plan_cell_pairs`), one
    `_pair` per cell pair for the integrals this pair needs, all kept in a dict under the cell pair;
    no classes. The elements are summed from the term lists of `a_element` and `v_element`."""
    given = {} if orders is None else orders
    integrals = {}
    near = far = 0
    max_cell_d = 0.0
    reports = set(mom._wavelength_reports(mesh, stack, omega))
    for (lo, hi), kinds in _plan_cell_pairs(mesh).items():
        request = tuple((kind, mom._lookup(kernels, kind, mesh.cells[lo][4], mesh.cells[hi][4]),
                         tuple(sorted(kinds[kind]))) for kind in sorted(kinds))
        for one, res in mom._pair(request, stack, *mom._relative_cells(mesh, lo, hi)[1:],
                                  given).items():
            integrals[lo, hi, one] = res.value
            if res.rule == "near":
                near += 1
                max_cell_d = max(max_cell_d, res.cell_d)
            else:
                far += 1
            reports.update(res.reported)
    n = len(mesh.rooftops)
    c = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(i, n):
            total = 0j
            if not mom._perpendicular(mesh, i, j):
                weights_of, factor_of = mom._a_rules(mesh, i, j)
                for term in mom._element_terms(mesh, i, j, weights_of):
                    lo, t_lo, _, hi, t_hi, _ = term
                    total += factor_of(term) * integrals[lo, hi, ("g_a_xx", t_lo, t_hi)]
                total = mom._a_value(omega, total)
            weights_of, factor_of = mom._v_rules(mesh)
            total_v = 0j
            for term in mom._element_terms(mesh, i, j, weights_of):
                total_v += factor_of(term) * integrals[term[0], term[3], ("k_phi", "1", "1")]
            c[i, j] = c[j, i] = (total + mom._v_value(omega, total_v)
                                 + mom.l_element(mesh, i, j, z_s=z_s))
    return c, near, far, max_cell_d, tuple(sorted(reports))


def _uneven_grid(rng, columns, rows, length, width, z, keep):
    """A grid of columns x rows cells of random sides on length x width (each side 1 to 4 parts), of
    which each cell is kept with the probability `keep`."""
    edges = []
    for count, size in ((columns, length), (rows, width)):
        parts = np.concatenate([[0.0], np.cumsum(rng.uniform(1.0, 4.0, count))])
        edges.append([float(e) for e in parts / parts[-1] * size])
    return [c for c in grid_cells(*edges, z) if rng.random() < keep]


EDGE = 0.1 * H
L_CELLS = [c for c in grid_cells((0.0, EDGE, H, 1.5 * H, 2.0 * H, 2.5 * H, 3.5 * H - EDGE, 3.5 * H),
                                 (0.0, EDGE, H, 2 * H - EDGE, 2 * H), Z_SP)
           if c[0] < 1.5 * H or c[1] < H]
L_PATCH = mom.Mesh([L_CELLS[k] for k in np.random.default_rng(SEED).permutation(len(L_CELLS))])
"""An L-patch with narrow cells along its outer edges, within the box of P6-2L-U, its cells in a
random order, so that offsets of both signs occur."""
HALF_FUNCTIONS = mom.Mesh([(0.0, 0.0, H, H, Z_SP), (H, 0.0, 1.5 * H, H, Z_SP),
                           (1.5 * H, 0.0, 2.5 * H, H, Z_SP), (H, H, 1.5 * H, 1.25 * H, Z_SP),
                           (3 * H, 1.5 * H, 3.5 * H, 2 * H, Z_SP)])
"""Cells with one half function (0, 2, 3), one with three (1) and one without any (4)."""


BESIDE = mom.Mesh(grid_cells((0.0, 1.5 * H, 3.0 * H), (0.0, 2 * H), Z_SP)
                  + grid_cells((3.1 * H, 3.3 * H, 3.5 * H), (0.0, 0.2 * H), Z_SP2))
"""Two large cells and, on the lower level, two small ones beside them (WP-08n): the largest cell
size / d is that of pairs which the border rule takes although the cells do not touch."""
THIN_SIZE = 40.0 * MM
THIN = mom.Mesh(grid_cells((0.0, THIN_SIZE, 2 * THIN_SIZE, 2.5 * THIN_SIZE),
                           (0.0, THIN_SIZE, 1.5 * THIN_SIZE), 0.1 * MM))
"""Cells far larger than their distance to ground, for the reports of the product rule."""


@functools.lru_cache(maxsize=None)
def _fill_cases():
    """The meshes of `test_AD_126_arrays_identical` and `test_AD_126_blocks`, a list of (name, mesh,
    keyword arguments of `z_matrix`): all but "thin" lie within the box of P6-2L-U."""
    seeded = []
    for seed in range(6):
        rng = np.random.default_rng(SEED + seed)
        cells = _uneven_grid(rng, 5, 3, 3.5 * H, 2 * H, Z_SP, 0.8)
        if seed % 2:
            cells = cells[:9] + _uneven_grid(rng, 3, 2, 2.5 * H, H, Z_SP2, 0.9)
        seeded.append((f"seed {seed}", mom.Mesh(cells), {}))
    return [("L-patch", L_PATCH, {}), ("P6-2L-U", P6_2L_U, {"z_s": ZS_U}),
            ("one half function", HALF_FUNCTIONS, {}),
            ("one rooftop", mom.Mesh(cell_row([H, 1.5 * H], H, z=Z_SP)), {}),
            ("no rooftop", mom.Mesh([(0.0, 0.0, H, H, Z_SP)]), {}), *seeded,
            ("beside", BESIDE, {}),
            ("thin", THIN, {"orders": {**ORDERS_C, "n_o_thin": 2, "n_u_thin": 2}})]


def test_AD_126_arrays_identical(sp_kernels):
    """AD-126 (WP-08l Sec. 6, 6a; mom-assembly.md Sec. 5.6 'Translation classes', 'Storage'):
    near_pairs, far_pairs, max_cell_d and `reported` of `z_matrix` `==` those of a plain loop over
    the cell pairs without classes (`_plain_fill`), types included, and C within REL_BLOCKS of the
    largest entry of its C (D151). SP tables, 2.5 GHz: an L-patch with narrow edge cells, two levels
    with a Z_s per cell, cells with one half function, one rooftop, no rooftop, six seeded meshes of
    random sides with cells left out, three of them on two levels; and the product rule with a
    report. Guards: classes with more than one cell pair whose members need different integrals, and
    classes that differ in y only, in the sign of the x offset only and in that of the y offset
    only. The integrals come from the same `_pair` (the far ones of the fill from `_far_block`);
    what is checked is which one each entry takes."""
    mixed = 0
    for name, mesh, options in _fill_cases():
        kern = constant_kernels([0.1 * MM]) if name == "thin" else sp_kernels
        res = mom.z_matrix(mesh, kern, SP, OMEGA25, **options, engine="python")
        c, near, far, max_cell_d, reported = _plain_fill(mesh, kern, SP, OMEGA25, **options)
        _assert_matrix("AD_126_arrays_identical", name, res.matrix, c)
        got = (res.near_pairs, res.far_pairs, res.max_cell_d, res.reported)
        assert got == (near, far, max_cell_d, reported), name
        assert [type(one) for one in got] == [int, int, float, tuple]
        by_key = {}
        pairs = _plan_cell_pairs(mesh)
        for (lo, hi), kinds in pairs.items():
            by_key.setdefault(_grid_key(mesh, lo, hi), []).append(kinds)
        mixed += sum(1 for kinds in by_key.values() if any(one != kinds[0] for one in kinds))
        log("AD_126_arrays_identical", name, n=len(mesh.rooftops), cell_pairs=len(pairs),
            classes=len(by_key), near=near, far=far, max_cell_d=max_cell_d,
            reported=len(reported))
        if name == "beside":
            # guard: the largest cell size / d is that of a close pair that does not touch
            other = mom.cell_pair_integral(sp_kernels["k_phi", Z_SP2, Z_SP], SP, mesh.cells[1], "1",
                                           mesh.cells[2], "1")
            assert other.rule == "far" and "pair_tol" in other.orders
            assert other.cell_d > max_cell_d
    assert mixed > 10 and any(one.startswith("near pair") for one in reported)
    keys = {_grid_key(L_PATCH, lo, hi) for lo, hi in _plan_cell_pairs(L_PATCH)}
    assert any((*key[:6], -key[6], key[7]) in keys for key in keys if key[6])
    assert any((*key[:7], -key[7]) in keys for key in keys if key[7])
    assert len({key[:7] for key in keys}) < len(keys)


# ================================================ AD-126 the fill in blocks of cells (WP-08n)


PRODUCT = {"pair_rule": "product", "n_o": 2, "n_u": 2, "n_r": 2}
"""The product rule with cheap near orders; n_f and n_f_close, which differ, stay the defaults."""


def _orders_of(rule, options):
    """The orders of a case of `_fill_cases` for one of the two pair rules: with "product" those the
    case brings (the mesh "thin" needs its own to be cheap), else PRODUCT."""
    return {"pair_rule": "border"} if rule == "border" else options.get("orders", PRODUCT)


def _block_kernels(sp_kernels):
    """The kernel mappings of `test_AD_126_blocks`: "sp", the tables of the module, the same pieces
    for both kinds; "pieces", the G^A_xx tables with more and shorter pieces than those of K^Phi;
    "orders", both orders of the two levels as entries, the one with the observation point on the
    upper level at half the frequency and with shorter pieces (n_max = 8), so that an exchange of
    the two tables, or of their pieces, shows."""
    split = {("g_a_xx", *z): M.split_table(*z)
             for z in ((Z_SP2, Z_SP2), (Z_SP2, Z_SP), (Z_SP, Z_SP))}
    other = {(kind, Z_SP, Z_SP2): tables.kernel_table(kind, SP, 0.5 * OMEGA25, Z_SP, Z_SP2,
                                                      M.SP_RHO_MAX, tau_tab=SP_TAU, n_max=8)
             for kind in tables.KINDS}
    return {"sp": sp_kernels, "pieces": {**sp_kernels, **split}, "orders": {**sp_kernels, **other}}


@functools.lru_cache(maxsize=None)
def _fine_mesh():
    """Cells of 0.04 to 0.2 mm on two levels, their order mixed (WP-08n): many far cell pairs lie
    within one piece of a table, also of the short ones of `M.split_table`."""
    rng = np.random.default_rng(SEED + 10)
    cells = (_uneven_grid(rng, 8, 2, 1.5 * H, 0.4 * H, Z_SP, 1.0)
             + _uneven_grid(rng, 4, 1, H, 0.2 * H, Z_SP2, 1.0))
    return mom.Mesh([cells[k] for k in rng.permutation(len(cells))])


@functools.lru_cache(maxsize=None)
def _spread_mesh():
    """Four strips of five cells of 0.02 to 0.1 mm, two on each level, up to 1.5 mm apart, their
    cells in a mixed order (WP-08n fix round 1): far pairs of both orders of the levels that lie
    within one piece of the table of either order, pieces of different number."""
    rng = np.random.default_rng(SEED + 11)
    cells = []
    for x, y, z in ((0.0, 0.0, Z_SP), (1.2 * MM, 0.7 * MM, Z_SP), (0.1 * MM, 0.5 * MM, Z_SP2),
                    (0.8 * MM, 0.3 * MM, Z_SP2)):
        cells += [(x + c[0], y + c[1], x + c[2], y + c[3], z)
                  for c in _uneven_grid(rng, 5, 1, 0.5 * H, 0.1 * H, z, 1.0)]
    return mom.Mesh([cells[k] for k in rng.permutation(len(cells))])


@pytest.mark.parametrize("rule", ("border", "product"))
@pytest.mark.parametrize("group", ("first", "seeded", "levels", "joints"))
def test_AD_126_blocks(monkeypatch, sp_kernels, group, rule):
    """AD-126, D151 (WP-08n Sec. 4.4, 6, 6a; mom-assembly.md Sec. 5.6 'Fill by blocks of cells',
    steps 2 to 8): C with blocks of 1, 2, 5 and _CELL_BLOCK cells against a_element + v_element +
    l_element, each element by itself, within REL_BLOCKS of the largest entry; the counts, the
    largest cell size / d and the reports `==` for every size of the blocks, the last two `==` those
    of the elements. Both rules. The meshes of `test_AD_126_arrays_identical`; two levels whose
    order is not that of the cell indices, also with tables of different pieces for the two kinds
    and with a mapping that holds both orders of the levels with different tables and pieces; x
    currents on one level and y currents on the other, without the entry of G^A_xx between them;
    "joints", along x and along y: equal cells of h/4, h the height of the substrate, with the
    default tables, whose pieces meet at h, 2h, 4h ..., so that many of the few distances fall on a
    joint and the last digit of a side decides which piece gives the value (review of WP-08j-2,
    finding 1). Not independent (the same rules and tables on both sides)."""
    of_name = _block_kernels(sp_kernels)
    cases = [(name, mesh, options, of_name["sp"]) for name, mesh, options in _fill_cases()]
    if group == "levels":
        crossed = {key: kernel for key, kernel in sp_kernels.items()
                   if key != ("g_a_xx", Z_SP2, Z_SP)}
        seed_3 = next(mesh for name, mesh, *_ in cases if name == "seed 3")
        cases = [("mixed", MIXED_2L, {"z_s": ZS_U}, of_name["sp"]),
                 ("mixed, pieces", MIXED_2L, {}, of_name["pieces"]),
                 ("mixed, both orders", MIXED_2L, {}, of_name["orders"]),
                 ("seed 3, pieces", seed_3, {}, of_name["pieces"]),
                 ("fine, pieces", _fine_mesh(), {}, of_name["pieces"]),
                 ("fine, both orders", _fine_mesh(), {}, of_name["orders"]),
                 ("spread, both orders", _spread_mesh(), {}, of_name["orders"]),
                 ("crossed", CROSSED, {}, crossed)]
    elif group == "joints":
        cases = []
        for name, columns, rows in (("strip along x", 12, 1), ("strip along y", 1, 12),
                                    ("12 x 3", 12, 3)):
            mesh = mom.Mesh(grid_cells(*([0.2 * MM * k for k in range(count + 1)]
                                         for count in (columns, rows)), Z_SP))
            cases.append((name, mesh, {}, mom.mesh_kernels(mesh, SP, OMEGA25)))
    else:
        cases = [case for case in cases if case[0].startswith("seed") == (group == "seeded")]
    found, given = {}, {}
    far_groups = mom._far_groups

    def recorded(name):
        """`_far_groups`, which keeps (kernels, pieces, p, q, numbers of points) of every group."""
        def groups(kernels, p, q, points):
            result = far_groups(kernels, p, q, points)
            given.setdefault(name, []).extend((kernels, pieces, p[:, members], q[:, members],
                                               numbers) for members, numbers, pieces in result)
            return result
        return groups

    for name, mesh, options, kern in cases:
        if name == "thin":
            kern = constant_kernels([0.1 * MM])
        options = {**options, "orders": _orders_of(rule, options)}
        c, results = _element_matrix(mesh, kern, SP, OMEGA25, **options)
        texts = {text for one in results for text in one.reported}
        first = None
        for block in (None, 1, 2, 5):
            with monkeypatch.context() as patch:
                if block is not None:
                    patch.setattr(mom, "_CELL_BLOCK", block)
                patch.setattr(mom, "_far_groups", recorded(name))
                res = mom.z_matrix(mesh, kern, SP, OMEGA25, **options, engine="python")
            _assert_matrix("AD_126_blocks", f"{name}, {rule}, blocks of {block}", res.matrix, c)
            counts = (res.near_pairs, res.far_pairs, res.max_cell_d, res.reported)
            first = first or counts
            assert counts == first, (name, block)
        assert first[2] == max((one.max_cell_d for one in results), default=0.0)
        assert texts <= set(first[3])
        found[name] = c
    if group == "levels":
        # guards: the two orders of the levels differ, and so do the tables of G^A_xx
        scale = np.max(np.abs(found["mixed, pieces"]))
        plain = mom.z_matrix(MIXED_2L, of_name["sp"], SP, OMEGA25,
                             orders=_orders_of(rule, {}), engine="python").matrix
        for name, least in (("mixed, both orders", 1.0e-6), ("mixed, pieces", 10 * REL_BLOCKS)):
            assert np.max(np.abs(found[name] - plain)) > least * scale, name
        # guards: pieces given for both kinds, different ones, and one for K^Phi only; both n_f of
        # the product rule, or several numbers of points of the few distances, not always the same
        # for x and y
        pieces = {one[1] for one in given["fine, pieces"]}
        assert any(None not in one and one[0] != one[1] for one in pieces)
        assert any(one[0] is None and one[1] is not None for one in pieces)
        numbers = {one[4] for one in given["fine, pieces"]}
        if rule == "product":
            assert numbers == {(mom.N_F_CLOSE,), (mom.N_F,)}
        else:
            assert len(numbers) > 10 and any(m_x != m_y for m_x, m_y in numbers)
        # guards: far pairs with the observation cell on the later level; in the second mesh many
        # have a piece given, of another number than their piece of the table of the other order
        table = sp_kernels["k_phi", Z_SP2, Z_SP]
        for name, least in (("fine, both orders", 0), ("spread, both orders", 10)):
            backward, other_piece = 0, 0
            for kernels, one, p, q, _ in given[name]:
                if (kernels[1].z_m, kernels[1].z_n) != (Z_SP, Z_SP2):
                    continue
                backward += p.shape[1]
                if one[1] is not None:
                    of_other = [M.piece_by_hand(table, *pair) for pair in zip(p.T, q.T)]
                    other_piece += sum(piece not in (None, one[1]) for piece in of_other)
            # the four fills of the case together
            log("AD_126_blocks", f"{name}, {rule}", backward=backward // 4,
                other_piece=other_piece // 4)
            assert backward > 4 * 20 and other_piece >= 4 * least, name


@pytest.mark.parametrize("far_rule", ("moments", "product"))
def test_AD_126_far_parts(monkeypatch, sp_kernels, far_rule):
    """AD-126, D150 (mom-assembly.md Sec. 5.6 'Fill by blocks of cells' step 2; review of WP-08j-2):
    the far pairs of a group taken in parts of _FAR_BLOCK // 8 pairs. The meshes of the other tests
    are too small for a second part, so _FAR_BLOCK is made smaller: parts of at most 5 pairs and of
    one pair. The whole result `==` that with one part per group, bit for bit, and every far pair
    given to the rule once. Two levels, cells in a mixed order; both far rules."""
    mesh = _spread_mesh()
    lengths = []
    name = {"moments": "_far_moments", "product": "_far_block"}[far_rule]
    original = getattr(mom, name)

    def recorded(*args):
        """The third argument, the offsets or the observation cells, has a column per pair."""
        lengths.append(args[2].shape[1])
        return original(*args)

    monkeypatch.setattr(mom, name, recorded)

    def fill():
        lengths.clear()
        res = mom.z_matrix(mesh, sp_kernels, SP, OMEGA25, orders={"far_rule": far_rule},
                           engine="python")
        return res, list(lengths)

    whole, groups = fill()
    # guard: groups of three parts and more, the last one not full
    assert any(length > 10 and length % 5 for length in groups)
    for largest in (5, 1):
        monkeypatch.setattr(mom, "_FAR_BLOCK", len(mom._BASIC) * largest)
        res, parts = fill()
        assert np.array_equal(res.matrix, whole.matrix), largest
        assert (res.near_pairs, res.far_pairs) == (whole.near_pairs, whole.far_pairs)
        assert max(parts) == largest and sum(parts) == sum(groups) and len(parts) > len(groups)
    log("AD_126_far_parts", far_rule, pairs=sum(groups), groups=len(groups), largest=max(groups))


def test_AD_126_symmetric(monkeypatch, sp_kernels):
    """AD-126 (WP-08n Sec. 6, 6a; mom-assembly.md Sec. 5.6 step 8, 'Fill by blocks of cells'): C ==
    C^T, bit for bit, on every mesh of the file, with both pair rules, a Z_s per cell, and tables
    that differ for the two orders of two levels; with the default _CELL_BLOCK and, as the transpose
    is added by blocks of as many rows, with 5."""
    cases = _fill_cases() + [
        ("P6", P6, {}), ("P6-2L", P6_2L, {}), ("mixed", MIXED_2L, {"z_s": ZS_U}),
        ("crossed", CROSSED, {}), ("Q4x3", Q4X3, {}), ("two axes", TWO_AXES, {}),
        ("S6X3", S6X3, {"z_s": 0.01 + 0.02j})]
    of_name = _block_kernels(sp_kernels)
    for name, mesh, options in cases:
        z = {cell[4] for cell in mesh.cells}
        kern = of_name["orders"] if z <= {Z_SP, Z_SP2} else constant_kernels(z)
        stack = VAC if z == {0.0} else SP
        for rule in ("border", "product"):
            given = {**options, "orders": _orders_of(rule, options)}
            for block in (mom._CELL_BLOCK, 5):
                with monkeypatch.context() as patch:
                    patch.setattr(mom, "_CELL_BLOCK", block)
                    c = mom.z_matrix(mesh, kern, stack, OMEGA25, **given, engine="python").matrix
                assert c.shape == (len(mesh.rooftops),) * 2 and np.all(np.diag(c) != 0.0), name
                assert np.array_equal(c, c.T), (name, rule, block)
    log("AD_126_symmetric", "all", meshes=len(cases))


TIE_CELL = (100, 1300)
"""The sides of a cell of `test_AD_126_tie` in um, at a pitch of 100 um in x: diameter
sqrt(100^2 + 1300^2) um."""
TIE_GAPS = {1: (1300, 100), 2: (200, 2600)}
"""The gaps (x, y) in um exactly 1 and 2 diameters long; formed from floats, the two lengths differ
by their rounding."""
REL_TIE = 1.0e-6
"""`test_AD_126_tie`: the entry against the sum by hand, relative to the largest term; far above the
errors of the rules (rounding, and D136 for the border rule) and far below the difference between
the two rules of a limit (guard in the test)."""


def test_AD_126_tie():
    """AD-126, D150 (WP-08n Sec. 4.3, 6; mom-assembly.md Sec. 5.6 'Which rule'): a pair whose gap is
    exactly BORDER_GAP or FAR_CLOSE_DIAMETERS diameters belongs to the closer range, in both orders
    of the cells and at 100 places on the grid: by the `orders` of `cell_pair_integral`, and in the
    fill by the entry C[0, 1] of two rooftops. K = rho^2, for which the border rule and n_f = 2 are
    exact and n_f = 1 is not, so the settings of the two sides of a limit give different entries.
    By hand: the entry from the sums over the nodes (`far_rule_by_hand`) of its four cell pairs, two
    of them on the limit, one closer and one farther. Guard: the entry with the two pairs on the
    other side differs by far more than the tolerance."""
    um = 1.0e-6
    a, b = TIE_CELL
    kern = {(kind, 0.0, 0.0): R.SquareKernel(kind, True, 1.0) for kind in tables.KINDS}
    rng = np.random.default_rng(SEED)
    places = [(0, 0)] + [tuple(int(v) for v in rng.integers(-10**5, 10**5, 2)) for _ in range(99)]
    # per limit: the orders given, the orders a pair reports on its closer side, and the number of
    # nodes by which the hand sum gives the value of the closer and of the farther side
    limits = {1: ({"pair_rule": "border", "n_f_close": 1}, {"pair_tol": mom.PAIR_TOL}),
              2: ({"pair_rule": "border", "n_f_close": 2, "n_f": 1}, {"n_f": 2})}
    rounded = {1: set(), 2: set()}
    for limit, (gx, gy) in TIE_GAPS.items():
        orders, closer = limits[limit]
        # two rooftops of cells 0, 1 and 2, 3 along x; the pairs (0, 2), (1, 3) lie on the limit
        ix = [0, a, a + gx, 2 * a + gx]
        iy = [0, 0, b + gy, b + gy]
        diameter = math.hypot(a, b)
        gaps = {(p, q): math.hypot(ix[q] - ix[p] - a, gy) for p in (0, 1) for q in (2, 3)}
        assert sum(gap == pytest.approx(limit * diameter, rel=1e-12) for gap in gaps.values()) == 2
        by_hand = {}
        for tie_nodes in (2, 1):
            c = 0j
            largest = 0.0
            for (p, q), gap in gaps.items():
                cells = [(ix[k] * um, iy[k] * um, (ix[k] + a) * um, (iy[k] + b) * um, 0.0)
                         for k in (p, q)]
                on_limit = gap == pytest.approx(limit * diameter, rel=1e-12)
                n = tie_nodes if on_limit else 2 if gap < limit * diameter else 1
                weights = ("+x" if p == 0 else "-x", "+x" if q == 2 else "-x")
                sums = M.far_rule_by_hand(kern["k_phi", 0.0, 0.0], *cells,
                                          (("1", "1"), weights), n)
                sign = (1.0 if p == 0 else -1.0) * (1.0 if q == 2 else -1.0)
                v = sign * sums["1", "1"] / (a * b * um**2) ** 2 / (1j * OMEGA1 * tl.EPS_0)
                c += v + 1j * OMEGA1 * tl.MU_0 * sums[weights] / (b * um) ** 2
                largest = max(largest, abs(v))
            by_hand[tie_nodes] = c
        tol = REL_TIE * largest
        assert abs(by_hand[2] - by_hand[1]) > 1.0e3 * tol
        worst = 0.0
        for sx, sy in places:
            cells = [((sx + ix[k]) * um, (sy + iy[k]) * um, (sx + ix[k] + a) * um,
                      (sy + iy[k] + b) * um, 0.0) for k in range(4)]
            for p, q in ((0, 2), (2, 0), (1, 3), (3, 1)):
                res = mom.cell_pair_integral(kern["k_phi", 0.0, 0.0], VAC, cells[p], "1", cells[q],
                                             "1", orders=orders)
                assert (res.rule, res.orders) == ("far", closer), (limit, sx, sy, p, q)
                _, gap, size = mom._classify(cells[p], cells[q])
                rounded[limit].add((gap > limit * size) - (gap < limit * size))
            for order in ((0, 1, 2, 3), (2, 3, 0, 1), (3, 0, 2, 1)):
                mesh = mom.Mesh([cells[k] for k in order])
                assert len(mesh.rooftops) == 2
                c = mom.z_matrix(mesh, kern, VAC, OMEGA1, orders=orders, engine="python").matrix
                worst = max(worst, abs(c[0, 1] - by_hand[2]))
        log("AD_126_tie", f"{limit} diameters", worst=worst / largest, tol=REL_TIE,
            other_side=abs(by_hand[2] - by_hand[1]) / largest, rounding=sorted(rounded[limit]))
        assert worst <= tol
        # guard: without the margin, rounding puts some of these pairs on each side
        assert {1, -1} <= rounded[limit]


def _with_wavelength(kern):
    """The kernel objects of `constant_kernels` with the attribute `wavelength`, so that their far
    pairs take the few distances (Sec. 5.6 'Which far rule'): that of SP at 2.5 GHz."""
    for kernel in kern.values():
        kernel.wavelength = 57.6 * MM
    return kern


def _smallest(row, n_min):
    """The smallest mesh of `row(count)`, two cells across and `count` long, with N >= n_min."""
    count = 2
    while 3 * count - 2 < n_min:
        count += 1
    mesh = mom.Mesh(row(count))
    assert len(mesh.rooftops) == 3 * count - 2
    return mesh


@pytest.mark.parametrize("case", ("equal", "unequal", "strip", "strip, product"))
def test_AD_126_fill_memory(monkeypatch, case):
    """AD-126, D148 (WP-08l Sec. 6, WP-08n Sec. 4a, WP-08j-2 Sec. 4a; mom-assembly.md Sec. 5.6
    'Storage'): the peak of the memory that `z_matrix` allocates (`tracemalloc`: NumPy's arrays and
    every Python object), the matrix included, is at most 4 matrices of 16 N^2 bytes. equal: N =
    802, two cells across, cells of 0.1 mm, real tables. unequal: N = 802, two rows of narrow cells
    of different width, all of different length, so that nearly every close pair is a translation
    class of its own and nearly every far pair has sides of its own. strip: N = 900, one cell
    across, the most cells per rooftop, all of different length, the most side pairs per block; the
    close pairs by fixed numbers in place of the border rule, which is slow while the memory is
    traced (its classes are kept all the same). These three by the few distances. strip, product: N
    = 1000, one cell across, by the product rule with cheap orders. All but the first with fixed
    values by a kernel object; the first two with the default orders, so that the many close pairs
    of the border rule are part of it."""
    rng = np.random.default_rng(SEED)
    orders = ORDERS_C

    def lengths(count):
        return [float(x) for x in np.concatenate([[0.0], np.cumsum(rng.uniform(0.02, 0.2, count))])
                * MM]

    if case == "equal":
        mesh = _smallest(lambda count: grid_cells(
            [0.1 * MM * k for k in range(count + 1)], [0.0, 0.1 * MM, 0.2 * MM], Z_SP), 800)
        kern = mom.mesh_kernels(mesh, SP, OMEGA25, tau_tab=1.0e-3)
        orders = None
    elif case == "unequal":
        rows = [0.0, 0.05 * MM, 0.35 * MM]
        mesh = _smallest(lambda count: grid_cells(lengths(count), rows, Z_SP), 800)
        kern = _with_wavelength(constant_kernels([Z_SP]))
        orders = None
    elif case == "strip":
        mesh = mom.Mesh(grid_cells(lengths(901), [0.0, 0.1 * MM], Z_SP))
        kern = _with_wavelength(constant_kernels([Z_SP]))
        orders = None
        monkeypatch.setattr(mom, "_border_rule", lambda request, p, q, tol: {
            (kind, *pair): 1.0 + 0j for kind, _, pairs in request for pair in pairs})
    else:
        # eight different lengths: few near passes, which are slow while the memory is traced
        steps = np.tile(np.diff(lengths(8)), 126)[:1001]
        xs = [float(x) for x in np.concatenate([[0.0], np.cumsum(steps)])]
        mesh = mom.Mesh(grid_cells(xs, [0.0, 0.1 * MM], Z_SP))
        kern = constant_kernels([Z_SP])
    n = len(mesh.rooftops)
    assert n == {"strip": 900, "strip, product": 1000}.get(case, 802)
    calls = collections.Counter()
    for name in ("_far_moments", "_far_block"):
        monkeypatch.setattr(mom, name, counted(calls, name, getattr(mom, name)))
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        res = mom.z_matrix(mesh, kern, SP, OMEGA25, orders=orders, engine="python")
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert res.matrix.shape == (n, n)
    assert set(calls) == {"_far_block" if case == "strip, product" else "_far_moments"}
    matrices = peak / (16 * n**2)
    log("AD_126_fill_memory", case, n=n, matrices=matrices, tol=FILL_MATRICES)
    assert 1.0 < matrices <= FILL_MATRICES


def test_AD_126_large_grid():
    """AD-126 (WP-08l Sec. 4a, 6, WP-08n; conventions Sec. 2, D114): the translation keys of the
    fill at the ends of the grid range, |k| < 2^51, `==` those formed from Python integers, exact;
    the cells, the position and the rule of every pair those of `_relative_cells` and `_classify`.
    Cells with sides from 1 to 2^51 and offsets up to 2^52 - 5 on two levels, some of which differ
    in the last grid unit only. Every cell is given a half function (`_fill_plan` with made-up
    ones)."""
    top = 2**51 - 1
    ints = [(-top, -top, -top + 1, -top + 3), (top - 1, top - 3, top, top),
            (top - 2, top - 3, top - 1, top), (-top, 0, -1, 2), (0, 0, top - 1, 2),
            (-top, 5, -1, 7), (0, 5, top - 1, 7), (0, 8, top - 1, 9), (7, top - 9, 8, top - 6),
            (7, top - 6, 8, top - 3), (-top + 1, -top + 3, -top + 2, -top + 6)]
    cells = [(*map(float, c), z) for z in (0.0, 1.0) for c in ints[:len(ints) - 3 * int(z)]]
    mesh = mom.Mesh(cells, grid=1)
    ints = [tuple(int(v) for v in c) for c in cells]
    assert [tuple(int(v) for v in (*row[0], *row[2])) + (int(z),) for row, z in
            zip(mesh.blocks[0].vertices, mesh.cell_level)] == ints
    halves = tuple(("x", ((cell, "+x", 1.0, 1.0, 1.0, 1.0),)) for cell in range(len(ints)))
    plan = mom._fill_plan(mesh, halves, constant_kernels([0.0, 1.0], rho_max=2.0**54))
    assert plan.cells.tolist() == list(range(len(ints))) and plan.corners.dtype == np.int64
    of_levels = {level: slice(*places) for level, places in plan.spans.items()}
    assert of_levels == {0: slice(0, 11), 1: slice(11, 19)}
    seen = set()
    count = 0
    for level, rows in of_levels.items():
        for columns in list(of_levels.values())[level:]:
            pairs = mom._block_pairs(mesh, plan, rows, columns)
            assert pairs.key.dtype == np.int64
            corners = mom._relative_corners(pairs.key, 1)
            for m, k in zip(*np.nonzero(pairs.present)):
                lo, hi = rows.start + int(m), columns.start + int(k)
                a, b = ints[lo], ints[hi]
                key = (a[4], b[4], a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], b[0] - a[0],
                       b[1] - a[1])
                exact, p, q = mom._relative_cells(mesh, lo, hi)
                assert key == exact == (a[4], b[4], *pairs.key[:, m, k].tolist())
                assert [tuple(one[:, m, k].tolist()) for one in corners] == [p[:4], q[:4]]
                near, gap, diameter = mom._classify(p, q)
                assert (pairs.near[m, k], pairs.border[m, k], pairs.closer[m, k]) == (
                    near, mom._within(gap, 1, diameter), mom._within(gap, 2, diameter)), (lo, hi)
                seen.add(key)
                count += 1
    assert count == 19 * 20 // 2
    assert 40 < len(seen) < count and max(key[6] for key in seen) > 2**52 - 5
    assert any((*key[:6], key[6] + 1, key[7]) in seen for key in seen)
    log("AD_126_large_grid", "grid = 1", cell_pairs=count, classes=len(seen))


def test_AD_126_kernel_check_order():
    """AD-126 (WP-08l Sec. 4.1, WP-08n Sec. 4.4): the kernel objects are checked on `Mesh.cells`
    before the first integral, once per ordered pair of levels and kind, with the cell pair of the
    largest distance. Four cells in a row, rho_max below the reach of the pairs (0, 2), (0, 3), (1,
    3): the message names cells 0 and 3, the farthest pair, and the rho_max of the G^A table; with
    the K^Phi table alone too short, that of K^Phi. The farthest pair counts also where it does not
    need the kind itself, and each order of two levels has its own table and its own farthest pair.
    A rho_max equal to the largest distance of the float cells passes, although the distance formed
    from grid integers lies above it by a rounding error for some of the 40 seeded meshes."""
    lengths = [H, 1.5 * H, H, H]
    mesh = mom.Mesh(cell_row(lengths, H, z=Z_SP))
    kern = {key: _Raising(key[0], True, 10.0) for key in constant_kernels([Z_SP])}
    reach = math.hypot(2.5 * H, H)
    for rho_a, rho_phi, named in ((1.01 * reach, 1.02 * reach, 1.01 * reach),
                                  (10.0, 1.02 * reach, 1.02 * reach)):
        kern["g_a_xx", Z_SP, Z_SP].rho_max = rho_a
        kern["k_phi", Z_SP, Z_SP].rho_max = rho_phi
        with pytest.raises(ValueError) as error:
            mom.z_matrix(mesh, kern, SP, OMEGA25, engine="python")
        far = mom._max_lateral(mesh.cells[0], mesh.cells[3])
        assert str(error.value) == (f"kernel rho_max = {named!r} is below the largest "
                                    f"lateral distance {far!r} between the cells "
                                    f"{mesh.cells[0]!r} and {mesh.cells[3]!r}")
    # the farthest pair of the levels counts whether it needs the kind or not: the cells 0 and 3 of
    # `TWO_AXES` share no axis
    kern = {key: _Raising(key[0], True, 10.0) for key in constant_kernels([0.0])}
    kern["g_a_xx", 0.0, 0.0].rho_max = math.hypot(2 * H, 2 * H)
    with pytest.raises(ValueError) as error:
        mom.z_matrix(TWO_AXES, kern, VAC, OMEGA25, engine="python")
    assert str(error.value).endswith(f"{TWO_AXES.cells[0]!r} and {TWO_AXES.cells[3]!r}")
    # both orders of two levels, each table with the pairs whose observation cell is on its level
    for level_p, level_q in ((Z_SP2, Z_SP), (Z_SP, Z_SP2)):
        both = {key: _Raising(key[0], key[1] == key[2], 10.0)
                for key in constant_kernels([Z_SP2, Z_SP])}
        both.update({(kind, Z_SP, Z_SP2): _Raising(kind, False, 10.0) for kind in tables.KINDS})
        both["k_phi", level_p, level_q].rho_max = 0.5 * H
        with pytest.raises(ValueError) as error:
            mom.z_matrix(MIXED_2L, both, SP, OMEGA25, engine="python")
        far = max(mom._max_lateral(p, q) for lo, p in enumerate(MIXED_2L.cells)
                  for q in MIXED_2L.cells[lo:] if (p[4], q[4]) == (level_p, level_q))
        assert f"below the largest lateral distance {far!r} between" in str(error.value)
    kern = {key: _Raising(key[0], True, 10.0) for key in constant_kernels([Z_SP])}
    missing = {key: kernel for key, kernel in kern.items() if key[0] == "g_a_xx"}
    with pytest.raises(ValueError, match="kernels has no entry for .'k_phi'"):
        mom.z_matrix(mesh, missing, SP, OMEGA25, engine="python")
    # a mesh on which a relative distance is larger than the distance of the cells by rounding
    rng = np.random.default_rng(SEED)
    larger = 0
    for _ in range(40):
        x0, a, b, c = (float(v) for v in rng.uniform(0.1, 3.0, 4) * MM)
        mesh = mom.Mesh([(x0, 0.0, x0 + a, H, 0.0), (x0 + a, 0.0, x0 + a + b, H, 0.0),
                         (x0 + a + b, 0.0, x0 + a + b + c, H, 0.0)])
        reach = max(mom._max_lateral(p, q) for p in mesh.cells for q in mesh.cells)
        larger += mom._max_lateral(*mom._relative_cells(mesh, 0, 2)[1:]) > reach
        kern = closed_form_kernels(0.0, R.k0_of(OMEGA25), rho_max=reach)
        mom.z_matrix(mesh, kern, VAC, OMEGA25, orders=ORDERS_C, engine="python")
    assert larger > 0


def _images(cells):
    """The cells under the eight symmetries of the square: x and y mirrored and exchanged."""
    for flip_x in (False, True):
        for flip_y in (False, True):
            for swap in (False, True):
                out = []
                for x0, y0, x1, y1, z in cells:
                    if flip_x:
                        x0, x1 = -x1, -x0
                    if flip_y:
                        y0, y1 = -y1, -y0
                    out.append((y0, x0, y1, x1, z) if swap else (x0, y0, x1, y1, z))
                yield out


def test_AD_126_farthest_pair():
    """AD-126 (WP-08n Sec. 4.4, 4a): a rho_max just below the largest lateral distance of two cells
    is refused before any integral, and the message names these two cells, wherever they lie: in a
    row whose ends are neither the first nor the last cell; and with the cells of lower index on the
    right, the others in two rows of different lengths on the left, where the farthest cell is not
    the one farthest along x. Both in all eight mirror images and exchanges of x and y. A rho_max
    equal to that distance passes the check (the kernel object is then called). By hand: the pair;
    and the largest of `_max_lateral` over all pairs."""
    ends = [0.0]
    for length in (H, 1.5 * H, H, H, 0.75 * H):
        ends.append(ends[-1] + length)
    row = [(ends[k], 0.0, ends[k + 1], H, 0.0) for k in (2, 0, 4, 1, 3)]
    rows = [(3 * H, 0.0, 4 * H, H, 0.0), (4 * H, 0.0, 5 * H, H, 0.0),
            (0.0, 0.0, 0.7 * H, H, 0.0), (0.7 * H, 0.0, 1.8 * H, H, 0.0),
            (0.2 * H, 1.5 * H, 1.3 * H, 2.5 * H, 0.0), (1.3 * H, 1.5 * H, 2.2 * H, 2.5 * H, 0.0)]
    for cells, pair in ((row, (1, 2)), (rows, (1, 4))):
        for image in _images(cells):
            mesh = mom.Mesh(image)
            assert {cell for one in mesh.rooftops for cell in one[:2]} == set(range(len(cells)))
            by_distance = sorted((mom._max_lateral(mesh.cells[lo], mesh.cells[hi]), lo, hi)
                                 for lo in range(len(cells)) for hi in range(lo, len(cells)))
            largest = by_distance[-1][0]
            assert by_distance[-1][1:] == pair and by_distance[-2][0] < 0.99 * largest
            for kind in tables.KINDS:
                kern = {(one, 0.0, 0.0): _Raising(one, True, 10.0) for one in tables.KINDS}
                kern[kind, 0.0, 0.0].rho_max = largest * (1.0 - 1.0e-12)
                with pytest.raises(ValueError) as error:
                    mom.z_matrix(mesh, kern, VAC, OMEGA25, engine="python")
                assert str(error.value).endswith(
                    f"lateral distance {largest!r} between the cells {mesh.cells[pair[0]]!r} and "
                    f"{mesh.cells[pair[1]]!r}")
                kern[kind, 0.0, 0.0].rho_max = largest
                with pytest.raises(AssertionError, match="kernel called"):
                    mom.z_matrix(mesh, kern, VAC, OMEGA25, engine="python")
    log("AD_126_farthest_pair", "two meshes", images=8)


def test_AD_126_missing_integral(monkeypatch):
    """WP-08l Sec. 4.1, WP-08n Sec. 4a: an integral that the matrix uses and that is nan stops the
    fill with a ValueError that names the rule, the kind, the weights and the two cells; there is no
    nan or other value in C. The nan comes from a replaced `_far_block` and, for the close pairs,
    from a replaced `_pair` (product rule) or `_border_rule`, once in K^Phi and once in an integral
    of G^A; if both give one, the close pair is named. A nan in G^A of a pair of cells without a
    common axis, which no entry uses, changes nothing, far or, with the border rule, close
    (WP-08o)."""
    pair, far_block, border_rule = mom._pair, mom._far_block, mom._border_rule
    mesh = mom.Mesh(grid_cells((0.0, H, 2 * H, 3 * H), (0.0, H, 2 * H, 3 * H), Z_SP))
    border = {"pair_rule": "border"}

    def bad_pair(bad):
        def changed(request, stack, p, q, given):
            results = pair(request, stack, p, q, given)
            if q[0] > p[0] and q[1] > p[1]:
                results[bad] = mom.PairResult(complex(math.nan, 0.0), "near", {}, 0.0, 0, ())
            return results
        return changed

    def bad_border(bad, where):
        """nan in the integral `bad` of the pairs where(p, q) of every array."""
        def changed(request, p, q, tol):
            values = border_rule(request, p, q, tol)
            values[bad][where(p, q)] = complex(math.nan, 0.0)
            return values
        return changed

    def bad_block(bad):
        def changed(kern, pieces, p, q, n_f):
            values = far_block(kern, pieces, p, q, n_f)
            values[mom._BASIC.index(bad), -1] = complex(0.0, math.inf)
            return values
        return changed

    for bad in (("k_phi", "1", "1"), ("g_a_xx", "+y", "1"), ("g_a_xx", "+x", "+x")):
        text = f"{bad[0]!r} with the weights {bad[1]!r}, {bad[2]!r} of the cells "
        monkeypatch.setattr(mom, "_far_block", bad_block(bad))
        with pytest.raises(ValueError) as error:
            mom.z_matrix(mesh, constant_kernels([Z_SP]), SP, OMEGA25, orders=ORDERS_C,
                         engine="python")
        message = str(error.value)
        assert message.startswith(f"cell-pair integral (far rule) is nan or inf, {text}"), message
        cells = message.split(" of the cells ")[1].split(":")[0]
        lo, hi = (int(one) for one in cells.split(" and "))
        assert lo < hi and not mom._classify(mesh.cells[lo], mesh.cells[hi])[0]
        monkeypatch.setattr(mom, "_pair", bad_pair(bad))
        monkeypatch.setattr(mom, "_border_rule", bad_border(
            bad, lambda p, q: (q[0] > p[0]) & (q[1] > p[1])))
        for orders, rule in ((ORDERS_C, "near"), (border, "border")):
            with pytest.raises(ValueError) as error:
                mom.z_matrix(mesh, constant_kernels([Z_SP]), SP, OMEGA25, orders=orders,
                             engine="python")
            assert str(error.value).startswith(
                f"cell-pair integral ({rule} rule) is nan or inf, {text}0 and 4"), rule
        monkeypatch.setattr(mom, "_pair", pair)
        monkeypatch.setattr(mom, "_border_rule", border_rule)
    monkeypatch.setattr(mom, "_far_block", far_block)
    kern = closed_form_kernels(0.0, R.k0_of(OMEGA25))
    want = mom.z_matrix(TWO_AXES, kern, VAC, OMEGA25, orders=ORDERS_C, engine="python").matrix

    def unused(kern, pieces, p, q, n_f):
        values = far_block(kern, pieces, p, q, n_f)
        values[[one[0] == "g_a_xx" for one in mom._BASIC]] = math.nan
        return values

    monkeypatch.setattr(mom, "_far_block", unused)
    c = mom.z_matrix(TWO_AXES, kern, VAC, OMEGA25, orders=ORDERS_C, engine="python").matrix
    assert np.array_equal(c, want) and np.isfinite(c).all() and c[0, 1] != 0.0
    monkeypatch.setattr(mom, "_far_block", far_block)
    # the border rule: a rooftop along x (cells 0, 1), one along y (2, 3), half a cell between them
    mesh = mom.Mesh([(0.0, 0.0, H, H, 0.0), (H, 0.0, 2 * H, H, 0.0),
                     (2.5 * H, 0.0, 3.5 * H, H, 0.0), (2.5 * H, H, 3.5 * H, 2 * H, 0.0)])
    assert [roof[:2] for roof in mesh.rooftops] == [(0, 1), (2, 3)]
    want = mom.z_matrix(mesh, kern, VAC, OMEGA25, orders=border, engine="python").matrix
    hit = []

    def apart(p, q):
        hit.append(int(np.sum(q[0] > p[2])))
        return q[0] > p[2]

    for bad in mom._BASIC:
        hit.clear()
        monkeypatch.setattr(mom, "_border_rule", bad_border(bad, apart))
        if bad[0] == "g_a_xx":
            c = mom.z_matrix(mesh, kern, VAC, OMEGA25, orders=border, engine="python").matrix
            assert np.array_equal(c, want) and np.isfinite(c).all() and c[0, 1] != 0.0
        else:    # every pair needs K^Phi
            with pytest.raises(ValueError) as error:
                mom.z_matrix(mesh, kern, VAC, OMEGA25, orders=border, engine="python")
            assert str(error.value).startswith("cell-pair integral (border rule) is nan or inf, "
                                               "'k_phi' with the weights '1', '1' of the cells 1 "
                                               "and 2")
        assert sum(hit) == 2, bad    # the close ones, cell 1 with 2 and with 3
    # the same nan in the pair of the two cells along x
    for bad in (("g_a_xx", "1", "1"), ("g_a_xx", "+x", "+x")):
        monkeypatch.setattr(mom, "_border_rule", bad_border(bad, lambda p, q: q[0] == p[2]))
        with pytest.raises(ValueError) as error:
            mom.z_matrix(mesh, kern, VAC, OMEGA25, orders=border, engine="python")
        assert str(error.value).startswith(f"cell-pair integral (border rule) is nan or inf, "
                                           f"{bad[0]!r} with the weights {bad[1]!r}, {bad[2]!r} of "
                                           "the cells 0 and 1")


# The entries i <= j of C (row by row), near_pairs, far_pairs and max_cell_d of
# mom.z_matrix(P6_2L_U, mom.mesh_kernels(P6_2L_U, SP, OMEGA25, tau_tab=SP_TAU), SP, OMEGA25,
# z_s=ZS_U) (the fixture `p6_2lu_matrix`), printed (repr) at the WP-08d base commit
# 776547a05d85522ffd1ddfe44c185118dd41e88f before any change to pymom/ (script
# not published). They are values of the SP tables: a package that changes
# the tables (WP-08c-2) reprints them from its own base commit (D120, as D116 (iii)).
REF_SHIFT_C_UPPER = (
    complex(17.75801629230784, -893.2011522412411),  # (0, 0)
    complex(3.92633586429439, -239.23586073365695),  # (0, 1)
    complex(-0.20539053952120462, 14.218294660193088),  # (0, 2)
    complex(2.0278152637075495, -122.80341882458676),  # (0, 3)
    complex(0.06632407792929355, -2.7434694745475667),  # (0, 4)
    complex(1.0677102443613362, -65.62296344122846),  # (0, 5)
    complex(-0.8308058542326091, 51.054954825867306),  # (0, 6)
    complex(-0.5590882804706709, 34.22971207305318),  # (0, 7)
    complex(24.142663191865694, -1477.4184396669625),  # (1, 1)
    complex(-6.762818344532935, 420.17129961797156),  # (1, 2)
    complex(5.225641721761132, -316.53864360105973),  # (1, 3)
    complex(-0.5682164405121021, 37.89665898577687),  # (1, 4)
    complex(11.086767544164024, -681.7423193496345),  # (1, 5)
    complex(-7.816914803072795, 480.62528254697645),  # (1, 6)
    complex(-1.6173093385483794, 98.93872496769782),  # (1, 7)
    complex(24.149329971117762, -1477.4164486921188),  # (2, 2)
    complex(-0.5682164405121028, 37.89665898577684),  # (2, 3)
    complex(5.225641721761137, -316.53864360105985),  # (2, 4)
    complex(1.6173093948418236, -98.93872947188115),  # (2, 5)
    complex(7.81691485936624, -480.6252870511598),  # (2, 6)
    complex(-11.08676760045747, 681.7423238538177),  # (2, 7)
    complex(24.167663191865696, -1477.4109396669621),  # (3, 3)
    complex(-6.755318344532935, 420.17354961797145),  # (3, 4)
    complex(-11.086767562448657, 681.7423206957741),  # (3, 5)
    complex(7.816914784788161, -480.6252812008369),  # (3, 6)
    complex(1.6173093202637463, -98.93872362155835),  # (3, 7)
    complex(24.174329971117764, -1477.4089486921189),  # (4, 4)
    complex(-1.6173093765571904, 98.9387281257417),  # (4, 5)
    complex(-7.8169148410816085, 480.6252857050202),  # (4, 6)
    complex(11.0867676187421, -681.7423251999571),  # (4, 7)
    complex(25.721570135064216, -1576.4076626855551),  # (5, 5)
    complex(3.53136296736605, -214.17687151129311),  # (5, 6)
    complex(0.2967387704827767, -16.640470849580865),  # (5, 7)
    complex(19.180752476705837, -1174.5177113631125),  # (6, 6)
    complex(3.5313628547783966, -214.17686251170144),  # (6, 7)
    complex(25.73490346839755, -1576.403662685555),  # (7, 7)
)
REF_SHIFT_COUNTS = (96, 16)
REF_SHIFT_MAX_CELL_D = 1.875


@pytest.mark.parametrize("far_rule", ("moments", "product"))
def test_AD_126_shift_unchanged(far_rule, p6_2lu_matrix, sp_kernels):
    """AD-126 oracle (iv), D120 (WP-08d Sec. 6.2 c; Q321 (b)): the P6-2L-U matrix (SP tables,
    z_s = ZS_U) against the values printed by the WP-08d base commit: near_pairs, far_pairs
    equal; since WP-08g (Chebyshev K tables, D133 (ii)) max |C - ref| <= TABLE_LITERAL_FACTOR
    tau_tab max |ref| over the entries i <= j, tau_tab of the SP tables; |max_cell_d - ref|
    <= REL_SHIFT ref (geometry, not built on the tables). The deviation is logged, also as a
    fraction of the bound. Since WP-08j-2 with the far rule the values were printed with, "product",
    and with the default."""
    res = p6_2lu_matrix
    if far_rule == "product":
        res = _fill("P6-2L-U, product far rule", P6_2L_U, sp_kernels, z_s=ZS_U,
                    orders={"far_rule": "product"})
    taus = {table.tau_tab for table in sp_kernels.values()}
    assert len(taus) == 1
    tol = M.TABLE_LITERAL_FACTOR * taus.pop()
    n = len(P6_2L_U.rooftops)
    c_upper = np.array([res.matrix[i, j] for i in range(n) for j in range(i, n)])
    ref = np.array(REF_SHIFT_C_UPPER)
    assert c_upper.shape == ref.shape
    assert (res.near_pairs, res.far_pairs) == REF_SHIFT_COUNTS
    diff = float(np.max(np.abs(c_upper - ref)))
    scale = float(np.max(np.abs(ref)))
    diff_d = abs(res.max_cell_d - REF_SHIFT_MAX_CELL_D)
    log("AD_126_shift_unchanged", f"P6-2L-U, {far_rule}", rel_c=diff / scale, abs_c=diff,
        rel_max_cell_d=diff_d / REF_SHIFT_MAX_CELL_D, tol=tol, of_bound=diff / scale / tol,
        tol_max_cell_d=REL_SHIFT, near=res.near_pairs, far=res.far_pairs)
    assert diff <= tol * scale
    assert diff_d <= REL_SHIFT * REF_SHIFT_MAX_CELL_D


# ============================================================================ AD-125


def own_residual(c, alpha, b):
    """max over the columns of ||C alpha - b|| / ||b||, written out by the test."""
    a2 = alpha.reshape(len(b), -1)
    b2 = b.reshape(len(b), -1)
    return max(float(np.linalg.norm(c @ a2[:, k] - b2[:, k]) / np.linalg.norm(b2[:, k]))
               for k in range(b2.shape[1]))


def test_AD_125_residual(p6_matrix):
    """AD-125 oracle: on the P6 matrix (SP) with random right-hand sides (fixed seed, scale
    B_SCALE), one and three columns: the reported and the recomputed relative residual are
    both <= 1e-10 and agree to 1e-10."""
    c = p6_matrix.matrix
    n = c.shape[0]
    rng = np.random.default_rng(SEED)
    for shape in ((n,), (n, 3)):
        b = B_SCALE * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        res = mom.solve(c, b)
        assert res.alpha.shape == b.shape
        own = own_residual(c, res.alpha, b)
        log("AD_125_residual", f"{shape}", residual=res.residual, own=own, tol=REL_125,
            condition=res.condition)
        assert res.residual <= REL_125 and own <= REL_125
        assert abs(res.residual - own) <= REL_125
        assert rel(res.residual, own) <= REL_125_MAX
    b = np.zeros((n, 2), dtype=complex)
    b[:, 1] = rng.standard_normal(n)
    res = mom.solve(c, b)
    assert np.all(res.alpha[:, 0] == 0) and res.residual <= REL_125
    # fix round S3: column residuals that differ by orders of magnitude. A matrix with
    # singular values 1 ... 1e-12 (fixed seed); column 0 is C v_min (tiny b, its relative
    # residual the largest), columns 1 and 2 C v_1, C v_2 (largest singular values; column 1
    # at scale B_SCALE). The reported residual equals the max over the columns recomputed
    # here (rel 1e-12).
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    sigma = np.logspace(0.0, -12.0, n)
    ill = (q1 * sigma) @ q2.conj().T
    b = np.empty((n, 3), dtype=complex)
    b[:, 0] = ill @ q2[:, -1]
    b[:, 1] = B_SCALE * (ill @ q2[:, 0])
    b[:, 2] = ill @ q2[:, 1]
    res = mom.solve(ill, b)
    cols = [own_residual(ill, res.alpha[:, k], b[:, k]) for k in range(3)]
    log("AD_125_residual", "ill columns", residual=res.residual, columns=cols)
    assert cols[0] > 100.0 * max(cols[1], cols[2])
    assert rel(res.residual, max(cols)) <= REL_125_MAX


def test_AD_125_recovery(p6_matrix):
    """AD-125 oracle: a random alpha (fixed seed), b = C alpha, `solve` returns alpha; rel
    1e-10 in the 2-norm."""
    c = p6_matrix.matrix
    n = c.shape[0]
    rng = np.random.default_rng(SEED + 1)
    for shape in ((n,), (n, 2)):
        alpha = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        res = mom.solve(c, c @ alpha)
        err = float(np.linalg.norm(res.alpha - alpha) / np.linalg.norm(alpha))
        log("AD_125_recovery", f"{shape}", err=err, tol=REL_125)
        assert err <= REL_125


def test_AD_125_condition(p6_matrix):
    """Sec. 5.8, D102: `condition` (1/rcond of ?gecon) against numpy.linalg.cond(C, 1) on P6:
    0.1 cond <= estimate <= cond (1 + 1e-10)."""
    c = p6_matrix.matrix
    rng = np.random.default_rng(SEED + 2)
    res = mom.solve(c, rng.standard_normal(c.shape[0]))
    cond = float(np.linalg.cond(c, 1))
    log("AD_125_condition", "P6", estimate=res.condition, cond=cond,
        ratio=res.condition / cond)
    assert COND_LOW * cond <= res.condition <= cond * (1.0 + COND_HIGH)


def test_AD_125_checks():
    """Sec. 4.3, Q194: non-square, non-finite, non-numeric, mismatched b raise ValueError; an
    exactly singular C raises ValueError naming the zero pivot, without a warning."""
    good = np.array([[2.0, 1.0j], [1.0j, 3.0]])
    for matrix in (np.ones((2, 3)), np.ones(3), np.ones((2, 2, 2)), np.zeros((0, 0)),
                   np.array([[1.0, math.nan], [0.0, 1.0]]),
                   np.array([[1.0, 0.0], [math.inf, 1.0]]), [["a", "b"], ["c", "d"]],
                   np.array([[True, False], [False, True]]), None):
        with pytest.raises(ValueError):
            mom.solve(matrix, np.ones(2))
    for b in (np.ones(3), np.ones((3, 1)), np.ones((2, 0)), np.ones((2, 1, 1)),
              np.array([1.0, math.nan]), np.array([math.inf, 0.0]), "ab", None):
        with pytest.raises(ValueError):
            mom.solve(good, b)
    res = mom.solve(good.tolist(), [1.0, 2.0])
    assert res.residual <= REL_125 and res.alpha.dtype == complex
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for singular in (np.array([[1.0, 2.0], [2.0, 4.0]]), np.zeros((3, 3))):
            with pytest.raises(ValueError, match="pivot"):
                mom.solve(singular, np.ones(singular.shape[0]))


def test_AD_125_nonfinite():
    """Fix round C1: a nearly singular C whose pivots are not zero (a subnormal pivot 5e-324)
    gives a non-finite alpha in `lu_solve`; `solve` raises ValueError ("numerically
    singular", naming the column) instead of returning it, for one and two columns."""
    c = np.array([[1.0, 0.0], [0.0, 5.0e-324]])
    lu, _ = scipy.linalg.lu_factor(c)
    assert np.all(np.diag(lu) != 0.0)
    for b in (np.ones(2), np.ones((2, 2))):
        with pytest.raises(ValueError, match="numerically singular: column 0"):
            mom.solve(c, b)
