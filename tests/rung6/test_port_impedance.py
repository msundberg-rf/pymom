"""Rung 6, WP-07b: filament ports, the excitation vector and the port impedance matrix (AD-149,
AD-150, AD-152, AD-152a, AD-153).

Oracles and tolerances: WP-07b Sec. 6 and the register
entries AD-149 (rel 1e-6), AD-150 (definition), AD-152 (rel 1e-6, by Q212), AD-152a (exact;
rho_max rel 1e-15), AD-153 (rel 1e-9, by Q211). k0 = omega sqrt(mu0 eps0) with `tl.MU_0`,
`tl.EPS_0` in every closed-form oracle (`mom_refs.k0_of`).

Cases (Sec. 6): **P8**, 4 x 2 square cells of 1.5 mm on the lossy SP stack (`test_mom.SP`) at
z_p = 0.8 mm, ports at the centres of the cells (0, 0), (1, 0) (adjacent) and (3, 1) (far,
point-symmetric to the first), no feed size (one cell each), z_g = 0 (the bottom `pec` plane).
**P8L**, P8 on the level 0.4 mm of MLL (`test_ports.MLL`) plus a second 4 x 2 patch at 0.8 mm
directly above (not connected), the same ports on 0.4 mm. Tables by `mom.mesh_kernels` and
`ports.port_kernels`, C by `mom.z_matrix`, all at the default settings unless a test says
otherwise. Frequencies: the low-frequency fit at 25, 50, 100 MHz (Q212 (b)), P8 also at 0.5 and
2.5 GHz, P8L at 0.5 GHz. The tests without a frequency of their own use the 0.5 GHz P8 case,
built once per worker (`case_data`, an lru_cache; under `pytest -n auto` once per worker that
uses it, accepted by Sec. 6). The three fit frequencies of one case run in parallel processes
(`test_benchmark.run_points`).

Definitions (Sec. 6): the fit Z_jk(omega) = a_jk/(j omega) + R_jk + j omega L_jk on the three
frequencies; C_jk = 1/a_jk; spread = max_jk |C_jk - C_11| / |C_11|; loss angle =
-Im C_11 / Re C_11; parallel-plate value eps_0 Re(eps_r) A / h of the feed-level patch (6 x 3
mm; eps_r and h of the layer under it).

Independence (declared, Q217): `_free_space` compares b of the code (cell-pair rules, the
port kernel object `mom_refs.FreeSpacePortKernel`) with the test's own Gauss-Legendre
quadrature of the left-hand side of AD-149; the kernel P^Phi = K(rho, 0) - K(rho, h) is
**shared** by both sides, the quadratures are independent. The low-frequency, passivity and
symmetry tests check properties of Z (no second computation of Z). `_b_consistent`,
`_report`, `_cell_order` are definition checks (`==`).

Q214 (a): every P8L case (the fit and the passivity cases) is marked `p8l`; it runs in
`make slow-refs` only (PYMOM_SLOW_TAIL_REFS=1): the 60 s rule moved it there (`P8L_SLOW`). Every
accuracy check prints "R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import dataclasses
import functools
import math
import os
import time

import mom_refs as R
import numpy as np
import pytest
import test_mom as M
import test_ports as T
from test_benchmark import run_points

from pymom import circuit, deembed, mom, ports, tables, tl

REL_149 = 1.0e-6
"""AD-149 tolerance (free-space reciprocity)."""
REL_152 = 1.0e-6
"""AD-152 tolerance: the spread of C_jk (Q212)."""
TAN_DELTA = 0.02
"""Loss tangent of the substrate layers of SP and MLL (the upper bound of the loss angle,
Q212 (c))."""
REL_153 = 1.0e-9
"""AD-153 tolerance: passivity bound (Q211 (a)) and the point symmetry."""
REL_152A = 1.0e-15
"""AD-152a tolerance of rho_max (as AD-145b)."""
GL_149 = 8
"""Gauss-Legendre points per coordinate of the AD-149 reference quadrature (Sec. 6)."""
TAU_REDUCED = 1.0e-4
"""tau_tab of the reduced-accuracy passivity cases (Q211 (b))."""
REL_PORT_SHIFT = 1.0e-13
"""WP-08f, the port excitation by translation classes against the values printed at the base
commit: b and Z_dir per array max |value - ref| <= REL_PORT_SHIFT max |ref|, Z <=
REL_PORT_SHIFT max |ref Z_dir| (Decision: D128)."""

SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"
P8L_SLOW = True
"""Q214 (a): True moves every P8L case (fits and passivity) to `make slow-refs`. Set by the
60 s rule (2026-12-07): with the P8L cases `make check` grew from 182 s to 482 s wall (28
workers)."""
p8l = pytest.mark.skipif(P8L_SLOW and not SLOW_REFS,
                         reason="P8L case (Q214 (a), 60 s rule): run only with "
                         "PYMOM_SLOW_TAIL_REFS=1 (make slow-refs)")

MM = M.MM
log = M.log
A_CELL = 1.5 * MM
Z_SP = M.Z_SP
SP = M.SP
MLL = T.MLL
Z_MLL1 = 0.4 * MM
Z_MLL2 = 0.8 * MM
FIT_FREQS = (25e6, 50e6, 100e6)
PORT_CELLS = ((0, 0), (1, 0), (3, 1))
GRID = tuple((ix, iy) for iy in range(2) for ix in range(4))


def rel(value, ref):
    return abs(value - ref) / abs(ref)


def omega_of(freq):
    return 2.0 * math.pi * freq


# ========================================================================== the cases


def patch_cells(z):
    """The 4 x 2 patch of 1.5 mm cells at level z (cell index iy * 4 + ix)."""
    return [(ix * A_CELL, iy * A_CELL, (ix + 1) * A_CELL, (iy + 1) * A_CELL, z) for ix, iy in GRID]


def case_geometry(case):
    """(mesh, ports, stack, plate) of P8 or P8L; plate the parallel-plate value of the
    feed-level patch (F)."""
    if case == "P8":
        stack, z_p, eps_r, h = SP, Z_SP, M.SP.layers[0].eps_t, Z_SP
        cells = patch_cells(z_p)
    else:
        stack, z_p, eps_r, h = MLL, Z_MLL1, MLL.layers[0].eps_t, Z_MLL1
        cells = patch_cells(Z_MLL1) + patch_cells(Z_MLL2)
    mesh = mom.Mesh(cells)
    port_list = [ports.FilamentPort((ix + 0.5) * A_CELL, (iy + 0.5) * A_CELL, z_p, 0.0)
                 for ix, iy in PORT_CELLS]
    plate = tl.EPS_0 * complex(eps_r).real * (4 * A_CELL) * (2 * A_CELL) / h
    return mesh, port_list, stack, plate


def build_case(case, freq, tau=None):
    """Tables, C, port tables and Z of a case at one frequency (default settings, or every
    table at tau_tab = tau: the K tables by `mesh_kernels`, the same-level port table inherits
    it, the P8L other-level port table built by `voltage_kernel_table` directly and put in
    place of the one of `port_kernels`, Q211 (b), Q210 (c)). Returns a dict."""
    mesh, port_list, stack, plate = case_geometry(case)
    omega = omega_of(freq)
    options = {} if tau is None else {"tau_tab": tau}
    t0 = time.perf_counter()
    kernels = mom.mesh_kernels(mesh, stack, omega, **options)
    t1 = time.perf_counter()
    matrix = mom.z_matrix(mesh, kernels, stack, omega)
    t2 = time.perf_counter()
    port_tables = ports.port_kernels(mesh, port_list, kernels, stack, omega)
    if tau is not None:
        for key, table in list(port_tables.items()):
            if not table.same_level:
                port_tables[key] = ports.voltage_kernel_table(
                    stack, omega, key[1], key[2], key[3], table.rho_max, tau_tab=tau)
    t3 = time.perf_counter()
    res = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, stack, omega)
    t4 = time.perf_counter()
    times = {"tables": t1 - t0, "fill": t2 - t1, "port_tables": t3 - t2, "z": t4 - t3}
    log("build", f"{case} {freq:g} Hz tau {tau}", seconds=times, near=res.near, far=res.far,
        amplification=res.amplification, asymmetry=res.asymmetry, residual=res.residual,
        condition=res.condition)
    return {"mesh": mesh, "ports": port_list, "stack": stack, "omega": omega, "plate": plate,
            "kernels": kernels, "matrix": matrix, "port_tables": port_tables, "res": res,
            "times": times}


@functools.lru_cache(maxsize=None)
def case_data(case, freq, tau=None):
    """`build_case`, once per worker process."""
    return build_case(case, freq, tau)


def z_point(case, freq):
    """One fit frequency (run in a worker process): Z and Z_dir of `build_case`."""
    data = build_case(case, freq)
    return {"z": data["res"].z, "z_dir": data["res"].z_dir, "times": data["times"],
            "plate": data["plate"]}


# ======================================================================= AD-150


def test_AD_150_checks():
    """FilamentPort input checks (Sec. 4): finite reals (not bool), z_g < z_p, s and r_0 > 0
    when given; the stored values are floats."""
    p = ports.FilamentPort(1, 2, 3, 0, 4, 5)
    assert (p.x, p.y, p.z_p, p.z_g, p.s, p.r_0) == (1.0, 2.0, 3.0, 0.0, 4.0, 5.0)
    assert all(type(v) is float for v in (p.x, p.y, p.z_p, p.z_g, p.s, p.r_0))
    q = ports.FilamentPort(0.0, 0.0, 1.0, 0.0)
    assert q.s is None and q.r_0 is None
    good = {"x": 0.0, "y": 0.0, "z_p": 1.0, "z_g": 0.0, "s": None, "r_0": None}
    bad = [("x", math.nan), ("x", math.inf), ("x", True), ("x", "1"), ("x", 1j),
           ("y", -math.inf), ("y", False), ("z_p", math.nan), ("z_p", 0.0), ("z_p", -1.0),
           ("z_g", 1.0), ("z_g", 2.0), ("z_g", math.nan), ("z_g", True), ("s", 0.0),
           ("s", -1.0), ("s", math.nan), ("s", math.inf), ("s", True), ("r_0", 0.0),
           ("r_0", -1.0), ("r_0", math.inf), ("r_0", "1")]
    for name, val in bad:
        kw = dict(good)
        kw[name] = val
        with pytest.raises(ValueError):
            ports.FilamentPort(**kw)
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.x = 1.0


def feed(mesh, x, y, z, s=None):
    return ports._feed_area(mesh, ports.FilamentPort(x, y, z, z - 1.0, s))


def test_AD_150_feed_area():
    """D61 by Q207 on hand-made meshes (coordinates exact in binary): with s the cells whose
    centroid lies in the closed square (inside, on the border: taken, outside: not); without
    s the cells whose closed rectangle holds the point (inside 1, edge 2, inner corner 4, outer
    L corner 3); s smaller than every cell → the fallback; a point outside the level →
    ValueError, with or without s; cells of another level never taken; A_e and its side."""
    z, z2 = 1.0, 3.0
    grid = [(ix, iy, ix + 1.0, iy + 1.0, z) for iy in range(4) for ix in range(4)]
    above = [(ix, iy, ix + 1.0, iy + 1.0, z2) for iy in range(4) for ix in range(4)]
    mesh = mom.Mesh(grid + above)
    index = {(int(c[0]), int(c[1])): k for k, c in enumerate(grid)}

    def cells(*ij):
        return tuple(sorted(index[c] for c in ij))

    # with s: centroids 0.5 ... 3.5 around the point (2, 2)
    assert feed(mesh, 2.0, 2.0, z, s=2.0) == (cells((1, 1), (2, 1), (1, 2), (2, 2)), 4.0, 2.0)
    full = tuple(range(16))
    assert feed(mesh, 2.0, 2.0, z, s=3.0) == (full, 16.0, 4.0)  # border |1.5| <= 1.5 included
    assert feed(mesh, 2.0, 2.0, z, s=2.875)[0] == cells((1, 1), (2, 1), (1, 2), (2, 2))
    assert feed(mesh, 1.0, 1.0, z, s=1.0)[0] == cells((0, 0), (1, 0), (0, 1), (1, 1))  # border
    assert feed(mesh, 1.0, 0.5, z, s=1.0)[0] == cells((0, 0), (1, 0))  # border in x only
    assert feed(mesh, 1.0, 0.5, z, s=0.9375)[0] == cells((0, 0), (1, 0))  # fallback: the edge
    assert feed(mesh, 0.5, 0.5, z, s=0.5)[0] == cells((0, 0))
    # without s
    assert feed(mesh, 0.25, 0.25, z) == (cells((0, 0)), 1.0, 1.0)
    assert feed(mesh, 1.0, 0.5, z)[0] == cells((0, 0), (1, 0))
    assert feed(mesh, 1.0, 1.0, z) == (cells((0, 0), (1, 0), (0, 1), (1, 1)), 4.0, 2.0)
    assert feed(mesh, 0.0, 0.0, z)[0] == cells((0, 0))  # the outer corner of the patch
    # s smaller than every cell: no centroid inside, the fallback
    assert feed(mesh, 0.25, 0.25, z, s=0.25)[0] == cells((0, 0))
    assert feed(mesh, 1.0, 1.0, z, s=0.25)[0] == cells((0, 0), (1, 0), (0, 1), (1, 1))
    # outer L corner: three cells share the point (1, 1)
    ell = mom.Mesh([(0.0, 0.0, 1.0, 1.0, z), (1.0, 0.0, 2.0, 1.0, z), (0.0, 1.0, 1.0, 2.0, z)])
    assert feed(ell, 1.0, 1.0, z) == ((0, 1, 2), 3.0, math.sqrt(3.0))
    # point outside the level, with and without s (the other level does not count)
    for s in (None, 1.0, 100.0):
        with pytest.raises(ValueError):
            feed(mesh, 4.5, 0.5, z, s)
        with pytest.raises(ValueError):
            feed(ell, 1.5, 1.5, z, s)
        with pytest.raises(ValueError):
            feed(mesh, 0.5, 0.5, 2.0, s)  # no cell on that level
    # another level never taken: the cells of level z2 have the same footprints
    for args in ((2.0, 2.0, z, 3.0), (1.0, 1.0, z, None), (0.25, 0.25, z, None)):
        got = feed(mesh, *args)[0]
        assert got and all(k < 16 for k in got)
    assert feed(mesh, 1.0, 1.0, z2)[0] == tuple(16 + k for k in cells((0, 0), (1, 0), (0, 1),
                                                                     (1, 1)))
    # unequal cells: A_e is the sum, the side its root
    uneq = mom.Mesh([(0.0, 0.0, 1.0, 0.5, z), (1.0, 0.0, 3.0, 0.5, z)])
    assert feed(uneq, 1.0, 0.25, z) == ((0, 1), 1.5, math.sqrt(1.5))


def test_AD_150_feed_area_grid():
    """WP-09a-1 Sec. 6.2 f (Q299 (a), AD-150 amended oracle): the port point, x and y, is put
    on the mesh's grid (`mesh.grid`, not `GRID`) before the containment and centroid tests; the
    feed size s as well (Q405, WP-09b-2 Sec. 10); a port point beyond the grid range is refused.
    Through `feed` (`_feed_area`); cells and A_e exact."""
    z = 1.0
    meshes = []
    # default grid: an ulp right of the side x = 0.3 takes both cells
    two = mom.Mesh([(0.0, 0.0, 0.3, 1.0, z), (0.3, 0.0, 0.6, 1.0, z)])
    meshes.append(two)
    assert 0.1 + 0.2 == 0.30000000000000004
    assert feed(two, 0.1 + 0.2, 0.5, z)[:2] == ((0, 1), 0.6)
    assert feed(two, 0.3 + 4e-10, 0.5, z)[0] == (0, 1)
    assert feed(two, 0.3 + 6e-10, 0.5, z)[0] == (1,)
    # grid 8: the grid of the mesh, not GRID (on GRID the first point would give (1,))
    eighth = mom.Mesh([(0.0, 0.0, 0.25, 1.0, z), (0.25, 0.0, 0.5, 1.0, z)], grid=8)
    meshes.append(eighth)
    assert feed(eighth, 0.3, 0.5, z)[:2] == ((0, 1), 0.5)
    assert feed(eighth, 0.4, 0.5, z)[0] == (1,)
    assert feed(mom.Mesh(eighth.cells), 0.3, 0.5, z)[0] == (1,)
    # grid 8, y as well
    rows = mom.Mesh([(0.0, 0.0, 1.0, 0.25, z), (0.0, 0.25, 1.0, 0.5, z)], grid=8)
    meshes.append(rows)
    assert feed(rows, 0.5, 0.2, z)[0] == (0, 1)
    # grid 8, s on the grid: 0.49 -> 4 / 8, the centroids 0.25 away lie on the border: all three
    three = mom.Mesh([(0.0, 0.0, 0.25, 1.0, z), (0.25, 0.0, 0.5, 1.0, z),
                      (0.5, 0.0, 0.75, 1.0, z)], grid=8)
    meshes.append(three)
    assert feed(three, 0.375, 0.5, z, s=0.49)[:2] == ((0, 1, 2), 0.75)
    # beyond the grid range (default grid)
    with pytest.raises(ValueError, match="grid range"):
        feed(two, 3e6, 0.5, z)
    for mesh in meshes:
        R.record_invariants(mesh)
    log("test_AD_150_feed_area_grid", "port point on the mesh grid",
        default=feed(two, 0.1 + 0.2, 0.5, z)[0], grid_8=feed(eighth, 0.3, 0.5, z)[0])


@pytest.mark.parametrize("shift", [False, True])
def test_AD_150_feed_area_position(shift):
    """WP-09b-2 Sec. 10 (Q405): the feed area does not depend on where the mesh lies. A strip of
    5 x 1.6 mm with feed lines at both ends (`mesh_circuit`: rows of 0.8 mm, two cells across) at
    20 positions, s = Delta and 2 Delta, centroids on the border of the square: as many cells as
    the ports of the calibration standard. By hand, s = 1.6 mm: the centroids are 0 and 0.8 mm
    along, 0.4 mm (0.448 with shift) across from the port: two rows of two."""
    z = M.Z_SP
    for i in range(20):
        x, x1 = (k / 10**9 for k in (100000 * i, 100000 * i + 5000000))
        y, middle, y1 = ((37000 * i + k) / 10**9 for k in (0, 800000, 1600000))
        metal = [([(x, y), (x1, y), (x1, y1), (x, y1)], z)]
        for s, count in ((0.8e-3, None), (1.6e-3, 4)):
            ends = [circuit.LineEnd(u, middle, z, 0.0, s=s, length=2.4e-3) for u in (x, x1)]
            result = circuit.mesh_circuit(metal, ends, M.SP, 5.0e9, 0.8e-3, 1, k_l=1.0,
                                          shift=shift)
            kind = deembed.feed_kind(result.feeds[0], M.SP, 5.0e9, k_l=1.0)
            standard = deembed.standard_mesh(kind)
            want = {len(ports._feed_area(standard.mesh, p)[0]) for p in standard.ports}
            got = {len(ports._feed_area(result.mesh, p)[0]) for p in result.ports}
            assert got == want and len(want) == 1, (i, s)
            if count is not None:
                assert got == {count}, (i, s)


# ======================================================================= AD-149


FS_FREQ = 1.0e9
FS_H = 0.8 * MM
FS_A = 1.5 * MM
FS_GRID = (6, 4)
FS_FEED = (1, 1)


def free_space_case():
    """6 x 4 cells of 1.5 mm at z = 0 in VAC, the feed cell (1, 1), the filament from -0.8 mm
    to 0 (Q217); the kernel object of `mom_refs.FreeSpacePortKernel`."""
    nx, ny = FS_GRID
    cells = [(ix * FS_A, iy * FS_A, (ix + 1) * FS_A, (iy + 1) * FS_A, 0.0)
             for iy in range(ny) for ix in range(nx)]
    mesh = mom.Mesh(cells)
    port = ports.FilamentPort((FS_FEED[0] + 0.5) * FS_A, (FS_FEED[1] + 0.5) * FS_A, 0.0, -FS_H)
    k = R.k0_of(omega_of(FS_FREQ))
    rho_max = math.hypot(nx * FS_A, ny * FS_A)
    table = R.FreeSpacePortKernel(k, FS_H, rho_max)
    return mesh, port, {("p_phi", -FS_H, 0.0, 0.0): table}, k


def gl_nodes(lo, hi, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return lo + (hi - lo) * (x + 1.0) / 2.0, w * (hi - lo) / 2.0


def cell_rule(cell, n):
    """Tensor Gauss-Legendre n x n on a cell: points (x, y) and weights (flattened)."""
    x, wx = gl_nodes(cell[0], cell[2], n)
    y, wy = gl_nodes(cell[1], cell[3], n)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ww = np.outer(wx, wy)
    return xx.ravel(), yy.ravel(), ww.ravel()


def ref_b_free_space(mesh, i, feed_cells, k, h, omega):
    """The left-hand side of AD-149 for the spread filament, b_i = int (div T_i) Phi^e dS,
    Phi^e(rho) = (1/(j omega eps_0)) (1/A_e) int_e [K(|rho - rho'|, 0) - K(|rho - rho'|, h)]
    dS', div T_i = +-1/A_p (Sec. 5.6 step 1, written here), by Gauss-Legendre GL_149 x GL_149 on
    every cell of e and p (cells disjoint)."""
    plus, minus, _ = mesh.rooftops[i]
    area_e = sum((mesh.cells[e][2] - mesh.cells[e][0]) * (mesh.cells[e][3] - mesh.cells[e][1])
                 for e in feed_cells)
    total = 0j
    for p, sign in ((plus, 1.0), (minus, -1.0)):
        cp = mesh.cells[p]
        xp, yp, wp = cell_rule(cp, GL_149)
        integral = 0j
        for e in feed_cells:
            xe, ye, we = cell_rule(mesh.cells[e], GL_149)
            r = np.hypot(xp[:, None] - xe[None, :], yp[:, None] - ye[None, :])
            rh = np.sqrt(r**2 + h**2)
            kern = np.exp(-1j * k * r) / (4.0 * math.pi * r) - np.exp(-1j * k * rh) / (
                4.0 * math.pi * rh)
            integral += np.sum(wp[:, None] * we[None, :] * kern)
        area_p = (cp[2] - cp[0]) * (cp[3] - cp[1])
        total += sign * integral / area_p
    return total / area_e / (1j * omega * tl.EPS_0)


def test_AD_149_free_space():
    """AD-149 (Q217): b of `b_filament` with the free-space port kernel object against the
    test's own quadrature of int (div T_i) Phi^e dS, for every rooftop whose two cells are both
    at least two columns or rows from the feed cell (the kernel is shared, declared)."""
    mesh, port, tabs, k = free_space_case()
    omega = omega_of(FS_FREQ)
    t0 = time.perf_counter()
    res = ports.b_filament(mesh, port, tabs, M.VAC, omega)
    cpu = time.perf_counter() - t0
    assert res.feed_cells == (FS_FEED[1] * FS_GRID[0] + FS_FEED[0],)
    nx = FS_GRID[0]
    worst = 0.0
    tested = 0
    for i, (plus, minus, _) in enumerate(mesh.rooftops):
        far = all(max(abs(c % nx - FS_FEED[0]), abs(c // nx - FS_FEED[1])) >= 2
                  for c in (plus, minus))
        if not far:
            continue
        ref = ref_b_free_space(mesh, i, res.feed_cells, k, FS_H, omega)
        err = rel(res.b[i], ref)
        worst = max(worst, err)
        tested += 1
        assert err <= REL_149, (i, res.b[i], ref, err)
    assert tested >= 10
    log("AD-149", "free space", tested=tested, max_rel=worst, tol=REL_149, seconds=cpu,
        near=res.near, far=res.far)


# ======================================================================= AD-152


def fit_capacitances(freqs, zs):
    """The 3-term fit Z_jk(omega) = a_jk/(j omega) + R_jk + j omega L_jk (exact on the three
    frequencies, in the scaled variable x = omega/omega_0, omega_0 = omega of the middle
    frequency); returns C = 1/a (M x M)."""
    omega0 = omega_of(freqs[1])
    xs = [omega_of(f) / omega0 for f in freqs]
    design = np.array([[1.0 / (1j * x), 1.0, 1j * x] for x in xs])
    count = zs[0].shape[0]
    c = np.zeros((count, count), dtype=complex)
    for j in range(count):
        for k in range(count):
            coef = np.linalg.solve(design, np.array([z[j, k] for z in zs]))
            c[j, k] = 1.0 / (coef[0] * omega0)
    return c


def spread_of(c):
    return float(np.max(np.abs(c - c[0, 0])) / abs(c[0, 0]))


@pytest.mark.parametrize("case", ["P8", pytest.param("P8L", marks=p8l)])
def test_AD_152_low_frequency(case):
    """AD-152 low-frequency limit (Q212 (b), (c)): the 3-term fit on 25, 50, 100 MHz gives one
    C_jk for all nine j, k to REL_152; Re C_11 above the parallel-plate value of the
    feed-level patch (lower bound); 0 < loss angle <= tan delta. The spread with the
    off-diagonal Z_dir set to 0 exceeds 100 x REL_152 (the direct-term claim of Sec. 6 on the
    fit itself, fix T6; spec issue WP-07b-1)."""
    t0 = time.perf_counter()
    points = run_points(z_point, [(case, f) for f in FIT_FREQS])
    wall = time.perf_counter() - t0
    c = fit_capacitances(FIT_FREQS, [p["z"] for p in points])
    spread = spread_of(c)
    plate = points[0]["plate"]
    loss = -c[0, 0].imag / c[0, 0].real
    no_dir = []
    for p in points:
        off = p["z_dir"] - np.diag(np.diag(p["z_dir"]))
        no_dir.append(p["z"] - off)
    spread_no_dir = spread_of(fit_capacitances(FIT_FREQS, no_dir))
    log("AD-152", f"{case} fit", spread=spread, tol=REL_152, c11=c[0, 0], plate=plate,
        loss_angle=loss, spread_without_offdiagonal_z_dir=spread_no_dir, wall=wall,
        times=[p["times"] for p in points])
    assert spread <= REL_152, (spread, c)
    assert c[0, 0].real > plate, (c[0, 0], plate)
    assert 0.0 < loss <= TAN_DELTA, loss
    assert spread_no_dir > 100.0 * REL_152, spread_no_dir


def test_AD_152_b_consistent():
    """Definition: `port_impedance(...).b[:, j]` == `b_filament(..., port j, ...).b` for each
    port, and Z == Z_dir - B^T solve(C, B).alpha from the public pieces in the same operation
    order (`==`)."""
    d = case_data("P8", 0.5e9)
    res = d["res"]
    for j, port in enumerate(d["ports"]):
        one = ports.b_filament(d["mesh"], port, d["port_tables"], d["stack"], d["omega"],
                               orders=res.settings)
        assert np.array_equal(res.b[:, j], one.b), j
        assert one.feed_cells == res.feed_cells[j] and one.feed_area == res.feed_area[j]
    alpha = mom.solve(d["matrix"].matrix, res.b).alpha
    assert np.array_equal(res.z, res.z_dir - res.b.T @ alpha)


def test_AD_152_cell_order():
    """The observation-cell order of C (`mom._element_terms`): on unequal cells (1.5 x 0.75 mm
    next to 2.25 x 0.75 mm on SP at 0.8 mm, the feed in the first) b of the rooftop == the hand
    sum of `mom.cell_pair_integral` calls with the lower cell index as observation cell, in
    the operation order of the `b_filament` docstring (`==`); also mirrored, with the feed in
    the second cell (the cell of higher index, fix T1), so that "the feed cell is always the
    observation cell" is seen too. The kernel object is the free-space port kernel (cheap); the
    swapped order differs (asserted, so the test can see the mutant): by the error of the product
    rule, which every call therefore takes (the border rule gives both orders equal; WP-08j-1
    Sec. 6.1)."""
    z = Z_SP
    product = {"pair_rule": "product"}
    mesh = mom.Mesh([(0.0, 0.0, 1.5 * MM, 0.75 * MM, z),
                     (1.5 * MM, 0.0, 3.75 * MM, 0.75 * MM, z)])
    port = ports.FilamentPort(0.75 * MM, 0.375 * MM, z, 0.0)
    omega = M.OMEGA25
    table = R.FreeSpacePortKernel(R.k0_of(omega), z, 5.0 * MM)
    tabs = {("p_phi", 0.0, z, z): table}
    res = ports.b_filament(mesh, port, tabs, SP, omega, orders=product, engine="python")
    cells = mesh.cells
    i00 = mom.cell_pair_integral(table, SP, cells[0], "1", cells[0], "1", orders=product).value
    i01 = mom.cell_pair_integral(table, SP, cells[0], "1", cells[1], "1", orders=product).value
    i10 = mom.cell_pair_integral(table, SP, cells[1], "1", cells[0], "1", orders=product).value
    area0 = (cells[0][2] - cells[0][0]) * (cells[0][3] - cells[0][1])
    area1 = (cells[1][2] - cells[1][0]) * (cells[1][3] - cells[1][1])
    total = 0j
    total += 1.0 * i00 / area0
    total += -1.0 * i01 / area1
    hand = (total / res.feed_area) / (1j * omega * tl.EPS_0)
    assert res.b[0] == hand
    assert i01 != i10  # the order matters on unequal cells
    # mirrored (fix T1): the feed in the cell of higher index; the pair (feed, cell 0) still
    # has cell 0 as observation cell (lo/hi order), not the feed cell
    port_hi = ports.FilamentPort(2.625 * MM, 0.375 * MM, z, 0.0)
    res_hi = ports.b_filament(mesh, port_hi, tabs, SP, omega, orders=product, engine="python")
    assert res_hi.feed_cells == (1,)
    i11 = mom.cell_pair_integral(table, SP, cells[1], "1", cells[1], "1", orders=product).value
    total = 0j
    total += 1.0 * i01 / area0
    total += -1.0 * i11 / area1
    hand_hi = (total / res_hi.feed_area) / (1j * omega * tl.EPS_0)
    assert res_hi.b[0] == hand_hi
    log("AD-152", "cell order", swapped_rel=abs(i01 - i10) / abs(i01))


# ================================================= AD-152, AD-153 translation classes (WP-08f)


H_S4 = 0.5 * MM
S_S4 = 0.37 * MM
S4_XS = tuple(S_S4 + f * H_S4 for f in (0.0, 1.0, 2.0, 3.5, 4.5))
S4_YS = tuple(S_S4 + f * H_S4 for f in (0.0, 1.0, 2.0, 3.0))
S4X3 = mom.Mesh([(S4_XS[ix], S4_YS[iy], S4_XS[ix + 1], S4_YS[iy + 1], Z_SP)
                 for iy in range(3) for ix in range(4)])
"""WP-08f test a: the 12 cells (row by row) of the grid with column edges S + (0, H, 2H, 3.5H,
4.5H) and row edges S + (0, H, 2H, 3H), H = 0.5 mm, S = 0.37 mm, on Z_SP: columns of two sizes,
off the origin so that float differences of `mesh.cells` are not exact."""


def _grid_key_b(mesh, lo, hi):
    """Test a (i): the translation key of the cell pair (lo observation, hi source) built by
    the test from the cell tuples (not by `mom._relative_cells`): (z of lo, z of hi, sides of
    lo, sides of hi, offset of hi's lower-left corner from lo's), each lateral coordinate as
    the grid integer round(v * mesh.grid) (as WP-08d test b (ii))."""
    a = [round(v * mesh.grid) for v in mesh.cells[lo][:4]]
    b = [round(v * mesh.grid) for v in mesh.cells[hi][:4]]
    return (mesh.cells[lo][4], mesh.cells[hi][4], a[2] - a[0], a[3] - a[1], b[2] - b[0],
            b[3] - b[1], b[0] - a[0], b[1] - a[1])


def _visited_pairs(mesh, feed_cells):
    """The cell pairs (lo, hi) `ports._b_column` visits for one port: per rooftop, per feed cell
    e (ascending), p = S^+ then S^-; (min, max) of the two indices; each once, in visiting
    order."""
    pairs = []
    for plus, minus, _ in mesh.rooftops:
        for e in feed_cells:
            for p in (plus, minus):
                pair = (min(e, p), max(e, p))
                if pair not in pairs:
                    pairs.append(pair)
    return pairs


def _record_pair(monkeypatch):
    """`mom._pair` wrapped (monkeypatch on `pymom.mom`; `ports` calls it as `mom._pair`): each
    call appends (request, p, q, given, result) to the returned list."""
    calls = []
    real = mom._pair

    def wrapper(request, stack, p, q, given):
        result = real(request, stack, p, q, given)
        calls.append((request, p, q, given, result))
        return result

    monkeypatch.setattr(mom, "_pair", wrapper)
    return calls, real


def _hand_b(mesh, feed_cells, feed_area, omega, integral):
    """b by hand in the operation order of the `b_filament` docstring: total = sum over e
    (ascending), then p = S^+, S^- of sigma (I_P / A_p); b_i = (total / A_e) / (1j omega
    tl.EPS_0); integral(lo, hi) gives I_P."""
    b = np.zeros(len(mesh.rooftops), dtype=complex)
    for i, (plus, minus, _) in enumerate(mesh.rooftops):
        total = 0j
        for e in feed_cells:
            for p, sigma in ((plus, 1.0), (minus, -1.0)):
                total += sigma * integral(min(e, p), max(e, p)) / mom._area(mesh, p)
        b[i] = (total / feed_area) / (1j * omega * tl.EPS_0)
    return b


def test_AD_152_translation(monkeypatch):
    """AD-152 oracle, code identity (WP-08f Sec. 6.2 a; D128; port-excitation.md Sec. 4.3
    "Translation classes"): on S4X3 with the free-space port kernel and a port of feed size
    1.2 mm at the centre of the cell in column 1, row 1: (i) guard, independent of
    `mom._relative_cells`: the 57 pairs `_b_column` visits (24 near) form 8 near and 20 far keys
    of grid integers (`mom._classify` on the absolute cells), and some key has members with
    different float differences of the lower-left y; (ii) `b_filament` makes 28 `mom._pair`
    calls, each with the one request ("p_phi", table, (("1", "1"),)), every p at the origin, the
    (p, q) distinct; (iii) every b_i `==` the hand sum of the pairs computed one by one on their
    grid-relative cells; (iv) near and far per cell pair (24, 33); (v) for the record, against
    the hand sum of `mom.cell_pair_integral` on the absolute cells within REL_PORT_SHIFT max
    |b_abs| (logged; nonzero expected)."""
    mesh = S4X3
    omega = M.OMEGA25
    table = R.FreeSpacePortKernel(R.k0_of(omega), Z_SP, 5.0 * MM)
    tabs = {("p_phi", 0.0, Z_SP, Z_SP): table}
    centre = mesh.cells[5]
    port = ports.FilamentPort((centre[0] + centre[2]) / 2.0, (centre[1] + centre[3]) / 2.0,
                              Z_SP, 0.0, s=1.2 * MM)
    calls, real_pair = _record_pair(monkeypatch)
    res = ports.b_filament(mesh, port, tabs, SP, omega, engine="python")
    passes = len(calls)
    assert res.feed_cells == (0, 1, 4, 5, 8, 9)
    pairs = _visited_pairs(mesh, res.feed_cells)
    # (i) guard: the classes from the grid integers of the cell tuples
    near_pairs = [pair for pair in pairs if mom._classify(mesh.cells[pair[0]],
                                                          mesh.cells[pair[1]])[0]]
    members = {}
    for lo, hi in pairs:
        near = (lo, hi) in near_pairs
        members.setdefault((near, _grid_key_b(mesh, lo, hi)), []).append((lo, hi))
    n_near = sum(1 for near, _ in members if near)
    n_far = len(members) - n_near
    float_dy = sum(1 for group in members.values()
                   if len({mesh.cells[hi][1] - mesh.cells[lo][1] for lo, hi in group}) > 1)
    assert (len(pairs), len(near_pairs)) == (57, 24)
    assert (n_near, n_far) == (8, 20)
    assert float_dy >= 1
    # (ii) one pass per class
    assert passes == 28
    for request, p, q, _, _ in calls:
        assert len(request) == 1
        assert request[0][0] == "p_phi" and request[0][1] is table
        assert request[0][2] == (("1", "1"),)
        assert p[:2] == (0.0, 0.0)
    assert len({(p, q) for _, p, q, _, _ in calls}) == len(calls)
    # (iii) each pair computed for itself on its grid-relative cells
    request = (("p_phi", table, (("1", "1"),)),)
    alone = {}
    for lo, hi in pairs:
        p, q = mom._relative_cells(mesh, lo, hi)[1:]
        alone[(lo, hi)] = real_pair(request, SP, p, q, {})[("p_phi", "1", "1")].value
    hand = _hand_b(mesh, res.feed_cells, res.feed_area, omega, lambda lo, hi: alone[(lo, hi)])
    assert np.array_equal(res.b, hand)
    # (iv) counts per cell pair
    assert (res.near, res.far) == (24, 33)
    # (v) the route before WP-08f: absolute cells shifted in floats
    cells = mesh.cells
    b_abs = _hand_b(mesh, res.feed_cells, res.feed_area, omega,
                    lambda lo, hi: mom.cell_pair_integral(table, SP, cells[lo], "1", cells[hi],
                                                          "1").value)
    dev = float(np.max(np.abs(res.b - b_abs)))
    size = float(np.max(np.abs(b_abs)))
    moved = sum(1 for lo, hi in pairs if alone[(lo, hi)] != mom.cell_pair_integral(
        table, SP, cells[lo], "1", cells[hi], "1").value)
    log("AD-152", "S4X3 translation", pairs=len(pairs), near=len(near_pairs),
        classes=(n_near, n_far), passes=passes, float_dy_classes=float_dy,
        moved_pairs=moved, dev_abs=dev / size, tol=REL_PORT_SHIFT)
    assert dev <= REL_PORT_SHIFT * size, dev / size


# WP-08f Sec. 6.2 b (ii): P8 at 0.5 GHz (`build_case("P8", 0.5e9)`, default settings) as printed
# at the base commit 1a54dd2 (design/top-level) before any change to pymom/, by the throwaway
# script (not published): b (10 x 3), Z_dir and Z (3 x 3), row by row.
REF_P8_COUNTS = (13, 8)
"""(near, far) of the P8 case at 0.5 GHz printed at the base commit."""
REF_P8_B = (
    complex(19.235568602302838, -1154.5821611527374),
    complex(-19.235568602302838, 1154.5821611527374),
    complex(-0.23203367236451283, 8.319255006881722),
    complex(3.968281797318093, -216.175597190016),
    complex(19.235568602302838, -1154.5821611527372),
    complex(-1.3201445074432558, 64.89103313204156),
    complex(0.3660058081385829, -14.064226218159185),
    complex(3.9682817973180935, -216.17559719001605),
    complex(-2.8011503350797904, 157.61505026554542),
    complex(2.8011503350797917, -157.61505026554553),
    complex(-2.8011503350797935, 157.61505026554553),
    complex(-0.3660058081385832, 14.064226218159186),
    complex(1.3201445074432565, -64.89103313204156),
    complex(2.8011503350797917, -157.61505026554548),
    complex(-3.9682817973180917, 216.17559719001605),
    complex(0.2320336723645127, -8.319255006881715),
    complex(1.3201445074432563, -64.89103313204158),
    complex(-19.23556860230283, 1154.5821611527372),
    complex(19.235568602302838, -1154.5821611527372),
    complex(2.8011503350797935, -157.61505026554536),
    complex(-0.019040909430885274, 0.5855149962934819),
    complex(2.8011503350797917, -157.61505026554536),
    complex(19.235568602302838, -1154.5821611527372),
    complex(-0.15301304520495562, 6.330486207570947),
    complex(0.15301304520495554, -6.330486207570953),
    complex(2.8011503350797926, -157.6150502655454),
    complex(-2.8011503350797917, 157.61505026554542),
    complex(0.019040909430885263, -0.5855149962934817),
    complex(0.15301304520495562, -6.330486207570948),
    complex(-19.23556860230283, 1154.5821611527372),
)
REF_P8_Z_DIR = (
    complex(23.682942805869978, -1388.007199984206),
    complex(4.44737420356714, -233.4250388314688),
    complex(0.09404568867957865, -2.5997004270001516),
    complex(4.44737420356714, -233.4250388314688),
    complex(23.682942805869978, -1388.007199984206),
    complex(0.32607936104409146, -10.918955433881873),
    complex(0.09404568867957865, -2.5997004270001516),
    complex(0.32607936104409146, -10.918955433881873),
    complex(23.68294280586997, -1388.0071999842057),
)
REF_P8_Z = (
    complex(4.729833251024868, -261.63580405124867),
    complex(4.7289742100819385, -262.2779209517181),
    complex(4.728304994157692, -263.1553222022768),
    complex(4.728974210081941, -262.27792095171804),
    complex(4.72947664573859, -262.1472884512741),
    complex(4.728325283512347, -262.9011478265244),
    complex(4.728304994157694, -263.15532220227686),
    complex(4.728325283512349, -262.90114782652427),
    complex(4.729833251024864, -261.635804051248),
)


def test_AD_153_translation(monkeypatch):
    """AD-153 oracle, translation classes (WP-08f Sec. 6.2 b; D128): P8 at 0.5 GHz, (i) with
    `mom._pair` recorded, `port_impedance` by the Python way makes 7 passes (5 near, 2 far ones
    within one diameter: one per class for B and Z_dir together; the 2 classes beyond in an array,
    WP-10d-2), near and far per cell pair 13 and 8, and Z, Z_dir, B `==` those of a call before (the
    same code twice); (ii) against the values printed at the base commit: the
    counts `==`; since WP-08g (Chebyshev K tables, D133 (ii)) b and Z_dir per array within
    TABLE_LITERAL_FACTOR tau_tab max |ref|, Z within TABLE_LITERAL_FACTOR tau_tab max |ref Z_dir|,
    tau_tab of the case's tables (deviations logged, also as a fraction of the bound); since
    WP-08j-2 also with a matrix filled as the values were printed, "far_rule" "product"."""
    d = case_data("P8", 0.5e9)
    one_call = functools.partial(ports.port_impedance, d["mesh"], d["ports"], d["matrix"],
                                 d["kernels"], d["port_tables"], d["stack"], d["omega"],
                                 engine="python")
    before = one_call()
    calls, _ = _record_pair(monkeypatch)
    res = one_call()
    rules = [result[("p_phi", "1", "1")].rule for _, _, _, _, result in calls]
    assert len(calls) == 7
    assert rules.count("near") == 5
    assert (res.near, res.far) == (13, 8)
    assert np.array_equal(res.z, before.z)
    assert np.array_equal(res.z_dir, before.z_dir)
    assert np.array_equal(res.b, before.b)
    ref_b = np.array(REF_P8_B).reshape(10, 3)
    ref_z_dir = np.array(REF_P8_Z_DIR).reshape(3, 3)
    ref_z = np.array(REF_P8_Z).reshape(3, 3)
    taus = {table.tau_tab for table in d["kernels"].values()}
    assert len(taus) == 1
    tol = M.TABLE_LITERAL_FACTOR * taus.pop()
    passes, near_passes = len(calls), rules.count("near")
    matrix = mom.z_matrix(d["mesh"], d["kernels"], d["stack"], d["omega"],
                          orders={"far_rule": "product"})
    printed = ports.port_impedance(d["mesh"], d["ports"], matrix, d["kernels"], d["port_tables"],
                                   d["stack"], d["omega"], engine="python")
    for far_rule, one in (("moments", res), ("product", printed)):
        assert (one.near, one.far) == REF_P8_COUNTS
        dev_b = float(np.max(np.abs(one.b - ref_b))) / float(np.max(np.abs(ref_b)))
        dev_z_dir = float(np.max(np.abs(one.z_dir - ref_z_dir))) / float(np.max(np.abs(ref_z_dir)))
        dev_z = float(np.max(np.abs(one.z - ref_z))) / float(np.max(np.abs(ref_z_dir)))
        log("AD-153", f"P8 0.5 GHz translation, {far_rule}", passes=passes,
            near_passes=near_passes, dev_b=dev_b, dev_z_dir=dev_z_dir, dev_z=dev_z, tol=tol,
            of_bound={"b": dev_b / tol, "z_dir": dev_z_dir / tol, "z": dev_z / tol})
        assert dev_b <= tol, dev_b
        assert dev_z_dir <= tol, dev_z_dir
        assert dev_z <= tol, dev_z


# ================================================= the far rule of the port integrals (WP-10d-2)


FAR_HEIGHTS = (0.05 * MM, 0.2 * MM, 0.8 * MM, 3.0 * MM)
FAR_FREQS = (1.0e7, 1.0e9, 1.0e10)
FAR_PAIRS = 16
FAR_REFERENCE = {"far_rule": "product", "n_f": 14, "n_f_close": 14}
FACTOR_TOL = 5
"""AD-152 (Decision: D173): the error of a far port integral in units of far_tol of the integral
itself,"""
REL_AREAS = 1.0e-12
"""and in units of A_p A_q |C_s|/(2 pi g), g the gap, on one level only."""


def far_port_pair(rng, z_p, z_q, diameters):
    """A seeded pair of cells, sides from 0.4 to 3 mm, the 3-D gap `diameters` larger diameters (or
    the distance of the levels, if that is more), along x, along y or in between."""
    a, b, c, d = (0.4 * MM * 7.5 ** rng.uniform(0.0, 1.0, 4)).tolist()
    gap = diameters * max(math.hypot(a, b), math.hypot(c, d))
    lateral = math.sqrt(max(gap**2 - (z_q - z_p) ** 2, 0.0))
    angle = rng.choice([0.0, rng.uniform(0.0, 0.5 * math.pi), 0.5 * math.pi])
    start = []
    for g, own, other in ((lateral * math.cos(angle), a, c), (lateral * math.sin(angle), b, d)):
        if g < 1.0e-9 * gap:
            start.append(rng.uniform(-other, own))
        else:
            start.append(own + g if rng.random() < 0.5 else -other - g)
    return ((0.0, 0.0, a, b, z_p), (start[0], start[1], start[0] + c, start[1] + d, z_q))


@pytest.mark.parametrize("height", FAR_HEIGHTS, ids=lambda h: f"h{h / MM:g}")
def test_AD_152_far_rule(height):
    """AD-152, D173: port tables (tau_tab = 1e-9) of a filament through a substrate of the given
    height, on the level of its end and on one 0.5 mm above it, at 10 MHz, 1 and 10 GHz: far cell
    pairs, gaps of 1.05 (every fourth) to 16 diameters, take the few distances, and their integral
    is that of the product rule with 14 points within 5 far_tol of itself, on one level + 1e-12 A_p
    A_q |C_s|/(2 pi g). For the record the error of the product rule with its 6 and 4 points.

    The limit judges the rule and needs a table finer than itself. With the default tau_tab = 1e-6 a
    pair across a joint of two pieces of the table can exceed it (up to 11 times, 1e-7 of the
    integral), which is below the error of that table; S of a hairpin moves by 1e-11
    (code review of WP-10d-2)."""
    rng = np.random.default_rng([20261229, round(height / (0.01 * MM))])
    stack = tl.Stack([M.layer(4.34 * (1 - 0.02j)), M.layer(2.2), M.layer(1.0)],
                     [height, height + 0.5 * MM], "pec", "halfspace", z_bottom=0.0)
    rho_max = 80.0 * MM
    worst, of_itself, old = {}, 0.0, 0.0
    for freq in FAR_FREQS:
        omega = omega_of(freq)
        k_table = tables.kernel_table("k_phi", stack, omega, height, height, rho_max, tau_tab=1e-9)
        for z_q in stack.heights[1:3]:
            options = {"k_table": k_table} if z_q == height else {"tau_tab": 1e-9}
            table = ports.voltage_kernel_table(stack, omega, 0.0, height, z_q, rho_max, **options)
            assert table.same_level == (z_q == height)
            for n in range(FAR_PAIRS):
                diameters = 1.05 if n % 4 == 0 else 1.05 * (16.0 / 1.05) ** rng.random()
                p, q = far_port_pair(rng, height, z_q, diameters)
                found, ref, product = (
                    mom.cell_pair_integral(table, stack, p, "1", q, "1", orders=orders)
                    for orders in (None, FAR_REFERENCE, {"far_rule": "product"}))
                assert found.orders == {"far_tol": mom.FAR_TOL} and ref.orders == {"n_f": 14}
                limit = FACTOR_TOL * mom.FAR_TOL * abs(ref.value)
                if table.same_level:
                    limit += (REL_AREAS * cell_area(p) * cell_area(q) * abs(table.c_s)
                              / (2.0 * math.pi * mom._classify(p, q)[1]))
                error = abs(found.value - ref.value)
                assert error <= limit, (freq, z_q, p, q, error / limit)
                worst[table.same_level] = max(worst.get(table.same_level, 0.0), error / limit)
                of_itself = max(of_itself, error / abs(ref.value))
                old = max(old, abs(product.value - ref.value) / limit)
    log("AD-152", f"far rule, h {height / MM:g} mm", of_limit_same_level=worst[True],
        of_limit_other_level=worst[False], of_the_integral=of_itself, product_rule_of_limit=old)


def far_setup():
    """Two patches of 5 x 3 unequal cells on MLL, 0.4 mm and 0.8 mm (shifted), three ports on the
    lower one, two of them in neighbouring cells; tables at tau_tab = 1e-4. Returns (mesh, ports,
    kernels, port tables, omega)."""
    xs = [0.37 * MM + f * 0.5 * MM for f in (0.0, 1.0, 2.0, 3.5, 4.5, 5.5)]
    ys = [0.37 * MM + f * 0.5 * MM for f in (0.0, 1.0, 2.5, 3.5)]
    cells = [(xs[i] + shift, ys[j], xs[i + 1] + shift, ys[j + 1], z)
             for z, shift in ((Z_MLL1, 0.0), (Z_MLL2, 0.2 * MM)) for j in range(3)
             for i in range(5)]
    mesh = mom.Mesh(cells)
    centres = [((c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0) for c in cells]
    port_list = [ports.FilamentPort(*centres[k], Z_MLL1, 0.0, s) for k, s in
                 ((0, None), (1, None), (13, 1.1 * MM))]
    omega = omega_of(2.5e9)
    kernels = mom.mesh_kernels(mesh, MLL, omega, tau_tab=1.0e-4)
    return mesh, port_list, kernels, ports.port_kernels(mesh, port_list, kernels, MLL, omega), omega


def test_AD_152_far_arrays(monkeypatch):
    """AD-152, D150, D173: with port tables of two levels the far pairs are computed in arrays, the
    close ones by one `mom._pair` pass per translation class; b and Z_dir `==` the hand sums of the
    pairs computed one by one on their grid-relative cells with the sides of the grid, as the matrix
    takes them (`mom._grid_sides`); near and far count the cell pairs, each once."""
    mesh, port_list, kernels, port_tables, omega = far_setup()
    matrix = mom.MatrixResult(matrix=np.eye(len(mesh.rooftops), dtype=complex), near_pairs=0,
                              far_pairs=0, max_cell_d=0.0, reported=(), settings={})
    calls, real_pair = _record_pair(monkeypatch)
    res = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, MLL, omega,
                               engine="python")
    alone = {}

    def integral(a, b):
        lo, hi = min(a, b), max(a, b)
        if (lo, hi) not in alone:
            table = port_tables[("p_phi", 0.0, Z_MLL1, max(mesh.cells[lo][4], mesh.cells[hi][4]))]
            key, p, q = mom._relative_cells(mesh, lo, hi)
            alone[lo, hi] = real_pair(((table.kind, table, (("1", "1"),)),), MLL, p, q, {},
                                      mom._grid_sides(key, mesh.grid))["p_phi", "1", "1"]
        return alone[lo, hi].value

    for j, feed in enumerate(res.feed_cells):
        assert np.array_equal(res.b[:, j], _hand_b(mesh, feed, res.feed_area[j], omega, integral))
        for k, other in enumerate(res.feed_cells):
            total = 0j
            for e in feed:
                for e2 in other:
                    total += integral(e, e2)
            hand = (total / (res.feed_area[j] * res.feed_area[k])) / (1j * omega * tl.EPS_0)
            assert res.z_dir[j, k] == hand
    near = [one for one in alone.values() if one.rule == "near"]
    assert (res.near, res.far) == (len(near), len(alone) - len(near))
    assert res.max_cell_d == max(one.cell_d for one in near) > 0.0
    close = {_grid_key_b(mesh, *pair) for pair, one in alone.items() if "pair_tol" in one.orders}
    assert len(calls) == len(close) < len(alone)
    assert all("pair_tol" in one.orders for *_, result in calls for one in result.values())
    one = ports.b_filament(mesh, port_list[2], port_tables, MLL, omega, engine="python")
    assert np.array_equal(one.b, res.b[:, 2])


FEW_NODES = dict.fromkeys(("n_o", "n_u", "n_r", "n_o_thin", "n_u_thin"), 2)


@pytest.mark.parametrize("orders", [{}, {"far_tol": 1.0e-6}, {"far_rule": "product"}, {"n_f": 3},
                                    {"n_f_close": 5}, {"pair_rule": "product", **FEW_NODES},
                                    {"pair_tol": 1e-6}, FEW_NODES], ids=lambda one: "-".join(one))
def test_AD_152_far_rule_of_matrix(monkeypatch, orders):
    """D173: b and Z_dir take the far rule of the matrix for every setting of `orders`: the few
    distances for both or for neither, with the same far_tol, seen at the functions of the rules."""
    mesh, port_list, kernels, port_tables, omega = far_setup()
    seen = []
    for name in ("_far_moments", "_far_rule", "_far_block", "_far_points"):
        def recorded(*args, real=getattr(mom, name), name=name):
            seen.append((name, args[-1] if name == "_far_points" else None))
            return real(*args)

        monkeypatch.setattr(mom, name, recorded)
    matrix = mom.z_matrix(mesh, kernels, MLL, omega, orders=orders, engine="python")
    of_matrix = set(seen)
    seen.clear()
    ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, MLL, omega,
                         engine="python")
    few = {("_far_moments", None), ("_far_points", orders.get("far_tol", mom.FAR_TOL))}
    product = {("_far_rule", None), ("_far_block", None)}
    if set(orders) <= {"far_tol", "pair_tol"}:
        assert of_matrix == set(seen) == few
    else:
        assert of_matrix and seen and of_matrix | set(seen) <= product


# ======================================================================= AD-152a


SHIFT_TAU = 1.0e-4
"""tau_tab of the K^Phi table of `shifted_case` (a non-default setting, fix C3; cheap)."""


@functools.lru_cache(maxsize=None)
def shifted_case():
    """Fix T3, C3: two cells of 0.5 mm at 0.4 mm on MLL (box (0, 0, 1, 0.5) mm) and two at
    0.8 mm shifted by (0.75, 0.25) mm (box (0.75, 0.25, 1.75, 0.75) mm, not the same box), a
    port at the centre of cell 0, 0.5 GHz; the K^Phi table at (0.4 | 0.4) mm with tau_tab =
    SHIFT_TAU and rho_max the corner distance of the lower box with itself; the port tables of
    `port_kernels` (about 6 s; once per worker). Returns (mesh, port, kernels, built, omega,
    seconds)."""
    mesh = mom.Mesh([(0.0, 0.0, 0.5 * MM, 0.5 * MM, Z_MLL1),
                     (0.5 * MM, 0.0, 1.0 * MM, 0.5 * MM, Z_MLL1),
                     (0.75 * MM, 0.25 * MM, 1.25 * MM, 0.75 * MM, Z_MLL2),
                     (1.25 * MM, 0.25 * MM, 1.75 * MM, 0.75 * MM, Z_MLL2)])
    port = ports.FilamentPort(0.25 * MM, 0.25 * MM, Z_MLL1, 0.0)
    omega = omega_of(0.5e9)
    k_low = tables.kernel_table("k_phi", MLL, omega, Z_MLL1, Z_MLL1,
                                math.hypot(1.0 * MM - 0.0, 0.5 * MM - 0.0), tau_tab=SHIFT_TAU)
    kernels = {("k_phi", Z_MLL1, Z_MLL1): k_low}
    t0 = time.perf_counter()
    built = ports.port_kernels(mesh, [port], kernels, MLL, omega)
    return mesh, port, kernels, built, omega, time.perf_counter() - t0


def same_as_k(table, k):
    """AD-152a as amended (D134): a same-level port table takes from its k_table the c_s, the
    six table settings and, at equal rho_max, the start pieces (rebuilt from the pieces by
    `test_tables.stored_starts`)."""
    assert table.c_s == k.c_s
    for name in ("tau_tab", "c_n", "n_start", "n_max", "max_split", "c_lambda"):
        assert getattr(table, name) == getattr(k, name), name
    assert table.rho_max == k.rho_max
    assert T.T_TABLES.stored_starts(table) == T.T_TABLES.stored_starts(k)


def test_AD_152a_keys(monkeypatch):
    """AD-152a: P8 (the 0.5 GHz case) and P8L (its own K^Phi table at (0.4 | 0.4) mm, default
    settings): exactly the keys of Sec. 4; the same-level table is built from the k_table
    (D134, AD-152a as amended): its c_s, the six settings and the start pieces (rebuilt from the
    pieces, `stored_starts`) equal the k_table's, with its rho_max; the other-level table with rho_max = the corner distance of the
    two level boxes (by hand, rel 1e-15) and the default settings. The same on
    `shifted_case`, whose upper level has a box other than the feed level's (fix T3: there the
    corner distance of the two boxes differs from that of either box with itself). A mesh
    with a rooftop level below z_p raises ValueError before any table is built."""
    d = case_data("P8", 0.5e9)
    k8 = d["kernels"][("k_phi", Z_SP, Z_SP)]
    assert set(d["port_tables"]) == {("p_phi", 0.0, Z_SP, Z_SP)}
    same = d["port_tables"][("p_phi", 0.0, Z_SP, Z_SP)]
    assert same.same_level and same.rho_max == k8.rho_max
    same_as_k(same, k8)
    assert same.settings == k8.settings == {}
    # P8L: only the K^Phi table of the ports' level is needed
    mesh, port_list, stack, _ = case_geometry("P8L")
    omega = omega_of(0.5e9)
    box = math.hypot(4 * A_CELL, 2 * A_CELL)
    k_low = tables.kernel_table("k_phi", stack, omega, Z_MLL1, Z_MLL1, box)
    t0 = time.perf_counter()
    built = ports.port_kernels(mesh, port_list, {("k_phi", Z_MLL1, Z_MLL1): k_low}, stack,
                               omega)
    cpu = time.perf_counter() - t0
    assert set(built) == {("p_phi", 0.0, Z_MLL1, Z_MLL1), ("p_phi", 0.0, Z_MLL1, Z_MLL2)}
    low = built[("p_phi", 0.0, Z_MLL1, Z_MLL1)]
    assert low.rho_max == k_low.rho_max and low.same_level
    same_as_k(low, k_low)
    up = built[("p_phi", 0.0, Z_MLL1, Z_MLL2)]
    by_hand = math.hypot(6.0 * MM - 0.0, 3.0 * MM - 0.0)
    assert rel(up.rho_max, by_hand) <= REL_152A
    assert not up.same_level and up.f_zero is None and up.z_level == Z_MLL2
    assert up.settings == {} and up.tau_tab == tables.TAU_TAB
    assert up.n_max == tables.N_MAX
    log("AD-152a", "P8L keys", seconds=cpu, nodes={str(k): t.nodes for k, t in built.items()})
    # fix T3: the upper box differs from the feed-level box
    _, _, kernels_s, built_s, _, cpu_s = shifted_case()
    k_s = kernels_s[("k_phi", Z_MLL1, Z_MLL1)]
    assert set(built_s) == {("p_phi", 0.0, Z_MLL1, Z_MLL1), ("p_phi", 0.0, Z_MLL1, Z_MLL2)}
    low_s = built_s[("p_phi", 0.0, Z_MLL1, Z_MLL1)]
    assert low_s.rho_max == k_s.rho_max and low_s.same_level
    same_as_k(low_s, k_s)
    up_s = built_s[("p_phi", 0.0, Z_MLL1, Z_MLL2)]
    # farthest corners: lower box (0, 0, 1, 0.5) mm, upper box (0.75, 0.25, 1.75, 0.75) mm
    by_hand_s = math.hypot(1.75 * MM - 0.0, 0.75 * MM - 0.0)
    rel_s = rel(up_s.rho_max, by_hand_s)
    assert rel_s <= REL_152A, (up_s.rho_max, by_hand_s)
    assert not up_s.same_level and up_s.f_zero is None and up_s.z_level == Z_MLL2
    assert up_s.settings == {} and up_s.tau_tab == tables.TAU_TAB
    log("AD-152a", "shifted keys", seconds=cpu_s, rho_max=up_s.rho_max, by_hand=by_hand_s,
        rel=rel_s, tol=REL_152A)
    # a rooftop level below z_p: refused before any table
    calls = []
    monkeypatch.setattr(ports, "voltage_kernel_table", lambda *a, **k: calls.append(a))
    high = [ports.FilamentPort(p.x, p.y, Z_MLL2, 0.0) for p in port_list]
    with pytest.raises(ValueError, match="below"):
        ports.port_kernels(mesh, high, {("k_phi", Z_MLL2, Z_MLL2): k_low}, stack, omega)
    assert calls == []


# ======================================================================= AD-153


def test_AD_153_point_symmetry():
    """P8 at 0.5 GHz: Z_11 = Z_33 (point-symmetric ports) to rel 1e-9."""
    res = case_data("P8", 0.5e9)["res"]
    err = rel(res.z[2, 2], res.z[0, 0])
    log("AD-153", "P8 point symmetry", rel=err, tol=REL_153)
    assert err <= REL_153, (res.z[0, 0], res.z[2, 2])


PASSIVE_CASES = [("P8", 0.5e9, None), ("P8", 2.5e9, None),
                 pytest.param("P8L", 0.5e9, None, marks=p8l),
                 ("P8", 0.5e9, TAU_REDUCED), ("P8", 2.5e9, TAU_REDUCED),
                 pytest.param("P8L", 0.5e9, TAU_REDUCED, marks=p8l)]


@pytest.mark.parametrize("case,freq,tau", PASSIVE_CASES)
def test_AD_153_passive(case, freq, tau):
    """AD-153 by Q211: the smallest eigenvalue of (Z + Z^H)/2 >= -REL_153 times the largest
    |eigenvalue|, at the default settings and with every table at tau_tab = 1e-4 (the P8L
    other-level table built directly at 1e-4, Q210 (c))."""
    d = case_data(case, freq) if tau is None else build_case(case, freq, tau)
    z = d["res"].z
    lam = np.linalg.eigvalsh((z + z.conj().T) / 2.0)
    bound = -REL_153 * float(np.max(np.abs(lam)))
    log("AD-153", f"{case} {freq:g} Hz tau {tau} passivity", lam_min=lam[0], lam_max=lam[-1],
        ratio=lam[0] / np.max(np.abs(lam)), tol=REL_153, times=d["times"])
    assert lam[0] >= bound, lam
    if tau is not None:
        assert all(t.tau_tab <= tau for t in d["port_tables"].values())


def test_AD_153_direct_term():
    """P8 at 0.5 GHz: the off-diagonal Z_dir entries are non-zero, and leaving them out changes
    the would-be C_jk = 1/(j omega Z_jk) by more than 100 x the AD-152 tolerance (|Z_jk /
    (Z_jk - Z_dir,jk) - 1|; Z is capacitive there, so a relative change of Z_jk is one of C_jk;
    the fit itself logs the spread without the off-diagonal Z_dir)."""
    res = case_data("P8", 0.5e9)["res"]
    changes = []
    for j in range(3):
        for k in range(3):
            if j == k:
                continue
            assert res.z_dir[j, k] != 0.0
            changes.append(abs(res.z[j, k] / (res.z[j, k] - res.z_dir[j, k]) - 1.0))
    log("AD-153", "P8 direct term", z_dir=res.z_dir, min_change=min(changes),
        limit=100.0 * REL_152)
    assert min(changes) > 100.0 * REL_152, changes


def test_AD_153_report(monkeypatch):
    """Sec. 5 step 5, D62: amplification, side, z_dir_jj, asymmetry == max |Z - Z^T| as
    reported; reactance_estimate == the D62 formula by hand in the same operation order (r_0
    given) and None (not given); Z, Z_dir and B unchanged by r_0 (`==`); settings: the orders
    of the matrix, also with a matrix whose settings carry orders (every I_P call gets them);
    the D62 estimate also on a stack with z_bottom != 0 (`report_raised_stack`, fix T4)."""
    d = case_data("P8", 0.5e9)
    res = d["res"]
    for j in range(3):
        assert res.z_dir_jj[j] == res.z_dir[j, j]
        assert res.amplification[j] == abs(res.z_dir[j, j]) / abs(res.z[j, j])
        assert res.side[j] == math.sqrt(res.feed_area[j])
        assert rel(res.feed_area[j], A_CELL**2) <= 1.0e-15
        assert res.reactance_estimate[j] is None
    assert res.asymmetry == float(np.max(np.abs(res.z - res.z.T)))
    assert res.settings == {} and res.residual >= 0.0 and res.condition >= 1.0
    assert any("follows the mesh" in r for r in res.reported)
    radii = (0.3 * MM, None, 0.65 * MM)
    with_r = [dataclasses.replace(p, r_0=r) for p, r in zip(d["ports"], radii)]
    res_r = ports.port_impedance(d["mesh"], with_r, d["matrix"], d["kernels"], d["port_tables"],
                                 d["stack"], d["omega"])
    assert np.array_equal(res_r.z, res.z) and np.array_equal(res_r.z_dir, res.z_dir)
    assert np.array_equal(res_r.b, res.b)
    for j, r_0 in enumerate(radii):
        if r_0 is None:
            assert res_r.reactance_estimate[j] is None
            continue
        h = with_r[j].z_p - with_r[j].z_g
        hand = d["omega"] * tl.MU_0 * h / (2.0 * math.pi) * math.log(
            ports.GMD_SQUARE * res_r.side[j] / r_0)
        assert res_r.reactance_estimate[j] == hand
        assert hand > 0.0
    log("AD-153", "P8 report", amplification=res.amplification, asymmetry=res.asymmetry,
        estimate=res_r.reactance_estimate, z=res.z)
    # orders recorded in the matrix are used for every I_P
    seen = []
    real = mom._pair

    def wrapper(request, stack, p, q, given):
        seen.append(given)
        return real(request, stack, p, q, given)

    monkeypatch.setattr(mom, "_pair", wrapper)
    matrix = dataclasses.replace(d["matrix"], settings={"n_f": 5})
    res_o = ports.port_impedance(d["mesh"], d["ports"], matrix, d["kernels"], d["port_tables"],
                                 d["stack"], d["omega"], engine="python")
    assert res_o.settings == {"n_f": 5}
    assert seen and all(o == {"n_f": 5} for o in seen)
    assert len(seen) == 9
    assert res_o.near + res_o.far == 21
    report_raised_stack()


Z_RAISE = 1.0 * MM
"""Fix T4: the height by which `raised_setup` moves `cheap_setup` up (z_bottom = 1 mm)."""
SP_RAISED = tl.Stack([M.layer(4.34 * (1 - 0.02j)), M.layer(1.0)], [Z_RAISE + Z_SP], "pec",
                     "halfspace", z_bottom=Z_RAISE)
"""SP moved up by Z_RAISE (fix T4)."""


def report_raised_stack():
    """Fix T4 (part of `test_AD_153_report`): D62 on a stack with z_bottom = 1 mm, so that h =
    z_p - z_g = 0.8 mm differs from z_p = 1.8 mm. `cheap_setup` moved up by Z_RAISE: the K^Phi
    table is `test_ports.cheap_k` relabelled to the raised level (`dataclasses.replace`; only
    the checks read it), constant port kernel objects, C = (3 - j) I. reactance_estimate ==
    the D62 formula by hand with h = z_p - z_g (`==`), None without r_0."""
    mesh0, _, matrix, kernels0, _ = cheap_setup()
    z_p = Z_RAISE + Z_SP
    mesh = mom.Mesh([(c[0], c[1], c[2], c[3], z_p) for c in mesh0.cells])
    k = dataclasses.replace(kernels0[("k_phi", Z_SP, Z_SP)], z_m=z_p, z_n=z_p)
    table = R.ConstantKernel("p_phi", True, 2.2 * MM, f=1.0 + 0.5j, c_s=k.c_s)
    port_list = [ports.FilamentPort(0.25 * MM, 0.25 * MM, z_p, Z_RAISE, r_0=0.1 * MM),
                 ports.FilamentPort(0.75 * MM, 0.75 * MM, z_p, Z_RAISE)]
    omega = M.OMEGA25
    res = ports.port_impedance(mesh, port_list, matrix, {("k_phi", z_p, z_p): k},
                               {("p_phi", Z_RAISE, z_p, z_p): table}, SP_RAISED, omega)
    h = port_list[0].z_p - port_list[0].z_g
    assert h != port_list[0].z_p
    hand = omega * tl.MU_0 * h / (2.0 * math.pi) * math.log(
        ports.GMD_SQUARE * res.side[0] / port_list[0].r_0)
    assert res.reactance_estimate[0] == hand and hand > 0.0
    assert res.reactance_estimate[1] is None
    log("AD-153", "raised stack D62", h=h, z_p=z_p, estimate=hand)


# ======================================================================= checks


def cheap_setup():
    """A 2 x 2 mesh of 0.5 mm cells at 0.8 mm on SP, a real K^Phi table (`test_ports.cheap_k`,
    tau_tab 1e-4) and constant port kernel objects: for the checks (no driver call)."""
    a = 0.5 * MM
    mesh = mom.Mesh([(ix * a, iy * a, (ix + 1) * a, (iy + 1) * a, Z_SP)
                     for iy in range(2) for ix in range(2)])
    k = T.cheap_k()
    kernels = {("k_phi", Z_SP, Z_SP): k}
    table = R.ConstantKernel("p_phi", True, 2.2 * MM, f=1.0 + 0.5j, c_s=k.c_s)
    port_tables = {("p_phi", 0.0, Z_SP, Z_SP): table}
    count = len(mesh.rooftops)
    c = np.eye(count, dtype=complex) * (3.0 - 1.0j)
    matrix = mom.MatrixResult(matrix=c, near_pairs=0, far_pairs=0, max_cell_d=0.0,
                              reported=(), settings={})
    port_list = [ports.FilamentPort(0.25 * MM, 0.25 * MM, Z_SP, 0.0),
                 ports.FilamentPort(0.75 * MM, 0.75 * MM, Z_SP, 0.0)]
    return mesh, port_list, matrix, kernels, port_tables


Z_UP = 1.2 * MM
"""Fix T5, C1: the level of the patch above the feed level of `cheap_setup` (in the air layer
of SP)."""


def two_level_setup():
    """Fix T5, C1: `cheap_setup` plus two 0.5 mm cells at Z_UP (one rooftop), and the port
    tables of a port at 0.8 mm: the same-level constant object of `cheap_setup` and a
    constant other-level object at Z_UP (another value of F). Returns (mesh, port_list,
    port_tables)."""
    mesh0, port_list, _, _, port_tables0 = cheap_setup()
    a = 0.5 * MM
    mesh = mom.Mesh(list(mesh0.cells) + [(0.0, 0.0, a, a, Z_UP), (a, 0.0, 2 * a, a, Z_UP)])
    port_tables = dict(port_tables0)
    port_tables[("p_phi", 0.0, Z_SP, Z_UP)] = R.ConstantKernel("p_phi", False, 2.2 * MM,
                                                               f=2.0 - 0.5j)
    return mesh, port_list, port_tables


def hand_ip(port_tables, key, mesh, a, b):
    """I_P of the cell pair (a, b) by hand: `mom.cell_pair_integral` with the cell of lower
    index as observation cell, weights "1", default orders."""
    lo, hi = min(a, b), max(a, b)
    return mom.cell_pair_integral(port_tables[key], SP, mesh.cells[lo], "1", mesh.cells[hi],
                                  "1").value


def cell_area(cell):
    return (cell[2] - cell[0]) * (cell[3] - cell[1])


def test_AD_152_two_level_b():
    """Fix T5 (spec review 5, Q214): b on a mesh with a rooftop level above the feed level,
    cheap (constant kernel objects, no driver): b == the hand sum in the operation order of the
    `b_filament` docstring with the table of the level of p (the other-level object for the
    upper cells), `==`."""
    t0 = time.perf_counter()
    mesh, port_list, port_tables = two_level_setup()
    omega = M.OMEGA25
    res = ports.b_filament(mesh, port_list[0], port_tables, SP, omega)
    upper = 0
    for i, (plus, minus, _) in enumerate(mesh.rooftops):
        total = 0j
        for e in res.feed_cells:
            for p, sigma in ((plus, 1.0), (minus, -1.0)):
                key = ("p_phi", 0.0, Z_SP, mesh.cells[p][4])
                total += sigma * hand_ip(port_tables, key, mesh, e, p) / cell_area(mesh.cells[p])
        hand = (total / res.feed_area) / (1j * omega * tl.EPS_0)
        assert res.b[i] == hand, i
        upper += mesh.cells[plus][4] == Z_UP
    assert upper == 1 and res.b[-1] != 0.0
    log("AD-152", "two-level b (cheap)", b_upper=res.b[-1], seconds=time.perf_counter() - t0)


def test_AD_153_unequal_feeds():
    """Fix T2 (spec review 2): `cheap_setup` with the second port on the edge between cells 2
    and 3 (two cells, A_2 = 2 A_1): Z_dir == the hand sum (total / (A_j A_k)) / (j omega eps_0)
    for every j, k (`==`); the feed areas by hand. Fix C2: the report names the port index in
    `port_impedance` and no index in `b_filament`."""
    t0 = time.perf_counter()
    mesh, port_list, matrix, kernels, port_tables = cheap_setup()
    omega = M.OMEGA25
    two = [port_list[0], ports.FilamentPort(0.5 * MM, 0.75 * MM, Z_SP, 0.0)]
    res = ports.port_impedance(mesh, two, matrix, kernels, port_tables, SP, omega)
    cells = mesh.cells
    assert res.feed_cells == ((0,), (2, 3))
    areas = (cell_area(cells[0]), cell_area(cells[2]) + cell_area(cells[3]))
    assert res.feed_area == areas and areas[0] != areas[1]
    key = ("p_phi", 0.0, Z_SP, Z_SP)
    for j in range(2):
        for k in range(2):
            total = 0j
            for e in res.feed_cells[j]:
                for e2 in res.feed_cells[k]:
                    total += hand_ip(port_tables, key, mesh, e, e2)
            hand = (total / (areas[j] * areas[k])) / (1j * omega * tl.EPS_0)
            assert res.z_dir[j, k] == hand, (j, k)
    text = "no feed size s, the feed area follows the mesh (D61)"
    assert f"port 0: {text}" in res.reported and f"port 1: {text}" in res.reported
    one = ports.b_filament(mesh, two[1], port_tables, SP, omega)
    assert f"the port: {text}" in one.reported
    assert not any(r.startswith("port ") for r in one.reported)
    log("AD-153", "unequal feeds (cheap)", z_dir=res.z_dir, seconds=time.perf_counter() - t0)


def test_AD_153_settings():
    """Fix C3 (D50): the results record the non-default settings of the port tables used, as
    copies of the tables' `settings`: on `shifted_case` (K^Phi table at tau_tab = SHIFT_TAU,
    so the same-level port table records it; the other-level table at the defaults records
    nothing) `b_filament` and `port_impedance` (C = I, cheap) give {"port_tables": {key:
    {"tau_tab": SHIFT_TAU}}}, next to the orders given."""
    mesh, port, kernels, built, omega, _ = shifted_case()
    t0 = time.perf_counter()
    low = ("p_phi", 0.0, Z_MLL1, Z_MLL1)
    assert built[low].settings == {"tau_tab": SHIFT_TAU}
    assert built[("p_phi", 0.0, Z_MLL1, Z_MLL2)].settings == {}
    want = {"port_tables": {low: {"tau_tab": SHIFT_TAU}}}
    res = ports.b_filament(mesh, port, built, MLL, omega)
    assert res.settings == want
    assert res.settings["port_tables"][low] is not built[low].settings
    res_o = ports.b_filament(mesh, port, built, MLL, omega, orders={"n_f": 5})
    assert res_o.settings == {"n_f": 5, **want}
    for orders in ({}, {"n_f": 5}):
        matrix = mom.MatrixResult(matrix=np.eye(len(mesh.rooftops), dtype=complex),
                                  near_pairs=0, far_pairs=0, max_cell_d=0.0, reported=(),
                                  settings=orders)
        res_z = ports.port_impedance(mesh, [port], matrix, kernels, built, MLL, omega)
        assert res_z.settings == {**orders, **want}
    log("AD-153", "settings", settings=str(res_o.settings), seconds=time.perf_counter() - t0)


NO_DECAY = tl.Stack([tl.Layer(-4.0, 2.0, 1.0, 1.0), tl.Layer(1.0, 1.0, 1.0, 1.0)], [Z_SP], "pec",
                    "halfspace", z_bottom=0.0)
"""A uniaxial layer in which nothing decays, Re sqrt(eps_t/eps_z) = 0 (WP-08t)."""


def test_AD_153_checks(monkeypatch):
    """Every error of Sec. 4.1 raises ValueError before any `mom._pair` call (the integrals of
    the port excitation; counted) in `b_filament` and `port_impedance`, and before any table in
    `port_kernels`;
    among them z_g not on the bottom plane, ports on two levels, a matrix of the wrong size,
    and in `b_filament` a rooftop level below z_p (Q210 (b), fix C1). The C_s check of
    `port_impedance` (D134 (vi), AD-153 as amended): a same-level port table whose c_s differs
    from the K^Phi table's by one ulp, or is 0.0, raises; one that shares the K^Phi table's c_s
    passes also when that c_s is not the stack's; no k_table attribute is read (the constant
    port kernels have none)."""
    mesh, port_list, matrix, kernels, port_tables = cheap_setup()
    omega = M.OMEGA25
    calls = []
    real = mom._pair

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(mom, "_pair", counted)
    good = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, SP, omega,
                                engine="python")
    assert good.z.shape == (2, 2) and calls
    assert ports.b_filament(mesh, port_list[0], port_tables, SP, omega).b.shape == (4,)
    calls.clear()

    def other_c_s():
        """A same-level port table whose c_s is the K^Phi table's with its real part moved by
        one ulp (the C_s check is exact; D134 (vi))."""
        c_k = complex(kernels[("k_phi", Z_SP, Z_SP)].c_s)
        c_s = complex(math.nextafter(c_k.real, math.inf), c_k.imag)
        assert c_s != c_k
        return {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("p_phi", True, 2.2 * MM,
                                                              c_s=c_s)}

    p0 = port_list[0]
    off_bottom = dict(port_tables)
    off_table = R.ConstantKernel("p_phi", True, 2.2 * MM, f=0.5, c_s=kernels[("k_phi", Z_SP,
                                                                              Z_SP)].c_s)
    off_bottom[("p_phi", 0.2 * MM, Z_SP, Z_SP)] = off_table
    ml_mesh = mom.Mesh(list(mesh.cells) + [(0.0, 0.0, 0.5 * MM, 0.5 * MM, 0.4 * MM),
                                           (0.5 * MM, 0.0, MM, 0.5 * MM, 0.4 * MM)])
    k = kernels[("k_phi", Z_SP, Z_SP)]
    bad_pi = [
        {"mesh": "mesh"}, {"ports": []}, {"ports": p0}, {"ports": [p0, "port"]},
        {"ports": "ab"}, {"stack": "stack"}, {"stack": NO_DECAY}, {"omega": 0.0},
        {"omega": math.nan}, {"omega": True},
        {"ports": [p0, dataclasses.replace(p0, z_g=0.2 * MM)]},  # z_g not on the bottom plane
        {"ports": [p0, dataclasses.replace(p0, z_g=0.2 * MM)],  # ... with its tables present
         "port_tables": off_bottom},
        {"ports": [dataclasses.replace(p0, z_g=-0.1 * MM)]},  # z_g below the stack
        {"ports": [p0, ports.FilamentPort(0.25 * MM, 0.25 * MM, 0.4 * MM, 0.0)]},  # two z_p
        {"ports": [ports.FilamentPort(0.25 * MM, 0.25 * MM, 0.4 * MM, 0.0)]},  # z_p no rooftop
        {"ports": [ports.FilamentPort(5.0 * MM, 0.25 * MM, Z_SP, 0.0)]},  # outside the mesh
        {"matrix": "C"}, {"matrix": dataclasses.replace(matrix, matrix=np.eye(3))},
        {"matrix": dataclasses.replace(matrix, matrix=np.eye(4)[:, :3])},
        {"matrix": dataclasses.replace(matrix, matrix=np.full((4, 4), math.nan))},
        {"matrix": dataclasses.replace(matrix, matrix=np.array([["a"] * 4] * 4))},
        {"matrix": dataclasses.replace(matrix, settings={"n_x": 3})},
        {"matrix": dataclasses.replace(matrix, settings={"n_f": 0})},
        {"matrix": dataclasses.replace(matrix, settings="n_f")},
        {"kernels": []}, {"kernels": {}},
        {"kernels": {("k_phi", Z_SP, Z_SP): "table"}},
        {"kernels": {("k_phi", Z_SP, Z_SP): dataclasses.replace(k, kind="g_a_xx")}},
        {"kernels": {("k_phi", Z_SP, Z_SP): dataclasses.replace(k, z_m=0.4 * MM)}},
        {"kernels": {("k_phi", Z_SP, Z_SP): dataclasses.replace(k, rho_max=0.5 * MM)}},
        {"port_tables": []}, {"port_tables": {}},
        {"port_tables": {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("k_phi", True, 1.0)}},
        {"port_tables": {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("p_phi", False, 1.0)}},
        {"port_tables": {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("p_phi", True,
                                                                      0.5 * MM)}},
        {"port_tables": {("p_phi", 0.0, Z_SP, Z_SP): object()}},
        {"port_tables": other_c_s()},  # c_s one ulp off kernels' k_phi c_s (the C_s check)
        # c_s 0.0: refused by the C_s check
        {"port_tables": {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("p_phi", True, 1.0)}},
        {"mesh": ml_mesh},  # a rooftop level below z_p
    ]
    args = {"mesh": mesh, "ports": port_list, "matrix": matrix, "kernels": kernels,
            "port_tables": port_tables, "stack": SP, "omega": omega}
    for change in bad_pi:
        kw = dict(args)
        kw.update(change)
        with pytest.raises(ValueError):
            ports.port_impedance(**kw)
    assert calls == [], len(calls)
    # D134 (vi): the C_s check compares with the K^Phi table of C, not with the stack: a K^Phi
    # table and a port table that share a c_s other than the stack's pass
    c2 = 2.0 * complex(k.c_s)
    assert c2 != k.c_s
    passing = ports.port_impedance(
        mesh, port_list, matrix, {("k_phi", Z_SP, Z_SP): dataclasses.replace(k, c_s=c2)},
        {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("p_phi", True, 2.2 * MM, f=1.0 + 0.5j,
                                                      c_s=c2)}, SP, omega)
    assert passing.z.shape == (2, 2)
    calls.clear()
    b_args = {"mesh": mesh, "port": p0, "port_tables": port_tables, "stack": SP,
              "omega": omega}
    # fix C1 (Q210 (b)): a port on Z_UP with the rooftop level 0.8 mm below it, every table
    # present (without the level check b would be computed)
    up_mesh, _, _ = two_level_setup()
    up_port = ports.FilamentPort(0.25 * MM, 0.25 * MM, Z_UP, 0.0)
    up_tables = {("p_phi", 0.0, Z_UP, Z_UP): R.ConstantKernel("p_phi", True, 2.2 * MM),
                 ("p_phi", 0.0, Z_UP, Z_SP): R.ConstantKernel("p_phi", False, 2.2 * MM)}
    with pytest.raises(ValueError, match="below the port level"):
        ports.b_filament(up_mesh, up_port, up_tables, SP, omega)
    bad_b = [
        {"mesh": None}, {"port": "port"}, {"stack": None}, {"stack": NO_DECAY}, {"omega": -1.0},
        {"orders": {"n_f": 0}}, {"orders": {"x": 1}}, {"orders": "n_f"},
        {"port": dataclasses.replace(p0, z_g=-1.0)},  # z_g below the stack
        {"port": ports.FilamentPort(0.25 * MM, 0.25 * MM, 3.0, 0.0)},  # no cell on z_p
        {"port": ports.FilamentPort(5.0 * MM, 0.25 * MM, Z_SP, 0.0)},
        {"port": ports.FilamentPort(5.0 * MM, 0.25 * MM, Z_SP, 0.0, 2.0 * MM)},
        {"port_tables": []}, {"port_tables": {}},
        {"port_tables": {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("p_phi", True,
                                                                      0.5 * MM)}},
        {"port_tables": {("p_phi", 0.0, Z_SP, Z_SP): R.ConstantKernel("g_a_xx", True, 1.0)}},
        {"port_tables": {("p_phi", 0.1 * MM, Z_SP, Z_SP): port_tables[("p_phi", 0.0, Z_SP,
                                                                       Z_SP)]}},
        {"mesh": mom.Mesh([(0.0, 0.0, MM, MM, 0.0), (MM, 0.0, 2 * MM, MM, 0.0)]),
         "port": ports.FilamentPort(0.5 * MM, 0.5 * MM, Z_SP, 0.0)},  # rooftop on the pec
        {"mesh": up_mesh, "port": up_port, "port_tables": up_tables},  # level below z_p (C1)
    ]
    for change in bad_b:
        kw = dict(b_args)
        kw.update(change)
        with pytest.raises(ValueError):
            ports.b_filament(**kw)
    assert calls == [], len(calls)
    built = []
    monkeypatch.setattr(ports, "voltage_kernel_table", lambda *a, **kw: built.append(a))
    k_args = {"mesh": mesh, "ports": port_list, "kernels": kernels, "stack": SP, "omega": omega}
    bad_k = [
        {"mesh": 1}, {"ports": []}, {"ports": [1]}, {"stack": NO_DECAY}, {"omega": math.inf},
        {"ports": [ports.FilamentPort(0.25 * MM, 0.25 * MM, Z_SP, -1.0)]},  # z_g outside
        {"ports": [ports.FilamentPort(0.25 * MM, 0.25 * MM, 0.4 * MM, 0.0)]},  # no rooftop
        {"ports": [ports.FilamentPort(0.25 * MM, 0.25 * MM, 1.6 * MM, 0.0)],
         "stack": T.STL},  # z_p on the top pec plane
        {"mesh": ml_mesh}, {"kernels": "k"}, {"kernels": {}},
        {"kernels": {("k_phi", Z_SP, Z_SP): R.ConstantKernel("k_phi", True, 1.0)}},
        {"kernels": {("k_phi", Z_SP, Z_SP): dataclasses.replace(k, z_n=0.4 * MM)}},
        {"kernels": {("k_phi", Z_SP, Z_SP): dataclasses.replace(k, rho_max=0.5 * MM)}},
    ]
    for change in bad_k:
        kw = dict(k_args)
        kw.update(change)
        with pytest.raises(ValueError):
            ports.port_kernels(**kw)
    assert built == []
