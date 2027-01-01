"""WP-10a: the matrix fill in C++ (pymom/_native.py, the module pymom_native) against the Python
code, which is the reference for every number (WP-10a Sec. 6; limits D164).

The mesh "hairpin(h, k, levels)": 0.762 mm of eps_r 3.66 (1 - 0.0037j) on pec, 2.45 GHz, lossless
metal; two feed lines of 1.6 mm; cell length h mm, k edge steps; two levels: the same metal again
at half the height, moved by (0.8, 0.8) mm. Tables at tau_tab 1e-5 unless said otherwise. Every
comparison is one line "R10LOG {json}" (run with -s). (0.8, 3, 2) is slow: PYMOM_SLOW_TAIL_REFS=1.
"""

import dataclasses
import functools
import json
import math
import os
import threading
import time

import numpy as np
import pymom_native
import pytest

from pymom import _native, mom, tables, tl
from pymom.circuit import LineEnd, mesh_circuit

H = 0.762e-3
"""The thickness of the substrate."""
OMEGA = 2.0 * math.pi * 2.45e9
SLOW = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"

# (x, y, width, height) in mm
RECTS = ((4, 4, 5.6, 1.6), (4, 5.6, 1.6, 16.4), (8, 5.6, 1.6, 16.4), (10.6, 20.4, 5.6, 1.6),
         (10.6, 4, 1.6, 16.4), (14.6, 4, 1.6, 16.4), (17.2, 4, 5.6, 1.6), (17.2, 5.6, 1.6, 16.4),
         (21.2, 5.6, 1.6, 16.4), (0, 6.2, 4, 1.6), (22.8, 6.2, 4, 1.6))

# the places of the 16 integrals of the C++ (K first, then G) in mom._BASIC
BASIC_OF_PLACE = (7, 0, 1, 2, 3, 4, 5, 6)


def log(test, **numbers):
    print("R10LOG " + json.dumps({"test": test, **numbers}, default=str))


@functools.lru_cache(maxsize=None)
def stack(mu=1.0):
    eps = 3.66 * (1 - 0.0037j)
    return tl.Stack([tl.Layer(eps, eps, mu, mu), tl.Layer(1, 1, 1, 1)], [H], bottom="pec",
                    top="halfspace", z_bottom=0.0)


@functools.lru_cache(maxsize=None)
def hairpin(h, k, levels):
    def rects(z, move):
        out = []
        for x, y, width, height in RECTS:
            x0, y0 = (x + move) * 1e-3, (y + move) * 1e-3
            x1, y1 = (x + move + width) * 1e-3, (y + move + height) * 1e-3
            out.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z))
        return out
    metal = rects(H, 0.0) + (rects(H / 2, 0.8) if levels == 2 else [])
    ports = [LineEnd(0.0, 7e-3, H, 0.0, width=1.6e-3),
             LineEnd(26.8e-3, 7e-3, H, 0.0, width=1.6e-3)]
    return mesh_circuit(metal, ports, stack(), 3.8e9, h * 1e-3, k).mesh


@functools.lru_cache(maxsize=None)
def kernels_of(mesh, mu=1.0, tau_tab=1e-5):
    if not mesh.rooftops:
        return {}
    return mom.mesh_kernels(mesh, stack(mu), OMEGA, tau_tab=tau_tab)


def mixed_kernels(mesh, of_g, of_k=None):
    """The tables of G^A and of K^Phi built with different settings, so that their pieces
    differ."""
    of_k = {"tau_tab": 1e-5} if of_k is None else of_k
    g_tables = mom.mesh_kernels(mesh, stack(), OMEGA, **of_g)
    k_tables = mom.mesh_kernels(mesh, stack(), OMEGA, **of_k)
    return {key: (g_tables[key] if key[0] == "g_a_xx" else k_tables[key]) for key in k_tables}


def differ_in_pieces(kernels):
    return any(kernels["g_a_xx", a, b].starts != kernels["k_phi", a, b].starts
               for kind, a, b in kernels if kind == "k_phi")


def z_s_per_cell(mesh):
    return (0.01 + 0.02j) * (1 + np.arange(len(mesh.cells)) % 3)


def patch():
    """A square of 4 mm on one level with cells down to 2 um."""
    lines = [0, 2e-6, 4e-6, 1e-4, 1e-3, 2e-3, 3e-3, 3.999e-3, 4e-3]
    return mom.Mesh(tuple((lines[i], lines[j], lines[i + 1], lines[j + 1], H)
                          for j in range(len(lines) - 1) for i in range(len(lines) - 1)))


def strip(cells):
    """`cells` cells of 1 mm in a row: N = cells - 1."""
    return mom.Mesh(tuple((n * 1e-3, 0.0, (n + 1) * 1e-3, 1e-3, H) for n in range(cells)))


def many_sides():
    """60 cells in a row, each of another length."""
    lines = [0.0]
    for n in range(60):
        lines.append(lines[-1] + 0.5e-3 + 7e-6 * n)
    return mom.Mesh(tuple((lines[n], 0.0, lines[n + 1], 1e-3, H) for n in range(60)))


def perpendicular_levels():
    """Currents along x only on one level and along y only on the other: no G^A between them."""
    lower = [(n * 1e-3, 0.0, (n + 1) * 1e-3, 1e-3, H / 2) for n in range(5)]
    upper = [(2e-3, n * 1e-3, 3e-3, (n + 1) * 1e-3, H) for n in range(5)]
    return mom.Mesh(tuple(lower + upper))


def compare_matrix(test, mesh, *, mu=1.0, z_s=0, kernels=None, threads=4):
    kernels = kernels_of(mesh, mu) if kernels is None else kernels
    reference = mom.z_matrix(mesh, kernels, stack(mu), OMEGA, z_s=z_s, engine="python").matrix
    start = time.perf_counter()
    result = _native.native_matrix(mesh, kernels, stack(mu), OMEGA, z_s=z_s, threads=threads)
    seconds = time.perf_counter() - start
    full = result.handle.copy_full(threads)
    assert full.shape == reference.shape
    largest = float(np.max(np.abs(reference), initial=0.0))
    difference = float(np.max(np.abs(full - reference), initial=0.0))
    difference = difference / largest if largest else difference
    log(test, N=len(mesh.rooftops), seconds=seconds, difference=difference)
    assert difference <= 1e-12


# ----------------------------------------------------------------------------- the matrix


@pytest.mark.parametrize("case", ["one_level", "two_levels", "mu_and_z_s", "other_pieces",
                                  "patch", "one_cell_block", "many_sides",
                                  "perpendicular_levels", "N0", "N1", "N2"])
def test_AD_126_native_matrix(case):
    if case == "one_level":
        compare_matrix(case, hairpin(0.8, 1, 1))
    elif case == "two_levels":
        compare_matrix(case, hairpin(1.6, 1, 2))
    elif case == "mu_and_z_s":
        mesh = hairpin(1.6, 1, 2)
        compare_matrix(case, mesh, mu=1.5 - 0.02j, z_s=z_s_per_cell(mesh))
    elif case == "other_pieces":
        mesh = hairpin(1.6, 1, 2)
        kernels = mixed_kernels(mesh, {"tau_tab": 1e-8, "c_lambda": 0.2})
        assert differ_in_pieces(kernels)
        compare_matrix(case, mesh, kernels=kernels)
    elif case == "patch":
        compare_matrix(case, patch())
    elif case == "one_cell_block":
        mesh = strip(65)  # a block of 64 cells and one of 1
        compare_matrix(case, mesh)
    elif case == "many_sides":
        compare_matrix(case, many_sides())
    elif case == "perpendicular_levels":
        mesh = perpendicular_levels()
        low, high = mesh.levels
        kernels = kernels_of(mesh)
        between = {key: table for key, table in kernels.items()
                   if key != ("g_a_xx", low, high)}
        compare_matrix(case, mesh, kernels=between)
    else:
        mesh = strip(int(case[1]) + 1)
        assert len(mesh.rooftops) == int(case[1])
        compare_matrix(case, mesh)


@pytest.mark.skipif(not SLOW, reason="slow: PYMOM_SLOW_TAIL_REFS=1")
def test_AD_126_native_matrix_slow():
    mesh = hairpin(0.8, 3, 2)
    assert len(mesh.rooftops) == 4650
    compare_matrix("slow", mesh, threads=8)


def test_AD_126_native_threads():
    mesh = hairpin(0.8, 2, 1)
    assert len(mesh.rooftops) == 1381
    kernels = kernels_of(mesh)
    one = _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=1)
    first = one.handle.copy_full(1)
    largest = np.abs(first).max()
    for threads in (2, 7, 28):
        start = time.perf_counter()
        result = _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=threads)
        difference = float(np.abs(result.handle.copy_full(threads) - first).max() / largest)
        log("threads", N=len(mesh.rooftops), threads=threads,
            seconds=time.perf_counter() - start, difference=difference)
        assert difference <= 1e-14
        assert (result.near_pairs, result.far_pairs, result.max_cell_d) == (
            one.near_pairs, one.far_pairs, one.max_cell_d)


def test_AD_126_native_threads_repeated():
    """A lost update of a tile is rare: many small fills with more threads than processors."""
    mesh = hairpin(0.8, 1, 1)
    kernels = kernels_of(mesh)
    prepared = _native.Prepared()

    def fill(threads):
        return _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=threads,
                                     prepared=prepared).handle.copy_full(1)

    first = fill(1)
    largest = np.abs(first).max()
    for _ in range(50):
        assert np.abs(fill(28) - first).max() <= 1e-14 * largest


def test_AD_126_native_short_table():
    """G^A between two levels is needed only for cells close together, K^Phi farther out: a table
    of G^A that ends earlier is allowed and changes nothing."""
    first = [(n * 1e-3, 0.0, (n + 1) * 1e-3, 1e-3, H) for n in range(3)]
    second = [(n * 1e-3, 2e-3, (n + 1) * 1e-3, 3e-3, H / 2) for n in range(3)]
    along_y = [(20e-3, n * 1e-3, 21e-3, (n + 1) * 1e-3, H) for n in range(3)]
    mesh = mom.Mesh(tuple(first + second + along_y))
    kernels = dict(kernels_of(mesh))
    key, = (k for k in kernels if k[0] == "g_a_xx" and k[1] != k[2])
    kernels[key] = tables.kernel_table("g_a_xx", stack(), OMEGA, key[1], key[2], 8e-3,
                                       tau_tab=1e-5)
    assert kernels[key].rho_max < 0.5 * kernels["k_phi", key[1], key[2]].rho_max
    compare_matrix("short_table", mesh, kernels=kernels)


@pytest.mark.parametrize("case", ["two_levels", "large_cells_and_settings"])
def test_AD_126_native_counts(case):
    if case == "two_levels":
        mesh, orders = hairpin(1.6, 1, 2), None
    else:  # cells above lambda_g/10, so that the matrix has a report
        lines = [0.0, 8e-3, 16e-3, 17e-3, 25e-3]
        mesh = mom.Mesh(tuple((lines[i], lines[j], lines[i + 1], lines[j + 1], H)
                              for j in range(4) for i in range(4)))
        orders = {"far_tol": 1e-7, "pair_tol": 1e-6}
    kernels = kernels_of(mesh)
    reference = mom.z_matrix(mesh, kernels, stack(), OMEGA, orders=orders, engine="python")
    result = _native.native_matrix(mesh, kernels, stack(), OMEGA, orders=orders, threads=3)
    assert result.near_pairs == reference.near_pairs
    assert result.far_pairs == reference.far_pairs
    assert result.max_cell_d == pytest.approx(reference.max_cell_d, rel=1e-14)
    assert result.reported == reference.reported
    assert result.settings == reference.settings
    if orders is not None:
        assert reference.reported
        difference = np.abs(result.handle.copy_full(1) - reference.matrix).max()
        assert difference <= 1e-12 * np.abs(reference.matrix).max()
    log("counts", case=case, near=result.near_pairs, far=result.far_pairs,
        cell_d=result.max_cell_d)


# ----------------------------------------------------------------------------- the parts


def fill_input(mesh, kernels, mesh_stack=None):
    """The arrays of one fill as native_matrix makes them."""
    halves = mom._rooftop_halves(mesh)
    plan = mom._fill_plan(mesh, halves, kernels)
    return _native._mesh_input(pymom_native, mesh, mesh_stack or stack(), halves, plan)


LAW = (mom.FAR_C, mom.FAR_WAVE_C, mom.FAR_WAVE_D, mom.N_MIN_FAR, mom.N_MAX_FAR)


def rules_of(data, mesh, tol):
    return _native._rules(_native.Prepared(), pymom_native, data.sides, mesh.grid,
                          data.wavelength, tol)


def border(tol=mom.PAIR_TOL):
    return (tol, mom.BORDER_DROP, mom.SEGMENT_TOL, mom.U_MAX, mom.N_MIN, mom.N_MAX_BORDER,
            mom.N_EXTRA)


def relative(mesh, pairs):
    """The corners (4, n) of the cells of the pairs (p, q) relative to p, and the 3-D gaps."""
    p, q, gap = [], [], []
    for one, other in pairs:
        _, cell_p, cell_q = mom._relative_cells(mesh, int(one), int(other))
        p.append(cell_p[:4])
        q.append(cell_q[:4])
        gap.append(mom._gap(cell_p, cell_q, abs(cell_p[4] - cell_q[4])))
    return np.array(p).T, np.array(q).T, np.array(gap)


@pytest.mark.parametrize("levels", [1, 2])
@pytest.mark.parametrize("tol", [1e-6, 1e-9, 1e-12])
def test_AD_127c_native_points(levels, tol):
    mesh = hairpin(0.8, 1, 1) if levels == 1 else hairpin(1.6, 1, 2)
    data = fill_input(mesh, kernels_of(mesh))
    found = pymom_native.test_points(data.mesh, data.tables, LAW,
                                     _native._wave_number(data.wavelength), tol)
    p, q, gap = relative(mesh, found[:, :2])
    law = mom._far_points(p, q, gap, data.wavelength, tol).T
    cpp = found[:, 2:]
    assert (cpp >= law).all()
    other = np.nonzero((cpp != law).any(axis=1))[0]
    # one more only where the distance is within 1e-6 of a limit of the law
    closer = mom._far_points(p[:, other], q[:, other], gap[other] * (1.0 - 1e-6),
                             data.wavelength, tol).T
    assert (cpp[other] <= np.maximum(law[other], closer)).all()
    assert (cpp - law <= 1).all()
    log("points", levels=levels, tol=tol, pairs=len(found), one_more=len(other),
        most=int(cpp.max()))


def pairs_mesh(levels):
    """Cells of different shapes spread over 30 mm: far pairs at many distances; rows of 0.1 mm
    make long thin cells, whose far pairs need the most points."""
    x = [0.0, 1e-3, 2.01e-3, 3.01e-3, 4e-3, 6e-3, 8e-3, 10e-3, 14e-3, 18e-3, 22e-3, 26e-3, 30e-3]
    y = [0.0, 0.1e-3, 0.2e-3, 1.2e-3]

    def grid(shift, z):
        return [(x[i] + shift, y[j], x[i + 1] + shift, y[j + 1], z)
                for j in range(len(y) - 1) for i in range(len(x) - 1)]

    return mom.Mesh(tuple(grid(0.0, H) + (grid(0.5e-3, H / 2) if levels == 2 else [])))


@pytest.mark.parametrize("levels", [1, 2])
@pytest.mark.parametrize("tol, fewest, most", [(1e-4, 2, 4), (1e-12, 6, 26)])
def test_AD_127c_native_pairs(levels, tol, fewest, most):
    """`tol` sets the numbers of points: together 2 (or 3) to 26."""
    mesh = pairs_mesh(levels)
    kernels = kernels_of(mesh)
    data = fill_input(mesh, kernels)
    rules, start = rules_of(data, mesh, tol)
    info, values = pymom_native.test_far(data.mesh, data.tables, rules, start, LAW,
                                         _native._wave_number(data.wavelength), tol)
    several = info[:, 5] > info[:, 4]
    assert several.any() and (~several).any()
    assert info[:, 2:4].min() <= fewest and info[:, 2:4].max() >= most
    # up to two pairs of every combination of numbers of points and of one or several pieces
    chosen = {}
    for n, row in enumerate(info):
        key = (int(row[2]), int(row[3]), bool(several[n]))
        chosen.setdefault(key, []).append(n)
    sample = list(dict.fromkeys(n for members in chosen.values()
                                for n in (members[0], members[-1])))
    worst = 0.0
    for n in sample:
        one, other = (int(c) for c in info[n, :2])
        _, p, q = mom._relative_cells(mesh, one, other)
        z = (mesh.cells[one][4], mesh.cells[other][4])
        reference = np.empty(8, dtype=complex)
        for place in range(8):
            kind, t_p, t_q = mom._BASIC[BASIC_OF_PLACE[place]]
            table = mom._lookup(kernels, kind, *z)
            reference[place] = mom.cell_pair_integral(table, stack(), p, t_p, q, t_q,
                                                      orders={"far_tol": tol}).value
        native = values[n, :8] + 1j * values[n, 8:]
        for of_kind in (slice(0, 1), slice(1, 8)):
            largest = np.abs(reference[of_kind]).max()
            worst = max(worst, float(np.abs(native[of_kind] - reference[of_kind]).max() / largest))
    log("pairs", levels=levels, tol=tol, pairs=len(sample), points=(int(info[:, 2:4].min()),
        int(info[:, 2:4].max())), difference=worst)
    assert worst <= 1e-12


def classes_mesh():
    """Cells for every kind of close pair; level 2 (z = H/2) overlaps the first group."""
    def grid(x, y, z):
        return [(x[i], y[j], x[i + 1], y[j + 1], z)
                for j in range(len(y) - 1) for i in range(len(x) - 1)]
    cells = (grid([0.0, 1e-3, 2e-3], [0.0, 1e-3, 2e-3], H)          # 0 ... 3
             + grid([2.3e-3, 3.3e-3, 4.3e-3], [0.0, 1e-3], H)        # 4, 5: a gap of 0.3 mm
             + grid([6e-3, 7e-3, 7.001e-3], [0.0, 1e-3], H)          # 6, 7: sides 1 : 1000
             + grid([0.5e-3, 1.5e-3, 2.5e-3], [0.5e-3, 1.5e-3], H / 2))   # 8, 9
    return mom.Mesh(tuple(cells))


CLASSES = {"self": (0, 0), "common_side": (0, 1), "common_side_y": (0, 2), "common_corner": (0, 3),
           "common_corner_exchanged": (3, 0), "gap": (1, 4), "overlap_two_levels": (0, 8),
           "two_levels_exchanged": (8, 1), "sides_1_1000": (6, 7), "thin_self": (7, 7),
           "thin_first": (7, 6)}


@pytest.mark.parametrize("cut", [False, True])
def test_AD_127b_native_classes(cut):
    """`cut`: the first piece of one table of a level pair is cut by the other one."""
    mesh = classes_mesh()
    kernels = (mixed_kernels(mesh, {"tau_tab": 1e-8, "c_lambda": 0.004},
                             {"tau_tab": 1e-8, "c_lambda": 0.008}) if cut else kernels_of(mesh))
    assert differ_in_pieces(kernels) or not cut
    data = fill_input(mesh, kernels)
    point, weight = _native._gauss(pymom_native)
    pairs = np.array(list(CLASSES.values()), dtype=np.int64)
    values = pymom_native.test_classes(data.mesh, data.tables, point, weight, border(), pairs)
    for name, (one, other), row in zip(CLASSES, pairs.tolist(), values):
        _, p, q = mom._relative_cells(mesh, one, other)
        z = (mesh.cells[one][4], mesh.cells[other][4])
        size = max((c[2] - c[0]) * (c[3] - c[1]) for c in (mesh.cells[one], mesh.cells[other]))
        larger = one if (mesh.cells[one][2] - mesh.cells[one][0]) * (
            mesh.cells[one][3] - mesh.cells[one][1]) == size else other
        _, own, _ = mom._relative_cells(mesh, larger, larger)
        native = row[:8] + 1j * row[8:]
        worst = 0.0
        for place in range(8):
            kind, t_p, t_q = mom._BASIC[BASIC_OF_PLACE[place]]
            table = mom._lookup(kernels, kind, *z)
            reference = mom.cell_pair_integral(table, stack(), p, t_p, q, t_q).value
            self_term = abs(mom.cell_pair_integral(
                mom._lookup(kernels, kind, own[4], own[4]), stack(), own, "1", own, "1").value)
            worst = max(worst, abs(native[place] - reference) / self_term)
        log("classes", case=name, cut=cut, difference=worst)
        assert worst <= 1e-10, name


def test_AD_145c_native_tables():
    # a strip of 6 mm on two levels and small c_lambda: many pieces, and the first piece of a
    # table is cut by the other table of its level pair
    mesh = mom.Mesh(tuple((n * 1e-3, 0.0, (n + 1) * 1e-3, 1e-3, z)
                          for z in (H / 2, H) for n in range(6)))
    kernels = mixed_kernels(mesh, {"tau_tab": 1e-10, "c_lambda": 0.004},
                            {"tau_tab": 1e-10, "c_lambda": 0.008})
    assert min(len(table.pieces) for table in kernels.values()) > 8
    assert differ_in_pieces(kernels)
    assert any(kernels["g_a_xx", a, b].starts[1] != kernels["k_phi", a, b].starts[1]
               for kind, a, b in kernels if kind == "k_phi")
    data = fill_input(mesh, kernels)
    levels = [mesh.levels[n] for n in range(2)]
    generator = np.random.default_rng(1)
    for low, high in ((0, 0), (0, 1), (1, 1)):
        g_table = mom._lookup(kernels, "g_a_xx", levels[low], levels[high])
        k_table = mom._lookup(kernels, "k_phi", levels[low], levels[high])
        same = low == high
        top = min(g_table.rho_max, k_table.rho_max)
        starts = sorted(set(g_table.starts) | set(k_table.starts))
        # 200 distances: the joints of the pieces, both ends and random ones, many near 0
        fixed = [s for s in starts if 0.0 < s < top] + [top, top * 1e-9, top * 1e-4]
        rho = np.concatenate([fixed, generator.uniform(0.0, top, 150 - len(fixed)),
                              top * 10.0 ** generator.uniform(-6.0, -1.0, 50)])
        if not same:
            rho[-1] = 0.0
        assert len(rho) == 200
        piece = np.searchsorted(np.array(starts), rho, side="right") - 1
        repeated = [table.repeated_integrals(rho) for table in (g_table, k_table)]
        kernel = [table.value_array(rho) for table in (k_table, g_table)]
        for blend in (False, True):
            far, close = pymom_native.test_table(data.tables, data.levels, low, high, rho, blend)
            worst = 0.0
            for of_kernel in range(2):  # K, G
                native = far[:, 2 * of_kernel] + 1j * far[:, 2 * of_kernel + 1]
                worst = max(worst, largest_of_piece(native, kernel[of_kernel], piece))
            for n in range(4):
                for of_kernel in range(2):  # G, K
                    native = close[:, n, 2 * of_kernel] + 1j * close[:, n, 2 * of_kernel + 1]
                    worst = max(worst, largest_of_piece(native, repeated[of_kernel][n], piece))
            log("tables", levels=(low, high), blend=blend, pieces=len(starts), difference=worst)
            assert worst <= 1e-12


def largest_of_piece(native, reference, piece):
    """The largest difference over the largest value of the reference on the same piece."""
    worst = 0.0
    for one in np.unique(piece):
        members = piece == one
        scale = np.abs(reference[members]).max()
        worst = max(worst, float(np.abs(native[members] - reference[members]).max() / scale))
    return worst


# ----------------------------------------------------------------------------- the interface


def test_AD_126_native_multiply():
    mesh = hairpin(1.6, 1, 2)
    result = _native.native_matrix(mesh, kernels_of(mesh), stack(), OMEGA, threads=2)
    full = result.handle.copy_full(2)
    unknowns = len(mesh.rooftops)
    assert result.handle.unknowns == unknowns
    assert result.handle.bytes == (lambda rows: rows * (rows + 1) // 2 * 96 * 96 * 16)(
        -(-unknowns // pymom_native.tile))
    generator = np.random.default_rng(2)
    for columns in (0, 1, 5, None):
        shape = (unknowns,) if columns is None else (unknowns, columns)
        x = np.asfortranarray(generator.standard_normal(shape)
                              + 1j * generator.standard_normal(shape))
        for threads in (1, 7):
            y = result.handle.multiply(x, threads)
            assert y.shape == shape and y.flags.f_contiguous
            reference = full @ x
            if columns != 0:
                assert np.abs(y - reference).max() <= 1e-13 * np.abs(reference).max()
    for i, j in ((0, 0), (3, unknowns - 1), (unknowns - 1, 3)):
        assert result.handle.entry(i, j) == full[i, j]


def poisoned(monkeypatch, which, kernel=slice(None)):
    """The tables of native_matrix with a nan: "far" in the last piece, "close" in all; `kernel`:
    the places of the numbers of one kernel in the last axis, or all."""
    original = _native._table_arrays

    def arrays(*args):
        out = list(original(*args))
        if which == "far":
            out[5][-1, 0, kernel] = np.nan
        else:
            out[6][:, 0, :, kernel] = np.nan
        return tuple(out)

    monkeypatch.setattr(_native, "_table_arrays", arrays)


def within(seconds, call):
    """`call` in a thread of its own: the test fails if it does not return in time."""
    outcome = []

    def run():
        try:
            outcome.append((call(), None))
        except BaseException as error:  # noqa: B036 (handed to the test)
            outcome.append((None, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "the call does not return"
    value, error = outcome[0]
    if error is not None:
        raise error
    return value


@pytest.mark.parametrize("threads", [1, 28])
@pytest.mark.parametrize("which", ["far", "close"])
def test_AD_126_native_nan(monkeypatch, which, threads):
    mesh = hairpin(0.4, 3, 1) if threads > 1 else hairpin(0.8, 1, 1)
    kernels = kernels_of(mesh)
    poisoned(monkeypatch, which)
    rule = "far" if which == "far" else "border"
    pattern = (rf"cell-pair integral \({rule} rule\) is nan or inf, '(g_a_xx|k_phi)' with the "
               r"weights '.*', '.*' of the cells \d+ and \d+: got")
    with pytest.raises(ValueError, match=pattern):
        within(60, lambda: _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=threads))


# far has K first, close has G first (_native._table_arrays)
@pytest.mark.parametrize("which, kernel, kind", [
    ("far", slice(0, 2), "k_phi"), ("far", slice(2, 4), "g_a_xx"),
    ("close", slice(2, 4), "k_phi"), ("close", slice(0, 2), "g_a_xx")])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_AD_126_native_nan_kernel(monkeypatch, which, kernel, kind, axis):
    """The message names the kernel that is nan, and the weights (1, 1) that come first."""
    mesh = strip(5)
    if axis == "y":
        mesh = mom.Mesh(tuple((y0, x0, y1, x1, z) for x0, y0, x1, y1, z in mesh.cells))
    kernels = kernels_of(mesh)
    poisoned(monkeypatch, which, kernel)
    with pytest.raises(ValueError, match=f"'{kind}' with the weights '1', '1' of the cells"):
        _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=1)


def test_AD_126_native_nan_message():
    """Every integral of the C++, for a pair (p, q) and for the same pair as (q, p)."""
    exchanged = (0, 1, 3, 2, 4, 6, 5, 7)  # G(u, 1) and G(1, u'), G(v, 1) and G(1, v')
    for number, rule in ((2, "border"), (3, "far")):
        for place in range(8):
            for p, q, named in ((4, 9, place), (9, 4, exchanged[place])):
                kind, t_p, t_q = mom._BASIC[BASIC_OF_PLACE[named]]
                with pytest.raises(ValueError) as found:
                    _native._raise((number, place, p, q, complex(math.nan, 0.0)))
                assert (f"({rule} rule) is nan or inf, {kind!r} with the weights {t_p!r}, {t_q!r} "
                        "of the cells 4 and 9") in str(found.value)


def test_AD_126_native_first_not_finite():
    """An inf at one place of the matrix is found there, named (i, j) with i <= j."""
    generator = np.random.default_rng(4)
    row, bent = strip(100), hairpin(0.8, 1, 1)
    unknowns = len(bent.rooftops)
    places = [(row, i, i) for i in range(99)]  # two rows of tiles, the last one not full
    places += [(row, i, (37 * i + 5) % 99) for i in range(99)]
    places += [(bent, *generator.integers(0, unknowns, 2).tolist()) for _ in range(40)]
    prepared = {id(mesh): _native.Prepared() for mesh in (row, bent)}
    for n, (mesh, i, j) in enumerate(places):
        handle = _native.native_matrix(mesh, kernels_of(mesh), stack(), OMEGA, threads=2,
                                       prepared=prepared[id(mesh)]).handle
        assert handle.first_not_finite(2) is None
        handle.add_list(np.array([i]), np.array([j]), np.array([complex(math.inf, 0.0)]))
        assert handle.first_not_finite(1 + n % 3) == (min(i, j), max(i, j))


def test_AD_126_native_nan_ohmic(monkeypatch):
    mesh = hairpin(0.8, 1, 1)
    kernels = kernels_of(mesh)
    original = mom._l_value
    monkeypatch.setattr(mom, "_l_value", lambda m, i, j, z: complex(math.inf, 0.0)
                        if (i, j) == (3, 3) else original(m, i, j, z))
    with pytest.raises(ValueError) as expected:
        mom.z_matrix(mesh, kernels, stack(), OMEGA, z_s=0.01, engine="python")
    with pytest.raises(ValueError, match=r"C\[3, 3\] is nan or inf: got") as found:
        within(60, lambda: _native.native_matrix(mesh, kernels, stack(), OMEGA, z_s=0.01,
                                                 threads=28))
    assert str(found.value).split(":")[0] == str(expected.value).split(":")[0]


class Wrapped:
    """A kernel object with the interface of a table that is no KernelTable."""

    def __init__(self, table):
        self.__dict__["_table"] = table

    def __getattr__(self, name):
        return getattr(self.__dict__["_table"], name)


class NoWavelength(Wrapped):
    def __getattr__(self, name):
        if name == "wavelength":
            raise AttributeError(name)
        return super().__getattr__(name)


def test_native_refused():
    mesh = hairpin(1.6, 1, 2)
    kernels = kernels_of(mesh)
    low, high = mesh.levels
    assert _native.refused(mesh, kernels, None) is None
    assert _native.refused(mesh, kernels, {"pair_tol": 1e-7, "far_tol": 1e-7}) is None
    cases = [({"pair_rule": "product"}, kernels, "product rule of the pairs"),
             ({"n_o": 8}, kernels, "product rule of the pairs"),
             ({"far_rule": "product"}, kernels, "product rule of the far pairs"),
             ({"n_f": 4}, kernels, "product rule of the far pairs")]
    key = ("k_phi", low, high)
    table = kernels[key]
    cases.append((None, {**kernels, key: Wrapped(table)}, "not a KernelTable"))
    cases.append((None, {**kernels, key: NoWavelength(table)}, "no wavelength"))
    cases.append((None, {**kernels, ("k_phi", high, low): dataclasses.replace(table)},
                  "different kernel objects"))
    starts = tuple(np.linspace(0.0, table.rho_max, 300, endpoint=False).tolist())
    cases.append((None, {**kernels, key: dataclasses.replace(table, starts=starts)},
                  "more than 255 pieces"))
    for orders, given, text in cases:
        reason = _native.refused(mesh, given, orders)
        assert reason is not None and text in reason, (text, reason)
        if text != "more than 255 pieces":
            with pytest.raises(ValueError, match=text):
                _native.native_matrix(mesh, given, stack(), OMEGA, orders=orders)
    # the same object for both orders of the levels is not refused
    assert _native.refused(mesh, {**kernels, ("k_phi", high, low): table}, None) is None
    with pytest.raises(ValueError, match="threads"):
        _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=0)


def test_native_no_memory(monkeypatch):
    mesh = hairpin(0.8, 1, 1)
    kernels = kernels_of(mesh)
    needed = _native._matrix_bytes(len(mesh.rooftops), pymom_native.tile)
    monkeypatch.setattr(_native, "_available_memory", lambda: needed - 1)
    monkeypatch.setattr(_native, "_mesh_input", lambda *args: pytest.fail("work was done"))
    with pytest.raises(MemoryError, match=r"needs \d+ bytes"):
        _native.native_matrix(mesh, kernels, stack(), OMEGA)


def test_native_prepared_other_mesh():
    """Points and weights kept from a mesh with as many side lengths, but other ones."""
    prepared = _native.Prepared()
    for length in (0.7e-3, 1e-3):  # the second one needs no larger m
        mesh = mom.Mesh(tuple((n * length, 0.0, (n + 1) * length, 0.5e-3, H) for n in range(12)))
        kernels = kernels_of(mesh)
        result = _native.native_matrix(mesh, kernels, stack(), OMEGA, prepared=prepared, threads=2)
        reference = mom.z_matrix(mesh, kernels, stack(), OMEGA, engine="python").matrix
        assert np.abs(result.handle.copy_full(1) - reference).max() <= (
            1e-12 * np.abs(reference).max())


def test_native_prepared_one_more():
    """One m more than the law gives in Python: the C++ rounds the distance down."""
    mesh = hairpin(0.8, 1, 1)
    kernels = kernels_of(mesh)
    prepared = _native.Prepared()
    _native.native_matrix(mesh, kernels, stack(), OMEGA, prepared=prepared, threads=2)
    grid, sides = prepared.sides
    wavelength = min(float(table.wavelength) for table in kernels.values())
    for a, p in enumerate(sides):
        for c, q in enumerate(sides):
            p_, q_ = p / grid, q / grid
            law = mom._far_points(np.array([[0.0], [0.0], [p_], [p_]]),
                                  np.array([[0.0], [0.0], [q_], [q_]]),
                                  np.array([max(p_, q_)]), wavelength, mom.FAR_TOL)[0][0]
            assert prepared.most[a * len(sides) + c] == min(law + 1, pymom_native.max_points)


def test_native_prepared():
    """The points and weights are kept for the same mesh and made anew for a larger m."""
    mesh = hairpin(0.8, 1, 1)
    kernels = kernels_of(mesh)
    prepared = _native.Prepared()
    calls = []
    original = mom._axis_rules

    def counted(a, c, m):
        calls.append(m)
        return original(a, c, m)

    with pytest.MonkeyPatch.context() as patch_context:
        patch_context.setattr(mom, "_axis_rules", counted)
        _native.native_matrix(mesh, kernels, stack(), OMEGA, prepared=prepared, threads=2)
        first = len(calls)
        assert first
        _native.native_matrix(mesh, kernels, stack(), OMEGA, prepared=prepared, threads=2,
                              orders={"far_tol": 1e-6})
        assert len(calls) == first
        # tighter: up to 26 points, at most max_points
        result = _native.native_matrix(mesh, kernels, stack(), OMEGA, prepared=prepared,
                                       threads=2, orders={"far_tol": 1e-12})
        assert len(calls) > first
    reference = mom.z_matrix(mesh, kernels, stack(), OMEGA, orders={"far_tol": 1e-12},
                             engine="python").matrix
    difference = np.abs(result.handle.copy_full(2) - reference).max() / np.abs(reference).max()
    log("far_tol_1e-12", N=len(mesh.rooftops), difference=float(difference))
    assert difference <= 1e-12


def test_native_ties():
    assert pymom_native.tie == mom._TIE
    assert mom.BORDER_GAP == 1
    # cells of 0.3 x 0.4 mm, diameter 0.5 mm; gaps equal to it along x, y and both, and a level
    # 0.5 mm below the other one
    def pair(x, y, z):
        return [(x, y, x + 0.3e-3, y + 0.4e-3, z),
                (x + 0.3e-3, y, x + 0.6e-3, y + 0.4e-3, z)]
    cells = (pair(0.0, 0.0, H) + pair(1.1e-3, 0.0, H) + pair(0.0, 0.9e-3, H)
             + pair(0.9e-3, 0.8e-3, H) + pair(0.0, 0.0, H - 0.5e-3))
    mesh = mom.Mesh(tuple(cells))
    kernels = kernels_of(mesh)
    reference = mom.z_matrix(mesh, kernels, stack(), OMEGA, engine="python")
    result = _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=2)
    assert (result.near_pairs, result.far_pairs) == (reference.near_pairs, reference.far_pairs)
    difference = np.abs(result.handle.copy_full(1) - reference.matrix).max()
    assert difference <= 1e-12 * np.abs(reference.matrix).max()


def test_native_arguments():
    mesh = hairpin(0.8, 1, 1)
    kernels = kernels_of(mesh)
    data = fill_input(mesh, kernels)
    corners = np.array([[0, 0, 10, 10], [10, 0, 20, 10]], dtype=np.int64)
    level = np.zeros(2, dtype=np.int32)
    index = np.arange(2, dtype=np.int64)
    sides = np.array([[0, -1, -1, -1], [-1, 0, -1, -1]], dtype=np.int32)
    heights, distance = np.array([H]), np.array([H])

    def build(**change):
        given = dict(corners=corners, level=level, index=index, sides=sides, unknowns=1,
                     grid=1e9, heights=heights, level_distance=distance)
        return pymom_native.Mesh(**{**given, **change})

    assert build().unknowns == 1
    for change in ({"corners": corners.astype(float)}, {"level": level.astype(np.int64)},
                   {"corners": np.asfortranarray(corners)}, {"heights": [H]},
                   {"sides": sides.astype(np.int64)}):
        with pytest.raises(TypeError):
            build(**change)
    for change in ({"corners": corners[:, :3].copy()}, {"level": level[:1].copy()},
                   {"level": level + 1}, {"sides": sides + 5}, {"grid": 0.0},
                   {"corners": corners[:, ::-1].copy()}, {"level_distance": np.zeros(2)}):
        with pytest.raises(ValueError):
            build(**change)

    handle = _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=1).handle
    unknowns = handle.unknowns
    good = np.zeros((unknowns, 2), dtype=complex, order="F")
    for bad, error in ((np.zeros((unknowns, 2), dtype=complex), TypeError),
                       (good.astype(np.complex64), TypeError),
                       (np.zeros(unknowns + 1, dtype=complex), ValueError),
                       (np.zeros((unknowns, 1, 1), dtype=complex, order="F"), ValueError)):
        with pytest.raises(error):
            handle.multiply(bad, 1)
    with pytest.raises(ValueError):
        handle.multiply(good, 0)
    one = np.zeros(1, dtype=np.int64)
    value = np.zeros(1, dtype=complex)
    with pytest.raises(TypeError):
        handle.add_list(one.astype(np.int32), one, value)
    with pytest.raises(ValueError):
        handle.add_list(one, np.zeros(2, dtype=np.int64), value)
    with pytest.raises(ValueError):
        handle.add_list(one + unknowns, one, value)
    with pytest.raises(ValueError):
        handle.entry(unknowns, 0)
    with pytest.raises(ValueError):
        handle.copy_full(0)

    # fill: rules that do not start on 64 bytes, rules of another number of sides, no table
    rules, start = rules_of(data, mesh, mom.FAR_TOL)
    point, weight = _native._gauss(pymom_native)

    def fill(**change):
        given = dict(mesh=data.mesh, tables=data.tables, rules=rules, start=start, point=point,
                     weight=weight, border=border(), law=LAW,
                     wave_number=_native._wave_number(data.wavelength), far_tol=mom.FAR_TOL,
                     factors=(1.0, 1.0), threads=1)
        return pymom_native.fill(**{**given, **change})

    assert fill()[0] is not None
    shifted = np.empty(rules.size + 1)
    shifted[1:] = rules
    for change, error in (({"rules": shifted[1:]}, ValueError),
                          ({"rules": rules.astype(np.float32)}, TypeError),
                          ({"start": start[:, :-1].copy()}, ValueError),
                          ({"tables": []}, ValueError), ({"threads": 0}, ValueError),
                          ({"point": point[:-1].copy()}, ValueError),
                          ({"border": border()[:-1]}, ValueError)):
        with pytest.raises(error):
            fill(**change)


def test_native_address():
    """The arrays of a table may start at any address."""
    mesh = hairpin(0.8, 1, 1)
    data = fill_input(mesh, kernels_of(mesh))

    def shifted(array):
        if not isinstance(array, np.ndarray):
            return array
        raw = np.empty(array.nbytes + 1, dtype=np.uint8)
        out = raw[1:].view(array.dtype).reshape(array.shape)
        out[...] = array
        return out

    rules, start = rules_of(data, mesh, mom.FAR_TOL)
    point, weight = _native._gauss(pymom_native)
    values = []
    for of_tables, of_point in ((data.tables, point),
                                ([tuple(shifted(a) for a in entry) for entry in data.tables],
                                 shifted(point))):
        handle, _ = pymom_native.fill(data.mesh, of_tables, rules, start, of_point, weight,
                                      border(), LAW, _native._wave_number(data.wavelength),
                                      mom.FAR_TOL, (1.0, 1.0), 2)
        values.append(handle.copy_full(1))
    # two fills differ by the order of the sums of the threads only
    assert np.abs(values[0] - values[1]).max() <= 1e-13 * np.abs(values[0]).max()


def test_native_two_fills():
    """Two fills at once from two Python threads are independent."""
    meshes = (hairpin(0.8, 1, 1), hairpin(1.6, 1, 2))
    alone = [_native.native_matrix(m, kernels_of(m), stack(), OMEGA, threads=1).handle.copy_full(1)
             for m in meshes]
    found = [None, None]

    def run(n):
        found[n] = _native.native_matrix(meshes[n], kernels_of(meshes[n]), stack(), OMEGA,
                                         threads=3).handle.copy_full(1)

    threads = [threading.Thread(target=run, args=(n,)) for n in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for one, other in zip(alone, found):
        assert np.abs(one - other).max() <= 1e-13 * np.abs(one).max()
