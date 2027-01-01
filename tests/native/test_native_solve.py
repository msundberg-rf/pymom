"""WP-10b: the compressed solve in C++ (`pymom._native.native_solve`, the module pymom_native) against
`pymom.mom.solve` on the same matrix, and its parts against NumPy (WP-10b Sec. 6; D165, D166).

The meshes: "hairpin(h, k)" as in WP-10a; "cross4": two crossing lines of 1.6 mm with a port at each
of the four ends; "patches": two patches of 32.4 mm x 20 mm, 2 mm apart, each with a port, near their
resonance at 2.25 GHz. All on 0.762 mm of eps_r 3.66 (1 - 0.0037j) on pec. Every comparison is one
line "R10LOG {json}" (run with -s).

The oracle of the ports is `mom.solve` on a copy of the matrix of the C++ (the two matrices differ by
rounding, and at low frequency the solution is sensitive to that).
"""

import functools
import gc
import json
import math
import mmap
import subprocess
import sys
import threading
import time
import weakref

import lapack_cases
import numpy as np
import pymom_native
import pytest
import threadpoolctl

from pymom import _native, mom, ports, tl
from pymom.circuit import LineEnd, mesh_circuit

H = 0.762e-3
OMEGA = 2.0 * math.pi * 2.45e9
ROOT = __file__.rsplit("/tests/", 1)[0]

# (x, y, width, height) in mm
HAIRPIN = ((4, 4, 5.6, 1.6), (4, 5.6, 1.6, 16.4), (8, 5.6, 1.6, 16.4), (10.6, 20.4, 5.6, 1.6),
           (10.6, 4, 1.6, 16.4), (14.6, 4, 1.6, 16.4), (17.2, 4, 5.6, 1.6), (17.2, 5.6, 1.6, 16.4),
           (21.2, 5.6, 1.6, 16.4), (0, 6.2, 4, 1.6), (22.8, 6.2, 4, 1.6))


def log(test, **numbers):
    print("R10LOG " + json.dumps({"test": test, **numbers}, default=str))


@functools.lru_cache(maxsize=None)
def stack():
    eps = 3.66 * (1 - 0.0037j)
    return tl.Stack([tl.Layer(eps, eps, 1, 1), tl.Layer(1, 1, 1, 1)], [H], bottom="pec",
                    top="halfspace", z_bottom=0.0)


def box(x, y, width, height):
    x0, y0 = x * 1e-3, y * 1e-3
    x1, y1 = (x + width) * 1e-3, (y + height) * 1e-3
    return ([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], H)


def line_end(x, y):
    return LineEnd(x * 1e-3, y * 1e-3, H, 0.0, width=1.6e-3)


@functools.lru_cache(maxsize=None)
def circuit(name):
    """The mesh and the ports of a circuit."""
    if name in ("hairpin1", "hairpin2"):
        return mesh_circuit([box(*r) for r in HAIRPIN], [line_end(0.0, 7), line_end(26.8, 7)],
                            stack(), 3.8e9, 0.8e-3, int(name[-1]))
    if name == "cross4":
        metal = [box(4, 8.2, 5.2, 1.6), box(10.8, 8.2, 5.2, 1.6), box(9.2, 8.2, 1.6, 1.6),
                 box(9.2, 3, 1.6, 5.2), box(9.2, 9.8, 1.6, 5.2)]
        ends = [line_end(4, 9), line_end(16, 9), line_end(10, 3), line_end(10, 15)]
        return mesh_circuit(metal, ends, stack(), 3.8e9, 0.8e-3, 2)
    if name == "line":  # 20 mm, many cells for its size
        return mesh_circuit([box(0, 0, 20, 1.6)], [line_end(0, 0.8), line_end(20, 0.8)], stack(),
                            3.8e9, 0.3e-3, 3)
    assert name == "patches"
    metal = [box(8, 0, 32.4, 20), box(8, 22, 32.4, 20), box(4, 9.2, 4, 1.6),
             box(4, 31.2, 4, 1.6)]
    return mesh_circuit(metal, [line_end(4, 10), line_end(4, 32)], stack(), 3.8e9, 2e-3, 1)


@functools.lru_cache(maxsize=None)
def kernels_of(mesh, omega=OMEGA):
    return mom.mesh_kernels(mesh, stack(), omega, tau_tab=1e-5) if mesh.rooftops else {}


def fill(mesh, omega=OMEGA):
    return _native.native_matrix(mesh, kernels_of(mesh, omega), stack(), omega, threads=4).handle


@functools.lru_cache(maxsize=None)
def setup(name, frequency):
    """(mesh, omega, handle, B, Z_dir) of a circuit with ports. The handle is not changed by any
    test."""
    built = circuit(name)
    mesh, omega = built.mesh, 2.0 * math.pi * frequency
    kernels = kernels_of(mesh, omega)
    tables = ports.port_kernels(mesh, built.ports, kernels, stack(), omega)
    handle = fill(mesh, omega)
    matrix = mom.MatrixResult(matrix=handle.copy_full(4), near_pairs=0, far_pairs=0,
                              max_cell_d=0.0, reported=(), settings={})
    excitation = ports._port_excitation(mesh, built.ports, matrix, kernels, tables, stack(), omega)
    return mesh, omega, handle, excitation.b, excitation.z_dir


@functools.lru_cache(maxsize=None)
def reference(name, frequency):
    """(alpha, Z) of `mom.solve` on the matrix of the C++."""
    _, _, handle, b, z_dir = setup(name, frequency)
    alpha = mom.solve(handle.copy_full(4), b).alpha
    return alpha, z_dir - b.T @ alpha


def largest(value):
    return float(np.abs(value).max(initial=0.0))


def strip(cells):
    """`cells` cells of 1 mm in a row: N = cells - 1, T the unit matrix."""
    return mom.Mesh(tuple((n * 1e-3, 0.0, (n + 1) * 1e-3, 1e-3, H) for n in range(cells)))


def holes():
    """A grid of 12 x 9 cells of 1 mm with two holes."""
    missing = {(2, 2), (3, 2), (7, 5), (8, 5), (8, 6)}
    return mom.Mesh(tuple((i * 1e-3, j * 1e-3, (i + 1) * 1e-3, (j + 1) * 1e-3, H)
                          for j in range(9) for i in range(12) if (i, j) not in missing))


def grid(nx, ny):
    return mom.Mesh(tuple((i * 1e-3, j * 1e-3, (i + 1) * 1e-3, (j + 1) * 1e-3, H)
                          for j in range(ny) for i in range(nx)))


def handle_of(mesh, wanted):
    """A handle whose matrix is the complex symmetric `wanted`: a filled matrix, then the
    difference added, twice."""
    handle = _native.native_matrix(mesh, kernels_of(mesh), stack(), OMEGA, threads=4).handle
    i, j = (np.ascontiguousarray(a, dtype=np.int64) for a in np.triu_indices(len(mesh.rooftops)))
    for _ in range(2):
        present = handle.copy_full(4)
        handle.add_list(i, j, np.ascontiguousarray((wanted - present)[i, j]))
    assert np.array_equal(handle.copy_full(1), wanted)
    return handle


def symmetric(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return (a + a.T) / 2


def random(shape, seed):
    rng = np.random.default_rng(seed)
    return np.asfortranarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def loops_of(handle, mesh, block):
    loops = mom._loop_unknowns(mesh)
    return pymom_native.Loops(handle, loops.start, loops.row, loops.sign, loops.place, block)


def ordered(place, block):
    """The order of the columns of the solve (memory-layout.md M9), from the places."""
    def cut(index):
        if len(index) <= block:
            return index
        span = place[index].max(axis=0) - place[index].min(axis=0)
        axis = 1 if span[1] > span[0] else 0
        index = sorted(index, key=lambda i: (place[i, axis], i))
        first = block * (math.ceil(len(index) / block) // 2)
        return cut(index[:first]) + cut(index[first:])

    return np.array(cut(list(range(len(place)))), dtype=int)


def dense_t(loops):
    total = len(loops.start) - 1
    t = np.zeros((total, total))
    for j in range(total):
        entries = slice(loops.start[j], loops.start[j + 1])
        t[loops.row[entries], j] = loops.sign[entries]
    return t


# ----------------------------------------------------------------------------- the matrix M


@pytest.mark.parametrize("shape, blocks", [("hairpin", (96, 288)), ("holes", (16, 96))])
def test_AR_062a_scaled(shape, blocks):
    mesh = circuit("hairpin1").mesh if shape == "hairpin" else holes()
    n = len(mesh.rooftops)
    wanted = symmetric(n, 3)
    handle = handle_of(mesh, wanted)
    loops = mom._loop_unknowns(mesh)
    assert loops.loops > 0
    for block in blocks:
        order = ordered(loops.place, block)
        t = dense_t(loops)[:, order]
        inner = t.T @ wanted @ t
        s = 1.0 / np.sqrt(np.diag(inner))
        m = s[:, None] * inner * s[None, :]
        inside = loops_of(handle, mesh, block)
        worst = 0.0
        for i in range((n + block - 1) // block):
            for j in range(i + 1):
                found = pymom_native.test_block(handle, inside, i, j)
                part = m[i * block:(i + 1) * block, j * block:(j + 1) * block]
                assert found.shape == part.shape
                worst = max(worst, largest(found - part) / largest(m))
        x = random((n, 3), 4)
        for threads in (1, 5):
            found = pymom_native.test_times(handle, inside, x, threads)
            worst = max(worst, largest(found - m @ x) / largest(m @ x))
        b = random((n, 2), 5)
        found = pymom_native.test_to_solve(handle, inside, b)
        right = s[:, None] * (t.T @ b)
        worst = max(worst, largest(found - right) / largest(right))
        found = pymom_native.test_from_solve(handle, inside, b)
        right = t @ (s[:, None] * b)
        worst = max(worst, largest(found - right) / largest(right))
        log("scaled", shape=shape, block=block, N=n, difference=worst)
        assert worst <= 1e-13


# ----------------------------------------------------------------------------- the factors


def factorised(name, frequency, block, tol, threads=4):
    """(mesh, handle, loops, factors, report)."""
    mesh, _, handle, _, _ = setup(name, frequency)
    inside = loops_of(handle, mesh, block)
    factors, report = pymom_native.factorise(handle, inside, (tol, 8, 0, threads))
    assert factors is not None, report
    return mesh, handle, inside, factors, report


def factor_blocks(factors, n, block):
    """(rows of test_row, {(I, J): U V^T}), in double."""
    rows = [pymom_native.test_row(factors, i) for i in range((n + block - 1) // block)]
    lower = {}
    for i, row in enumerate(rows):
        p = min(block, n - i * block)
        for j in range(i):
            a, b = row["start"][j], row["start"][j + 1]
            u = row["u"][:p, a:b].astype(complex)
            if row["full"][j]:
                assert b - a == block
                lower[i, j] = u
            else:
                lower[i, j] = u @ row["v"][:, a:b].astype(complex).T
    return rows, lower


@pytest.mark.parametrize("frequency", [2.45e9, 0.1e9])
@pytest.mark.parametrize("block", [96, 288])
def test_native_factor_blocks(frequency, block):
    mesh, handle, inside, factors, report = factorised("hairpin2", frequency, block, 1e-3)
    n = len(mesh.rooftops)
    assert n == 1381
    rows, lower = factor_blocks(factors, n, block)
    d = [np.linalg.inv(row["inverse"]) for row in rows]
    assert report["blocks"] == len(rows) * (len(rows) - 1) // 2
    worst, worst_d = 0.0, 0.0
    ranks = []
    for i, row in enumerate(rows):
        for j in range(i + 1):
            m = pymom_native.test_block(handle, inside, i, j)
            size = largest(m)
            for k in range(j):
                part = lower[i, k] @ d[k] @ lower[j, k].T
                size = max(size, largest(part))
                m = m - part
            if i == j:
                worst_d = max(worst_d, largest(d[i] - m) / size)
                continue
            exact = m @ rows[j]["inverse"]
            worst = max(worst, np.linalg.norm(lower[i, j] - exact) / math.sqrt(min(m.shape)))
            if j > 0:
                ranks.append(row["start"][j + 1] - row["start"][j])
    log("factor_blocks", block=block, frequency=frequency, error=worst, diagonal=worst_d,
        report=report)
    assert worst <= 1.5e-3
    assert worst_d <= 1e-5
    if block == 288:  # a rank above the first 56 vectors: the later ones are made and used
        assert any(48 <= rank <= 136 for rank in ranks), ranks


@pytest.mark.parametrize("frequency", [2.45e9, 0.1e9])
def test_native_factor_blocks_storage(frequency):
    *_, factors, report = factorised("hairpin2", frequency, 96, 3e-6)
    log("factor_storage", frequency=frequency, numbers=report["numbers"], bytes=factors.bytes)
    assert report["numbers"] <= 3e5
    assert factors.bytes >= 8 * report["numbers"]


@pytest.mark.parametrize("frequency", [2.45e9, 0.1e9])
@pytest.mark.parametrize("block", [96, 288])
def test_native_solve_inside(frequency, block):
    mesh, handle, inside, factors, _ = factorised("hairpin2", frequency, block, 3e-6)
    n = len(mesh.rooftops)
    b = random((n, 3), 7)
    b[:, 1] = 0.0
    x = pymom_native.test_solve_inside(factors, b)
    assert largest(x[:, 1]) == 0.0
    r = b - pymom_native.test_times(handle, inside, x, 4)
    residual = [float(np.linalg.norm(r[:, k]) / np.linalg.norm(b[:, k])) for k in (0, 2)]
    log("solve_inside", block=block, frequency=frequency, residual=residual)
    assert max(residual) <= 5e-2


# ----------------------------------------------------------------------------- the solve


def solve(name, frequency, **settings):
    mesh, omega, handle, b, z_dir = setup(name, frequency)
    return _native.native_solve(handle, mesh, b, z_dir, omega=omega, threads=4, **settings)


@pytest.mark.parametrize("name, frequency, most", [
    ("hairpin2", 0.1e6, 3), ("hairpin2", 0.1e9, 3), ("hairpin2", 2.45e9, 3),
    ("cross4", 2.45e9, 3), ("patches", 2.25e9, 5)])
def test_AD_125_native_solve(name, frequency, most):
    alpha, z = reference(name, frequency)
    result = solve(name, frequency)
    z_error = largest(result.z - z) / largest(z)
    x_error = largest(result.alpha - alpha) / largest(alpha)
    log("solve", name=name, frequency=frequency, N=len(result.alpha), z_error=z_error,
        x_error=x_error, corrections=result.corrections, residual=result.residual,
        change=result.change)
    assert result.fallback is None, result.fallback
    assert result.notes == () and result.settings == {} and result.condition is None
    assert result.loops > 0 and result.loop_entries >= len(result.alpha)
    assert result.alpha.shape == alpha.shape
    assert z_error <= 1e-10
    assert result.residual <= 1e-6
    assert 1 <= result.corrections <= most
    assert len(result.change) == result.corrections
    assert result.change[-1] <= (1e-12 if frequency < 1e6 else 1e-8)


def tight_reference(name, frequency):
    """Z with a tolerance of 1e-7 and five corrections (the oracle for the goal 1e-12)."""
    mesh, _, handle, b, z_dir = setup(name, frequency)
    with _native._BLAS:
        inside = loops_of(handle, mesh, 96)
        factors, _ = pymom_native.factorise(handle, inside, (1e-7, 8, 0, 4))
        _, z, _ = pymom_native.refine(handle, factors, (0.0, 0.0, 5, 4),
                                      np.asfortranarray(b), z_dir)
    return z_dir - z


@pytest.mark.parametrize("tol", [1e-3, 1e-2])
@pytest.mark.parametrize("block", [96, 288])
def test_native_stop(tol, block):
    _, lapack = reference("hairpin2", 2.45e9)
    tight = tight_reference("hairpin2", 2.45e9)
    assert largest(tight - lapack) <= 1e-10 * largest(lapack)
    for goal, limit, right in ((1e-8, 5e-8, lapack), (1e-12, 2e-11, tight)):
        result = solve("hairpin2", 2.45e9, compress_tol=tol, block=block, goal_z=goal)
        error = largest(result.z - right) / largest(right)
        log("stop", tol=tol, block=block, goal=goal, corrections=result.corrections,
            fallback=result.fallback, error=error)
        if result.fallback is None:  # reached
            assert error <= limit
            assert result.change[-1] <= goal
        if (tol, block, goal) == (1e-3, 96, 1e-8):  # q orthogonal to the earlier ones
            assert result.fallback is None and result.corrections <= 8


def test_native_stop_change():
    """The change is measured against the impedance of the ports, Z_dir - z."""
    mesh, _, handle, b, z_dir = setup("hairpin2", 2.45e9)
    with _native._BLAS:
        inside = loops_of(handle, mesh, 96)
        factors, _ = pymom_native.factorise(handle, inside, (1e-3, 8, 0, 4))
        rhs = np.asfortranarray(b)
        _, z_1, one = pymom_native.refine(handle, factors, (0.0, 0.0, 1, 4), rhs, z_dir)
        _, z_2, two = pymom_native.refine(handle, factors, (0.0, 0.0, 2, 4), rhs, z_dir)
    assert one["corrections"] == 1 and two["corrections"] == 2 and not two["reached"]
    assert two["change"][0] == pytest.approx(one["change"][0], rel=1e-6)
    change = largest(z_2 - z_1) / largest(z_dir - z_2)
    against_z = largest(z_2 - z_1) / largest(z_2)
    assert two["change"][1] == pytest.approx(change, rel=1e-2)
    assert two["change"][1] != pytest.approx(against_z, rel=0.5)
    assert np.array_equal(z_2, z_2.T)


def test_native_stop_low_frequency():
    """The z returned is the one of the stop rule. Formed again from X and C X it is wrong by far
    more than the goal at low frequency (10 kHz, tolerance 1e-3)."""
    _, lapack = reference("line", 1e4)
    tight = solve("line", 1e4, compress_tol=1e-6)
    assert tight.fallback is None and largest(tight.z - lapack) <= 1e-11 * largest(lapack)
    reached = 0
    for seed in range(3):
        result = solve("line", 1e4, compress_tol=1e-3, block=288, seed=seed)
        error = largest(result.z - tight.z) / largest(tight.z)
        log("stop_low", seed=seed, corrections=result.corrections, error=error,
            fallback=result.fallback)
        if result.fallback is None:
            reached += 1
            assert error <= 5e-10  # measured up to 1.1e-10
    assert reached


def test_native_stop_below_1_mhz():
    low, high = (solve("hairpin1", f, compress_tol=1e-4) for f in (0.5e6, 1.1e6))
    assert low.fallback is None and low.change[-1] <= 1e-12
    assert high.fallback is None and 1e-12 < high.change[-1] <= 1e-8


def test_native_stop_stall():
    """Two corrections one after the other that do not halve the change end the solve, one does
    not (measured: 7 corrections)."""
    result = solve("hairpin2", 2.45e9, compress_tol=0.5, block=96, most=12)
    log("stall", corrections=result.corrections, change=result.change)
    assert result.fallback is not None and 3 <= result.corrections <= 9


def test_native_stall_accepted(monkeypatch):
    """Below 1 MHz a solve whose change of Z no longer halves counts as reached if the last change
    is at most 1e-10 (D166, Q482), and says so in `notes`; at 1 MHz and above, with a larger change,
    without ports, and after 12 corrections without a stall the fallback runs. The report of the C++
    is mocked, X and z are its own."""
    refine = pymom_native.refine
    # the end after 12 corrections: every one halves the change, or all but the last
    halving = [5e-11 / 0.4**(11 - n) for n in range(12)]
    last_not = [5e-11 / 0.9 / 0.4**(10 - n) for n in range(11)] + [5e-11]

    def solved(frequency, change, ports=True, **settings):
        def mocked(*arguments):
            x, z, report = refine(*arguments)
            return x, z, {**report, "reached": False, "corrections": len(change),
                          "change": list(change)}

        mesh, omega, handle, b, z_dir = setup("hairpin1", frequency)
        monkeypatch.setattr(pymom_native, "refine", mocked)
        result = _native.native_solve(handle, mesh, b, z_dir if ports else None, omega=omega,
                                      threads=4, **settings)
        monkeypatch.setattr(pymom_native, "refine", refine)
        assert result.change == tuple(change) and result.corrections == len(change)
        return result

    def stall(last):
        return [1e-3, 1e-7, 1.6 * last, 1.3 * last, last]

    quiet = solve("hairpin1", 0.5e6).notes
    accepted = solved(0.5e6, stall(5e-11), condition=True)
    assert accepted.fallback is None and accepted.condition > 1.0
    assert accepted.notes[:-1] == quiet and "last 5.00e-11" in accepted.notes[-1]
    _, z = reference("hairpin1", 0.5e6)  # by LAPACK
    assert largest(accepted.z - z) <= 1e-9 * largest(z)
    for frequency, change, ports in ((0.5e6, stall(5e-10), True), (1.1e6, stall(5e-11), True),
                                     (1.1e6, stall(5e-10), True), (0.5e6, halving, True),
                                     (0.5e6, last_not, True), (0.5e6, [1.0, 5e-11], True),
                                     (0.5e6, stall(5e-11), False)):
        refused = solved(frequency, change, ports)
        assert "goal was not met" in refused.fallback and refused.notes == quiet
        assert f"last {change[-1]:.2e}" in refused.fallback
    exact = solved(0.5e6, stall(1e-10))
    assert exact.fallback is None and "last 1.00e-10" in exact.notes[-1]


@pytest.mark.parametrize("frequency", [0.1e6, 2.45e9])
def test_native_no_ports(frequency):
    mesh, omega, handle, _, _ = setup("hairpin2", frequency)
    b = random((len(mesh.rooftops), 2), 11)
    result = _native.native_solve(handle, mesh, b, omega=omega, threads=4)
    log("no_ports", frequency=frequency, corrections=result.corrections, change=result.change,
        residual=result.residual)
    assert result.fallback is None and result.z is None
    assert result.change == () or result.change[-1] <= 1e-10
    if frequency > 1e9:
        assert result.residual <= 1e-8
    assert result.corrections <= 12


# The goal bounds the change of Z. With T the unit matrix (the strip) X of a random matrix is within
# 1e-8 at the default goal; with loop unknowns M is worse conditioned (5e4) and X, which is of
# first order where Z is of second, needs the tight goal.
@pytest.mark.parametrize("shape, settings", [("strip", {}), ("hairpin1", {"high_accuracy": True})])
@pytest.mark.parametrize("kind", ["random", "diagonal", "near_identity"])
def test_native_matrices(kind, shape, settings):
    mesh = strip(301) if shape == "strip" else circuit(shape).mesh
    n = len(mesh.rooftops)
    rng = np.random.default_rng(12)
    if kind == "random":
        wanted = symmetric(n, 13)
    elif kind == "diagonal":
        wanted = np.diag(rng.standard_normal(n) + 3.0 + 1j * rng.standard_normal(n))
    else:
        wanted = np.eye(n) + 1e-3 * symmetric(n, 14)
    handle = handle_of(mesh, wanted)
    b = random((n, 2), 15)
    result = _native.native_solve(handle, mesh, b, np.zeros((2, 2)), omega=OMEGA, threads=4,
                                  block=96, **settings)
    x = np.linalg.solve(wanted, b)
    z = -(b.T @ x)
    x_error, z_error = largest(result.alpha - x) / largest(x), largest(result.z - z) / largest(z)
    log("matrices", kind=kind, shape=shape, x_error=x_error, z_error=z_error,
        fallback=result.fallback, corrections=result.corrections, factors=result.factors)
    assert result.fallback is None
    assert x_error <= 1e-7 and z_error <= 1e-10
    if kind == "random":  # the rank limit: every block is full
        assert result.factors["full_blocks"] == result.factors["blocks"] > 0


def two_pieces():
    """Two plates of 6 x 5 and 4 x 7 cells of 1 mm that do not touch."""
    return mom.Mesh(tuple((i * 1e-3, j * 1e-3, (i + 1) * 1e-3, (j + 1) * 1e-3, H)
                          for i0, nx, ny in ((0, 6, 5), (9, 4, 7))
                          for j in range(ny) for i in range(i0, i0 + nx)))


@pytest.mark.parametrize("shape", [holes, two_pieces], ids=["holes", "two_pieces"])
def test_native_small_shapes(shape):
    mesh = shape()
    handle = fill(mesh)
    n = handle.unknowns
    b = random((n, 2), 21)
    x = np.linalg.solve(handle.copy_full(1), b)
    for block in (16, 288):
        result = _native.native_solve(handle, mesh, b, omega=OMEGA, threads=4, block=block)
        error = largest(result.alpha - x) / largest(x)
        log("small_shapes", N=n, block=block, loops=result.loops, error=error,
            corrections=result.corrections, fallback=result.fallback)
        assert result.fallback is None and result.loops > 0 and error <= 1e-10


@pytest.mark.parametrize("n", [1, 28, 287, 288, 289, 300])
def test_native_small(n):
    mesh = strip(n + 1)
    handle = fill(mesh)
    assert handle.unknowns == n
    c = handle.copy_full(1)
    one, other = random(n, 16), random(n, 17)
    b = np.asfortranarray(np.stack([one, 0 * one, one, 2 * one - other, other], axis=1))
    result = _native.native_solve(handle, mesh, b, omega=OMEGA, threads=4)
    x = np.linalg.solve(c, b)
    error = largest(result.alpha - x) / largest(x)
    log("small", N=n, error=error, corrections=result.corrections, fallback=result.fallback)
    assert result.fallback is None and error <= 1e-10
    assert largest(result.alpha[:, 1]) == 0.0
    assert result.loops == 0
    if n > 288:  # the short last block is full at once: min(p, q), not q
        assert result.factors["full_blocks"] == 1 and result.factors["enlarged"] == 0
    single = _native.native_solve(handle, mesh, one, omega=OMEGA, threads=2)
    assert single.alpha.shape == (n,) and largest(single.alpha - x[:, 0]) <= 1e-10 * largest(x)
    none = _native.native_solve(handle, mesh, np.zeros((n, 0)), np.zeros((0, 0)), omega=OMEGA)
    assert none.alpha.shape == (n, 0) and none.z.shape == (0, 0) and none.fallback is None
    zeros = _native.native_solve(handle, mesh, np.zeros((n, 2)), np.eye(2), omega=OMEGA)
    assert largest(zeros.alpha) == 0.0 and np.array_equal(zeros.z, np.eye(2))


def test_native_small_empty():
    mesh = strip(1)
    handle = _native.native_matrix(mesh, {}, stack(), OMEGA).handle
    result = _native.native_solve(handle, mesh, np.zeros((0, 2)), np.eye(2), omega=OMEGA)
    assert result.alpha.shape == (0, 2) and np.array_equal(result.z, np.eye(2))


# ----------------------------------------------------------------------------- the fallback


@pytest.mark.parametrize("settings", [{"most": 0}, {"compress_tol": 0.5, "block": 96}],
                         ids=["most_0", "tolerance"])
def test_native_fallback(settings):
    alpha, z = reference("hairpin2", 2.45e9)
    result = solve("hairpin2", 2.45e9, condition=True, **settings)
    log("fallback", settings=settings, text=result.fallback, condition=result.condition)
    assert result.fallback is not None and "goal was not met" in result.fallback
    assert result.fallback.endswith("solved by LAPACK in double")
    assert largest(result.z - z) <= 1e-10 * largest(z)
    assert largest(result.alpha - alpha) <= 1e-9 * largest(alpha)
    assert result.residual <= 1e-10
    mesh, _, handle, _, _ = setup("hairpin2", 2.45e9)
    true = np.linalg.cond(handle.copy_full(4), 1)
    assert 0.1 <= result.condition / true <= 1.01
    assert result.settings == settings


def raises_as_solve(mesh, wanted, b):
    """`native_solve` raises the message of `mom.solve` for the matrix `wanted`."""
    handle = handle_of(mesh, wanted)
    with pytest.raises(ValueError) as expected:
        mom.solve(wanted, b)
    with pytest.raises(ValueError) as found:
        _native.native_solve(handle, mesh, b, omega=OMEGA, threads=4)
    assert str(found.value) == str(expected.value)
    assert "singular" in str(found.value)


def test_native_fallback_zero_row():
    mesh = strip(301)
    wanted = np.eye(300, dtype=complex)
    wanted[7, 7] = 0.0
    raises_as_solve(mesh, wanted, random(300, 18))


def test_native_fallback_equal_rows():
    mesh = strip(301)
    wanted = np.eye(300, dtype=complex)
    wanted[3, 4] = wanted[4, 3] = 1.0  # rows 3 and 4 are equal
    raises_as_solve(mesh, wanted, random(300, 19))


def test_native_fallback_memory(monkeypatch):
    mesh, omega, handle, b, z_dir = setup("hairpin2", 2.45e9)
    n = handle.unknowns
    monkeypatch.setattr(_native, "_available_memory", lambda: 16 * n * n - 1)
    with pytest.raises(MemoryError, match="goal was not met.*needs .* bytes"):
        _native.native_solve(handle, mesh, b, z_dir, omega=omega, threads=4, most=0)


# ----------------------------------------------------------------------------- threads, errors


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


def test_native_solve_threads():
    """The factors do not depend on the number of threads; Z to rounding."""
    n = len(circuit("hairpin2").mesh.rooftops)
    with _native._BLAS:
        first = factor_blocks(factorised("hairpin2", 2.45e9, 96, 3e-6, 1)[3], n, 96)[0]
        for threads in (2, 7, 28):
            factors = within(60, lambda: factorised("hairpin2", 2.45e9, 96, 3e-6, threads))[3]
            rows = factor_blocks(factors, n, 96)[0]
            for one, other in zip(first, rows):
                assert list(one["start"]) == list(other["start"])
                assert list(one["full"]) == list(other["full"])
                for name in ("u", "inverse"):
                    assert np.array_equal(one[name], other[name]), (threads, name)
                for j, full in enumerate(one["full"]):
                    columns = slice(one["start"][j], one["start"][j + 1])
                    if not full:  # the place of V of a full block is not used
                        assert np.array_equal(one["v"][:, columns], other["v"][:, columns])
    mesh, omega, handle, b, z_dir = setup("hairpin2", 2.45e9)
    base = _native.native_solve(handle, mesh, b, z_dir, omega=omega, threads=1, block=96)
    again = _native.native_solve(handle, mesh, b, z_dir, omega=omega, threads=1, block=96)
    assert np.array_equal(base.alpha, again.alpha) and np.array_equal(base.z, again.z)
    for threads in (2, 7, 28):
        result = within(60, lambda: _native.native_solve(handle, mesh, b, z_dir, omega=omega,
                                                          threads=threads, block=96))
        difference = largest(result.z - base.z) / largest(base.z)
        log("solve_threads", threads=threads, difference=difference)
        assert difference <= 1e-12
        norm = np.abs(handle.copy_full(4)).sum(axis=0).max()
        assert pymom_native.one_norm(handle, threads) == pytest.approx(norm, rel=1e-13)


def test_native_hang():
    """A failure in one task (LAPACK's, the first, the second, a middle and the last call) ends
    all threads with MemoryError."""
    mesh, _, handle, _, _ = setup("hairpin1", 2.45e9)
    inside = loops_of(handle, mesh, 96)

    def call(threads):
        return pymom_native.factorise(handle, inside, (3e-6, 8, 0, threads))

    try:
        pymom_native.test_fail(-1)
        call(1)
        total = pymom_native.test_calls()
        assert total > 8
        for at in (0, 1, total // 2, total - 1):
            for threads in (1, 8, 28):
                for _ in range(20):
                    pymom_native.test_fail(at)
                    with pytest.raises(MemoryError):
                        within(60, lambda: call(threads))
    finally:
        pymom_native.test_fail(None)
    factors, report = call(8)
    assert factors is not None


def blas_numbers():
    return [(one["filepath"], one["num_threads"])
            for one in threadpoolctl.threadpool_info() if one["user_api"] == "blas"]


def test_native_blas_threads(monkeypatch):
    mesh, omega, handle, b, z_dir = setup("hairpin1", 2.45e9)

    def call(**settings):
        return _native.native_solve(handle, mesh, b, z_dir, omega=omega, threads=2, **settings)

    with threadpoolctl.threadpool_limits(3, user_api="blas"):
        before = blas_numbers()
        assert before and all(number == 3 for _, number in before)
        with _native._BLAS as notes:
            assert notes == ()
            assert all(number == 1 for _, number in blas_numbers())
            with _native._BLAS:
                pass
            assert all(number == 1 for _, number in blas_numbers())
        assert blas_numbers() == before
        assert call().notes == ()
        assert blas_numbers() == before
        try:
            pymom_native.test_fail(0)
            with pytest.raises(MemoryError):
                call()
        finally:
            pymom_native.test_fail(None)
        assert blas_numbers() == before

        # two calls that overlap: both inside before either leaves
        meet = threading.Barrier(2, timeout=30)
        seen = []
        original = _native._condition

        def condition(*arguments):
            meet.wait()
            seen.extend(number for _, number in blas_numbers())
            return original(*arguments)

        monkeypatch.setattr(_native, "_condition", condition)
        results = []
        threads = [threading.Thread(target=lambda: results.append(call(condition=True)))
                   for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert len(results) == 2 and set(seen) == {1}
        assert blas_numbers() == before


def test_native_blas_threads_left(monkeypatch):
    """A library that keeps more than one thread is named in the result."""
    class Controller:
        def limit(self, limits):
            return type("Limiter", (), {"restore_original_limits": lambda self: None})()

        def info(self):
            return [{"prefix": "libother", "num_threads": 4}]

    blas = _native._BlasThreads()
    blas.controller = Controller()
    monkeypatch.setattr(_native, "_BLAS", blas)
    mesh, omega, handle, b, z_dir = setup("hairpin1", 2.45e9)
    with threadpoolctl.threadpool_limits(1, user_api="blas"):
        result = _native.native_solve(handle, mesh, b, z_dir, omega=omega, threads=2)
    assert result.notes == ("libother has 4 threads",)
    assert blas.users == 0
    monkeypatch.setattr(Controller, "info", lambda self: [])
    with blas as notes:
        assert notes == ("no BLAS library found: its threads are not switched off",)
    assert blas.users == 0


# ----------------------------------------------------------------------------- LAPACK's matrices


@pytest.mark.parametrize("unit", [True, False], ids=["unit", "loops"])
@pytest.mark.parametrize("kind", list(lapack_cases.KINDS))
def test_native_lapack(kind, unit):
    mesh = strip(301) if unit else grid(14, 13)
    n = len(mesh.rooftops)
    assert (mom._loop_unknowns(mesh).loops == 0) == unit
    a = lapack_cases.matrix(kind, n, seed=kind)
    exact = random((n, 2), 20)
    b = np.asfortranarray(a @ exact)
    handle = handle_of(mesh, a)
    try:
        result = _native.native_solve(handle, mesh, b, omega=OMEGA, threads=4, block=96)
    except ValueError as error:
        assert kind in lapack_cases.SINGULAR and "singular" in str(error), error
        log("lapack", kind=kind, unit=unit, message=str(error))
        return
    error = lapack_cases.error(a, result.alpha, b)
    log("lapack", kind=kind, unit=unit, error=error, fallback=result.fallback,
        corrections=result.corrections)
    if kind in (7, 8):
        assert result.fallback is not None
    if result.fallback is not None and kind not in lapack_cases.SINGULAR:
        assert error <= 30
    else:
        assert error <= 1e7


# ----------------------------------------------------------------------------- the rest


@pytest.mark.parametrize("name, frequency", [("hairpin1", 2.45e9), ("hairpin2", 0.1e9)])
def test_native_condition(name, frequency):
    mesh, _, handle, _, _ = setup(name, frequency)
    result = solve(name, frequency, condition=True)
    true = np.linalg.cond(handle.copy_full(4), 1)
    log("condition", name=name, estimate=result.condition, true=true)
    np.random.seed(20261228)  # the random numbers of the caller stay as they are
    state = np.random.get_state()[1].copy()
    again = solve(name, frequency, condition=True).condition
    assert again == pytest.approx(result.condition, rel=1e-3)
    assert np.array_equal(np.random.get_state()[1], state)
    assert 0.1 <= result.condition / true <= 1.01


def test_native_arguments():
    mesh, omega, handle, b, z_dir = setup("hairpin1", 2.45e9)
    for arguments, settings in (((mesh, b[:-1], z_dir), {}), ((strip(3), b, z_dir), {}),
                                ((mesh, b, np.eye(3)), {}), ((mesh, b * np.nan, z_dir), {}),
                                ((mesh, b, z_dir), {"threads": 0}),
                                ((mesh, b, z_dir), {"omega": -1.0})):
        with pytest.raises(ValueError):
            _native.native_solve(handle, *arguments, **{"omega": omega, **settings})
    other = fill(mesh)
    inside = loops_of(handle, mesh, 96)
    with pytest.raises(ValueError, match="another matrix"):
        pymom_native.factorise(other, inside, (3e-6, 8, 0, 1))
    factors, _ = pymom_native.factorise(handle, inside, (3e-6, 8, 0, 1))
    with pytest.raises(ValueError, match="another matrix"):
        pymom_native.refine(other, factors, (1e-8, 1e-10, 12, 1), np.asfortranarray(b), None)
    x = factors.solve(b)
    assert x.shape == b.shape and largest(x - reference("hairpin1", 2.45e9)[0]) <= 1e-2
    del other, inside  # the factors keep their matrix and loop unknowns alive
    other = pymom_native.factorise(*kept(mesh), (3e-6, 8, 0, 1))[0]
    first = other.solve(b)
    gc.collect()
    fill(mesh)  # takes memory that a freed matrix would have left
    assert np.array_equal(other.solve(b), first)


def of_factors(factors, b):
    """Everything that needs only the factors: the bytes, two solves, every block row."""
    rows = [pymom_native.test_row(factors, i) for i in range(-(-len(b) // 96))]
    return [factors.bytes, factors.solve(b),
            pymom_native.test_solve_inside(factors, np.asfortranarray(b)),
            *(np.asarray(row[name]) for row in rows for name in sorted(row))]


def test_native_release_matrix():
    """After `Factors.release_matrix` the matrix is gone, `solve` and what needs only the factors
    give the same numbers, what needs the matrix refuses, and a second call does no harm (WP-10c-2
    item 8)."""
    mesh, _, handle, b, z_dir = setup("hairpin1", 2.45e9)
    rhs = np.asfortranarray(b)
    own, inside = kept(mesh)
    factors = pymom_native.factorise(own, inside, (3e-6, 8, 0, 4))[0]
    before = of_factors(factors, b)
    gone = weakref.ref(own)
    del own
    gc.collect()
    assert gone() is not None  # until here the factors keep it
    for _ in range(2):
        factors.release_matrix()
        gc.collect()
        assert gone() is None
        after = of_factors(factors, b)
        assert len(after) == len(before)
        assert all(np.array_equal(one, other) for one, other in zip(after, before))
        for call in (lambda: pymom_native.refine(handle, factors, (1e-8, 1e-10, 12, 1), rhs, z_dir),
                     lambda: pymom_native.factorise(handle, inside, (3e-6, 8, 0, 1)),
                     lambda: pymom_native.test_block(handle, inside, 0, 0),
                     lambda: pymom_native.test_times(handle, inside, rhs)):
            with pytest.raises(ValueError, match="released"):
                call()

    # a matrix that somebody else holds stays, and new factors can be made with new loops
    first = pymom_native.factorise(handle, loops_of(handle, mesh, 96), (3e-6, 8, 0, 4))[0]
    first.release_matrix()
    again = pymom_native.factorise(handle, loops_of(handle, mesh, 96), (3e-6, 8, 0, 4))[0]
    assert np.array_equal(again.solve(b), first.solve(b))
    assert pymom_native.refine(handle, again, (1e-8, 1e-10, 12, 1), rhs, z_dir)[2]["reached"]


def test_native_release_matrix_bytes():
    """The resident memory falls by the matrix (N 2289, 44 MB)."""
    def resident():
        with open("/proc/self/statm", encoding="ascii") as stream:
            return int(stream.read().split()[1]) * mmap.PAGESIZE

    mesh = circuit("line").mesh
    b = random((len(mesh.rooftops), 1), 21)
    handle, inside = kept(mesh)
    size = handle.bytes
    factors = pymom_native.factorise(handle, inside, (3e-6, 8, 0, 4))[0]
    del handle
    held = resident()
    factors.release_matrix()
    freed = held - resident()
    log("release", unknowns=len(b), matrix=size, freed=freed)
    assert size >= 8 * len(b)**2 and freed >= 0.9 * size
    assert np.isfinite(factors.solve(b)).all()


def test_native_release_matrix_during_refine():
    """A release while `refine` runs in another thread waits for it: x and z are those of a call
    without a release. If the release comes first, `refine` refuses. No crash either way."""
    mesh, _, handle, b, z_dir = setup("hairpin2", 2.45e9)
    rhs = np.asfortranarray(b)
    settings = (0.0, 0.0, 12, 1)  # goal 0: it stalls after several corrections

    def made():
        return pymom_native.factorise(handle, loops_of(handle, mesh, 96), (1e-2, 8, 0, 4))[0]

    x, z, _ = pymom_native.refine(handle, made(), settings, rhs, z_dir)
    waited = refused = 0
    longest = 0.0
    for trial in range(8):
        factors, started, outcome = made(), threading.Event(), []

        def work(factors=factors, started=started, outcome=outcome):
            started.set()
            try:
                outcome.append(pymom_native.refine(handle, factors, settings, rhs, z_dir))
            except ValueError as error:
                outcome.append(str(error))

        thread = threading.Thread(target=work, daemon=True)
        if trial == 0:
            within(60, factors.release_matrix)  # the release first
        thread.start()
        started.wait()
        time.sleep(0.002 * trial)
        begin = time.monotonic()
        within(120, factors.release_matrix)
        longest = max(longest, time.monotonic() - begin)
        thread.join(120)
        assert not thread.is_alive()
        if isinstance(outcome[0], str):
            assert "released" in outcome[0]
            refused += 1
        else:
            assert np.array_equal(outcome[0][0], x) and np.array_equal(outcome[0][1], z)
            waited += 1
    log("release_during_refine", waited=waited, refused=refused, longest_seconds=longest)
    assert refused >= 1 and waited >= 1
    assert longest >= 0.005  # held off; alone the call takes microseconds


def kept(mesh):
    """A matrix and loop unknowns that nothing but the caller holds."""
    handle = fill(mesh)
    return handle, loops_of(handle, mesh, 96)


def test_native_settings():
    """The settings that differ from the defaults are recorded; below 1 MHz the goal is tight."""
    assert solve("hairpin1", 2.45e9, high_accuracy=True).settings == {"high_accuracy": True}
    assert solve("hairpin1", 2.45e9, goal_z=1e-9, seed=3).settings == {"goal_z": 1e-9, "seed": 3}
    tight = solve("hairpin2", 0.1e6, goal_z=1e-8)
    assert tight.change[-1] <= 1e-12 and tight.settings == {}


CAPSULES = """
import ctypes
import scipy.linalg.cython_blas as blas
if {change!r} == "missing":
    del blas.__pyx_capi__["cgemm"]
else:
    new = ctypes.pythonapi.PyCapsule_New
    new.restype = ctypes.py_object
    new.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    capsule = blas.__pyx_capi__["cgemm"]
    get = ctypes.pythonapi.PyCapsule_GetName
    get.restype, get.argtypes = ctypes.c_char_p, [ctypes.py_object]
    keep = ctypes.create_string_buffer(get(capsule).replace(b"int *", b"long *"))
    blas.__pyx_capi__["cgemm"] = new(1, keep, None)
import pymom_native
usable, why = pymom_native.solve_available()
assert not usable and "cgemm" in why, why
from pymom import _native, mom, tl
assert _native.solve_available() == (False, why)
H = 0.762e-3
stack = tl.Stack([tl.Layer(3.66, 3.66, 1, 1), tl.Layer(1, 1, 1, 1)], [H], bottom="pec",
                 top="halfspace", z_bottom=0.0)
mesh = mom.Mesh(((0.0, 0.0, 1e-3, 1e-3, H), (1e-3, 0.0, 2e-3, 1e-3, H)))
kernels = mom.mesh_kernels(mesh, stack, 1e10, tau_tab=1e-5)
handle = _native.native_matrix(mesh, kernels, stack, 1e10).handle    # the fill stays
assert handle.unknowns == 1
try:
    _native.native_solve(handle, mesh, [1.0], omega=1e10)
except RuntimeError as error:
    assert "cgemm" in str(error)
else:
    raise AssertionError("no RuntimeError")
"""


@pytest.mark.parametrize("change", ["missing", "integer"])
def test_native_available(change):
    assert _native.solve_available() == (True, "")
    done = subprocess.run([sys.executable, "-c", CAPSULES.format(change=change)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
