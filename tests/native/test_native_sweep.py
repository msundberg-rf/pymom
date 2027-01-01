"""WP-10c-2: the sweep of large boards in the C++ (`pymom.sweep`, frequency-sweep.md Sec. 4b), on
synthetic circuits whose S is known at every frequency and on boards small enough for a direct
solution in Python (D166, D167).

The synthetic circuits go through `sweep._large`, which knows no mesh; their factors are as inexact
as the compressed ones (single precision, an error of 1e-5). The boards go through
`frequency_sweep` with LARGE_FROM lowered; the kernel tables, by far the slowest part, are made once
per mesh and frequency in this file. Every comparison is one line "R10LOG {json}" (run with -s).

WP-08r (Sec. 4c, D180): `_125c_*`, the currents on request, of the boards and of the way of Sec. 4b;
the other tests of AD-125c are in tests/rung6/test_sweep.py.
"""

import dataclasses
import functools
import gc
import json
import math
import os
import pickle
import re
import tempfile
import time
import weakref
from typing import NamedTuple

import numpy as np
import pytest
import scipy.linalg

from pymom import _native, metal, mom, ports, refine, sweep, tl
from pymom.circuit import LineEnd, mesh_circuit

GHZ = 1.0e9
BANDS = {"n": (2.2, 3.2), "w": (1.0, 6.0)}
"""The bands of the synthetic circuits, GHz."""
TOL = 1.0e-3
FACTOR_ERROR = 1.0e-5
"""Relative error of the factors of a synthetic circuit, entry by entry: the limit of the compressed
ones (D165)."""
X_ERROR_MESH = 5.0e-3
X_ERROR_LARGE = 1.0e-3
"""AD-125c: the currents of a sweep with tol = 1e-3 against direct solves, relative to the length of
the vector: of the two boards, and of the synthetic circuits (WP-08r Sec. 6)."""
X_ERROR_ALL = 1.0e-6
"""AD-125c: the currents of "all" in the C++ against direct solves, relative (WP-08r Sec. 6; D166).
"""
REL_AFTER = 1.0e-9
"""`test_AD_125c_after_sweep_large` (WP-08r Sec. 6)."""


def log(test, **numbers):
    print("R10LOG " + json.dumps({"test": test, **numbers}, default=str))


KERNELS = {}
"""(name of the function, id of the mesh, omega, engine) -> kernel tables, for the boards of this
file, which live as long as it does."""


@pytest.fixture(autouse=True)
def tables_once(monkeypatch):
    """Kernel tables with the default options made once per board, frequency and `engine`."""
    real, real_ports = mom.mesh_kernels, ports.port_kernels

    def mesh_kernels(mesh, stack, omega, *, engine="auto", **options):
        assert not options
        key = ("mesh_kernels", id(mesh), omega, engine)
        if key not in KERNELS:
            KERNELS[key] = real(mesh, stack, omega, engine=engine)
        return KERNELS[key]

    def port_kernels(mesh, port_list, kernels, stack, omega, *, engine="auto"):
        key = ("port_kernels", id(mesh), omega, engine)
        if key not in KERNELS:
            KERNELS[key] = real_ports(mesh, port_list, kernels, stack, omega, engine=engine)
        return KERNELS[key]

    monkeypatch.setattr(mom, "mesh_kernels", mesh_kernels)
    monkeypatch.setattr(ports, "port_kernels", port_kernels)


# ===================================================================== synthetic circuits


def circuit(seed, fa, fb, family, N):
    """f -> (C, B, Z_dir), f in GHz, reference 1 Ohm, 2 ports; and the frequencies of its narrow
    and weakly coupled lines before they are coupled (WP-10c-2 Sec. 13)."""
    g = np.random.default_rng(seed)
    w = fb - fa
    f0 = np.r_[g.uniform(max(.3*fa, fa - .4*w), fb + .4*w, 30), g.uniform(1.5*fb, 12*fb, N - 30)]
    k = 2 + seed % 4
    f0[:k] = g.uniform(fa + .03*w, fb - .03*w, k)
    c = 10**g.uniform(-3.5, -1, (k, 1))
    Q = np.full(N, 10**(g.uniform(3, 5) if family != "highq" else g.uniform(6, 8)))
    Q[k:] = g.uniform(20, 300, N - k)
    if family == "pair":
        f0[1] = f0[0]*(1 + 10**g.uniform(-6, -3))
        c[1] = c[0]
    b = g.standard_normal((N, 2))*.3
    b[:k] = g.standard_normal((k, 2))*c
    T = np.eye(N) + .25*g.standard_normal((N, N))/(N/24)**.5
    A, P, R, K = T.T@T, T.T@np.diag(f0**2)@T, T.T@np.diag(f0/Q)@T, 1j*T.T@b
    d = g.uniform(-.03, .03)

    def at(f):
        u = (f - fa)/w
        C = 1j*f*A*(1 + d*u) + P/(1j*f)*(1 - d*u*u) + R*np.sqrt(f/fa)
        return C, K*f**.5*(1 + d*u), 1j*np.diag([.2, .25])*f + .001*np.eye(2)
    return at, f0[:k]


def loaded(at, f):
    """C - B (Z_dir + Z_0)^-1 B^T, singular at the resonances of S; f may be complex."""
    c, b, z_dir = at(f)
    return c - b @ np.linalg.solve(z_dir + np.eye(2), b.T)


def lines_of(at, starts):
    """The resonances (complex, GHz) of S next to every start: the two eigenvalues nearest to it,
    each then polished by Newton steps on the nonlinear problem."""
    found = []
    for start in starts:
        todo = [start]
        for turn in range(6):
            new = []
            for f in todo:
                step = 1e-4 * abs(f)
                slope = (loaded(at, f + step) - loaded(at, f - step)) / (2 * step)
                mu = scipy.linalg.eigvals(loaded(at, f), slope)
                mu = mu[np.argsort(np.abs(mu))]
                new += [f - one for one in mu[:2 if turn == 0 else 1]]
            todo = new
        found += todo
    return found


def output_of(at, starts, band):
    """51 equal steps, and beside every narrow line its centre and 0.5, 1 and 3 half widths on both
    sides (GHz)."""
    beside = [line.real + k * abs(line.imag) for line in lines_of(at, starts)
              for k in (-3, -1, -0.5, 0, 0.5, 1, 3)]
    return np.unique([*np.linspace(*band, 51), *(f for f in beside if band[0] < f < band[1])])


def direct(at, f):
    c, b, z_dir = at(f)
    return ports.s_matrix(z_dir - b.T @ np.linalg.solve(c, b), 1.0)


class Fill:
    """A fill of a synthetic circuit as `sweep._large` takes it: the products with the exact matrix,
    the solutions with factors of a matrix with FACTOR_ERROR."""

    def __init__(self, at, f, tau):
        self.x, self.tau, self.exhausted, self.why = f, tau, False, ""
        self.c, self.b, self.z_dir = at(f / GHZ)
        noise = np.random.default_rng(int(f) % 2**32).standard_normal((2, *self.c.shape))
        self.factors = scipy.linalg.lu_factor(
            (self.c * (1 + FACTOR_ERROR * (noise[0] + 1j * noise[1]))).astype(np.complex64))

    def product(self, v):
        return self.c @ v

    def solve(self, b):
        return scipy.linalg.lu_solve(self.factors, b.astype(np.complex64)).astype(complex)


def fill_of(at, tau=1.0e-13):
    def fill(f, v):
        one = Fill(at, f, tau)
        return one, one.c @ v
    return fill


def swept(seed, band, family, unknowns, tau=1.0e-13):
    """(result, the largest error of S against the direct solution) of a synthetic circuit."""
    at, starts = circuit(seed, *BANDS[band], family, unknowns)
    freqs = output_of(at, starts, BANDS[band])
    result = sweep._large(fill_of(at, tau), unknowns, tuple(float(f) * GHZ for f in freqs), TOL,
                          1.0)
    error = None
    if result.s is not None:
        error = max(float(np.abs(s - direct(at, f)).max()) for f, s in zip(freqs, result.s))
    log("synthetic", circuit=(band, family, seed), N=unknowns, error=error,
        stopped=result.stopped, fills=len(result.fills), passes=result.passes, basis=result.basis,
        error_sweep=result.error_sweep, error_tables=result.error_tables)
    return result, error


@pytest.mark.parametrize("seeds", [range(0, 5), range(5, 10)], ids=["0-4", "5-9"])
@pytest.mark.parametrize("family", ["weak", "pair"])
@pytest.mark.parametrize("band", ["n", "w"])
def test_AD_153b_weak_lines(band, family, seeds):
    """Narrow, weakly coupled lines, alone or in close pairs: S beside every one of them."""
    for seed in seeds:
        result, error = swept(seed, band, family, 80)
        assert result.stopped in ("tol", "tables"), seed
        assert error <= TOL, (seed, error)


@pytest.mark.parametrize("band, family, seed, factor_error", [
    # the five of WP-10c-2 Sec. 13; with the factors of this file one check gets them right too
    ("n", "weak", 205, 1e-5), ("n", "highq", 205, 1e-5), ("n", "pair", 216, 1e-5),
    ("w", "pair", 203, 1e-5), ("w", "pair", 205, 1e-5),
    # wrong with one check: by 2.1e-3, 1.4e-3, 1.4, 0.21, 1.3e-2
    ("n", "pair", 213, 1e-5), ("n", "pair", 215, 1e-5), ("w", "highq", 210, 1e-7),
    ("w", "highq", 205, 1e-7), ("w", "pair", 212, 1e-7)])
def test_AD_153b_two_checks(band, family, seed, factor_error, monkeypatch):
    """With only 4 parts of the grid the first check at the end can pass although a narrow line is
    not in V: the second one, after the pass, sees it. Which circuits need it depends on the last
    digits of the factors (spec issue WP-10c-2-6)."""
    monkeypatch.setattr(sweep, "LARGE_PARTS", 4)
    monkeypatch.setitem(globals(), "FACTOR_ERROR", factor_error)
    result, error = swept(seed, band, family, 200)
    assert result.stopped in ("tol", "tables")
    assert error <= TOL


def test_AD_153b_narrow():
    """A line with Q = 4e6 is narrower than kernel tables with an error of 1e-6 can place:
    `error_tables` is above tol and `reported` says so."""
    result, _ = swept(25, "w", "highq", 80, tau=1.0e-6)
    assert result.stopped in ("tol", "tables")
    assert result.error_tables > TOL
    assert any("error_tables" in text for text in result.reported)


# ===================================================================== boards


def laminate(eps, *heights):
    """A lossy laminate of the total height heights[-1] on `pec`, a level at every height."""
    layer = tl.Layer(eps, eps, 1, 1)
    return tl.Stack([layer] * len(heights) + [tl.Layer(1, 1, 1, 1)], list(heights), bottom="pec",
                    top="halfspace", z_bottom=0.0)


def box(x, y, width, height, z):
    """A rectangle, mm, on the level z (m)."""
    x0, y0, x1, y1 = x * 1e-3, y * 1e-3, (x + width) * 1e-3, (y + height) * 1e-3
    return ([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z)


class Board(NamedTuple):
    """A board: metal, (x, y) of its line ends in mm, their width in mm and level, the stack, the
    band in Hz, and h, step of `mesh_circuit`."""

    metal: list
    ends: tuple
    width: float
    level: float
    stack: tl.Stack
    band: tuple
    h: float
    step: int


def boards():
    ro = laminate(3.66 * (1 - 0.0037j), 0.762e-3)
    hairpin = ((4, 4, 5.6, 1.6), (4, 5.6, 1.6, 16.4), (8, 5.6, 1.6, 16.4), (10.6, 20.4, 5.6, 1.6),
               (10.6, 4, 1.6, 16.4), (14.6, 4, 1.6, 16.4), (17.2, 4, 5.6, 1.6),
               (17.2, 5.6, 1.6, 16.4), (21.2, 5.6, 1.6, 16.4), (0, 6.2, 4, 1.6),
               (22.8, 6.2, 4, 1.6))
    fingers = ((0, 0, 4, 1.6), (4, -4, 0.8, 9.6), (12, -4, 0.8, 9.6), (12.8, 0, 4, 1.6),
               *((4.8 + 0.4 * (i % 2), -4 + 0.4 * i, 6.8, 0.2) for i in range(24)))
    patches = [(0, 0, 14, 0.78)]
    for i in (0, 1):
        patches += [(2 + 5.4 * i, 0.78, 0.3, 1.2), (0.3 + 5.4 * i, 1.98, 4.2, 3.4),
                    (4 + 5.4 * i, -1.2, 0.3, 1.2), (2.6 + 5.4 * i, -4.6, 4.2, 3.4)]
    # two lines 0.4 mm apart, each cut by two gaps of 0.4 mm into its ends and a resonator of 14 mm;
    # two resonators of 18 mm, 0.254 mm above two line ends
    lines = [(x, y, width, 1.6) for y in (0, 2) for x, width in ((0, 4), (4.4, 14), (18.8, 4))]
    lower, upper = 0.508e-3, 0.762e-3
    levels = ([box(x, 0, 8, 1.2, lower) for x in (0, 16)]
              + [box(3, y, 18, 1.2, upper) for y in (0, 1.8)])
    return {
        "hairpin": Board([box(*r, 0.762e-3) for r in hairpin], ((0, 7), (26.8, 7)), 1.6, 0.762e-3,
                         ro, (0.5e9, 6e9), 0.8e-3, 1),
        "fingers": Board([box(*r, 0.762e-3) for r in fingers], ((0, 0.8), (16.8, 0.8)), 1.6,
                         0.762e-3, ro, (0.1e9, 8e9), 0.8e-3, 0),
        "patches": Board([box(*r, 0.254e-3) for r in patches], ((0, 0.39), (14, 0.39)), 0.78,
                         0.254e-3, laminate(2.2 * (1 - 0.0009j), 0.254e-3), (22e9, 34e9), 0.8e-3,
                         1),
        "four": Board([box(*r, 0.762e-3) for r in lines],
                      ((0, 0.8), (22.8, 0.8), (0, 2.8), (22.8, 2.8)), 1.6, 0.762e-3, ro,
                      (0.8e9, 7e9), 1.2e-3, 2),
        "levels": Board(levels, ((0, 0.6), (24, 0.6)), 1.2, lower,
                        laminate(3.66 * (1 - 0.0037j), lower, upper), (1e9, 8e9), 0.6e-3, 1),
    }


BOARDS = ("hairpin", "fingers", "patches", "four", "levels")


@functools.lru_cache(maxsize=None)
def built(name):
    """(mesh, ports, stack, band) of a board."""
    board = boards()[name]
    ends = [LineEnd(x * 1e-3, y * 1e-3, board.level, 0.0, width=board.width * 1e-3)
            for x, y in board.ends]
    made = mesh_circuit(board.metal, ends, board.stack, board.band[1], board.h, board.step)
    return made.mesh, made.ports, board.stack, board.band


@functools.lru_cache(maxsize=None)
def small(name):
    """The sweep of today (Sec. 4, matrices and solves in Python) at 41 equal steps."""
    mesh, port_list, stack, band = built(name)
    return sweep.frequency_sweep(mesh, port_list, stack, np.linspace(*band, 41), engine="python")


@functools.lru_cache(maxsize=None)
def wanted(name):
    """(output frequencies: those of `small` and four beside the narrowest resonances; the places of
    the eight that are compared with a direct solution)."""
    band = built(name)[3]
    freqs = small(name).freqs
    inside = [f for f in small(name).resonances if band[0] < f.real < band[1]]
    inside = sorted(inside, key=lambda f: abs(f.imag / f.real))[:4]
    beside = [f.real + k * abs(f.imag) for k in (0.5, -0.5, 1.0, -1.0) for f in inside][:4]
    chosen = sorted([*freqs[[0, 14, 27, 40]], *beside])
    output = tuple(float(f) for f in np.unique([*freqs, *chosen]))
    return output, [output.index(float(f)) for f in chosen]


def solved(name, places):
    """S of a board at some places of its output frequencies, solved one by one in Python."""
    mesh, port_list, stack, _ = built(name)
    freqs = tuple(wanted(name)[0][i] for i in places)
    return sweep._all(mesh, port_list, stack, freqs, 50.0, 0, {}, {}, "python").s


def large(name, monkeypatch, **options):
    """`frequency_sweep` in the C++ at the frequencies of `wanted`."""
    mesh, port_list, stack, _ = built(name)
    monkeypatch.setattr(sweep, "LARGE_FROM", 100)
    return sweep.frequency_sweep(mesh, port_list, stack, wanted(name)[0], **options)


@functools.lru_cache(maxsize=None)
def large_once(name):
    """`large` with the default settings, made once."""
    with pytest.MonkeyPatch.context() as patch:
        return large(name, patch)


@pytest.mark.parametrize("name", BOARDS)
def test_AD_153b_boards(name):
    """S against direct solutions in Python at 8 frequencies, four of them beside the narrowest
    resonances; the sweep ran in the C++ without a file and never with a full matrix."""
    result = large_once(name)
    places = wanted(name)[1]
    assert len(places) == 8
    error = float(np.abs(result.s[places] - solved(name, places)).max())
    log("boards", board=name, N=len(built(name)[0].rooftops), error=error,
        limit=result.tol + result.error_tables, error_sweep=result.error_sweep,
        fills=len(result.fills), passes=result.passes, matrices=result.matrices,
        basis=result.basis, residual=result.residual, reported=result.reported)
    assert (result.engine, result.engine_reason, result.method_used) == ("native", "", "smart")
    assert (result.condition, result.parked) == (None, 0)
    assert result.passes >= 2 and result.matrices >= len(result.fills) >= 6
    assert error <= result.tol + result.error_tables


@pytest.mark.parametrize("name", BOARDS)
def test_AD_153b_against_small(name):
    """The sweep of a large board against the one of Sec. 4, at 41 frequencies."""
    result, other = large_once(name), small(name)
    places = [wanted(name)[0].index(float(f)) for f in other.freqs]
    change = float(np.abs(result.s[places] - other.s).max())
    log("against small", board=name, change=change, fills=(len(result.fills), len(other.fills)))
    assert (other.engine, other.passes, other.matrices) == ("python", 0, 0)
    assert change <= 2 * result.tol


@pytest.mark.parametrize("name", ["hairpin", "four"])
def test_AD_153b_kept(name, monkeypatch):
    """Matrices kept in memory against matrices made again at every pass: the same S to 1e-9. On the
    hairpin a fill may lie on a pole of the reduced model that belongs to no resonance of the board;
    rounding moves such a pole, and S by a part of tol with it (WP-10d-1-2): tol then. Wrong
    matrices move the fills too, so the other board has no such way out."""
    results = []
    for part in (1.0, 0.0):
        monkeypatch.setattr(sweep, "KEEP_PART", part)
        results.append(large(name, monkeypatch))
    kept, again = results
    assert kept.matrices == len(kept.fills)
    assert again.matrices > len(again.fills)
    assert (kept.passes, len(kept.fills)) == (again.passes, len(again.fills))
    change = float(np.abs(kept.s - again.s).max())
    places = [np.sort(np.array(result.fills, dtype=float)) for result in results]
    moved = float(np.abs(places[0] / places[1] - 1.0).max())
    log("kept", board=name, change=change, moved=moved, matrices=(kept.matrices, again.matrices))
    assert change <= (kept.tol if name == "hairpin" and moved > 1e-9 else 1e-9)


# ===================================================================== limits and failures


BAND = np.linspace(0.5e9, 6.0e9, 21)
"""The output frequencies of the one-port board of the tests below."""


class Quick:
    """A board, by default the one-port board, an open line of 24 mm, with LARGE_FROM lowered to its
    N, so that `sweep` runs in the C++."""

    def __init__(self, monkeypatch, board=None):
        self.mesh, self.ports, self.stack = quick_board() if board is None else board
        monkeypatch.setattr(sweep, "LARGE_FROM", len(self.mesh.rooftops))

    def sweep(self, freqs=BAND, **options):
        return sweep.frequency_sweep(self.mesh, self.ports, self.stack, freqs, **options)

    def right(self, result):
        """True if S is within tol of the direct solutions in Python."""
        return float(np.abs(result.s - quick_direct()).max()) <= result.tol


@functools.lru_cache(maxsize=None)
def quick_board():
    ro = laminate(3.66 * (1 - 0.0037j), 0.762e-3)
    made = mesh_circuit([box(0, 0, 24, 1.6, 0.762e-3)],
                        [LineEnd(0.0, 0.8e-3, 0.762e-3, 0.0, width=1.6e-3)], ro, 6e9, 1.2e-3, 1)
    return made.mesh, made.ports, ro


@functools.lru_cache(maxsize=None)
def quick_direct():
    """S of that board at BAND, solved in Python."""
    return sweep._all(*quick_board(), tuple(float(f) for f in BAND), 50.0, 0, {}, {}, "python").s


@pytest.fixture
def quick(monkeypatch):
    return Quick(monkeypatch)


def no_factors(monkeypatch, numbers, nan=False):
    """The fills whose number (from 0) is in `numbers` get no compressed factors; with nan their
    solutions hold a nan instead."""
    made = []

    class Mocked(_native.CompressedFactors):
        def __init__(self, handle, loops):
            super().__init__(handle, loops)
            self.bad = len(made) in numbers
            made.append(self)
            if self.bad and not nan:
                self.factors, self.why, self.bytes = None, "mocked", 0

        def solve(self, rhs):
            return super().solve(rhs) * (math.nan if self.bad else 1.0)

    monkeypatch.setattr(_native, "CompressedFactors", Mocked)
    return made


def texts(result):
    return " | ".join(result.reported)


def test_AD_153b_choice(quick, monkeypatch):
    """From LARGE_FROM unknowns on, and not with engine "python"."""
    result = quick.sweep()
    assert result.passes > 0 and result.matrices == len(result.fills)
    assert (result.engine, result.method_used, result.condition) == ("native", "smart", None)
    assert quick.right(result)
    assert (quick.sweep(engine="native").passes, result.settings) == (result.passes, {})
    monkeypatch.setattr(sweep, "LARGE_FROM", len(quick.mesh.rooftops) + 1)
    other = quick.sweep()
    assert (other.engine, other.passes, other.matrices) == ("native", 0, 0)
    assert other.condition > 1.0
    monkeypatch.setattr(sweep, "LARGE_FROM", 1)
    other = quick.sweep(engine="python")
    assert (other.engine, other.passes, other.matrices) == ("python", 0, 0)


@pytest.mark.parametrize("name, value, count, reason", [
    # the start needs no pass after the first, the check at the end always one
    ("LARGE_PASSES", 0, 7, r"the basis needs more than LARGE_PASSES = 0 passes at fill 7, the "
                           r"expected error of S from it is still \d"),
    ("FILLS_MAX", 5, 5, "5 fills")])
def test_AD_153b_limits(quick, monkeypatch, name, value, count, reason):
    """At the cap of the passes and at that of the fills "all" runs, in the C++, with the reason."""
    monkeypatch.setattr(sweep, name, value)
    result = quick.sweep()
    assert (result.method, result.method_used, result.engine) == ("smart", "all", "native")
    assert (result.condition, result.error_sweep, result.error_tables) == (None, None, None)
    assert len(result.fills) == count
    assert result.matrices == count + len(BAND)
    assert re.search(reason, texts(result)), result.reported
    assert quick.right(result) and result.residual < 1e-6


def test_AD_153b_limits_no_factors(quick, monkeypatch):
    """No fill with factors: "all" with the reason, whether they were not made or give nan."""
    for nan in (False, True):
        with monkeypatch.context() as patch:
            made = no_factors(patch, range(100), nan)
            result = quick.sweep()
        assert len(made) == 5
        assert result.method_used == "all" and quick.right(result)
        assert "none of the 5 fills has compressed factors" in texts(result)


@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("place", ["first", "middle", "last"])
def test_AD_153b_limits_no_factors_at_one(quick, monkeypatch, place, nan):
    """One fill without factors: the solutions there come from the nearest fill that has them, S is
    right and the frequency reported."""
    count = len(quick.sweep().fills)
    number = {"first": 0, "middle": 2, "last": count - 1}[place]
    made = no_factors(monkeypatch, {number}, nan)
    result = quick.sweep()
    assert result.method_used == "smart" and quick.right(result)
    assert len(made) == len(result.fills)
    said = [text for text in result.reported if "has no compressed factors" in text]
    assert len(said) == 1 and f"f = {result.fills[number]!r} Hz" in said[0]
    assert ("nan or inf in a solution" if nan else "mocked") in said[0]


def test_AD_153b_limits_refused(quick, monkeypatch):
    """Tables at f_max that the C++ cannot take: the sweep of Sec. 4a from the beginning, with the
    reason; engine "native": an error. The tables at f_max are the first asked."""
    asked = []

    def refused(mesh, kernels, orders):
        asked.append(kernels)
        return "mocked refusal"

    monkeypatch.setattr(_native, "refused", refused)
    result = quick.sweep()
    assert asked[0] is mom.mesh_kernels(quick.mesh, quick.stack, 2.0 * math.pi * BAND[-1])
    assert (result.engine, result.engine_reason) == ("python", "mocked refusal")
    assert (result.passes, result.matrices, result.method_used) == (0, 0, "smart")
    assert result.condition > 1.0 and quick.right(result)
    with pytest.raises(ValueError, match="mocked refusal"):
        quick.sweep(engine="native")


@pytest.mark.parametrize("method, place", [("smart", 2), ("all", 1)])
def test_AD_153b_limits_refused_later(quick, monkeypatch, method, place):
    """Tables taken at f_max and refused at a later frequency: an error that names it and the way
    out, for "smart" and "all"."""
    asked = []

    def refused(mesh, kernels, orders):
        asked.append(kernels)
        return "mocked refusal" if len(asked) == 3 else None  # f_max, the first two asked later

    monkeypatch.setattr(_native, "refused", refused)
    at = BAND[1] if method == "all" else 0.5 * (BAND[0] + BAND[-1])
    with pytest.raises(ValueError, match=f"f = {re.escape(repr(float(at)))} Hz: mocked refusal; "
                                         "engine='python' can"):
        quick.sweep(method=method)


def test_AD_153b_limits_solve(quick, monkeypatch):
    """The compressed solve not usable though the fill is: the sweep of Sec. 4a with the matrices of
    the C++ and the reason; engine "native": an error."""
    monkeypatch.setattr(_native, "solve_available", lambda: (False, "mocked, no BLAS"))
    result = quick.sweep()
    assert (result.engine, result.passes, result.matrices) == ("native", 0, 0)
    assert "mocked, no BLAS" in result.engine_reason and quick.right(result)
    with pytest.raises(ValueError, match="mocked, no BLAS"):
        quick.sweep(engine="native")


def test_AD_153b_limits_fallback(quick, monkeypatch):
    """A frequency of "all" whose compressed solve falls back to LAPACK is reported with it, and so
    are the notes of a solve."""
    real, made = _native.native_solve, []

    def solve(*args, **options):
        made.append(real(*args, **options, **({"most": 0} if len(made) == 1 else {})))
        if len(made) == 3:  # as a solve accepted at the rounding floor (Q482)
            made[-1] = dataclasses.replace(made[-1], notes=("mocked note",))
        return made[-1]

    monkeypatch.setattr(_native, "native_solve", solve)
    result = quick.sweep(BAND[:3])
    assert [one.fallback is None for one in made] == [True, False, True]
    said = [text for text in result.reported if made[1].fallback in text]
    assert len(said) == 1 and said[0].startswith(f"f = {float(BAND[1])!r} Hz: ")
    assert f"f = {float(BAND[2])!r} Hz: mocked note" in result.reported
    assert result.residual == max(one.residual for one in made)


def judged(monkeypatch, change):
    """`change(number, judged)` in place of every result of `sweep._judge` (numbers from 0)."""
    real, count = sweep._judge, []

    def judge(*args):
        count.append(None)
        return change(len(count) - 1, real(*args))

    monkeypatch.setattr(sweep, "_judge", judge)


def test_AD_153b_limits_repeat_fails(monkeypatch):
    """D above its limit when it is repeated after the check at the end: the sweep goes on, needs
    two fills in a row again and a new check at the end, and ends right."""
    checks = []
    real = sweep._large_basis

    def basis(space, *rest):
        checks.append((rest[-1], len(space.fills)))
        return real(space, *rest)

    monkeypatch.setattr(sweep, "_large_basis", basis)
    judged(monkeypatch, lambda number, one: one if number != 2 else one._replace(
        passed=False, largest=0.5, with_output=0.6))
    result, error = swept(3, "n", "weak", 80)
    assert checks == [(1, 5), (2, 6), (2, 8)]
    assert (result.stopped, len(result.fills)) == ("tol", 8)
    assert result.history[1] == 0.5 and len(result.history) == 4
    assert error <= TOL and result.error_sweep < TOL


@pytest.mark.parametrize("numbers, expected", [
    ((5e-4, 3e-4, 2e-4), 5e-4), ((3e-4, 5e-4, 2e-4), 5e-4), ((2e-4, 3e-4, 6e-4), 6e-4)])
def test_AD_153b_error_sweep(monkeypatch, numbers, expected):
    """`error_sweep` is the largest D of the last two fills and of the repeat after the check at the
    end, output frequencies included, plus BASIS_FRACTION tol; `history` has one number per fill,
    the larger one for the last."""
    judged(monkeypatch, lambda number, one: one._replace(
        passed=True, largest=0.5 * numbers[number], with_output=numbers[number]))
    result, _ = swept(3, "n", "weak", 80)
    assert result.error_sweep == pytest.approx(expected + sweep.BASIS_FRACTION * TOL, rel=1e-12)
    assert result.history == (0.5 * numbers[0], 0.5 * max(numbers[1:]))


def test_AD_153b_end(monkeypatch):
    """The start needs one check below the limit, the end two with a pass between; the residuals are
    looked at in every part of the grid, at the largest one of each."""
    events = []
    real_error, real_pass, real_solutions = (sweep._expected_error, sweep._pass, sweep._solutions)
    real_judge = sweep._judge

    def expected(space, points, z0):
        events.append(["check", None])
        asked.append((space, points))
        found = real_error(space, points, z0)
        asked.pop()
        events[-1][1] = found[0]
        return found

    def solutions(space, freqs, sides):
        if asked:
            _, points = asked[-1]
            parts = np.array_split(np.arange(len(points)), 16)
            assert len(freqs) == len(parts) == 16
            for f, part in zip(freqs, parts):
                ratio = {points[i].f: sweep._residual(space, points[i])[1] for i in part}
                assert ratio[f] == max(ratio.values())
        return real_solutions(space, freqs, sides)

    def put(space, block):
        events.append(["pass", block.shape[1]])
        return real_pass(space, block)

    def judge(*args):
        events.append(["judge", None])
        return real_judge(*args)

    asked = []
    for name, new in (("_expected_error", expected), ("_solutions", solutions), ("_pass", put),
                      ("_judge", judge)):
        monkeypatch.setattr(sweep, name, new)
    result, error = swept(205, "n", "weak", 200)
    assert error <= TOL
    names = [name for name, _ in events]
    first = names.index("judge")
    limit = sweep.BASIS_FRACTION * TOL
    start = [value for name, value in events[:first] if name == "check"]
    assert start[-1] < limit and all(value >= limit for value in start[:-1])
    assert names[0] == "pass" and events[0][1] == 10
    assert names[-5:] == ["judge", "check", "pass", "check", "judge"]
    assert events[-4][1] < limit and events[-2][1] < limit
    assert events[-3][1] == 32  # 16 parts, 2 ports
    assert result.passes == names.count("pass")


@pytest.mark.parametrize("scale", [10.0, 300.0])
def test_AD_153b_inexact_factors(monkeypatch, scale):
    """Factors 10 and 300 times worse than the compressed ones: H comes from the exact matrix, so S
    is as good; only the number of passes may grow."""
    monkeypatch.setitem(globals(), "FACTOR_ERROR", scale * FACTOR_ERROR)
    result, error = swept(205, "n", "weak", 200)
    assert result.stopped == "tol" and error <= TOL


def test_AD_153b_accuracy(quick, monkeypatch):
    """`accuracy`: another word is refused before any work; "high" reaches the corrections of "all"
    and `settings`; without the C++ `reported` says that it has no effect."""
    for bad in ("tight", "", None, 1, ["high"]):
        with pytest.raises(ValueError, match="accuracy must be one of"):
            sweep.frequency_sweep(None, None, None, None, accuracy=bad)
    real, given = _native.native_solve, []

    def solve(*args, **options):
        given.append(options["high_accuracy"])
        return real(*args, **options)

    monkeypatch.setattr(_native, "native_solve", solve)
    results = {}
    for accuracy in ("normal", "high"):
        given.clear()
        results[accuracy] = quick.sweep(BAND[:2], method="all", accuracy=accuracy)
        assert given == [accuracy == "high"] * 2
        assert "accuracy" not in texts(results[accuracy])
        assert results[accuracy].matrices == 2 and results[accuracy].passes == 0
    assert "accuracy" not in results["normal"].settings
    assert results["high"].settings == {"method": "all", "accuracy": "high"}
    python = quick.sweep(BAND[:2], method="all", engine="python", accuracy="high")
    assert "accuracy = 'high' has no effect" in texts(python)
    assert python.settings["accuracy"] == "high"
    for accuracy, limit in (("normal", 1e-7), ("high", 1e-9)):
        assert np.abs(results[accuracy].z - python.z).max() <= limit * np.abs(python.z).max()


def test_AD_153b_all(monkeypatch):
    """"all" of a board with 4 ports in the C++, one frequency alone too, against Python."""
    mesh, port_list, stack, _ = built("four")
    places = wanted("four")[1][2:4]
    freqs, s = [wanted("four")[0][i] for i in places], solved("four", places)
    monkeypatch.setattr(sweep, "LARGE_FROM", 100)
    result = sweep.frequency_sweep(mesh, port_list, stack, freqs, method="all")
    assert (result.engine, result.condition, result.matrices) == ("native", None, 2)
    assert np.abs(result.s - s).max() <= 1e-7
    one = sweep.frequency_sweep(mesh, port_list, stack, freqs[:1])
    assert (one.method_used, one.matrices) == ("all", 1)
    assert np.abs(one.s - s[:1]).max() <= 1e-7


def test_AD_153b_metal(quick, monkeypatch):
    """Copper with its loss: Z_s belongs to the frequency also when a matrix is made again."""
    copper = metal.Metal(5.8e7, 18.0e-6)
    monkeypatch.setattr(sweep, "KEEP_PART", 0.0)
    result = quick.sweep(z_s=copper)
    assert result.matrices > len(result.fills)
    other = quick.sweep(z_s=copper, engine="python", method="all")
    assert np.abs(result.s - other.s).max() <= result.tol
    lossless = quick.sweep(engine="python", method="all")
    assert np.abs(lossless.s - other.s).max() > 3 * result.tol
    assert set(other.reported) <= set(result.reported)


# ===================================================================== memory and files


class Counted:
    """The half matrices and the factors alive, through weak references."""

    def __init__(self, monkeypatch):
        self.handles, self.factors, self.most = [], [], 0
        real_matrix, real_factors = _native.native_matrix, _native.CompressedFactors
        counted = self

        def matrix(*args, **options):
            gc.collect()
            made = real_matrix(*args, **options)
            self.handles.append(weakref.ref(made.handle))
            self.most = max(self.most, self.alive(self.handles))
            return made

        class Factors(real_factors):
            def __init__(self, handle, loops):
                super().__init__(handle, loops)
                counted.factors.append(weakref.ref(self))

        monkeypatch.setattr(_native, "native_matrix", matrix)
        monkeypatch.setattr(_native, "CompressedFactors", Factors)

    @staticmethod
    def alive(references):
        return sum(one() is not None for one in references)


def test_AD_153b_no_files(quick, monkeypatch, tmp_path):
    """No folder is asked for and no file made, whatever the size of the matrices; matrices made
    again are alive one at a time; after the call, and after an interrupt, nothing is left."""
    monkeypatch.setattr(sweep, "PARK_FROM", 1)
    monkeypatch.setattr(sweep, "KEEP_PART", 0.0)
    monkeypatch.setattr(sweep, "_files_folder", lambda *args: pytest.fail("a folder was asked for"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    counted = Counted(monkeypatch)
    result = quick.sweep(work_dir=tmp_path)
    assert result.matrices == len(counted.handles) > len(result.fills) == len(counted.factors)
    assert counted.most == 1
    gc.collect()
    assert counted.alive(counted.handles) == counted.alive(counted.factors) == 0
    assert list(tmp_path.iterdir()) == [] and result.parked == 0

    quick.sweep(BAND[:3], method="all")
    assert counted.most == 1
    gc.collect()
    assert counted.alive(counted.handles) == 0

    real = sweep._judge

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(sweep, "_judge", interrupted)
    with pytest.raises(KeyboardInterrupt):
        quick.sweep(work_dir=tmp_path)
    gc.collect()
    assert counted.alive(counted.handles) == counted.alive(counted.factors) == 0
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(sweep, "_judge", real)
    monkeypatch.setattr(sweep, "KEEP_PART", 1.0)
    counted.most = 0
    result = quick.sweep()
    assert result.matrices == len(result.fills) == counted.most
    gc.collect()
    assert counted.alive(counted.handles) == counted.alive(counted.factors) == 0


def test_AD_153b_memory(quick, monkeypatch):
    """The memory asked for before the first matrix and again with the size of the first factors,
    by hand; too little: MemoryError with the numbers, and no matrix, or no second one."""
    n, half = len(quick.mesh.rooftops), _native.half_matrix_bytes(len(quick.mesh.rooftops))
    tables = len(pickle.dumps(mom.mesh_kernels(quick.mesh, quick.stack,
                                               2.0 * math.pi * float(BAND[-1]))))
    basis = 16 * n * (5 + 16) * 7  # V and six products, one port
    counted = Counted(monkeypatch)
    for part, matrices in ((0.0, 1), (1.0, 6)):
        monkeypatch.setattr(sweep, "KEEP_PART", part)
        needed = math.ceil(matrices * half + 6 * 0.2 * half + basis + 6 * tables)
        board = sweep._Board(quick.mesh, quick.ports, quick.stack, 0, {}, {}, "auto")
        assert board.keep == (part == 1.0)
        at = board.tables(float(BAND[-1]))
        monkeypatch.setattr(_native, "_available_memory", lambda: needed)
        board.check_memory(at)
        monkeypatch.setattr(_native, "_available_memory", lambda: needed - 1)
        said = (f"{n} unknowns .* at least {needed} bytes: {matrices} half matrices of {half}.*"
                f"{needed - 1} are")
        with pytest.raises(MemoryError, match=said):
            quick.sweep()
        assert counted.handles == []
        # with the factors of the first fill, which is in memory already
        needed = (matrices - 1) * half + 5 * 12345 + basis + 5 * tables
        monkeypatch.setattr(_native, "_available_memory", lambda: needed)
        board.check_memory(at, 12345)
        monkeypatch.setattr(_native, "_available_memory", lambda: needed - 1)
        with pytest.raises(MemoryError, match=f"at least {needed} bytes more: .*5 fills of 12345"):
            board.check_memory(at, 12345)
    monkeypatch.setattr(_native, "_available_memory",
                        lambda: 1 if counted.factors else 10**12)
    with pytest.raises(MemoryError, match="bytes more"):
        quick.sweep()
    assert len(counted.handles) == 1
    monkeypatch.setattr(_native, "_available_memory", lambda: None)  # the system does not tell
    assert quick.sweep().method_used == "smart"


def test_AD_153b_kept_limit(monkeypatch):
    """The matrices stay in memory if 24 of 8 N^2 bytes fit into half of the installed memory."""
    monkeypatch.setattr(refine, "_installed_memory", lambda: 2 * 24 * 8 * 1000**2)
    assert sweep._keeps_matrices(1000) and not sweep._keeps_matrices(1001)

    def unknown():
        raise ValueError("mocked")

    monkeypatch.setattr(refine, "_installed_memory", unknown)
    assert not sweep._keeps_matrices(10)


def test_AD_153b_native_matrix(quick):
    """The excitation from N and the settings of a matrix of the C++ is that of the full matrix;
    whoever needs the entries refuses it."""
    omega = 2.0 * math.pi * float(BAND[0])
    tables = mom.mesh_kernels(quick.mesh, quick.stack, omega)
    port_tables = ports.port_kernels(quick.mesh, quick.ports, tables, quick.stack, omega)
    full = mom.z_matrix(quick.mesh, tables, quick.stack, omega)
    rest = (tables, port_tables, quick.stack, omega)
    wanted_one = ports._port_excitation(quick.mesh, quick.ports, full, *rest)
    count = len(quick.mesh.rooftops)
    light = _native.NativeMatrix(count, full.settings)
    one = ports._port_excitation(quick.mesh, quick.ports, light, *rest)
    assert np.array_equal(one.b, wanted_one.b) and np.array_equal(one.z_dir, wanted_one.z_dir)
    with pytest.raises(ValueError, match="matrix must be a pymom.mom.MatrixResult"):
        ports.port_impedance(quick.mesh, quick.ports, light, *rest)
    with pytest.raises(ValueError, match=f"the matrix has {count + 1} unknowns, the mesh {count}"):
        ports._port_excitation(quick.mesh, quick.ports,
                               _native.NativeMatrix(count + 1, full.settings), *rest)
    with pytest.raises(ValueError):
        ports._port_excitation(quick.mesh, quick.ports, _native.NativeMatrix(count, {"no": 1}),
                               *rest)


def test_AD_153b_basis_step(monkeypatch):
    """AD-153b, frequency-sweep.md Sec. 4b c, e: the two looks at the end are one **after the other**,
    an error above BASIS_FRACTION tol between them starts the count again; after every pass the
    resonances, the grid and the points are formed anew, and the next look takes these."""
    good, bad = 0.5 * sweep.BASIS_FRACTION * 1e-3, 2.0 * sweep.BASIS_FRACTION * 1e-3
    for in_a_row, errors in ((1, [bad, good]), (2, [good, good]), (2, [good, bad, good, good]),
                             (2, [bad, good, bad, bad, good, good])):
        looked, formed = [], []

        def expected(space, points, z0, left=iter(errors), looked=looked):
            looked.append(points)
            return next(left), None

        def judged(space, z0, formed=formed):
            formed.append(len(formed) + 1)
            return tuple(f"{name} {len(formed)}" for name in ("poles", "grid", "points"))

        monkeypatch.setattr(sweep, "_expected_error", expected)
        monkeypatch.setattr(sweep, "_judged_grid", judged)
        monkeypatch.setattr(sweep, "_pass", lambda space, block: 1)
        step = sweep._large_basis(None, "poles 0", "grid 0", "points 0", 1e-3, 50.0, in_a_row)
        last = len(errors) - 1
        assert looked == [f"points {n}" for n in range(last + 1)]
        assert step == (None, f"poles {last}", f"grid {last}", f"points {last}", errors[-1])


def smart_on(fill, seed=3, band="n", unknowns=80, count=None):
    """`sweep._large` with the fills `fill(number, one)` (numbers from 0) of the synthetic circuit;
    count: that many output frequencies in equal steps instead of those of `output_of`."""
    at, starts = circuit(seed, *BANDS[band], "weak", unknowns)
    freqs = np.linspace(*BANDS[band], count) if count else output_of(at, starts, BANDS[band])
    real, made = fill_of(at), []

    def changed(f, v):
        one, product = real(f, v)
        made.append(one)
        fill(len(made) - 1, one)
        return one, product

    return sweep._large(changed, unknowns, tuple(float(f) * GHZ for f in freqs), TOL, 1.0)


def test_AD_153b_judge(monkeypatch):
    """Sec. 6 b, c: D is the change of S by the **newest** fill at every point of the grid and at the
    output frequencies; its limit max(tol, TABLE_FACTOR E(f)), tol alone once a table was accepted
    at its limit. The residual of the result is the largest of the parts of the grid."""
    seen, ratios = [], []
    real, real_error = sweep._judge, sweep._expected_error

    def judge(space, grid, points, f_out, tol, tau, exhausted, z0):
        one = real(space, grid, points, f_out, tol, tau, exhausted, z0)
        with_all = [sweep._point(space.reduced, f, z0).s for f in (*grid, *f_out)]
        without = [sweep._point(space.reduced[:-1], f, z0).s for f in (*grid, *f_out)]
        change = [float(np.abs(a - b).max()) for a, b in zip(with_all, without)]
        errors = [sweep._table_error(space.reduced, sweep._point(space.reduced, f, z0), 1e-4, z0)
                  for f in grid]
        limits = [max(TOL, sweep.TABLE_FACTOR * error) for error in errors]
        assert tau == 1e-4 and not exhausted
        assert one.changes == change[:len(grid)] and one.limits == limits
        assert (one.largest, one.with_output) == (max(change[:len(grid)]), max(change))
        assert one.passed == all(a < b for a, b in zip(change, limits))
        asked = real(space, grid, points, f_out, tol, tau, True, z0)
        assert asked.limits == [TOL] * len(grid)
        few = real(space, grid[:1], points[:1], f_out, tol, tau, exhausted, z0)
        assert (few.largest, few.with_output) == (change[0], max(change[0], *change[len(grid):]))
        seen.append((max(limits) > TOL, few.with_output > few.largest))
        return one

    def expected(space, points, z0):
        ratios.append(max(sweep._residual(space, point)[1] for point in points))
        return real_error(space, points, z0)

    monkeypatch.setattr(sweep, "_judge", judge)
    monkeypatch.setattr(sweep, "_expected_error", expected)

    def first_tau(number, one):
        one.tau = 1e-4 if number == 0 else 1e-13

    result = smart_on(first_tau)
    assert any(wider for wider, _ in seen) and any(more for _, more in seen)
    assert result.residual == ratios[-1] > 0.0
    everywhere = smart_on(lambda number, one: setattr(one, "tau", 1e-4))
    assert result.error_tables == everywhere.error_tables


def test_AD_153b_start_and_cap(monkeypatch):
    """Sec. 4b a: the five fills of the start in their order; Sec. 6 e: at most as many fills as
    output frequencies."""
    judged(monkeypatch, lambda number, one: one._replace(passed=False))
    result = smart_on(lambda number, one: None, count=7)
    low, high = (f * GHZ for f in BANDS["n"])
    assert result.fills[:5] == pytest.approx(
        [low + part * (high - low) for part in (0.0, 1.0, 0.5, 0.25, 0.75)], rel=1e-14)
    assert (result.stopped, len(result.fills)) == ("cap", 7)


def test_AD_153b_exhausted():
    """A table accepted at its limit (D93), at the first fill or later: `error_tables` is inf and
    `reported` says so; from the first such fill on the count of two fills starts again."""
    ends = len(smart_on(lambda number, one: None).fills)
    for place, fills in ((0, ends), (ends - 1, ends + 1)):
        result = smart_on(lambda number, one, place=place: setattr(one, "exhausted",
                                                                   number == place))
        assert result.error_tables == math.inf and len(result.fills) == fills
        assert any("D93" in text for text in result.reported)


def test_AD_153b_exhausted_board(quick, monkeypatch):
    """The same from a kernel table of a board, for "smart" and "all"."""
    monkeypatch.setattr(sweep, "_any_exhausted", lambda built, real=sweep._any_exhausted: real(
        [dataclasses.replace(built[0], accuracy=math.inf), *built[1:]]))
    assert quick.sweep().error_tables == math.inf
    result = quick.sweep(BAND[:2])
    assert result.method_used == "all" and sweep._LIMIT_TEXT in result.reported


@pytest.mark.parametrize("name", ["b", "z_dir"])
def test_AD_153b_nan(name):
    """A nan in B or Z_dir of a fill is an error that names the frequency."""
    def spoil(number, one):
        if number == 2:
            setattr(one, name, np.full_like(getattr(one, name), math.nan))

    middle = 0.5 * sum(BANDS["n"]) * GHZ
    with pytest.raises(ValueError, match=re.escape(f"of the fill at f = {middle!r} Hz")):
        smart_on(spoil)


# ===================================================================== slow reference


# ===================================================================== currents on request


LARGE_SEEDS = range(5)
"""The circuits of `test_AD_125c_native_large` (WP-08r Sec. 6, Q546)."""


@functools.lru_cache(maxsize=None)
def kept(seed):
    """(circuit, its lines in GHz, output frequencies in Hz, result) of a synthetic circuit, kind
    "weak", N = 200, 1 to 6 GHz, swept with its currents kept; made once."""
    at, starts = circuit(seed, *BANDS["w"], "weak", 200)
    freqs = tuple(float(f) * GHZ for f in np.linspace(*BANDS["w"], 21))
    result = sweep._large(fill_of(at), 200, freqs, TOL, 1.0, keep_currents=True)
    assert result.stopped in ("tol", "tables"), (seed, result.reported)
    return at, starts, freqs, result


def port_loaded(z, x, z0):
    """The currents with a generator behind z0 at one port and z0 at the others, column m for the
    generator at port m."""
    return x @ np.linalg.inv(z + z0 * np.eye(len(z)))


def column_error(got, expected):
    """The largest error of a column, relative to the length of that column."""
    return float((np.linalg.norm(got - expected, axis=0) / np.linalg.norm(expected, axis=0)).max())


def test_AD_125c_native_large():
    """The currents of loaded ports, the generator at each port in turn, from the sweep of Sec. 4b
    on five synthetic circuits, at 101 frequencies and at the lines, against direct solves."""
    worst = (0.0, None)
    for seed in LARGE_SEEDS:
        at, starts, _, result = kept(seed)
        for f in (*np.linspace(*BANDS["w"], 101), *starts):
            c, b, z_dir = at(f)
            x = np.linalg.solve(c, b)
            exact = port_loaded(z_dir - b.T @ x, x, 1.0)
            got = port_loaded(*result.currents.at(float(f) * GHZ), 1.0)
            worst = max(worst, (column_error(got, exact), seed))
    log("test_AD_125c_native_large", error=worst, tol=X_ERROR_LARGE)
    assert worst[0] <= X_ERROR_LARGE, worst


@pytest.mark.parametrize("seed", [8, 9])
def test_AD_125c_after_sweep_large(seed):
    """As `test_AD_125c_after_sweep` for the way of Sec. 4b, N = 200, r < N: with C and B formed
    here from the exact matrices at all `fills` with the weights of Sec. 3, y = (V^T C V)^-1 V^T B
    formed here too and R = B - C V y: X - X_V = C^-1 R, and V^T R = 0 for the y of `at`, at five
    frequencies (1e-9); `residual` is the largest ||R||/||B|| on the final grid. Then the numbers of
    the result that must not change: Z of `at` at the output frequencies `==` that of the result,
    and `at` after `pickle` `==`. The two seeds have matrices with a condition of 1e6 to 1e7 at the
    five frequencies; others of the seeds 0 to 9 reach 1e10 and lose as many digits more in any
    solve."""
    at, _, freqs, result = kept(seed)
    currents, v = result.currents, result.currents.v
    assert v.shape == (200, result.basis) and result.basis < 200
    assert tuple(one.x for one in currents.samples) == result.fills
    assert (currents.band, currents.freqs) == ((freqs[0], freqs[-1]), None)

    def interpolated(f):
        total = [0.0, 0.0, 0.0]
        for m, x_m in enumerate(result.fills):
            weight = x_m / f * math.prod((f - x_k) / (x_m - x_k)
                                         for k, x_k in enumerate(result.fills) if k != m)
            total = [one + weight * q for one, q in zip(total, at(x_m / GHZ))]
        return total

    worst = 0.0
    for f in (1.23 * GHZ, 2.07 * GHZ, 3.41 * GHZ, 4.72 * GHZ, 5.83 * GHZ):
        c, b, _ = interpolated(f)
        y = np.linalg.solve(v.T @ c @ v, v.T @ b)
        exact = np.linalg.solve(c, b)
        x_v = currents.at(f)[1]
        left = np.linalg.solve(c, b - c @ (v @ y))
        worst = max(worst, float(np.abs(exact - x_v - left).max() / np.abs(exact).max()),
                    float(np.abs(v.T @ (b - c @ x_v)).max() / np.abs(v.T @ b).max()))
    grid = sweep._grid(freqs[0], freqs[-1], result.resonances)
    ratios = []
    for f in grid:
        c, b, _ = interpolated(f)
        ratios.append(np.linalg.norm(b - c @ currents.at(f)[1]) / np.linalg.norm(b))
    log("test_AD_125c_after_sweep_large", seed=seed, basis=result.basis, rel=worst, tol=REL_AFTER,
        residual=currents.residual, residual_here=max(ratios))
    assert worst <= REL_AFTER
    assert abs(currents.residual - max(ratios)) <= 1e-6 * max(ratios)
    assert currents.residual == result.residual

    for f, z in zip(freqs, result.z):
        assert np.array_equal(currents.at(f)[0], z), f
    back = pickle.loads(pickle.dumps(currents))
    for f in (freqs[0], 2.3456 * GHZ, 5.1 * GHZ):
        assert all(np.array_equal(*pair) for pair in zip(back.at(f), currents.at(f)))


def test_AD_125c_unchanged_large():
    """Every field of the result but `currents` `==` with and without `keep_currents` and
    `progress`."""
    at, _ = circuit(3, *BANDS["n"], "weak", 80)
    freqs = tuple(float(f) * GHZ for f in np.linspace(*BANDS["n"], 21))
    plain, result = (sweep._large(fill_of(at), 80, freqs, TOL, 1.0, **options)
                     for options in ({}, {"keep_currents": True, "progress": lambda one: None}))
    assert plain.currents is None and result.currents is not None
    for field in dataclasses.fields(plain):
        one, other = getattr(plain, field.name), getattr(result, field.name)
        if isinstance(one, np.ndarray):
            assert np.array_equal(one, other), field.name
        elif field.name != "currents":
            assert one == other, field.name


@pytest.mark.parametrize("name", ["hairpin", "four"])
def test_AD_125c_mesh(name):
    """The currents of two boards from the sweep of Sec. 4, at three frequencies between the output
    frequencies and between the resonances, against `ports.port_impedance` with tables made at that
    frequency: X itself, unit current in each port in turn, relative to the length of the vector."""
    mesh, port_list, stack, band = built(name)
    freqs = np.linspace(*band, 21)
    result = sweep.frequency_sweep(mesh, port_list, stack, freqs, keep_currents=True)
    assert (result.method_used, result.passes, result.matrices) == ("smart", 0, 0)
    assert result.settings == {"keep_currents": True}
    worst = 0.0
    for part in (0.13, 0.56, 0.87):
        f = band[0] + part * (band[1] - band[0])
        assert min(np.abs(freqs - f)) > 0.1 * (freqs[1] - freqs[0])
        assert all(abs(f - f_p.real) > abs(f_p.imag) for f_p in result.resonances)
        assert min(abs(f - x) for x in result.fills) > sweep.FILL_DISTANCE * (band[1] - band[0])
        omega = 2.0 * math.pi * f
        kernels = mom.mesh_kernels(mesh, stack, omega)
        exact = ports.port_impedance(mesh, port_list, mom.z_matrix(mesh, kernels, stack, omega),
                                     kernels, ports.port_kernels(mesh, port_list, kernels, stack,
                                                                 omega), stack, omega)
        z, x = result.currents.at(f)
        assert z.shape == exact.z.shape and x.shape == exact.x.shape
        worst = max(worst, column_error(x, exact.x))
    log("test_AD_125c_mesh", board=name, N=len(mesh.rooftops), error=worst, tol=X_ERROR_MESH,
        residual=result.currents.residual)
    assert worst <= X_ERROR_MESH


def test_AD_125c_board(quick):
    """The one-port board by the sweep of Sec. 4b: the currents kept hold numbers and arrays with
    memory of their own, nothing of the C++, and no array N x N; Z of `at` is that of the result at
    every output frequency."""
    result = quick.sweep(keep_currents=True)
    currents, unknowns = result.currents, len(quick.mesh.rooftops)
    assert result.passes > 0 and result.basis < unknowns
    arrays = [currents.v, *(a for one in currents.samples for a in one[1:])]
    assert all(type(a) is np.ndarray and a.base is None for a in arrays)
    assert all(a.shape.count(unknowns) <= 1 for a in arrays)
    assert all(type(x) is float for x in (*currents.band, currents.residual,
                                          *(one.x for one in currents.samples)))
    for f, z in zip(BAND, result.z):
        assert np.array_equal(currents.at(f)[0], z)


@functools.lru_cache(maxsize=None)
def two_port_board():
    """A line of 16 mm, 1.6 mm wide over 6 mm and 0.8 mm wide over 10 mm, a port at each end: no
    mirror image."""
    ro = laminate(3.66 * (1 - 0.0037j), 0.762e-3)
    made = mesh_circuit([box(0, 0, 6, 1.6, 0.762e-3), box(6, 0, 10, 0.8, 0.762e-3)],
                        [LineEnd(0.0, 0.8e-3, 0.762e-3, 0.0, width=1.6e-3),
                         LineEnd(16.0e-3, 0.4e-3, 0.762e-3, 0.0, width=0.8e-3)],
                        ro, 6e9, 1.2e-3, 1)
    return made.mesh, made.ports, ro


@pytest.mark.parametrize("board, count", [(quick_board, 1), (two_port_board, 2)],
                         ids=["one-port", "two-ports"])
@pytest.mark.parametrize("case", ["all", "fall-back"])
def test_AD_125c_all_native(monkeypatch, case, board, count):
    """"all" in the C++, asked for or after a smart attempt that reached the cap of the fills: X at
    the output frequencies against a direct solve with the matrix of Python (1e-6, D166), port by
    port, Z that of the result; between them none. On the board with two ports exchanged ports are
    wrong in X and in Z."""
    quick = Quick(monkeypatch, board())
    assert len(quick.ports) == count
    if case == "fall-back":
        monkeypatch.setattr(sweep, "FILLS_MAX", 5)
    freqs = BAND[::2]
    result = quick.sweep(freqs, method="all" if case == "all" else "smart", keep_currents=True)
    currents = result.currents
    assert (result.method_used, result.engine) == ("all", "native")
    assert len(result.fills) == (len(freqs) if case == "all" else 5)
    assert currents.freqs == tuple(float(f) for f in freqs) and currents.residual is None
    assert currents.band == (BAND[0], BAND[-1])
    worst = 0.0
    for i in (0, 4, len(freqs) - 1):
        omega = 2.0 * math.pi * freqs[i]
        kernels = mom.mesh_kernels(quick.mesh, quick.stack, omega)
        matrix = mom.z_matrix(quick.mesh, kernels, quick.stack, omega, engine="python")
        port_tables = ports.port_kernels(quick.mesh, quick.ports, kernels, quick.stack, omega)
        exact = ports.port_impedance(quick.mesh, quick.ports, matrix, kernels, port_tables,
                                     quick.stack, omega)
        z, x = currents.at(freqs[i])
        assert np.array_equal(z, result.z[i])
        assert x.shape == exact.b.shape == (len(quick.mesh.rooftops), count)
        x_exact = np.linalg.solve(matrix.matrix, exact.b)
        for m in range(count):
            worst = max(worst, column_error(x[:, [m]], x_exact[:, [m]]),
                        column_error(z[:, [m]], exact.z[:, [m]]))
        if count == 2:  # the board tells the ports apart
            assert column_error(x_exact[:, ::-1], x_exact) > 1000 * X_ERROR_ALL
            assert column_error(exact.z[::-1, ::-1], exact.z) > 1000 * X_ERROR_ALL
    log("test_AD_125c_all_native", case=case, ports=count, error=worst, tol=X_ERROR_ALL)
    assert worst <= X_ERROR_ALL
    with pytest.raises(ValueError, match=re.escape(f"the nearest is {float(freqs[1])!r} Hz")):
        currents.at(BAND[2] + 1.0e6)


# ===================================================================== how far a sweep is


def test_AD_153a_progress_large():
    """The way of Sec. 4b: one call per fill, `done` 1, 2, ..., f the fill; `change` None for the
    first four, then the entry of `history`, that of the last fill before it was judged once more;
    each call before the next fill, the fifth one's after the pass that S is judged with. An
    exception comes out unchanged."""
    at, _ = circuit(3, *BANDS["n"], "weak", 80)
    freqs = tuple(float(f) * GHZ for f in np.linspace(*BANDS["n"], 21))
    order, told, plain = [], [], fill_of(at)

    def fill(f, v):
        order.append(("fill", f))
        return plain(f, v)

    def tell(one):
        order.append(("told", one.f))
        told.append(one)

    result = sweep._large(fill, 80, freqs, TOL, 1.0, progress=tell)
    fills = result.fills
    assert result.stopped == "tol" and len(fills) == len(result.history) + 4 >= 6
    changes = (None, None, None, None, *result.history[:-1], told[-1].change)
    assert 0.0 < told[-1].change <= result.history[-1]
    assert told == [sweep.SweepProgress("fill", f, i + 1, None, change, TOL)
                    for i, (f, change) in enumerate(zip(fills, changes))]
    assert order == [(what, f) for f in fills for what in ("fill", "told")]

    stop = RuntimeError("enough")

    def stops(one):
        if one.done == 4:
            raise stop

    with pytest.raises(RuntimeError) as error:
        sweep._large(fill_of(at), 80, freqs, TOL, 1.0, progress=stops)
    assert error.value is stop


def test_AD_153a_progress_native(quick, monkeypatch):
    """`frequency_sweep` in the C++ after a fall-back at the cap of the fills: the fills, then every
    output frequency, `done` from 1 again, each after the solve of its frequency and before the next
    solve."""
    monkeypatch.setattr(sweep, "FILLS_MAX", 5)
    freqs, told, order = tuple(float(f) for f in BAND[::2]), [], []
    solve = _native.native_solve

    def native_solve(*args, omega, **options):
        one = solve(*args, omega=omega, **options)
        order.append(("solved", omega))
        return one

    def tell(one):
        order.append(("told", one.f))
        told.append(one)

    monkeypatch.setattr(_native, "native_solve", native_solve)
    result = quick.sweep(freqs, progress=tell)
    assert (result.method_used, result.engine) == ("all", "native")
    assert told == [
        *(sweep.SweepProgress("fill", f, i + 1, None, result.history[0] if i == 4 else None, TOL)
          for i, f in enumerate(result.fills)),
        *(sweep.SweepProgress("frequency", f, i + 1, len(freqs), None, None)
          for i, f in enumerate(freqs))]
    assert order == [*(("told", f) for f in result.fills),
                     *(one for f in freqs for one in (("solved", 2.0 * math.pi * f), ("told", f)))]
    assert result.settings == {} and result.currents is None


@pytest.mark.skipif(os.environ.get("PYMOM_SLOW_TAIL_REFS") != "1",
                    reason="run only with PYMOM_SLOW_TAIL_REFS=1; about 6 GB for LAPACK")
def test_AD_153b_slow_reference():
    """The hairpin with N = 13 612: the sweep, and "all" with both values of `accuracy`, against
    LAPACK in double at two frequencies, one of them at the narrowest resonance. (`make slow-refs`
    does not run this folder.)"""
    board = boards()["hairpin"]
    ends = [LineEnd(x * 1e-3, y * 1e-3, board.level, 0.0, width=board.width * 1e-3)
            for x, y in board.ends]
    made = mesh_circuit(board.metal, ends, board.stack, board.band[1], 0.2e-3, 2)
    assert len(made.mesh.rooftops) == 13612
    freqs = np.linspace(*board.band, 111)
    start = time.perf_counter()
    result = sweep.frequency_sweep(made.mesh, made.ports, board.stack, freqs)
    seconds = time.perf_counter() - start
    assert (result.method_used, result.engine, result.parked) == ("smart", "native", 0)
    inside = [f for f in result.resonances if board.band[0] < f.real < board.band[1]]
    narrow = min(inside, key=lambda f: abs(f.imag / f.real)).real
    places = sorted({int(np.argmin(np.abs(freqs - narrow))), 90})
    assert len(places) == 2
    chosen = [float(freqs[i]) for i in places]
    results = {word: sweep.frequency_sweep(made.mesh, made.ports, board.stack, chosen,
                                           method="all", accuracy=word)
               for word in ("normal", "high")}
    for n, (i, f) in enumerate(zip(places, chosen)):
        omega = 2.0 * math.pi * f
        kernels = mom.mesh_kernels(made.mesh, board.stack, omega)
        port_tables = ports.port_kernels(made.mesh, made.ports, kernels, board.stack, omega)
        matrix = mom.z_matrix(made.mesh, kernels, board.stack, omega, engine="native")
        direct_one = ports.port_impedance(made.mesh, made.ports, matrix, kernels, port_tables,
                                          board.stack, omega)
        del matrix
        z = direct_one.z
        error = float(np.abs(result.s[i] - ports.s_matrix(z, 50.0)).max())
        of_z = {word: float(np.abs(one.z[n] - z).max() / np.abs(z).max())
                for word, one in results.items()}
        log("slow reference", f=f, error=error, limit=result.tol + result.error_tables, of_z=of_z,
            seconds=seconds, fills=len(result.fills), passes=result.passes,
            matrices=result.matrices, basis=result.basis, error_sweep=result.error_sweep)
        assert error <= result.tol
        assert of_z["normal"] <= 1e-9 and of_z["high"] <= 1e-9
