"""Rung 6, WP-08b-1: the frequency sweep (AD-125a, AD-125b, AD-126a, AD-153a) and the two splits
of existing code it needs (AD-125, AD-153).

Oracles and tolerances: WP-08b-1 Sec. 6 and the register
entries AD-125a (rel 1e-11), AD-125b (1e-11 of the band), AD-126a (rel 1e-12), AD-153a (the
tolerance given to the sweep); D140.

Circuits (Sec. 6.1 item 2): the loop `sweep._smart` takes a function f -> C, B, Z_dir, so most
tests use coupled resonators instead of a mesh (`Circuit`):
    C(f) = j omega A + Phi/(j omega) + sqrt(f/f_c) R,  B(f) = -j (f_c/f) b,
    Z_dir(f) = -j (f_c/f) X,
A, Phi, R, X real symmetric, A and R positive definite, b real, all turned by one random real
regular matrix T (T^T A T, ..., T^T b), so that C is dense. B is **imaginary**: then Re Z >= 0 and
no singular value of S exceeds 1 (`check_passive`); a real B gives a negative Re Z. One resonator
is A = 1/omega_i, Phi = omega_i, R = 1/Q_i, and b = sqrt(Z_0/Q_ext) couples it to a port of
impedance Z_0 with the external quality factor Q_ext.

Reference: always a direct solve of the exact circuit at the same frequency (`Circuit.s`), never
another run of the loop. The frequencies of a comparison: the output points, 101 points of the band
and points at the loaded resonances of the exact circuit, which the test finds by itself
(`Circuit.loaded`: Newton's method on the bordered determinant, no code of `sweep`).

Seeds: where a test needs a circuit at which a fault shows, the seed was searched with the fault
put into the code by hand; the docstring says what the fault does there.

WP-08l (the matrices in files, frequency-sweep.md Sec. 4a; Sec. 6): `_125a_parked` (the same numbers
with and without files), `_125a_parked_memory`, `_125a_parked_files`, `_125a_work_dir`,
`_153a_all_memory`. The files lie in pytest's temporary folder.

WP-08m (Sec. 4a, D149): `_125a_wsl_folder`, `_125a_wsl_no_answer`, `_125a_files_folder` (where the
files go), `_125a_folder_left` (a folder that cannot be removed). WSL and the two programs of
Windows are stand-ins (`Windows`): nothing is started, on whatever computer the tests run.

WP-08r (Sec. 4c, D180): `_125c_*`, the currents on request; oracles and tolerances: WP-08r Sec. 6
and AD-125c (rel 1e-11). The large boards in the C++ are in tests/native/test_native_sweep.py.

Every accuracy check prints "R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import dataclasses
import errno
import inspect
import math
import os
import pickle
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import tracemalloc
import types
import weakref

import numpy as np
import pytest
import scipy.linalg
import test_mom as M

from pymom import mom, ports, sweep, tables, tl

REL_126A = 1.0e-12
"""AD-126a tolerance (D140 (i))."""
REL_125A = 1.0e-11
"""AD-125a tolerance (D140 (i))."""
BAND_125B = 1.0e-11
"""AD-125b tolerance, relative to the band (D140 (ii))."""
TABLE_RATIO = (0.5, 2.0)
"""`error_tables` against the worst of the perturbed circuits (D140 (v))."""
LIMIT_FACTOR = 1.2
"""`test_AD_153a_limit`: the true error where the tables allow the tolerance, in units of tol
(WP-08b-1 Sec. 6.2)."""
PHASE_ABS = 1.0e-14
"""`test_AD_153a_phase`: theta against the hand calculation (WP-08b-1 Sec. 6.2)."""
HELD_MATRICES = 0.5
"""`test_AD_125a_parked_memory` (i): what a sweep holds while a fill is made, in matrices of 16 N^2
bytes (D148)."""
SWEEP_MATRICES = 4
"""`test_AD_125a_parked_memory` (ii): the peak of a sweep, in matrices of 16 N^2 bytes (D148)."""
REL_SPLIT = 1.0e-12
"""`test_AD_153_split`: the fields that depend on the matrix, Z_dir and B, relative to the largest
printed value of the field; asymmetry and residual, which are rounding errors, at most this (D151,
Q438, Q439)."""
X_ERROR = 5.0e-3
"""AD-125c: the currents of a sweep with tol = 1e-3 against direct solves, relative to the length of
the vector (WP-08r Sec. 6)."""
X_ERROR_ALL = 1.0e-9
"""AD-125c: the currents of "all" against direct solves, relative (WP-08r Sec. 6)."""
REL_AFTER = 1.0e-9
"""`test_AD_125c_after_sweep` (WP-08r Sec. 6)."""
TAU_NONE = 1.0e-13
"""`tau` of a fill without table errors (rounding)."""

SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"
slow = pytest.mark.skipif(not SLOW_REFS, reason="run only with PYMOM_SLOW_TAIL_REFS=1 (make "
                          "slow-refs)")

log = M.log
GHZ = 1.0e9
MM = 1.0e-3
Z0 = 50.0
NARROW = (2.2 * GHZ, 3.2 * GHZ)
WIDE = (1.0 * GHZ, 6.0 * GHZ)
BROAD = (0.2 * GHZ, 6.0 * GHZ)


# ========================================================================= the test circuits


@dataclasses.dataclass(frozen=True)
class Circuit:
    """Coupled resonators (file docstring). errors = (e_A, e_Phi, e_B, e_dir): each matrix times
    1 + e, for the table errors."""

    a: np.ndarray
    phi: np.ndarray
    r: np.ndarray
    b: np.ndarray
    x: np.ndarray
    f_c: float
    near: tuple
    """The unloaded resonances in the band, Hz: the start values of `loaded`."""

    def matrices(self, f, errors=(0.0, 0.0, 0.0, 0.0)):
        """C, B, Z_dir at f (Hz, also complex)."""
        w = 2.0 * math.pi * f
        c = (1j * w * self.a * (1.0 + errors[0]) + self.phi / (1j * w) * (1.0 + errors[1])
             + np.sqrt(f / self.f_c) * self.r)
        scale = -1j * self.f_c / f
        return c, scale * self.b * (1.0 + errors[2]), scale * self.x * (1.0 + errors[3])

    def s(self, f, errors=(0.0, 0.0, 0.0, 0.0), z0=Z0):
        """S by a direct solve of the N x N system: Z = Z_dir - B^T C^-1 B, S = (Z - Z_0)(Z +
        Z_0)^-1."""
        c, b, z_dir = self.matrices(f, errors)
        return s_of(z_dir - b.T @ np.linalg.solve(c, b), z0)

    def loaded(self, z0=Z0):
        """The resonances f_p with Z_0 at the ports: the zeros of det G, G = [[C, B], [B^T, Z_dir +
        Z_0 1]], next to `near`. Newton's method f -> f - 1/tr(G^-1 dG/df), the zeros already found
        divided out."""
        found = []
        unit = np.eye(self.b.shape[1])
        for start in self.near:
            f = complex(start, 1e-6 * start)
            for _ in range(100):
                w = 2.0 * math.pi * f
                c, b, z_dir = self.matrices(f)
                dc = (2j * math.pi * self.a - self.phi / (1j * w * f)
                      + self.r / (2.0 * np.sqrt(f * self.f_c)))
                g = np.block([[c, b], [b.T, z_dir + z0 * unit]])
                dg = np.block([[dc, -b / f], [-b.T / f, -z_dir / f]])
                step = 1.0 / (np.trace(np.linalg.solve(g, dg)) - sum(1.0 / (f - p) for p in found))
                f -= step
                if abs(step) < 1e-14 * abs(f):
                    break
            found.append(f)
        return found


def s_of(z, z0=Z0):
    unit = np.eye(len(z))
    return (z - z0 * unit) @ np.linalg.inv(z + z0 * unit)


def resonators(rng, f_res, q, b, f_c, near, coupling=None, x=20.0):
    """The `Circuit` of resonators at f_res (Hz) with the unloaded quality factors q and the port
    couplings b (N x M, sqrt(Ohm)); coupling: a symmetric N x N matrix added to Phi in units of
    sqrt(omega_i omega_j)."""
    w = 2.0 * math.pi * np.array(f_res, dtype=float)
    n = len(w)
    m = b.shape[1]
    phi = np.diag(w)
    if coupling is not None:
        phi = phi + coupling * np.sqrt(np.outer(w, w))
    q_1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q_2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    turn = q_1 @ np.diag(np.exp(rng.uniform(-0.5, 0.5, n))) @ q_2

    def turned(matrix):
        value = turn.T @ matrix @ turn
        return 0.5 * (value + value.T)

    x_dir = x * (0.9 * np.eye(m) + 0.1 * np.ones((m, m)))
    return Circuit(a=turned(np.diag(1.0 / w)), phi=turned(phi),
                   r=turned(np.diag(1.0 / np.array(q, dtype=float))), b=turn.T @ b, x=x_dir,
                   f_c=f_c, near=tuple(float(f) for f in near))


def background(rng, band, count, ports_count):
    """`count` resonators outside the band, coupled strongly to the ports: (f, Q, b)."""
    low = count // 2
    f_res = np.concatenate([rng.uniform(0.2, 0.7, low) * band[0],
                            rng.uniform(1.4, 4.0, count - low) * band[1]])
    q = 10.0 ** rng.uniform(1.5, 3.0, count)
    b = np.sqrt(Z0 / 10.0 ** rng.uniform(-0.5, 1.0, (count, ports_count)))
    return f_res, q, b * rng.choice([-1.0, 1.0], b.shape)


def filter_circuit(seed, band=NARROW, lines=(1, 5), log_q=(3.0, 5.0), log_ext=(1.3, 3.0), count=8):
    """One to five resonators in the band (unloaded Q 10^log_q, external Q 10^log_ext per port) and
    `count` outside it; two ports."""
    rng = np.random.default_rng(seed)
    inside = int(rng.integers(lines[0], lines[1] + 1))
    f_in = rng.uniform(band[0], band[1], inside)
    q_in = 10.0 ** rng.uniform(*log_q, inside)
    b_in = np.sqrt(Z0 / 10.0 ** rng.uniform(*log_ext, (inside, 2)))
    b_in = b_in * rng.choice([-1.0, 1.0], b_in.shape)
    f_out, q_out, b_out = background(rng, band, count, 2)
    return resonators(rng, np.concatenate([f_in, f_out]), np.concatenate([q_in, q_out]),
                      np.vstack([b_in, b_out]), 0.5 * (band[0] + band[1]), f_in)


def weak_circuit(seed, count=22):
    """One line in NARROW, unloaded Q 1e5 to 1e6, coupled to the two ports 1e-4 to 1e-2 times as
    strongly as the strongest of `count` resonators outside the band."""
    rng = np.random.default_rng(seed)
    f_in = rng.uniform(NARROW[0] + 0.03 * GHZ, NARROW[1] - 0.03 * GHZ, 1)
    q_in = 10.0 ** rng.uniform(5.0, 6.0, 1)
    f_out, q_out, b_out = background(rng, NARROW, count, 2)
    b_in = np.max(np.abs(b_out)) * 10.0 ** rng.uniform(-4.0, -2.0, (1, 2))
    return resonators(rng, np.concatenate([f_in, f_out]), np.concatenate([q_in, q_out]),
                      np.vstack([b_in, b_out]), 2.7 * GHZ, f_in)


def fill_of(circuit, tau=TAU_NONE, errors=None, exhausted=lambda f: False):
    """The function f -> fill that `sweep._smart` takes; errors: f -> (e_A, e_Phi, e_B, e_dir), the
    table errors of that fill; calls recorded in `fill.calls`."""
    def fill(f):
        fill.calls.append(f)
        c, b, z_dir = circuit.matrices(f, *(() if errors is None else (errors(f),)))
        return types.SimpleNamespace(c=c, b=b, z_dir=z_dir, tau=tau, exhausted=exhausted(f))

    fill.calls = []
    return fill


def equal_points(band, count=51):
    return tuple(float(f) for f in np.linspace(band[0], band[1], count))


def line_points(circuit, band, z0=Z0):
    """Points at the loaded resonances of the exact circuit, inside the band."""
    points = set()
    for f_p in circuit.loaded(z0):
        for k in (0.0, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0):
            for f in (f_p.real - k * abs(f_p.imag), f_p.real + k * abs(f_p.imag)):
                if band[0] <= f <= band[1]:
                    points.add(f)
    return sorted(points)


def check_passive(circuit, freqs, z0=Z0):
    """No singular value of S of the exact circuit above 1 (Sec. 6.1 item 2)."""
    for f in freqs:
        assert np.linalg.svd(circuit.s(f, z0=z0), compute_uv=False)[0] <= 1.0 + 1e-12, f


def true_error(circuit, freqs, s, z0=Z0):
    """max |S - S_exact| over freqs, S_exact by direct solves."""
    return max(float(np.max(np.abs(s[i] - circuit.s(f, z0=z0)))) for i, f in enumerate(freqs))


def smart_checked(circuit, band, tol, count=51, z0=Z0, **options):
    """One run of `_smart` with `count` equally spaced output points, 101 more and those at the
    exact loaded resonances (the output points do not steer the fills, `test_AD_153a_output_list`).
    Returns (result, frequencies, true error at all of them)."""
    freqs = sorted(set(equal_points(band, count)) | set(equal_points(band, 101))
                   | set(line_points(circuit, band, z0)))
    check_passive(circuit, freqs, z0)
    result = sweep._smart(fill_of(circuit, **options), freqs, tol, z0)
    assert result.stopped in ("tol", "tables"), result.reported
    return result, freqs, true_error(circuit, freqs, result.s, z0)


def basis_steps(monkeypatch):
    """Records every call of `sweep._basis`: a list of dicts with the space (changed in place by
    later steps), the number of fills, poles and grid as given, those of a new eigenproblem with
    all fills of that moment (`fresh`), the columns of V after the step and its result."""
    steps = []
    basis = sweep._basis

    def recorded(space, poles, grid, tol, z0):
        fresh = sweep._resonances(space, z0)
        step = basis(space, poles, grid, tol, z0)
        steps.append({"space": space, "fills": len(space.fills), "given": (poles, grid),
                      "fresh": fresh, "columns": space.v.shape[1], "step": step})
        return step

    monkeypatch.setattr(sweep, "_basis", recorded)
    return steps


def chebyshev(band, count):
    """`count` (odd) Chebyshev points of the band, its ends included, in the order of the sweep:
    both ends, the middle, the others."""
    middle = 0.5 * (band[0] + band[1])
    points = [middle - 0.5 * (band[1] - band[0]) * math.cos(math.pi * k / (count - 1))
              for k in range(count)]
    points[0], points[-1], points[count // 2] = band[0], band[1], middle
    return [points[0], points[-1], points[count // 2]] + [
        f for k, f in enumerate(points) if k not in (0, count // 2, count - 1)]


def basis_checked(circuit, band, tol, count=13):
    """One basis step `_basis` on fixed fills (13 Chebyshev points: the interpolation error is far
    below tol). Returns (columns of V, true error of S at 51 points and at the exact loaded
    resonances, by direct solves of the exact circuit)."""
    freqs = sorted(set(equal_points(band)) | set(line_points(circuit, band)))
    check_passive(circuit, freqs)
    space = sweep._open_space([sweep._Sample(f, *circuit.matrices(f))
                               for f in chebyshev(band, count)])
    step = sweep._basis(space, (), sweep._grid(*band, ()), tol, Z0)
    assert step.enough
    s = [sweep._point(space.reduced, f, Z0).s for f in freqs]
    return space.v.shape[1], true_error(circuit, freqs, s)


# ============================================================ interpolation (AD-126a), Sec. 3


@pytest.mark.parametrize("n", (3, 5, 8, 12))
def test_AD_126a_polynomial(n):
    """C, B, Z_dir that are polynomials P of degree n - 1 in f **divided by f** (complex
    coefficients, in u = f scaled to [-1, 1] on 1 to 6 GHz) come back from n fills between the
    fills to 1e-12 of the largest entry over the band, all three with the same weights, and their
    derivative P'/f - P/f^2 (used in Sec. 7) likewise, also at a fill; at a fill the fill itself
    and weights of exactly 1 and 0 (`==`). Fills at Chebyshev points in a random order.
    Independent: P and P' by Horner's rule. With the Lagrange polynomials themselves as weights the
    values are off by 2.6e-3 (n = 12) to 0.35 (n = 3)."""
    rng = np.random.default_rng(100 + n)
    lo, hi = WIDE
    shapes = ((6, 6), (6, 2), (2, 2))
    coefficients = [[rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
                     for _ in range(n)] for shape in shapes]

    def exact(k, f, derivative=False):
        u = (2.0 * f - (lo + hi)) / (hi - lo)
        value = np.zeros(shapes[k], dtype=complex)
        slope = np.zeros(shapes[k], dtype=complex)
        for coefficient in reversed(coefficients[k]):
            slope = slope * u + value
            value = value * u + coefficient
        return slope * 2.0 / (hi - lo) / f - value / f**2 if derivative else value / f

    xs = [0.5 * (lo + hi) - 0.5 * (hi - lo) * math.cos(math.pi * k / (n - 1)) for k in range(n)]
    xs = [float(x) for x in rng.permutation(xs)]
    fills = [sweep._Sample(x, *(exact(k, x) for k in range(3))) for x in xs]
    freqs = [float(f) for f in rng.uniform(lo, hi, 40)]
    worst = worst_slope = 0.0
    for k in range(3):
        largest = max(np.max(np.abs(exact(k, f))) for f in freqs)
        steepest = max(np.max(np.abs(exact(k, f, True))) for f in freqs)
        for f in freqs:
            got = sweep._interpolate(fills, f)[k]
            worst = max(worst, float(np.max(np.abs(got - exact(k, f))) / largest))
            slopes = sweep._weight_slopes(xs, f)
            slope = sweep._weighted_sum(slopes, [one[k + 1] for one in fills])
            worst_slope = max(worst_slope,
                              float(np.max(np.abs(slope - exact(k, f, True))) / steepest))
    assert worst <= REL_126A and worst_slope <= REL_126A, (worst, worst_slope)
    for m, one in enumerate(fills):
        got = sweep._interpolate(fills, one.x)
        assert all(np.array_equal(got[k], one[k + 1]) for k in range(3))
        assert sweep._weights(xs, one.x) == [1.0 if k == m else 0.0 for k in range(n)]
        slopes = sweep._weight_slopes(xs, one.x)
        for k in range(3):
            slope = sweep._weighted_sum(slopes, [other[k + 1] for other in fills])
            assert np.max(np.abs(slope - exact(k, one.x, True))) <= REL_126A * max(
                np.max(np.abs(exact(k, f, True))) for f in xs)
    log("test_AD_126a_polynomial", n, rel=worst, slope_rel=worst_slope, tol=REL_126A)


# ====================================================== one factorisation (AD-125a), Sec. 4


@pytest.mark.parametrize("seed", range(6))
def test_AD_125a_residual(seed):
    """Z - Z_V = -R^T C^-1 R, R = B - C V y, for a random complex symmetric C (14 x 14), random
    complex B, Z_dir and a random complex V (5 columns, not orthonormal), Z_V and y from `_reduce`;
    to 1e-11 of max |Z|. An identity, independent of the loop. V is complex: with V^H in place of
    V^T it fails (the difference is then of the size of Z)."""
    rng = np.random.default_rng(seed)

    def draw(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    c = draw(14, 14)
    c = c + c.T
    b, z_dir, v = draw(14, 2), draw(2, 2), draw(14, 5)
    z = z_dir - b.T @ np.linalg.solve(c, b)
    z_v, y = sweep._reduce(v, c, b, z_dir)
    r = b - c @ v @ y
    error = float(np.max(np.abs((z - z_v) + r.T @ np.linalg.solve(c, r))) / np.max(np.abs(z)))
    difference = float(np.max(np.abs(z - z_v)) / np.max(np.abs(z)))
    assert difference > 1e-3  # the identity is not 0 = 0
    assert error <= REL_125A
    log("test_AD_125a_residual", seed, rel=error, difference=difference, tol=REL_125A)


def pair_circuit():
    """Two equal resonators at 2.65 GHz, unloaded Q 5000, coupled to each other by k = 2e-4 and to
    port 1 or port 2 only (Q_ext 2e4), on 16 strongly coupled resonators outside the band."""
    rng = np.random.default_rng(1)
    f_out, q_out, b_out = background(rng, NARROW, 16, 2)
    b_in = np.sqrt(Z0 / 2.0e4) * np.eye(2)
    coupling = np.zeros((18, 18))
    coupling[0, 1] = coupling[1, 0] = 2.0e-4
    return resonators(rng, np.concatenate([[2.65 * GHZ, 2.65 * GHZ], f_out]),
                      np.concatenate([[5.0e3, 5.0e3], q_out]), np.vstack([b_in, b_out]), 2.7 * GHZ,
                      [2.65 * GHZ * (1.0 - 1.0e-4), 2.65 * GHZ * (1.0 + 1.0e-4)],
                      coupling=coupling)


def test_AD_125a_pair():
    """The basis does not stop before a second or a weak resonance is in it (Sec. 4 d): S from one
    basis step on 13 fixed fills within tol = 1e-2 of direct solves of the exact, lossy circuit.
    - two equal resonators, weakly coupled (`pair_circuit`); also through `_smart`, where
      `resonances` holds both;
    - `weak_circuit(118)`: a line coupled to the ports about 1e-3 times as strongly as the
      background. With one block in place of two in a row the step stops too early and S at the
      line is wrong by 1.8. With the count started again after the new grid 18 columns, not 16;
    - `weak_circuit(120)`: with two blocks in a row but without the limit on ||R||/||B|| it stops
      at 8 columns (18 with it), the error is 4.7e-2;
    - `weak_circuit(11)`: without the check on the grid that is formed again at the end of the step
      (now with points at the line) it stops at 10 columns, the error is 0.98.
    The number of columns is pinned: "in a row" means that the count starts again after a block
    that changes S by more; without that, circuits 120 and 11 stop at 16 columns, not 18."""
    tol = 1.0e-2
    columns, error = basis_checked(pair_circuit(), NARROW, tol)
    assert error <= tol and columns == 14
    log("test_AD_125a_pair", "pair, fixed fills", columns=columns, error=error, tol=tol)
    for seed, expected in ((118, 16), (120, 18), (11, 18)):
        columns, error = basis_checked(weak_circuit(seed), NARROW, tol)
        assert error <= tol and columns == expected, (seed, columns, error)
        log("test_AD_125a_pair", seed, columns=columns, error=error, tol=tol)
    circuit = pair_circuit()
    result, _, error = smart_checked(circuit, NARROW, tol)
    assert error <= tol
    exact = circuit.loaded()
    assert len(exact) == 2 and abs(exact[0] - exact[1]) > 0.1 * abs(exact[0].imag)
    for f_p in exact:
        assert min(abs(f_p - p) for p in result.resonances) < 0.01 * abs(f_p.imag)
    log("test_AD_125a_pair", "pair, smart", fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, tol=tol)


def test_AD_125a_pair_end_of_step(monkeypatch):
    """The end of a basis step (Sec. 4 c, d) on `weak_circuit(50)`, tol = 1e-2, 13 Chebyshev fills:
    18 columns, S within tol. On the grid that is formed again the change of S by the **last
    block** is judged, all its columns: without this check, or with the last column of the block
    only, the step ends at 10 columns with an error of 0.30. Each block is the residual where
    ||R||/||B|| is largest: at every block R and the ratios are formed by the test from the exact
    matrices (R = B - C V y; the 13 fills give C to 1e-12 of its largest entry), and none of the 51
    points has a larger ratio. With the smallest residual 23 columns; with that at f_min 18 as
    well, but an error of 7.9e-10 in place of 6.5e-5."""
    tol = 1.0e-2
    circuit = weak_circuit(50)
    add_block, residual = sweep._add_block, sweep._residual
    last, blocks = [], []

    def recorded_residual(space, point):
        last[:] = [point.f]
        return residual(space, point)

    def checked_block(space, rhs):
        if space.v.shape[1]:
            def exact(f):
                c, b, _ = circuit.matrices(f)
                r = b - c @ space.v @ np.linalg.solve(space.v.T @ c @ space.v, space.v.T @ b)
                return r, np.linalg.norm(b)

            r, norm_b = exact(last[0])
            ratio = np.linalg.norm(rhs) / norm_b
            assert np.linalg.norm(rhs - r) <= 1e-6 * norm_b
            others = [np.linalg.norm(one) / norm for one, norm in map(exact, equal_points(NARROW))]
            assert ratio >= max(others) - 1e-6
            blocks.append((ratio, others[0]))
        return add_block(space, rhs)

    monkeypatch.setattr(sweep, "_residual", recorded_residual)
    monkeypatch.setattr(sweep, "_add_block", checked_block)
    columns, error = basis_checked(circuit, NARROW, tol)
    assert columns == 18 and error <= tol, (columns, error)
    assert len(blocks) == 8 and any(ratio > 2.0 * at_f_min for ratio, at_f_min in blocks)
    log("test_AD_125a_pair_end_of_step", 50, columns=columns, error=error, tol=tol)


def two_port_circuit(seed):
    """Port 1 sees one resonator outside the band and nothing else, port 2 the 21 others outside it
    and a weakly coupled line in NARROW: C_0^-1 B holds the whole answer of port 1."""
    rng = np.random.default_rng(seed)
    f_in = rng.uniform(NARROW[0] + 0.03 * GHZ, NARROW[1] - 0.03 * GHZ, 1)
    q_in = 10.0 ** rng.uniform(5.0, 6.0, 1)
    f_out, q_out, b_out = background(rng, NARROW, 22, 2)
    b_out[:, 0] = 0.0
    b_out[0] = [5.0, 0.0]
    b_in = np.array([[0.0, np.max(np.abs(b_out)) * 10.0 ** rng.uniform(-3.0, -1.5)]])
    return resonators(rng, np.concatenate([f_in, f_out]), np.concatenate([q_in, q_out]),
                      np.vstack([b_in, b_out]), 2.7 * GHZ, f_in)


def test_AD_125a_pair_second_port():
    """||R||/||B|| is taken over all ports (Sec. 4 c): `two_port_circuit(156)`, where the column of
    R of port 1 is zero up to rounding at every frequency and that of port 2 is not. The ratio of
    `_residual` against the Frobenius norms of the exact R and B (1e-6 of ||B||, 13 fills), and S of
    one basis step within tol = 1e-2; with the first port alone it stops at 10 columns, not 23, and
    the error is 0.56."""
    tol = 1.0e-2
    circuit = two_port_circuit(156)
    space = sweep._open_space([sweep._Sample(f, *circuit.matrices(f))
                               for f in chebyshev(NARROW, 13)])
    largest = 0.0
    for f in equal_points(NARROW, 21):
        c, b, _ = circuit.matrices(f)
        exact = b - c @ space.v @ np.linalg.solve(space.v.T @ c @ space.v, space.v.T @ b)
        r, ratio = sweep._residual(space, sweep._point(space.reduced, f, Z0))
        norm_b = np.linalg.norm(b)
        assert np.linalg.norm(r[:, 0]) <= 1e-6 * norm_b
        assert abs(ratio - np.linalg.norm(exact) / norm_b) <= 1e-6
        largest = max(largest, ratio)
    assert largest > 0.1
    columns, error = basis_checked(circuit, NARROW, tol)
    assert columns == 23 and error <= tol, (columns, error)
    log("test_AD_125a_pair_second_port", 156, columns=columns, error=error, tol=tol,
        largest_ratio=float(largest))


def test_AD_125a_kept_basis(monkeypatch):
    """V is kept from fill to fill, and what belongs to it is extended for **all** fills (Sec. 4 a):
    `filter_circuit(11, count=30)` on 0.2 to 6 GHz, N = 31, tol = 1e-4, 6 fills, where V still
    grows at the fourth fill and later (18, 22, 26, 30 columns). After the last fill, for every
    fill, C(x_m) V, H_m = V^T C(x_m) V and q_m = V^T B(x_m) against products of V with the exact
    matrices (1e-12 of the largest entry); V orthonormal.
    The step after a fill starts on the resonances and the grid of a new eigenproblem with that
    fill (`==`, Sec. 4 d, 5), which is another grid than that of the step before; the first step
    on the 51 points."""
    steps = basis_steps(monkeypatch)
    circuit = filter_circuit(11, BROAD, count=30)
    result, _, error = smart_checked(circuit, BROAD, 1.0e-4)
    assert error <= 1.0e-4 and len(steps) == len(result.fills) - 2
    columns = [one["columns"] for one in steps]
    assert [one["fills"] for one in steps] == list(range(3, len(result.fills) + 1))
    assert columns[-1] > columns[2] > columns[1] > columns[0]  # at the fourth fill and later
    assert steps[0]["given"] == ((), equal_points(BROAD))
    for before, one in zip(steps, steps[1:]):
        assert one["given"] == one["fresh"]
        assert one["given"][1] != before["step"].grid
    space = steps[-1]["space"]
    v = space.v
    assert v.shape == (31, result.basis)
    assert np.max(np.abs(v.conj().T @ v - np.eye(result.basis))) < REL_126A
    worst = 0.0
    assert len(space.products) == len(space.reduced) == len(result.fills)
    for x, product, reduced in zip(result.fills, space.products, space.reduced):
        c, b, z_dir = circuit.matrices(x)
        assert reduced.x == x and np.array_equal(reduced.z_dir, z_dir)
        for got, exact in ((product, c @ v), (reduced.c, v.T @ c @ v), (reduced.b, v.T @ b)):
            assert got.shape == exact.shape
            worst = max(worst, float(np.max(np.abs(got - exact)) / np.max(np.abs(exact))))
    assert worst <= REL_126A
    log("test_AD_125a_kept_basis", 11, rel=worst, tol=REL_126A, columns=columns,
        fills=len(result.fills), error=error, error_sweep=result.error_sweep)


def test_AD_125a_one_factorisation(monkeypatch):
    """One factorisation for the whole sweep, of C at the band middle, whatever the number of fills
    (Sec. 4 a); `back_substitutions` is the number of right-hand sides solved with it, `basis` at
    most that, `condition` and `residual` those of these solves. Counted at `mom._factorise` and
    `mom._back_substitute`."""
    circuit = filter_circuit(5)
    factorised, columns, residuals = [], [], []
    factorise, back_substitute = mom._factorise, mom._back_substitute

    def counted_factorise(c):
        result = factorise(c)
        factorised.append((c, result[2]))
        return result

    def counted_back_substitute(c, lu, piv, rhs):
        result = back_substitute(c, lu, piv, rhs)
        columns.append(rhs.shape[1])
        residuals.append(result[1])
        return result

    monkeypatch.setattr(mom, "_factorise", counted_factorise)
    monkeypatch.setattr(mom, "_back_substitute", counted_back_substitute)
    result = sweep._smart(fill_of(circuit), equal_points(NARROW), 1.0e-3, Z0)
    assert len(result.fills) >= 5 and len(factorised) == 1
    middle = 0.5 * (NARROW[0] + NARROW[1])
    assert np.array_equal(factorised[0][0], circuit.matrices(middle)[0])
    assert result.back_substitutions == sum(columns) >= result.basis > 2
    assert result.condition == factorised[0][1] and result.residual == max(residuals)


# ================================================== resonances and grid (AD-125b), Sec. 5


def matched(expected, got):
    """The largest distance between the expected and the found frequencies, each found one used
    once."""
    rest = list(got)
    worst = 0.0
    for f_p in expected:
        nearest = min(rest, key=lambda p: abs(p - f_p))
        worst = max(worst, abs(nearest - f_p))
        rest.remove(nearest)
    return worst


@pytest.mark.parametrize("n", (5, 9, 16))
def test_AD_125b_known(n):
    """G(f) = T^T diag(g_i(f)) T, T a random regular complex matrix (14 x 14), g_i a cubic with one
    zero f_i in or near the band and two far outside: one f_i of a half width of 5e-6 of the band
    (1e-5 of it wide), a pair 1e-4 of the band apart, one exactly double, one on a fill, one of a
    half width of 0.09 of the band. `_poles` from n Chebyshev fills gives exactly these, within
    1e-11 of the band; not the ones outside the band, not the one of a half width of 0.2 of the
    band, and none at infinity (the form has at least 28 there). Independent (the f_i are given)."""
    rng = np.random.default_rng(n)
    lo, hi = NARROW
    band = hi - lo
    xs = chebyshev(NARROW, n if n % 2 else n + 1)[:n]
    inside = [lo + 0.3137 * band + 5e-6j * band, lo + 0.7 * band + 1e-3j * band,
              lo + 0.7001 * band + 1e-3j * band, lo + 0.55 * band + 2e-3j * band,
              lo + 0.55 * band + 2e-3j * band, complex(xs[3]), lo + 0.42 * band + 0.09j * band]
    outside = [lo - 0.02 * band + 1e-3j * band, hi + 0.01 * band + 1e-3j * band,
               lo + 0.5 * band + 0.2j * band, lo - 0.3 * band + 1e-2j * band,
               hi + 0.4 * band + 0j, lo + 0.6 * band - 0.15j * band, hi + 0.2 * band + 0j]
    size = len(inside + outside)
    far = rng.uniform(1.5, 3.0, (size, 2)) * rng.choice([-1.0, 1.0], (size, 2)) * band
    draw = rng.standard_normal((2, size, size))
    q_1, _ = np.linalg.qr(draw[0] + 1j * draw[1])
    turn = q_1 @ np.diag(np.exp(rng.uniform(-0.5, 0.5, size)))

    def g(f):
        return turn.T @ np.diag([(f - f_i) * (f - lo - far[i, 0]) * (f - lo - far[i, 1]) / band**3
                                 for i, f_i in enumerate(inside + outside)]) @ turn

    got = sweep._poles(xs, [g(x) for x in xs])
    assert len(got) == len(inside), got
    worst = matched(inside, got) / band
    assert worst <= BAND_125B
    log("test_AD_125b_known", n, error_of_band=worst, tol=BAND_125B)


def test_AD_125b_known_loaded():
    """A one-port with one resonator, linear in f, so that three fills give it exactly:
    c(f) = j (f - f_0)/D + r, b = -j beta, Z_dir = -j X; with four other modes that no port sees,
    turned by a random regular matrix. With Z_0 at the port the resonance is where c (Z_dir + Z_0)
    - b^2 = 0:  f_p = f_0 + j D (r + beta^2/(Z_0 - j X)),  far from the zero f_0 + j D r of c
    (open port). `resonances` of `_smart` holds f_p alone, within 1e-11 of the band. Independent."""
    rng = np.random.default_rng(5)
    f_0, d, r, beta, x = 2.61 * GHZ, 1.0 * GHZ, 1.0e-4, 0.3, 20.0
    turn, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    turn = turn @ np.diag(np.exp(rng.uniform(-0.5, 0.5, 5)))
    b = turn.T @ np.array([[-1j * beta], [0.0], [0.0], [0.0], [0.0]])

    def fill(f):
        modes = [1j * (f - f_0) / d + r] + [k + 1j * (k + f / GHZ) for k in (1.0, 2.0, 3.0, 4.0)]
        return types.SimpleNamespace(c=turn.T @ np.diag(modes) @ turn, b=b,
                                     z_dir=np.array([[-1j * x]]), tau=TAU_NONE, exhausted=False)

    f_out = equal_points(NARROW)
    result = sweep._smart(fill, f_out, 1.0e-3, Z0)
    loaded = f_0 + 1j * d * (r + beta**2 / (Z0 - 1j * x))
    assert len(result.resonances) == 1, result.resonances
    error = abs(result.resonances[0] - loaded) / (NARROW[1] - NARROW[0])
    assert error <= BAND_125B
    for i, f in enumerate(f_out):  # S = (Z - Z_0)/(Z + Z_0), Z = Z_dir - b^2/c, passive
        z = -1j * x + beta**2 / (1j * (f - f_0) / d + r)
        assert abs(result.s[i, 0, 0] - (z - Z0) / (z + Z0)) <= 1.0e-3
        assert abs((z - Z0) / (z + Z0)) <= 1.0 + 1e-12
    log("test_AD_125b_known_loaded", "one-port", error_of_band=error, tol=BAND_125B,
        open_port=abs(f_0 + 1j * d * r - loaded) / (NARROW[1] - NARROW[0]))


@pytest.mark.parametrize("f_0, r, beta, x, count", (
    (0.5 * GHZ, 1.0e-4, 0.3, 20.0, 1), (2.6 * GHZ, 1.0e-4, 0.3, 20.0, 1),
    (4.5 * GHZ, 1.0e-2, 2.0, 3.0, 1), (4.5 * GHZ, 1.0e-2, 4.0, 20.0, 0)))
def test_AD_125b_known_wide(f_0, r, beta, x, count):
    """The resonances are those of f G(f), at the right place on a band of 30:1 (0.2 to 6 GHz),
    where 1/f is far from a polynomial. A one-port with one resonator: c(f) = j (f/f_0 - f_0/f) +
    r, b = -j beta f_0/f, Z_dir = -j X f_0/f, with four modes no port sees (their zeros at Re f <
    0), turned by a random regular matrix. f times each is a polynomial of degree 2 at most, so
    three fills give it exactly. With Z_0 at the port the resonances are the zeros of the cubic
        f^2 [c (Z_dir + Z_0) - b^2] = (j f^2/f_0 + r f - j f_0)(Z_0 f - j X f_0) + beta^2 f_0^2
    (`numpy.roots`; independent). `_resonances` on a `_Space` of three fills, and `resonances` of
    `_smart` with its five or more, hold those with Re f in the band and |Im f| below 0.1 of the
    band, `count` of them (the last circuit is loaded too strongly: none), and no other, within
    1e-11 of the band. From three G_m in place of x_m G_m the three lines are wrong by 6 to 21 % of
    the band (0.500 GHz becomes 0.875), and the last circuit gets one at 3.31 GHz."""
    lo, hi = BROAD
    band = hi - lo
    rng = np.random.default_rng(5)
    turn, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    turn = turn @ np.diag(np.exp(rng.uniform(-0.5, 0.5, 5)))

    def port(f):
        """c, b, Z_dir of the resonator and its port."""
        return 1j * (f / f_0 - f_0 / f) + r, -1j * beta * f_0 / f, -1j * x * f_0 / f

    def fill(f):
        c, b, z_dir = port(f)
        modes = [c] + [k * (1.0 + 1j * (1.0 + f / GHZ + GHZ / f)) for k in (1.0, 2.0, 3.0, 4.0)]
        return types.SimpleNamespace(c=turn.T @ np.diag(modes) @ turn,
                                     b=turn.T @ np.array([[b], [0.0], [0.0], [0.0], [0.0]]),
                                     z_dir=np.array([[z_dir]]), tau=TAU_NONE, exhausted=False)

    cubic = np.polymul([1j / f_0, r, -1j * f_0], [Z0, -1j * x * f_0])
    exact = [f_p for f_p in np.roots(np.polyadd(cubic, [beta**2 * f_0**2]))
             if lo <= f_p.real <= hi and abs(f_p.imag) < 0.1 * band]
    assert len(exact) == count
    first = [sweep._checked_sample(f, fill(f)) for f in (lo, hi, 0.5 * (lo + hi))]
    found, _ = sweep._resonances(sweep._open_space(first), Z0)
    f_out = equal_points(BROAD)
    result = sweep._smart(fill, f_out, 1.0e-3, Z0)
    assert result.stopped == "tol" and len(result.fills) >= 5
    worst = 0.0
    for got in (found, result.resonances):
        assert len(got) == count, (got, exact)
        worst = max(worst, matched(exact, got) / band)
    assert worst <= BAND_125B, worst
    for i, f in enumerate(f_out):
        c, b, z_dir = port(f)
        z = z_dir - b**2 / c
        assert abs(result.s[i, 0, 0] - (z - Z0) / (z + Z0)) <= 1.0e-3
        assert abs((z - Z0) / (z + Z0)) <= 1.0 + 1e-12
    log("test_AD_125b_known_wide", f"{f_0 / GHZ:g} GHz, beta {beta:g}", error_of_band=worst,
        fills=len(result.fills), tol=BAND_125B, resonances=[str(f_p) for f_p in exact])


def generalised(xs, g):
    """The resonances kept by Sec. 5 from the generalised eigenproblem with y, size (n + 1) s: the
    code of the sweep until D170, the oracle of the shifted form."""
    f_min, f_max = min(xs), max(xs)
    band = f_max - f_min
    t = [((x - f_min) - (f_max - x)) / band for x in xs]
    n, s = len(xs), len(g[0])
    w = [1.0 / math.prod(t[m] - t[k] for k in range(n) if k != m) for m in range(n)]
    w_scale = max(abs(one) for one in w)
    g_scale = max(float(np.max(np.abs(one))) for one in g)
    a = np.zeros(((n + 1) * s, (n + 1) * s), dtype=complex)
    e = np.zeros_like(a)
    for m in range(n):
        block = slice(m * s, (m + 1) * s)
        a[block, block] = t[m] * np.eye(s)
        a[block, n * s:] = (w[m] / w_scale) * np.eye(s)
        a[n * s:, block] = g[m] / g_scale
        e[block, block] = np.eye(s)
    alpha, beta = scipy.linalg.eig(a, e, right=False, homogeneous_eigvals=True)
    kept = []
    for alpha_p, beta_p in zip(alpha, beta):
        if abs(beta_p) > 1.0e-9 * abs(alpha_p):
            f_p = 0.5 * (f_min + f_max) + 0.5 * band * complex(alpha_p / beta_p)
            if f_min <= f_p.real <= f_max and abs(f_p.imag) < 0.1 * band:
                kept.append(f_p)
    return tuple(sorted(kept, key=lambda f_p: (f_p.real, f_p.imag)))


def cubics(seed, band, zeros):
    """The function f -> T^T diag(g_i(f)) T of `test_AD_125b_known`: g_i a cubic with the zero
    zeros[i] and two far outside the band, T random."""
    rng = np.random.default_rng(seed)
    lo, hi = band
    size = len(zeros)
    far = rng.uniform(1.5, 3.0, (size, 2)) * rng.choice([-1.0, 1.0], (size, 2)) * (hi - lo)
    draw = rng.standard_normal((2, size, size))
    q_1, _ = np.linalg.qr(draw[0] + 1j * draw[1])
    turn = q_1 @ np.diag(np.exp(rng.uniform(-0.5, 0.5, size)))

    def g(f):
        return turn.T @ np.diag([(f - f_i) * (f - lo - a) * (f - lo - b) / (hi - lo)**3
                                 for f_i, (a, b) in zip(zeros, far)]) @ turn

    return g


def zeros_of(seed, band):
    """(five zeros inside the band with half widths of 1e-5 to 1e-2 of it, three that are not kept:
    two outside, one too wide)."""
    rng = np.random.default_rng([seed, 1])
    lo, hi = band
    inside = [complex(lo + (hi - lo) * place, (hi - lo) * 10.0**width)
              for place, width in zip(rng.uniform(0.05, 0.95, 5), rng.uniform(-5.0, -2.0, 5))]
    return inside, [lo - 0.1 * (hi - lo) + 1e-3j * (hi - lo), hi + 0.05 * (hi - lo) + 0j,
                    lo + 0.4 * (hi - lo) + 0.15j * (hi - lo)]


def forms_used(monkeypatch):
    """The names of the forms that `sweep._poles` solves, in the order of the calls."""
    used = []
    for name in ("_poles_shifted", "_poles_bordered"):
        def recorded(t, v, g, name=name, form=getattr(sweep, name)):
            used.append(name)
            return form(t, v, g)

        monkeypatch.setattr(sweep, name, recorded)
    return used


@pytest.mark.parametrize("n", (5, 9, 16, 24))
def test_AD_125b_shifted(monkeypatch, n):
    """The ordinary eigenproblem of size n (r + M) (Sec. 5, D170) on spread fills.
    Independent: `cubics` with eight known zeros, five of them kept: exactly these, within 1e-11 of
    the band. Against the generalised form (`generalised`) with the bordered matrices of a filter
    (`filter_circuit`, five lines at most) at n fills: the same number, each within 1e-6 of its half
    width. That a resonance is wrong by sigma when the shift is not taken back is 0.125 of the
    band."""
    used = forms_used(monkeypatch)
    lo, hi = NARROW
    xs = chebyshev(NARROW, n if n % 2 else n + 1)[:n]
    inside, others = zeros_of(n, NARROW)
    g = cubics(n, NARROW, inside + others)
    got = sweep._poles(xs, [g(x) for x in xs])
    assert len(got) == len(inside), got
    known = matched(inside, got) / (hi - lo)
    assert known <= BAND_125B, known

    circuit = filter_circuit(n)
    bordered = []
    for x in xs:
        c, b, z_dir = circuit.matrices(x)
        bordered.append(x * np.block([[c, b], [b.T, z_dir + Z0 * np.eye(2)]]))
    got, expected = sweep._poles(xs, bordered), generalised(xs, bordered)
    assert len(got) == len(expected) >= 1
    worst = max(abs(one - other) / abs(other.imag) for one, other in zip(got, expected))
    assert worst <= 1.0e-6, worst
    assert used == ["_poles_shifted"] * 2
    log("test_AD_125b_shifted", n, error_of_band=known, tol=BAND_125B, of_half_width=worst)


def test_AD_125b_close_fills(monkeypatch):
    """Nine fills, four of them close together (Sec. 5, Q489; `cubics` with known zeros, five turns
    each): 0.005 of the band apart, and at a distance that gives an amplification just above
    POLE_AMPLIFICATION, exactly the zeros of the generalised form; just below it the shifted form,
    within 1e-10 of the band of the known zeros (one double, one pair 1e-4 of the band apart). The
    amplification is computed here from the formula of Sec. 5. Just below the limit the error
    depends on the zeros and on the place of the four fills: other sets gave up to 8e-10
    (sessions/spec-issues.md, WP-10c-2-1)."""
    used = forms_used(monkeypatch)
    lo, hi = NARROW
    places = [0.3137 + 5e-6j, 0.7 + 1e-3j, 0.7001 + 1e-3j, 0.55 + 2e-3j, 0.55 + 2e-3j, 0.9 + 0j,
              0.42 + 0.09j]
    inside = [lo + place * (hi - lo) for place in places]
    others = zeros_of(0, NARROW)[1]

    def fills(distance):
        spread = [0.5 - 0.5 * math.cos(math.pi * k / 4) for k in range(5)]
        t = [2.0 * place - 1.0 for place in spread + [0.61 + k * distance for k in range(4)]]
        terms = [1.0 / math.prod(a - b for b in t if b != a) / (a + 0.25j) for a in t]
        return ([0.5 * (lo + hi) + 0.5 * a * (hi - lo) for a in t],
                sum(abs(term) for term in terms) / abs(sum(terms)))

    worst = 0.0
    for distance, low, high in ((0.005, 1.0e4, 1.0e6), (0.0233, 1000.0, 1050.0),
                                (0.0238, 950.0, 1000.0)):
        xs, amplification = fills(distance)
        assert low < amplification < high, amplification
        for seed in range(5):
            g = cubics(seed, NARROW, inside + others)
            values = [g(x) for x in xs]
            used.clear()
            got = sweep._poles(xs, values)
            if amplification > 1000.0:
                assert used == ["_poles_bordered"] and got == generalised(xs, values)
            else:
                assert used == ["_poles_shifted"] and len(got) == len(inside)
                worst = max(worst, matched(inside, got) / (hi - lo))
    assert 0.0 < worst <= 1.0e-10, worst
    log("test_AD_125b_close_fills", "just below", error_of_band=worst, tol=1.0e-10)


def test_AD_125b_known_grid():
    """The grid of Sec. 5 written out: 51 equally spaced points, ends included, and Re f_p +- k
    |Im f_p|, k = 0, 1/4, 1/2, 1, 3/2, 5/2, 4, 7, inside the band; sorted, equal ones once.
    Definition check."""
    lo, hi = 1.0, 2.0
    expected = set(np.linspace(1.0, 2.0, 51))
    for centre, width in ((1.501, 0.001), (1.998, 0.002), (1.25, 0.03125)):
        for k in (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0):
            for f in (centre - k * width, centre + k * width):
                if lo <= f <= hi:
                    expected.add(f)
    got = sweep._grid(lo, hi, (complex(1.501, 0.001), complex(1.998, -0.002),
                               complex(1.25, 0.03125)))
    assert got == tuple(sorted(expected))
    assert got[0] == lo and got[-1] == hi


# ================================================= the loop (AD-153a), Sec. 5 to 7


def narrow_circuit(seed, b_line):
    """One line at 2.91 GHz, half way between two of 51 points on 2.2 to 3.2 GHz (step 20 MHz), of
    unloaded Q 10^4, coupled by b_line (sqrt(Ohm)) to both ports, on 10 resonators outside the
    band. b_line sets its loaded width."""
    rng = np.random.default_rng(seed)
    f_out, q_out, b_out = background(rng, NARROW, 10, 2)
    return resonators(rng, np.concatenate([[2.91 * GHZ], f_out]), np.concatenate([[1.0e4], q_out]),
                      np.vstack([[[b_line, b_line]], b_out]), 2.7 * GHZ, [2.91 * GHZ])


@pytest.mark.parametrize("name", ("tenth-of-the-step", "narrower", "loaded", "broad-5",
                                  "broad-52"))
def test_AD_153a_narrow_line(name):
    """A line that the output points do not show is found, S right on it (`smart_checked`: 51
    equally spaced points, 101 others and the points at the exact loaded resonances, direct
    solves), and every resonance is at its place.
    - tenth-of-the-step: a line 2 MHz wide half way between two of 51 output points 20 MHz apart;
    - narrower: the same with 0.4 MHz;
    - loaded: `filter_circuit(29)` on 1 to 6 GHz, the loaded Q of the five lines 10 to 170 times
      below the unloaded Q: with the resonances of the open ports (zeros of det H) in place of the
      loaded ones the half widths are wrong by a factor of 10 and more.
    S of these three would be right with the 51 equal points alone (error below 0.06 tol). In the
    next two the points at the resonances decide:
    - broad-5: `filter_circuit(5)` on 0.2 to 6 GHz. Without the grid points at the resonances the
      sweep stops at 6 fills in place of 9, with an error of 10 tol;
    - broad-52: `filter_circuit(52)` on 0.2 to 6 GHz. Without them, and also with those at the
      resonances of the open ports, 7 fills in place of 8 and an error of 25 tol."""
    tol = 1.0e-4
    if name == "loaded":
        circuit, band = filter_circuit(29, WIDE), WIDE
    elif name.startswith("broad"):
        circuit, band = filter_circuit(int(name.split("-")[1]), BROAD), BROAD
    else:
        circuit = narrow_circuit(*((3, 0.22) if name == "tenth-of-the-step" else (1, 0.1212)))
        band = NARROW
    result, _, error = smart_checked(circuit, band, tol)
    exact = [f_p for f_p in circuit.loaded() if band[0] <= f_p.real <= band[1]]
    if band == NARROW:
        width = 2.0 * exact[0].imag / 20.0e6
        assert len(exact) == 1 and (0.09 < width < 0.11 if name == "tenth-of-the-step" else
                                    width < 0.03)
        assert abs(math.remainder(exact[0].real - 2.91 * GHZ, 20.0e6)) < 0.05 * 20.0e6
        assert len(result.fills) <= 10
    for f_p in exact:
        assert min(abs(f_p - p) for p in result.resonances) < 0.05 * abs(f_p.imag), f_p
    assert error <= tol
    log("test_AD_153a_narrow_line", name, fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, tol=tol, q_loaded=[f.real / (2 * f.imag) for f in exact])


@pytest.mark.parametrize("seed, count", [*((seed, 8) for seed in range(1, 13)), (6, 30), (11, 30),
                                         (14, 30)])
def test_AD_153a_tolerance(seed, count, monkeypatch):
    """Twelve circuits (`filter_circuit`, 2.2 to 3.2 GHz, N 9 to 13) and three of N 31 to 33 at tol
    = 1e-2, 1e-3, 1e-4: the true error at the output points, 101 others and the points at the exact
    loaded resonances is at most tol and at most `error_sweep`; `history` ends at the first two
    rows in a row below the limit (tol here: the fills have no table error). In the three large
    ones V still grows at the fourth fill or later (in the small ones it is soon complete)."""
    circuit = filter_circuit(seed, count=count)
    steps = basis_steps(monkeypatch)
    fills = []
    for tol in (1.0e-2, 1.0e-3, 1.0e-4):
        steps.clear()
        result, _, error = smart_checked(circuit, NARROW, tol)
        if count == 30:
            assert len(circuit.a) >= 30
            assert steps[0]["fills"] == 3 and steps[-1]["columns"] > steps[0]["columns"]
        assert result.stopped == "tol"
        assert error <= tol and error <= result.error_sweep, (error, result.error_sweep)
        assert result.error_sweep >= max(result.history[-2:]) + 0.1 * tol
        assert len(result.history) == len(result.fills) - 3 >= 2
        below = [row < tol for row in result.history]
        assert below[-1] and below[-2] and not any(
            one and two for one, two in zip(below[:-2], below[1:-1]))
        fills.append(len(result.fills))
        log("test_AD_153a_tolerance", f"{seed}, N {len(circuit.a)}, {tol:g}",
            fills=len(result.fills), error=error, error_sweep=result.error_sweep, tol=tol,
            history=result.history, columns=[one["columns"] for one in steps])
    assert fills[0] <= fills[1] <= fills[2] <= 10


def test_AD_153a_tolerance_in_a_row():
    """Two fills **in a row** (Sec. 6 c): `filter_circuit(5)` on 0.2 to 6 GHz, tol = 2.5e-3. The
    fifth fill changes S by less than tol (1.9e-3), the sixth by more (3.7e-3); the count starts
    again and the sweep makes 8 fills. Without the new start it stops at 7, and after the first
    fill below tol at 5, with an error of 1.5 tol."""
    tol = 2.5e-3
    result, _, error = smart_checked(filter_circuit(5, BROAD), BROAD, tol)
    below = [row < tol for row in result.history]
    assert any(one and not two for one, two in zip(below, below[1:]))
    assert below[-2:] == [True, True] and len(result.fills) == 8
    assert error <= tol
    log("test_AD_153a_tolerance_in_a_row", 5, fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, tol=tol, history=result.history)


def test_AD_153a_tolerance_z0(monkeypatch):
    """The loop with Z_0 = 75 at the ports, `filter_circuit(4)`, tol = 1e-3, tau = 1e-7: S against
    direct solves with 75, `resonances` against the exact ones loaded by 75 (those with 50 are
    more than 0.1 half widths away), `error_tables` against the perturbed circuits (0.5 to 2, D140
    (v)) and `==` the largest `_table_error` of the last grid with 75."""
    tau, tol, z0 = 1.0e-7, 1.0e-3, 75.0
    circuit = filter_circuit(4)
    steps = basis_steps(monkeypatch)
    result, freqs, error = smart_checked(circuit, NARROW, tol, z0=z0, tau=tau)
    assert error <= tol and error <= result.error_sweep + result.error_tables
    exact = [f_p for f_p in circuit.loaded(z0) if NARROW[0] <= f_p.real <= NARROW[1]
             and abs(f_p.imag) < 0.09 * (NARROW[1] - NARROW[0])]
    assert exact
    for f_p in exact:
        assert min(abs(f_p - p) for p in result.resonances) < 0.01 * abs(f_p.imag)
        assert min(abs(f_p - p) for p in circuit.loaded(50.0)) > 0.1 * abs(f_p.imag)
    worst = 0.0
    for signs in ((a, p, b, b) for a in (-tau, tau) for p in (-tau, tau) for b in (-tau, tau)):
        worst = max(worst, max(float(np.max(np.abs(circuit.s(f, signs, z0) - circuit.s(f, z0=z0))))
                               for f in freqs))
    assert TABLE_RATIO[0] <= result.error_tables / worst <= TABLE_RATIO[1]
    last = steps[-1]
    assert result.error_tables == max(sweep._table_error(last["space"].reduced, one, tau, z0)
                                      for one in last["step"].points)
    log("test_AD_153a_tolerance_z0", 4, fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, error_tables=result.error_tables, tol=tol,
        ratio=result.error_tables / worst)


def wide_band_text(result, ratio):
    """The text of Sec. 6 c on a band of f_max/f_min = ratio."""
    return (f"error_sweep = {result.error_sweep:.3g} can be too low by a factor of up to about 6 "
            f"at narrow resonances: f_max/f_min = {ratio} is above WIDE_BAND = 10 "
            "(frequency-sweep.md Sec. 6 c)")


@pytest.mark.parametrize("band, ratio", ((NARROW, None), ((0.6 * GHZ, 6.0 * GHZ), None),
                                         ((0.59 * GHZ, 6.0 * GHZ), "10.2"), (BROAD, "30")))
def test_AD_153a_tolerance_wide_band(band, ratio):
    """On a band wider than WIDE_BAND = 10 : 1 `reported` says that `error_sweep` can be too low by
    a factor of up to about 6 at narrow resonances (Sec. 6 c, Q462); not at 10 : 1 or below."""
    assert sweep.WIDE_BAND == 10
    result, _, error = smart_checked(filter_circuit(3, band, lines=(1, 1)), band, 1.0e-3)
    assert error <= 1.0e-3 and result.error_sweep <= 1.0e-3
    assert result.reported == (() if ratio is None else (wide_band_text(result, ratio),))


@pytest.mark.parametrize("seed", range(1, 7))
@pytest.mark.parametrize("band", (WIDE, BROAD), ids=("1-6", "0.2-6"))
def test_AD_153a_wide(band, seed):
    """Wide bands (D161): `filter_circuit(1 ... 6)` on 1 to 6 GHz and on 0.2 to 6 GHz, tol = 1e-3:
    the true error (direct solves, also at the exact loaded resonances) is at most tol and at most
    `error_sweep`, with at most 10 fills; nothing in `reported` at 6 : 1, the text on wide bands
    alone at 30 : 1."""
    tol = 1.0e-3
    result, _, error = smart_checked(filter_circuit(seed, band), band, tol)
    assert result.stopped == "tol" and len(result.fills) <= 10
    assert error <= tol and error <= result.error_sweep, (error, result.error_sweep)
    assert result.reported == (() if band == WIDE else (wide_band_text(result, "30"),))
    log("test_AD_153a_wide", f"{band[0] / GHZ:g} to 6 GHz, {seed}", fills=len(result.fills),
        error=error, error_sweep=result.error_sweep, tol=tol)


def own_interpolant(circuit, xs, f):
    """S at f from the matrices of the circuit, f times each interpolated by the polynomial through
    the fills xs, its weights from a Vandermonde system in u (f scaled to [-1, 1]); a direct
    solve."""
    def u(value):
        return (2.0 * value - sum(NARROW)) / (NARROW[1] - NARROW[0])

    powers = np.array([[u(x) ** k for x in xs] for k in range(len(xs))])
    weights = np.linalg.solve(powers, np.array([u(f) ** k for k in range(len(xs))]))
    c, b, z_dir = (sum(w * x * one for w, x, one in zip(weights, xs, matrices)) / f
                   for matrices in zip(*(circuit.matrices(x) for x in xs)))
    return s_of(z_dir - b.T @ np.linalg.solve(c, b))


def test_AD_153a_tolerance_order():
    """The order of the fills (Sec. 6 a, d) written out by the test: f_min, f_max, the middle, then
    the grid point with the largest D(f) |f - x_newest|, D the change of S by the newest fill.
    Three resonators outside the band, one port: no resonance in the band, so the grid is the 51
    points, and a basis of 3 columns is complete, so S of the loop is S of the interpolated 3 x 3
    matrices, which the test forms by itself. In at least one step the largest D alone is another
    point. tol = 1e-7: 7 fills, the changes 1e-5 to 1e-9; below that rounding chooses the point."""
    rng = np.random.default_rng(8)
    circuit = resonators(rng, [1.7 * GHZ, 3.9 * GHZ, 8.0 * GHZ], [80.0, 60.0, 40.0],
                         np.array([[5.0], [7.0], [6.0]]), 2.7 * GHZ, [])
    grid = equal_points(NARROW)
    result = sweep._smart(fill_of(circuit), grid, 1.0e-7, Z0)
    xs = [NARROW[0], NARROW[1], 0.5 * (NARROW[0] + NARROW[1])]
    assert result.stopped == "tol" and result.fills[:3] == tuple(xs)
    others = 0
    for fill in result.fills[3:]:
        changes = [float(np.max(np.abs(own_interpolant(circuit, xs, f)
                                       - own_interpolant(circuit, xs[:-1], f)))) for f in grid]
        far = [i for i, f in enumerate(grid) if min(abs(f - x) for x in xs) > 5.0e6]
        best = max(far, key=lambda i: changes[i] * abs(grid[i] - xs[-1]))
        others += best != max(far, key=lambda i: changes[i])
        assert fill == grid[best], (len(xs), fill, grid[best])
        xs.append(fill)
    assert others >= 1
    log("test_AD_153a_tolerance_order", "three resonators", fills=[f / GHZ for f in result.fills],
        steps_where_the_distance_decides=others)


def test_AD_153a_tolerance_next_fill():
    """The next fill on hand-made values (Sec. 6 d), band 0 to 100, FILL_DISTANCE 0.5, the newest
    fill at 50: the largest D |f - x_newest| among the points where D is not below its limit; a
    point closer than 0.5 to a fill is left out (0.4 away) or not (0.5 away); if none of the
    points left fails, the best of all points left; none left:
    None (Q392)."""
    xs = (0.0, 100.0, 50.0)
    grid = (0.4, 0.5, 20.0, 45.0, 60.0, 99.6)
    ones = [1.0] * 6
    assert sweep._next_fill(grid, [9.0, 2.0, 2.0, 7.0, 4.0, 9.0], ones, xs) == 0.5
    assert sweep._next_fill(grid, [9.0, 0.5, 2.0, 7.0, 4.0, 9.0], ones, xs) == 20.0
    assert sweep._next_fill(grid, [9.0, 0.9, 0.9, 7.0, 4.0, 9.0], ones, xs) == 60.0
    assert sweep._next_fill(grid, [9.0, 0.9, 0.9, 7.0, 4.0, 9.0], [1.0] * 4 + [5.0, 1.0],
                            xs) == 45.0
    assert sweep._next_fill(grid, [9.0, 0.1, 0.9, 0.8, 0.7, 9.0], ones, xs) == 20.0
    assert sweep._next_fill((0.0, 0.3, 50.2, 99.9), [9.0] * 4, [1.0] * 4, xs) is None


def test_AD_153a_output_list():
    """Another output list on the same band gives the same fills (`==`; Sec. 5), `filter_circuit(5)`
    on 0.2 to 6 GHz, 9 fills (with the output points in the grid the lists give other fills): 51
    equally spaced points, 200, 24 at random and a list crowded at the lines. The largest change at the output points enters `error_sweep` only (Sec. 6 c): with output
    points that are all on the grid it is max(last two rows of `history`) + 0.1 tol, with 1001
    points of `sharp_circuit(94)` 1.04 times that maximum + 0.1 tol."""
    circuit = filter_circuit(5, BROAD)
    rng = np.random.default_rng(0)
    lists = [equal_points(BROAD), equal_points(BROAD, 200),
             (BROAD[0], *sorted(rng.uniform(*BROAD, 22)), BROAD[1]),
             tuple(sorted({*BROAD, *equal_points(BROAD, 24), *line_points(circuit, BROAD)}))]
    results = [sweep._smart(fill_of(circuit), freqs, 1.0e-3, Z0) for freqs in lists]
    assert len(results[0].fills) == 9
    for result, freqs in zip(results, lists):
        assert result.fills == results[0].fills and result.history == results[0].history
        assert result.resonances == results[0].resonances
        assert true_error(circuit, freqs, result.s) <= 1.0e-3
        assert result.error_sweep >= max(result.history[-2:]) + 1.0e-4
    assert results[0].error_sweep == max(results[0].history[-2:]) + 0.1 * 1.0e-3
    fine = sweep._smart(fill_of(sharp_circuit(94, BROAD)), equal_points(BROAD, 1001), 1.0e-3, Z0)
    assert fine.error_sweep > 1.02 * max(fine.history[-2:]) + 1.0e-4
    log("test_AD_153a_output_list", "4 lists", fills=len(results[0].fills),
        error_sweep=[one.error_sweep for one in results])


# ------------------------------------------------------------- the error of the tables, Sec. 7


def sharp_circuit(seed, band=NARROW):
    """`filter_circuit` with two lines of unloaded Q 30 000, weakly coupled (Q_ext 1e4 to 1e5), so
    that the loaded Q is of the same order."""
    return filter_circuit(seed, band, lines=(2, 2), log_q=(4.477, 4.4772), log_ext=(4.0, 5.0))


@pytest.mark.parametrize("name", ("filter-4", "filter-7", "sharp-1", "sharp-2"))
def test_AD_153a_error_tables(name):
    """`error_tables` against the worst change of S of the exact circuit when A and Phi are changed
    by +- tau, B and Z_dir together by +- tau (the port table), all eight combinations, direct
    solves at 101 points and at the exact loaded resonances: ratio within 0.5 to 2 (D140 (v)). tau
    = 1e-7, small against the line widths. "sharp" has an unloaded Q of 30 000."""
    tau = 1.0e-7
    kind, seed = name.split("-")
    circuit = (filter_circuit if kind == "filter" else sharp_circuit)(int(seed))
    freqs = sorted(set(equal_points(NARROW, 101)) | set(line_points(circuit, NARROW)))
    check_passive(circuit, freqs)
    result = sweep._smart(fill_of(circuit, tau=tau), equal_points(NARROW), 1.0e-3, Z0)
    worst = 0.0
    for signs in ((a, p, b, b) for a in (-tau, tau) for p in (-tau, tau) for b in (-tau, tau)):
        worst = max(worst, max(float(np.max(np.abs(circuit.s(f, signs) - circuit.s(f))))
                               for f in freqs))
    ratio = result.error_tables / worst
    assert TABLE_RATIO[0] <= ratio <= TABLE_RATIO[1], (result.error_tables, worst)
    log("test_AD_153a_error_tables", name, error_tables=result.error_tables, worst=worst,
        ratio=ratio, over_tau=worst / tau)


def test_AD_153a_error_tables_terms():
    """E of Sec. 7 written out by the test for reduced fills with f H, f q, f Z_dir of degree 2 in f
    (so that three fills give H, q, Z_dir and dH/df exactly with the weights of D161, and not with
    plain Lagrange slopes: 3e-4 off), the three terms, the factor 2 of the second, |.| after the
    products and the largest entry: to 1e-11 (identity, D140 (i)), for tau = 1 and each time with
    two of the three terms made small, so that each is seen alone. Definition check."""
    rng = np.random.default_rng(3)

    def draw(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    for scale_q, scale_dir in ((1.0, 1.0), (1.0e-3, 1.0), (1.0e3, 1.0), (1.0, 1.0e4)):
        h_0, h_1, h_m = draw(4, 4), draw(4, 4), draw(4, 4)
        h_0, h_1, h_m = h_0 + h_0.T + 20.0 * np.eye(4), h_1 + h_1.T, h_m + h_m.T
        q_0, z_0 = scale_q * draw(4, 2), scale_dir * draw(2, 2)
        reduced = [sweep._Sample(x, h_m / x + h_0 + x * h_1, q_0 * (1.0 / x + x),
                                 z_0 * (x - 0.5 / x)) for x in (1.0, 2.0, 1.5)]
        f = 1.3
        q, z_dir = q_0 * (1.0 / f + f), z_0 * (f - 0.5 / f)
        y = np.linalg.solve(h_m / f + h_0 + f * h_1, q)
        for tau, z0 in ((1.0, 50.0), (1.0e-6, 75.0)):
            i_s = np.eye(2) - s_of(z_dir - q.T @ y, z0)
            total = (np.abs(i_s @ (y.T @ (f * h_1 - h_m / f) @ y) @ i_s)
                     + np.abs(i_s @ (2.0 * y.T @ q) @ i_s) + np.abs(i_s @ z_dir @ i_s))
            expected = tau * np.max(total) / (2.0 * z0)
            got = sweep._table_error(reduced, sweep._point(reduced, f, z0), tau, z0)
            assert abs(got - expected) <= REL_125A * expected, (scale_q, scale_dir, z0)


def test_AD_153a_error_tables_largest_tau():
    """tau is the largest `tau_tab` of all tables of the sweep (Sec. 7): one fill, the second or the
    fifth, with tau = 1e-7 and the others with 1e-10 gives the `error_tables` of 1e-7 in every fill
    (`==`), and 1000 times that of 1e-10 (the tolerance 1e-3 stops the sweep in all cases).
    `filter_circuit(4)` on 0.2 to 6 GHz: 6 fills, so the fifth is not the last."""
    circuit = filter_circuit(4, BROAD)

    def run(tau_of):
        plain = fill_of(circuit)

        def fill(f):
            one = plain(f)
            one.tau = tau_of(len(plain.calls))
            return one
        result = sweep._smart(fill, equal_points(BROAD), 1.0e-3, Z0)
        assert result.stopped == "tol" and len(result.fills) > 5
        return result.error_tables

    largest = run(lambda k: 1.0e-7)
    for place in (2, 5):
        assert run(lambda k, place=place: 1.0e-7 if k == place else 1.0e-10) == largest
    assert abs(largest / run(lambda k: 1.0e-10) - 1000.0) < 1e-6


def noisy(seed, size):
    """f -> (e_A, e_Phi, e_B, e_dir), each fill with its own table errors: uniform in [-size, size],
    e_B = e_dir (one port table)."""
    rng = np.random.default_rng(seed)

    def errors(f):
        a, phi, port = rng.uniform(-size, size, 3)
        return a, phi, port, port

    return errors


NOISY = (1, 2, 8, 10, 17, 21)
"""Circuits of `test_AD_153a_noisy_fills` (see there)."""


@pytest.mark.parametrize("seed", NOISY)
def test_AD_153a_noisy_fills(seed):
    """Each fill with its own table errors of up to tau = 1e-5 and tol = 1e-5, which these tables do
    not allow: the sweep finishes with at most 12 fills, stopped by the tables, and the true error
    against the exact circuit is at most `error_sweep` + `error_tables` (Sec. 7).

    The circuits are chosen: of `filter_circuit(1 ... 40)` with errors as large as tau 33 finish
    with at most 12 fills, 3 with 16 to 22, and 4 reach the cap, where "all" runs
    (accepted, Q393; spec issue WP-08b-1-2). With errors of up to tau/10 all 40 finish
    with 5."""
    tau = tol = 1.0e-5
    circuit = filter_circuit(seed)
    result, _, error = smart_checked(circuit, NARROW, tol, tau=tau, errors=noisy(1000 + seed, tau))
    total = result.error_sweep + result.error_tables
    assert result.stopped == "tables" and len(result.fills) <= 12
    assert error <= total, (error, total)
    log("test_AD_153a_noisy_fills", seed, fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, error_tables=result.error_tables, tol=tol)


def own_table_error(circuit, f, tau):
    """E(f) of Sec. 7 for the exact circuit by a direct solve: x = C^-1 B, f dC/df = j omega A -
    Phi/(j omega) + sqrt(f/f_c) R/2."""
    c, b, z_dir = circuit.matrices(f)
    w = 2.0 * math.pi * f
    x = np.linalg.solve(c, b)
    slope = 1j * w * circuit.a - circuit.phi / (1j * w) + 0.5 * np.sqrt(f / circuit.f_c) * circuit.r
    i_s = np.eye(b.shape[1]) - s_of(z_dir - b.T @ x)
    return float(np.max(sum(np.abs(i_s @ dz @ i_s) for dz in (
        tau * x.T @ slope @ x, 2.0 * tau * x.T @ b, tau * z_dir)) / (2.0 * Z0)))


def two_line_circuit(seed):
    """A line of unloaded and external Q 1e7 and one of Q_ext 50 to 500 in the band WIDE (1 to 6
    GHz), 8 resonators outside it."""
    rng = np.random.default_rng(seed)
    f_in = rng.uniform(WIDE[0] + 0.05 * GHZ, WIDE[1] - 0.05 * GHZ, 2)
    b_in = np.sqrt(Z0 / np.array([[1.0e7, 2.0e7], 10.0 ** rng.uniform(1.7, 2.7, 2)]))
    f_out, q_out, b_out = background(rng, WIDE, 8, 2)
    return resonators(rng, np.concatenate([f_in, f_out]), np.concatenate([[1.0e7, 1.0e3], q_out]),
                      np.vstack([b_in, b_out]), 3.5 * GHZ, f_in)


def test_AD_153a_limit():
    """The limit of the stop is taken point by point (Sec. 6 c): table errors of up to 1e-6 per
    fill, tol = 1e-3, `two_line_circuit(53)`: a line of Q 1e7, where these tables allow an error
    of 5, and a broad one. At the output points (201 equally spaced and those at both lines) where
    2 E(f) < tol, E by the test's own direct solve, the true error is at most 1.2 tol. With the
    largest E of the grid as the limit at every point the sweep stops at 5 fills, not
    6, and the error there is 4.7 tol, not 0.21."""
    circuit = two_line_circuit(53)
    tau, tol = 1.0e-6, 1.0e-3
    freqs = sorted(set(equal_points(WIDE, 201)) | set(line_points(circuit, WIDE)))
    check_passive(circuit, freqs)
    result = sweep._smart(fill_of(circuit, tau=tau, errors=noisy(553, tau)), freqs, tol, Z0)
    assert result.stopped in ("tol", "tables")
    errors = [own_table_error(circuit, f, tau) for f in freqs]
    allowed = [i for i, e in enumerate(errors) if 2.0 * e < tol]
    error = true_error(circuit, [freqs[i] for i in allowed], result.s[allowed])
    assert 201 <= len(allowed) < len(freqs) and max(errors) > 1.0
    assert error <= LIMIT_FACTOR * tol, error
    assert len(result.fills) > 5
    log("test_AD_153a_limit", 53, fills=len(result.fills), error=error, allowed=len(allowed),
        of=len(freqs), largest_e=max(errors), error_sweep=result.error_sweep,
        error_tables=result.error_tables, tol=LIMIT_FACTOR * tol)


def test_AD_153a_below_tables():
    """tol = 1e-6 with tables of tau = 1e-5 (Q378 (a)): the sweep finishes and `reported` says that
    the tables do not allow the tolerance; a text on `error_sweep` exactly if it is above tol. With
    tol = 1e-2 no text."""
    circuit = filter_circuit(5)
    result = sweep._smart(fill_of(circuit, tau=1.0e-5), equal_points(NARROW), 1.0e-6, Z0)
    assert result.stopped == "tables" and result.error_tables > 1.0e-6
    assert len([one for one in result.reported if "error_tables" in one]) == 1
    assert (len([one for one in result.reported if "error_sweep" in one])
            == (1 if result.error_sweep > 1.0e-6 else 0))
    assert result.error_sweep > 1.0e-6 and len(result.reported) == 2
    fine = sweep._smart(fill_of(circuit, tau=1.0e-7), equal_points(NARROW), 1.0e-2, Z0)
    assert fine.stopped == "tol" and fine.reported == ()
    log("test_AD_153a_below_tables", 5, fills=len(result.fills), error_sweep=result.error_sweep,
        error_tables=result.error_tables, tol=1.0e-6)


def test_AD_153a_exhausted():
    """One fill (the second) with `exhausted`, tau = 1e-3 (Sec. 7): `error_tables` is inf, the text
    is in `reported`, and the limit of the stop is tol: the last two changes are below tol. Without
    `exhausted` the same sweep stops earlier, by the tables. `filter_circuit(6)` on 1 to 6 GHz, 6
    fills and 5."""
    circuit = filter_circuit(6, WIDE)
    f_out, tol = equal_points(WIDE), 1.0e-4
    result = sweep._smart(fill_of(circuit, tau=1.0e-3, exhausted=lambda f: f == WIDE[1]), f_out,
                          tol, Z0)
    assert result.error_tables == math.inf and result.stopped == "tol"
    assert len(result.reported) == 1 and "D93" in result.reported[0]
    assert max(result.history[-2:]) < tol
    assert true_error(circuit, f_out, result.s) <= tol
    other = sweep._smart(fill_of(circuit, tau=1.0e-3), f_out, tol, Z0)
    assert other.stopped == "tables" and len(other.fills) < len(result.fills)
    assert math.isfinite(other.error_tables)


@pytest.mark.parametrize("seed", (3, 5, 15))
def test_AD_153a_exhausted_fifth_fill(seed):
    """The first `exhausted` at the fifth fill, `filter_circuit` on 0.2 to 6 GHz, tol = tau = 1e-2
    (Sec. 6 c): the fourth fill changed S by 1.6, 3.0 and 2.2 tol, below the limit of the tables,
    the fifth by less than tol.
    From the fifth fill on the limit is tol, so the count of two starts again there: 6 fills,
    stopped by tol, the last two changes below tol. Without the new start the sweep stops at the
    fifth fill. The same sweep without `exhausted` does stop there, by the tables."""
    circuit = filter_circuit(seed, BROAD)
    f_out, tol = equal_points(BROAD), 1.0e-2

    def run(place):
        plain = fill_of(circuit, tau=1.0e-2)

        def fill(f):
            one = plain(f)
            one.exhausted = len(plain.calls) == place
            return one
        return sweep._smart(fill, f_out, tol, Z0)

    result = run(5)
    assert result.history[0] >= tol and max(result.history[-2:]) < tol
    assert result.stopped == "tol" and len(result.fills) == 6
    assert result.error_tables == math.inf and any("D93" in one for one in result.reported)
    error = true_error(circuit, f_out, result.s)
    assert error <= tol
    other = run(0)
    assert other.stopped == "tables" and len(other.fills) == 5
    log("test_AD_153a_exhausted_fifth_fill", seed, fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, tol=tol, history=result.history)


# --------------------------------------------------------------- no silent result, Sec. 6 e, 4a


L_AIR = tl.Layer(1.0, 1.0, 1.0, 1.0)
H_1 = 0.813 * MM
EPS_1 = 3.55 * (1.0 - 0.0027j)
R1 = tl.Stack([tl.Layer(EPS_1, EPS_1, 1.0, 1.0), L_AIR], [H_1], "pec", "halfspace", z_bottom=0.0)
"""The R1 stack: 0.813 mm of eps_r 3.55, tan delta 0.0027, on a ground plane."""
COVERED = tl.Stack([tl.Layer(EPS_1, EPS_1, 1.0, 1.0), L_AIR], [H_1], "pec", "pec", z_bottom=0.0,
                   z_top=H_1 + 5.0 * MM)
"""R1 with a cover 5 mm above the board."""


def strip(pieces, across, width):
    """The mesh of strips along x at H_1: pieces (x_0, x_1, number of cells), `across` cells over
    the width."""
    return mom.Mesh([(x_0 + (x_1 - x_0) * i / count, width * j / across,
                      x_0 + (x_1 - x_0) * (i + 1) / count, width * (j + 1) / across, H_1)
                     for x_0, x_1, count in pieces for i in range(count) for j in range(across)])


def small_line():
    """Four cells of 2 mm in a row on R1, a port in the first and in the last."""
    port_list = [ports.FilamentPort(1.0 * MM, 1.0 * MM, H_1, 0.0),
                 ports.FilamentPort(7.0 * MM, 1.0 * MM, H_1, 0.0)]
    return strip([(0.0, 8.0 * MM, 4)], 1, 2.0 * MM), port_list


class Recorder:
    """Stands in for `sweep._fill` and `sweep._all` in `frequency_sweep`: the fills and the values
    of "all" from a circuit (direct solves), the calls recorded, with their arguments z_s,
    table_options, orders, engine in `arguments`."""

    def __init__(self, monkeypatch, circuit, fill=None, condition=7.0, residual=1.0e-9):
        self.circuit, self.fills, self.all, self.arguments = circuit, [], [], []
        self.condition, self.residual = condition, residual
        self.make = fill_of(circuit) if fill is None else fill
        monkeypatch.setattr(sweep, "_fill", self._fill)
        monkeypatch.setattr(sweep, "_all", self._all)

    def _fill(self, mesh, port_list, stack, f, z_s, table_options, orders, engine):
        self.fills.append(f)
        self.arguments.append((mesh, port_list, stack, z_s, table_options, orders, engine))
        one = self.make(f)
        one.reported = (f"fill {len(self.fills)}",)
        one.engine, one.engine_reason = "native", ""
        return one

    def _all(self, mesh, port_list, stack, freqs, z0, z_s, table_options, orders, engine,
             keep_currents, progress):
        self.all.append(tuple(freqs))
        self.arguments.append((mesh, port_list, stack, z_s, table_options, orders, engine))
        s = np.array([self.circuit.s(f, z0=z0) for f in freqs])
        return sweep._AllResult(z=2.0 * s, s=s, condition=self.condition, residual=self.residual,
                                reported={"from all"})


def pole_circuit():
    """`Circuit` plus a term u u^T/(j (f/f_1 - f_1/f) + 1e-3) in C (a series resonance, Re >= 0): a
    pole of C at f_1 = 2.65 GHz, 1.3 MHz off the real axis."""
    circuit = filter_circuit(2, lines=(1, 1), count=4)
    u = np.array([[1.0], [-0.5], [0.7], [0.3], [0.9]])

    class Poles(Circuit):
        def matrices(self, f, errors=(0.0, 0.0, 0.0, 0.0)):
            c, b, z_dir = super().matrices(f, errors)
            f_1 = 2.65 * GHZ
            return c + u @ u.T / (1j * (f / f_1 - f_1 / f) + 1.0e-3), b, z_dir

    return Poles(**{one.name: getattr(circuit, one.name) for one in dataclasses.fields(circuit)})


def test_AD_153a_cap(monkeypatch):
    """A pole of C in the band (`pole_circuit`): no polynomial fits. Asserted by direct solves: even
    the interpolant of the exact C, B, Z_dir through 24 Chebyshev points is off by more than 10
    tol. So the sweep makes min(FILLS_MAX, F) fills (24 for F = 51, 9 for F = 9), says so with the
    estimate it reached, and `frequency_sweep` returns the values of "all", no errors, and `fills`,
    `history`, `resonances`, `basis` of the smart attempt (Sec. 6 e). The same for a basis step that
    needs more than BASIS_BLOCKS blocks (set to 1 here) and when no grid point is left for the
    next fill (FILL_DISTANCE set to 1)."""
    circuit = pole_circuit()
    tol = 1.0e-3
    f_out = equal_points(NARROW)
    check_passive(circuit, f_out)
    fills = [sweep._Sample(f, *circuit.matrices(f)) for f in chebyshev(NARROW, 25)[:24]]
    off = 0.0
    for f in f_out:
        c, b, z_dir = sweep._interpolate(fills, f)
        off = max(off, np.max(np.abs(s_of(z_dir - b.T @ np.linalg.solve(c, b)) - circuit.s(f))))
    assert off > 10.0 * tol
    mesh, port_list = small_line()

    def run(count):
        recorder = Recorder(monkeypatch, circuit)
        freqs = equal_points(NARROW, count)
        result = sweep.frequency_sweep(mesh, port_list, R1, freqs, tol=tol)
        assert (result.method, result.method_used) == ("smart", "all")
        assert recorder.all == [freqs] and result.fills == tuple(recorder.fills)
        assert np.array_equal(result.s, [circuit.s(f) for f in freqs])
        assert np.array_equal(result.z, 2.0 * result.s)
        assert result.error_sweep is None and result.error_tables is None
        assert result.condition >= 7.0 and result.residual == 1.0e-9
        assert result.basis > 0 and result.back_substitutions >= result.basis
        assert "from all" in result.reported and "fill 1" in result.reported
        return result, [one for one in result.reported if "in place of 'smart'" in one]

    for count, fills_made in ((51, 24), (9, 9)):
        result, reason = run(count)
        assert len(result.fills) == fills_made and len(result.history) == fills_made - 3
        assert len(result.resonances) >= 1
        smart = sweep._smart(fill_of(circuit), equal_points(NARROW, count), tol, Z0)
        assert smart.stopped == "cap" and smart.z is None and smart.s is None
        assert smart.error_sweep > tol and smart.error_sweep >= max(result.history[-2:])
        assert len(reason) == 1 and f"= {fills_made} fills" in reason[0]
        assert f"{smart.error_sweep:.3g}" in reason[0]
        log("test_AD_153a_cap", count, fills=fills_made, estimate=smart.error_sweep, tol=tol,
            interpolant_off=float(off))
    monkeypatch.setattr(sweep, "BASIS_BLOCKS", 1)
    result, reason = run(51)
    assert len(result.fills) == 3 and result.history == ()
    assert len(reason) == 1 and "more than 1 blocks" in reason[0] and "no estimate" in reason[0]
    monkeypatch.setattr(sweep, "BASIS_BLOCKS", 40)
    monkeypatch.setattr(sweep, "FILL_DISTANCE", 1.0)
    result, reason = run(51)
    assert len(result.fills) == 3 and len(reason) == 1 and "no grid point left" in reason[0]


@pytest.mark.parametrize("larger", ("condition of smart", "condition of all"))
def test_AD_153a_cap_condition(monkeypatch, larger):
    """`condition` and `residual` after a fall-back: `==` the larger of the smart attempt (`_smart`
    called by the test, F = 9) and "all" (given by the recorder), each of the two once the
    larger."""
    circuit = pole_circuit()
    freqs = equal_points(NARROW, 9)
    smart = sweep._smart(fill_of(circuit), freqs, 1.0e-3, Z0)
    assert smart.stopped == "cap" and smart.condition > 1.0 and smart.residual > 0.0
    if larger == "condition of smart":
        every = (0.5 * smart.condition, 2.0 * smart.residual)
        expected = (smart.condition, every[1])
    else:
        every = (2.0 * smart.condition, 0.5 * smart.residual)
        expected = (every[0], smart.residual)
    Recorder(monkeypatch, circuit, condition=every[0], residual=every[1])
    result = sweep.frequency_sweep(*small_line(), R1, freqs)
    assert result.method_used == "all" and (result.condition, result.residual) == expected


@pytest.mark.parametrize("place", (1, 5))
def test_AD_153a_cap_exhausted(monkeypatch, place):
    """A table accepted at its limit that only the smart attempt met (one fill, the first or the
    fifth) is in `reported` after the fall-back to "all" too, once, next to the reason; the two
    errors stay None (Sec. 7, Q395). Without it no such text."""
    circuit = pole_circuit()
    freqs = equal_points(NARROW, 9)

    def run(exhausted):
        plain = fill_of(circuit)

        def fill(f):
            one = plain(f)
            one.exhausted = exhausted and len(plain.calls) == place
            return one

        Recorder(monkeypatch, circuit, fill=fill)
        result = sweep.frequency_sweep(*small_line(), R1, freqs)
        assert result.method_used == "all" and len(result.fills) == 9
        assert result.error_sweep is None and result.error_tables is None
        assert len([one for one in result.reported if "in place of 'smart'" in one]) == 1
        return [one for one in result.reported if "D93" in one]

    assert len(run(True)) == 1 and run(False) == []


def test_AD_153a_cap_nonfinite():
    """What cannot be computed is an error that names the frequency (Sec. 4a), never a value: a
    singular C at the band middle, a reduced matrix that is singular at one grid point, a nan or
    inf in C, B or Z_dir of a fill, the second or the fourth (the first after the basis), checked
    when the fill is taken."""
    f_out = equal_points(NARROW)
    middle = 0.5 * (NARROW[0] + NARROW[1])

    def one_port(c):
        def fill(f):
            return types.SimpleNamespace(c=np.array([[c(f)]], dtype=complex),
                                         b=np.array([[1.0j]]), z_dir=np.array([[-20.0j]]),
                                         tau=TAU_NONE, exhausted=False)
        return fill

    with pytest.raises(ValueError, match=f"{middle!r}.*singular"):
        sweep._smart(one_port(lambda f: f - middle), f_out, 1.0e-3, Z0)
    with pytest.raises(ValueError, match=f"singular at f = {NARROW[0]!r}"):
        sweep._smart(one_port(lambda f: (f - NARROW[0]) / GHZ), f_out, 1.0e-3, Z0)
    circuit = filter_circuit(6)
    for place in (2, 4):
        for name, label in (("c", "C"), ("b", "B"), ("z_dir", "Z_dir")):
            for value in (math.nan, math.inf, complex(0.0, math.nan)):
                plain = fill_of(circuit)

                def fill(f, plain=plain, name=name, value=value, place=place):
                    one = plain(f)
                    if len(plain.calls) == place:
                        getattr(one, name)[-1, 0] = value
                    return one

                with pytest.raises(ValueError, match="nan or inf") as error:
                    sweep._smart(fill, f_out, 1.0e-3, Z0)
                assert len(plain.calls) == place
                assert str(error.value).startswith(
                    f"{label} of the fill at f = {plain.calls[-1]!r}")


# ============================================= the matrices in files (AD-125a), Sec. 4a (WP-08l)


def same_fields(one, other, but=("parked",)):
    """Every field of two results of one class `==`, arrays bit for bit, except those of `but`."""
    for field in dataclasses.fields(one):
        a, b = getattr(one, field.name), getattr(other, field.name)
        if field.name in but:
            continue
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (
                field.name)
        else:
            assert a == b, field.name


def same_places(make, expected):
    """The function f -> fill of `make` that asserts, before each fill, that f is the next of the
    frequencies `expected` (None: no check): a sweep that went wrong stops there, before its basis
    has grown to all N columns."""
    calls = []

    def fill(f):
        if expected is not None:
            assert len(calls) < len(expected) and f == expected[len(calls)], (len(calls), f)
        calls.append(f)
        return make(f)

    return fill


@pytest.mark.parametrize("case", ("N = 33", "N = 200", "mesh", "fall-back"))
def test_AD_125a_parked(monkeypatch, tmp_path, case):
    """A sweep with `PARK_FROM` = 1 and one with infinity `==` in every field of the result, bit for
    bit: z, s, fills, history, resonances, condition, residual, reported, the errors, the basis;
    `parked` is the number of fills and 0. (i), (ii) `_smart` on `filter_circuit` with N = 33 and
    200, 0.2 to 6 GHz, 7 and 9 fills; (iii) `frequency_sweep` on the line of four cells with
    pymom's matrices; (iv) `frequency_sweep` that ends with "all" (`pole_circuit`, F = 9): `parked`
    is that of the smart attempt. Not independent: the sweep without files is the oracle
    (frequency-sweep.md Sec. 4a: the same numbers bit for bit)."""
    def run(park_from, expected=None):
        monkeypatch.setattr(sweep, "PARK_FROM", park_from)
        if case.startswith("N"):
            circuit = filter_circuit(6, BROAD, count=30) if case == "N = 33" else filter_circuit(
                3, BROAD, lines=(3, 3), count=197)
            return sweep._smart(same_places(fill_of(circuit), expected), equal_points(BROAD),
                                1.0e-4, Z0, work_dir=str(tmp_path))
        freqs, options = equal_points(NARROW, 9), {}
        if case == "fall-back":
            Recorder(monkeypatch, pole_circuit())
        else:
            options = {"table_options": {"tau_tab": 1.0e-4}, "z_s": (5.0, 0.5, 1.0, 20.0),
                       "engine": "python"}
        return sweep.frequency_sweep(*small_line(), R1, freqs, work_dir=tmp_path, **options)

    plain = run(math.inf)
    parked = run(1, plain.fills)
    same_fields(parked, plain)
    assert parked.parked == len(parked.fills) >= 5 and plain.parked == 0
    if case.startswith("N"):
        assert parked.stopped == "tol" and len(parked.fills) >= 6 and parked.basis > 10
    else:
        assert parked.method_used == ("all" if case == "fall-back" else "smart")
        assert "work_dir" not in parked.settings
    assert os.listdir(tmp_path) == []
    log("test_AD_125a_parked", case, fills=len(parked.fills), basis=parked.basis)


def test_AD_125a_parked_memory(monkeypatch, tmp_path):
    """(i) While a fill is made no matrix of the sweep is alive (Sec. 4a, D148): `_smart` with
    parked fills on `filter_circuit(4)` with N = 800, 0.2 to 6 GHz, 6 fills; the memory traced
    (`tracemalloc`) at the start of every fill, the circuit itself not counted, is at most 0.5
    matrices of 16 N^2 bytes (B, V, the products C V, the reduced fills); one matrix that is still
    referenced makes it more than 1. Without files the same measurement gives more than 4."""
    circuit = filter_circuit(4, BROAD, lines=(3, 3), count=797)
    n = len(circuit.b)
    assert n == 800

    def held(park_from, expected=None):
        monkeypatch.setattr(sweep, "PARK_FROM", park_from)
        make, at_start = same_places(fill_of(circuit), expected), []

        def fill(f):
            at_start.append(tracemalloc.get_traced_memory()[0] / (16 * n**2))
            return make(f)

        tracemalloc.start()
        try:
            result = sweep._smart(fill, equal_points(BROAD), 1.0e-3, Z0, work_dir=str(tmp_path))
        finally:
            tracemalloc.stop()
        assert len(at_start) == len(result.fills) >= 6
        return at_start, result.fills

    plain, fills = held(math.inf)
    parked, _ = held(1, fills)
    log("test_AD_125a_parked_memory", "N = 800", fills=len(parked), at_start=parked,
        without_files=plain[-1], tol=HELD_MATRICES)
    assert max(parked) <= HELD_MATRICES
    assert plain[3] > 4.0  # three fills and the factors: the measurement sees them


@slow
def test_AD_125a_parked_memory_sweep(monkeypatch, tmp_path):
    """(ii) The peak of `frequency_sweep` with parked fills (`tracemalloc`) is at most 4 matrices of
    16 N^2 bytes (Sec. 4a, D148): two coupled strips of the R1 board, 21 mm long, two cells across,
    N = 806, 9 output points, tables at 1e-4, at least 5 fills. The mesh, the ports and the output
    are made before."""
    count, side = 135, 0.2 * MM
    cells = [(side * i, y + side * j, side * (i + 1), y + side * (j + 1), H_1)
             for y in (0.0, 3.0 * side) for i in range(count) for j in range(2)]
    mesh = mom.Mesh(cells)
    n = len(mesh.rooftops)
    assert n == 806
    port_list = [ports.FilamentPort(x, 0.5 * side, H_1, 0.0)
                 for x in (2.5 * side, (count - 2.5) * side)]
    monkeypatch.setattr(sweep, "PARK_FROM", 1)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        result = sweep.frequency_sweep(mesh, port_list, R1, equal_points(NARROW, 9),
                                       table_options={"tau_tab": 1.0e-4}, work_dir=tmp_path)
        peak = (tracemalloc.get_traced_memory()[1] - before) / (16 * n**2)
    finally:
        tracemalloc.stop()
    log("test_AD_125a_parked_memory_sweep", n, fills=len(result.fills), basis=result.basis,
        matrices=peak, tol=SWEEP_MATRICES)
    assert result.method_used == "smart" and result.parked == len(result.fills) >= 5
    assert 2.5 < peak <= SWEEP_MATRICES  # C_0, its factors and one fill read back
    assert os.listdir(tmp_path) == []


def test_AD_153a_all_memory(monkeypatch):
    """Method "all" drops the matrix and the result of a frequency before the next one is filled
    (WP-08l Sec. 4.2): at the start of each `z_matrix`, on the line of four cells at three
    frequencies, no earlier `MatrixResult`, matrix or `PortImpedance` is alive (weak references)."""
    alive, fills = [], []

    def watched(module, name):
        function = getattr(module, name)

        def call(*args, **options):
            if name == "z_matrix":
                fills.append(sum(one() is not None for one in alive))
            result = function(*args, **options)
            alive.append(weakref.ref(result))
            if name == "z_matrix":
                alive.append(weakref.ref(result.matrix))
            return result

        monkeypatch.setattr(module, name, call)

    watched(mom, "z_matrix")
    watched(ports, "port_impedance")
    result = sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW, 3), method="all",
                                   table_options={"tau_tab": 1.0e-3})
    assert result.method_used == "all" and result.parked == 0
    assert fills == [0, 0, 0] and len(alive) == 9


def files_in(folder):
    """The folders in `folder` and the paths of the files in them, in the order written."""
    folders = sorted(folder.iterdir())
    assert all(one.is_dir() for one in folders)
    files = [path for one in folders for path in one.iterdir()]
    return folders, sorted(files, key=lambda path: (path.stat().st_mtime_ns, path.name))


def test_AD_125a_parked_files(monkeypatch, tmp_path):
    """Number, content and place of the files (Sec. 4a), `filter_circuit(6, count=30)` on 0.2 to 6
    GHz. At the start
    of fill k: one file per fill made and, from the fourth on, one with the factors of C_0, in one
    folder of its own in `work_dir`; each C `==` that of the circuit, the factors `==` those of
    `mom._factorise` in the same (Fortran) order of the memory. The files are read back whole, one
    at a time next to C_0 and its factors, only after the matrix of the last fill is gone, and
    nothing read back is alive during a fill. Nothing is left after success, after an exception
    (ValueError, KeyboardInterrupt) in the fourth fill, and before the first fill of "all" when the
    sweep falls back to it (`pole_circuit`). A sweep inside a fill of another one, the same
    `work_dir`: two folders, both results as alone. At most min(FILLS_MAX, F) + 1 files. N below
    `PARK_FROM`, or "all": none. No file is read for the product with a V without columns (the first
    three fills; WP-08m Sec. 4.3)."""
    circuit = filter_circuit(6, BROAD, count=30)
    n = len(circuit.b)
    f_out = equal_points(BROAD)
    monkeypatch.setattr(sweep, "PARK_FROM", n)
    counts, filled = [], []

    def run(at_fill):
        plain = fill_of(circuit)

        def fill(f):
            at_fill(len(plain.calls) + 1, tuple(plain.calls))
            one = plain(f)
            filled.append(weakref.ref(one.c))
            return one

        return sweep._smart(fill, f_out, 1.0e-4, Z0, work_dir=str(tmp_path))

    def looked_at(k, made):
        folders, files = files_in(tmp_path)
        counts.append(len(files))
        assert len(folders) == (1 if k > 1 else 0)
        found = [np.load(path) for path in files]
        factors = [one for one in found if one.flags.f_contiguous]
        assert len(factors) == (1 if k > 3 else 0)
        matrices = [one for one in found if not one.flags.f_contiguous]
        for f in made:
            exact = circuit.matrices(f)[0]
            assert sum(np.array_equal(one, exact) for one in matrices) == 1, f
        if k > 3:
            lu = mom._factorise(circuit.matrices(0.5 * (BROAD[0] + BROAD[1]))[0])[0]
            assert lu.flags.f_contiguous and np.array_equal(factors[0], lu)

    result = run(looked_at)
    assert counts == [0, 1, 2] + list(range(4, len(result.fills) + 1))
    assert len(result.fills) == result.parked >= 6 and os.listdir(tmp_path) == []

    # read back whole (no memory map), one at a time next to C_0 and its factors, never while the
    # matrix of a fill is alive (else one matrix more); at a fill none
    load, read, alive = np.load, [], []

    def still():
        return sum(one() is not None for one in read)

    def loaded(path, **options):
        assert options.get("mmap_mode") is None
        assert all(one() is None for one in filled)
        alive.append(still())
        matrix = load(path, **options)
        read.append(weakref.ref(matrix))
        return matrix

    def none_alive(k, made):
        assert still() == 0, k

    add_fill, reads = sweep._add_fill, []

    def added(space, one):
        columns, before = space.v.shape[1], len(alive)
        add_fill(space, one)
        reads.append((columns > 0, isinstance(one.c, sweep._Parked), len(alive) - before))
        assert space.products[-1].shape == (n, columns)

    with monkeypatch.context() as patch:
        patch.setattr(np, "load", loaded)
        patch.setattr(sweep, "_add_fill", added)
        same_fields(run(none_alive), result, but=())
    assert max(alive) == 2 and len(alive) > 5 * len(result.fills)
    # (V has columns, C is in a file, files read): the later fills come as arrays
    assert reads == [(False, True, 0)] * 3 + [(True, False, 0)] * (len(result.fills) - 3)

    for error in (ValueError("stop"), KeyboardInterrupt()):
        def stopped(k, made, error=error):
            if k == 4:
                assert len(files_in(tmp_path)[1]) == 4
                raise error

        with pytest.raises(type(error)):
            run(stopped)
        assert os.listdir(tmp_path) == []

    inner = []

    def nested(k, made):
        if k == 5:
            monkeypatch.setattr(sweep, "PARK_FROM", 1)
            inner.append(sweep._smart(fill_seen(two_folders), f_out, 1.0e-4, Z0,
                                      work_dir=str(tmp_path)))

    def fill_seen(look):
        plain = fill_of(circuit)

        def fill(f):
            look(len(plain.calls) + 1)
            return plain(f)
        return fill

    def two_folders(k):
        assert len(files_in(tmp_path)[0]) == (2 if k > 1 else 1)

    outer = run(nested)
    same_fields(outer, result, but=())
    same_fields(inner[0], result, but=())
    assert os.listdir(tmp_path) == []

    # the fall-back: gone before the first fill of "all"; the most files there can be
    recorder = Recorder(monkeypatch, pole_circuit())
    of_all, most = [], []
    make, every = recorder._fill, recorder._all

    def seen_fill(*args):
        most.append(len(files_in(tmp_path)[1]))
        return make(*args)

    def seen_all(*args):
        of_all.append(os.listdir(tmp_path))
        return every(*args)

    monkeypatch.setattr(sweep, "_fill", seen_fill)
    monkeypatch.setattr(sweep, "_all", seen_all)
    monkeypatch.setattr(sweep, "PARK_FROM", 1)
    for count in (9, 51):
        most.clear()
        of_all.clear()
        fell_back = sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW, count),
                                          work_dir=tmp_path)
        assert fell_back.method_used == "all" and of_all == [[]]
        assert fell_back.parked == len(most) == min(sweep.FILLS_MAX, count)
        assert max(most) == min(sweep.FILLS_MAX, count)  # and one more after the last fill
    # no file: N = 3 below PARK_FROM = 4; "all"
    circuit_3 = Recorder(monkeypatch, filter_circuit(11, lines=(1, 1), count=2))
    make_3 = circuit_3._fill
    monkeypatch.setattr(sweep, "_fill", lambda *args: (most.append(os.listdir(tmp_path)),
                                                       make_3(*args))[1])
    for options, park_from, fills in (({}, 4, True), ({"method": "all"}, 1, False)):
        monkeypatch.setattr(sweep, "PARK_FROM", park_from)
        most.clear()
        result = sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW, 21),
                                       work_dir=tmp_path, **options)
        assert result.parked == 0 and bool(most) == fills and all(one == [] for one in most)
        assert os.listdir(tmp_path) == []


def test_AD_125a_work_dir(monkeypatch, tmp_path):
    """`work_dir` and the disk (WP-08l Sec. 4a). ValueError before any fill, for "smart" and "all"
    and whatever N: a missing folder, a file, a value that is no path, a folder without the right to
    write (tried; not for an administrator). Too little space (the answer of `shutil.disk_usage`
    replaced): refused below (min(FILLS_MAX, F) + 1) 16 N^2 bytes, not at it, naming the folder, the
    bytes needed and free and `work_dir`; only when files will be written. A write that fails:
    OSError, a file that is cut short: the error of NumPy; the files are gone. Without `work_dir`
    the files go to `/var/tmp` (a stand-in here), and where that does not exist to the system's
    folder."""
    mesh, port_list = small_line()
    n = len(mesh.rooftops)
    circuit = filter_circuit(11, lines=(1, 1), count=4)
    recorder = Recorder(monkeypatch, circuit)
    monkeypatch.setattr(sweep, "PARK_FROM", 1)
    assert sweep._PARK_FOLDER == "/var/tmp"
    monkeypatch.setattr(sweep, "_PARK_FOLDER", str(tmp_path))

    def run(count=9, **options):
        recorder.fills.clear()
        recorder.all.clear()
        return sweep.frequency_sweep(mesh, port_list, R1, equal_points(NARROW, count), **options)

    def refused(match, **options):
        with pytest.raises(ValueError, match=match) as error:
            run(**options)
        assert recorder.fills == [] and recorder.all == []
        return str(error.value)

    a_file = tmp_path / "file"
    a_file.write_text("")
    own = tmp_path / "own"
    own.mkdir()
    bad = [tmp_path / "missing", str(tmp_path / "missing"), a_file, "", 3, True, b"/var/tmp", [own]]
    for park_from in (1, 10**6):
        monkeypatch.setattr(sweep, "PARK_FROM", park_from)
        for method in ("smart", "all"):
            for value in bad:
                refused("work_dir", method=method, work_dir=value)
            if os.geteuid() != 0:
                own.chmod(0o500)
                try:
                    refused("no folder can be made", method=method, work_dir=own)
                finally:
                    own.chmod(0o700)
    monkeypatch.setattr(sweep, "PARK_FROM", 1)

    # the space
    asked = []

    def free(value):
        def disk_usage(folder):
            asked.append(folder)
            return types.SimpleNamespace(total=10**15, used=0, free=value)
        monkeypatch.setattr(shutil, "disk_usage", disk_usage)

    for count, files in ((9, 10), (24, 25), (51, 25)):
        needed = files * 16 * n**2
        free(needed - 1)
        text = refused("work_dir", count=count, work_dir=own)
        assert asked[-1] == str(own)
        for part in (str(own), str(needed), str(needed - 1)):
            assert part in text, (part, text)
        free(needed)
        assert run(count, work_dir=own).parked >= 5
    free(0)
    asked.clear()
    assert run(8, work_dir=own).method_used == "all"
    assert run(9, method="all", work_dir=own).method_used == "all"
    monkeypatch.setattr(sweep, "PARK_FROM", n + 1)
    assert run(9, work_dir=own).method_used == "smart" and asked == []
    monkeypatch.setattr(sweep, "PARK_FROM", n)
    refused("bytes free", work_dir=own)
    free(10**12)

    # a write that fails, a file cut short
    save, written = np.save, []

    def full(path, matrix):
        written.append(path)
        if len(written) == 5:
            raise OSError(errno.ENOSPC, "No space left on device")
        save(path, matrix)

    monkeypatch.setattr(np, "save", full)
    with pytest.raises(OSError, match="No space left"):
        run(work_dir=own)
    assert len(recorder.fills) == 4 and os.listdir(own) == []
    monkeypatch.setattr(np, "save", save)
    make, grows = recorder.make, fill_of(filter_circuit(6, count=30))
    for place in range(4):  # C(f_min), C(f_max), C_0, the factors
        def cut(f, place=place):
            if len(recorder.fills) == 5:
                path = files_in(own)[1][place]
                os.truncate(path, path.stat().st_size // 2)
            return grows(f)

        recorder.make = cut
        with pytest.raises((OSError, ValueError), match="read|reshape"):
            run(51, tol=1.0e-4, work_dir=own)
        assert len(recorder.fills) == 5 and os.listdir(own) == []
    recorder.make = make

    # the folder without work_dir, and a path relative to the present folder
    places = []
    monkeypatch.setattr(np, "save", lambda path, matrix: (places.append(os.path.dirname(path)),
                                                          save(path, matrix)))
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system))
    monkeypatch.chdir(tmp_path)
    for folder, work_dir, expected in ((str(own), None, own),
                                       (str(tmp_path / "none"), None, system),
                                       (str(own), "system", system)):
        monkeypatch.setattr(sweep, "_PARK_FOLDER", folder)
        places.clear()
        assert run(work_dir=work_dir).parked >= 5
        assert {os.path.dirname(place) for place in places} == {str(expected)}
        assert len(set(places)) == 1 and os.listdir(expected) == []


# ------------------------------------------ files under WSL, a folder left behind (WP-08m), Sec. 4a


class Windows:
    """Stands in for the computer (Sec. 4a, D149): the name of the system and of the kernel, the
    variable `WSL_DISTRO_NAME`, the folder `/run/WSL`, and `subprocess.run` with the two programs
    asked for the temporary folder of Windows. `started`: the commands; `usage`: the folders asked
    for their free space. The answers: `temp` (what `cmd.exe` prints, a str, or bytes as they are)
    and `path` (what `wslpath` prints, the same); an exception is raised, an int is the exit
    status."""

    def __init__(self, monkeypatch, tmp_path, release="5.15.167-generic", variable=False,
                 folder=False, system="Linux"):
        self.started, self.usage = [], []
        self.inside, self.outside = tmp_path / "inside", tmp_path / "Åsa Жук 李 😀" / "Temp"
        for one in (self.inside, self.outside, tmp_path / "run-WSL"):
            one.mkdir(parents=True, exist_ok=True)
        self.temp, self.path = "C:\\Users\\Åsa Жук 李 😀\\Temp", str(self.outside)
        monkeypatch.setattr(sweep, "_PARK_FOLDER", str(self.inside))
        monkeypatch.setattr(sweep, "_WSL_FOLDER",
                            str(tmp_path / ("run-WSL" if folder else "no-WSL")))
        monkeypatch.setattr(platform, "system", lambda: system)
        monkeypatch.setattr(platform, "release", lambda: release)
        if variable:
            monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
        else:
            monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
        monkeypatch.setattr(subprocess, "run", self.run)
        monkeypatch.setattr(shutil, "disk_usage", self.disk_usage)

    def disk_usage(self, folder):
        self.usage.append(folder)
        return types.SimpleNamespace(total=10**15, used=0, free=10**15)

    def run(self, command, **options):
        """Checks how each program is started (WP-08m Sec. 4.1), then answers."""
        command = tuple(command)
        self.started.append(command)
        assert options["cwd"] == "/" and options["stdin"] == subprocess.DEVNULL
        assert options["timeout"] == 10 and not options.get("shell")
        assert options["stdout"] == subprocess.PIPE and options["stderr"] != subprocess.STDOUT
        if command[0] == "cmd.exe":
            assert command == ("cmd.exe", "/d", "/u", "/c", "echo %TEMP%")
            answer, end, coding = self.temp, "\r\n", "utf-16-le"
        else:
            assert command == ("wslpath", "-u", self.temp)
            answer, end, coding = self.path, "\n", "utf-8"
        if isinstance(answer, BaseException):
            raise answer
        status = answer if isinstance(answer, int) else 0
        if status and options.get("check"):
            raise subprocess.CalledProcessError(status, command)
        if isinstance(answer, str):
            answer = (answer + end).encode(coding)
        return subprocess.CompletedProcess(command, status, b"" if status else answer,
                                           b"UNC paths are not supported.")


WSL_KINDS = {
    "release, WSL 1": {"release": "4.4.0-19041-Microsoft"},
    "release, WSL 2": {"release": "6.6.87.2-microsoft-standard-WSL2"},
    "variable alone": {"variable": True},
    "folder alone": {"folder": True},
}
"""The ways to know WSL (WP-08m Sec. 4.1), each alone."""


def files_bytes(n, count):
    """The bytes of the files of a sweep with n unknowns and `count` output frequencies, by hand
    (Sec. 4a): 24 fills at most, one file more for the factors."""
    return {8: 9, 9: 10, 24: 25, 51: 25}[count] * 16 * n**2


def wsl_sweep(monkeypatch):
    """(recorder, run): `run(count, **options)` is `frequency_sweep` on the line of four cells with
    the matrices of a small circuit, files from N = 1 on."""
    recorder = Recorder(monkeypatch, filter_circuit(11, lines=(1, 1), count=4))
    monkeypatch.setattr(sweep, "PARK_FROM", 1)

    def run(count=9, **options):
        recorder.fills.clear()
        recorder.all.clear()
        return sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW, count), **options)

    return recorder, run


@pytest.mark.parametrize("kind", (*WSL_KINDS, "not WSL", "not Linux"))
def test_AD_125a_wsl_folder(monkeypatch, tmp_path, kind):
    """The folder of the files under WSL (Sec. 4a, D149), known by the release of the kernel, the
    variable or the folder, each alone. F = 9 (10 files) and 51 (25 files): the bytes of all files
    at `WSL_FILES`: inside; one byte more: the folder of Windows, whose name holds letters outside
    ASCII, each program asked once; the letter of its drive large (F = 9) and small (F = 51). There
    the files are at every fill after the first, and gone after the sweep; the free space is asked
    of that folder. A `work_dir` is used at any size, Windows not asked. Not WSL: inside at any
    size, Windows not asked. Oracle: by hand."""
    assert sweep.WSL_FILES == 20 * 10**9 and sweep._WSL_FOLDER == "/run/WSL"
    options = {"not WSL": {}, "not Linux": {"system": "Darwin", "variable": True, "folder": True}}
    windows = Windows(monkeypatch, tmp_path, **{**WSL_KINDS, **options}[kind])
    own = tmp_path / "own"
    own.mkdir()
    recorder, run = wsl_sweep(monkeypatch)
    make, seen = recorder.make, []

    def looked_at(f):
        if len(recorder.fills) > 1:
            seen.append([len(files_in(one)[1]) > 0
                         for one in (windows.inside, windows.outside, own)])
        return make(f)

    recorder.make = looked_at
    n = len(small_line()[0].rooftops)
    large = windows.temp
    assert large[:2] == "C:"
    for count in (9, 51):
        windows.temp = large if count == 9 else "c" + large[1:]
        needed = files_bytes(n, count)
        for limit, work_dir in ((needed, None), (needed - 1, None), (needed - 1, own), (0, own)):
            monkeypatch.setattr(sweep, "WSL_FILES", limit)
            seen.clear()
            windows.started.clear()
            windows.usage.clear()
            result = run(count, work_dir=work_dir)
            asks = kind in WSL_KINDS and limit < needed and work_dir is None
            folder = own if work_dir else windows.outside if asks else windows.inside
            assert result.method_used == "smart" and result.parked == len(seen) + 1 >= 5
            assert all(one == [folder == place for place in (windows.inside, windows.outside, own)]
                       for one in seen), (count, limit, seen)
            assert windows.usage == [str(folder)]
            assert [one[0] for one in windows.started] == (["cmd.exe", "wslpath"] if asks else [])
            assert not any(os.listdir(one) for one in (windows.inside, windows.outside, own))


def test_AD_125a_wsl_no_answer(monkeypatch, tmp_path):
    """Every way in which Windows gives no usable folder (WP-08m Sec. 4.1): above `WSL_FILES`
    `_FolderError` before any fill, with the reason, the bytes needed, the limit and `work_dir`
    (Q421), nothing written inside WSL; at the limit the same case runs and starts no program. An
    answer that is no path on a drive (empty, `%TEMP%`, inside WSL) is refused although the
    stand-in of `wslpath` would turn it into a folder that can be used. Above the limit no program
    is started with `work_dir`, "all", fewer than MIN_SMART frequencies, or N below `PARK_FROM`.
    Oracle: by hand."""
    windows = Windows(monkeypatch, tmp_path, release="6.6.87.2-microsoft-standard-WSL2")
    recorder, run = wsl_sweep(monkeypatch)
    n = len(small_line()[0].rooftops)
    needed = files_bytes(n, 9)
    good = windows.temp, windows.path
    a_file = tmp_path / "a file"
    a_file.write_text("")
    closed = tmp_path / "closed"
    closed.mkdir()
    cases = [  # what cmd.exe prints, what wslpath prints, a part of the reason
        (FileNotFoundError(errno.ENOENT, "No such file or directory", "cmd.exe"), None, "cmd.exe"),
        (PermissionError(errno.EACCES, "Permission denied", "cmd.exe"), None, "cmd.exe"),
        (OSError(errno.ENOEXEC, "Exec format error", "cmd.exe"), None, "cmd.exe"),
        (subprocess.TimeoutExpired(("cmd.exe",), 10), None, "cmd.exe"),
        (1, None, "cmd.exe"),
        (b"C\0:\0\\\0T", None, "decode"),
        (b"C\0:\0\\\0\x00\xd8", None, "decode"),
        ("", None, "''"),
        ("%TEMP%", None, "'%TEMP%'"),
        ("\\\\wsl.localhost\\Ubuntu\\tmp", None, "wsl.localhost"),
        ("\\\\wsl$\\Ubuntu\\tmp", None, "wsl\\$"),
        ("C:Temp", None, "C:Temp"),
        ("/tmp", None, "/tmp"),
        (None, FileNotFoundError(errno.ENOENT, "No such file or directory", "wslpath"), "wslpath"),
        (None, subprocess.TimeoutExpired(("wslpath",), 10), "wslpath"),
        (None, 1, "wslpath"),
        (None, b"/mnt/c/\xff\n", "decode"),
        (None, "", "not an existing folder"),
        (None, str(tmp_path / "missing"), "not an existing folder"),
        (None, str(a_file), "not an existing folder"),
    ]
    if os.geteuid() != 0:
        cases.append((None, str(closed), "no folder can be made"))
    closed.chmod(0o500)
    try:
        for temp, path, reason in cases:
            windows.temp = good[0] if temp is None else temp
            windows.path = good[1] if path is None else path
            windows.started.clear()
            monkeypatch.setattr(sweep, "WSL_FILES", needed - 1)
            with pytest.raises(sweep._FolderError, match=reason) as error:
                run()
            assert recorder.fills == [] and recorder.all == [], (temp, path)
            assert [one[0] for one in windows.started] == (
                ["cmd.exe", "wslpath"] if temp is None else ["cmd.exe"]), (temp, path)
            for part in ("work_dir", str(needed), str(needed - 1)):
                assert part in str(error.value), (temp, path, part)
            windows.started.clear()
            monkeypatch.setattr(sweep, "WSL_FILES", needed)
            assert run().parked >= 5 and windows.started == []
    finally:
        closed.chmod(0o700)
    monkeypatch.setattr(sweep, "WSL_FILES", 0)
    windows.temp = FileNotFoundError(errno.ENOENT, "No such file or directory", "cmd.exe")
    assert run(work_dir=tmp_path).parked >= 5
    assert run(method="all").method_used == run(8).method_used == "all"
    monkeypatch.setattr(sweep, "PARK_FROM", 10**6)
    assert run().parked == 0 and windows.started == []


def test_AD_125a_files_folder(monkeypatch, tmp_path):
    """`_files_folder` alone (WP-08m Sec. 4.1), as another caller than `frequency_sweep` uses it.
    None, and no free space asked, for "all", for a sweep in which "smart" is refused (8 output
    frequencies, a thick stack, a cover of glass in place of air) and for N = PARK_FROM - 1; the
    folder at N = PARK_FROM. `_FolderError`, a ValueError, for a `work_dir` that is missing, one
    removed before its free space is asked, no folder for temporary files, too little room; the
    same type from `frequency_sweep`, before any fill. Oracle: by hand."""
    windows = Windows(monkeypatch, tmp_path)
    freqs = equal_points(NARROW, 9)
    n = sweep.PARK_FROM
    glass = tl.Stack([R1.layers[0], tl.Layer(4.0, 4.0, 1.0, 1.0)], [H_1], "pec", "halfspace",
                     z_bottom=0.0)
    thick = equal_points((2.0 * GHZ, 200.0 * GHZ), 9)
    for method, stack, points, size in (("all", R1, freqs, n), ("smart", R1, freqs[:8], n),
                                        ("smart", R1, thick, n), ("smart", glass, freqs, n),
                                        ("smart", R1, freqs, n - 1)):
        for work_dir in (None, tmp_path):
            assert sweep._files_folder(work_dir, method, stack, points, size) is None
    assert windows.usage == []
    assert sweep._files_folder(None, "smart", R1, freqs, n) == str(windows.inside)
    assert sweep._files_folder(tmp_path, "smart", R1, freqs, n) == str(tmp_path)
    assert windows.usage == [str(windows.inside), str(tmp_path)]

    assert issubclass(sweep._FolderError, ValueError)
    recorder, run = wsl_sweep(monkeypatch)
    own = tmp_path / "own"
    usage = shutil.disk_usage

    def refused(match, work_dir, prepare=lambda: None):
        for call in (lambda: sweep._files_folder(work_dir, "smart", R1, freqs, n),
                     lambda: run(work_dir=work_dir)):
            prepare()
            with pytest.raises(sweep._FolderError, match=match) as error:
                call()
            assert "work_dir" in str(error.value)
        assert recorder.fills == [] and recorder.all == []

    refused("existing folder", tmp_path / "missing")

    def removed(folder):
        os.rmdir(folder)
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", folder)

    monkeypatch.setattr(shutil, "disk_usage", removed)
    refused("No such file.*own", own, prepare=own.mkdir)
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda folder: types.SimpleNamespace(total=10**15, used=0, free=0))
    refused("0 bytes free", tmp_path)
    refused("0 bytes free", None)
    monkeypatch.setattr(shutil, "disk_usage", usage)

    def no_folder():
        raise FileNotFoundError(errno.ENOENT, "No usable temporary directory found")

    monkeypatch.setattr(sweep, "_PARK_FOLDER", str(tmp_path / "missing"))
    monkeypatch.setattr(tempfile, "gettempdir", no_folder)
    refused("No usable temporary directory", None)


def test_AD_125a_folder_left(monkeypatch, tmp_path):
    """The folder of the files cannot be removed (Sec. 4a, Q420; the trial folder of `_folder_error`
    can). The result of "smart", and that of "all" after a smart attempt (`pole_circuit`), are
    returned, `==` those of the sweep that can remove it in every field but `reported`, which has
    one text more, with the path and the error. A ValueError and a KeyboardInterrupt in the fourth
    fill, and in "all" after the smart attempt, stay the ones raised, the path in their one note;
    without a folder left they carry none. An interrupt during the removal itself is passed on."""
    class Left:
        """Stands in for `TemporaryDirectory.cleanup`: raises `error` for a folder with files."""

        def __init__(self, error):
            self.error, self.paths = error, []

        def __call__(self, folder):
            if not os.listdir(folder.name):
                return cleanup(folder)
            self.paths.append(folder.name)
            folder._finalizer.detach()
            raise self.error

    cleanup = tempfile.TemporaryDirectory.cleanup
    refusal = OSError(errno.EBUSY, "Device or resource busy")
    monkeypatch.setattr(sweep, "PARK_FROM", 1)

    def run(circuit, left=None, at_fill=None, at_all=None):
        """`frequency_sweep` with `left` in place of the removal, an exception in the fourth fill or
        in "all"."""
        recorder = Recorder(monkeypatch, circuit)
        make, every = recorder.make, recorder._all

        def fill(f):
            if at_fill is not None and len(recorder.fills) == 4:
                raise at_fill
            return make(f)

        def all_of(*args):
            if at_all is not None:
                raise at_all
            return every(*args)

        recorder.make = fill
        monkeypatch.setattr(sweep, "_all", all_of)
        with monkeypatch.context() as patch:
            if left is not None:
                patch.setattr(tempfile.TemporaryDirectory, "cleanup", lambda folder: left(folder))
            return sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW, 9),
                                         work_dir=tmp_path)

    smart, falls_back = filter_circuit(11, lines=(1, 1), count=4), pole_circuit()
    for circuit, method_used in ((smart, "smart"), (falls_back, "all")):
        plain = run(circuit)
        left = Left(refusal)
        result = run(circuit, left)
        assert result.method_used == method_used and result.parked >= 5
        same_fields(result, plain, but=("reported",))
        assert len(left.paths) == 1 and os.path.dirname(left.paths[0]) == str(tmp_path)
        assert os.path.isdir(left.paths[0])
        more = [one for one in result.reported if one not in plain.reported]
        assert len(more) == 1 and len(result.reported) == len(plain.reported) + 1
        assert left.paths[0] in more[0] and "Device or resource busy" in more[0]

    for circuit, place in ((smart, "at_fill"), (falls_back, "at_fill"), (falls_back, "at_all")):
        for make_error in (lambda: ValueError("stop"), KeyboardInterrupt):
            for left in (None, Left(refusal)):
                error = make_error()
                with pytest.raises(type(error)) as raised:
                    run(circuit, left, **{place: error})
                assert raised.value is error
                notes = getattr(error, "__notes__", [])
                assert len(notes) == (0 if left is None else 1)
                if left is not None:
                    assert len(left.paths) == 1 and left.paths[0] in notes[0]
    with pytest.raises(KeyboardInterrupt):
        run(smart, Left(KeyboardInterrupt()))


# --------------------------------------------------------------------- which method runs, Sec. 2


def test_AD_153a_phase(monkeypatch):
    """theta(f) = (2 pi f/c) sum_i d_i Re sqrt(eps_i mu_i) against a hand calculation (abs 1e-14):
    the covered board of 0.813 mm (eps_r 3.55, tan delta 0.0027) and 5 mm of air; the open board,
    whose half-space does not count; two layers, one magnetic. "all" runs, before any fill, from
    theta(f_max) = THETA_MAX on (`==`) and not one step below, at 1e-9 above and below pi/4, and
    when the top half-space is not air (any of its four values); a cover is not a half-space."""
    k_0 = 2.0 * math.pi * 3.2 * GHZ * math.sqrt(tl.MU_0 * tl.EPS_0)
    n_1 = (EPS_1 ** 0.5).real
    two = tl.Stack([tl.Layer(2.2, 2.2, 1.0, 1.0), tl.Layer(4.0, 4.0, 2.25, 2.25), L_AIR],
                   [0.5 * MM, 1.5 * MM], "pec", "halfspace", z_bottom=0.0)
    cases = ((COVERED, k_0 * (0.813e-3 * n_1 + 5.0e-3)), (R1, k_0 * 0.813e-3 * n_1),
             (two, k_0 * (0.5e-3 * math.sqrt(2.2) + 1.0e-3 * 3.0)))
    for stack, theta in cases:
        got = sweep._phase(stack, 3.2 * GHZ)
        assert abs(got - theta) <= PHASE_ABS, (got, theta)
        log("test_AD_153a_phase", len(stack.layers), error=abs(got - theta), theta=theta,
            tol=PHASE_ABS)

    recorder = Recorder(monkeypatch, filter_circuit(6))
    mesh, port_list = small_line()

    def method(stack, freqs=equal_points(NARROW)):
        recorder.fills.clear()
        recorder.all.clear()
        result = sweep.frequency_sweep(mesh, port_list, stack, freqs)
        assert result.phase == sweep._phase(stack, freqs[-1])
        reasons = [one for one in result.reported if "in place of 'smart'" in one]
        if result.method_used == "all":
            assert recorder.fills == [] and len(recorder.all) == 1 and len(reasons) == 1
            assert result.fills == freqs and result.history == () and result.resonances == ()
            return "all", reasons[0]
        assert recorder.all == [] and reasons == [] and len(recorder.fills) >= 5
        return "smart", ""

    assert sweep.THETA_MAX == math.pi / 4
    theta = sweep._phase(COVERED, NARROW[1])
    for limit, expected in ((theta, "all"), (math.nextafter(theta, 1.0), "smart")):
        monkeypatch.setattr(sweep, "THETA_MAX", limit)
        used, reason = method(COVERED)
        assert used == expected and ("theta" in reason) == (expected == "all")
    monkeypatch.setattr(sweep, "THETA_MAX", math.pi / 4)
    f_quarter = math.pi / 4 / (k_0 / (3.2 * GHZ) * (0.813e-3 * n_1 + 5.0e-3))
    for factor, expected in ((1.0 + 1.0e-9, "all"), (1.0 - 1.0e-9, "smart")):
        assert method(COVERED, equal_points((0.7 * f_quarter, factor * f_quarter)))[0] == expected
    for values in ((1.1, 1.1, 1.0, 1.0), (1.0, 1.0, 1.1, 1.1),
                   (1.0 - 1.0e-3j, 1.0 - 1.0e-3j, 1.0, 1.0), (1.1, 1.0, 1.0, 1.0),
                   (1.0, 1.1, 1.0, 1.0), (1.0, 1.0, 1.1, 1.0), (1.0, 1.0, 1.0, 1.1)):
        layers = [R1.layers[0], tl.Layer(*values)]
        used, reason = method(tl.Stack(layers, [H_1], "pec", "halfspace", z_bottom=0.0))
        assert used == "all" and "not air" in reason
    filled = tl.Stack([R1.layers[0], tl.Layer(1.1, 1.1, 1.0, 1.0)], [H_1], "pec", "pec",
                      z_bottom=0.0, z_top=2.0 * MM)
    assert method(filled)[0] == method(R1)[0] == "smart"


def test_AD_153a_choice(monkeypatch):
    """Which method runs (Sec. 2): "all" when asked for, no reason needed; "smart" from F = 9 on
    (Q397); F = 1 and 8 "all" with the reason in `reported`; `method`, `method_used`, `settings`
    (D50). Every refusal of Sec. 4a comes before the first fill, those of the ports with the
    messages of `ports.port_impedance`."""
    circuit = filter_circuit(11, lines=(1, 1), count=4)
    recorder = Recorder(monkeypatch, circuit)
    mesh, port_list = small_line()
    assert sweep.METHODS == ("smart", "all") and sweep.MIN_SMART == 9

    def run(count, **options):
        recorder.fills.clear()
        recorder.all.clear()
        freqs = equal_points(NARROW, count) if count > 1 else (2.5 * GHZ,)
        return freqs, sweep.frequency_sweep(mesh, port_list, R1, freqs, **options)

    freqs, result = run(51, method="all", tol=0.5, z0=50)
    assert (result.method, result.method_used) == ("all", "all")
    assert recorder.fills == [] and recorder.all == [freqs] and result.reported == ("from all",)
    assert result.fills == freqs and np.array_equal(result.freqs, freqs)
    assert result.error_sweep is None and result.error_tables is None
    assert (result.history, result.resonances, result.basis, result.back_substitutions) == (
        (), (), 0, 0)
    assert result.settings == {"method": "all", "tol": 0.5} and result.condition == 7.0
    for count in (1, 8):
        freqs, result = run(count)
        assert (result.method, result.method_used) == ("smart", "all")
        assert recorder.fills == [] and recorder.all == [freqs]
        assert len(result.reported) == 2 and any(
            f"{count} output frequencies" in one for one in result.reported)
        assert result.settings == {} and result.z.shape == result.s.shape == (count, 2, 2)
    freqs, result = run(9, table_options={}, orders={"pair_tol": 1.0e-7}, z_s=0.01, tol=0.02)
    assert (result.method, result.method_used, result.tol) == ("smart", "smart", 0.02)
    assert recorder.all == [] and result.fills == tuple(recorder.fills)
    assert 5 <= len(result.fills) <= 9 and "fill 5" in result.reported
    assert result.settings == {"tol": 0.02, "orders": {"pair_tol": 1.0e-7}, "z_s": 0.01}
    assert true_error(circuit, freqs, result.s) <= 0.02
    for i in range(9):
        assert np.max(np.abs(ports.s_matrix(result.z[i], 50.0) - result.s[i])) <= 1e-12
    assert result.phase == sweep._phase(R1, NARROW[1]) and result.z0 == 50.0

    good = {"mesh": mesh, "ports": port_list, "stack": R1, "freqs": equal_points(NARROW)}
    nan, inf = math.nan, math.inf
    no_decay = tl.Stack([tl.Layer(-3.0, 2.9, 1.0, 1.0), L_AIR], [H_1], "pec", "halfspace",
                        z_bottom=0.0)
    bad = [("freqs", value) for value in (
        [], 1.0e9, "1e9", None, [[1.0e9, 2.0e9]], np.ones((1, 1)), [0.0, 1.0e9], [-1.0, 1.0e9],
        [1.0e9, nan], [1.0e9, inf], [1.0e9, 1.0e9], [2.0e9, 1.0e9], [1.0e9, 2.0e9j], [True])]
    bad += [("method", value) for value in ("Smart", "", None, 1, b"all", ("smart",))]
    bad += [("accuracy", value) for value in ("High", "", None, 1, b"high", ("high",))]
    bad += [("tol", value) for value in (0.0, 1.0, -1.0e-3, 2.0, nan, inf, None, "1e-3", True, 1j)]
    bad += [("z0", value) for value in (0.0, -50.0, nan, inf, 50j, None)]
    bad += [("table_options", 3), ("table_options", [("tau_tab", 1.0e-5)]), ("orders", "n_f"),
            ("orders", 4), ("stack", None), ("stack", no_decay), ("mesh", mesh.cells),
            ("ports", []), ("ports", port_list[0]), ("ports", [None])]
    # a key that is not a str or names a positional argument of the call it is passed to
    for name, function in (("table_options", mom.mesh_kernels), ("orders", mom.z_matrix)):
        positional = [one.name for one in inspect.signature(function).parameters.values()
                      if one.kind is one.POSITIONAL_OR_KEYWORD]
        assert {"mesh", "stack", "omega"} <= set(positional)
        bad += [(name, {key: 1}) for key in (*positional, 3, None, b"tau_tab", ("n_f",))]
    for method in ("smart", "all"):
        for name, value in bad:
            recorder.fills.clear()
            recorder.all.clear()
            with pytest.raises(ValueError):
                sweep.frequency_sweep(**{**good, "method": method, name: value})
            assert recorder.fills == [] and recorder.all == [], (name, value)
    # the ports: what needs no table is refused here with the message of `port_impedance`
    first = port_list[0]
    off_ground = dataclasses.replace(first, z_g=0.1 * MM)
    beside = dataclasses.replace(first, x=-1.0 * MM)
    other_level = dataclasses.replace(first, z_p=0.5 * MM)
    above = dataclasses.replace(first, z_p=50.0 * MM)
    for port_case, text in (([first, off_ground], "ports[1].z_g"), ([beside, first], "no cell"),
                            ([first, other_level], "share one z_p"),
                            ([other_level], "not a level of the mesh"), ([above], "z_p")):
        for method in ("smart", "all"):
            recorder.fills.clear()
            recorder.all.clear()
            with pytest.raises(ValueError) as here:
                sweep.frequency_sweep(**{**good, "method": method, "ports": port_case})
            assert recorder.fills == [] and recorder.all == [] and text in str(here.value)
        if port_case[-1] in (off_ground, other_level) and len(port_case) == 2:
            with pytest.raises(ValueError) as there:  # checked before matrix and tables
                ports.port_impedance(mesh, port_case, None, None, None, R1, 1.0e10)
            assert str(there.value) == str(here.value)
    cover_ground = tl.Stack([L_AIR, R1.layers[0], L_AIR], [0.0, H_1], "halfspace", "pec",
                            z_top=9.0 * MM)
    with pytest.raises(ValueError, match="not on the bottom pec plane or bottom metal plane"):
        sweep.frequency_sweep(**{**good, "stack": cover_ground})
    assert recorder.fills == [] and recorder.all == []
    assert list(inspect.signature(sweep.frequency_sweep).parameters) == [
        "mesh", "ports", "stack", "freqs", "method", "tol", "z0", "z_s", "table_options", "orders",
        "work_dir", "engine", "accuracy", "keep_currents",
        "progress"]


@pytest.mark.parametrize("method", ("smart", "all"))
def test_AD_153a_choice_arguments(monkeypatch, method):
    """mesh, ports, stack, z_s (one value per cell), table_options, orders and engine reach every
    fill, or "all", as given (`==`), and z0 = 75 the S of the result: against direct solves with 75
    (tol)."""
    circuit = filter_circuit(11, lines=(1, 1), count=4)
    recorder = Recorder(monkeypatch, circuit)
    mesh, port_list = small_line()
    freqs = equal_points(NARROW, 21)
    z_s = (5.0, 0.5, 1.0, 20.0)
    options, orders = {"tau_tab": 1.0e-5, "n_max": 24}, {"pair_tol": 1.0e-6}
    result = sweep.frequency_sweep(mesh, port_list, R1, freqs, method=method, z0=75.0, z_s=z_s,
                                   table_options=options, orders=orders, engine="python")
    assert result.method_used == method and result.z0 == 75.0
    assert len(recorder.arguments) == (len(result.fills) if method == "smart" else 1)
    for one in recorder.arguments:
        assert one[0] is mesh and one[1] == tuple(port_list) and one[2] is R1
        assert one[3:] == (z_s, options, orders, "python")
    assert true_error(circuit, freqs, result.s, 75.0) <= sweep.SWEEP_TOL
    assert true_error(circuit, freqs, result.s, 50.0) > 0.05
    expected = {"z_s": z_s, "table_options": options, "orders": orders, "engine": "python"}
    assert result.settings == (expected if method == "smart" else {"method": "all", **expected})


# -------------------------------------------------------------------------- with pymom's matrices


def test_AD_153a_all():
    """Method "all" on a line of four cells at two frequencies `==` the public calls one by one:
    `mesh_kernels`, `port_kernels`, `z_matrix`, `port_impedance`, `s_matrix` (with z_s, orders and
    table_options passed on, and z0 = 75). Not independent."""
    mesh, port_list = small_line()
    freqs = (2.0 * GHZ, 2.5 * GHZ)
    options, orders = {"tau_tab": 1.0e-4}, {"pair_tol": 1.0e-6}
    result = sweep.frequency_sweep(mesh, port_list, R1, freqs, method="all", z0=75.0, z_s=0.02,
                                   table_options=options, orders=orders, engine="python")
    condition, residual, reported = [], [], set()
    for i, f in enumerate(freqs):
        omega = 2.0 * math.pi * f
        kernels = mom.mesh_kernels(mesh, R1, omega, engine="python", **options)
        port_tables = ports.port_kernels(mesh, port_list, kernels, R1, omega, engine="python")
        matrix = mom.z_matrix(mesh, kernels, R1, omega, z_s=0.02, orders=orders, engine="python")
        one = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, R1, omega,
                                   engine="python")
        assert np.array_equal(result.z[i], one.z)
        assert np.array_equal(result.s[i], ports.s_matrix(one.z, 75.0))
        condition.append(one.condition)
        residual.append(one.residual)
        reported |= set(matrix.reported) | set(one.reported)
    assert result.condition == max(condition) and result.residual == max(residual)
    assert result.reported == tuple(sorted(reported)) and len(reported) >= 2
    assert result.method_used == "all" and result.fills == freqs
    assert result.settings == {"method": "all", "z_s": 0.02, "table_options": options,
                               "orders": orders, "engine": "python"}


def test_AD_153a_fill():
    """One fill `==` the C, B and Z_dir of the public calls. Its `tau` is the setting `tau_tab` of
    the tables, not their stated accuracy: on a line under a cover (`COVERED`, 60 mm, 1 GHz) the G^A
    table states an accuracy above 1e3 (relative to |K| where G^A has died away), and `tau` is 1e-6
    (Sec. 7). A table with a piece accepted at the limit (n_max = 8, no halving) makes the fill
    `exhausted`."""
    mesh, port_list = small_line()
    f = 2.5 * GHZ
    omega = 2.0 * math.pi * f
    options, orders, z_s = {"tau_tab": 1.0e-4}, {"pair_tol": 1.0e-3}, (5.0, 0.5, 1.0, 20.0)
    one = sweep._fill(mesh, port_list, R1, f, z_s, options, orders, "python")
    kernels = mom.mesh_kernels(mesh, R1, omega, engine="python", **options)
    port_tables = ports.port_kernels(mesh, port_list, kernels, R1, omega, engine="python")
    matrix = mom.z_matrix(mesh, kernels, R1, omega, z_s=z_s, orders=orders, engine="python")
    public = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, R1, omega,
                                  engine="python")
    assert np.array_equal(one.c, matrix.matrix) and np.array_equal(one.b, public.b)
    assert np.array_equal(one.z_dir, public.z_dir)
    assert (one.tau, one.exhausted) == (1.0e-4, False)
    assert one.reported == tuple(sorted(set(matrix.reported) | set(public.reported)))
    limited = sweep._fill(mesh, port_list, R1, f, 0, {**options, "n_max": 8, "max_split": 0}, {})
    assert limited.exhausted and limited.tau == 1.0e-4

    line = strip([(0.0, 60.0 * MM, 20)], 1, 1.8 * MM)
    line_ports = [ports.FilamentPort(x, 0.9 * MM, H_1, 0.0) for x in (1.5 * MM, 58.5 * MM)]
    stated = [table.accuracy for table in mom.mesh_kernels(line, COVERED,
                                                           2.0 * math.pi * GHZ).values()]
    assert 1.0e3 < max(stated) < math.inf
    covered = sweep._fill(line, line_ports, COVERED, GHZ, 0, {}, {})
    assert covered.tau == tables.TAU_TAB and not covered.exhausted


def one_exhausted(monkeypatch, key):
    """Gives the table `key` of `mom.mesh_kernels` or `ports.port_kernels` the accuracy inf, as if
    a piece had been accepted at its limit (D93); no table for None."""
    for module, name in ((mom, "mesh_kernels"), (ports, "port_kernels")):
        def changed(*args, build=getattr(module, name), **options):
            built = build(*args, **options)
            return {one: dataclasses.replace(table, accuracy=math.inf) if one[0] == key else table
                    for one, table in built.items()}

        monkeypatch.setattr(module, name, changed)


@pytest.mark.parametrize("key", (None, "g_a_xx", "k_phi", "p_phi"))
def test_AD_153a_exhausted_table(monkeypatch, key):
    """One table with accuracy inf, whichever of the three (G^A, K^Phi, the port table): `_fill` is
    `exhausted`, and "all" reports it (Sec. 7, Q395), its two errors None; with none neither."""
    mesh, port_list = small_line()
    options = {"tau_tab": 1.0e-4}
    one_exhausted(monkeypatch, key)
    one = sweep._fill(mesh, port_list, R1, 2.5 * GHZ, 0, options, {})
    assert one.exhausted is (key is not None) and one.tau == 1.0e-4
    result = sweep.frequency_sweep(mesh, port_list, R1, [2.5 * GHZ], method="all",
                                   table_options=options)
    assert len([text for text in result.reported if "D93" in text]) == (0 if key is None else 1)
    assert result.error_sweep is None and result.error_tables is None


def test_AD_153a_mesh_small():
    """"smart" through the public entry with pymom's matrices: the line of four cells, 9 output
    points on 2.2 to 3.2 GHz, against "all": tol + `error_tables` (D140 (iv)). Independent of the
    interpolation, not of the matrices."""
    mesh, port_list = small_line()
    freqs = equal_points(NARROW, 9)
    options = {"tau_tab": 1.0e-5}
    result = sweep.frequency_sweep(mesh, port_list, R1, freqs, table_options=options)
    assert result.method_used == "smart" and 5 <= len(result.fills) <= 9
    every = sweep.frequency_sweep(mesh, port_list, R1, freqs, method="all", table_options=options)
    error = float(np.max(np.abs(result.s - every.s)))
    assert error <= sweep.SWEEP_TOL + result.error_tables
    assert np.max(np.abs(result.z - every.z)) <= 1.0e-3 * np.max(np.abs(every.z))
    assert result.condition > 1.0 and 0.0 < result.residual < 1.0e-10
    log("test_AD_153a_mesh_small", "4 cells", fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, error_tables=result.error_tables, tol=sweep.SWEEP_TOL)


def test_AD_153a_mesh_small_arguments():
    """The same with z0 = 75, a z_s per cell, orders of the product rule and a table option, all not
    the defaults: "smart" against "all" within tol + `error_tables`. The first three are visible:
    at one frequency S of "all" with z0 = 50, with the mean z_s in every cell, or with the default
    orders is more than 10 (tol + `error_tables`) away."""
    mesh, port_list = small_line()
    freqs = equal_points(NARROW, 9)
    given = {"z0": 75.0, "z_s": (5.0, 0.5, 1.0, 20.0), "table_options": {"tau_tab": 1.0e-5},
             "orders": {"n_o": 2, "n_u": 2, "n_r": 2}}
    result = sweep.frequency_sweep(mesh, port_list, R1, freqs, **given)
    assert result.method_used == "smart" and 5 <= len(result.fills) <= 9
    assert result.settings == {name: value for name, value in given.items() if name != "z0"}
    every = sweep.frequency_sweep(mesh, port_list, R1, freqs, method="all", **given)
    error = float(np.max(np.abs(result.s - every.s)))
    allowed = sweep.SWEEP_TOL + result.error_tables
    assert error <= allowed
    effects = {}
    for name, value in (("z0", 50.0), ("z_s", 6.625), ("orders", None)):
        other = sweep.frequency_sweep(mesh, port_list, R1, freqs[4:5], method="all",
                                      **{**given, name: value})
        effects[name] = float(np.max(np.abs(other.s[0] - result.s[4])))
        assert effects[name] > 10.0 * allowed, (name, effects[name])
    log("test_AD_153a_mesh_small_arguments", "4 cells", fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, error_tables=result.error_tables, tol=sweep.SWEEP_TOL,
        effects=effects)


def smart_against_all(mesh, port_list, stack, freqs, case):
    """One "smart" sweep against "all"; logged. Returns the smart result."""
    result = sweep.frequency_sweep(mesh, port_list, stack, freqs)
    assert result.method_used == "smart", result.reported
    every = sweep.frequency_sweep(mesh, port_list, stack, freqs, method="all")
    error = float(np.max(np.abs(result.s - every.s)))
    log("test_AD_153a_mesh", case, fills=len(result.fills), error=error,
        error_sweep=result.error_sweep, error_tables=result.error_tables, tol=sweep.SWEEP_TOL,
        history=result.history, resonances=[str(f_p) for f_p in result.resonances])
    assert error <= sweep.SWEEP_TOL + result.error_tables
    return result


@slow
def test_AD_153a_mesh():
    """"smart" against "all" with pymom's matrices, tol + `error_tables` (D140 (iv)); independent
    of the interpolation. (i) R1, strip 1.8 mm wide, a half-wave line of 31 mm between two feeds of
    12 mm, gaps 0.3 mm, ports 1.5 mm from the ends of the feeds, 3 cells across, 60 cells, N = 91:
    11 output points on 2.2 to 3.2 GHz; the line is found at 2.847 GHz. (ii) `COVERED`: a line of
    60 mm, 20 cells, 1 to 5.7 GHz (Q394: theta(6 GHz) = 0.82 is above pi/4), 26 output points: with
    the stated accuracy of the tables as tau (4e3, the G^A table) the sweep would stop at 5 fills
    with an error of 2.4e-3."""
    feed, line, gap = 12.0 * MM, 31.0 * MM, 0.3 * MM
    end = 2.0 * (feed + gap) + line
    mesh = strip([(0.0, feed, 4), (feed + gap, feed + gap + line, 12), (end - feed, end, 4)], 3,
                 1.8 * MM)
    assert (len(mesh.cells), len(mesh.rooftops)) == (60, 91)
    port_list = [ports.FilamentPort(x, 0.9 * MM, H_1, 0.0) for x in (1.5 * MM, end - 1.5 * MM)]
    result = smart_against_all(mesh, port_list, R1, equal_points(NARROW, 11), "half-wave line")
    assert len(result.resonances) == 1
    assert abs(result.resonances[0].real - 2.847 * GHZ) < 0.5e6  # the digits of the package
    covered = strip([(0.0, 60.0 * MM, 20)], 1, 1.8 * MM)
    port_list = [ports.FilamentPort(x, 0.9 * MM, H_1, 0.0) for x in (1.5 * MM, 58.5 * MM)]
    result = smart_against_all(covered, port_list, COVERED, equal_points((GHZ, 5.7 * GHZ), 26),
                               "covered line")
    assert len(result.fills) > 5


# =============================================================== the two splits, Sec. 4.1


SPLIT_ALPHA = [
    [(0.4885346773902862+0.07116945327324986j),
     (-0.20676602993294482-0.14148254458019274j)],
    [(-0.8013592228837656+0.023356493434978365j),
     (-0.11621227393211289+0.5153544181276608j)],
    [(0.1124468684870143-0.0924588975372168j),
     (1.3263412596510535-0.09709342022323438j)],
    [(0.19741269360715513+0.588417868870063j),
     (-0.43859038014755225+0.06875009988764522j)],
    [(0.2858369506117634-0.03530034718230303j),
     (0.37807951714116744-1.0424182583599553j)]]
SPLIT_RESIDUAL, SPLIT_CONDITION = 2.8008681278126255e-16, 3.3684061197440673
"""`mom.solve` of `test_AD_125_split`, printed on the base commit ed56f5e (before the split)."""


def test_AD_125_split():
    """`mom.solve`, split into the factorisation and the back-substitution (Sec. 4.1 item 1): alpha,
    residual and condition `==` the values printed on the base commit, for two right-hand sides and
    for one (1-D). Not independent."""
    matrix = [[1 / (i + j + 1) + 1j * ((3 * i * j + i + j) % 7) / 7 + (2.0 if i == j else 0)
               for j in range(5)] for i in range(5)]
    b = np.array([[1.0 + 0.5j, 0.25], [-2.0, 1j], [0.125, 3.0], [1j, -1.0], [0.5, 0.75 - 2j]])
    result = mom.solve(np.array(matrix), b)
    assert np.array_equal(result.alpha, SPLIT_ALPHA)
    assert (result.residual, result.condition) == (SPLIT_RESIDUAL, SPLIT_CONDITION)
    one = mom.solve(np.array(matrix), b[:, 0])
    assert one.alpha.shape == (5,) and np.array_equal(one.alpha, [row[0] for row in SPLIT_ALPHA])
    assert (one.residual, one.condition) == (SPLIT_RESIDUAL, SPLIT_CONDITION)


SPLIT_ARRAYS = {
    "z": [
        [(0.10792377795520636-46.89090682126496j),
         (0.07987878162094923-61.92487591356289j)],
        [(0.07987878162094925-61.9248759135629j),
         (0.1079237779552063-46.890906821264934j)]],
    "z_dir": [
        [(0.37443240396933464-181.43011290120305j),
         (-0.03406681419515399-0.37746029591426633j)],
        [(-0.03406681419515399-0.37746029591426633j),
         (0.37443240396933464-181.43011290120305j)]],
    "b": [
        [(0.3431802863300412-155.9154791022656j),
         (-0.004213046641094353+1.1549117573043461j)],
        [(0.06110588519335313-23.982261745718848j),
         (-0.06110588519335313+23.982261745718848j)],
        [(0.004213046641094353-1.1549117573043461j),
         (-0.3431802863300412+155.9154791022656j)]],
    "x": [
        [(0.7757062819580227-0.00018847920863711526j),
         (-0.30406304811120327+0.000141254162733084j)],
        [(0.5522141814116239-0.00021570458855435948j),
         (-0.552214181411624+0.00021570458855435948j)],
        [(0.3040630481112033-0.0001412541627330839j),
         (-0.7757062819580228+0.00018847920863711547j)]],
}
SPLIT_FIELDS = {
    "feed_cells": ((0,), (3,)),
    "feed_area": (4e-06, 4e-06),
    "side": (0.002, 0.002),
    "amplification": (3.869194072515987, 3.869194072515989),
    "reactance_estimate": (4.5160170465477165, None),
    "asymmetry": 7.105440910115233e-15,
    "residual": 2.666023648130599e-16,
    "condition": 6.26277983539025,
    "near": 4,
    "far": 3,
    "max_cell_d": 2.5,
    "reported": ("port 0: no feed size s, the feed area follows the mesh (D61)",),
    "settings": {"far_rule": "product",
                 "port_tables": {("p_phi", 0.0, 0.0008, 0.0008): {"tau_tab": 0.0001}}},
}
"""`port_impedance` of `test_AD_153_split`, printed on the base commit ed56f5e (before the
split); "far_rule", which is the rule of that commit, added to the settings with WP-08j-2."""


def test_AD_153_split():
    """`ports.port_impedance`, B, Z_dir and the reports moved into a private function (Sec. 4.1 item
    2) against the values printed on the base commit, for four cells of 2 mm in a row on 0.8 mm of
    eps_r 3.55, a port with r_0 and one with s, z_s = 0.01, tables at tau_tab = 1e-4, 3 GHz: every
    field without the matrix `==`; since WP-08n (the matrix equal to rounding, D151) z, x,
    amplification and condition within REL_SPLIT of the largest printed value of the field,
    asymmetry and residual at most REL_SPLIT; since WP-08o (the border rule on arrays, D153) z_dir,
    z_dir_jj (Q438) and b (Q439) as z. The far pairs by the product rule, as the values were printed
    (WP-08j-2). The two fields of WP-10d-2 are "python" and "". Not independent."""
    stack = tl.Stack([tl.Layer(EPS_1, EPS_1, 1.0, 1.0), L_AIR], [0.8e-3], bottom="pec",
                     z_bottom=0.0)
    mesh = mom.Mesh([(k * 2e-3, 0.0, (k + 1) * 2e-3, 2e-3, 0.8e-3) for k in range(4)])
    port_list = [ports.FilamentPort(1e-3, 1e-3, 0.8e-3, 0.0, r_0=0.2e-3),
                 ports.FilamentPort(7e-3, 1e-3, 0.8e-3, 0.0, s=2e-3)]
    omega = 2 * math.pi * 3e9
    kernels = mom.mesh_kernels(mesh, stack, omega, tau_tab=1e-4)
    port_tables = ports.port_kernels(mesh, port_list, kernels, stack, omega)
    matrix = mom.z_matrix(mesh, kernels, stack, omega, z_s=0.01, orders={"far_rule": "product"},
                          engine="python")
    result = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, stack, omega,
                                  engine="python")
    printed = {**SPLIT_ARRAYS, **SPLIT_FIELDS, "engine": "python", "engine_reason": "",
               "z_dir_jj": [SPLIT_ARRAYS["z_dir"][j][j] for j in range(2)]}
    for name in ("z", "x", "amplification", "condition", "z_dir", "z_dir_jj", "b"):
        value = np.asarray(printed.pop(name))
        found = np.asarray(getattr(result, name))
        assert found.shape == value.shape, name
        dev = float(np.max(np.abs(found - value)) / np.max(np.abs(value)))
        M.log("AD_153_split", name, dev=dev, tol=REL_SPLIT)
        assert dev <= REL_SPLIT, (name, dev)
    for name in ("asymmetry", "residual"):
        del printed[name]
        assert 0.0 <= getattr(result, name) <= REL_SPLIT, name
    for name, value in printed.items():
        if name in SPLIT_ARRAYS:
            assert np.array_equal(getattr(result, name), value), name
        else:
            assert getattr(result, name) == value, name
    assert {one.name for one in dataclasses.fields(result)} == {*SPLIT_ARRAYS, *SPLIT_FIELDS,
                                                                "z_dir_jj", "engine",
                                                                "engine_reason"}


# =========================================== the currents on request (AD-125c), Sec. 4c (WP-08r)


def hidden_circuit(seed, count=120):
    """As `weak_circuit`, but the line couples to the ports only 1e-5 to 1e-4 times as strongly as
    the strongest of the `count` other resonators."""
    rng = np.random.default_rng(seed)
    f_in = rng.uniform(NARROW[0] + 0.03 * GHZ, NARROW[1] - 0.03 * GHZ, 1)
    q_in = 10.0 ** rng.uniform(5.0, 6.0, 1)
    f_out, q_out, b_out = background(rng, NARROW, count, 2)
    b_in = np.max(np.abs(b_out)) * 10.0 ** rng.uniform(-5.0, -4.0, (1, 2))
    return resonators(rng, np.concatenate([f_in, f_out]), np.concatenate([q_in, q_out]),
                      np.vstack([b_in, b_out]), 2.7 * GHZ, f_in)


def kept(circuit, band, tol=1.0e-3, count=51, **options):
    """`_smart` that keeps its currents, `count` equally spaced output points."""
    result = sweep._smart(fill_of(circuit), equal_points(band, count), tol, Z0,
                          keep_currents=True, **options)
    assert result.stopped in ("tol", "tables"), result.reported
    return result


def direct_currents(circuit, f):
    """(Z, X) of the exact circuit by a direct solve: X = C^-1 B, Z = Z_dir - B^T X."""
    c, b, z_dir = circuit.matrices(f)
    x = np.linalg.solve(c, b)
    return z_dir - b.T @ x, x


def port_loaded(z, x):
    """The currents with a generator of 1 V behind Z_0 at one port and Z_0 at the others, column m
    for the generator at port m: the filament currents are I = (Z + Z_0)^-1, the strips carry
    X I."""
    return x @ np.linalg.inv(z + Z0 * np.eye(len(z)))


def column_error(got, expected):
    """The largest error of a column, relative to the length of that column."""
    return float(np.max(np.linalg.norm(got - expected, axis=0)
                        / np.linalg.norm(expected, axis=0)))


def currents_error(currents, circuit, freqs):
    """The largest error of the currents of loaded ports at `freqs` against direct solves."""
    return max(column_error(port_loaded(*currents.at(f)),
                            port_loaded(*direct_currents(circuit, f))) for f in freqs)


def exact_interpolated(xs, matrices, f):
    """sum_m x_m/f prod_{k != m} (f - x_k)/(x_m - x_k) Q(x_m) for each of the three matrices that
    `matrices` gives at x_m (Sec. 3)."""
    total = [0.0, 0.0, 0.0]
    for m, x_m in enumerate(xs):
        weight = x_m / f * math.prod((f - x_k) / (x_m - x_k) for k, x_k in enumerate(xs) if k != m)
        total = [one + weight * q for one, q in zip(total, matrices(x_m))]
    return total


def test_AD_125c_identity():
    """X - X_V = C^-1 R (AD-125c) on random complex symmetric matrices, N = 40, 3 ports, at four
    fills, with a random V of 12 columns, at frequencies between the fills. The test forms C and B
    at f with the weights of Sec. 3, y = (V^T C V)^-1 V^T B and R = B - C V y; X_V is that of
    `SweepCurrents.at`. V random and complex: far from X (X_V is off by more than a tenth), so that
    a conjugated V, or any other y, does not fit."""
    rng = np.random.default_rng(1250)

    def random(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    n, r, m = 40, 12, 3
    xs = (2.2 * GHZ, 3.2 * GHZ, 2.7 * GHZ, 2.45 * GHZ)
    fills = {}
    for x in xs:
        c, z_dir = random(n, n), random(m, m)
        fills[x] = (0.5 * (c + c.T) + 12.0 * np.eye(n), random(n, m), 0.5 * (z_dir + z_dir.T))
    v = np.linalg.qr(random(n, r))[0]
    reduced = [sweep._Sample(x, v.T @ c @ v, v.T @ b, z_dir) for x, (c, b, z_dir) in fills.items()]
    currents = sweep._currents_of(types.SimpleNamespace(v=v, reduced=reduced), NARROW, 0.5)
    assert (currents.band, currents.freqs, currents.residual) == (NARROW, None, 0.5)
    worst = 0.0
    for f in (*xs, 2.3 * GHZ, 2.6 * GHZ, 2.9 * GHZ, 3.1 * GHZ):
        c, b, z_dir = exact_interpolated(xs, fills.__getitem__, f)
        y = np.linalg.solve(v.T @ c @ v, v.T @ b)
        left = np.linalg.solve(c, b - c @ (v @ y))
        exact = np.linalg.solve(c, b)
        z, x_v = currents.at(f)
        assert x_v.shape == (n, m) and column_error(x_v, exact) > 0.1
        worst = max(worst, float(np.max(np.abs(exact - x_v - left)) / np.max(np.abs(exact))),
                    float(np.max(np.abs(z - (z_dir - (v.T @ b).T @ y))) / np.max(np.abs(z))))
    assert worst <= REL_125A
    log("test_AD_125c_identity", "random", rel=worst, tol=REL_125A)


@pytest.mark.parametrize("family, band, count", (
    ("filter", NARROW, 8), ("filter", NARROW, 30), ("filter", WIDE, 8), ("filter", WIDE, 30),
    ("weak", NARROW, 22)))
def test_AD_125c_circuits(family, band, count):
    """The currents of loaded ports, the generator at each of the two ports in turn, from a sweep
    with tol = 1e-3, at 101 frequencies and at the exact loaded resonances of ten circuits against
    direct solves: 5e-3 of the length of each vector. V is complete in most of them (r = N): the
    test is one of the interpolation, the ports and the transposes, not of the basis."""
    worst, complete = (0.0, None), 0
    for seed in range(10):
        circuit = (weak_circuit(seed) if family == "weak"
                   else filter_circuit(seed, band, count=count))
        result = kept(circuit, band)
        freqs = [*equal_points(band, 101), *(f_p.real for f_p in circuit.loaded()
                                             if band[0] <= f_p.real <= band[1])]
        assert len(freqs) > 101
        worst = max(worst, (currents_error(result.currents, circuit, freqs), seed))
        complete += result.basis == len(circuit.b)
    assert worst[0] <= X_ERROR, worst
    log("test_AD_125c_circuits", (family, band, count), error=worst, complete=complete, tol=X_ERROR)


@pytest.mark.parametrize("case", ("weak", "broad"))
def test_AD_125c_after_sweep(case):
    """V, the samples and the fills of the result belong together, N = 121 and 120, r < N: with C
    and B formed here from the exact matrices at **all** `fills` with the weights of Sec. 3, X - V y
    = C^-1 R at five frequencies (1e-9). y is formed here too, from C, B and the V kept: with the y
    of `at` the equation holds whatever y is (spec issue WP-08r-1). The y of `at`, V^H X_V, is
    checked by itself: V^T R = 0. And `residual` is the largest ||R||/||B|| on the grid of the last
    resonances (Sec. 5), formed here."""
    circuit, band = (weak_circuit(5, count=120), NARROW) if case == "weak" else (
        filter_circuit(3, BROAD, lines=(3, 3), count=117), BROAD)
    result = kept(circuit, band)
    currents, v = result.currents, result.currents.v
    assert v.shape == (len(circuit.b), result.basis) and result.basis < len(circuit.b) >= 120
    assert tuple(one.x for one in currents.samples) == result.fills
    assert (currents.band, currents.freqs) == (band, None)
    worst = check_after_sweep(currents, result.fills, circuit.matrices,
                              [band[0] + part * (band[1] - band[0])
                               for part in (0.03, 0.21, 0.48, 0.77, 0.96)])
    grid = set(np.linspace(*band, sweep.N_GRID))
    for f_p in result.resonances:
        for k in sweep.POLE_POINTS:
            grid |= {f_p.real - k * abs(f_p.imag), f_p.real + k * abs(f_p.imag)}
    ratios = []
    for f in sorted(f for f in grid if band[0] <= f <= band[1]):
        c, b, _ = exact_interpolated(result.fills, circuit.matrices, f)
        ratios.append(np.linalg.norm(b - c @ currents.at(f)[1]) / np.linalg.norm(b))
    assert abs(currents.residual - max(ratios)) <= 1.0e-6 * max(ratios)
    log("test_AD_125c_after_sweep", case, n=len(v), basis=result.basis, rel=worst,
        residual=currents.residual, residual_here=max(ratios), tol=REL_AFTER)


def check_after_sweep(currents, fills, matrices, freqs):
    """The two equations of `test_AD_125c_after_sweep` at `freqs`; returns the larger error."""
    v, worst = currents.v, 0.0
    for f in freqs:
        assert f not in fills
        c, b, z_dir = exact_interpolated(fills, matrices, f)
        y = np.linalg.solve(v.T @ c @ v, v.T @ b)
        exact = np.linalg.solve(c, b)
        z, x_v = currents.at(f)
        left = np.linalg.solve(c, b - c @ (v @ y))
        size = np.max(np.abs(exact))
        worst = max(worst, float(np.max(np.abs(exact - x_v - left)) / size),
                    float(np.max(np.abs(v.T @ (b - c @ x_v))) / np.max(np.abs(v.T @ b))),
                    float(np.max(np.abs(z - (z_dir - b.T @ (v @ y)))) / np.max(np.abs(z))))
    assert worst <= REL_AFTER
    return worst


def test_AD_125c_hidden():
    """What the docstring of `SweepCurrents` warns of (D180): a line with Q = 5.7e5 that couples to
    the ports 1e-5 to 1e-4 times as strongly as others, among 120 of them. S is right to tol = 1e-3
    also there, the currents at that resonance are wrong by more than a tenth, and `residual` is
    small."""
    circuit = hidden_circuit(10)
    result = kept(circuit, NARROW)
    freqs = sorted({*equal_points(NARROW, 101), *line_points(circuit, NARROW)})
    check_passive(circuit, freqs)
    error_s = true_error(circuit, freqs, [s_of(result.currents.at(f)[0]) for f in freqs])
    error = currents_error(result.currents, circuit, freqs)
    log("test_AD_125c_hidden", 10, n=len(circuit.b), basis=result.basis, error=error,
        error_s=error_s, error_sweep=result.error_sweep, residual=result.currents.residual)
    assert len(circuit.b) >= 120 and error_s <= 1.0e-3
    assert error > 0.1 and result.currents.residual < 0.01


def test_AD_125c_output():
    """Z of `at` at every output frequency, the fills f_min, f_max and the middle among them, is
    `SweepResult.z` there, bit for bit (Sec. 4a): the same function on the same samples. One value
    outside the list gives another Z."""
    for circuit, band in ((filter_circuit(6, BROAD, count=30), BROAD), (weak_circuit(3), NARROW)):
        result = kept(circuit, band)
        freqs = equal_points(band)
        assert sum(f in result.fills for f in freqs) >= 3
        for f, z in zip(freqs, result.z):
            assert np.array_equal(result.currents.at(f)[0], z), f
        assert not np.array_equal(result.currents.at(math.nextafter(freqs[7], 0.0))[0], result.z[7])


@pytest.mark.parametrize("case", ("circuit", "mesh"))
def test_AD_125c_unchanged(case, monkeypatch):
    """Every field of the result but `settings` and `currents` `==` with and without
    `keep_currents` and `progress`, bit for bit: `_smart` on a circuit, `frequency_sweep` on the
    line of four cells with the matrices of Python (its tables made once per frequency, to save
    time).
    Not independent."""
    tables_once(monkeypatch)

    def run(**options):
        if case == "circuit":
            return sweep._smart(fill_of(filter_circuit(6, BROAD, count=30)), equal_points(BROAD),
                                1.0e-4, Z0, **options)
        return sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW, 9), engine="python",
                                     table_options={"tau_tab": 1.0e-4}, **options)

    told = []
    plain, other = run(), run(keep_currents=True, progress=told.append)
    assert len(told) == len(plain.fills)
    same_fields(other, plain, but=("settings", "currents"))
    assert plain.currents is None and isinstance(other.currents, sweep.SweepCurrents)
    if case == "mesh":
        assert plain.method_used == "smart" and "keep_currents" not in plain.settings
        assert other.settings == {**plain.settings, "keep_currents": True}


def tables_once(monkeypatch):
    """Kernel and port tables made once per frequency while the arguments stay the same."""
    made = {}
    for module, name in ((mom, "mesh_kernels"), (ports, "port_kernels")):
        def once(*args, build=getattr(module, name), name=name, **options):
            key = (name, args[-1], repr(options))
            if key not in made:
                made[key] = build(*args, **options)
            return made[key]

        monkeypatch.setattr(module, name, once)


def only_numbers(value, unknowns):
    """Asserts that `value` holds numbers and arrays only (in tuples), each array with memory of its
    own and none N x N."""
    if isinstance(value, tuple):
        for one in value:
            only_numbers(one, unknowns)
    elif isinstance(value, np.ndarray):
        assert value.dtype == complex and value.base is None
        assert value.shape.count(unknowns) <= 1, value.shape
    else:
        assert value is None or type(value) is float, value


def test_AD_125c_pickle():
    """`at` after `pickle` there and back `==`; nothing in it but numbers and arrays, no array N x N
    (N = 121, r < N): 16 N r bytes and little more."""
    circuit = weak_circuit(5, count=120)
    result = kept(circuit, NARROW)
    currents, n = result.currents, len(circuit.b)
    assert result.basis < n
    for field in dataclasses.fields(currents):
        only_numbers(getattr(currents, field.name), n)
    text = pickle.dumps(currents)
    small = sum(one.c.nbytes + one.b.nbytes + one.z_dir.nbytes for one in currents.samples)
    assert len(text) <= 16 * n * result.basis + small + 4000
    back = pickle.loads(text)
    for f in (NARROW[0], 2.41 * GHZ, 2.7 * GHZ, 3.13 * GHZ, NARROW[1]):
        for one, other in zip(back.at(f), currents.at(f)):
            assert np.array_equal(one, other)
    assert (back.band, back.freqs, back.residual) == (currents.band, None, currents.residual)


@pytest.mark.parametrize("case", ("all", "fall-back", "one"))
def test_AD_125c_all(monkeypatch, case):
    """"all" on a line of four cells, asked for, after a smart attempt that reached the cap of the
    fills, and at one frequency: X at the output frequencies against a direct solve with the matrix
    and B of the public calls (1e-9), port by port, Z `==` that of the result. The ports lie in the
    first and the third cell, so they are no mirror images: exchanged ports are wrong in X and in Z,
    also with the unknowns in reverse order. Another f is refused and the nearest output frequency
    named; the arrays given out are copies."""
    tables_once(monkeypatch)
    mesh, port_list = small_line()
    port_list[1] = ports.FilamentPort(5.0 * MM, 1.0 * MM, H_1, 0.0)
    options = {"tau_tab": 1.0e-4}
    freqs = equal_points(NARROW, 9) if case == "fall-back" else (2.2 * GHZ, 2.5 * GHZ, 3.2 * GHZ)
    if case == "fall-back":
        monkeypatch.setattr(sweep, "FILLS_MAX", 4)
    freqs = freqs[1:2] if case == "one" else freqs
    result = sweep.frequency_sweep(mesh, port_list, R1, freqs, table_options=options,
                                   method="all" if case == "all" else "smart", keep_currents=True)
    assert result.method_used == "all" and len(result.fills) == (4 if case == "fall-back"
                                                                 else len(freqs))
    currents, worst = result.currents, 0.0
    assert (currents.band, currents.freqs, currents.residual) == (
        (freqs[0], freqs[-1]), freqs, None)
    for i in sorted({0, len(freqs) // 2, len(freqs) - 1}):
        omega = 2.0 * math.pi * freqs[i]
        kernels = mom.mesh_kernels(mesh, R1, omega, **options)
        port_tables = ports.port_kernels(mesh, port_list, kernels, R1, omega)
        matrix = mom.z_matrix(mesh, kernels, R1, omega)
        one = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, R1, omega)
        z, x = currents.at(freqs[i])
        assert np.array_equal(z, result.z[i]) and x.shape == one.b.shape == (3, 2)
        exact = np.linalg.solve(matrix.matrix, one.b)
        for m in range(2):
            worst = max(worst, column_error(x[:, [m]], exact[:, [m]]),
                        column_error(z[:, [m]], one.z[:, [m]]))
        for other in (exact[:, ::-1], exact[::-1, ::-1]):  # the board tells the ports apart
            assert column_error(other, exact) > 0.01
        assert column_error(one.z[::-1, ::-1], one.z) > 0.01
        x[:], z[:] = 0.0, 0.0
        assert np.any(currents.at(freqs[i])[1]) and np.any(currents.at(freqs[i])[0])
    assert worst <= X_ERROR_ALL
    for field in dataclasses.fields(currents):
        if field.name != "freqs":
            only_numbers(getattr(currents, field.name), None)
    if case != "one":
        near = freqs[1] + 0.4 * (freqs[2] - freqs[1])
        with pytest.raises(ValueError, match=re.escape(f"the nearest is {freqs[1]!r} Hz")):
            currents.at(near)
        with pytest.raises(ValueError, match=re.escape(f"the nearest is {freqs[2]!r} Hz")):
            currents.at(math.nextafter(freqs[2], 0.0))
    with pytest.raises(ValueError, match="outside the band"):
        currents.at(math.nextafter(freqs[-1], math.inf))
    log("test_AD_125c_all", case, error=worst, tol=X_ERROR_ALL)


def test_AD_125c_refused(monkeypatch):
    """The errors of `at` (f not a finite number, outside the band, H singular) and of
    `keep_currents` and `progress`, the latter two before any table."""
    currents = kept(filter_circuit(11, lines=(1, 1), count=4), NARROW).currents
    for bad in (math.nan, math.inf, None, "2.5e9", 2.5e9j, True, [2.5e9]):
        with pytest.raises(ValueError, match="^f must be a finite real number"):
            currents.at(bad)
    for bad in (math.nextafter(NARROW[0], 0.0), math.nextafter(NARROW[1], math.inf), 0.0, -2.5e9):
        with pytest.raises(ValueError, match="outside the band of the sweep") as error:
            currents.at(bad)
        assert repr(float(bad)) in str(error.value) and repr(NARROW[1]) in str(error.value)
    for good in (*NARROW, int(2.5e9), np.float64(2.5e9)):
        assert np.all(np.isfinite(currents.at(good)[1]))
    singular = dataclasses.replace(currents, samples=tuple(
        one._replace(c=np.zeros_like(one.c)) for one in currents.samples))
    with pytest.raises(ValueError, match=r"singular at f = 2500000000\.0 Hz"):
        singular.at(2.5e9)

    recorder = Recorder(monkeypatch, filter_circuit(11, lines=(1, 1), count=4))
    for method in ("smart", "all"):
        for bad in (None, 1, "yes", np.True_):
            with pytest.raises(ValueError, match="keep_currents must be a bool"):
                sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW), method=method,
                                      keep_currents=bad)
        for bad in (1, "told", True, []):
            with pytest.raises(ValueError, match="progress must be None or a function"):
                sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW), method=method,
                                      progress=bad)
    assert recorder.fills == [] and recorder.all == []


# ================================================= how far a sweep is (AD-153a, WP-08r Sec. 4)


def test_AD_153a_progress(monkeypatch):
    """One call per fill, `done` 1, 2, ..., f the fill, `change` None for the first three and then
    the entry of `history`; "all" (the matrices of pymom, the line of four cells): one call per
    output frequency, with `total`. The calls come in the thread of the caller, each before the next
    fill: those of the first three at once, of every other one after it has been judged; with "all"
    each after the solve of its frequency and before the next solve."""
    circuit, order = filter_circuit(6, BROAD, count=30), []
    plain = fill_of(circuit)

    def fill(f):
        order.append(("fill", f))
        return plain(f)

    def tell(one):
        assert threading.get_ident() == here
        order.append(("told", one.f))
        told.append(one)

    here, told = threading.get_ident(), []
    result = sweep._smart(fill, equal_points(BROAD), 1.0e-4, Z0, progress=tell)
    assert result.stopped == "tol" and len(result.fills) >= 6
    assert told == [sweep.SweepProgress(kind="fill", f=f, done=i + 1, total=None,
                                        change=result.history[i - 3] if i >= 3 else None,
                                        goal=1.0e-4, step=None)
                    for i, f in enumerate(result.fills)]
    assert order == [(what, f) for f in result.fills for what in ("fill", "told")]
    with pytest.raises(dataclasses.FrozenInstanceError):
        told[0].done = 2

    solve = ports.port_impedance

    def port_impedance(mesh, port_list, matrix, kernels, port_tables, stack, omega, **options):
        one = solve(mesh, port_list, matrix, kernels, port_tables, stack, omega, **options)
        order.append(("solved", omega))
        return one

    monkeypatch.setattr(ports, "port_impedance", port_impedance)
    told.clear()
    order.clear()
    freqs = (2.2 * GHZ, 2.5 * GHZ)
    result = sweep.frequency_sweep(*small_line(), R1, freqs, method="all", progress=tell,
                                   table_options={"tau_tab": 1.0e-4})
    assert result.currents is None
    assert told == [sweep.SweepProgress("frequency", f, i + 1, 2, None, None)
                    for i, f in enumerate(freqs)]
    assert order == [one for f in freqs for one in (("solved", 2.0 * math.pi * f), ("told", f))]


def test_AD_153a_progress_fall_back(monkeypatch):
    """A smart sweep at the cap of the fills: the fills first, then `kind` "frequency" with `done`
    from 1 again; the sweep in between has no other call. A basis step that gives up at the fifth
    fill (`BASIS_BLOCKS`): that fill is never judged and not told (spec issue WP-08r-2)."""
    tables_once(monkeypatch)
    freqs = equal_points(NARROW, 9)
    told = []

    def run():
        told.clear()
        return sweep.frequency_sweep(*small_line(), R1, freqs, table_options={"tau_tab": 1.0e-4},
                                     progress=told.append)

    monkeypatch.setattr(sweep, "FILLS_MAX", 4)
    result = run()
    assert result.method_used == "all" and len(result.fills) == 4 and len(result.history) == 1
    fills = [sweep.SweepProgress("fill", f, i + 1, None, change, sweep.SWEEP_TOL)
             for i, (f, change) in enumerate(zip(result.fills,
                                                 (None, None, None, *result.history)))]
    solved = [sweep.SweepProgress("frequency", f, i + 1, 9, None, None)
              for i, f in enumerate(freqs)]
    assert told == fills + solved

    monkeypatch.undo()
    tables_once(monkeypatch)
    basis = sweep._basis

    def gives_up(space, *rest):
        step = basis(space, *rest)
        return step._replace(enough=len(space.fills) < 5)

    monkeypatch.setattr(sweep, "_basis", gives_up)
    result = run()
    assert result.method_used == "all" and len(result.fills) == 5
    assert [(one.kind, one.f, one.done) for one in told] == [
        *(("fill", f, i + 1) for i, f in enumerate(result.fills[:4])),
        *(("frequency", f, i + 1) for i, f in enumerate(freqs))]


def test_AD_153a_progress_raises(monkeypatch, tmp_path):
    """An exception from `progress` at the fourth fill comes out unchanged, the fifth fill is not
    made and the folder of the files is gone; one from "all" comes out as well."""
    class Stop(Exception):
        pass

    stop, seen = Stop("enough"), []

    def tell(one):
        seen.append((one.kind, len(files_in(tmp_path)[1])))
        if one.done == 4:
            raise stop

    recorder = Recorder(monkeypatch, filter_circuit(6, NARROW, count=30))
    monkeypatch.setattr(sweep, "PARK_FROM", 1)
    with pytest.raises(Stop) as error:
        sweep.frequency_sweep(*small_line(), R1, equal_points(NARROW), work_dir=tmp_path,
                              progress=tell)
    assert error.value is stop and not hasattr(stop, "__notes__")
    assert len(recorder.fills) == 4 and recorder.all == []
    assert [kind for kind, _ in seen] == ["fill"] * 4 and seen[-1][1] == 5  # and the factors
    assert os.listdir(tmp_path) == []

    def at_once(one):
        raise stop

    monkeypatch.undo()
    with pytest.raises(Stop) as error:
        sweep.frequency_sweep(*small_line(), R1, (2.2 * GHZ, 2.5 * GHZ), method="all",
                              table_options={"tau_tab": 1.0e-4}, progress=at_once)
    assert error.value is stop
