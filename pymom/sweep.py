"""Z(f) and S(f) of a circuit over a frequency band from few fills (ladder rung 6).

Rung 6, WP-08b-1, WP-08q, WP-10c-2, WP-08r (spec/algorithms/frequency-sweep.md; D138, D139, D161,
D167, D170, D180):
`frequency_sweep` gives the port impedance Z and the scattering matrix S at the output frequencies
of the user, by one of two methods (`METHODS`):
- "smart": C, B and Z_dir (port-excitation.md Sec. 4.4) are filled at a few frequencies, in
  between f times each of them is a polynomial in f (Sec. 3, AD-126a; all three hold a part with
  1/f, which a polynomial follows badly); one factorisation, of the matrix C_0 at the band
  middle, gives a basis V in which the N x N system is solved at every other frequency
  (Sec. 4, AD-125a); the resonances of the circuit loaded by Z_0 come from one eigenproblem and
  put grid points where S changes fast (Sec. 5, AD-125b); the next fill goes where the newest
  one changed S most, times the distance from it, until two fills in a row change S by less
  than the tolerance or than the error of the tables (Sec. 6, 7, AD-153a);
- "all": tables, fill and solve at every output frequency (AD-153, by the public functions of
  `pymom.mom` and `pymom.ports`), also in place of "smart" where "smart" is not allowed or
  does not finish (Sec. 2); the result says so.

The loop (`_smart`) knows no mesh, stack or table: it takes a function f -> (C, B, Z_dir, ...).

WP-08l (Sec. 4a, D148): from `PARK_FROM` unknowns on, every C(x_m) and the factors of C_0 lie in
files between their uses (`_Files`), and while a fill is made no matrix of the sweep is in memory.
The operations, their order and so the numbers are the same.

WP-08m (Sec. 4a, D149): under WSL (Linux inside Windows) the files of a sweep that can need more
than `WSL_FILES` bytes go to the temporary folder of the Windows user (`_files_folder`).

WP-10c-2 (Sec. 4b, D167): from `LARGE_FROM` unknowns on, where the C++ can be used, the matrices
stay there (`_Board`) and the basis comes from solutions with the compressed factors of every fill
(`_large`): no files, never a full matrix. Resonances, interpolation, choice of the fills and errors
are the same functions. `_large` knows no mesh either.

WP-12a (metal-loss.md Sec. 6): with metal data as `z_s` (`pymom.metal.Metal`, or a dict of them by
level) Z_s of every cell is computed at the frequency of each fill.

WP-08r (Sec. 4c, D180): on request the result keeps what gives the currents of the strips
(`SweepCurrents`): with "smart" at any frequency of the band, without a bound for their error. And
the sweep can tell a function of the caller how far it is (`SweepProgress`).

Frequencies are in Hz. Conventions (spec/conventions.md): e^{j omega t}, SI units; transposes
are not conjugated (C = C^T, AD-126). Input checks: `pymom._checks` (Q148), at the entry of
`frequency_sweep` and of `SweepCurrents.at` only.
"""

import cmath
import math
import numbers
import os
import pickle
import platform
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
import scipy.linalg

from pymom import _checks, _native, greens, metal, mom, tl
from pymom import ports as pymom_ports

SWEEP_TOL = 1.0e-3
"""Default tolerance of `frequency_sweep` on |Delta S| (each entry; frequency-sweep.md Sec. 6 c).
Overridden by the argument `tol` (user accuracy control).

Implements: AD-153a
Decision: D139
"""
FILLS_MAX = 24
"""Largest number of fills of a "smart" sweep (Sec. 6 e): without a stop at min(FILLS_MAX, F)
fills, "all" runs.

Implements: AD-153a
Decision: D139
"""
FILL_DISTANCE = 0.005
"""A grid point closer than FILL_DISTANCE times the band to a fill is not taken as the next fill
(Sec. 6 d).

Implements: AD-153a
Decision: D139
"""
BASIS_FRACTION = 0.1
"""The basis V is good enough when a block changes S by less than BASIS_FRACTION times the
tolerance (Sec. 4 d); the same amount is added to `SweepResult.error_sweep` (Sec. 6 c).

Implements: AD-125a
Decision: D139
"""
BASIS_RESIDUAL = 0.1
"""Largest ||R||/||B|| at any grid point at which the basis step may stop (Sec. 4 d).

Implements: AD-125a
Decision: D139
"""
BASIS_BLOCKS = 40
"""Largest number of blocks C_0^-1 R of one basis step (Sec. 4 d); when more are needed, "all"
runs.

Implements: AD-125a
Decision: D139
"""
BASIS_DROP = 1.0e-12
"""A column of a block that is shorter than BASIS_DROP times its length before after it was made
orthogonal to V is left out (Sec. 4 c).

Implements: AD-125a
Decision: D139
"""
N_GRID = 51
"""Number of equally spaced points of the grid on which S is judged, ends of the band included
(Sec. 5).

Implements: AD-125b
Decision: D139
"""
POLE_POINTS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0)
"""Grid points at a resonance f_p: Re f_p +- k |Im f_p| for each k of POLE_POINTS (Sec. 5).

Implements: AD-125b
Decision: D139
"""
POLE_WIDTH = 0.1
"""A resonance with |Im f_p| of POLE_WIDTH times the band or more needs no grid points of its own
and is not kept (Sec. 5).

Implements: AD-125b
Decision: D139
"""
POLE_SHIFT = -0.25j
"""sigma, the shift of the eigenproblem of the resonances on the band mapped to [-1, 1], t = sigma +
1/mu (Sec. 5): below the band, where a passive circuit has no resonance.

Implements: AD-125b
Decision: D170
"""
POLE_INFINITE = 1.0e-9
"""An eigenvalue |mu| <= POLE_INFINITE is at infinity and dropped (Sec. 5); in the form of size
(n + 1)(r + M) one alpha/beta with |beta| <= POLE_INFINITE |alpha|.

Implements: AD-125b
Decision: D170
"""
POLE_AMPLIFICATION = 1000
"""Largest sum|v_m d_m|/|sum v_m d_m|, the growth of rounding by fills close together, up to which
the resonances come from the eigenproblem of size n (r + M); above it from that of size
(n + 1)(r + M), which is slower and keeps more digits there (Sec. 5).

Implements: AD-125b
Decision: D170
"""
THETA_MAX = math.pi / 4
"""Electrical thickness theta(f_max) of the stack (`_phase`) from which on "all" runs in place of
"smart": a mode of the stack may start in or near the band (Sec. 2).

Implements: AD-126a
Decision: D139
"""
MIN_SMART = 9
"""Smallest number of output frequencies for which "smart" runs (Sec. 2; Q397): it needs at least
five fills, usually 5 to 8.

Implements: AD-153a
Decision: D139
"""
TABLE_FACTOR = 2.0
"""Factor on the table error E(f) in the limit of the stop, max(tol, TABLE_FACTOR E(f))
(Sec. 6 c): the change of S compares two fits, each with the error of the tables.

Implements: AD-153a
Decision: D139
"""

WIDE_BAND = 10
"""f_max/f_min above which `reported` says that `SweepResult.error_sweep`, an estimate and not a
bound, can be too low by a factor of up to about 6 at narrow resonances (Sec. 6 c; Q462).

Implements: AD-153a
Decision: D139
"""

PARK_FROM = 2000
"""Number of unknowns N from which on a "smart" sweep keeps its N x N matrices in files between
their uses (Sec. 4a). No number depends on it.

Implements: AD-125a
Decision: D148
"""

WSL_FILES = 20 * 10**9
"""Largest number of bytes of files, all matrices of a sweep together, that a "smart" sweep puts
inside WSL when the user gives no folder (Sec. 4a); above it they go to the temporary folder of the
Windows user. No number depends on it.

Implements: AD-125a
Decision: D149
"""

LARGE_FROM = 2000
"""Number of unknowns N from which on a sweep keeps its matrices in the C++ and solves with
compressed factors (Sec. 4b), if `engine` is not "python" and the C++ can be used.

Implements: AD-153b
Decision: D167
"""
LARGE_PARTS = 16
"""Number of parts of the grid in each of which the basis step of a large board looks for the
largest residual; one solution per port and part (Sec. 4b c).

Implements: AD-153b
Decision: D167
"""
LARGE_PASSES = 8
"""Largest number of passes over the matrices in one basis step of a large board (Sec. 4b c); when
more are needed, "all" runs.

Implements: AD-153b
Decision: D167
"""
LARGE_DROP = 1.0e-9
"""New columns of the basis of a large board: singular values up to LARGE_DROP times the largest one
are dropped (Sec. 4b b).

Implements: AD-153b
Decision: D167
"""
KEEP_PART = 0.5
"""The half matrices of all fills of a large board stay in memory if FILLS_MAX of them fit into this
part of the installed memory; otherwise each is made again at every pass (Sec. 4b a). S changes by
the rounding of the fill only.

Implements: AD-153b
Decision: D167
"""
FACTOR_PART = 0.2
"""The size of the compressed factors of a fill, in half matrices, that the check of the memory
counts before the first are made (Sec. 4b "Memory"). No number depends on it.

Implements: AD-153b
Decision: D167
"""

METHODS = ("smart", "all")
"""The values of the argument `method` of `frequency_sweep` (Sec. 1).

Implements: AD-153a
Decision: D138
"""

_ACCURACIES = ("normal", "high")
"""The values of the argument `accuracy` of `frequency_sweep`: the goals of the corrections of a
compressed solve.

Decision: D166
"""

_LEAST_FILLS = 6
"""The fills that every sweep of a large board makes: the five of its start and one more (Sec. 4b
d). The check of the memory counts so many. Serves `frequency_sweep`."""

_LIMIT_TEXT = ("a kernel table has a piece accepted at its limit (D93; frequency-sweep.md Sec. 7): "
               "the error of S from the tables is not known")
"""The text in `reported` for a table of accuracy inf in a sweep that ends with "all" (Q395). Serves
`frequency_sweep`."""

_PARK_FOLDER = "/var/tmp"
"""The folder for the files of a sweep unless the user gives one, where it exists and can be
written (Sec. 4a): `/tmp` lies in main memory on some systems. Serves `frequency_sweep`."""

_WSL_FOLDER = "/run/WSL"
"""A folder that exists under WSL only (`_under_wsl`). Serves `frequency_sweep`."""

_ANSWER_SECONDS = 10
"""Time limit in seconds for each program that `_windows_folder` asks (WP-08m Sec. 4a). Serves
`frequency_sweep`."""

_IN_A_ROW = 2
"""Number of successive blocks (Sec. 4 d) and of successive fills (Sec. 6 c) that must change S by
less than their limit before the loop stops. Serves `frequency_sweep`.

Decision: D138, D139
"""


@dataclass(frozen=True)
class SweepCurrents:
    """The currents on the strips over the band of a sweep (`SweepResult.currents`), and what `at`
    computes them from: arrays and numbers only, so that `pickle` carries it to another process.

    Implements: AD-125c
    Decision: D180

    frequency-sweep.md Sec. 4c. With "smart" the currents at any frequency of the band come from the
    basis V of the sweep, without a new fill or solve of the N x N system. **There is no bound for
    their error.** It is usually small, but at a resonance that S hardly shows the currents can be
    wrong altogether, and nothing in S tells: the sweep stops as soon as S is good enough; the error
    of S is quadratic in what the basis leaves over, that of the currents linear. A smaller `tol` of
    the sweep helps in most cases and guarantees nothing. To have the currents at a frequency for
    certain, solve there: `frequency_sweep` at that frequency with method="all" and keep_currents.
    With "all" the currents are those of the solves, at the output frequencies only.

    band     : (f_min, f_max) of the output frequencies, Hz
    freqs    : None if every frequency in `band` can be asked ("smart"); else the output
               frequencies, Hz: only these can be asked ("all")
    residual : the largest ||R||/||B|| on the final grid, R = B - C V y what the solution in the
               basis leaves over; None with "all". **No estimate of the error of the currents**:
               5e-5 has been seen where they were wrong by 0.19. `SweepResult.residual` is another
               number, the residual of the solves with C at the band middle (the two are the same
               only for a large board in the C++)
    v        : V, N x r; None with "all"
    samples  : per fill, in the order made, x_m (Hz), H_m = V^T C(x_m) V, q_m = V^T B(x_m) and
               Z_dir(x_m), with all columns of V; () with "all"
    z        : None; with "all" Z at `freqs`, (F, M, M), Ohm
    x        : None; with "all" X at `freqs`, (F, N, M)
    """

    band: tuple
    freqs: object
    residual: object
    v: object = None
    samples: tuple = ()
    z: object = None
    x: object = None

    def at(self, f):
        """Port impedance and currents at the frequency f.

        Implements: AD-125c
        Decision: D180

        "smart": H, q and Z_dir from all fills with the weights of f (Sec. 3), y = H^-1 q, X = V y,
        Z = Z_dir - q^T y; at an output frequency Z is that of the `SweepResult`, bit for bit. X can
        be wrong near a resonance that S hardly shows (`SweepCurrents`). "all": the values solved.

        f : Hz, in `band`; one of `freqs` if this is not None
        Returns (z, x): Z, M x M, Ohm, and X, N x M: column m holds the coefficients alpha of the
        rooftops (as `ports.PortImpedance.x`) for unit filament current in port m, the other ports
        open.

        Raises ValueError if f is not a finite real number, lies outside `band`, or is not one of
        `freqs` (the message names the nearest), and, naming f, if H is singular there or Z holds
        nan or inf.
        """
        f = _checks.real("f", f)
        f_min, f_max = self.band
        if not f_min <= f <= f_max:
            raise ValueError(f"f = {f!r} Hz lies outside the band of the sweep, {f_min!r} to "
                             f"{f_max!r} Hz")
        if self.freqs is not None:
            if f not in self.freqs:
                nearest = min(self.freqs, key=lambda one: abs(one - f))
                raise ValueError(f"f = {f!r} Hz is not an output frequency of this sweep, and with "
                                 "method 'all' there are no currents between them; the nearest is "
                                 f"{nearest!r} Hz")
            i = self.freqs.index(f)
            return self.z[i].copy(), self.x[i].copy()
        z, y = _reduced_solution(self.samples, f)
        return z, self.v @ y


@dataclass(frozen=True)
class SweepProgress:
    """How far a sweep is: what the function `progress` of `frequency_sweep` is called with.

    Implements: AD-153a

    kind   : "fill", a fill of "smart", or "frequency", an output frequency solved by "all"
    f      : its frequency, Hz
    done   : how many of this kind are done, this one included; it starts again at 1 when "all" runs
             in place of a smart sweep that did not finish
    total  : F with "all"; None with "smart", where the number of fills is not known beforehand
    change : the largest change of S on the grid by this fill, its entry of `SweepResult.history`
             (that of the last fills can still grow: a large board is judged once more at the end);
             None for the first fills, made before S is judged (three, a large board four), and with
             "all"
    goal   : the `tol` that `change` is to reach, two fills in a row (the sweep can stop above it
             where the kernel tables do not allow it); None with "all"
    step   : the number of the step of `pymom.refine.refine_circuit`; None in a sweep by itself
    """

    kind: str
    f: float
    done: int
    total: object
    change: object
    goal: object
    step: object = None


@dataclass(frozen=True)
class SweepResult:
    """Result of `frequency_sweep`.

    Implements: AD-153a
    Decision: D138

    freqs       : the F output frequencies, Hz
    z           : Z, (F, M, M) complex, Ohm
    s           : S, (F, M, M) complex, for the reference impedance z0 at every port
    z0          : the reference impedance, Ohm
    method      : the method asked for ("smart" or "all")
    method_used : the method whose values z and s hold; the reason in `reported` if it is not
                  the one asked for
    tol         : the tolerance asked for on |Delta S| ("smart")
    error_sweep : estimate of the error of S from the interpolation in f and from the basis: the
                  larger of the changes of S by the last two fills (grid and output
                  frequencies) + BASIS_FRACTION tol. **An estimate, not a bound**: on bands
                  wider than 10:1 (WIDE_BAND) it can be too low by a factor of up to about 6 at
                  narrow resonances; `reported` then says so. None if method_used is "all"
    error_tables : estimate of the error of S from the tolerance tau_tab of the kernel tables,
                  the largest over the grid (frequency-sweep.md Sec. 7); inf when a table has a
                  piece accepted at its limit (D93). None if method_used is "all"
                  The total to state is error_sweep + error_tables; the error of the mesh,
                  usually the largest, is in neither
    fills       : the fill frequencies in the order made, Hz; with method "all" the output
                  frequencies
    history     : the largest change of S on the grid by each fill from the fourth on, each with
                  the basis of its time, without the output frequencies; () with method "all"
    resonances  : the resonances f_p (complex, Hz) of the circuit with z0 at the ports: Re f_p in
                  the band, |Im f_p| (the half width) below POLE_WIDTH of the band; from the last
                  eigenproblem; () with method "all"
    basis       : r, the number of columns of V; 0 with method "all"
    back_substitutions : the number of right-hand sides solved with the factors of C_0, for a large
                  board with those of all fills; 0 with method "all"
    parked      : the number of fills whose matrix was written to a file between its uses (Sec.
                  4a), 0 without files (N < PARK_FROM, a large board in the C++, or method "all")
    phase       : theta(f_max), the electrical thickness of the stack (Sec. 2)
    condition   : the largest condition estimate of the factorised matrices (`mom.SolveResult`);
                  None for a large board in the C++ (Sec. 4b): it would need many more solves
    residual    : the largest relative residual of the solves (`mom.SolveResult`). For a large board
                  with "smart" it is not that of a solve but the largest ||R||/||B|| on the final
                  grid, R what the solution in the basis leaves: up to 1e-2 on good results, as the
                  error of S is about its square
    reported    : sorted tuple of strings: the reports of all fills (`mom.MatrixResult`,
                  `ports.PortImpedance`, `metal.CellImpedances`) and those of the sweep (Sec. 2,
                  6, 7); a table with a piece accepted at its limit (D93) is reported with both
                  methods, after a fall-back also when only the smart attempt met it; a folder
                  with files that could not be removed is named with both methods (Sec. 4a)
    settings    : the settings that differ from the defaults (D50): "method", "tol",
                  "table_options", "orders", "z_s" (the number, the `metal.Metal` or the dict),
                  "engine", "accuracy", "keep_currents"
    engine      : the way the matrices (`mom.MatrixResult`), the kernel and port tables
                  (`tables.KernelTable`) and the integrals of the port excitation
                  (`ports.PortImpedance`) were made: "native" (the C++), or "python" if any of them
                  was made, a table also in part, by the Python code, those of a smart attempt that
                  did not finish included
    engine_reason : why the first of those took Python without being asked to; for a board of
                  LARGE_FROM unknowns or more also why only the solves could not be done in the C++;
                  else ""
    passes      : for a large board in the C++ (Sec. 4b): how often all matrices of the fills so far
                  were multiplied by new columns of V; else 0
    matrices    : for a large board in the C++: the number of half matrices made, those made again
                  at a pass and those of "all" included; else 0
    currents    : the `SweepCurrents` of the method in `method_used`, None unless asked for
                  (`keep_currents`). **They can be wrong near a resonance that S hardly shows**;
                  error_sweep and error_tables say nothing about them

    When a "smart" sweep does not finish (Sec. 4 d, 4b c, 6 e), `method_used` is "all", z and s hold
    the values of "all", and `fills`, `history`, `resonances`, `basis`, `back_substitutions`,
    `parked` and `passes` those of the smart attempt.
    """

    freqs: np.ndarray
    z: np.ndarray
    s: np.ndarray
    z0: float
    method: str
    method_used: str
    tol: float
    error_sweep: object
    error_tables: object
    fills: tuple
    history: tuple
    resonances: tuple
    basis: int
    back_substitutions: int
    parked: int
    phase: float
    condition: object
    residual: float
    reported: tuple
    settings: dict
    engine: str = "python"
    engine_reason: str = ""
    passes: int = 0
    matrices: int = 0
    currents: object = None


# ======================================================= interpolation in f (Sec. 3, AD-126a)


class _Sample(NamedTuple):
    """The three matrices at one fill frequency x (Hz): C (an array, or a `_Parked` in the fills
    of a `_Space`), B, Z_dir, or in the basis V: H, q, Z_dir. Serves `frequency_sweep` and
    `SweepCurrents.at`."""

    x: float
    c: np.ndarray
    b: np.ndarray
    z_dir: np.ndarray


def _lagrange(xs, f):
    """L_m(f) = prod_{k != m} (f - x_k)/(x_m - x_k) for every m (Sec. 3). Exactly 1 and 0 at a
    fill. Used by `_weights` and `_weight_slopes` only. Serves `frequency_sweep` and
    `SweepCurrents.at`."""
    weights = []
    for m, x_m in enumerate(xs):
        product = 1.0
        for k, x_k in enumerate(xs):
            if k != m:
                product *= (f - x_k) / (x_m - x_k)
        weights.append(product)
    return weights


def _lagrange_slopes(xs, f):
    """dL_m/df = sum_{j != m} 1/(x_m - x_j) prod_{k != m, j} (f - x_k)/(x_m - x_k) for every m
    (Sec. 7), also at a fill. Used by `_weight_slopes` only. Serves `frequency_sweep`."""
    slopes = []
    for m, x_m in enumerate(xs):
        total = 0.0
        for j, x_j in enumerate(xs):
            if j == m:
                continue
            product = 1.0 / (x_m - x_j)
            for k, x_k in enumerate(xs):
                if k not in (m, j):
                    product *= (f - x_k) / (x_m - x_k)
            total += product
        slopes.append(total)
    return slopes


def _weights(xs, f):
    """w_m(f) = L_m(f) x_m/f for every m (Sec. 3): sum_m w_m Q(x_m) is the Q for which f Q(f) is the
    polynomial through x_m Q(x_m). Exactly 1 and 0 at a fill. f > 0. Serves `frequency_sweep` and
    `SweepCurrents.at`."""
    return [weight * x_m / f for weight, x_m in zip(_lagrange(xs, f), xs)]


def _weight_slopes(xs, f):
    """dw_m/df = (dL_m/df - L_m/f) x_m/f for every m (Sec. 3), w_m of `_weights`, also at a fill.
    Serves `frequency_sweep`."""
    return [(slope - weight / f) * x_m / f
            for slope, weight, x_m in zip(_lagrange_slopes(xs, f), _lagrange(xs, f), xs)]


def _weighted_sum(weights, matrices):
    """sum_m weights[m] matrices[m]. Serves `frequency_sweep` and `SweepCurrents.at`."""
    total = np.zeros(matrices[0].shape, dtype=complex)
    for weight, matrix in zip(weights, matrices):
        total += weight * matrix
    return total


def _interpolate(fills, f):
    """Q(f) = sum_m w_m(f) Q(x_m) for Q = C, B, Z_dir over all fills, the same weights for all three
    (`_weights`; Sec. 3): f Q(f) is a polynomial in f; at a fill the fill itself. fills:
    `_Sample`s. Returns (C, B, Z_dir). Serves `frequency_sweep` and `SweepCurrents.at`."""
    for one in fills:
        if f == one.x:
            return one.c, one.b, one.z_dir
    weights = _weights([one.x for one in fills], f)
    return (_weighted_sum(weights, [one.c for one in fills]),
            _weighted_sum(weights, [one.b for one in fills]),
            _weighted_sum(weights, [one.z_dir for one in fills]))


# ================================================================ matrices in files (Sec. 4a)


class _Parked(NamedTuple):
    """An N x N matrix in the file `path` (Sec. 4a). Serves `frequency_sweep`."""

    path: str


def _loaded(matrix):
    """The matrix itself, or, for a `_Parked`, the file read back whole by `numpy.load` (no memory
    map: a failed read through one kills the process), in the memory order it was written with. The
    caller drops it after use. Serves `frequency_sweep`."""
    return np.load(matrix.path) if isinstance(matrix, _Parked) else matrix


class _Files:
    """The files of one smart sweep (Sec. 4a): a folder of their own in `folder`, made by `open`,
    removed with everything in it by `close` (also when nothing was opened). Until `open` is
    called, matrices stay in memory: `park` returns them as they are. Serves `frequency_sweep`.

    count : the number of files written, each under its own name
    """

    def __init__(self):
        self.own = None
        self.count = 0

    def open(self, folder):
        """From here on `park` writes files, in a new folder of its own in `folder`. Serves
        `frequency_sweep`."""
        self.own = tempfile.TemporaryDirectory(prefix="pymom-sweep-", dir=folder)

    def park(self, matrix):
        """`matrix` written to a new file by `numpy.save` and its `_Parked`; `matrix` itself while
        no folder is open, or if it is a `_Parked` already. Serves `frequency_sweep`."""
        if self.own is None or isinstance(matrix, _Parked):
            return matrix
        self.count += 1
        path = os.path.join(self.own.name, f"matrix-{self.count}.npy")
        np.save(path, matrix)
        return _Parked(path)

    def close(self):
        """The folder removed with its files. Returns None, or, if the system refuses the removal
        (OSError), the text that names the folder left behind (Q420). Serves `frequency_sweep`."""
        if self.own is None:
            return None
        try:
            self.own.cleanup()
        except OSError as error:
            return (f"the folder {self.own.name!r} with the files of the sweep could not be "
                    f"removed ({error}); remove it by hand (frequency-sweep.md Sec. 4a)")
        return None


class _FolderError(ValueError):
    """No folder for the files of a sweep (Sec. 4a): every refusal of `_files_folder` and of
    `_check_work_dir`. Serves `frequency_sweep`."""


def _folder_error(folder):
    """None if a folder can be made in `folder` (tried, not asked with `os.access`), else the
    `OSError`. Serves `frequency_sweep`."""
    try:
        with tempfile.TemporaryDirectory(prefix="pymom-sweep-", dir=folder):
            return None
    except OSError as error:
        return error


def _park_folder(work_dir):
    """The folder for the files (Sec. 4a) without the rule for WSL: the checked `work_dir`; for None
    `_PARK_FOLDER` where it exists and can be written, else the system's folder for temporary files.
    Serves `frequency_sweep`."""
    if work_dir is not None:
        return work_dir
    if _folder_error(_PARK_FOLDER) is None:
        return _PARK_FOLDER
    return tempfile.gettempdir()


def _check_work_dir(work_dir):
    """`work_dir` checked: None, or the path (`str` or `os.PathLike`) of an existing folder in which
    a folder can be made (`_folder_error`); returned as None or an absolute path. Raises
    `_FolderError`. Serves `frequency_sweep`."""
    if work_dir is None:
        return None
    try:
        path = os.fspath(work_dir)
    except TypeError:
        path = None
    if not isinstance(path, str):
        raise _FolderError(f"work_dir must be None or the path of a folder, got {work_dir!r}")
    if not os.path.isdir(path):
        raise _FolderError(f"work_dir must be an existing folder, got {work_dir!r}")
    error = _folder_error(path)
    if error is not None:
        raise _FolderError(f"work_dir = {work_dir!r}: no folder can be made in it ({error})")
    return os.path.abspath(path)


def _under_wsl():
    """True under WSL (Sec. 4a; WP-08m Sec. 4.1): Linux with "microsoft" in the release of the
    kernel, or `WSL_DISTRO_NAME` set, or `_WSL_FOLDER` there. Serves `frequency_sweep`."""
    return platform.system() == "Linux" and (
        "microsoft" in platform.release().lower() or "WSL_DISTRO_NAME" in os.environ
        or os.path.isdir(_WSL_FOLDER))


def _answer(*command):
    """The standard output (bytes) of a program, started without a shell in `/` (the present folder
    may be gone), with no standard input, its standard error ignored. No answer: OSError (not
    found, not started) or `subprocess.SubprocessError` (exit status other than 0, more than
    `_ANSWER_SECONDS`), both naming the program. Serves `frequency_sweep`."""
    return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, cwd="/", timeout=_ANSWER_SECONDS,
                          check=True).stdout


def _windows_folder():
    """The temporary folder of the Windows user as a Linux path, asked under WSL (Sec. 4a; WP-08m
    Sec. 4.1). `cmd.exe /u` answers in UTF-16, so that every user name survives. Without a usable
    answer the errors of `_answer`, or ValueError with the reason: output that cannot be decoded, no
    path on a drive (`\\\\wsl.localhost\\...` lies inside WSL), no existing folder, a folder in
    which none can be made. Serves `frequency_sweep`."""
    windows = _answer("cmd.exe", "/d", "/u", "/c", "echo %TEMP%").decode("utf-16-le").strip()
    if not re.match(r"[A-Za-z]:\\", windows):
        raise ValueError(f"cmd.exe gave {windows!r} for %TEMP%, not a folder on a Windows drive")
    folder = _answer("wslpath", "-u", windows).decode("utf-8").removesuffix("\n")
    if not os.path.isdir(folder):
        raise ValueError(f"{folder!r} ({windows}) is not an existing folder")
    error = _folder_error(folder)
    if error is not None:
        raise ValueError(f"no folder can be made in {folder!r} ({error})")
    return folder


def _files_bytes(n, count):
    """The most bytes the files of a sweep can take: (min(FILLS_MAX, F) + 1) 16 N^2, N = n,
    F = count: every C and the factors of C_0 (Sec. 4a). Serves `frequency_sweep`."""
    return (min(FILLS_MAX, count) + 1) * 16 * n**2


def _check_space(folder, n, count):
    """Raise `_FolderError` if the free space of `folder` is below `_files_bytes` (Sec. 4a). Serves
    `frequency_sweep`."""
    needed = _files_bytes(n, count)
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise _FolderError(f"the folder {folder!r} for the matrices of the sweep has {free} bytes "
                           f"free, up to {needed} are needed ({min(FILLS_MAX, count) + 1} files of "
                           f"16 N^2 bytes, N = {n}); give another folder with work_dir")


def _files_folder(work_dir, method, stack, freqs, n):
    """The folder for the files of a sweep with n unknowns over the checked output frequencies
    `freqs`, its free space checked (Sec. 4a, D149); None if the sweep writes no file: method not
    "smart", "smart" refused (`_refusals`), or n < PARK_FROM.

    `work_dir` (as the user gave it, checked here) is used wherever it lies. For None: under WSL,
    with files that can need more than WSL_FILES bytes, the temporary folder of the Windows user
    (`_windows_folder`), never one inside WSL (Q421); otherwise `_park_folder`. Every refusal is a
    `_FolderError`, an OSError of the search or of the question for the free space too. Serves
    `frequency_sweep`."""
    if (method != "smart" or n < PARK_FROM
            or _refusals(stack, _phase(stack, freqs[-1]), len(freqs))):
        return None
    needed = _files_bytes(n, len(freqs))
    try:
        folder = _check_work_dir(work_dir)
        if folder is None and needed > WSL_FILES and _under_wsl():
            try:
                folder = _windows_folder()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                raise _FolderError(
                    f"the files of the sweep can need {needed} bytes, more than WSL_FILES = "
                    f"{WSL_FILES} allows inside WSL, and the temporary folder of Windows cannot be "
                    f"used: {error}; give a folder with work_dir") from error
        folder = _park_folder(folder)
        _check_space(folder, n, len(freqs))
    except OSError as error:
        raise _FolderError(f"no folder for the files of the sweep: {error}; give a folder with "
                           "work_dir") from error
    return folder


# ======================================================== one factorisation (Sec. 4, AD-125a)


def _project(v, a):
    """V^T a, transposed, **not** conjugated (Sec. 4 b). Serves `frequency_sweep`."""
    return v.T @ a


def _port_z(h, q, z_dir):
    """y = H^-1 q and Z = Z_dir - q^T y (Sec. 4 b). Returns (Z, y). Serves `frequency_sweep` and
    `SweepCurrents.at`."""
    y = np.linalg.solve(h, q)
    return z_dir - q.T @ y, y


def _reduce(v, c, b, z_dir):
    """The system C X = B solved in the space of the columns of V: H = V^T C V, q = V^T B,
    y = H^-1 q, Z_V = Z_dir - q^T y (Sec. 4 b). Returns (Z_V, y). The loop forms H and q at the
    fills only (`_Space`) and calls the two steps by themselves. Serves `frequency_sweep`."""
    return _port_z(_project(v, c @ v), _project(v, b), z_dir)


def _reduced_solution(reduced, f):
    """(Z, y) at f from the reduced fills (H_m, q_m, Z_dir,m), interpolated (Sec. 4 b). A singular H
    and a nan or inf in Z raise ValueError naming f. Serves `frequency_sweep` and
    `SweepCurrents.at`."""
    h, q, z_dir = _interpolate(reduced, f)
    try:
        z, y = _port_z(h, q, z_dir)
    except np.linalg.LinAlgError:
        raise ValueError(f"the reduced matrix H = V^T C V is singular at f = {f!r} Hz") from None
    if not np.all(np.isfinite(z)):
        raise ValueError(f"Z holds nan or inf at f = {f!r} Hz")
    return z, y


class _Point(NamedTuple):
    """The reduced solution at one frequency f (Hz): y, Z, S. Serves `frequency_sweep`."""

    f: float
    y: np.ndarray
    z: np.ndarray
    s: np.ndarray


def _point(reduced, f, z0):
    """y, Z (`_reduced_solution`) and S (AD-156a) at f from the reduced fills. A nan or inf in S
    raises ValueError naming f. Serves `frequency_sweep`. Returns a `_Point`."""
    z, y = _reduced_solution(reduced, f)
    try:
        s = pymom_ports.s_matrix(z, z0)
    except ValueError as error:
        raise ValueError(f"S at f = {f!r} Hz: {error}") from None
    return _Point(f=f, y=y, z=z, s=s)


@dataclass
class _Space:
    """The basis V with everything a basis step needs (Sec. 4 a). Serves `frequency_sweep`.

    c_0, lu, piv, condition : C at the band middle, its factors, their condition estimate; c_0 and
               lu are None while they are released (`_release`)
    files    : the `_Files` of the sweep
    c_0_kept, lu_kept : c_0 and lu as `_Files.park` gave them (Sec. 4a): in a file, or the arrays
    fills    : the fills made so far, `_Sample`s of C (as `_Files.park` gave it), B, Z_dir
    v        : V, N x r, orthonormal columns (v^H v = 1)
    products : C(x_m) V per fill
    reduced  : `_Sample`s of H_m = V^T C(x_m) V, q_m = V^T B(x_m), Z_dir,m per fill
    residual : the largest relative residual of the solves with C_0
    back_substitutions : the number of right-hand sides solved with C_0
    """

    c_0: np.ndarray
    lu: np.ndarray
    piv: np.ndarray
    condition: float
    files: _Files
    c_0_kept: object
    lu_kept: object
    fills: list
    v: np.ndarray
    products: list = field(default_factory=list)
    reduced: list = field(default_factory=list)
    residual: float = 0.0
    back_substitutions: int = 0


def _open_space(fills, *, files=None):
    """The `_Space` of the first fills in the order of Sec. 6 a: f_min, f_max, the band middle x_0
    (`fills[2]`; more fills may follow). C_0 = C(x_0) factorised, V from C_0^-1 B(x_0) (Sec. 4
    a). A singular C_0 raises ValueError naming x_0. files: the `_Files` of the sweep; None: all
    matrices stay in memory. The C of `fills` are arrays or `_Parked`. Serves `frequency_sweep`."""
    files = _Files() if files is None else files
    middle = fills[2]
    c_0 = _loaded(middle.c)
    try:
        lu, piv, condition = mom._factorise(c_0)
    except ValueError as error:
        raise ValueError(f"C at the band middle f = {middle.x!r} Hz: {error}") from None
    empty = np.zeros((c_0.shape[0], 0), dtype=complex)
    space = _Space(c_0=c_0, lu=lu, piv=piv, condition=condition, files=files, c_0_kept=middle.c,
                   lu_kept=files.park(lu), fills=[], v=empty)
    for one in fills:
        _add_fill(space, one)
    _add_block(space, middle.b)
    return space


def _release(space):
    """C_0 and its factors dropped from memory before a fill is made, if they lie in files (Sec.
    4a). Serves `frequency_sweep`."""
    if isinstance(space.lu_kept, _Parked):
        space.c_0 = None
        space.lu = None


def _restore(space):
    """C_0 and its factors back in memory after a fill (`_release`; Sec. 4a). Serves
    `frequency_sweep`."""
    space.c_0 = _loaded(space.c_0_kept)
    space.lu = _loaded(space.lu_kept)


def _add_fill(space, one):
    """A new fill (`_Sample`): C V, H = V^T C V and q = V^T B with the present V (Sec. 4 a, b). C is
    parked first (Sec. 4a), the product formed with the array of `one`, which the caller then
    drops. For a V without columns the product is empty and no file is read. Serves
    `frequency_sweep`."""
    space.fills.append(one._replace(c=space.files.park(one.c)))
    product = _loaded(one.c) @ space.v if space.v.shape[1] else np.zeros_like(space.v)
    space.products.append(product)
    space.reduced.append(_Sample(one.x, _project(space.v, product), _project(space.v, one.b),
                                 one.z_dir))


def _wider(one, old, new, old_product, product, b):
    """The reduced fill `one` (`_Sample` of H, q, Z_dir for the columns `old` of V) with the columns
    `new` added: H = V^T C V, q = V^T B; the old entries stay (Sec. 4 c). old_product, product: C
    times both; b: B. Serves `frequency_sweep`."""
    h = np.block([[one.c, _project(old, product)],
                  [_project(new, old_product), _project(new, product)]])
    return _Sample(one.x, h, np.vstack([one.b, _project(new, b)]), one.z_dir)


def _add_block(space, rhs):
    """One block of V (Sec. 4 c): the columns of C_0^-1 rhs, each made orthogonal to V (and to the
    columns before it) twice and normalised; a column shorter than BASIS_DROP times its length
    before is left out. Then the products C(x_m) V, H_m and q_m get the new columns; their old
    entries stay. Of the C(x_m) in files one at a time is in memory (Sec. 4a). Returns the number of
    new columns. Serves `frequency_sweep`."""
    try:
        block, residual = mom._back_substitute(space.c_0, space.lu, space.piv, rhs)
    except ValueError as error:
        raise ValueError(f"C at the band middle f = {space.fills[2].x!r} Hz: {error}") from None
    space.residual = max(space.residual, residual)
    space.back_substitutions += block.shape[1]
    old = space.v
    r = old.shape[1]
    v = old
    for k in range(block.shape[1]):
        column = block[:, k]
        before = float(np.linalg.norm(column))
        for _ in range(2):
            column = column - v @ (v.conj().T @ column)
        length = float(np.linalg.norm(column))
        if length <= BASIS_DROP * before:
            continue
        v = np.column_stack([v, column / length])
    new = v[:, r:]
    if new.shape[1] == 0:
        return 0
    for m, one in enumerate(space.fills):
        product = _loaded(one.c) @ new
        space.reduced[m] = _wider(space.reduced[m], old, new, space.products[m], product, one.b)
        space.products[m] = np.column_stack([space.products[m], product])
    space.v = v
    return new.shape[1]


def _leading(reduced, r):
    """The reduced fills with the first r columns of V only. Serves `frequency_sweep`."""
    return [_Sample(one.x, one.c[:r, :r], one.b[:r], one.z_dir) for one in reduced]


def _residual(space, point):
    """R = B - C V y at the frequency of `point` (Sec. 4 c), B and C V interpolated, and
    ||R||/||B|| (Frobenius norms over all ports). Serves `frequency_sweep`."""
    weights = _weights([one.x for one in space.fills], point.f)
    b = _weighted_sum(weights, [one.b for one in space.fills])
    r = b - _weighted_sum(weights, [product @ point.y for product in space.products])
    norm_b = float(np.linalg.norm(b))
    norm_r = float(np.linalg.norm(r))
    return r, norm_r / norm_b if norm_b > 0.0 else norm_r


def _currents_of(space, f_out, residual):
    """The `SweepCurrents` of a smart sweep that has ended (Sec. 4c): V and all reduced fills of
    `space` (`_Space` or `_LargeSpace`) as they are now. Z_dir is copied, so that the
    currents share no memory with the fills. residual: the largest ||R||/||B|| on the final grid.
    Serves `frequency_sweep`."""
    samples = tuple(_Sample(one.x, one.c, one.b, np.array(one.z_dir)) for one in space.reduced)
    return SweepCurrents(band=(float(f_out[0]), float(f_out[-1])), freqs=None,
                         residual=float(residual), v=space.v, samples=samples)


def _change(points, others):
    """The largest |S - S'| over the entries at each pair of points. Serves `frequency_sweep`."""
    return [float(np.max(np.abs(one.s - other.s))) for one, other in zip(points, others)]


class _Step(NamedTuple):
    """Result of `_basis`: enough (False: more than BASIS_BLOCKS blocks needed), the resonances,
    the grid and the `_Point`s on it with the final V. Serves `frequency_sweep`."""

    enough: bool
    poles: tuple
    grid: tuple
    points: list


def _basis(space, poles, grid, tol, z0):
    """One basis step on the fills of `space` (Sec. 4 c, d; AD-125a): blocks C_0^-1 R at the grid
    frequency with the largest ||R||/||B|| until _IN_A_ROW blocks in a row changed S on the grid
    by less than BASIS_FRACTION tol and ||R||/||B|| < BASIS_RESIDUAL at every grid point. Then the
    grid is formed again (`_resonances`); if the residual, or the change of S by the last block,
    fails on it, the blocks go on, the count kept. A block without a new column: the basis is
    complete.

    poles, grid : of the last eigenproblem ((), 51 points before the first)
    Changes `space` in place and returns a `_Step`. Serves `frequency_sweep`.
    """
    limit = BASIS_FRACTION * tol
    in_a_row = 0
    points = [_point(space.reduced, f, z0) for f in grid]
    ratios = [_residual(space, one)[1] for one in points]
    for _ in range(BASIS_BLOCKS):
        worst = points[ratios.index(max(ratios))]
        r_before = space.v.shape[1]
        if _add_block(space, _residual(space, worst)[0]) == 0:
            poles, grid = _resonances(space, z0)
            points = [_point(space.reduced, f, z0) for f in grid]
            return _Step(enough=True, poles=poles, grid=grid, points=points)
        before = points
        points = [_point(space.reduced, f, z0) for f in grid]
        ratios = [_residual(space, one)[1] for one in points]
        in_a_row = in_a_row + 1 if max(_change(points, before)) < limit else 0
        if in_a_row >= _IN_A_ROW and max(ratios) < BASIS_RESIDUAL:
            poles, grid = _resonances(space, z0)
            points = [_point(space.reduced, f, z0) for f in grid]
            ratios = [_residual(space, one)[1] for one in points]
            without = _leading(space.reduced, r_before)
            before = [_point(without, f, z0) for f in grid]
            if max(_change(points, before)) < limit and max(ratios) < BASIS_RESIDUAL:
                return _Step(enough=True, poles=poles, grid=grid, points=points)
    return _Step(enough=False, poles=poles, grid=grid, points=points)


# ==================================================== resonances and grid (Sec. 5, AD-125b)


def _band_weights(t):
    """v_m = prod_{k != m} (t_m - t_k)^-1 for the fills t_m on [-1, 1], scaled to the largest entry
    (Sec. 5). Serves `frequency_sweep`."""
    v = []
    for m, t_m in enumerate(t):
        product = 1.0
        for k, t_k in enumerate(t):
            if k != m:
                product *= t_m - t_k
        v.append(1.0 / product)
    scale = max(abs(v_m) for v_m in v)
    return [v_m / scale for v_m in v]


def _amplification(t, v):
    """sum|v_m d_m| / |sum v_m d_m|, d_m = 1/(t_m - sigma), sigma = POLE_SHIFT: how much the form of
    `_poles_shifted` raises rounding errors (Sec. 5). inf if the sum vanishes. Serves
    `frequency_sweep`."""
    terms = [v_m / (t_m - POLE_SHIFT) for t_m, v_m in zip(t, v)]
    total = abs(sum(terms))
    return sum(abs(term) for term in terms) / total if total > 0.0 else math.inf


def _poles_shifted(t, v, g):
    """The zeros t of the polynomial through the matrices g_m at the fills t_m on [-1, 1], from the
    ordinary eigenproblem of size n s (Sec. 5; D170), with t = sigma + 1/mu, sigma = POLE_SHIFT,
    d_m = 1/(t_m - sigma) and P = sum_m v_m d_m g_m:
        mu u_m = d_m u_m - v_m d_m P^-1 sum_k d_k g_k u_k (m = 1 ... n).
    |mu| <= POLE_INFINITE is dropped. t, v: `_band_weights`; g: n matrices s x s. Raises LinAlgError
    if P is singular or the eigenproblem has no result. Serves `frequency_sweep`."""
    n = len(t)
    s = g[0].shape[0]
    d = [1.0 / (t_m - POLE_SHIFT) for t_m in t]
    p = _weighted_sum([v_m * d_m for v_m, d_m in zip(v, d)], g)
    row = np.linalg.solve(p, np.hstack([d_k * g_k for d_k, g_k in zip(d, g)]))
    a = np.empty((n * s, n * s), dtype=complex)
    for m in range(n):
        block = slice(m * s, (m + 1) * s)
        a[block] = -v[m] * d[m] * row
        a[block, block] += d[m] * np.eye(s)
    if not np.all(np.isfinite(a)):  # P singular but for rounding
        raise np.linalg.LinAlgError("nan or inf in the matrix")
    mu = scipy.linalg.eig(a, right=False, overwrite_a=True, check_finite=False)
    return [POLE_SHIFT + 1.0 / complex(mu_p) for mu_p in mu if abs(mu_p) > POLE_INFINITE]


def _poles_bordered(t, v, g):
    """The same zeros as `_poles_shifted` from the generalised eigenproblem of size (n + 1) s with y
    in it (Sec. 5), for fills close together:
        (t - t_m) u_m - v_m y = 0 (m = 1 ... n),  sum_m g_m u_m = 0,
    in matrix form A z = t E z, z = (u_1, ..., u_n, y), solved in the homogeneous form t =
    alpha/beta; |beta| <= POLE_INFINITE |alpha| is dropped. Raises LinAlgError without a result.
    Serves `frequency_sweep`."""
    n = len(t)
    s = g[0].shape[0]
    unit = np.eye(s)
    a = np.zeros(((n + 1) * s, (n + 1) * s), dtype=complex)
    e = np.zeros_like(a)
    last = slice(n * s, (n + 1) * s)
    for m in range(n):
        block = slice(m * s, (m + 1) * s)
        a[block, block] = t[m] * unit
        a[block, last] = v[m] * unit
        a[last, block] = g[m]
        e[block, block] = unit
    alpha, beta = scipy.linalg.eig(a, e, right=False, homogeneous_eigvals=True)
    return [complex(alpha_p / beta_p) for alpha_p, beta_p in zip(alpha, beta)
            if abs(beta_p) > POLE_INFINITE * abs(alpha_p)]


def _poles(x, g):
    """The resonances from the matrices G_m given at the fills x_m (Sec. 5): the f_p at which the
    polynomial G(f) = sum_m L_m(f) G_m is singular. In the sweep this polynomial is f times the
    matrix of the circuit and G_m its value x_m G(x_m) (`_resonances`), with the same zeros for
    f > 0. With t = f mapped to [-1, 1] on the band [min x, max x] and the G_m scaled together to
    their largest entry they come from `_poles_shifted`; where fills lie so close together that it
    loses digits (`_amplification` above POLE_AMPLIFICATION), from `_poles_bordered`.

    x : the n fill frequencies, Hz
    g : the n matrices G_m, s x s
    Returns the kept f_p (complex, Hz; sorted by real part): not at infinity (POLE_INFINITE),
    Re f_p in the band, |Im f_p| < POLE_WIDTH of the band. ValueError if the eigenproblem has no
    result. Serves `frequency_sweep`.
    """
    f_min, f_max = min(x), max(x)
    band = f_max - f_min
    t = [((x_m - f_min) - (f_max - x_m)) / band for x_m in x]
    v = _band_weights(t)
    scale = max(float(np.max(np.abs(g_m))) for g_m in g)
    scaled = [g_m / scale for g_m in g]
    form = _poles_shifted if _amplification(t, v) <= POLE_AMPLIFICATION else _poles_bordered
    try:
        found = form(t, v, scaled)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"the eigenproblem of the resonances (AD-125b) failed: {error}") from None
    kept = []
    for t_p in found:
        f_p = 0.5 * (f_min + f_max) + 0.5 * band * t_p
        if f_min <= f_p.real <= f_max and abs(f_p.imag) < POLE_WIDTH * band:
            kept.append(f_p)
    return tuple(sorted(kept, key=lambda f_p: (f_p.real, f_p.imag)))


def _grid(f_min, f_max, poles):
    """The frequencies on which S is judged (Sec. 5): N_GRID equally spaced points of the band,
    ends included, and Re f_p +- k |Im f_p|, k in POLE_POINTS, inside the band; sorted, equal
    ones once. The output frequencies are not in it. Serves `frequency_sweep`."""
    points = {float(f) for f in np.linspace(f_min, f_max, N_GRID)}
    for f_p in poles:
        for k in POLE_POINTS:
            for f in (f_p.real - k * abs(f_p.imag), f_p.real + k * abs(f_p.imag)):
                if f_min <= f <= f_max:
                    points.add(f)
    return tuple(sorted(points))


def _resonances(space, z0):
    """The resonances of the circuit with Z_0 at the ports, the zeros of the bordered matrix G =
    [[H, q], [q^T, Z_dir + Z_0 1]] with the present V and all fills, and the grid they give
    (Sec. 5). `_poles` gets x_m G(x_m), Z_0 included: f G(f) is the polynomial. Returns (poles,
    grid). Serves `frequency_sweep`."""
    xs = [one.x for one in space.reduced]
    bordered = []
    for one in space.reduced:
        loaded = one.z_dir + z0 * np.eye(one.z_dir.shape[0])
        bordered.append(one.x * np.block([[one.c, one.b], [one.b.T, loaded]]))
    poles = _poles(xs, bordered)
    return poles, _grid(min(xs), max(xs), poles)


# ============================================= fills, stop and errors (Sec. 6, 7, AD-153a)


def _table_error(reduced, point, tau, z0):
    """E(f), the error of S from the tables (Sec. 7): the largest entry of
        sum_i |(1 - S) dZ_i (1 - S)|/(2 Z_0),
        dZ_1 = tau x^T (f dC/df) x = tau y^T (f dH/df) y, dZ_2 = 2 tau x^T B = 2 tau y^T q,
        dZ_3 = tau Z_dir,
    the absolute value entry by entry after the products (dZ_1 is huge at a resonance and 1 - S
    removes that part). tau: the largest tolerance `tau_tab` of the tables. Serves
    `frequency_sweep`."""
    f, y, s = point.f, point.y, point.s
    _, q, z_dir = _interpolate(reduced, f)
    slopes = _weight_slopes([one.x for one in reduced], f)
    dh_df = _weighted_sum(slopes, [one.c for one in reduced])
    terms = (tau * (y.T @ (f * dh_df) @ y), 2.0 * tau * (y.T @ q), tau * z_dir)
    i_s = np.eye(s.shape[0]) - s
    total = np.zeros(s.shape)
    for dz in terms:
        total += np.abs(i_s @ dz @ i_s) / (2.0 * z0)
    return float(np.max(total))


def _next_fill(grid, changes, limits, xs):
    """The next fill (Sec. 6 d): grid points closer than FILL_DISTANCE of the band to a fill are
    left out; of the others, the one with the largest D(f) |f - x_newest| among those where D(f)
    is not below its limit (among all of them if there is none). None if no point is left. xs: the
    fills in the order made. Serves `frequency_sweep`."""
    band = max(xs) - min(xs)
    left = [i for i in range(len(grid))
            if min(abs(grid[i] - x) for x in xs) >= FILL_DISTANCE * band]
    failing = [i for i in left if not changes[i] < limits[i]]
    best = None
    largest = -1.0
    for i in failing or left:
        score = changes[i] * abs(grid[i] - xs[-1])
        if score > largest:
            best, largest = grid[i], score
    return best


def _checked_sample(f, one):
    """The `_Sample` of the fill `one` made at f (Hz). A nan or inf in C, B or Z_dir raises
    ValueError naming f. Serves `frequency_sweep`."""
    for name, matrix in (("C", one.c), ("B", one.b), ("Z_dir", one.z_dir)):
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} of the fill at f = {f!r} Hz holds nan or inf")
    return _Sample(f, one.c, one.b, one.z_dir)


def _tell_fill(progress, f, done, goal, change=None):
    """Calls `progress`, if there is one, with the `SweepProgress` of the fill number `done`, at f
    (Hz). Serves `frequency_sweep`."""
    if progress is not None:
        progress(SweepProgress(kind="fill", f=f, done=done, total=None, change=change, goal=goal))


def _tell_frequency(progress, f, done, total):
    """Calls `progress`, if there is one, with the `SweepProgress` of the output frequency number
    `done` of `total`, f (Hz), solved by "all". Serves `frequency_sweep`."""
    if progress is not None:
        progress(SweepProgress(kind="frequency", f=f, done=done, total=total, change=None,
                               goal=None))


@dataclass(frozen=True)
class _SmartResult:
    """Result of `_smart` and `_large`: stopped = "tol" (two fills in a row below tol), "tables"
    (below max(tol, TABLE_FACTOR E)), "cap" (Sec. 6 e), "blocks" (Sec. 4 d), or, of `_large`,
    "passes" or "factors" (Sec. 4b c, Failures); z, s at the output frequencies (None but for the
    first two); error_sweep the estimate reached (None before the first D); left the text for a
    folder that could not be removed, also in `reported` (Q420), else None; currents None also
    without a stop; the other fields as `SweepResult`. Serves `frequency_sweep`."""

    stopped: str
    z: object
    s: object
    error_sweep: object
    error_tables: object
    fills: tuple
    history: tuple
    resonances: tuple
    basis: int
    back_substitutions: int
    parked: int
    condition: object
    residual: float
    reported: tuple
    left: object = None
    passes: int = 0
    currents: object = None


def _smart(fill, f_out, tol, z0, *, work_dir=None, keep_currents=False, progress=None):
    """The loop of the "smart" method (Sec. 3 to 7; AD-153a), its files (Sec. 4a) removed at the
    end, also after an exception. A folder that cannot be removed is named in `reported`, or in a
    note of the exception, which stays the one raised (Q420). Arguments and return value:
    `_smart_loop`; work_dir: the folder for the files, as `_park_folder`. Serves
    `frequency_sweep`."""
    files = _Files()
    try:
        result = _smart_loop(fill, f_out, tol, z0, files, work_dir, keep_currents, progress)
    except BaseException as error:
        left = files.close()
        if left is not None:
            error.add_note(left)
        raise
    left = files.close()
    if left is None:
        return result
    return replace(result, reported=(*result.reported, left), left=left)


def _smart_loop(fill, f_out, tol, z0, files, work_dir, keep_currents, progress):
    """The loop of `_smart` with the `_Files` files, opened after the first fill if it has at least
    PARK_FROM unknowns (Sec. 4a). While a fill is made no matrix of the sweep is alive then. Serves
    `frequency_sweep`.

    fill  : f (Hz) -> an object with the attributes c, b, z_dir (C, B, Z_dir), tau (the largest
            `tau_tab` of its tables) and exhausted (a table with a piece accepted at the limit)
    f_out : the output frequencies, Hz, increasing, F >= MIN_SMART. Only the band and F matter for
            the choice of the fills and the stop
    tol   : the tolerance on |Delta S|
    z0    : the reference impedance, Ohm
    work_dir : None or the folder in which the files get their own folder (`_park_folder`)
    keep_currents : True: a `SweepCurrents` in the result (Sec. 4c)
    progress : None or the function that takes the `SweepProgress` of every fill
    Returns a `_SmartResult`.
    """
    f_min, f_max = float(f_out[0]), float(f_out[-1])
    tau = 0.0
    exhausted = False
    space = None
    first = []
    for f in (f_min, f_max, 0.5 * (f_min + f_max)):
        one = fill(f)
        tau, exhausted = max(tau, one.tau), exhausted or one.exhausted
        sample = _checked_sample(f, one)
        if not first and len(sample.c) >= PARK_FROM:
            files.open(_park_folder(work_dir))
        first.append(sample._replace(c=files.park(sample.c)))
        del one, sample  # no matrix of the sweep is alive while the next fill is made
        _tell_fill(progress, f, len(first), tol)
    space = _open_space(first, files=files)
    poles, grid = (), _grid(f_min, f_max, ())
    history = []
    estimates = []  # the largest D per fill from the fourth on, the output frequencies included
    in_a_row = 0
    errors = []
    while True:
        step = _basis(space, poles, grid, tol, z0)
        poles, grid, points = step.poles, step.grid, step.points
        if not step.enough:
            stopped = "blocks"
            break
        xs = [one.x for one in space.fills]
        changes = _change(points, [_point(space.reduced[:-1], f, z0) for f in grid])
        errors = [_table_error(space.reduced, one, tau, z0) for one in points]
        if exhausted:
            limits = [tol for _ in errors]
        else:
            limits = [max(tol, TABLE_FACTOR * error) for error in errors]
        if len(xs) >= 4:
            output = [_point(space.reduced, f, z0) for f in f_out]
            output_changes = _change(output, [_point(space.reduced[:-1], f, z0) for f in f_out])
            history.append(max(changes))
            estimates.append(max(changes + output_changes))
            _tell_fill(progress, xs[-1], len(xs), tol, history[-1])
            passed = all(change < limit for change, limit in zip(changes, limits))
            in_a_row = in_a_row + 1 if passed else 0
            if in_a_row >= _IN_A_ROW:
                stopped = "tol" if max(history[-_IN_A_ROW:]) < tol else "tables"
                break
            if len(xs) >= min(FILLS_MAX, len(f_out)):
                stopped = "cap"
                break
        f = _next_fill(grid, changes, limits, xs)
        if f is None:
            stopped = "cap"
            break
        _release(space)
        one = fill(f)
        if one.exhausted and not exhausted:
            in_a_row = 0  # from here on the limit is tol (Sec. 6 c)
        tau, exhausted = max(tau, one.tau), exhausted or one.exhausted
        _add_fill(space, _checked_sample(f, one))
        del one  # not alive when C_0 and the factors come back, nor while the next fill is made
        _restore(space)
        poles, grid = _resonances(space, z0)
    done = stopped in ("tol", "tables")
    error_sweep = None
    if estimates:
        error_sweep = max(estimates[-_IN_A_ROW:]) + BASIS_FRACTION * tol
    error_tables = None
    if done:
        error_tables = math.inf if exhausted else max(errors)
    currents = None
    if done and keep_currents:  # `points` are those of the final grid, V and fills
        currents = _currents_of(space, f_out, max(_residual(space, one)[1] for one in points))
    return _SmartResult(
        stopped=stopped,
        z=np.array([one.z for one in output]) if done else None,
        s=np.array([one.s for one in output]) if done else None,
        error_sweep=error_sweep, error_tables=error_tables,
        fills=tuple(one.x for one in space.fills), history=tuple(history), resonances=poles,
        basis=space.v.shape[1], back_substitutions=space.back_substitutions,
        parked=sum(isinstance(one.c, _Parked) for one in space.fills),
        condition=space.condition, residual=space.residual,
        reported=_smart_reports(stopped, len(space.fills), f_out, tol, error_sweep,
                                error_tables, exhausted),
        currents=currents)


def _smart_reports(stopped, count, f_out, tol, error_sweep, error_tables, exhausted,
                   basis_error=None):
    """The texts of a smart sweep (Sec. 4 d, 4b, 6 c, 6 e, 7) from its `stopped`, number of fills,
    output frequencies, tolerance, errors and whether a table was accepted at its limit; basis_error
    for "passes": the expected error of S from the basis (Sec. 4b c). Serves `frequency_sweep`."""
    if stopped not in ("tol", "tables"):
        if stopped == "blocks":
            why = f"the basis needs more than {BASIS_BLOCKS} blocks at fill {count}"
        elif stopped == "passes":
            why = (f"the basis needs more than LARGE_PASSES = {LARGE_PASSES} passes at fill "
                   f"{count}, the expected error of S from it is still {basis_error:.3g} "
                   "(frequency-sweep.md Sec. 4b)")
        elif stopped == "factors":
            why = (f"none of the {count} fills has compressed factors (frequency-sweep.md Sec. 4b)")
        elif count >= min(FILLS_MAX, len(f_out)):
            why = f"no stop after min(FILLS_MAX, F) = {count} fills"
        else:
            why = f"no grid point left for a fill after {count} fills"
        reached = ("no estimate of the error of S yet" if error_sweep is None else
                   f"estimated error of S reached {error_sweep:.3g}")
        reason = (f"method 'all' in place of 'smart': {why}; {reached}, tol {tol:.3g} "
                  "(frequency-sweep.md Sec. 6 e)")
        return (reason, _LIMIT_TEXT) if exhausted else (reason,)
    reports = []
    if f_out[-1] / f_out[0] > WIDE_BAND:
        reports.append(f"error_sweep = {error_sweep:.3g} can be too low by a factor of up to about "
                       f"6 at narrow resonances: f_max/f_min = {f_out[-1] / f_out[0]:.3g} is above "
                       f"WIDE_BAND = {WIDE_BAND:.3g} (frequency-sweep.md Sec. 6 c)")
    if error_sweep > tol:
        reports.append(f"error_sweep = {error_sweep:.3g} is above tol = {tol:.3g} "
                       "(frequency-sweep.md Sec. 6 c)")
    if math.isinf(error_tables):
        reports.append("error_tables = inf: a kernel table has a piece accepted at its limit "
                       "(D93; frequency-sweep.md Sec. 7)")
    elif error_tables > tol:
        reports.append(f"error_tables = {error_tables:.3g} is above tol = {tol:.3g}: the "
                       "tolerance tau_tab of the kernel tables does not allow it "
                       "(frequency-sweep.md Sec. 7)")
    return tuple(reports)


# ================================================ large boards in the C++ (Sec. 4b, AD-153b)


@dataclass
class _LargeSpace:
    """The basis V of a large board with everything a basis step needs (Sec. 4b). Serves
    `frequency_sweep`.

    fills    : the fills made so far, objects of the function `fill` of `_large`
    v        : V, N x r
    products : C(x_m) V per fill
    reduced  : `_Sample`s of H_m = V^T C(x_m) V, q_m = V^T B(x_m), Z_dir,m per fill
    lost     : dict x_m -> why, the fills without factors
    residual : the largest ||R||/||B|| on the grid of the last `_expected_error`
    passes   : the number of passes over the matrices
    back_substitutions : the number of right-hand sides solved with factors
    """

    fills: list
    v: np.ndarray
    products: list
    reduced: list
    lost: dict
    residual: float = 0.0
    passes: int = 0
    back_substitutions: int = 0


def _large_fill(space, fill, f):
    """A new fill at f (Hz): its products with the present V are formed while its matrix is there
    (Sec. 4b d). A nan or inf in B or Z_dir raises ValueError naming f. Returns the fill. Serves
    `frequency_sweep`."""
    one, product = fill(f, space.v)
    for name, matrix in (("B", one.b), ("Z_dir", one.z_dir)):
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} of the fill at f = {f!r} Hz holds nan or inf")
    if one.why:
        space.lost[one.x] = one.why
    space.fills.append(one)
    space.products.append(product)
    space.reduced.append(_Sample(one.x, _project(space.v, product), _project(space.v, one.b),
                                 one.z_dir))
    return one


def _solutions(space, freqs, sides):
    """About C(x_m)^-1 b for every right-hand side b (N x M) of `sides`, x_m the fill with factors
    nearest to the frequency of the same place in `freqs` (Sec. 4b c). A solution with nan or inf
    counts as no factors: the fill goes to `lost`, the next one is asked. The solutions only span
    the basis: an error in them costs a pass, not accuracy. None if no fill has factors. Serves
    `frequency_sweep`."""
    found = [None] * len(sides)
    while any(one is None for one in found):
        having = [one for one in space.fills if one.x not in space.lost]
        if not having:
            return None
        of_fill = {}  # place of the nearest fill -> places in `sides`
        for i, f in enumerate(freqs):
            if found[i] is None:
                nearest = min(range(len(having)), key=lambda m: abs(having[m].x - f))
                of_fill.setdefault(nearest, []).append(i)
        for nearest, places in of_fill.items():
            columns = np.column_stack([sides[i] for i in places])
            solved = having[nearest].solve(columns)
            space.back_substitutions += columns.shape[1]
            for i, one in zip(places, np.split(solved, len(places), axis=1)):
                if np.all(np.isfinite(one)):
                    found[i] = one
                else:
                    space.lost[having[nearest].x] = "nan or inf in a solution"
    return found


def _new_columns(v, block):
    """The new columns of V from the solutions `block` (Sec. 4b b): scaled to length 1, made
    orthogonal to V twice and normalised, a column shorter than BASIS_DROP left out; then the left
    singular vectors, without those of singular values up to LARGE_DROP of the largest. Serves
    `frequency_sweep`."""
    lengths = np.linalg.norm(block, axis=0)
    block = block[:, lengths > 0.0] / lengths[lengths > 0.0]
    for _ in range(2):
        block = block - v @ (v.conj().T @ block)
    lengths = np.linalg.norm(block, axis=0)
    block = block[:, lengths > BASIS_DROP] / lengths[lengths > BASIS_DROP]
    if block.shape[1] == 0:
        return block
    left, values, _ = np.linalg.svd(block, full_matrices=False)
    return left[:, values > LARGE_DROP * values[0]]


def _pass(space, block):
    """The solutions `block` put into V, and one pass: for every fill the product of its **exact**
    matrix with the new columns, one matrix at a time (Sec. 4b b). Returns the number of new
    columns; without any there is no pass. Serves `frequency_sweep`."""
    old = space.v
    new = _new_columns(old, block)
    if new.shape[1] == 0:
        return 0
    for m, one in enumerate(space.fills):
        product = one.product(new)
        space.reduced[m] = _wider(space.reduced[m], old, new, space.products[m], product, one.b)
        space.products[m] = np.column_stack([space.products[m], product])
    space.v = np.column_stack([old, new])
    space.passes += 1
    return new.shape[1]


def _expected_error(space, points, z0):
    """The basis looked at in every part of the grid (Sec. 4b c): in each of the LARGE_PARTS parts
    the point with the largest ||R||/||B||, x = C(x_m)^-1 R with the factors of the nearest fill,
    e = the largest |S(Z - R^T x) - S(Z)| (Z - Z_V = -R^T C^-1 R, Sec. 4). Returns (e, the solutions
    x side by side), or None if no fill has factors. Serves `frequency_sweep`."""
    worst, sides = [], []
    space.residual = 0.0
    for part in np.array_split(np.arange(len(points)), LARGE_PARTS):
        largest = -1.0
        for i in part:
            r, ratio = _residual(space, points[i])
            if ratio > largest:
                largest, point, side = ratio, points[i], r
        if len(part):
            worst.append(point)
            sides.append(side)
            space.residual = max(space.residual, largest)
    found = _solutions(space, [point.f for point in worst], sides)
    if found is None:
        return None
    error = 0.0
    for point, side, x in zip(worst, sides, found):
        try:
            s = pymom_ports.s_matrix(point.z - side.T @ x, z0)
        except ValueError:  # nan, inf or a singular Z + Z_0: x is far off
            error = math.inf
            break
        error = max(error, float(np.max(np.abs(s - point.s))))
    return error, np.column_stack(found)


class _LargeStep(NamedTuple):
    """Result of `_large_basis`: stopped, None if the basis is good enough, else "passes" or
    "factors"; the resonances, the grid and the `_Point`s on it with the final V; the last expected
    error of S. Serves `frequency_sweep`."""

    stopped: object
    poles: tuple
    grid: tuple
    points: list
    error: float


def _judged_grid(space, z0):
    """(resonances, grid, `_Point`s on it) with the present V and all fills (Sec. 5). Serves
    `frequency_sweep`."""
    poles, grid = _resonances(space, z0)
    return poles, grid, [_point(space.reduced, f, z0) for f in grid]


def _large_basis(space, poles, grid, points, tol, z0, in_a_row):
    """One basis step of a large board (Sec. 4b c, e): until `_expected_error` is below
    BASIS_FRACTION tol `in_a_row` times one after the other, its solutions go into V, with a pass
    and the grid formed again after it. No new column: the basis is complete. At most LARGE_PASSES
    passes. in_a_row: 1 after the start, 2 at the end, where a narrow line that is not in V would
    leave almost no residual the first time.

    poles, grid, points : of the present V and fills (`_judged_grid`)
    Changes `space` in place and returns a `_LargeStep`. Serves `frequency_sweep`."""
    below = 0
    passes = 0
    while True:
        looked = _expected_error(space, points, z0)
        if looked is None:
            return _LargeStep("factors", poles, grid, points, math.inf)
        error, block = looked
        below = below + 1 if error < BASIS_FRACTION * tol else 0
        if below >= in_a_row:
            return _LargeStep(None, poles, grid, points, error)
        if passes == LARGE_PASSES:
            return _LargeStep("passes", poles, grid, points, error)
        if _pass(space, block) == 0:
            return _LargeStep(None, poles, grid, points, error)
        passes += 1
        poles, grid, points = _judged_grid(space, z0)


class _Judged(NamedTuple):
    """The effect of the newest fill (`_judge`): changes, D at every grid point; limits, that of
    Sec. 6 c there; errors, E(f); output, the `_Point`s at the output frequencies; largest, the
    largest D of the grid; with_output, that of the output frequencies included; passed, D below
    its limit at every grid point. Serves `frequency_sweep`."""

    changes: list
    limits: list
    errors: list
    output: list
    largest: float
    with_output: float
    passed: bool


def _judge(space, grid, points, f_out, tol, tau, exhausted, z0):
    """The change of S by the newest fill, both with the same V, against max(tol, TABLE_FACTOR E(f))
    point by point (Sec. 6 b, c). Serves `frequency_sweep`. Returns a `_Judged`."""
    without = space.reduced[:-1]
    changes = _change(points, [_point(without, f, z0) for f in grid])
    errors = [_table_error(space.reduced, one, tau, z0) for one in points]
    limits = [tol if exhausted else max(tol, TABLE_FACTOR * error) for error in errors]
    output = [_point(space.reduced, f, z0) for f in f_out]
    at_output = _change(output, [_point(without, f, z0) for f in f_out])
    return _Judged(changes=changes, limits=limits, errors=errors, output=output,
                   largest=max(changes), with_output=max(changes + at_output),
                   passed=all(one < limit for one, limit in zip(changes, limits)))


def _large(fill, unknowns, f_out, tol, z0, *, keep_currents=False, progress=None):
    """The loop of the "smart" method for a large board (Sec. 4b; AD-153b). No file is written, and
    of the matrices at most one is alive here if `fill` keeps none. Serves `frequency_sweep`.

    fill  : (f in Hz, V) -> (one, C(f) V), `one` an object with the attributes x (= f), b, z_dir (B,
            Z_dir), tau (the largest `tau_tab` of its tables), exhausted (a table with a piece
            accepted at the limit), why ("" or why it has no factors) and the methods product(V) =
            C(f) V with the exact matrix, solve(b) = about C(f)^-1 b
    unknowns : N
    f_out, tol, z0, keep_currents, progress : as `_smart_loop`
    Returns a `_SmartResult`."""
    f_min, f_max = float(f_out[0]), float(f_out[-1])
    middle = 0.5 * (f_min + f_max)
    empty = np.zeros((unknowns, 0), dtype=complex)
    space = _LargeSpace(fills=[], v=empty, products=[], reduced=[], lost={})
    tau, exhausted = 0.0, False
    history, estimates = [], []  # as `_smart_loop`, from the fifth fill on
    passing = 0
    judged = None
    poles, basis_error = (), None

    # the start (Sec. 4b a, b): five fills, V from the solution at each
    for f in (f_min, f_max, middle, 0.5 * (f_min + middle), 0.5 * (middle + f_max)):
        one = _large_fill(space, fill, f)
        tau, exhausted = max(tau, one.tau), exhausted or one.exhausted
        if len(space.fills) < 5:  # the fifth is judged below
            _tell_fill(progress, f, len(space.fills), tol)
    own = _solutions(space, [one.x for one in space.fills], [one.b for one in space.fills])
    stopped = "factors" if own is None else None
    if stopped is None:
        _pass(space, np.column_stack(own))
        step = _large_basis(space, *_judged_grid(space, z0), tol, z0, 1)
        stopped, poles, grid, points, basis_error = step

    while stopped is None:  # one turn per fill, from the fifth on (Sec. 4b d)
        judged = _judge(space, grid, points, f_out, tol, tau, exhausted, z0)
        history.append(judged.largest)
        estimates.append(judged.with_output)
        _tell_fill(progress, space.fills[-1].x, len(space.fills), tol, judged.largest)
        passing = passing + 1 if judged.passed else 0
        if passing >= _IN_A_ROW:  # the end (Sec. 4b e)
            step = _large_basis(space, poles, grid, points, tol, z0, _IN_A_ROW)
            stopped, poles, grid, points, basis_error = step
            if stopped is not None:
                break
            judged = _judge(space, grid, points, f_out, tol, tau, exhausted, z0)
            history[-1] = max(history[-1], judged.largest)
            estimates[-1] = max(estimates[-1], judged.with_output)
            if judged.passed:
                stopped = "tol" if max(history[-_IN_A_ROW:]) < tol else "tables"
                break
            passing = 0
        xs = [one.x for one in space.fills]
        f = None
        if len(xs) < min(FILLS_MAX, len(f_out)):
            f = _next_fill(grid, judged.changes, judged.limits, xs)
        if f is None:
            stopped = "cap"
            break
        one = _large_fill(space, fill, f)
        if one.exhausted and not exhausted:
            passing = 0  # from here on the limit is tol (Sec. 6 c)
        tau, exhausted = max(tau, one.tau), exhausted or one.exhausted
        poles, grid, points = _judged_grid(space, z0)

    done = stopped in ("tol", "tables")
    error_sweep = max(estimates[-_IN_A_ROW:]) + BASIS_FRACTION * tol if estimates else None
    error_tables = None
    if done:
        error_tables = math.inf if exhausted else max(judged.errors)
    lost = tuple(f"the fill at f = {x!r} Hz has no compressed factors ({why}): the solutions there "
                 "come from the nearest fill with factors (frequency-sweep.md Sec. 4b)"
                 for x, why in space.lost.items())
    currents = None
    if done and keep_currents:  # the residual is that of the check at the end: the final grid
        currents = _currents_of(space, f_out, space.residual)
    return _SmartResult(
        stopped=stopped,
        z=np.array([one.z for one in judged.output]) if done else None,
        s=np.array([one.s for one in judged.output]) if done else None,
        error_sweep=error_sweep, error_tables=error_tables,
        fills=tuple(one.x for one in space.fills), history=tuple(history), resonances=poles,
        basis=space.v.shape[1], back_substitutions=space.back_substitutions, parked=0,
        condition=None, residual=space.residual,
        reported=lost + _smart_reports(stopped, len(space.fills), f_out, tol, error_sweep,
                                       error_tables, exhausted, basis_error),
        passes=space.passes, currents=currents)


# ================================================== the circuit at one frequency; the entry


@dataclass(frozen=True)
class _Fill:
    """One fill (`_fill`): C, B, Z_dir; tau the largest `tau_tab` of its tables; exhausted, True
    if a table has a piece accepted at the limit (accuracy inf, D93); the reports of the matrix
    and of the ports; engine, engine_reason of the tables, the matrix and the excitation together
    (`mom._engine_of`). Serves `frequency_sweep`."""

    c: np.ndarray
    b: np.ndarray
    z_dir: np.ndarray
    tau: float
    exhausted: bool
    reported: tuple
    engine: str = "python"
    engine_reason: str = ""


def _ways(built):
    """(engine, engine_reason) of each of the results `built` (tables, matrices, excitations), for
    `mom._engine_of`. Serves `frequency_sweep`."""
    return [(one.engine, one.engine_reason) for one in built]


def _any_exhausted(built):
    """True if any of the tables `built` has a piece accepted at the limit (accuracy inf, D93).
    Serves `frequency_sweep`."""
    return any(math.isinf(table.accuracy) for table in built)


def _fill(mesh, ports, stack, f, z_s, table_options, orders, engine="auto"):
    """Tables, C, B and Z_dir at the frequency f (Hz), without a solve (Sec. 3). tau is the
    setting `tau_tab` the tables were built with, not their stated accuracy (Sec. 7). z_s: checked,
    metal data taken at f (metal-loss.md Sec. 6). Serves `frequency_sweep`. Returns a `_Fill`."""
    omega = 2.0 * math.pi * f
    loss = metal._at(mesh, z_s, omega)
    kernels = mom.mesh_kernels(mesh, stack, omega, engine=engine, **table_options)
    port_tables = pymom_ports.port_kernels(mesh, ports, kernels, stack, omega, engine=engine)
    matrix = mom.z_matrix(mesh, kernels, stack, omega, z_s=loss.values, orders=orders,
                          engine=engine)
    excitation = pymom_ports._port_excitation(mesh, ports, matrix, kernels, port_tables, stack,
                                              omega, engine=engine)
    built = list(kernels.values()) + list(port_tables.values())
    way, reason = mom._engine_of(_ways([*built, matrix, excitation]))
    return _Fill(c=matrix.matrix, b=excitation.b, z_dir=excitation.z_dir,
                 tau=max(table.tau_tab for table in built),
                 exhausted=_any_exhausted(built),
                 reported=tuple(sorted({*matrix.reported, *excitation.reported,
                                        *loss.reported})),
                 engine=way, engine_reason=reason)


class _AllResult(NamedTuple):
    """Result of `_all` and of `_Board.all`: z, s (F, M, M), the largest condition (None of
    `_Board.all`) and residual of the solves, the set of reports, engine and engine_reason of all
    tables, matrices and excitations together (those of `_Board.all`: `_Board.ways`); x, X at every
    frequency (F, N, M), None unless asked for (Sec. 4c). Serves `frequency_sweep`."""

    z: np.ndarray
    s: np.ndarray
    condition: object
    residual: float
    reported: set
    engine: str = "python"
    engine_reason: str = ""
    x: object = None


def _all(mesh, ports, stack, freqs, z0, z_s, table_options, orders, engine="auto",
         keep_currents=False, progress=None):
    """The method "all" (Sec. 1, 2): at every output frequency the public calls `mesh_kernels`,
    `port_kernels`, `z_matrix`, `port_impedance` (AD-153), `s_matrix` (AD-156a), with metal data as
    `z_s` taken at that frequency (metal-loss.md Sec. 6). A table with a piece accepted at its limit
    is reported (Sec. 7, Q395). The matrix and the result of a frequency are dropped before the next
    fill (Sec. 4a); X is copied into one array with keep_currents (Sec. 4c). progress: None or the
    function that takes the `SweepProgress` of every frequency. Serves `frequency_sweep`. Returns an
    `_AllResult`."""
    z, s = [], []
    x = np.empty((len(freqs), len(mesh.rooftops), len(ports)), complex) if keep_currents else None
    condition = residual = 0.0
    reported = set()
    ways = []
    for i, f in enumerate(freqs):
        omega = 2.0 * math.pi * f
        loss = metal._at(mesh, z_s, omega)
        kernels = mom.mesh_kernels(mesh, stack, omega, engine=engine, **table_options)
        port_tables = pymom_ports.port_kernels(mesh, ports, kernels, stack, omega, engine=engine)
        matrix = mom.z_matrix(mesh, kernels, stack, omega, z_s=loss.values, orders=orders,
                              engine=engine)
        one = pymom_ports.port_impedance(mesh, ports, matrix, kernels, port_tables, stack, omega,
                                         engine=engine)
        ways.extend(_ways([*kernels.values(), *port_tables.values(), matrix, one]))
        z.append(one.z)
        s.append(pymom_ports.s_matrix(one.z, z0))
        if keep_currents:
            x[i] = one.x
        condition = max(condition, one.condition)
        residual = max(residual, one.residual)
        reported.update(matrix.reported, one.reported, loss.reported)
        if _any_exhausted(list(kernels.values()) + list(port_tables.values())):
            reported.add(_LIMIT_TEXT)
        del matrix, one
        _tell_frequency(progress, f, i + 1, len(freqs))
    of_all, reason = mom._engine_of(ways)
    return _AllResult(z=np.array(z), s=np.array(s), condition=condition, residual=residual,
                      reported=reported, engine=of_all, engine_reason=reason, x=x)


class _Refused(ValueError):
    """The C++ cannot take the matrix of these tables: the text of `_native.refused`. Serves
    `frequency_sweep`."""


class _Tables(NamedTuple):
    """What the matrix of a large board at one frequency is made from, and made again: omega, rad/s;
    the kernel tables; the `_native.Checked` of the arguments (with Z_s at this frequency); the
    reports of the metal. Serves `frequency_sweep`."""

    omega: float
    kernels: dict
    checked: object
    reported: tuple


@dataclass
class _BoardFill:
    """One fill of a `_Board`, as `_large` takes it. handle: the half matrix, or None if it is made
    again at every use; factors: a `_native.CompressedFactors`, which does not hold the matrix.
    Serves `frequency_sweep`."""

    x: float
    b: np.ndarray
    z_dir: np.ndarray
    tau: float
    exhausted: bool
    why: str
    board: object
    tables: _Tables
    handle: object
    factors: object

    def product(self, v):
        """C(x) V with the exact matrix, kept or made again. Serves `frequency_sweep`."""
        handle = self.board.matrix(self.tables) if self.handle is None else self.handle
        return _times(handle, v)

    def solve(self, b):
        """About C(x)^-1 b by the factors alone. Serves `frequency_sweep`."""
        return self.factors.solve(b)


def _times(handle, v):
    """C V in the C++ (N x r, order of the mesh). Serves `frequency_sweep`."""
    if v.shape[1] == 0:
        return np.zeros_like(v)
    return handle.multiply(np.asfortranarray(v), os.cpu_count() or 1)


class _Board:
    """A circuit whose matrices stay in the C++ (Sec. 4b): its tables, half matrices, excitation and
    compressed factors at one frequency at a time. Serves `frequency_sweep`.

    engine : of the sweep, "auto" or "native": passed on to the tables and the excitation, whose
             driver values and integrals Python can make while the matrices stay in the C++
    made : the number of half matrices made
    ways : engine, engine_reason of the tables and excitations, in the order made
           (`mom._engine_of`)
    keep : True if the half matrices of all fills stay in memory (KEEP_PART)
    """

    def __init__(self, mesh, ports, stack, z_s, table_options, orders, engine):
        self.mesh, self.ports, self.stack, self.z_s = mesh, ports, stack, z_s
        self.table_options, self.orders, self.engine = table_options, orders, engine
        self.ways = []
        self.unknowns = len(mesh.rooftops)
        self.loops = mom._loop_unknowns(mesh)
        self.prepared = _native.Prepared()
        self.keep = _keeps_matrices(self.unknowns)
        self.made = 0
        self.ready = {}  # tables made before they are needed
        self.checked_again = False  # the memory, with the size of the first factors

    def tables(self, f):
        """The `_Tables` at f (Hz), those made by `ask` only once. `_Refused` if the C++ cannot take
        them. Serves `frequency_sweep`."""
        if f in self.ready:
            return self.ready.pop(f)
        omega = 2.0 * math.pi * f
        loss = metal._at(self.mesh, self.z_s, omega)
        kernels = mom.mesh_kernels(self.mesh, self.stack, omega, engine=self.engine,
                                   **self.table_options)
        reason = _native.refused(self.mesh, kernels, self.orders)
        if reason is not None:
            raise _Refused(reason)
        self.ways.extend(_ways(kernels.values()))
        _, checked = _native._check(self.mesh, kernels, self.stack, omega, loss.values, self.orders)
        return _Tables(omega=omega, kernels=kernels, checked=checked, reported=loss.reported)

    def ask(self, f):
        """None if the C++ takes the matrix at f (Hz), else why not. The tables are kept for their
        fill. Serves `frequency_sweep`."""
        try:
            self.ready[f] = self.tables(f)
        except _Refused as refusal:
            return str(refusal)
        return None

    def later(self, f):
        """The tables at f after `ask` was answered with None at f_max: a refusal is an error that
        names f and the way out (Sec. 4b "Failures"). Serves `frequency_sweep`."""
        try:
            return self.tables(f)
        except _Refused as refusal:
            raise ValueError(f"the C++ cannot make the matrix at f = {f!r} Hz: {refusal}; "
                             "engine='python' can") from None

    def matrix(self, tables):
        """The half matrix from `tables` (`_native.NativeResult.handle`). Serves
        `frequency_sweep`."""
        self.made += 1
        return _native.native_matrix(self.mesh, tables.kernels, self.stack, tables.omega,
                                     prepared=self.prepared, checked=tables.checked).handle

    def excitation(self, tables):
        """(B, Z_dir, tau, exhausted, reports of matrix, ports and metal) at the frequency of
        `tables`; tau, exhausted as `_Fill`. Serves `frequency_sweep`."""
        port_tables = pymom_ports.port_kernels(self.mesh, self.ports, tables.kernels, self.stack,
                                               tables.omega, engine=self.engine)
        self.ways.extend(_ways(port_tables.values()))
        matrix = _native.NativeMatrix(self.unknowns, tables.checked.given)
        made = pymom_ports._port_excitation(self.mesh, self.ports, matrix, tables.kernels,
                                            port_tables, self.stack, tables.omega,
                                            engine=self.engine, prepared=self.prepared)
        self.ways.extend(_ways([made]))
        built = list(tables.kernels.values()) + list(port_tables.values())
        return (made.b, made.z_dir, max(table.tau_tab for table in built), _any_exhausted(built),
                {*tables.checked.reports, *made.reported, *tables.reported})

    def fill(self, f, v, reports):
        """One fill at f (Hz) for `_large`: tables, B, Z_dir, half matrix, compressed factors, C V;
        then the matrix is given back unless `keep`. reports: the set that takes the reports.
        Returns (`_BoardFill`, C V). Serves `frequency_sweep`."""
        tables = self.later(f)
        b, z_dir, tau, exhausted, reported = self.excitation(tables)
        reports.update(reported)
        handle = self.matrix(tables)
        factors = _native.CompressedFactors(handle, self.loops)
        if not self.checked_again and not factors.why:
            self.checked_again = True
            self.check_memory(tables, factors.bytes)
        product = _times(handle, v)
        return _BoardFill(x=f, b=b, z_dir=z_dir, tau=tau, exhausted=exhausted, why=factors.why,
                          board=self, tables=tables, handle=handle if self.keep else None,
                          factors=factors), product

    def check_memory(self, tables, factor_bytes=None):
        """MemoryError if what every sweep needs at least does not fit into the free memory (Sec. 4b
        "Memory"): _LEAST_FILLS fills with their tables and factors, V and the products with the
        solutions of the start and of one pass, and one half matrix, or that of every fill if they
        are kept. factor_bytes: None before the first fill (FACTOR_PART of a half matrix each), then
        the size of the first factors; what the first fill holds is no longer counted. Whether
        the matrices are kept does not change here. Serves `frequency_sweep`."""
        free = _native._available_memory()
        if free is None:
            return
        half = _native.half_matrix_bytes(self.unknowns)
        done = 0 if factor_bytes is None else 1  # the first fill, in memory already
        size = FACTOR_PART * half if factor_bytes is None else factor_bytes
        fills = _LEAST_FILLS - done
        matrices = fills if self.keep else 1 - done
        columns = len(self.ports) * (_LEAST_FILLS - 1 + LARGE_PARTS)
        basis = 16 * self.unknowns * columns * (_LEAST_FILLS + 1)
        of_tables = fills * len(pickle.dumps(tables.kernels))
        needed = math.ceil(matrices * half + fills * size + basis + of_tables)
        if needed > free:
            raise MemoryError(
                f"the sweep of {self.unknowns} unknowns in the C++ needs at least {needed} bytes"
                f"{' more' if done else ''}: {matrices} half matrices of {half}, the factors of "
                f"{fills} fills of {math.ceil(size)} each, {basis} for the basis and its products, "
                f"{of_tables} for the kernel tables; {free} are available")

    def all(self, freqs, z0, accuracy, keep_currents=False, progress=None):
        """The method "all" for a large board (Sec. 4b): at every output frequency tables,
        excitation, half matrix, compressed factors and corrections (`_native.native_solve`; D166),
        one half matrix in memory at a time. accuracy: "high" for the tight goal. A solve that fell
        back to LAPACK, and one accepted at the rounding floor, are reported. keep_currents,
        progress: as `_all`. Serves `frequency_sweep`. Returns an `_AllResult` without a
        condition."""
        z, s = [], []
        x = (np.empty((len(freqs), self.unknowns, len(self.ports)), complex) if keep_currents
             else None)
        residual = 0.0
        reports = set()
        for i, f in enumerate(freqs):
            tables = self.later(f)
            b, z_dir, _, exhausted, reported = self.excitation(tables)
            solved = _native.native_solve(self.matrix(tables), self.mesh, b, z_dir,
                                          omega=tables.omega, high_accuracy=accuracy == "high")
            z.append(solved.z)
            s.append(pymom_ports.s_matrix(solved.z, z0))
            if keep_currents:
                x[i] = solved.alpha
            residual = max(residual, solved.residual)
            reports.update(reported)
            texts = solved.notes if solved.fallback is None else (*solved.notes, solved.fallback)
            reports.update(f"f = {f!r} Hz: {text}" for text in texts)
            if exhausted:
                reports.add(_LIMIT_TEXT)
            _tell_frequency(progress, f, i + 1, len(freqs))
        return _AllResult(z=np.array(z), s=np.array(s), condition=None, residual=residual,
                          reported=reports, engine="native", x=x)


def _keeps_matrices(unknowns):
    """KEEP (Sec. 4b a): True if FILLS_MAX half matrices of 8 N^2 bytes fit into KEEP_PART of the
    installed memory; False also if the system does not tell it. Serves `frequency_sweep`."""
    from pymom import refine  # here, as `refine` imports this module

    try:
        memory = refine._installed_memory()
    except ValueError:
        return False
    return FILLS_MAX * 8 * unknowns**2 <= KEEP_PART * memory


def _native_way(unknowns, engine):
    """(True, "") if a circuit of `unknowns` unknowns is swept in the C++ (Sec. 4b "When"), else
    (False, why); why is "" where the C++ is not wanted ("python", or fewer than LARGE_FROM). The
    tables can still refuse (`_Board.ask`). Serves `frequency_sweep` and
    `pymom.refine.refine_circuit`."""
    if engine == "python" or unknowns < LARGE_FROM:
        return False, ""
    usable, why = _native.solve_available()
    return usable, "" if usable else f"the compressed solve of the C++ cannot be used: {why}"


def _phase(stack, f):
    """theta(f) = (2 pi f/c) sum_i d_i Re sqrt(eps_t mu_t) over the layers of finite thickness
    (Sec. 2; half-spaces left out). Serves `frequency_sweep`."""
    k_0 = 2.0 * math.pi * f * math.sqrt(tl.MU_0 * tl.EPS_0)
    total = 0.0
    for n, layer in enumerate(stack.layers, start=1):
        d = stack.thickness(n)
        if d is not None:
            total += d * cmath.sqrt(layer.eps_t * layer.mu_t).real
    return k_0 * total


def _refusals(stack, phase, count):
    """Why "smart" is not allowed (Sec. 2), one text per reason; empty if it is. phase =
    theta(f_max), count = F. Serves `frequency_sweep`."""
    reasons = []
    if phase >= THETA_MAX:
        reasons.append(f"method 'all' in place of 'smart': the electrical thickness of the stack "
                       f"theta(f_max) = {phase:.4g} is not below THETA_MAX = {THETA_MAX:.4g} "
                       "(frequency-sweep.md Sec. 2)")
    if count < MIN_SMART:
        reasons.append(f"method 'all' in place of 'smart': {count} output frequencies, fewer than "
                       f"MIN_SMART = {MIN_SMART} (frequency-sweep.md Sec. 2)")
    top = stack.layers[-1]
    if stack.top == "halfspace" and any(value != 1 for value in
                                        (top.eps_t, top.eps_z, top.mu_t, top.mu_z)):
        reasons.append("method 'all' in place of 'smart': the top half-space is not air "
                       "(frequency-sweep.md Sec. 2)")
    return reasons


def _check_freqs(freqs):
    """`freqs` checked: a 1-D sequence or array of F >= 1 finite real numbers > 0, strictly
    increasing; returned as a tuple of float. Serves `frequency_sweep`."""
    if isinstance(freqs, (str, bytes)) or (isinstance(freqs, np.ndarray) and freqs.ndim != 1):
        raise ValueError(f"freqs must be a 1-D sequence of frequencies, got {freqs!r}")
    try:
        items = tuple(freqs)
    except TypeError:
        raise ValueError(f"freqs must be a 1-D sequence of frequencies, got {freqs!r}") from None
    if not items:
        raise ValueError("freqs must hold at least one frequency")
    values = tuple(_checks.positive(f"freqs[{i}]", f) for i, f in enumerate(items))
    for i in range(1, len(values)):
        if not values[i] > values[i - 1]:
            raise ValueError(f"freqs must be strictly increasing, got freqs[{i - 1}] = "
                             f"{values[i - 1]!r}, freqs[{i}] = {values[i]!r}")
    return values


def _check_options(name, value, positional):
    """`value` checked: None or a dict (a Mapping) whose keys are `str` and none of `positional`,
    the names of the positional arguments of the call it is passed to; returned as a new dict, {}
    for None. The entries are checked by the first fill. Serves `frequency_sweep`."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be None or a dict, got {value!r}")
    for key in value:
        if not isinstance(key, str):
            raise ValueError(f"{name}: a key must be a str, got {key!r}")
        if key in positional:
            raise ValueError(f"{name}: {key!r} is an argument of the sweep itself, not an option")
    return dict(value)


def _check_port_places(mesh, ports, stack):
    """The checks of the checked `ports` against the mesh and the stack that need no table, with
    the messages and in the order of `pymom.ports.port_impedance`: z_g on the bottom `pec` or metal
    plane, one z_p, the spans, the levels, a feed area for each port. Serves `frequency_sweep`."""
    heights = stack.heights
    for n, port in enumerate(ports):
        if not (stack.bottom in ("pec", "metal") and port.z_g == heights[0]):
            raise ValueError(f"ports[{n}].z_g = {port.z_g!r} is not on the bottom pec plane or "
                             "bottom metal plane of the stack (Q210 (a), port-excitation.md "
                             "Sec. 4.5)")
    levels_p = sorted({port.z_p for port in ports})
    if len(levels_p) != 1:
        raise ValueError(f"all ports must share one z_p (Q210 (a)), got {levels_p!r}")
    spans = sorted({(port.z_g, port.z_p) for port in ports})
    pymom_ports._check_spans(stack, spans)
    pymom_ports._check_port_levels(mesh, stack, spans)
    for port in ports:
        pymom_ports._feed_area(mesh, port)


def _settings(method, tol, z_s, table_options, orders, engine="auto", accuracy="normal",
              keep_currents=False):
    """The non-default settings of a sweep (D50): method, tol, z_s other than the number 0,
    table_options and orders when not empty, engine other than "auto", accuracy other than "normal",
    keep_currents if True; values as given. Serves `frequency_sweep`."""
    settings = {}
    if method != METHODS[0]:
        settings["method"] = method
    if tol != SWEEP_TOL:
        settings["tol"] = tol
    if table_options:
        settings["table_options"] = table_options
    if orders:
        settings["orders"] = orders
    if not (isinstance(z_s, numbers.Number) and z_s == 0):
        settings["z_s"] = z_s
    if engine != "auto":
        settings["engine"] = engine
    if accuracy != "normal":
        settings["accuracy"] = accuracy
    if keep_currents:
        settings["keep_currents"] = True
    return settings


def _check_accuracy(accuracy):
    """ValueError unless `accuracy` is a `str` of _ACCURACIES. Serves `frequency_sweep` and
    `pymom.refine.refine_circuit`."""
    if not isinstance(accuracy, str) or accuracy not in _ACCURACIES:
        raise ValueError(f"accuracy must be one of {_ACCURACIES!r}, got {accuracy!r}")


def _check_requests(keep_currents, progress):
    """ValueError unless `keep_currents` is a bool and `progress` None or callable. Serves
    `frequency_sweep` and `pymom.refine.refine_circuit`."""
    if not isinstance(keep_currents, bool):
        raise ValueError(f"keep_currents must be a bool, got {keep_currents!r}")
    if progress is not None and not callable(progress):
        raise ValueError(f"progress must be None or a function, got {progress!r}")


def frequency_sweep(mesh, ports, stack, freqs, *, method="smart", tol=SWEEP_TOL, z0=50.0, z_s=0,
                    table_options=None, orders=None, work_dir=None, engine="auto",
                    accuracy="normal", keep_currents=False, progress=None):
    """Port impedance and scattering matrix of a circuit at the frequencies `freqs`.

    Implements: AD-125a, AD-125b, AD-125c, AD-126a, AD-153a, AD-153b, AS-071b
    Decision: D138, D155, D161, D164, D166, D167, D170, D180

    frequency-sweep.md. method "smart": the circuit is filled at f_min, f_max, the band middle
    and then at frequencies chosen by their effect on S (Sec. 6); between them f times C, B and
    Z_dir are interpolated by polynomials in f (Sec. 3), one factorisation for the whole band (Sec.
    4); S is judged on a grid of 51 points and at the resonances (Sec. 5), not at the output
    frequencies, so another list on the same band gives the same fills. It stops when two fills in
    a row changed S by less than max(tol, TABLE_FACTOR E(f)) at every grid point, E(f) the error of
    S from the tolerance of the kernel tables (Sec. 7).
    method "all": tables, fill and solve at every output frequency. "all" also runs in place of
    "smart" (`method_used`, the reason in `reported`; Sec. 2) when theta(f_max) >= THETA_MAX, F <
    MIN_SMART, the top half-space is not air, or the smart sweep does not finish within
    min(FILLS_MAX, F) fills or BASIS_BLOCKS blocks.

    `SweepResult.error_sweep` is an estimate, not a bound; on bands wider than 10:1 it can be too
    low by a factor of up to about 6 at narrow resonances (`reported` then says so). The total to
    state is error_sweep + error_tables; neither contains the error of the mesh, usually the
    largest.

    **Large boards** (Sec. 4b): from N = LARGE_FROM on, with engine "auto" or "native" and where the
    C++ can take the mesh, the matrices stay in the C++, half of each (8 N^2 bytes), and no file is
    written. "smart" makes compressed factors at every fill (five at first, six at least); the basis
    comes from solutions with them, one per port in each of LARGE_PARTS parts of the grid, until the
    expected error of S is below BASIS_FRACTION tol, at the end twice in a row. The matrices are
    kept if FILLS_MAX of them fit into KEEP_PART of the installed memory, otherwise made again at
    each pass. In memory: one half matrix (or all), the factors of every fill (4 to 20 % of a half
    matrix each) and the basis with its products. "all" solves at every output frequency with one
    half matrix, corrected until Z no longer changes (`accuracy`), and with LAPACK where that fails
    (the frequency in `reported`; 16 N^2 bytes more). The time of the resonances grows fast with the
    number of ports: with 8 ports some minutes per sweep, with 16 about half an hour (estimate).
    What follows is for the other boards.

    Memory (Sec. 4a), in matrices of 16 N^2 bytes: from N = PARK_FROM on "smart" keeps the matrices
    of its fills and the factors of C_0 in files and reads each back whole for its next use. At
    most 4 are in memory at any time (about 5 for a strip one cell wide with all cells unequal):
    one fill with its bookkeeping (`mom.z_matrix`), or C_0, its factors and one fill read back;
    N = 6000: 2.3 GB, N = 24 000: 37 GB. B, the basis V and the products C V of all fills come on
    top. The files, at most min(FILLS_MAX, F) + 1 = 25 of one matrix each (N = 6000: 14 GB,
    N = 24 000: 230 GB), lie in a folder of their own in `work_dir` and are removed when the call
    ends, also after an error or an interrupt from the keyboard, and before "all" runs in place of
    "smart". If the system refuses the removal, the result is returned all the same and `reported`
    names the folder; an error of the sweep stays the one raised, with the folder in its notes. A
    process that is killed leaves the folder ("pymom-sweep-..."), on a Windows drive too. A folder
    that itself lies in main memory (`/tmp` on some systems) defeats the purpose. Below PARK_FROM
    "smart" keeps all fills in memory (24 fills at N = 1999: 1.5 GB). "all" writes no file and holds
    one matrix with its solve at a time. No number depends on the files.
    Under WSL (Linux inside Windows; D149) a file enlarges the disk file of WSL on the Windows
    drive. So, unless `work_dir` is given, files that can need more than WSL_FILES = 20 GB in all
    (24 fills: N above 7071) go to the temporary folder of the Windows user, at about 0.1 GB/s. Up
    to WSL_FILES they stay inside WSL, and the free space is what Linux reports: it can be more than
    the drive has.

    mesh   : `pymom.mom.Mesh`
    ports  : non-empty sequence of M `ports.FilamentPort` (as `ports.port_impedance`)
    stack  : `pymom.tl.Stack` (isotropic or uniaxial layers; no value depends on f)
    freqs  : the F output frequencies, Hz, strictly increasing
    method : "smart" or "all" (`METHODS`)
    tol    : the tolerance on |Delta S| of the smart sweep, 0 < tol < 1
    z0     : the reference impedance of S at every port, Ohm, > 0
    z_s    : the metal of the strips (metal-loss.md Sec. 6): a `pymom.metal.Metal`, or a dict level
             (m) -> `Metal` with a key for every level of the mesh (compared on its grid): Z_s of
             every cell at each frequency that is filled (`metal.cell_impedances`). Or a surface
             impedance as `mom.z_matrix` (one number, or one per cell): **the same at all
             frequencies** of the sweep. Z_s of metal follows the square root of f: on a band much
             wider than 6:1 "smart" can need more fills
    table_options : None or a dict of table settings, as the keywords of `mom.mesh_kernels`
             (tau_tab, ...)
    orders : None or a dict of settings of the cell-pair rules, as `mom.z_matrix`
    work_dir : the folder for the files (Memory, above), a path, or None: `/var/tmp` where it exists
             and can be written, else the system's folder for temporary files; under WSL, above
             WSL_FILES bytes, the temporary folder of the Windows user. A folder given here is
             always used, also inside WSL. Not in `settings`
    engine : the way every matrix is made, as `mom.z_matrix`, every table, as `mom.mesh_kernels`,
             and every excitation, as `ports.port_impedance`: "auto" (the C++ where it can be used),
             "native" or "python"; the way taken in `SweepResult.engine`. It also chooses the sweep
             of a large board (above): where the C++ cannot take it, "auto" runs the one with files
             (`SweepResult.engine_reason`), "native" is an error
    accuracy : "normal" or "high": the corrections of a compressed solve of a large board ("all")
             stop when Z changes by at most 1e-8 or 1e-12 of its largest entry; below 1 MHz always
             1e-12. "smart" makes no corrections. No effect where the matrices are solved in Python
             (`reported` says so)
    keep_currents : True: the result keeps what gives the currents of the strips (`SweepCurrents`,
             in `SweepResult.currents`): with "smart" at any frequency of the band, usually with a
             small error but **without a bound**: near a resonance that S hardly shows they can be
             wrong altogether, without a sign of it. With "all" at the output frequencies, as
             solved. No other number of the result changes. Memory: with "smart" 16 N r bytes, r
             the number of columns of the basis (`SweepResult.basis`; N = 9792: 12 MB); with "all"
             16 N M F bytes (N = 9792, 2 ports, 501 frequencies: 157 MB), which no check counts
    progress : None or a function, called with a `SweepProgress` after every fill of "smart", once
             it is judged (the first ones, made before S can be judged, at once), and after every
             output frequency of "all". A fill after which the smart sweep gives up before it is
             judged is not told. The call comes in the thread of the caller, and the sweep waits
             for it. An exception it raises ends the sweep and is passed on, the files removed. It
             changes no number; not in `settings`
    Returns a `SweepResult`.

    Raises ValueError, before any table is built, for: mesh not a `Mesh`; ports not a non-empty
    sequence of `FilamentPort`; a bad stack (as `greens._check_stack`); freqs not a 1-D sequence of
    F >= 1 finite numbers > 0 in strictly increasing order;
    method not a `str` of METHODS; an unknown engine or accuracy; keep_currents not a bool; progress
    neither None nor callable; tol not a finite number in (0, 1) (also with "all"); z0 not a finite
    number > 0; table_options or orders neither None nor a dict, or with a key that is not a `str`
    or names an argument of the call it is passed to (mesh, stack, omega; for table_options also
    engine, for orders also kernels); z_s as `mom.z_matrix`, or as `metal.cell_impedances` for metal
    data (a level of the mesh without metal), or a `tl.Ground` (the metal of the ground plane goes
    into the stack); work_dir neither None nor the path of an existing folder in which a folder can
    be made (tried, whatever the method and N); a port with z_g not on the bottom `pec` or metal
    plane of the stack, ports with different z_p, a z_p that carries no rooftop or lies above a
    level that does, a port point in no cell of its level (the messages of `ports.port_impedance`);
    when files will be written, a folder with less than (min(FILLS_MAX, F) + 1) 16 N^2 bytes free,
    no usable folder at all, or, under WSL above WSL_FILES bytes and without work_dir, no answer
    from Windows about its temporary folder or one that cannot be used (Q421). The other errors of
    `mom.mesh_kernels`, `mom.z_matrix`, `ports.port_kernels` and `ports.port_impedance` come from
    the first fill, passed on. During the sweep: a nan or inf in C, B or Z_dir of a fill, a singular
    C at the band middle, a singular reduced matrix, or a nan or inf in Z or S, naming the
    frequency; for a large board with "native" the reason why the C++ cannot be used or cannot take
    the tables at f_max, with "auto" as well if it takes those but not the tables of a later
    frequency (named). MemoryError, with the numbers, if a large board does not fit into the free
    memory: before the first fill and after it. A file that cannot be written or read: the error of
    NumPy or of the system (OSError), passed on.
    """
    mom._check_engine(engine)
    _check_accuracy(accuracy)
    _check_requests(keep_currents, progress)
    mom._check_mesh(mesh)
    ports = pymom_ports._check_ports(ports)
    greens._check_stack(stack)
    freqs = _check_freqs(freqs)
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"method must be one of {METHODS!r}, got {method!r}")
    tol = _checks.positive("tol", tol)
    if not tol < 1.0:
        raise ValueError(f"tol must be a finite real number with 0 < tol < 1, got {tol!r}")
    z0 = _checks.positive("z0", z0)
    table_options = _check_options("table_options", table_options,
                                   ("mesh", "stack", "omega", "engine"))
    orders = _check_options("orders", orders, ("mesh", "kernels", "stack", "omega"))
    if isinstance(z_s, (metal.Metal, Mapping)):
        z_s = metal._check_z_s(z_s, mesh.levels, mesh.grid)
    elif isinstance(z_s, tl.Ground):
        raise ValueError("z_s must be a number, one number per cell, a pymom.metal.Metal or a dict "
                         f"of them by level, got {z_s!r}")
    else:
        mom._check_z_s(mesh, z_s)  # as `mom.z_matrix`, one number per cell allowed
    work_dir = _check_work_dir(work_dir)
    _check_port_places(mesh, ports, stack)

    phase = _phase(stack, freqs[-1])
    reports = set(_refusals(stack, phase, len(freqs))) if method == "smart" else set()
    unknowns = len(mesh.rooftops)
    in_native, no_solve = _native_way(unknowns, engine)
    board = None
    if in_native:  # the tables at f_max first: they decide (Sec. 4b "Failures")
        board = _Board(mesh, ports, stack, z_s, table_options, orders, engine)
        refusal = board.ask(freqs[-1])
        if refusal is not None:
            if engine == "native":
                raise ValueError(refusal)
            board = None  # the reason comes from `mom.z_matrix`, which asks again
    elif no_solve and engine == "native":
        raise ValueError(no_solve)
    smart = None
    ways = []  # engine and engine_reason of the tables, matrices, excitations, in the order made
    if method == "smart" and not reports:
        if board is None:
            def fill(f):
                one = _fill(mesh, ports, stack, f, z_s, table_options, orders, engine)
                reports.update(one.reported)
                ways.append((one.engine, one.engine_reason))
                return one

            folder = _files_folder(work_dir, method, stack, freqs, unknowns)
            smart = _smart(fill, freqs, tol, z0, work_dir=folder, keep_currents=keep_currents,
                           progress=progress)
        else:
            board.check_memory(board.ready[freqs[-1]])
            smart = _large(lambda f, v: board.fill(f, v, reports), unknowns, freqs, tol, z0,
                           keep_currents=keep_currents, progress=progress)
        reports.update(smart.reported)
    if smart is not None and smart.stopped in ("tol", "tables"):
        method_used = "smart"
        z, s = smart.z, smart.s
        error_sweep, error_tables = smart.error_sweep, smart.error_tables
        condition, residual = smart.condition, smart.residual
        currents = smart.currents
    else:
        method_used = "all"
        try:
            if board is None:
                every = _all(mesh, ports, stack, freqs, z0, z_s, table_options, orders, engine,
                             keep_currents, progress)
            else:
                every = board.all(freqs, z0, accuracy, keep_currents, progress)
        except BaseException as error:
            if smart is not None and smart.left is not None:
                error.add_note(smart.left)
            raise
        z, s = every.z, every.s
        error_sweep = error_tables = currents = None
        if keep_currents:
            currents = SweepCurrents(band=(freqs[0], freqs[-1]), freqs=freqs, residual=None,
                                     z=z.copy(), x=every.x)
        condition, residual = every.condition, every.residual
        reports.update(every.reported)
        if board is None:
            ways.append((every.engine, every.engine_reason))
        if smart is not None and board is None:
            condition = max(condition, smart.condition)
            residual = max(residual, smart.residual)
    if board is not None:  # its matrices are of the C++, its tables need not be
        ways = board.ways
    engine_used, engine_reason = mom._engine_of(ways)
    if board is None and accuracy != "normal":
        reports.add(f"accuracy = {accuracy!r} has no effect: the matrices were solved in Python, "
                    "by LAPACK in double, not by the compressed solve of the C++")
    return SweepResult(
        freqs=np.array(freqs), z=z, s=s, z0=z0, method=method, method_used=method_used, tol=tol,
        error_sweep=error_sweep, error_tables=error_tables,
        fills=freqs if smart is None else smart.fills,
        history=() if smart is None else smart.history,
        resonances=() if smart is None else smart.resonances,
        basis=0 if smart is None else smart.basis,
        back_substitutions=0 if smart is None else smart.back_substitutions,
        parked=0 if smart is None else smart.parked,
        phase=phase, condition=condition, residual=residual, reported=tuple(sorted(reports)),
        settings=_settings(method, tol, z_s, table_options, orders, engine, accuracy,
                           keep_currents),
        engine=engine_used, engine_reason=engine_reason or no_solve,
        passes=0 if smart is None else smart.passes, matrices=0 if board is None else board.made,
        currents=currents)
