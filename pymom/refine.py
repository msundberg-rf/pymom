"""Refining the mesh of a circuit until S no longer changes (ladder rung 6).

WP-09b-3, WP-10c-2 (spec/algorithms/meshing.md Sec. 7; D144, D145, D168). `refine_circuit`
(AD-123d) takes the outlines of a circuit and gives its S-parameters with a stated error. It starts
with a coarse mesh and refines: step n = 1, 2, ... has the cell length h_n = h_1 / 2^(n-1) and the
edge step k_n = k_1 + n - 1, both together. In every step, in this order:

1. the mesh (`pymom.circuit.mesh_circuit`); a refused first step is tried again finer;
2. the limits: the unknowns of the circuit and of the longest check line of its feed lines, each
   against the largest number of unknowns of the way it is solved (`largest_unknowns`: the circuit
   in the C++ if it is large, the check lines in Python), and the folder for the files of a sweep
   that writes some;
3. one calibration for each kind of feed line (`pymom.deembed.calibrate_band`), the sweep
   (`pymom.sweep.frequency_sweep`), the de-embedding (`pymom.deembed.deembed`): S_n;
4. from the second solved step on the error of S_n: the change E_n = max |S_n - S_(n-1)| plus the
   errors of the sweep, times their growth kappa_n by the de-embedding (`_kappa`).

The loop ends at the tolerance, at a limit, or when the mesher refuses a finer step. The result is
S of the last solved step; whether it converged, and why the loop ended, is said in it.

WP-08r (frequency-sweep.md Sec. 4c, D180): on request the sweep of the last solved step keeps its
currents, and a function of the caller is told how far the sweeps are.

Conventions (spec/conventions.md): SI units, e^{j omega t}. Input checks: `pymom._checks` (Q148)
and those of the functions called.
"""

import ctypes
import itertools
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from pymom import _checks, _native, circuit, deembed, greens, mesher, mom, sweep
from pymom import metal as pymom_metal
from pymom import ports as pymom_ports
from pymom.ports import FilamentPort

REFINE_TOL = 0.02
"""Default tolerance of `refine_circuit` on the stated error of S, |Delta S| of every entry
(meshing.md Sec. 7). Overridden by the argument `tol` (user accuracy control).

Implements: AD-123d
Decision: D144
"""
MEMORY_PART = 0.75
"""p, the part of the installed main memory that a sweep may take (Sec. 7 "N_max").

Implements: AD-123d
Decision: D145
"""
MEMORY_MATRICES = 4
"""c, the peak memory of a sweep in matrices of 16 N^2 bytes, its fills in files (Sec. 7 "N_max").

Implements: AD-123d
Decision: D145
"""

_NATIVE_BYTES = 24
"""The memory of a sweep in the C++ in bytes per N^2 (Sec. 7 "N_max"): the half matrix, and the full
copy for LAPACK if a compressed solve fails. Serves `largest_unknowns` and `refine_circuit`.

Decision: D168
"""

_FIRST_TRIES = 5
"""The number of steps tried until the mesher accepts one (Sec. 7 item 1). Serves
`refine_circuit`.

Decision: D144
"""


# =========================================================================== data types


@dataclass(frozen=True)
class RefinementStep:
    """One solved step of `refine_circuit`.

    Implements: AD-123d
    Decision: D144

    h, step     : the cell length, m, and the edge step given to `pymom.circuit.mesh_circuit`
    unknowns    : the number of unknowns of the circuit
    unknowns_calibration : that of the largest check line 2 of its kinds of feed line (4 L long),
                  0 without a feed line
    kappa       : kappa_n, the most by which the de-embedding can multiply an error of S (1 without
                  a feed line)
    change      : E_n, the largest |S_n - S_(n-1)| over the output frequencies and all entries; None
                  for the first solved step
    error       : the error stated for s: change + kappa (error_sweep + error_tables), inf where it
                  is not known (`refine_circuit`); None for the first solved step
    s           : S_n, (F, M, M) complex, de-embedded to the drawn line ends
    circuit     : the `pymom.circuit.CircuitMesh`
    sweep       : the `pymom.sweep.SweepResult`, before de-embedding; its `currents` only in the
                  last solved step, and only if asked for
    deembedding : the `pymom.deembed.Deembedding`, None without a feed line
    """

    h: float
    step: int
    unknowns: int
    unknowns_calibration: int
    kappa: float
    change: object
    error: object
    s: np.ndarray
    circuit: object
    sweep: object
    deembedding: object


@dataclass(frozen=True)
class RefinedCircuit:
    """Result of `refine_circuit`.

    Implements: AD-123d
    Decision: D144, D145, D168

    freqs         : the F output frequencies, Hz
    s             : S of the last solved step, (F, M, M) complex, at the drawn line ends
    error         : the error stated for s (`RefinementStep.error`): an estimate, not a bound; inf
                    if it is not known, None after one solved step
    converged     : True only if error <= tol
    stopped       : why the loop ended:
                    "tol": the error is at most the tolerance;
                    "unknowns": the circuit of the next step, or a check line of its feed
                    lines, has more unknowns than allowed;
                    "disk": the folder for the files of the next step is missing or too full;
                    "mesh": the mesher refused the next step
    steps         : tuple of `RefinementStep`, every solved step with its S
    max_unknowns  : N_max, the largest number of unknowns allowed at the last step looked at: that
                    of a sweep in the C++ if the circuit takes this way and the check lines are
                    within that of "python" (`largest_unknowns`), else that of "python"
    memory        : the main memory it was computed from, bytes; None if the user gave the number
    next_unknowns : the unknowns of the step that was not solved ("unknowns", "disk"): the larger
                    number of the circuit and of its longest check line; else None
    reported      : tuple of strings: "step n: " and each report of the outline, the sweep, the
                    calibrations and the de-embedding of the solved steps (equal ones of a step
                    once), then those of the loop, the text of every refusal among them
    settings      : the settings that differ from the defaults (D50): "h", "step", "tol",
                    "max_unknowns", "sweep_tol" and those of the `CircuitMesh` and the
                    `SweepResult`, whose "tol" is "sweep_tol" here
    """

    freqs: np.ndarray
    s: np.ndarray
    error: object
    converged: bool
    stopped: str
    steps: tuple
    max_unknowns: int
    memory: object
    next_unknowns: object
    reported: tuple
    settings: dict


# =========================================================================== N_max (D145)


class _MemoryStatus(ctypes.Structure):
    """MEMORYSTATUSEX of the Windows function GlobalMemoryStatusEx. Serves `largest_unknowns` and
    `refine_circuit`."""

    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64)
        for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                     "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def _installed_memory():
    """The installed main memory in bytes, not the free one (the same computer gives the same limit
    every time): `os.sysconf`, or GlobalMemoryStatusEx on Windows. ValueError that asks for
    `max_unknowns` if neither answers. Serves `largest_unknowns` and `refine_circuit`."""
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):  # no such function, unknown name, no answer
        pages = size = 0
    if pages > 0 and size > 0:
        return pages * size
    windll = getattr(ctypes, "windll", None)
    if windll is not None:
        status = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
        if windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) and status.ullTotalPhys > 0:
            return status.ullTotalPhys
    raise ValueError("the system does not tell how much main memory is installed: give the largest "
                     "number of unknowns with max_unknowns")


def largest_unknowns(*, memory=None, engine="auto"):
    """The largest number of unknowns N_max that a sweep can hold in main memory.

    Implements: AD-123d
    Decision: D145, D168

    meshing.md Sec. 7 "N_max": with the C++ N_max = floor(sqrt(p M / 24)), p = MEMORY_PART: half of
    each matrix, one at a time, and room for LAPACK if a compressed solve fails (frequency-sweep.md
    Sec. 4b). In Python N_max = floor(sqrt(p M / (16 c))), c = MEMORY_MATRICES; the fills do not
    count: between their uses they lie in files (Sec. 4a).

    memory : M, the main memory in bytes, or None: the installed memory of this computer. In a
             container with a memory limit the system still tells that of the computer: give the
             limit
    engine : as `pymom.sweep.frequency_sweep`: "native", or "auto" where the C++ and its solve can
             be used here, for a sweep in the C++; "python" for the other one. A circuit with fewer
             than `pymom.sweep.LARGE_FROM` unknowns takes the way of "python" with every engine
    Returns N_max (int).

    Raises ValueError for memory neither None nor a finite real number > 0, for an unknown engine,
    and if the system does not tell the installed memory.
    """
    mom._check_engine(engine)
    memory = _installed_memory() if memory is None else _checks.positive("memory", memory)
    if engine == "native" or engine == "auto" and _native.solve_available()[0]:
        return math.isqrt(math.floor(MEMORY_PART * memory / _NATIVE_BYTES))
    return math.isqrt(math.floor(MEMORY_PART * memory / (16 * MEMORY_MATRICES)))


# =========================================================================== parts of a step


def _first_h(drawn, stack, f_max, grid):
    """h_1 (Sec. 7 "First mesh"): the smaller of the smallest drawn width of a port line and a tenth
    of the smallest guided wavelength (D100) over the levels with metal, one that is undefined
    left out. `drawn`: the `pymom.circuit._Drawn`. ValueError if nothing is left. Serves
    `refine_circuit`."""
    lengths = [(end.high - end.low) / grid for end in drawn.ends if end is not None]
    for z in drawn.levels:
        guided = mom._guided_wavelength(stack, 2.0 * math.pi * f_max, z)
        if guided is not None:
            lengths.append(guided / mom.CELLS_PER_WAVELENGTH)
    if not lengths:
        raise ValueError("no first cell length: there is no port at a line end, and the guided "
                         "wavelength is not defined at any level with metal; give h")
    return min(lengths)


def _kappa(s, boxes, z0):
    """kappa (Sec. 7): the most by which the de-embedding can multiply an error of S: over all
    frequencies, rows i and columns j the largest (sum of the moduli of row i of (1 - S_D s22)
    s12^-1) (sum of the moduli of column j of s21^-1 (1 - s22 S_D)). s12, s21, s22 are the diagonal
    matrices of the error boxes as S-parameters for z0, port 1 at the port of the circuit.

    s     : S_D, (F, M, M)
    boxes : per frequency the M `pymom.deembed.ErrorBox`, None for a port without a feed line (s22 =
            0, s12 = s21 = 1)
    Serves `refine_circuit`."""
    largest = 0.0
    for s_d, row in zip(s, boxes):
        s12, s21, s22 = (np.full(len(row), value, dtype=complex) for value in (1.0, 1.0, 0.0))
        for p, box in enumerate(row):
            if box is not None:
                total = box.a + box.b / z0 + box.c * z0 + box.d
                s12[p] = 2.0 * (box.a * box.d - box.b * box.c) / total
                s21[p] = 2.0 / total
                s22[p] = (-box.a + box.b / z0 - box.c * z0 + box.d) / total
        one = np.eye(len(row))
        left = (one - s_d * s22) / s12  # the columns times s22 and 1/s12
        right = (one - s22[:, None] * s_d) / s21[:, None]  # the rows times s22 and 1/s21
        rows = np.sum(np.abs(left), axis=1)
        columns = np.sum(np.abs(right), axis=0)
        growth = float(np.max(rows) * np.max(columns))
        _checks.finite_value("kappa, the growth of the sweep errors by the de-embedding", growth)
        largest = max(largest, growth)
    return largest


def _sweep_errors(result):
    """(error_sweep, error_tables) of a `SweepResult` as numbers (Sec. 7 item 4): None ("all")
    counts as 0; error_tables as inf if a kernel table was accepted at its limit, with either
    method. Serves `refine_circuit`."""
    error_sweep = 0.0 if result.error_sweep is None else result.error_sweep
    error_tables = 0.0 if result.error_tables is None else result.error_tables
    if sweep._LIMIT_TEXT in result.reported:
        error_tables = math.inf
    return error_sweep, error_tables


def _step_reports(meshed, result, calibrations, deembedding):
    """The reports of the functions called in a step, equal ones once: outline, sweep,
    calibrations, with the reason why one was made by Python without being asked to, de-embedding.
    Serves `refine_circuit`."""
    texts = [*meshed.outline.reported, *result.reported]
    for calibration in calibrations:
        if calibration.points.engine_reason:
            texts.append(f"calibration: {calibration.points.engine_reason}")
        texts.extend(calibration.points.scale_reported)
        for point in calibration.points.points:
            texts.extend((*point.reported, *point.half_wave))
    if deembedding is not None:
        texts.extend(deembedding.reported)
    return list(dict.fromkeys(texts))


def _with_step(progress, step):
    """The function that passes a `pymom.sweep.SweepProgress` on to `progress` with the number of
    the step in it; None for None. Serves `refine_circuit`."""
    if progress is None:
        return None
    return lambda one: progress(replace(one, step=step))


# =========================================================================== entry


def refine_circuit(metal, ports, stack, freqs, *, h=None, step=1, tol=REFINE_TOL,
                   max_unknowns=None, method="smart", sweep_tol=sweep.SWEEP_TOL, z0=50.0, z_s=0,
                   k_l=deembed.K_L, work_dir=None, edge_cut=mesher.EDGE_CUT, shift=True,
                   height=None, grid=mom.GRID, table_options=None, orders=None, engine="auto",
                   accuracy="normal", keep_currents=False, progress=None):
    """S-parameters of a circuit from its metal outlines, the mesh refined until S settles.

    Implements: AD-123d, AD-125c, AS-071b
    Decision: D50, D144, D145, D155, D164, D166, D168, D180

    meshing.md Sec. 7. Each step halves the cell length and raises the edge step by one. The loop
    ends when the stated error is at most `tol`, or when the next step is too large for the
    computer.

    **The error is an estimate, not a bound**: the change of S into the last step plus the errors of
    its sweep, times their growth by the de-embedding. On the circuits measured the change was 2
    to 42 times the error left (with `edge_cut` 0.2). Errors common to all steps (the model of the
    metal, the length of the feed lines) are not in it. S is compared at the output frequencies
    only: a resonance that lies between two of them is not seen. On the steep edge of a filter a
    small shift in frequency is a large change of S; S of every step is kept in `steps`, so that
    it can be looked at.

    metal, ports, stack, k_l, edge_cut, shift, height, grid : as `pymom.circuit.mesh_circuit`, its
               f_max the largest of `freqs`. A `FilamentPort` (a port without a feed line) needs
               its feed size s: without it the feed area follows the mesh and S does not settle
    freqs    : the F output frequencies, Hz, strictly increasing
    h        : the cell length of the first mesh, m; None: the smaller of the smallest drawn width
               of a port line and a tenth of the guided wavelength at the largest frequency
    step     : the edge step of the first mesh, integer >= 0
    tol      : the tolerance on the stated error of S, 0 < tol < 1
    max_unknowns : the largest number of unknowns, an integer >= 1, for the circuit and the check
               lines; None: `largest_unknowns`, from the installed main memory, for each in the way
               it is solved: a circuit of `pymom.sweep.LARGE_FROM` unknowns or more in the C++ where
               that can be used, the check lines in Python. **A number above what the memory holds
               makes the computer swap**: the run then takes very long. In a container with a
               memory limit the system tells the memory of the whole computer: give the number
               there
    method, z0, table_options, orders, work_dir : as `pymom.sweep.frequency_sweep`
    engine   : the way every matrix is made, as `pymom.mom.z_matrix`, and every table, as
               `pymom.mom.mesh_kernels`, in the sweeps and the calibrations: "auto" (the C++ where
               it can be used), "native" or "python". The way taken by the sweep of a step is in its
               `sweep` (`SweepResult.engine`, `engine_reason`); a calibration that took Python
               without being asked to gives its reason in `reported`. A circuit above the largest
               number for "python" is swept with "native", its tables too: no other way has room for
               it, and a stack that the C++ does not take is then an error
    accuracy : as `pymom.sweep.frequency_sweep`, for the sweeps
    keep_currents : True: the sweep of the last solved step keeps its currents
               (`steps[-1].sweep.currents`, a `pymom.sweep.SweepCurrents`); those of the step before
               are dropped as soon as the next one is solved. They belong to the ports of the mesh,
               at the outer ends of the added feed lines, not to the drawn line ends. **No bound is
               stated for them**, and `error` does not speak of them: near a resonance that S hardly
               shows they can be wrong altogether
    progress : None or a function, called as by `pymom.sweep.frequency_sweep` during the sweep of
               every step, `step` of the `pymom.sweep.SweepProgress` the number of the step, as in
               `reported` (a refused mesh counts). Not called during the meshing, the calibrations
               and the de-embedding. An exception it raises ends the loop and is passed on.
               Only the error of a sweep that `progress` itself runs and that finds no folder or no
               room for its files counts as one of the step: from the second step on the loop then
               ends with `stopped` "disk"
    sweep_tol : the `tol` of `pymom.sweep.frequency_sweep`
    z_s      : what the strips are made of (metal-loss.md Sec. 6): a `pymom.metal.Metal`, or a dict
               level (m) -> `Metal` with a key for every level of the outlines; the same for the
               circuit and the calibration of its feed lines, Z_s at every frequency that is
               filled. Or one surface impedance for all cells and frequencies, Ohm. None per cell:
               the cells change with every step. (`metal` is the outlines)
    Returns a `RefinedCircuit`: S of the last solved step, `stopped` ("tol": the error is at most
    tol; "unknowns": the next step needs more unknowns than allowed; "disk": no folder or not
    enough room for the files of its sweep (a sweep in the C++ writes none); "mesh": the mesher
    refused it), `converged` True only for "tol". With one solved step there is no error to state
    (None).

    The error is infinite, so that the loop cannot end with "tol", where it is not known: a kernel
    table of the sweep accepted at its limit, or a `FilamentPort` without a cell centre in its
    square of side s, at this step or the one before (`reported` says so: a larger s or a smaller h
    helps). **The tables of the calibrations are not checked**: one accepted at its limit is
    neither counted nor reported.

    **Time**: every step takes about 5 to 10 times as long as the one before. **Memory**: as
    `pymom.sweep.frequency_sweep`.

    **Feed lines**: an added feed line can grow by up to one cell from step to step and then meet
    other metal, which ends the loop ("mesh"); `LineEnd.length` fixes its length.

    Raises ValueError, before anything is meshed, for: an unknown engine or accuracy; keep_currents
    not a bool; progress neither None nor callable; "engine" in table_options; freqs as
    `frequency_sweep`; tol not a finite number in (0, 1); max_unknowns neither None nor an integer
    >= 1; step not an integer >= 0; h neither None nor a finite number > 0; a `FilamentPort` without
    s; a bad stack (`greens._check_stack`); metal that is no list of outlines or a `LineEnd`
    not on a line end of it, as `mesh_circuit`; z_s not one finite number with Re z_s >= 0, a
    `pymom.metal.Metal` or a dict of them with one for every level of the outlines; no h given and
    none found; no max_unknowns given and the installed memory unknown. The other inputs are checked
    by the functions called, in the first step, so a bad `method` or `work_dir` is found only after
    its calibrations. Raises ValueError as well if the mesher refuses the first five steps (the last
    refusal), if the first step that is meshed is above a limit, and at any step if the circuit is
    above the largest number for "python" and the C++ cannot take it (the reason). An error of a
    calibration, a sweep or a de-embedding is passed on, in a later step too: S of the steps before
    is then not returned. RuntimeError if a step has no more unknowns than the one before (an
    internal error).
    """
    mom._check_engine(engine)
    sweep._check_accuracy(accuracy)
    sweep._check_requests(keep_currents, progress)  # `_with_step` would hide a wrong `progress`
    if isinstance(table_options, Mapping):  # anything else: by the functions called
        deembed._no_engine(table_options)
    grid = mom._check_grid(grid)
    ports = circuit._check_ports(ports)
    for p, port in enumerate(ports):
        if isinstance(port, FilamentPort) and port.s is None:
            raise ValueError(f"ports[{p}] is a FilamentPort without its feed size s: its feed area "
                             "would follow the mesh (D61) and S would not settle; give s")
    greens._check_stack(stack)
    freqs = sweep._check_freqs(freqs)
    f_max = freqs[-1]
    tol = _checks.positive("tol", tol)
    if not tol < 1.0:
        raise ValueError(f"tol must be a finite real number with 0 < tol < 1, got {tol!r}")
    step = _checks.integer("step", step, 0)
    given = {}  # the settings of the loop itself that differ from the defaults (D50)
    if h is not None:
        h = given["h"] = _checks.positive("h", h)
    if step != 1:
        given["step"] = step
    if tol != REFINE_TOL:
        given["tol"] = tol
    memory = None
    if max_unknowns is None:
        memory = _installed_memory()
        limit = largest_unknowns(memory=memory, engine="python")
        limit_native = largest_unknowns(memory=memory, engine="native")
        limit_from = f"from {memory} bytes of installed memory"
    else:
        limit = given["max_unknowns"] = _checks.integer("max_unknowns", max_unknowns, 1)
        limit_native = limit
        limit_from = "given as max_unknowns"
    limit_python = limit
    drawn = circuit._line_ends(metal, ports, grid)
    z_s = pymom_metal._check_z_s(z_s, sorted(drawn.levels), grid)
    metal = [([(x / grid, y / grid) for x, y in polygon], z) for polygon, z in drawn.outlines]
    if h is None:
        h = _first_h(drawn, stack, f_max, grid)

    solver = {"table_options": table_options, "orders": orders, "z_s": z_s}
    steps = []
    from_calls, from_loop = [], []  # the two parts of `reported`
    followed = False  # the feed area of a port followed the mesh in the step before
    stopped = next_unknowns = None
    for n in itertools.count(1):
        # ---------------------------------------------------------- the mesh (Sec. 7 item 1)
        h_n, k_n = h / 2 ** (n - 1), step + n - 1
        try:
            meshed = circuit.mesh_circuit(metal, ports, stack, f_max, h_n, k_n, k_l=k_l,
                                          edge_cut=edge_cut, shift=shift, height=height, grid=grid)
        except ValueError as error:
            if not steps and n == _FIRST_TRIES:
                raise
            from_loop.append(f"step {n}: {error}")
            if steps:
                stopped = "mesh"
                break
            continue

        # ---------------------------------------------------------------- the limits (item 2)
        kinds = [None if feed is None else deembed.feed_kind(feed, stack, f_max, k_l=k_l)
                 for feed in meshed.feeds]
        feeds = {}  # one feed line of each kind
        for kind, feed in zip(kinds, meshed.feeds):
            if feed is not None:
                feeds.setdefault(kind, feed)
        unknowns = len(meshed.mesh.rooftops)
        unknowns_calibration = max(
            (len(deembed.check_line_mesh(kind, 2, grid=grid).mesh.rooftops) for kind in feeds),
            default=0)
        larger = max(unknowns, unknowns_calibration)
        if steps:
            last = steps[-1]
            if (unknowns <= last.unknowns
                    or larger <= max(last.unknowns, last.unknowns_calibration)):
                raise RuntimeError(f"internal error: step {n} has {unknowns} unknowns ({larger} "
                                   "with its check lines), not more than the step before")
        # a circuit that the C++ sweeps has its own limit, if the check lines keep that of Python
        in_native, _ = sweep._native_way(unknowns, engine)
        lines_fit = unknowns_calibration <= limit_python
        limit = limit_native if in_native and lines_fit else limit_python
        if larger > limit:
            count = larger if lines_fit or not in_native else unknowns_calibration
            refusal = (f"step {n}: {count} unknowns (circuit {unknowns}, longest check line of a "
                       f"feed line {unknowns_calibration}) are above the largest number N_max = "
                       f"{limit}, {limit_from}")
            if not steps:
                raise ValueError(f"{refusal}; no step is solved yet, so there is no result. A "
                                 "larger h or max_unknowns may allow it")
            from_loop.append(refusal)
            stopped, next_unknowns = "unknowns", larger
            break

        # ---------------------------------------------------------------------- S_n (item 3)
        # a circuit that only the C++ has room for must not end in the sweep with files
        only_native = in_native and unknowns > limit_python
        try:
            folder = None  # the C++ writes no files; if it refuses, the sweep asks for the folder
            if not in_native:
                folder = sweep._files_folder(work_dir, method, stack, freqs, unknowns)
            calibrations = {kind: deembed.calibrate_band(feed, stack, freqs, f_max=f_max, k_l=k_l,
                                                         grid=grid, engine=engine, **solver)
                            for kind, feed in feeds.items()}
            result = sweep.frequency_sweep(meshed.mesh, meshed.ports, stack, freqs, method=method,
                                           tol=sweep_tol, z0=z0,
                                           work_dir=work_dir if folder is None else folder,
                                           engine="native" if only_native else engine,
                                           accuracy=accuracy, keep_currents=keep_currents,
                                           progress=_with_step(progress, n), **solver)
        except sweep._FolderError as error:
            if not steps:
                raise ValueError(f"step {n}, {unknowns} unknowns: {error}; no step is solved yet, "
                                 "so there is no result") from error
            from_loop.append(f"step {n}: {error}")
            stopped, next_unknowns = "disk", larger
            break
        if steps and keep_currents:  # only the last solved step keeps its currents
            last = replace(steps[-1], sweep=replace(steps[-1].sweep, currents=None))
            steps[-1] = last  # `last` was the other name of the step that held them
        deembedding = None
        s = result.s
        if feeds:
            deembedding = deembed.deembed(result.z, freqs, meshed.mesh, meshed.ports, meshed.feeds,
                                          list(calibrations.values()), stack, z0=z0, f_max=f_max,
                                          k_l=k_l, **solver)
            s = deembedding.s_d
        from_calls.extend(f"step {n}: {text}" for text in _step_reports(
            meshed, result, calibrations.values(), deembedding))

        # ------------------------------------------------------------------ its error (item 4)
        kappa = _kappa(s, [[None if kind is None else calibrations[kind].box(f) for kind in kinds]
                           for f in freqs], result.z0)
        error_sweep, error_tables = _sweep_errors(result)
        if result.error_sweep is None:
            both = "error_sweep" if math.isinf(error_tables) else "error_sweep and error_tables"
            from_loop.append(f"step {n}: the sweep ran by 'all' and gives no error of its own: "
                             f"{both} counted as 0")
        if math.isinf(error_tables):
            from_loop.append(f"step {n}: a kernel table was accepted at its limit (D93): "
                             "error_tables counts as infinite, so the error of S is not known")
        follows = False
        for p, (port, feed) in enumerate(zip(meshed.ports, meshed.feeds)):
            if feed is None and not pymom_ports._centred_cells(meshed.mesh, port):
                follows = True
                from_loop.append(f"step {n}: ports[{p}] at ({port.x!r}, {port.y!r}) m: no cell "
                                 f"centre lies in its square of side s = {port.s!r} m, so its feed "
                                 "area follows the mesh: the error of this step and of the next is "
                                 "infinite. A larger s or a smaller h helps")
        change = error = None
        if steps:
            change = float(np.max(np.abs(s - steps[-1].s)))
            error = change + kappa * (error_sweep + error_tables)
            if follows or followed:
                error = math.inf
        followed = follows
        steps.append(RefinementStep(h=h_n, step=k_n, unknowns=unknowns,
                                    unknowns_calibration=unknowns_calibration, kappa=kappa,
                                    change=change, error=error, s=s, circuit=meshed, sweep=result,
                                    deembedding=deembedding))
        if error is not None and error <= tol:
            stopped = "tol"
            break

    # -------------------------------------------------------------------------- the result
    last = steps[-1]
    error_sweep, error_tables = _sweep_errors(last.sweep)
    alone = last.kappa * (error_sweep + error_tables)  # Q428 (a)
    if alone > tol:
        from_loop.append(f"kappa (error_sweep + error_tables) = {alone:.3g} of the last step alone, "
                         f"kappa = {last.kappa:.3g}, is above tol = {tol:.3g}: a finer mesh cannot "
                         "reach it, a smaller sweep_tol or tau_tab (table_options) may")
    if edge_cut > mesher.EDGE_CUT:
        from_loop.append(f"edge_cut = {edge_cut!r} is above {mesher.EDGE_CUT!r}: the change of S "
                         "from step to step can be smaller than the error left (meshing.md Sec. 7)")
    if stopped != "tol":
        stated = ("only one step was solved, so there is no error to state" if last.error is None
                  else f"the error stated is {last.error:.3g}, tol {tol:.3g}")
        from_loop.append(f"not converged, the loop ended with {stopped!r}: {stated}")
    settings = dict(given)
    if last.sweep.tol != sweep.SWEEP_TOL:
        settings["sweep_tol"] = last.sweep.tol
    settings.update(last.circuit.settings)
    settings.update((name, value) for name, value in last.sweep.settings.items()
                    if name not in ("tol", "engine"))  # tol: sweep_tol here
    if engine != "auto":  # not "native" of `only_native`
        settings["engine"] = engine
    return RefinedCircuit(freqs=np.array(freqs), s=last.s, error=last.error,
                          converged=stopped == "tol", stopped=stopped, steps=tuple(steps),
                          max_unknowns=limit, memory=memory, next_unknowns=next_unknowns,
                          reported=tuple(from_calls + from_loop), settings=settings)
