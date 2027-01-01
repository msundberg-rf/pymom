"""The results file of a pymom run (WP-V1 Sec. 4.2, Q259 (a); WP-07e-1v): the format
`pymom-results-1` is defined in spec/formats/results-file.md (below RF), the one definition of
every key, shape, unit, JSON form and reader rule; this module writes and reads it. No physics
here: the file stores what pymom returned. Presentation only (Q253, Q260): no register entry.
"""

import datetime
import importlib.metadata
import json
import pathlib
import subprocess
from dataclasses import dataclass

import numpy as np

from pymom import deembed as _deembed
from pymom import mom

FORMAT = "pymom-results-1"
"""The `format` entry of `meta`; `read_results` refuses any other."""

KEYS = ("cells", "rooftops", "freqs", "z", "s", "x", "z0", "ports", "meta")
"""The required arrays of a results file (RF Sec. 2.1); `read_results` refuses a file without
any of them."""

OPTIONAL_KEYS = ("z_d", "s_d")
"""The arrays of the optional group "de-embedding" (RF Sec. 2.2): both or neither, present
exactly when `meta` holds `deembedding`."""

META_KEYS = ("format", "settings", "pymom_version", "git_commit", "date")
"""The required keys of `meta` (RF Sec. 3.1)."""

OPTIONAL_META_KEYS = ("deembedding", "grid")
"""The optional keys of `meta` (RF Sec. 3.2, 3.3): the record of the de-embedding; the grid of
the mesh in steps per metre (written exactly when it is not `_FILE_GRID`)."""

_FILE_GRID = 10**9
"""The grid of a results file without the `grid` key, RF Sec. 3.3: fixed by format version 1,
not by `pymom.mom.GRID`. Serves `write_results`, `read_results`.

Decision: D114
"""


@dataclass
class Results:
    """The contents of a results file.

    mesh      : `pymom.mom.Mesh`, rebuilt from the stored cells on the grid of RF Sec. 3.3
                (`meta["grid"]`, absent = `_FILE_GRID`; its rooftops checked against the
                stored list)
    freqs     : (F,) float, Hz
    z         : (F, M, M) complex, Ohm, the port impedance matrices
    s         : (F, M, M) complex, the scattering matrices for z0
    z0        : float, Ohm, the reference impedance of S
    x         : (F, N, M) complex, A, X = C^-1 B per frequency (`PortImpedance.x`)
    ports     : (M, 4) float, m, per port (x, y, z_g, z_p)
    settings  : list of F dicts, the settings of each frequency (JSON form: keys as strings,
                tuples as lists)
    meta      : dict, the whole `meta` JSON (format, settings, pymom version, git commit,
                date; RF Sec. 3)
    z_d, s_d  : (F, M, M) complex, Z_D (Ohm) and S_D between the reference planes (RF
                Sec. 2.2), or None for a file without de-embedding
    deembedding : dict, the record of the de-embedding as stored (`meta["deembedding"]`, RF
                Sec. 3.2), or None
    """

    mesh: object
    freqs: np.ndarray
    z: np.ndarray
    s: np.ndarray
    z0: float
    x: np.ndarray
    ports: np.ndarray
    settings: list
    meta: dict
    z_d: np.ndarray | None = None
    s_d: np.ndarray | None = None
    deembedding: dict | None = None


def _json_safe(value):
    """`value` in a form JSON stores and reads back unchanged: dict keys as strings (a
    non-string key by its repr), tuples as lists, NumPy scalars as Python numbers, other
    objects by repr. Two keys of one dict that give the same string (e.g. 1 and "1") raise
    ValueError instead of being merged. Serves `write_results`."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = k if isinstance(k, str) else repr(k)
            if key in out:
                raise ValueError(f"settings: the keys {key!r} collide when stored as strings")
            out[key] = _json_safe(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, complex):
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _git_commit():
    """The commit of the repository holding pymom, or None. Serves `write_results`."""
    where = pathlib.Path(mom.__file__).resolve().parent
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=where, capture_output=True,
                             text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _version():
    """The installed pymom version, or None. Serves `write_results`."""
    try:
        return importlib.metadata.version("pymom")
    except importlib.metadata.PackageNotFoundError:
        return None


def _port_rows(ports):
    """(M, 4) float array (x, y, z_g, z_p) from `FilamentPort`-like objects or an (M, 4)
    array. Serves `write_results`."""
    rows = []
    for port in ports:
        if hasattr(port, "z_p"):
            rows.append((port.x, port.y, port.z_g, port.z_p))
        else:
            rows.append(tuple(port))
    out = np.array(rows, dtype=float)
    if out.ndim != 2 or out.shape[1] != 4:
        raise ValueError(f"ports must give (x, y, z_g, z_p) per port, got shape {out.shape}")
    return out


def _complex(value):
    """A complex number as `[re, im]` (RF Sec. 3, Q291 (a)), None as None. Serves
    `_record`."""
    if value is None:
        return None
    value = complex(value)
    return [float(value.real), float(value.imag)]


def _number(value):
    """A real number as a Python float, None as None. Serves `_record`."""
    return None if value is None else float(value)


def _box(box):
    """The *box* object of RF Sec. 3.2 (`ErrorBox`), None as None. Serves `_record`."""
    if box is None:
        return None
    return {"a": _complex(box.a), "b": _complex(box.b), "c": _complex(box.c),
            "d": _complex(box.d), "asymmetry_z": _number(box.asymmetry_z),
            "asymmetry_i": _number(box.asymmetry_i)}


def _line(line):
    """The *line* object of RF Sec. 3.2 (`LineParameters`), None as None. Serves `_record`."""
    if line is None:
        return None
    return {"available": bool(line.available), "gamma": _complex(line.gamma),
            "z_c": _complex(line.z_c), "eps_eff": _complex(line.eps_eff),
            "gain": None if line.gain is None else bool(line.gain)}


def _self_check(check):
    """The *self-check* object of RF Sec. 3.2 (`SelfCheck`), None as None. Serves
    `_record`."""
    if check is None:
        return None
    return {"delta_gamma": _number(check.delta_gamma), "delta_z": _number(check.delta_z),
            "beta_ell_1": _number(check.beta_ell_1), "shift": _complex(check.shift)}


def _point(point):
    """The *point* object of RF Sec. 3.2 (`CalibrationPoint`; `z_std`, `check_1`, `check_2`,
    `settings` not stored). Serves `_record`."""
    return {"freq": float(point.freq), "box": _box(point.box), "line_1": _line(point.line_1),
            "line_2": _line(point.line_2), "self_check": _self_check(point.self_check),
            "half_wave": [str(s) for s in (point.half_wave or ())],
            "reported": [str(s) for s in (point.reported or ())]}


def _kind(kind):
    """The *kind* object of RF Sec. 3.2 (`FeedKind`); the key `across` only when the kind has
    offsets. Serves `_record`."""
    record = {"width": float(kind.width), "cell_length": float(kind.cell_length),
              "z_p": float(kind.z_p), "z_g": float(kind.z_g),
              "cells_across": int(kind.cells_across), "length_cells": int(kind.length_cells),
              "s": _number(kind.s), "r_0": _number(kind.r_0)}
    if kind.across is not None:
        record["across"] = [float(v) for v in kind.across]
    return record


def _calibration_list(calibrations):
    """`calibrations` as a list (RF Sec. 5 item 3): a str, bytes, dict, set or a
    value that is not iterable raises ValueError; any other iterable is taken in its order.
    Serves `write_results`."""
    if isinstance(calibrations, (str, bytes, dict, set)):
        raise ValueError(f"calibrations must be a sequence of Calibration, got "
                         f"{calibrations!r}")
    try:
        return list(calibrations)
    except TypeError:
        raise ValueError(f"calibrations must be a sequence of Calibration, got "
                         f"{calibrations!r}") from None


def _check_point(n, m, point):
    """Raise ValueError unless the classes of the calibration point's box, line_1, line_2 and
    self_check are `ErrorBox`, `LineParameters` and `SelfCheck` (RF Sec. 5 item 5); n, m name
    it as `calibrations[n].points[m]`. Serves `write_results`."""
    for name, cls in (("box", _deembed.ErrorBox), ("line_1", _deembed.LineParameters),
                      ("line_2", _deembed.LineParameters),
                      ("self_check", _deembed.SelfCheck)):
        value = getattr(point, name)
        if not isinstance(value, cls):
            raise ValueError(f"calibrations[{n}].points[{m}].{name} must be a "
                             f"pymom.deembed.{cls.__name__}, got {value!r}")


def _record(deembedding, calibrations, mesh, freqs, z0, count_m):
    """The record `meta["deembedding"]` of RF Sec. 3.2 from a `pymom.deembed.Deembedding` and
    the `Calibration` objects given to `deembed` (a list, from `_calibration_list`), after the
    refusals of `write_results` that concern them (RF Sec. 5); `count_m` is the run's M.
    Serves `write_results`."""
    if not isinstance(deembedding, _deembed.Deembedding):
        raise ValueError(f"deembedding must be a pymom.deembed.Deembedding or None, got "
                         f"{deembedding!r}")
    count_f = freqs.shape[0]
    if not np.array_equal(np.asarray(deembedding.freqs), freqs):
        raise ValueError("deembedding.freqs differ from freqs: the de-embedding must be of "
                         "this run's frequencies")
    for name in ("planes", "kinds", "coupling", "d_c"):
        count = len(getattr(deembedding, name))
        if count != count_m:
            raise ValueError(f"deembedding.{name} must hold one entry per port of the run "
                             f"(M = {count_m}), got {count}")
    for name in ("z_d", "s_d"):
        shape = np.shape(getattr(deembedding, name))
        if shape != (count_f, count_m, count_m):
            raise ValueError(f"deembedding.{name} must have shape {(count_f, count_m, count_m)}"
                             f" (F, M, M), got {shape}")
    if deembedding.z0 != z0:
        raise ValueError(f"deembedding.z0 ({deembedding.z0!r}) differs from z0 ({z0!r}): S_D "
                         "and S must share the reference impedance (RF Sec. 2.2)")
    for p in range(count_m):
        unset = [getattr(deembedding, name)[p] is None
                 for name in ("planes", "kinds", "coupling", "d_c")]
        if any(unset) and not all(unset):
            raise ValueError(f"port {p}: deembedding.planes[{p}], .kinds[{p}], .coupling[{p}] "
                             f"and .d_c[{p}] must be all set or all None")
    for n, cal in enumerate(calibrations):
        if not isinstance(cal, _deembed.Calibration):
            raise ValueError(f"calibrations[{n}] must be a pymom.deembed.Calibration, got "
                             f"{cal!r}")
        for m, point in enumerate(cal.points):
            _check_point(n, m, point)
    kinds = []
    for kind in deembedding.kinds:
        if kind is not None and kind not in kinds:
            kinds.append(kind)
    for n, cal in enumerate(calibrations):
        if cal.kind not in kinds:
            raise ValueError(f"calibrations[{n}]: its kind {cal.kind!r} is used by no port")
    for kind in kinds:
        seen = set()
        for cal in calibrations:
            if cal.kind != kind:
                continue
            for point in cal.points:
                if point.freq in seen:
                    raise ValueError(f"the kind {kind!r} has two calibration points at "
                                     f"{float(point.freq)} Hz among the calibrations given")
                seen.add(point.freq)
    for kind in kinds:
        have = {point.freq for cal in calibrations if cal.kind == kind for point in cal.points}
        absent = [float(f) for f in freqs if f not in have]
        if absent:
            raise ValueError(f"the kind {kind!r} has no calibration point at {absent} Hz among "
                             f"the calibrations given")
    index_of = {cell: k for k, cell in enumerate(mesh.cells)}
    count_p = len(mesh.cells)
    port_entries = []
    for p, plane in enumerate(deembedding.planes):
        if plane is None:
            port_entries.append(None)
            continue
        cells = []
        for cell in plane.cells:
            if cell not in index_of:
                raise ValueError(f"port {p}: the feed-line cell {cell!r} is not a cell of the "
                                 "mesh")
            cells.append(index_of[cell])
        coupling = [int(k) for k in (deembedding.coupling[p] or ())]
        for k in coupling:
            if not 0 <= k < count_p:
                raise ValueError(f"port {p}: the coupling cell {k} is not a cell of the mesh "
                                 f"({count_p} cells)")
        port_entries.append({"kind": kinds.index(deembedding.kinds[p]), "axis": plane.axis,
                             "plane": float(plane.plane), "end": float(plane.end),
                             "cells": cells, "coupling": sorted(coupling),
                             "d_c": float(deembedding.d_c[p])})
    cal_entries = []
    for cal in calibrations:
        cal_entries.append({
            "kind": kinds.index(cal.kind), "length": float(cal.length), "n_g": float(cal.n_g),
            "f_max": float(cal.f_max), "ell_1": float(cal.ell_1), "ell_2": float(cal.ell_2),
            "f_s": _number(cal.f_s), "scale_box": _box(cal.scale_box),
            "scale_error": _complex(cal.scale_error),
            "scale_reported": [str(s) for s in (cal.scale_reported or ())],
            "feed_cells": int(cal.feed_cells), "settings": _json_safe(cal.settings),
            "points": [_point(point) for point in cal.points]})
    return {"z0": float(deembedding.z0),
            "condition": [float(v) for v in deembedding.condition],
            "asymmetry": [float(v) for v in deembedding.asymmetry],
            "kinds": [_kind(kind) for kind in kinds], "ports": port_entries,
            "reported": [str(s) for s in deembedding.reported],
            "settings": _json_safe(deembedding.settings), "calibrations": cal_entries}


def write_results(path, *, mesh, freqs, z, s, z0, x, ports, settings, deembedding=None,
                  calibrations=()):
    """Write one results file (`.npz`, RF) at `path` (exactly this path; no suffix added).

    mesh     : `pymom.mom.Mesh`
    freqs    : F frequencies, Hz
    z, s     : F x M x M, the port impedance and scattering matrices
    z0       : the reference impedance of s, Ohm
    x        : F x N x M, the coefficient vectors (`PortImpedance.x` of each frequency)
    ports    : M `pymom.ports.FilamentPort` (or rows (x, y, z_g, z_p))
    settings : F dicts, the settings of each frequency (e.g. `PortImpedance.settings`, plus
               any report the caller wants shown, such as the lambda_g/10 report)
    deembedding  : None, or the `pymom.deembed.Deembedding` of this run: then the arrays
               `z_d`, `s_d` (RF Sec. 2.2) and `meta["deembedding"]` (RF Sec. 3.2) are written
    calibrations : the `pymom.deembed.Calibration` objects given to `deembed` (every one is
               stored, in the order given); only with `deembedding`
    Returns the `meta` dict as stored (and as `read_results` gives it back). `meta["grid"]` =
    `mesh.grid` is written exactly when the mesh's grid is not `_FILE_GRID` (10^9 steps per
    metre, RF Sec. 3.3).

    Raises ValueError, before anything is written, for: arrays of inconsistent shapes; no
    frequency (F = 0); z0 not a finite real number > 0; settings keys that collide when stored
    as strings; deembedding neither None nor a `Deembedding`; deembedding.freqs not equal to
    freqs; a de-embedding of another port count than the run's M (deembedding.planes, .kinds,
    .coupling, .d_c not of length M, .z_d or .s_d not of shape (F, M, M)); deembedding.z0 !=
    z0; a port whose planes, kinds, coupling and d_c entries are not all set or all None;
    calibrations a str, bytes, dict or set, not iterable, or with an item that is not a
    `Calibration` (any other iterable is taken as a list, in its order); calibrations non-empty
    without deembedding; a calibration point whose box, line_1, line_2 or self_check is not an
    `ErrorBox`, `LineParameters`, `SelfCheck`; a calibration whose kind no port uses; two
    points of one kind at the same frequency; a port's kind without a point at some frequency
    of freqs among the calibrations given; a feed-line or coupling cell of the record not a
    cell of mesh (RF Sec. 5).
    """
    if not isinstance(mesh, mom.Mesh):
        raise ValueError(f"mesh must be a pymom.mom.Mesh, got {mesh!r}")
    if (isinstance(z0, (bool, np.bool_)) or not isinstance(z0, (int, float, np.integer,
                                                                np.floating))
            or not np.isfinite(z0) or z0 <= 0):
        raise ValueError(f"z0 must be a finite real number > 0 (Ohm), got {z0!r}")
    freqs = np.array(freqs, dtype=float)
    z = np.array(z, dtype=complex)
    s = np.array(s, dtype=complex)
    x = np.array(x, dtype=complex)
    port_rows = _port_rows(ports)
    if freqs.ndim != 1 or freqs.shape[0] == 0:
        raise ValueError(f"freqs must hold at least one frequency, shape (F,), got shape "
                         f"{freqs.shape}")
    count_f, count_m, count_n = freqs.shape[0], port_rows.shape[0], len(mesh.rooftops)
    for name, arr, shape in (("freqs", freqs, (count_f,)), ("z", z, (count_f, count_m, count_m)),
                             ("s", s, (count_f, count_m, count_m)),
                             ("x", x, (count_f, count_n, count_m))):
        if arr.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    settings = list(settings)
    if len(settings) != count_f:
        raise ValueError(f"settings must hold one dict per frequency ({count_f}), got "
                         f"{len(settings)}")
    meta = {
        "format": FORMAT,
        "settings": _json_safe(settings),
        "pymom_version": _version(),
        "git_commit": _git_commit(),
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    if mesh.grid != _FILE_GRID:
        meta["grid"] = mesh.grid
    extra = {}
    calibrations = _calibration_list(calibrations)
    if deembedding is None:
        if calibrations:
            raise ValueError("calibrations given without deembedding: they are stored only "
                             "with the de-embedding they belong to")
    else:
        meta["deembedding"] = _record(deembedding, calibrations, mesh, freqs, z0, count_m)
        extra = {"z_d": np.array(deembedding.z_d, dtype=complex),
                 "s_d": np.array(deembedding.s_d, dtype=complex)}
    text = json.dumps(meta, sort_keys=True)
    meta = json.loads(text)
    rooftops = np.array([(p, m, 0 if a == "x" else 1) for p, m, a in mesh.rooftops],
                        dtype=np.int64).reshape(-1, 3)
    with open(path, "wb") as handle:
        np.savez(handle, cells=np.array(mesh.cells, dtype=float).reshape(-1, 5),
                 rooftops=rooftops, freqs=freqs, z=z, s=s, x=x, z0=np.array(float(z0)),
                 ports=port_rows, meta=np.array(text), **extra)
    return meta


def read_results(path):
    """Read a results file written by `write_results`; returns `Results`.

    Raises ValueError for the files RF Sec. 4 refuses: (1) a required array missing or an
    array not listed in RF Sec. 2; (2) a `meta` that is not a JSON object, a `format` other
    than `FORMAT`, a required `meta` key missing or a top-level `meta` key not listed in RF
    Sec. 3; (3) stored rooftops that differ from those `pymom.mom.Mesh` builds from the stored
    cells; (4) part of the optional group "de-embedding" only (`z_d` without `s_d` or the
    reverse, the arrays without the record, the record without the arrays), or a record
    `meta["deembedding"]` that is not a JSON object; (5) a `meta["grid"]` that is not a JSON
    integer 1 ... 2**53 (`pymom.mom._check_grid`; `8.0`, `true` and `"8"` are not integers),
    checked before the mesh is rebuilt. The mesh is rebuilt on `meta["grid"]`, or on
    `_FILE_GRID` (10^9 steps per metre) without the key (RF Sec. 3.3), whatever
    `pymom.mom.GRID` is.
    """
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    missing = [key for key in KEYS if key not in arrays]
    if missing:
        raise ValueError(f"{path}: not a {FORMAT} file (missing arrays {missing})")
    unknown = sorted(key for key in arrays if key not in KEYS + OPTIONAL_KEYS)
    if unknown:
        raise ValueError(f"{path}: not a {FORMAT} file as this reader knows it (unknown arrays "
                         f"{unknown}, RF Sec. 4 rule 1)")
    try:
        meta = json.loads(str(arrays["meta"]))
    except json.JSONDecodeError:
        meta = None
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: not a {FORMAT} file (meta is not a JSON object)")
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file (format {meta.get('format')!r})")
    missing = [key for key in META_KEYS if key not in meta]
    if missing:
        raise ValueError(f"{path}: not a {FORMAT} file (meta lacks the keys {missing}, RF "
                         "Sec. 4 rule 2)")
    unknown = sorted(key for key in meta if key not in META_KEYS + OPTIONAL_META_KEYS)
    if unknown:
        raise ValueError(f"{path}: not a {FORMAT} file as this reader knows it (unknown meta "
                         f"keys {unknown}, RF Sec. 4 rule 2)")
    if "grid" in meta:
        try:
            mom._check_grid(meta["grid"])
        except ValueError as error:
            raise ValueError(f"{path}: {error} (RF Sec. 4 rule 5)") from None
    mesh = mom.Mesh([tuple(float(v) for v in row) for row in arrays["cells"]],
                    grid=meta.get("grid", _FILE_GRID))
    stored = [(int(p), int(m), "x" if a == 0 else "y") for p, m, a in arrays["rooftops"]]
    if list(mesh.rooftops) != stored:
        raise ValueError(f"{path}: the stored rooftops differ from those of the stored cells")
    present = [key for key in OPTIONAL_KEYS if key in arrays]
    has_record = "deembedding" in meta
    if has_record and not isinstance(meta["deembedding"], dict):
        raise ValueError(f"{path}: the record meta['deembedding'] is not a JSON object (RF "
                         "Sec. 4 rule 4)")
    if present and len(present) != len(OPTIONAL_KEYS):
        raise ValueError(f"{path}: part of the de-embedding group only (arrays {present} "
                         f"without the others of {list(OPTIONAL_KEYS)}, RF Sec. 4 rule 4)")
    if present and not has_record:
        raise ValueError(f"{path}: the arrays {list(OPTIONAL_KEYS)} without the record "
                         "meta['deembedding'] (RF Sec. 4 rule 4)")
    if has_record and not present:
        raise ValueError(f"{path}: the record meta['deembedding'] without the arrays "
                         f"{list(OPTIONAL_KEYS)} (RF Sec. 4 rule 4)")
    return Results(mesh=mesh, freqs=arrays["freqs"], z=arrays["z"], s=arrays["s"],
                   z0=float(arrays["z0"]), x=arrays["x"], ports=arrays["ports"],
                   settings=meta["settings"], meta=meta,
                   z_d=arrays["z_d"] if present else None,
                   s_d=arrays["s_d"] if present else None,
                   deembedding=meta["deembedding"] if has_record else None)
