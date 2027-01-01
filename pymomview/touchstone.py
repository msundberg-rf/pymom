"""Touchstone version 1.0 export (WP-07d, Q249 (a), Q262 (a)): pymom's S (and on request its
normalised Z) over the frequencies of a run as one `.sNp` file. The format source is TS21
(refs/manifest.yaml); page numbers below are its printed pages. No physics here: S comes from
`pymom.ports.s_matrix` (D60, AD-156a), the rest is formatting. Export only (Q262): no register
entry.
"""

import datetime
import json
import os
import pathlib
import tempfile

import numpy as np

from pymom import ports as _ports
from pymomview import results as _results
from pymomview._ports import _port, _report

MAX_PORTS = 99
"""The largest port count written: the limit of the original Touchstone, so that old readers
work (TS21 p. 29; WP-07d Sec. 4). A format limit, not an accuracy setting."""

PAIRS_PER_LINE = 4
"""At most four data pairs per line in a version 1.0 file (TS21 p. 14 rule 1, p. 18). A format
rule, not an accuracy setting."""

KINDS = ("S", "Z")
"""The parameters written (Q265 (a)): S always, Z on request; no Y, G or H."""


def _number(value):
    """`repr` of a real number as a Python float: the shortest string that reads back to the
    same double (TS21 p. 4 rule 6, Q263 (a)). Serves `write_touchstone` and
    `pymomview.__main__._deembed_comments`."""
    return repr(float(value))


def _pair(value):
    """The real-imaginary pair of one complex entry, "re im" (RI, Q263 (a)). Serves
    `write_touchstone`."""
    value = complex(value)
    return f"{_number(value.real)} {_number(value.imag)}"


def _data_lines(freq, matrix):
    """The data lines of one frequency of an M x M matrix in the version 1.0 layout (TS21
    pp. 14-19): M = 1 "<f> <N11>"; M = 2 "<f> <N11> <N21> <N12> <N22>" on one line (p. 15);
    M >= 3 row-wise, each row on a new line, at most four pairs per line, the frequency before
    row 1 (pp. 17-19). Entries separated by one space. Serves `write_touchstone`."""
    count = matrix.shape[0]
    if count == 1:
        return [f"{_number(freq)} {_pair(matrix[0, 0])}"]
    if count == 2:
        order = (matrix[0, 0], matrix[1, 0], matrix[0, 1], matrix[1, 1])
        return [" ".join([_number(freq)] + [_pair(v) for v in order])]
    lines = []
    for row in range(count):
        for start in range(0, count, PAIRS_PER_LINE):
            pairs = [_pair(matrix[row, col])
                     for col in range(start, min(start + PAIRS_PER_LINE, count))]
            if row == 0 and start == 0:
                pairs.insert(0, _number(freq))
            lines.append(" ".join(pairs))
    return lines


def _umask():
    """The process umask (read by setting it and restoring it at once). Serves
    `write_touchstone`."""
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def _comment_text(name, text):
    """`text` checked to be one comment line of printable US-ASCII or tab (TS21 p. 4 rules 2
    and 3: no multi-line comments, US-ASCII only). Serves `write_touchstone`."""
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string, got {text!r}")
    for char in text:
        if not (char == "\t" or " " <= char <= "~"):
            raise ValueError(f"{name} must be one line of printable US-ASCII (TS21 p. 4), got "
                             f"{text!r}")
    return text


def _json_text(value):
    """`value` as compact JSON in US-ASCII, keys sorted. Serves `_header`."""
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(", ", ": "),
                      default=repr)


def _header(z0, port_rows, freqs, settings, meta, comments):
    """The comment lines before the option line (WP-07d Sec. 4 "comments"; spec/formats/
    touchstone.md Sec. 3): "pymom <version> <commit>", the date, the port positions ("port k:"
    with k from `_ports._port`, D113), z0, the settings of the run (D50) one per line, the
    reports of the settings key "reported" (RF Sec. 3.1; not a D50 setting, so neither among
    the setting lines nor in their "equal at every frequency" comparison) one per line,
    "report: <string>" if the lists are equal at every frequency, else "report at <f> Hz:
    <string>", each string through `_ports._report` (D113), then the caller's comments.
    Serves `write_touchstone`."""
    if meta is None:
        version, commit = _results._version(), _results._git_commit()
        date = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    else:
        version, commit, date = meta.get("pymom_version"), meta.get("git_commit"), \
            meta.get("date")
    lines = [f"pymom {version} {commit}", f"date {date}"]
    if port_rows is None:
        lines.append("port positions: not given")
    else:
        for p, (x, y, z_g, z_p) in enumerate(port_rows):
            lines.append(f"{_port(p)}: x = {_number(x)} m, y = {_number(y)} m, "
                         f"z_g = {_number(z_g)} m, z_p = {_number(z_p)} m")
    lines.append(f"z0 = {_number(z0)} Ohm")
    if settings is None:
        lines.append("settings: not given")
    else:
        reports = [list(s.get("reported", [])) for s in settings]
        settings = [{k: v for k, v in s.items() if k != "reported"} for s in settings]
        if all(_json_text(s) == _json_text(settings[0]) for s in settings):
            if not settings[0]:
                lines.append("settings: none differ from the defaults (D50)")
            for key in sorted(settings[0], key=str):
                lines.append(f"setting {key} = {_json_text(settings[0][key])}")
        else:
            for freq, entry in zip(freqs, settings):
                if not entry:
                    lines.append(f"setting at {_number(freq)} Hz: none differ from the defaults")
                for key in sorted(entry, key=str):
                    lines.append(f"setting at {_number(freq)} Hz: {key} = "
                                 f"{_json_text(entry[key])}")
        if all(_json_text(r) == _json_text(reports[0]) for r in reports):
            lines.extend(f"report: {_report(text)}" for text in reports[0])
        else:
            for freq, strings in zip(freqs, reports):
                lines.extend(f"report at {_number(freq)} Hz: {_report(text)}"
                             for text in strings)
    lines.extend(comments)
    return ["! " + _comment_text("a comment", line) for line in lines]


def write_touchstone(path, freqs, z, *, z0=50.0, kind="S", comments=(), ports=None,
                     settings=None, meta=None):
    """Write a Touchstone version 1.0 file (WP-07d Sec. 4) at `path` (exactly this path).

    path     : the file to write; the command line names it `<name>.s<M>p` (TS21 p. 4 rule 4)
    freqs    : F frequencies, Hz, finite, > 0, strictly increasing (TS21 p. 14 rule 4)
    z        : F x M x M, the port impedance matrices, Ohm, finite, 1 <= M <= 99
    z0       : the reference resistance, Ohm, a finite real number > 0: the reference of S
               and the normalisation of Z (TS21 p. 8)
    kind     : "S": S = `pymom.ports.s_matrix(z[f], z0)` (D60, AD-156a); "Z": Z / z0
               (normalised, TS21 p. 8 and p. 29)
    comments : extra comment lines, written after the header lines
    ports    : optional, M rows (x, y, z_g, z_p) in m or `FilamentPort`-like objects: the port
               positions of the header (the results file's `ports`)
    settings : optional, F dicts, the settings of each frequency (the results file's
               `settings`, D50); written one per line, once if equal at every frequency;
               the key "reported" (RF Sec. 3.1) as report lines instead (`_header`)
    meta     : optional, the results file's `meta`: its pymom version, commit and date are
               written; without it the installed version, the current commit and the time of
               writing
    Returns the path written.

    Layout (TS21): comment lines ("! ") only before the option line, which is the first
    non-comment line (p. 8), "# Hz S RI R <z0>" or "# Hz Z RI R <z0>" (pp. 6-7, Q263 (a));
    then the data of each frequency (`_data_lines`, pp. 14-19), each number as `repr` of a
    float (p. 4 rule 6). The file is written under a temporary name in the same folder and
    renamed at the end, so a failed write leaves no partial file; the file gets the mode of
    an ordinary `open` (0666 less the umask).

    Raises ValueError, before anything is written, for: freqs not finite, not > 0 or not
    strictly increasing; z not finite or not of shape (F, M, M) with F >= 1 and 1 <= M <= 99;
    z0 not a finite real number > 0; kind not "S" or "Z"; freqs or z not numeric; Z / z0 not
    finite (overflow, kind "Z"); comments one string instead of a sequence; a comment (or a header line) that is
    not one line of printable US-ASCII (TS21 p. 4 rules 2, 3); ports not M rows of four;
    settings not F dicts; S of D60 not defined (`s_matrix` refuses).
    """
    if (isinstance(z0, (bool, np.bool_))
            or not isinstance(z0, (int, float, np.integer, np.floating))
            or not np.isfinite(z0) or z0 <= 0):
        raise ValueError(f"z0 must be a finite real number > 0 (Ohm), got {z0!r}")
    z0 = float(z0)
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    try:
        freqs = np.array(freqs, dtype=float)
        z = np.array(z, dtype=complex)
    except (TypeError, ValueError) as error:
        raise ValueError(f"freqs and z must be numeric arrays ({error})") from None
    if freqs.ndim != 1 or freqs.shape[0] == 0:
        raise ValueError(f"freqs must hold at least one frequency, shape (F,), got shape "
                         f"{freqs.shape}")
    if not np.all(np.isfinite(freqs)) or np.any(freqs <= 0):
        raise ValueError("freqs must be finite and > 0 (Hz)")
    if np.any(np.diff(freqs) <= 0):
        raise ValueError("freqs must be strictly increasing (TS21 p. 14 rule 4)")
    count_f = freqs.shape[0]
    if z.ndim != 3 or z.shape[0] != count_f or z.shape[1] != z.shape[2]:
        raise ValueError(f"z must have shape (F, M, M) with F = {count_f}, got {z.shape}")
    count_m = z.shape[1]
    if not 1 <= count_m <= MAX_PORTS:
        raise ValueError(f"the port count must be 1 to {MAX_PORTS} (TS21 p. 29), got "
                         f"{count_m}")
    if not np.all(np.isfinite(z)):
        raise ValueError("z must be finite")
    if isinstance(comments, (str, bytes)):
        raise ValueError("comments must be a sequence of strings (one per line), not one "
                         "string")
    comments = [_comment_text("a comment", text) for text in comments]
    port_rows = None
    if ports is not None:
        port_rows = _results._port_rows(ports)
        if port_rows.shape[0] != count_m:
            raise ValueError(f"ports must give {count_m} rows, got {port_rows.shape[0]}")
    if settings is not None:
        settings = list(settings)
        if len(settings) != count_f or not all(isinstance(s, dict) for s in settings):
            raise ValueError(f"settings must hold one dict per frequency ({count_f})")
    lines = _header(z0, port_rows, freqs, settings, meta, comments)
    lines.append(f"# Hz {kind} RI R {_number(z0)}")
    for freq, matrix in zip(freqs, z):
        if kind == "S":
            data = _ports.s_matrix(matrix, z0)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                data = matrix / z0
        if not np.all(np.isfinite(data)):
            raise ValueError(f"the {kind} data at {_number(freq)} Hz is not finite (Z / z0 "
                             f"overflows for this z and z0)")
        lines.extend(_data_lines(freq, data))
    text = "\n".join(lines) + "\n"

    path = pathlib.Path(path)
    handle = tempfile.NamedTemporaryFile("w", encoding="ascii", newline="\n",
                                         dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False)
    try:
        with handle:
            handle.write(text)
        # The temporary file is created with mode 0600; give the result the mode an ordinary
        # open() would (0666 less the umask) before it takes the target's name.
        os.chmod(handle.name, 0o666 & ~_umask())
        os.replace(handle.name, path)
    except BaseException:
        pathlib.Path(handle.name).unlink(missing_ok=True)
        raise
    return path
