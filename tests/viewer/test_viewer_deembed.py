"""WP-07e-1v Sec. 6 and Sec. 10.3 (fix round 1): the de-embedded results file
(spec/formats/results-file.md, below RF), its viewer page and its Touchstone export
(spec/formats/touchstone.md). Presentation only: no register entry (Q290-Q293). The tests of
Sec. 10.3 check the values the viewer shows (figure data built by the private functions of
`pymomview.html`), the writer refusals of RF Sec. 5 and the port numbering of D113
(`pymomview._ports`).

A synthetic de-embedded run, built cheaply as in tests/rung6/test_deembed_procedure.py (no
MoM): two ports with feed lines "+x" (N = 2) and "-x" (N = 3), 2 cells across, a third port
without feed line; three frequencies; hand-made calibrations with random boxes and with
`LineParameters` and `SelfCheck` filled (one point with line 2 unavailable); the raw Z from the
embedding of item e (coded here, as `common_case` there); `deembed` gives the `Deembedding`.
"""

import dataclasses
import html
import json
import math
import pathlib
import re

import numpy as np
import pytest

pytest.importorskip("plotly", reason="the viewer extra (uv sync --extra viewer)")

from pymom import deembed as D  # noqa: E402
from pymom import mom, ports, tl  # noqa: E402
from pymom.deembed import (Calibration, CalibrationPoint, ErrorBox, FeedLine,  # noqa: E402
                           LineParameters, SelfCheck)
from pymom.ports import FilamentPort  # noqa: E402
from pymomview import read_results, write_results  # noqa: E402
from pymomview import html as H  # noqa: E402
from pymomview import results as R  # noqa: E402
from pymomview.__main__ import main  # noqa: E402
from pymomview._ports import _label, _port, _report, _s_label  # noqa: E402
from pymomview.html import _CURRENT_NOTE, write_html  # noqa: E402

MAX_HTML = 10 * 1024 * 1024
"""WP-V1 Sec. 6: the HTML file is below 10 MB."""
SEED = 20261209
Z0 = 50.0
Z_P = 0.5
STACK = tl.Stack([tl.Layer(1.0, 1.0, 1.0, 1.0), tl.Layer(1.0, 1.0, 1.0, 1.0)], [1.0], "pec",
                 "halfspace", z_bottom=0.0)
FREQS = (1e8, 2e8, 3e8)
F_MAX = 3e8
K_L = 0.5
PORT_1 = FilamentPort(1.0, 2.0, Z_P, 0.0)
PORT_2 = FilamentPort(3.0, 2.0, Z_P, 0.0)
PORT_3 = FilamentPort(1.875, 2.25, Z_P, 0.0)
PORTS = (PORT_1, PORT_2, PORT_3)
FEED_1 = FeedLine(PORT_1, "+x", 1.0, 2, 0.25, length_cells=2)
FEED_2 = FeedLine(PORT_2, "-x", 1.0, 2, 0.25, length_cells=3)
FEEDS = (FEED_1, FEED_2, None)
CIRCUIT = tuple((x, y0, x + 0.25, y1, Z_P) for x in (1.375, 1.625, 1.875, 2.125)
                for y0, y1 in ((1.5, 2.0), (2.0, 2.5)))
"""The circuit between the planes 1.375 and 2.375 (as test_deembed_procedure.py)."""
REPO = pathlib.Path(__file__).resolve().parents[2]


def normal(rng, shape):
    """Complex standard normal."""
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def random_box(rng, asymmetry=None):
    """A random reciprocal box with |a - d| >= 0.5."""
    while True:
        a, b, c = normal(rng, (3,))
        d = (1 + b * c) / a
        if abs(a - d) >= 0.5:
            return ErrorBox(complex(a), complex(b), complex(c), complex(d), asymmetry,
                            asymmetry)


def embed(z_d, boxes):
    """Z_M = (A Z_D + B)(C Z_D + D)^-1 (the embedding of item e, coded here)."""
    a = np.diag([b.a for b in boxes])
    b = np.diag([b.b for b in boxes])
    c = np.diag([b.c for b in boxes])
    d = np.diag([b.d for b in boxes])
    return (a @ z_d + b) @ np.linalg.inv(c @ z_d + d)


def line(rng, available=True):
    """Hand-made `LineParameters` (values made up; unavailable: all None)."""
    if not available:
        return LineParameters(False, None, None, None, None)
    gamma, z_c, eps = normal(rng, (3,))
    return LineParameters(True, complex(gamma), complex(z_c), complex(eps), bool(gamma.real < 0))


def point(rng, freq, box, n):
    """A hand-made `CalibrationPoint`; n = 1 has line 2 unavailable (self-check all None);
    n = 0 has a report and n = 2 a half-wave report that name port index 0 (D113)."""
    line_1 = line(rng)
    line_2 = line(rng, available=(n != 1))
    if n == 1:
        check = SelfCheck(None, None, None, None)
    else:
        check = SelfCheck(float(rng.random()), float(rng.random()),
                          complex(normal(rng, ())) * 1e-3, float(rng.random()))
    return CalibrationPoint(freq, box, None, line_1, line_2, None, None, check,
                            ("port 0: half-wave note 2",) if n == 2 else (),
                            ("port 0: note 0",) if n == 0 else (f"standard: note {n}",),
                            None)


def calibration(rng, kind, boxes, *, scale=False, freqs=FREQS):
    """A hand-made `Calibration` of a kind with one point per frequency."""
    length = kind.length_cells * kind.cell_length
    points = tuple(point(rng, f, box, n) for n, (f, box) in enumerate(zip(freqs, boxes)))
    if scale:
        scale_box = random_box(rng, 0.01)
        return Calibration(kind, STACK, length, 1.0, F_MAX, length, 2 * length, points, 4e7,
                           scale_box, scale_box.d - 1, ("port 0: scale check note",), 2,
                           {"k_l": K_L})
    return Calibration(kind, STACK, length, 1.0, F_MAX, length, 2 * length, points, None, None,
                       None, (), 2, {"k_l": K_L})


def case():
    """The synthetic de-embedded run: (write_results arguments, Deembedding, calibrations)."""
    rng = np.random.default_rng(SEED)
    kinds = (D.feed_kind(FEED_1, STACK, F_MAX, k_l=K_L), D.feed_kind(FEED_2, STACK, F_MAX,
                                                                      k_l=K_L))
    boxes = {kind: [random_box(rng, 1e-3 * (n + 1)) for n in range(len(FREQS))]
             for kind in kinds}
    identity = ErrorBox(1 + 0j, 0j, 0j, 1 + 0j, None, None)
    z_m = []
    for i in range(len(FREQS)):
        g = normal(rng, (3, 3))
        z_m.append(embed(g + g.T, [boxes[kinds[0]][i], boxes[kinds[1]][i], identity]))
    z_m = np.array(z_m)
    cals = [calibration(rng, kinds[0], boxes[kinds[0]], scale=True),
            calibration(rng, kinds[1], boxes[kinds[1]])]
    cells = (D.feed_line_cells(FEED_1, 2).cells + CIRCUIT + D.feed_line_cells(FEED_2, 3).cells)
    mesh = mom.Mesh(cells)
    result = D.deembed(z_m, FREQS, mesh, list(PORTS), list(FEEDS), cals, STACK, z0=Z0,
                       f_max=F_MAX, k_l=K_L)
    args = {"mesh": mesh, "freqs": list(FREQS), "z": z_m,
            "s": [ports.s_matrix(zf, Z0) for zf in z_m], "z0": Z0,
            "x": np.zeros((len(FREQS), len(mesh.rooftops), 3), dtype=complex),
            "ports": list(PORTS), "settings": [{}] * len(FREQS)}
    return args, result, cals


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    folder = tmp_path_factory.mktemp("deembed")
    args, result, cals = case()
    path = folder / "run.npz"
    meta = write_results(path, **args, deembedding=result, calibrations=cals)
    plain = folder / "plain.npz"
    write_results(plain, **args)
    return path, plain, args, result, cals, meta


def cx(value):
    """The stored form of a complex number (RF Sec. 3): [re, im], None as None."""
    return None if value is None else [complex(value).real, complex(value).imag]


def check_box(stored, box):
    assert stored == {"a": cx(box.a), "b": cx(box.b), "c": cx(box.c), "d": cx(box.d),
                      "asymmetry_z": box.asymmetry_z, "asymmetry_i": box.asymmetry_i}


def check_line(stored, source):
    assert stored == {"available": source.available, "gamma": cx(source.gamma),
                      "z_c": cx(source.z_c), "eps_eff": cx(source.eps_eff),
                      "gain": source.gain}


def test_results_deembed_round_trip(written):
    """z_d, s_d exactly; every record field equal to its source; the feed-line cells map back
    through mesh.cells; a file without de-embedding reads with z_d, s_d, deembedding None."""
    path, plain, args, result, cals, meta = written
    got = read_results(path)
    assert np.array_equal(got.z_d, result.z_d) and got.z_d.dtype == complex
    assert np.array_equal(got.s_d, result.s_d) and got.s_d.dtype == complex
    assert got.meta == meta
    assert got.deembedding == got.meta["deembedding"]
    rec = got.deembedding
    assert rec["z0"] == result.z0
    assert rec["condition"] == result.condition.tolist()
    assert rec["asymmetry"] == result.asymmetry.tolist()
    kinds = [result.kinds[0], result.kinds[1]]
    assert len(rec["kinds"]) == 2
    for stored, kind in zip(rec["kinds"], kinds):
        assert stored == {"width": kind.width, "cell_length": kind.cell_length,
                          "z_p": kind.z_p, "z_g": kind.z_g, "cells_across": kind.cells_across,
                          "length_cells": kind.length_cells, "s": kind.s, "r_0": kind.r_0}
    assert rec["ports"][2] is None
    for p in (0, 1):
        stored, plane = rec["ports"][p], result.planes[p]
        assert stored["kind"] == p
        assert stored["axis"] == plane.axis
        assert stored["plane"] == plane.plane and stored["end"] == plane.end
        assert [got.mesh.cells[k] for k in stored["cells"]] == list(plane.cells)
        assert stored["coupling"] == list(result.coupling[p])
        assert stored["d_c"] == result.d_c[p]
    assert rec["reported"] == list(result.reported)
    assert rec["settings"] == R._json_safe(result.settings)
    assert len(rec["calibrations"]) == len(cals)
    for stored, cal in zip(rec["calibrations"], cals):
        assert stored["kind"] == kinds.index(cal.kind)
        for name in ("length", "n_g", "f_max", "ell_1", "ell_2", "f_s", "feed_cells"):
            assert stored[name] == getattr(cal, name), name
        if cal.scale_box is None:
            assert stored["scale_box"] is None
        else:
            check_box(stored["scale_box"], cal.scale_box)
        assert stored["scale_error"] == cx(cal.scale_error)
        assert stored["scale_reported"] == list(cal.scale_reported)
        assert stored["settings"] == R._json_safe(cal.settings)
        assert len(stored["points"]) == len(cal.points)
        for pt_stored, pt in zip(stored["points"], cal.points):
            assert set(pt_stored) == {"freq", "box", "line_1", "line_2", "self_check",
                                      "half_wave", "reported"}
            assert pt_stored["freq"] == pt.freq
            check_box(pt_stored["box"], pt.box)
            check_line(pt_stored["line_1"], pt.line_1)
            check_line(pt_stored["line_2"], pt.line_2)
            sc = pt.self_check
            assert pt_stored["self_check"] == {"delta_gamma": sc.delta_gamma,
                                               "delta_z": sc.delta_z,
                                               "beta_ell_1": sc.beta_ell_1,
                                               "shift": cx(sc.shift)}
            assert pt_stored["half_wave"] == list(pt.half_wave)
            assert pt_stored["reported"] == list(pt.reported)
    unavailable = rec["calibrations"][0]["points"][1]["line_2"]
    assert unavailable == {"available": False, "gamma": None, "z_c": None, "eps_eff": None,
                           "gain": None}
    other = read_results(plain)
    assert other.z_d is None and other.s_d is None and other.deembedding is None
    assert "deembedding" not in other.meta


def refusal_cases(args, result, cals):
    """(keyword changes of write_results, match) for each refusal of WP-07e-1v Sec. 4.1."""
    rng = np.random.default_rng(1)
    other_feed = FeedLine(PORT_1, "+x", 0.5, 1, 0.25, length_cells=2)
    other_kind = D.feed_kind(other_feed, STACK, F_MAX, k_l=K_L)
    foreign = calibration(rng, other_kind, [random_box(rng) for _ in FREQS])
    short = dataclasses.replace(cals[1], points=cals[1].points[:2])
    plane_0 = result.planes[0]
    moved = dataclasses.replace(plane_0, cells=plane_0.cells[:-1] + ((9.0, 9.0, 9.25, 9.5,
                                                                      Z_P),))
    return [
        ({"deembedding": "not one"}, "^deembedding must be a pymom.deembed.Deembedding"),
        ({"deembedding": dataclasses.replace(result, freqs=result.freqs * 1.5)},
         "^deembedding.freqs differ"),
        ({"deembedding": dataclasses.replace(result, z_d=result.z_d[:, :2, :2])},
         r"^deembedding.z_d must have shape"),
        ({"deembedding": dataclasses.replace(result, s_d=result.s_d[:2])},
         r"^deembedding.s_d must have shape"),
        ({"deembedding": dataclasses.replace(result, z0=75.0)}, r"^deembedding.z0"),
        ({"deembedding": None}, "^calibrations given without deembedding"),
        ({"calibrations": [cals[0], "x"]}, r"^calibrations\[1\] must be"),
        ({"calibrations": cals + [foreign]}, "is used by no port"),
        ({"calibrations": [cals[0], short]}, "has no calibration point at"),
        ({"deembedding": dataclasses.replace(result, planes=(moved,) + result.planes[1:])},
         "^port 0: the feed-line cell .* is not a cell of the mesh"),
        ({"deembedding": dataclasses.replace(result, coupling=((), (999,), None))},
         "^port 1: the coupling cell 999 is not a cell of the mesh"),
    ]


def test_results_deembed_refusals(tmp_path):
    """Each refusal of Sec. 4.1, one call each; the target does not exist afterwards."""
    args, result, cals = case()
    path = tmp_path / "r.npz"
    cases = refusal_cases(args, result, cals)
    for change, pattern in cases:
        keywords = dict(args, deembedding=result, calibrations=cals)
        keywords.update(change)
        with pytest.raises(ValueError, match=pattern):
            write_results(path, **keywords)
        assert not path.exists()
    assert len(cases) == 11


def test_read_results_deembed_refusals(written, tmp_path):
    """Files edited with np.savez from a good one (RF Sec. 4 rules 1, 2, 4)."""
    path = written[0]
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays["meta"]))
    without_record = json.dumps({k: v for k, v in meta.items() if k != "deembedding"})
    without_date = json.dumps({k: v for k, v in meta.items() if k != "date"})
    extra_key = json.dumps(dict(meta, foo=1))
    no_arrays = {k: v for k, v in arrays.items() if k not in ("z_d", "s_d")}
    cases = [
        ({k: v for k, v in arrays.items() if k != "s_d"}, r"part of the de-embedding group"),
        (dict(arrays, meta=np.array(without_record)), r"arrays \['z_d', 's_d'\] without the "
                                                      "record"),
        (no_arrays, r"the record meta\['deembedding'\] without the arrays"),
        (dict(arrays, foo=np.zeros(2)), r"unknown arrays \['foo'\]"),
        (dict(arrays, meta=np.array(extra_key)), r"unknown meta keys \['foo'\]"),
        (dict(arrays, meta=np.array(without_date)), r"meta lacks the keys \['date'\]"),
    ]
    for n, (content, pattern) in enumerate(cases):
        broken = tmp_path / f"broken{n}.npz"
        np.savez(broken, **content)
        with pytest.raises(ValueError, match=pattern):
            read_results(broken)


def table_keys(text, heading):
    """The first column of the table rows below the section heading `heading` (up to the next
    heading), backticks stripped, header and separator rows skipped."""
    lines = text.splitlines()
    start = next(k for k, line in enumerate(lines) if line.startswith(heading))
    keys, rows = [], 0
    for line in lines[start + 1:]:
        if line.startswith("#"):
            break
        if not line.startswith("|"):
            if rows:
                break
            continue
        rows += 1
        first = line.split("|")[1].strip()
        if rows == 1 or set(first) <= set("-: "):
            continue
        keys.append(first.strip("`"))
    return keys


def optional_meta_names(text):
    """The names in backticks of the headings `### 3.n Optional key `<name>`` of RF Sec. 3, in
    document order."""
    names = []
    for line in text.splitlines():
        match = re.match(r"### 3\.\d+ Optional key `([^`]+)`", line)
        if match:
            names.append(match.group(1))
    return tuple(names)


def test_results_format_document(written):
    """KEYS, OPTIONAL_KEYS, META_KEYS equal the key columns of RF Sec. 2.1, 2.2, 3.1; the keys
    of a written record equal the key column of RF Sec. 3.2; OPTIONAL_META_KEYS equal the
    optional keys named by the headings of RF Sec. 3.2 and 3.3."""
    text = (REPO / "spec" / "formats" / "results-file.md").read_text(encoding="utf-8")
    assert tuple(table_keys(text, "### 2.1")) == R.KEYS
    assert tuple(table_keys(text, "### 2.2")) == R.OPTIONAL_KEYS
    assert tuple(table_keys(text, "### 3.1")) == R.META_KEYS
    record_keys = table_keys(text, "### 3.2")
    assert sorted(written[5]["deembedding"]) == sorted(record_keys)
    assert optional_meta_names(text) == R.OPTIONAL_META_KEYS


def test_html_deembed(written, tmp_path):
    """The de-embedded page has the raw traces, the fourth page, the planes, the feed lines and
    the note of the current page; a page without de-embedding has neither."""
    path, plain = written[0], written[1]
    target = tmp_path / "run.html"
    write_html(read_results(path), target)
    text = target.read_text(encoding="utf-8")
    for needle in ("raw S11", "De-embedding", "plane P1", "feed line P1", _CURRENT_NOTE):
        assert needle in text, needle
    assert '<script src="http' not in text
    assert target.stat().st_size < MAX_HTML
    target_plain = tmp_path / "plain.html"
    write_html(read_results(plain), target_plain)
    text = target_plain.read_text(encoding="utf-8")
    assert "raw S11" not in text and "De-embedding" not in text


def test_touchstone_deembed(written, tmp_path, capsys):
    """The command line on the synthetic file: S_D, Z_D / z0, --raw, comment lines, parser
    errors (exit status 2, nothing written)."""
    import shutil

    import skrf

    _, plain_source, args, result, _, _ = written
    source = tmp_path / "run.npz"
    shutil.copyfile(written[0], source)
    assert main([str(source), "--touchstone", "--z"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.npz", "run.s3p", "run_z.s3p"]
    expected = np.array([ports.s_matrix(zf, Z0) for zf in result.z_d])
    network = skrf.Network(str(tmp_path / "run.s3p"))
    assert np.array_equal(network.f, np.array(FREQS))
    error = float(np.max(np.abs(network.s - expected)) / np.max(np.abs(expected)))
    assert error <= 1e-15, error
    network_z = skrf.Network(str(tmp_path / "run_z.s3p"))
    error_z = float(np.max(np.abs(network_z.s - expected)) / np.max(np.abs(expected)))
    assert error_z <= 1e-12, error_z
    text = (tmp_path / "run.s3p").read_text("ascii")
    assert "reference plane" in text and "not de-embedded" not in text
    assert "! de-embedded to the reference planes (SOC, port-excitation.md Sec. 4.6)\n" in text
    assert "! port 1: reference plane x = 1.375 m, feed line +x, L = 2 cells = 0.5 m\n" in text
    assert "! port 2: reference plane x = 2.375 m, feed line -x, L = 3 cells = 0.75 m\n" in text
    assert "! port 3: no feed line (port at the filament)\n" in text
    assert "! port 1: x = 1.0 m, y = 2.0 m, z_g = 0.0 m, z_p = 0.5 m\n" in text

    assert main([str(source), "--touchstone", "--raw"]) == 0
    raw = skrf.Network(str(tmp_path / "run_raw.s3p"))
    expected_raw = np.array(args["s"])
    error_raw = float(np.max(np.abs(raw.s - expected_raw)) / np.max(np.abs(expected_raw)))
    assert error_raw <= 1e-15, error_raw
    raw_text = (tmp_path / "run_raw.s3p").read_text("ascii")
    assert "! not de-embedded: ports at the feed-line ends\n" in raw_text
    assert "reference plane" not in raw_text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.npz", "run.s3p", "run_raw.s3p",
                                                          "run_z.s3p"]

    # Sec. 10.3 item 5 (conf. 5): --raw --z adds <name>_raw_z.s3p, the raw Z / z0.
    capsys.readouterr()
    assert main([str(source), "--touchstone", "--raw", "--z"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.npz", "run.s3p", "run_raw.s3p",
                                                          "run_raw_z.s3p", "run_z.s3p"]
    assert f"wrote {tmp_path / 'run_raw_z.s3p'}" in capsys.readouterr().out
    raw_z = skrf.Network(str(tmp_path / "run_raw_z.s3p"))
    assert np.array_equal(raw_z.f, np.array(FREQS))
    expected_raw_z = np.array([ports.s_matrix(zf, Z0) for zf in args["z"]])
    error_raw_z = float(np.max(np.abs(raw_z.s - expected_raw_z)) / np.max(np.abs(expected_raw_z)))
    assert error_raw_z <= 1e-12, error_raw_z
    raw_z_lines = (tmp_path / "run_raw_z.s3p").read_text("ascii").splitlines()
    assert next(line for line in raw_z_lines if not line.startswith("!")) == "# Hz Z RI R 50.0"
    assert "! not de-embedded: ports at the feed-line ends" in raw_z_lines
    capsys.readouterr()

    folder = tmp_path / "plain"
    folder.mkdir()
    plain = folder / "plain.npz"
    shutil.copyfile(plain_source, plain)
    for argv in ([str(plain), "--touchstone", "--raw"], [str(source), "--raw"],
                 [str(plain), "--raw"]):
        before = sorted(p.name for p in tmp_path.rglob("*"))
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 2
        assert sorted(p.name for p in tmp_path.rglob("*")) == before
    assert "holds no de-embedding; omit --raw" in capsys.readouterr().err


# ======================================================== Sec. 10.3: fix round 1


def results_of(tmp_path, name, deembedding, calibrations):
    """Write the synthetic run with `deembedding` and `calibrations`; read it back."""
    args = case()[0]
    path = tmp_path / name
    write_results(path, **args, deembedding=deembedding, calibrations=calibrations)
    return read_results(path)


def traces(fig, name):
    """The traces of `fig` named `name`, in order."""
    return [t for t in fig.data if t.name == name]


def db_of(values):
    """20 log10 |v| per value (None for 0), as the S page shows it."""
    return [20.0 * math.log10(abs(v)) if abs(v) > 0.0 else None for v in values]


def assert_close(actual, expected, rel=1e-13):
    """Element-wise |a - e| <= rel |e| (None where expected is None)."""
    actual, expected = list(actual), list(expected)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        if e is None:
            assert a is None
        else:
            assert abs(a - e) <= rel * abs(e), (a, e)


def test_html_s_page_values(written):
    """Item 1 (conf. 1): "S21" carries dB and phase of s_d[:, 1, 0], "raw S21" those of
    s[:, 1, 0] and is legend-only; the Smith chart's S11 is from s_d[:, 0, 0], "raw S11" from
    s[:, 0, 0]; raw Smith traces legend-only, S_D Smith traces visible."""
    results = read_results(written[0])
    fig = H._s_figure(results)
    for name, source, visible in (("S21", results.s_d, True),
                                  ("raw S21", results.s, "legendonly")):
        db, phase = traces(fig, name)
        values = source[:, 1, 0]
        assert db.yaxis == "y" and phase.yaxis == "y2"
        assert_close(db.y, db_of(values))
        assert_close(phase.y, np.degrees(np.angle(values)))
        assert db.visible == visible and phase.visible == visible
    assert np.array_equal(traces(fig, "S21")[0].x, results.freqs / 1e9)

    smith = H._smith_figure(results)
    for name, source in (("S11", results.s_d), ("raw S11", results.s)):
        (trace,) = traces(smith, name)
        zn = [(1.0 + g) / (1.0 - g) for g in source[:, 0, 0]]
        assert_close(trace.real, [v.real for v in zn])
        assert_close(trace.imag, [v.imag for v in zn])
    for k in range(3):
        name = f"S{k + 1}{k + 1}"
        assert traces(smith, name)[0].visible is True
        assert traces(smith, "raw " + name)[0].visible == "legendonly"


def test_html_mesh_page_and_header(written, tmp_path):
    """Item 2 (conf. 2): the "plane P1" segment, the exact header line, the coupling-count
    lines, "without feed line" for the third port, a record `reported` string translated."""
    _, _, _, result, cals, _ = written
    reported = "port 0: feed line not continued beyond the reference plane"
    results = results_of(tmp_path, "rep.npz", dataclasses.replace(result, reported=(reported,)),
                         cals)
    entry = results.deembedding["ports"][0]
    line = [results.mesh.cells[k] for k in entry["cells"]]
    (plane,) = [t for t in H._deembed_traces(results, Z_P) if t.name == "plane P1"]
    assert list(plane.x) == [entry["plane"] * 1e3] * 2 == [result.planes[0].plane * 1e3] * 2
    assert list(plane.y) == [min(c[1] for c in line) * 1e3, max(c[3] for c in line) * 1e3]
    assert H._deembed_header(results) == (
        "de-embedded to the reference planes (SOC, port-excitation.md Sec. 4.6): P1 feed line "
        "+x, L = 2 cells = 500 mm, plane x = 1375 mm; P2 feed line -x, L = 3 cells = 750 mm, "
        "plane x = 2375 mm; P3 without feed line")
    assert H._deembed_reports(results) == [
        "port 1: feed line not continued beyond the reference plane",
        "P1: 0 cells within d_c (D109)", "P2: 0 cells within d_c (D109)"]
    target = tmp_path / "rep.html"
    write_html(results, target)
    text = target.read_text(encoding="utf-8")
    assert html.escape(H._deembed_header(results)) in text
    assert "port 1: feed line not continued beyond the reference plane" in text
    assert reported not in text


def test_results_shared_kind(written, tmp_path):
    """Item 3 (conf. 3): two ports of one kind: one kind stored, both ports index it, one
    calibration stored."""
    _, _, _, result, cals, _ = written
    kind = result.kinds[0]
    shared = dataclasses.replace(result, kinds=(kind, kind, None))
    record = results_of(tmp_path, "shared.npz", shared, [cals[0]]).deembedding
    assert len(record["kinds"]) == 1
    assert record["ports"][0]["kind"] == record["ports"][1]["kind"] == 0
    assert record["kinds"][0]["length_cells"] == kind.length_cells
    assert len(record["calibrations"]) == 1 and record["calibrations"][0]["kind"] == 0


def test_results_coupling_stored_and_shown(written, tmp_path):
    """Item 4 (conf. 4): coupling given unsorted is stored sorted; the "coupled to P1" trace
    outlines exactly those cells."""
    _, _, _, result, cals, _ = written
    coupled = dataclasses.replace(result, coupling=((5, 3), (), None))
    results = results_of(tmp_path, "coupled.npz", coupled, cals)
    assert results.deembedding["ports"][0]["coupling"] == [3, 5]
    assert results.deembedding["ports"][1]["coupling"] == []
    name = f"coupled to P1 (d_c = {result.d_c[0] * 1e3:g} mm)"
    (trace,) = [t for t in H._deembed_traces(results, Z_P) if t.name == name]
    xs, ys = H._outlines([results.mesh.cells[3], results.mesh.cells[5]])
    assert list(trace.x) == xs and list(trace.y) == ys
    assert not [t for t in H._deembed_traces(results, Z_P) if t.name.startswith("coupled to P2")]
    assert "P1: 2 cells within d_c (D109)" in H._deembed_reports(results)


def table_rows(text):
    """Per HTML table of `text`: its rows (header row first) as lists of unescaped cells."""
    tables = []
    for table in re.findall(r'<table class="values">(.*?)</table>', text):
        rows = re.findall(r"<tr>(.*?)</tr>", table)
        tables.append([[html.unescape(c) for c in re.findall(r"<t[hd]>(.*?)</t[hd]>", row)]
                       for row in rows])
    return tables


def shown(text):
    """A report as the page shows it, written out here (D113): "port 0: " becomes
    "port 1: "."""
    return "port 1: " + text[len("port 0: "):] if text.startswith("port 0: ") else text


def test_html_deembed_page_values(written):
    """Item 6 (conf. 6): the line figure carries Re eps_eff and Re Z_c of line 1 and 2 at the
    run's frequencies, None at the unavailable point; the rows of the per-frequency tables
    equal their source values."""
    _, _, _, result, cals, _ = written
    results = read_results(written[0])
    for i, cal in enumerate(cals):
        fig = H._line_figure(results, i, H._points_at(results, i))
        for key, label in (("eps_eff", "Re eps_eff"), ("z_c", "Re Z_c (Ohm)")):
            for part in ("line_1", "line_2"):
                (trace,) = traces(fig, f"{label}, {part.replace('_', ' ')}")
                assert np.array_equal(trace.x, np.array(FREQS) / 1e9)
                expected = []
                for pt in cal.points:
                    value = getattr(getattr(pt, part), key)
                    expected.append(None if value is None else value.real)
                assert list(trace.y) == expected
        assert traces(fig, "Re eps_eff, line 2")[0].y[1] is None
    page = H._deembed_page(results, lambda fig, div_id: "")
    point_tables = [t for t in table_rows(page) if "gain line 1" in t[0]]
    assert len(point_tables) == len(cals)
    for table, cal in zip(point_tables, cals):
        assert table[0] == ["f (GHz)", "βℓ_1", "|s| (mm)", "gain line 1",
                            "gain line 2", "half_wave (D108)", "reported"]
        for row, pt in zip(table[1:], cal.points):
            check = pt.self_check

            def gain(line):
                return "none" if line.gain is None else str(line.gain)

            assert row == [
                f"{pt.freq / 1e9:.6g}",
                "none" if check.beta_ell_1 is None else f"{check.beta_ell_1:.6g}",
                "none" if check.shift is None else f"{abs(check.shift) * 1e3:.4g}",
                gain(pt.line_1), gain(pt.line_2),
                "; ".join(shown(r) for r in pt.half_wave) or "none",
                "; ".join(shown(r) for r in pt.reported) or "none"]
        assert len(table) == 1 + len(FREQS)
    # Review finding 1: the port-0 reports appear 1-based (D113).
    kind_1 = point_tables[0]
    assert kind_1[1][6] == "port 1: note 0"
    assert kind_1[3][5] == "port 1: half-wave note 2"
    scale_rows = [t for t in table_rows(page) if t[-1][0] == "scale check reported"]
    assert scale_rows[0][-1][1] == "port 1: scale check note"
    assert "port 0:" not in html.unescape(page)


def write_refused(tmp_path, pattern, **change):
    """write_results of the synthetic run with `change` raises ValueError matching `pattern`
    and leaves no file."""
    args, result, cals = case()
    keywords = dict(args, deembedding=result, calibrations=cals)
    keywords.update(change)
    path = tmp_path / "refused.npz"
    with pytest.raises(ValueError, match=pattern):
        write_results(path, **keywords)
    assert not path.exists()


@pytest.mark.parametrize("field", ["planes", "kinds", "coupling", "d_c", "z_d", "s_d"])
def test_results_refuses_port_count(tmp_path, field):
    """Item 7, 10.1 item 1 (cr 1): a de-embedding of 2 ports on the 3-port run, one field at a
    time."""
    _, result, _ = case()
    value = getattr(result, field)
    short = value[:, :2, :2] if field in ("z_d", "s_d") else value[:2]
    pattern = (rf"^deembedding\.{field} must have shape \(3, 3, 3\)"
               if field in ("z_d", "s_d")
               else rf"^deembedding\.{field} must hold one entry per port of the run \(M = 3\)")
    write_refused(tmp_path, pattern, deembedding=dataclasses.replace(result, **{field: short}))


def test_results_refuses_mixed_port(tmp_path):
    """Item 7, 10.1 item 2 (cr 2): a port with a plane but no d_c."""
    _, result, _ = case()
    write_refused(tmp_path, r"^port 0: deembedding\.planes\[0\], \.kinds\[0\], \.coupling\[0\] "
                  r"and \.d_c\[0\] must be all set or all None",
                  deembedding=dataclasses.replace(result, d_c=(None,) + result.d_c[1:]))


@pytest.mark.parametrize("value", ["", b"", {}, set(), 5], ids=["str", "bytes", "dict", "set",
                                                               "not iterable"])
def test_results_refuses_calibrations_type(tmp_path, value):
    """Item 7, 10.1 item 3 (cr 4): str, bytes, dict, set and a value that is not iterable are
    refused, with or without de-embedding, even when empty; any other iterable is taken as a
    list (an empty one accepted without de-embedding)."""
    write_refused(tmp_path, r"^calibrations must be a sequence of Calibration",
                  calibrations=value)
    write_refused(tmp_path, r"^calibrations must be a sequence of Calibration",
                  calibrations=value, deembedding=None)


def test_results_calibrations_iterables(tmp_path):
    """Item 7, 10.1 item 3: an empty iterator without de-embedding is accepted; a generator
    of the calibrations with de-embedding is stored in its order; a non-empty one without
    de-embedding is refused."""
    args, result, cals = case()
    write_results(tmp_path / "a.npz", **args, calibrations=iter(()))
    assert read_results(tmp_path / "a.npz").deembedding is None
    meta = write_results(tmp_path / "b.npz", **args, deembedding=result,
                         calibrations=(c for c in cals))
    assert [c["kind"] for c in meta["deembedding"]["calibrations"]] == [0, 1]
    write_refused(tmp_path, r"^calibrations given without deembedding", deembedding=None,
                  calibrations=(c for c in cals))
    write_refused(tmp_path, r"^calibrations given without deembedding", deembedding=None,
                  calibrations=[cals[0]])


def test_results_refuses_duplicate_points(tmp_path):
    """Item 7, 10.1 item 4: two points of one kind at the same frequency."""
    _, _, cals = case()
    doubled = dataclasses.replace(cals[1], points=cals[1].points + (cals[1].points[0],))
    write_refused(tmp_path, r"^the kind .* has two calibration points at 100000000\.0 Hz",
                  calibrations=[cals[0], doubled])
    write_refused(tmp_path, r"^the kind .* has two calibration points at",
                  calibrations=cals + [cals[0]])


@pytest.mark.parametrize("field, cls", [("box", "ErrorBox"), ("line_1", "LineParameters"),
                                        ("line_2", "LineParameters"),
                                        ("self_check", "SelfCheck")])
def test_results_refuses_point_classes(tmp_path, field, cls):
    """Item 7, 10.1 item 5: a calibration point whose box, line_1, line_2 or self_check is not
    of its class."""
    _, _, cals = case()
    points = list(cals[1].points)
    points[2] = dataclasses.replace(points[2], **{field: "x"})
    bad = dataclasses.replace(cals[1], points=tuple(points))
    write_refused(tmp_path, rf"^calibrations\[1\]\.points\[2\]\.{field} must be a "
                  rf"pymom\.deembed\.{cls}", calibrations=[cals[0], bad])


@pytest.mark.parametrize("record", [None, [], "x", 1])
def test_read_results_refuses_record_not_object(written, tmp_path, record):
    """Item 7, 10.1 item 6 (cr 3): a `deembedding` that is not a JSON object."""
    with np.load(written[0]) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays["meta"]))
    meta["deembedding"] = record
    broken = tmp_path / "broken.npz"
    np.savez(broken, **dict(arrays, meta=np.array(json.dumps(meta))))
    with pytest.raises(ValueError, match=r"the record meta\['deembedding'\] is not a JSON "
                       "object"):
        read_results(broken)


def test_port_translation():
    """Item 8 (D113): the private functions of pymomview._ports. WP-V1-07d-fix 4.2 item 3a:
    `_report` rewrites every "port <p>: " (after a word boundary), not only a leading one."""
    assert _report("port 0: x") == "port 1: x"
    assert _report("port 12: x") == "port 13: x"
    assert _report("standard: port 0: x") == "standard: port 1: x"
    assert _report("port 0: a; check line 1: port 1: b") == "port 1: a; check line 1: port 2: b"
    for text in ("report 3: x", "port 3 x", "port 0 x", ""):
        assert _report(text) == text
    assert _label(0) == "P1"
    assert _port(9) == "port 10"
    assert _s_label(1, 0, 2) == "S21"
    assert _s_label(9, 10, 12) == "S10,11"
    assert _s_label(8, 8, 9) == "S99"
    assert _s_label(0, 9, 10) == "S1,10"


def test_viewer_deembed_across(tmp_path):
    """WP-09b-2 (RF Sec. 3.2, *kind* object): the key `across` of a kind with offsets, written and
    read back; a kind without offsets has no such key."""
    args, result, cals = case()
    offsets = (-0.5, 0.0, 0.5)
    kind = dataclasses.replace(result.kinds[0], across=offsets)
    result = dataclasses.replace(result, kinds=(kind,) + result.kinds[1:])
    cals = [dataclasses.replace(cals[0], kind=kind), cals[1]]
    path = tmp_path / "across.npz"
    write_results(path, **args, deembedding=result, calibrations=cals)
    first, second = read_results(path).deembedding["kinds"]
    assert first["across"] == list(offsets)
    assert "across" not in second
    del first["across"]
    assert set(first) == set(second)
