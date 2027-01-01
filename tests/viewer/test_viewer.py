"""WP-V1 Sec. 6: the results file and the HTML viewer (presentation; `make check` only, no
mutants, no register entry). Synthetic data (WP-V1 Sec. 10 item 5, spec issue WP-V1-1): a
small hand-made mesh on two levels, Z and X made up, no pymom solve; S by `ports.s_matrix`.
Also the refusals and the failed-solve marking of Sec. 10 item 4.
"""

import dataclasses
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("plotly", reason="the viewer extra (uv sync --extra viewer)")

from pymom import mom, ports  # noqa: E402
from pymomview import read_results, write_results  # noqa: E402
from pymomview.html import (_cell_magnitudes, _s_figure, _settings_reports,  # noqa: E402
                            _smith_figure, write_html)

Z0 = 50.0
FREQS = (0.5e9, 1.5e9, 2.5e9)
MAX_HTML = 10 * 1024 * 1024
"""WP-V1 Sec. 6: the HTML file is below 10 MB."""
MM = 1.0e-3


def synthetic_args(freqs=FREQS):
    """The arguments of `write_results` for a 3 x 2 grid of 1 mm cells at z = 0.5 mm plus two
    cells at z = 1 mm, two ports at z_p = 0.5 mm, Z symmetric with a positive real part, X
    random (fixed seed)."""
    cells = [(ix * MM, iy * MM, (ix + 1) * MM, (iy + 1) * MM, 0.5 * MM)
             for iy in range(2) for ix in range(3)]
    cells += [(ix * MM, 0.0, (ix + 1) * MM, 1.0 * MM, 1.0 * MM) for ix in range(2)]
    mesh = mom.Mesh(cells)
    rng = np.random.default_rng(20261208)
    count_n, count_m = len(mesh.rooftops), 2
    z, s, x = [], [], []
    for f in freqs:
        a = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        zf = 0.5 * (a + a.T) * 10.0 + np.diag([40.0 + 1j * f / 1e8, 60.0 - 1j * f / 1e8])
        z.append(zf)
        s.append(ports.s_matrix(zf, Z0))
        x.append(rng.standard_normal((count_n, count_m))
                 + 1j * rng.standard_normal((count_n, count_m)))
    port_rows = [(0.5 * MM, 0.5 * MM, 0.0, 0.5 * MM), (2.5 * MM, 1.5 * MM, 0.0, 0.5 * MM)]
    settings = [{"reported": [f"lambda_g/10 report at {f:g} Hz"], ("tuple", 1): [1, 2]}
                for f in freqs]
    return {"mesh": mesh, "freqs": list(freqs), "z": z, "s": s, "z0": Z0, "x": x,
            "ports": port_rows, "settings": settings}


@pytest.fixture(scope="module")
def synthetic_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("viewer") / "synthetic.npz"
    args = synthetic_args()
    meta = write_results(path, **args)
    return path, args, meta


def test_results_round_trip(synthetic_file):
    """Arrays equal exactly, meta equal, the mesh rebuilt with the same cells and rooftops."""
    path, args, meta = synthetic_file
    got = read_results(path)
    assert got.mesh.cells == args["mesh"].cells and got.mesh.rooftops == args["mesh"].rooftops
    assert np.array_equal(got.freqs, np.array(FREQS))
    for name in ("z", "s", "x"):
        expected = np.array(args[name])
        assert getattr(got, name).dtype == complex
        assert np.array_equal(getattr(got, name), expected), name
    assert got.z0 == Z0
    assert np.array_equal(got.ports, np.array(args["ports"]))
    assert got.meta == meta and got.settings == meta["settings"]
    assert got.meta == json.loads(json.dumps(got.meta))
    assert len(got.settings) == len(FREQS)
    assert got.settings[0]["('tuple', 1)"] == [1, 2]
    assert set(meta) >= {"format", "settings", "pymom_version", "git_commit", "date"}


def test_write_html(synthetic_file, tmp_path):
    """Self-contained (no script loaded from the network), the S_11 trace name, the three
    pages and the report line of the settings key "reported" present, no failure marked,
    below 10 MB."""
    path, _, _ = synthetic_file
    target = tmp_path / "synthetic.html"
    write_html(read_results(path), target)
    text = target.read_text(encoding="utf-8")
    assert '<script src="http' not in text
    assert '"name":"S11"' in text
    for page in ("page-s", "page-mesh", "page-current"):
        assert f'id="{page}"' in text
    for title in ("S-parameters", "Mesh", "Current"):
        assert f">{title}</button>" in text
    assert '<div class="report">0.5 GHz: lambda_g/10 report at 5e+08 Hz</div>' in text
    assert 'class="failed"' not in text
    assert target.stat().st_size < MAX_HTML


def test_command_line(synthetic_file, tmp_path):
    """`python -m pymomview results.npz` on the small results file (copied) exits 0, writes
    results.html next to it and prints the explorer.exe line."""
    path = tmp_path / "small.npz"
    shutil.copyfile(synthetic_file[0], path)
    env = dict(os.environ)
    root = str(pathlib.Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, "-m", "pymomview", str(path)], capture_output=True,
                         text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "small.html").is_file()
    assert 'explorer.exe "$(wslpath -w ' in out.stdout


def test_write_results_refusals(tmp_path):
    """WP-V1 Sec. 10 item 4: F = 0, z0 not a finite real > 0, colliding settings keys →
    ValueError; nothing written."""
    path = tmp_path / "r.npz"
    args = synthetic_args()
    empty = dict(args, freqs=[], z=np.zeros((0, 2, 2)), s=np.zeros((0, 2, 2)),
                 x=np.zeros((0, len(args["mesh"].rooftops), 2)), settings=[])
    with pytest.raises(ValueError, match="^freqs must hold at least one"):
        write_results(path, **empty)
    for bad in (0.0, -50.0, np.nan, np.inf, 50.0 + 1j, True, "50", None):
        with pytest.raises(ValueError, match="^z0 must"):
            write_results(path, **dict(args, z0=bad))
    colliding = [{**s, "1": "a", 1: "b"} for s in args["settings"]]
    with pytest.raises(ValueError, match="collide"):
        write_results(path, **dict(args, settings=colliding))
    assert not path.exists()


def test_read_results_refusals(tmp_path):
    """WP-V1 Sec. 10 item 4: an `.npz` without the arrays of a results file, or with a `meta`
    that is not a JSON object → ValueError naming the format."""
    other = tmp_path / "other.npz"
    np.savez(other, a=np.zeros(3))
    with pytest.raises(ValueError, match="not a pymom-results-1 file"):
        read_results(other)
    path = tmp_path / "r.npz"
    write_results(path, **synthetic_args())
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    for meta in ("[1, 2]", "not json"):
        broken = tmp_path / "broken.npz"
        np.savez(broken, **dict(arrays, meta=np.array(meta)))
        with pytest.raises(ValueError, match="not a pymom-results-1 file"):
            read_results(broken)


def test_results_grid(tmp_path, monkeypatch):
    """WP-09a-1 Sec. 6.2 j (RF Sec. 3.3, 4 rule 5, S4): `meta["grid"]` written exactly when the
    mesh's grid is not 10^9 and read back with it; an absent key means 10^9 whatever
    `mom.GRID` is; a `grid` that is not a JSON integer 1 ... 2^53 refused on reading."""
    args = synthetic_args()
    coarse = mom.Mesh(args["mesh"].cells, grid=1000)
    assert coarse.rooftops == args["mesh"].rooftops
    path = tmp_path / "grid.npz"
    meta = write_results(path, **dict(args, mesh=coarse))
    assert meta["grid"] == 1000
    got = read_results(path)
    assert got.meta["grid"] == 1000
    assert got.mesh.grid == 1000
    assert got.mesh.cells == coarse.cells and got.mesh.rooftops == coarse.rooftops
    default = tmp_path / "default.npz"
    meta = write_results(default, **args)
    assert "grid" not in meta
    assert read_results(default).mesh.grid == 10**9
    # an absent key means 10^9, not the code default
    monkeypatch.setattr(mom, "GRID", 1000)
    fixed = tmp_path / "fixed.npz"
    meta = write_results(fixed, **dict(args, mesh=mom.Mesh(args["mesh"].cells, grid=10**9)))
    assert "grid" not in meta
    assert read_results(fixed).mesh.grid == 10**9
    monkeypatch.undo()
    # rule 5
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    stored = json.loads(str(arrays["meta"]))
    for bad in (0, 8.0, True, "8", 2**53 + 1):
        broken = tmp_path / "broken.npz"
        text = json.dumps(dict(stored, grid=bad), sort_keys=True)
        np.savez(broken, **dict(arrays, meta=np.array(text)))
        with pytest.raises(ValueError, match="rule 5"):
            read_results(broken)


def test_failed_solve_marked(tmp_path):
    """WP-V1 Sec. 10 item 4: a frequency whose loaded solve fails (Z + Z_0 1 singular) gives
    nan on the current page, marked there; the other frequencies and pages are written."""
    args = synthetic_args()
    args["z"][1] = -Z0 * np.eye(2, dtype=complex)
    args["s"][1] = np.zeros((2, 2), dtype=complex)
    path = tmp_path / "r.npz"
    write_results(path, **args)
    target = tmp_path / "r.html"
    write_html(read_results(path), target)
    text = target.read_text(encoding="utf-8")
    assert text.count('class="failed"') == 2
    assert "1.5 GHz, port P1 driven: the loaded solve failed" in text
    for page in ("page-s", "page-mesh", "page-current"):
        assert f'id="{page}"' in text
    assert '"name":"S11"' in text


Z0_3 = 75.0
"""z0 of `_synthetic3` (not 50 Ohm, so that loads of 50 Ohm are wrong, review M13)."""


def _synthetic3(freqs=FREQS):
    """The arguments of `write_results` as `synthetic_args`, with 3 ports, z0 = 75 Ohm and the
    settings key "reported" at frequency index 2 only (WP-V1-07d-fix 4.2 item 2)."""
    args = synthetic_args(freqs)
    rng = np.random.default_rng(20261210)
    count_n, count_m = len(args["mesh"].rooftops), 3
    z, s, x = [], [], []
    for f in freqs:
        a = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        zf = 0.5 * (a + a.T) * 10.0 + np.diag([40.0 + 1j * f / 1e8, 60.0 - 1j * f / 1e8,
                                               80.0 + 0.5j * f / 1e8])
        z.append(zf)
        s.append(ports.s_matrix(zf, Z0_3))
        x.append(rng.standard_normal((count_n, count_m))
                 + 1j * rng.standard_normal((count_n, count_m)))
    port_rows = [(0.5 * MM, 0.5 * MM, 0.0, 0.5 * MM), (2.5 * MM, 1.5 * MM, 0.0, 0.5 * MM),
                 (1.5 * MM, 0.5 * MM, 0.0, 0.5 * MM)]
    settings = [{}, {}, {"reported": ["port 0: x"]}]
    return dict(args, z=z, s=s, z0=Z0_3, x=x, ports=port_rows, settings=settings)


@pytest.fixture(scope="module")
def synthetic3_results(tmp_path_factory):
    path = tmp_path_factory.mktemp("viewer3") / "synthetic3.npz"
    write_results(path, **_synthetic3())
    return read_results(path)


def test_viewer_currents(synthetic3_results):
    """WP-V1-07d-fix 4.2 item 2 (V1 finding 2): `_cell_magnitudes(results)[0][f, k]` for
    f = 1, k = 2 equals |`cell_currents`(mesh, X_f `loaded_currents`(z_f, z0, e_k))| per
    cell (WP-V1 Sec. 4.3 item 3, Q258 (a)); no failures."""
    results = synthetic3_results
    magnitudes, failures = _cell_magnitudes(results)
    assert failures == []
    f, k = 1, 2
    drive = np.zeros(3)
    drive[k] = 1.0
    current = ports.loaded_currents(results.z[f], np.full(3, Z0_3), drive)
    j = mom.cell_currents(results.mesh, results.x[f] @ current)
    expected = np.sqrt(np.abs(j[:, 0]) ** 2 + np.abs(j[:, 1]) ** 2)
    assert magnitudes.shape == (3, 3, len(results.mesh.cells))
    assert np.array_equal(magnitudes[f, k], expected)


def _traces(fig, name):
    """The traces of `fig` named `name`, in order."""
    return [trace for trace in fig.data if trace.name == name]


def test_viewer_s_page(synthetic3_results):
    """WP-V1-07d-fix 4.2 item 2: the trace "S21" carries 20 log10 |S_21| and the phase of
    s[:, 1, 0]; visible by default S_pp and S_p1 (p >= 2), every other trace legend only
    (4.1 item 1); the Smith chart's "S22" is built from s[:, 1, 1]."""
    results = synthetic3_results
    fig = _s_figure(results)
    db, phase = _traces(fig, "S21")
    values = results.s[:, 1, 0]
    assert np.array_equal(np.array(db.y, dtype=float),
                          np.array([20.0 * np.log10(abs(v)) for v in values]))
    assert np.array_equal(np.array(phase.y, dtype=float), np.degrees(np.angle(values)))
    for j in range(3):
        for k in range(3):
            shown = j == k or k == 0
            pair = _traces(fig, f"S{j + 1}{k + 1}")
            assert len(pair) == 2
            for trace in pair:
                assert trace.visible == (True if shown else "legendonly"), (j, k)
    assert len(fig.data) == 2 * 9
    smith = _smith_figure(results)
    (s22,) = _traces(smith, "S22")
    gamma = results.s[:, 1, 1]
    zn = (1.0 + gamma) / (1.0 - gamma)
    assert np.array_equal(np.array(s22.real, dtype=float), zn.real)
    assert np.array_equal(np.array(s22.imag, dtype=float), zn.imag)


def test_viewer_reports(synthetic3_results, tmp_path):
    """WP-V1-07d-fix 4.2 item 2: the report "port 0: x" at frequency index 2 only is the one
    line "2.5 GHz: port 1: x" (D113), no line for the other frequencies; without the key at
    any frequency the one line "no reports in the settings"."""
    results = synthetic3_results
    assert _settings_reports(results) == ["2.5 GHz: port 1: x"]
    target = tmp_path / "r3.html"
    write_html(results, target)
    text = target.read_text(encoding="utf-8")
    assert text.count('<div class="report">') == 1
    assert '<div class="report">2.5 GHz: port 1: x</div>' in text
    path = tmp_path / "none.npz"
    write_results(path, **dict(_synthetic3(), settings=[{}, {}, {}]))
    write_html(read_results(path), target)
    text = target.read_text(encoding="utf-8")
    assert text.count('<div class="report">') == 1
    assert '<div class="report">no reports in the settings</div>' in text


def _deembedded3(results):
    """`results` (3 ports) made a de-embedded results object for `_s_figure`: S_D a 3 x 3
    matrix per frequency different from S (S with its rows reversed), `deembedding` set
    (WP-V1-07d-fix 8.2 item 1). Only the fields `_s_figure` reads are set."""
    return dataclasses.replace(results, s_d=results.s[:, ::-1, :].copy(),
                               deembedding={"synthetic": True})


def test_viewer_s_page_deembedded(synthetic3_results):
    """WP-V1-07d-fix 8.2 item 1 (review finding 1): on a de-embedded file with 3 ports every
    S_D trace visible as 4.1 item 1 (S11, S22, S33, S21, S31 visible; S12, S13, S23, S32
    legend only) and carrying S_D; every "raw" trace legend only."""
    results = _deembedded3(synthetic3_results)
    fig = _s_figure(results)
    visible = {"S11", "S22", "S33", "S21", "S31"}
    for j in range(3):
        for k in range(3):
            name = f"S{j + 1}{k + 1}"
            pair = _traces(fig, name)
            assert len(pair) == 2
            phase = np.degrees(np.angle(results.s_d[:, j, k]))
            assert np.array_equal(np.array(pair[1].y, dtype=float), phase), name
            for trace in pair:
                assert trace.visible == (True if name in visible else "legendonly"), name
            raw = _traces(fig, "raw " + name)
            assert len(raw) == 2
            for trace in raw:
                assert trace.visible == "legendonly", name
    assert len(fig.data) == 2 * 2 * 9


def test_viewer_reports_order(tmp_path):
    """WP-V1-07d-fix 8.2 item 2 (review finding 2): freqs stored not ascending (2, 1, 3 GHz),
    "reported" at 2 GHz (two strings) and 1 GHz: the lines ascending in frequency, the two
    strings as stored."""
    freqs = (2.0e9, 1.0e9, 3.0e9)
    settings = [{"reported": ["port 1: b", "a"]}, {"reported": ["c"]}, {}]
    path = tmp_path / "order.npz"
    write_results(path, **dict(_synthetic3(freqs), settings=settings))
    results = read_results(path)
    assert np.array_equal(results.freqs, np.array(freqs))
    assert _settings_reports(results) == ["1 GHz: c", "2 GHz: port 2: b", "2 GHz: a"]


def test_viewer_reports_empty(tmp_path):
    """WP-V1-07d-fix 8.2 item 3 (8.1 item 1): settings [{"reported": []}] * F:
    `_settings_reports` returns None and the written page holds "no reports in the
    settings"."""
    path = tmp_path / "empty.npz"
    write_results(path, **dict(_synthetic3(), settings=[{"reported": []}] * len(FREQS)))
    results = read_results(path)
    assert all(s == {"reported": []} for s in results.settings)
    assert _settings_reports(results) is None
    target = tmp_path / "empty.html"
    write_html(results, target)
    text = target.read_text(encoding="utf-8")
    assert text.count('<div class="report">') == 1
    assert '<div class="report">no reports in the settings</div>' in text
