"""WP-07d Sec. 6: the Touchstone 1.0 writer (export; `make check` only, no mutants, no register
entry). Synthetic Z, no pymom solve. The `test_touchstone_skrf_*` tests and the CLI test read
the files back with scikit-rf (the independent parser, a dev dependency); they do not parse the
files with code of their own.
"""

import json
import os
import pathlib
import stat

import numpy as np
import pytest

from pymom import mom, ports
from pymomview import write_results
from pymomview.__main__ import main
from pymomview.touchstone import write_touchstone

FREQS = (0.75e9, 1.5e9, 2.25e9)
MM = 1.0e-3


def passive_z(count_m, count_f, rng):
    """F random complex M x M matrices with a positive-definite Hermitian part (passive),
    entries of order 50 Ohm."""
    out = []
    for _ in range(count_f):
        w = rng.standard_normal((count_m, count_m)) + 1j * rng.standard_normal((count_m,
                                                                               count_m))
        c = rng.standard_normal((count_m, count_m)) + 1j * rng.standard_normal((count_m,
                                                                               count_m))
        hermitian = 10.0 * (w @ w.conj().T) + 5.0 * np.eye(count_m)
        anti = 20.0 * (c - c.conj().T)
        out.append(hermitian + anti)
    return np.array(out)


def assert_rel(actual, expected, rel):
    """max |actual - expected| <= rel * max |expected|; returns the relative error."""
    error = float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))
    assert error <= rel, (error, rel)
    return error


@pytest.mark.parametrize("z0", [50.0, 75.0])
@pytest.mark.parametrize("count_m", [1, 2, 3, 5])
def test_touchstone_skrf_s(tmp_path, count_m, z0):
    import skrf

    rng = np.random.default_rng(1000 * count_m + int(z0))
    z = passive_z(count_m, len(FREQS), rng)
    path = tmp_path / f"t.s{count_m}p"
    write_touchstone(path, FREQS, z, z0=z0, kind="S")
    network = skrf.Network(str(path))
    assert np.array_equal(network.f, np.array(FREQS))
    expected = np.array([ports.s_matrix(zf, z0) for zf in z])
    assert network.s.shape == expected.shape
    assert_rel(network.s, expected, 1e-15)
    assert np.array_equal(network.z0, np.full((len(FREQS), count_m), z0))


@pytest.mark.parametrize("z0", [50.0, 75.0])
@pytest.mark.parametrize("count_m", [1, 2, 3, 5])
def test_touchstone_skrf_z(tmp_path, count_m, z0):
    import skrf

    rng = np.random.default_rng(1000 * count_m + int(z0))
    z = passive_z(count_m, len(FREQS), rng)
    path = tmp_path / f"t_z.s{count_m}p"
    write_touchstone(path, FREQS, z, z0=z0, kind="Z")
    network = skrf.Network(str(path))
    assert np.array_equal(network.f, np.array(FREQS))
    expected = np.array([ports.s_matrix(zf, z0) for zf in z])
    assert_rel(network.s, expected, 1e-12)


def data_after_option_line(path):
    """The option line and the lines after it, as written."""
    lines = pathlib.Path(path).read_text(encoding="ascii").splitlines()
    first = next(k for k, line in enumerate(lines) if not line.startswith("!"))
    return lines[first:]


def test_touchstone_layout(tmp_path):
    # kind "Z" with z0 = 1: the data are the entries of z themselves (Z / 1).
    z2 = np.array([[[11 + 1j, 12 + 2j], [21 + 3j, 22 + 4j]]])
    write_touchstone(tmp_path / "a.s2p", [1e9], z2, z0=1.0, kind="Z")
    assert data_after_option_line(tmp_path / "a.s2p") == [
        "# Hz Z RI R 1.0",
        "1000000000.0 11.0 1.0 21.0 3.0 12.0 2.0 22.0 4.0",
    ]

    z3 = np.array([[[10 * i + j + 0.5j for j in range(1, 4)] for i in range(1, 4)]])
    write_touchstone(tmp_path / "a.s3p", [2.5e6], z3, z0=1.0, kind="Z")
    assert data_after_option_line(tmp_path / "a.s3p") == [
        "# Hz Z RI R 1.0",
        "2500000.0 11.0 0.5 12.0 0.5 13.0 0.5",
        "21.0 0.5 22.0 0.5 23.0 0.5",
        "31.0 0.5 32.0 0.5 33.0 0.5",
    ]

    z5 = np.array([[[10 * i + j - 0.25j for j in range(1, 6)] for i in range(1, 6)]])
    write_touchstone(tmp_path / "a.s5p", [3e9], z5, z0=1.0, kind="Z")
    assert data_after_option_line(tmp_path / "a.s5p") == [
        "# Hz Z RI R 1.0",
        "3000000000.0 11.0 -0.25 12.0 -0.25 13.0 -0.25 14.0 -0.25",
        "15.0 -0.25",
        "21.0 -0.25 22.0 -0.25 23.0 -0.25 24.0 -0.25",
        "25.0 -0.25",
        "31.0 -0.25 32.0 -0.25 33.0 -0.25 34.0 -0.25",
        "35.0 -0.25",
        "41.0 -0.25 42.0 -0.25 43.0 -0.25 44.0 -0.25",
        "45.0 -0.25",
        "51.0 -0.25 52.0 -0.25 53.0 -0.25 54.0 -0.25",
        "55.0 -0.25",
    ]

    # kind "S" and a 1-port at two frequencies: z = 3 z0 gives S = 0.5 exactly.
    z1 = np.array([[[150.0 + 0j]], [[150.0 + 0j]]])
    write_touchstone(tmp_path / "a.s1p", [1.0, 2.0], z1, z0=50, kind="S")
    assert data_after_option_line(tmp_path / "a.s1p") == [
        "# Hz S RI R 50.0",
        "1.0 0.5 0.0",
        "2.0 0.5 0.0",
    ]


def test_touchstone_comments(tmp_path):
    z = passive_z(2, 2, np.random.default_rng(7))
    port_rows = [(0.5 * MM, 0.5 * MM, 0.0, 0.5 * MM), (2.5 * MM, 1.5 * MM, 0.0, 0.5 * MM)]
    meta = {"pymom_version": "0.0.0", "git_commit": "abc123", "date": "2026-12-08T10:00:00"}
    same = [{"tau_tab": 1e-7, "port_tables": {"(0.0, 0.0005)": {"max_depth": 30}}}] * 2
    path = tmp_path / "c.s2p"
    write_touchstone(path, FREQS[:2], z, z0=50.0, comments=("user note", "second"),
                     ports=port_rows, settings=same, meta=meta)
    lines = path.read_text(encoding="ascii").splitlines()
    option = next(k for k, line in enumerate(lines) if not line.startswith("!"))
    assert lines[option] == "# Hz S RI R 50.0"
    assert all(line.startswith("! ") for line in lines[:option])
    assert not any("!" in line or "#" in line for line in lines[option + 1:])
    assert len(lines) == option + 1 + 2
    header = lines[:option]
    assert header[0] == "! pymom 0.0.0 abc123"
    assert header[1] == "! date 2026-12-08T10:00:00"
    assert header[2] == "! port 1: x = 0.0005 m, y = 0.0005 m, z_g = 0.0 m, z_p = 0.0005 m"
    assert header[3] == "! port 2: x = 0.0025 m, y = 0.0015 m, z_g = 0.0 m, z_p = 0.0005 m"
    assert header[4] == "! z0 = 50.0 Ohm"
    assert '! setting port_tables = {"(0.0, 0.0005)": {"max_depth": 30}}' in header
    assert "! setting tau_tab = 1e-07" in header
    assert header[-2:] == ["! user note", "! second"]

    differing = [{"tau_tab": 1e-7}, {"tau_tab": 1e-8}]
    write_touchstone(path, FREQS[:2], z, z0=75.0, settings=differing)
    text = path.read_text(encoding="ascii")
    assert "! z0 = 75.0 Ohm\n" in text
    assert "! setting at 750000000.0 Hz: tau_tab = 1e-07\n" in text
    assert "! setting at 1500000000.0 Hz: tau_tab = 1e-08\n" in text
    assert "! port positions: not given\n" in text

    write_touchstone(path, FREQS[:2], z, settings=[{}, {}])
    assert "! settings: none differ from the defaults (D50)\n" in path.read_text("ascii")


def test_touchstone_reports(tmp_path):
    """WP-V1-07d-fix 4.2 item 2 (U3, D113): the settings key "reported" is no D50 setting.
    (i) only at the last frequency: the line "report at <f> Hz: port 1: x", no setting line
    with "reported", and "settings: none differ from the defaults (D50)" (not the
    per-frequency form); (ii) equal at every frequency: the one line "report: port 1: x"."""
    z = passive_z(2, 3, np.random.default_rng(11))
    path = tmp_path / "r.s2p"
    write_touchstone(path, FREQS, z, settings=[{}, {}, {"reported": ["port 0: x"]}])
    lines = path.read_text(encoding="ascii").splitlines()
    assert "! report at 2250000000.0 Hz: port 1: x" in lines
    assert [line for line in lines if "report" in line] == [
        "! report at 2250000000.0 Hz: port 1: x"]
    assert not any(line.startswith("! setting ") for line in lines)
    assert "! settings: none differ from the defaults (D50)" in lines

    write_touchstone(path, FREQS, z, settings=[{"reported": ["port 0: x"]}] * 3)
    lines = path.read_text(encoding="ascii").splitlines()
    assert [line for line in lines if "report" in line] == ["! report: port 1: x"]
    assert not any(line.startswith("! setting ") for line in lines)
    assert "! settings: none differ from the defaults (D50)" in lines


def refusals():
    """(arguments, keywords) of `write_touchstone` that WP-07d Sec. 4 refuses."""
    good_z = np.array([[[50.0 + 1j]], [[60.0 - 1j]]])
    freqs = [1e9, 2e9]
    return [
        ((freqs[:1] + [np.nan], good_z), {}),
        (([1e9, np.inf], good_z), {}),
        (([0.0, 1e9], good_z), {}),
        (([-1e9, 1e9], good_z), {}),
        (([1e9, 1e9], good_z), {}),
        (([2e9, 1e9], good_z), {}),
        (([], np.zeros((0, 1, 1))), {}),
        ((freqs, np.array([[[np.nan]], [[1.0]]])), {}),
        ((freqs, np.array([[[1.0]], [[np.inf * 1j]]])), {}),
        ((freqs, good_z[:1]), {}),
        ((freqs, np.ones((2, 1, 2))), {}),
        ((freqs, np.ones((2, 2))), {}),
        ((freqs, np.ones((2, 0, 0))), {}),
        ((freqs[:1], np.eye(100)[None] * 50.0), {}),
        ((freqs, good_z), {"z0": True}),
        ((freqs, good_z), {"z0": 0.0}),
        ((freqs, good_z), {"z0": -50.0}),
        ((freqs, good_z), {"z0": np.nan}),
        ((freqs, good_z), {"z0": np.inf}),
        ((freqs, good_z), {"z0": 50.0 + 0j}),
        ((freqs, good_z), {"z0": "50"}),
        ((freqs, good_z), {"kind": "Y"}),
        ((freqs, good_z), {"kind": "s"}),
        ((freqs, good_z), {"comments": ("two\nlines",)}),
        ((freqs, good_z), {"comments": ("carriage\rreturn",)}),
        ((freqs, good_z), {"comments": ("Ohm Ω",)}),
        ((freqs, good_z), {"comments": (3,)}),
        ((freqs, good_z), {"ports": [(0.0, 0.0, 0.0, 1e-3)] * 2}),
        ((freqs, good_z), {"settings": [{}]}),
        ((freqs, good_z), {"settings": [{}, "x"]}),
        # Z + z0 1 singular: s_matrix refuses, before anything is written
        ((freqs[:1], np.array([[[-50.0 + 0j]]])), {}),
        # review finding 2: Z / z0 overflows to inf (kind "Z")
        ((freqs[:1], np.array([[[1e308 + 0j]]])), {"z0": 1e-10, "kind": "Z"}),
        # review finding 3: one string instead of a sequence of strings
        ((freqs, good_z), {"comments": "one string"}),
        # review finding 5: non-numeric input
        (([object(), 2e9], good_z), {}),
        ((freqs, [[[object()]], [[1.0]]]), {}),
        (([1e9, "two"], good_z), {}),
    ]


@pytest.mark.parametrize("case", range(len(refusals())))
def test_touchstone_checks(tmp_path, case):
    args, keywords = refusals()[case]
    path = tmp_path / "r.s1p"
    with pytest.raises(ValueError):
        write_touchstone(path, *args, **keywords)
    assert list(tmp_path.iterdir()) == []

    # an existing file is left as it was
    path.write_text("old\n")
    with pytest.raises(ValueError):
        write_touchstone(path, *args, **keywords)
    assert [p.name for p in tmp_path.iterdir()] == ["r.s1p"]
    assert path.read_text() == "old\n"


def test_touchstone_file_mode(tmp_path):
    """Review finding 1: the file gets 0666 less the umask, not the 0600 of the temporary
    file."""
    old = os.umask(0o022)
    try:
        write_touchstone(tmp_path / "m.s1p", [1e9], [[[50.0]]])
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "m.s1p").stat().st_mode) == 0o644


def test_touchstone_checks_limits(tmp_path):
    """The accepted bounds of the refusals: M = 99, one frequency."""
    write_touchstone(tmp_path / "b.s99p", [1e9], np.eye(99)[None] * 50.0)
    lines = data_after_option_line(tmp_path / "b.s99p")
    assert len(lines) == 1 + 99 * 25


Z0_FILE = 75.0
"""z0 of the synthetic results file (not 50 Ohm: WP-V1-07d-fix 4.2 item 3, 07d findings 1, 3)."""


def synthetic_results(path):
    """A small results file (two ports, three frequencies, z0 = 75 Ohm, synthetic Z, S by
    `s_matrix`). Returns (z, meta, port rows)."""
    cells = [(ix * MM, 0.0, (ix + 1) * MM, MM, 0.5 * MM) for ix in range(3)]
    mesh = mom.Mesh(cells)
    rng = np.random.default_rng(20261208)
    z = passive_z(2, len(FREQS), rng)
    s = [ports.s_matrix(zf, Z0_FILE) for zf in z]
    x = rng.standard_normal((len(FREQS), len(mesh.rooftops), 2)) + 0j
    port_rows = [(0.5 * MM, 0.5 * MM, 0.0, 0.5 * MM), (2.5 * MM, 0.5 * MM, 0.0, 0.5 * MM)]
    settings = [{"tau_tab": 1e-7}] * len(FREQS)
    meta = write_results(path, mesh=mesh, freqs=FREQS, z=z, s=s, z0=Z0_FILE, x=x,
                         ports=port_rows, settings=settings)
    return z, meta, port_rows


def test_touchstone_cli(tmp_path, capsys):
    import skrf

    source = tmp_path / "run.npz"
    z, meta, port_rows = synthetic_results(source)
    # a stored meta that differs from what the writer would make now (07d finding 2, m21)
    meta = dict(meta, pymom_version="0.0.0-stored", git_commit="stored0",
                date="2026-12-01T12:00:00+00:00")
    with np.load(source) as data:
        arrays = {key: data[key] for key in data.files}
    with open(source, "wb") as handle:
        np.savez(handle, **dict(arrays, meta=np.array(json.dumps(meta, sort_keys=True))))
    assert main([str(source), "--touchstone", "--z"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.npz", "run.s2p", "run_z.s2p"]
    expected = np.array([ports.s_matrix(zf, Z0_FILE) for zf in z])
    network = skrf.Network(str(tmp_path / "run.s2p"))
    assert np.array_equal(network.f, np.array(FREQS))
    assert_rel(network.s, expected, 1e-15)
    network_z = skrf.Network(str(tmp_path / "run_z.s2p"))
    assert_rel(network_z.s, expected, 1e-12)
    # WP-V1-07d-fix 4.2 item 3 (07d findings 1-3): z0, kind, meta and ports from the file
    for net in (network, network_z):
        assert np.array_equal(net.z0, np.full((len(FREQS), 2), Z0_FILE))
    assert data_after_option_line(tmp_path / "run_z.s2p")[0] == "# Hz Z RI R 75.0"
    assert data_after_option_line(tmp_path / "run.s2p")[0] == "# Hz S RI R 75.0"
    for name in ("run.s2p", "run_z.s2p"):
        lines = (tmp_path / name).read_text("ascii").splitlines()
        assert lines[0] == f"! pymom {meta['pymom_version']} {meta['git_commit']}"
        assert lines[1] == f"! date {meta['date']}"
        for k, (x, y, z_g, z_p) in enumerate(port_rows, start=1):
            assert (f"! port {k}: x = {x!r} m, y = {y!r} m, z_g = {z_g!r} m, "
                    f"z_p = {z_p!r} m") in lines
        assert "! z0 = 75.0 Ohm" in lines
    text = (tmp_path / "run.s2p").read_text("ascii")
    assert "! setting tau_tab = 1e-07\n" in text
    assert "! from the results file run.npz\n" in text
    assert "wrote" in capsys.readouterr().out

    (tmp_path / "run.s2p").unlink()
    (tmp_path / "run_z.s2p").unlink()
    assert main([str(source), "--touchstone"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.npz", "run.s2p"]
    with pytest.raises(SystemExit):
        main([str(source), "--z"])
    with pytest.raises(SystemExit):
        main([str(source), "--touchstone", "--open"])


def test_touchstone_cli_own_input(tmp_path):
    """Review finding 4: a results file named like its Touchstone target is not overwritten."""
    source = tmp_path / "run.s2p"
    synthetic_results(source)
    before = source.read_bytes()
    with pytest.raises(SystemExit):
        main([str(source), "--touchstone"])
    assert source.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["run.s2p"]


def test_touchstone_cli_non_ascii_name(tmp_path):
    """Review finding 7: a non-ASCII results file name is escaped in the comment."""
    source = tmp_path / "r\u00fcn.npz"
    synthetic_results(source)
    assert main([str(source), "--touchstone"]) == 0
    text = (tmp_path / "r\u00fcn.s2p").read_text("ascii")
    assert "! from the results file r\\xfcn.npz\n" in text
