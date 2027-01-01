"""Rung 6, WP-07e-1b: the SOC procedure without MoM: geometry (AK-005d), lengths, scale
frequency, half-wave report and the orchestration of `calibrate` with stubbed solves (AK-005e),
matching, feed-line check, coupling report and the synthetic de-embedding (AK-005f).

Oracles and tolerances: WP-07e-1b Sec. 6 and the register entries
AK-005d (exact, ==), AK-005e (exact; orchestration: box rel 1e-13 (T1), lines rel 1e-12 (T2),
D110), AK-005f (mrel 1e-12, D110; matching and geometry exact). The one MoM test (T3) is in
test_deembed_mom.py.

Ideal lines and the embedding of item e are coded here, independently of `pymom.deembed`
(as test_deembed_algebra.py). Constructions marked [D] in the package are derivations for the
tests only. "rel" per entry, "mrel" max|X - X_ref| / max|X_ref|. Every test prints
"R6LOG {json}" (run with -s, or -rP for passed tests).

Spec issue WP-07e-1b-1 (2026-12-09), resolved by the design session
in the fix round: the one-ulp shift of port 2's "-x" line goes towards +x
(math.nextafter(x, math.inf)), away from the circuit, so that `pymom.mom.Mesh` accepts it;
towards -x (as the package wrote) the shifted cell overlaps the circuit. WP-09a-1 (Sec. 6.3
item 3): the mesh grid absorbs that ulp (accepted now); the refused shift is one grid unit.

WP-09a-1 (Q299 (a), AK-005d/e/f amended oracles, Sec. 6.2 g-i): the feed lines, the standard
and the check lines on a grid passed (`test_AK_005d_grid`), `calibrate` on its grid
(`test_AK_005e_orchestration`, `test_AK_005e_checks`), and `deembed`, `check_feed_line`,
`coupling_report` on the circuit mesh's grid, the coupling band not on it (`test_AK_005f_grid`).
Every mesh these tests build is also passed to `mom_refs.record_invariants` (Sec. 6.2 k).

WP-08b-2 (AK-005h, Sec. 4.6 item g): `calibrate_band` with `calibrate` replaced by a stub whose
boxes are known functions of f (nodes, change and calls by hand, rel 1e-12, D147), and `deembed`
with interpolated boxes. The real feed line is in test_deembed_mom.py.
"""

import dataclasses
import json
import math
from types import SimpleNamespace

import mom_refs as R
import numpy as np
import pytest
from scipy.interpolate import BarycentricInterpolator

from pymom import deembed as D
from pymom import mom, ports, tl
from pymom.deembed import (Calibration, CalibrationPoint, ErrorBox, FeedKind, FeedLine,
                           FeedLineCells, LineParameters)
from pymom.ports import FilamentPort

REL_T1 = 1.0e-13
"""T1 tolerance (D110): the error box of the orchestration test."""
REL_T2 = 1.0e-12
"""T2 tolerance (D110): line parameters of the orchestration test, Z_D of AK-005f."""
SEED = 20261210
"""Seed of the random boxes and Z_D of AK-005f (Sec. 6.3)."""


# ================================================================================== helpers


def log(test, case, **extra):
    rec = {"test": test, "case": case}
    rec.update(extra)
    print("R6LOG " + json.dumps(rec, default=str))


def layer(eps):
    return tl.Layer(eps, eps, 1.0, 1.0)


def rel(x, ref):
    """Per entry: max |x - x_ref| / |x_ref|."""
    x = np.atleast_1d(np.asarray(x, dtype=complex))
    ref = np.atleast_1d(np.asarray(ref, dtype=complex))
    return float(np.max(np.abs(x - ref) / np.abs(ref)))


def mrel(x, ref):
    """max|X - X_ref| / max|X_ref|."""
    return float(np.max(np.abs(x - ref)) / np.max(np.abs(ref)))


def normal(rng, shape):
    """Complex standard normal."""
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def line_abcd(z, gamma, ell):
    """ABCD of the ideal line, Sec. 4.6 item d."""
    gl = gamma * ell
    return np.array([[np.cosh(gl), z * np.sinh(gl)], [np.sinh(gl) / z, np.cosh(gl)]])


def z_of(t):
    """Z of a two-port from its ABCD."""
    a, b, c, d = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
    return np.array([[a / c, (a * d - b * c) / c], [1 / c, d / c]])


def rev(t):
    """rev(T) = [[D, B], [C, A]]."""
    return np.array([[t[1, 1], t[0, 1]], [t[1, 0], t[0, 0]]])


def counted(monkeypatch, module, name):
    """Replace module.name by a wrapper that records its calls; returns the list."""
    calls = []
    original = getattr(module, name)

    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)
    return calls


# ============================================================================ AK-005d


Z_P = 0.5
"""Level of the geometry tests (binary exact, metres)."""


def kind_of(n, across, width=1.0, cell=0.25):
    return FeedKind(width, across, cell, n, Z_P, 0.0)


def test_AK_005d_standard():
    """The 2L standard, N = 2, n_perp = 2, W = 1.0, Delta = 0.25: cells by hand, ports at
    -+0.375, the cell set equal to its mirror (a.2)."""
    geo = D.standard_mesh(kind_of(2, 2))
    xs = (-0.5, -0.25, 0.0, 0.25, 0.5)
    ys = (-0.5, 0.0, 0.5)
    expected = (
        (-0.5, -0.5, -0.25, 0.0, Z_P), (-0.5, 0.0, -0.25, 0.5, Z_P),
        (-0.25, -0.5, 0.0, 0.0, Z_P), (-0.25, 0.0, 0.0, 0.5, Z_P),
        (0.0, -0.5, 0.25, 0.0, Z_P), (0.0, 0.0, 0.25, 0.5, Z_P),
        (0.25, -0.5, 0.5, 0.0, Z_P), (0.25, 0.0, 0.5, 0.5, Z_P),
    )
    assert {c[0] for c in expected} | {c[2] for c in expected} == set(xs)
    assert {c[1] for c in expected} | {c[3] for c in expected} == set(ys)
    assert geo.mesh.cells == expected
    assert geo.ports == (FilamentPort(-0.375, 0.0, Z_P, 0.0), FilamentPort(0.375, 0.0, Z_P, 0.0))
    cells = set(geo.mesh.cells)
    mirror = {(-c[2], c[1], -c[0], c[3], c[4]) for c in cells}
    assert cells == mirror
    log("test_AK_005d_standard", "N=2 n_perp=2", cells=len(cells), cut=geo.cut)


def test_AK_005d_check_lines():
    """Check lines 1 and 2 of N = 1, n_perp = 1 by hand; no cut."""
    kind = kind_of(1, 1)
    one = D.check_line_mesh(kind, 1)
    assert one.mesh.cells == ((-0.375, -0.5, -0.125, 0.5, Z_P), (-0.125, -0.5, 0.125, 0.5, Z_P),
                              (0.125, -0.5, 0.375, 0.5, Z_P))
    assert one.ports == (FilamentPort(-0.25, 0.0, Z_P, 0.0), FilamentPort(0.25, 0.0, Z_P, 0.0))
    assert one.cut == ()
    two = D.check_line_mesh(kind, 2)
    assert two.mesh.cells == ((-0.5, -0.5, -0.25, 0.5, Z_P), (-0.25, -0.5, 0.0, 0.5, Z_P),
                              (0.0, -0.5, 0.25, 0.5, Z_P), (0.25, -0.5, 0.5, 0.5, Z_P))
    assert two.ports == (FilamentPort(-0.375, 0.0, Z_P, 0.0), FilamentPort(0.375, 0.0, Z_P, 0.0))
    assert two.cut == ()
    log("test_AK_005d_check_lines", "N=1 n_perp=1", cells=[len(one.mesh.cells),
                                                           len(two.mesh.cells)])


PORT_G = FilamentPort(1.0, 2.0, Z_P, 0.0)
ROWS_ACROSS = ((1.5, 2.0), (2.0, 2.5))


def test_AK_005d_feed_line_cells():
    """feed_line_cells, N = 2, n_perp = 2, port (1.0, 2.0), each direction by hand."""
    cases = {
        "+x": (((0.875, 1.125), (1.125, 1.375)), 1.375, 0.875),
        "-x": (((0.875, 1.125), (0.625, 0.875)), 0.625, 1.125),
        "+y": (((1.875, 2.125), (2.125, 2.375)), 2.375, 1.875),
        "-y": (((1.875, 2.125), (1.625, 1.875)), 1.625, 2.125),
    }
    for direction, (rows, plane, end) in cases.items():
        got = D.feed_line_cells(FeedLine(PORT_G, direction, 1.0, 2, 0.25), 2)
        assert isinstance(got, FeedLineCells)
        if direction[1] == "x":
            cells = tuple((u0, v0, u1, v1, Z_P) for u0, u1 in rows for v0, v1 in ROWS_ACROSS)
        else:
            across = ((0.5, 1.0), (1.0, 1.5))
            cells = tuple((v0, u0, v1, u1, Z_P) for u0, u1 in rows for v0, v1 in across)
        assert got.cells == cells
        assert got.axis == direction[1]
        assert got.plane == plane
        assert got.end == end
        log("test_AK_005d_feed_line_cells", direction, plane=got.plane, end=got.end)


@pytest.mark.parametrize("across", [1, 2])
def test_AK_005d_cut_rooftops(across):
    """The cut of standards with n_perp = 1, 2 (N = 2): the n_perp x-directed rooftops on
    x = 0, all s_i = -1; y-directed rooftops touching x = 0 are no members (WP-07e-1 review
    I13 (a)); accepted by cut_current."""
    geo = D.standard_mesh(kind_of(2, across))
    mesh = geo.mesh
    on_cut = []
    touching_y = []
    for i, (plus, minus, axis) in enumerate(mesh.rooftops):
        a, b = mesh.cells[plus], mesh.cells[minus]
        if axis == "x" and a[2] == 0.0 and b[0] == 0.0:
            on_cut.append(i)
        if axis == "y" and 0.0 in (a[0], a[2]):
            touching_y.append(i)
    assert len(on_cut) == across
    cut = D.cut_rooftops(mesh)
    assert cut == tuple((i, -1) for i in on_cut)
    assert geo.cut == cut
    if across == 2:
        assert touching_y
    assert not set(touching_y) & {i for i, _ in cut}
    x = np.ones((len(mesh.rooftops), 2))
    assert np.array_equal(D.cut_current(x, cut), [-across, -across])
    log("test_AK_005d_cut_rooftops", f"n_perp={across}", cut=cut, y_touching=touching_y)


def test_AK_005d_checks():
    """Every refusal of FeedLine, FeedKind, feed_line_cells, standard_mesh, check_line_mesh."""
    good = dict(port=PORT_G, direction="+x", width=1.0, cells_across=2, cell_length=0.25)
    bad_line = [
        ({"port": (1.0, 2.0, 0.5, 0.0)}, "^port must be a pymom.ports.FilamentPort"),
        ({"direction": "x"}, "^direction must be one of"),
        ({"direction": None}, "^direction must be one of"),
        ({"width": 0.0}, "^width must be a finite real number > 0"),
        ({"width": math.nan}, "^width must be a finite real number"),
        ({"cell_length": -1.0}, "^cell_length must be a finite real number > 0"),
        ({"cells_across": 0}, "^cells_across must be an integer >= 1"),
        ({"cells_across": 1.5}, "^cells_across must be an integer >= 1"),
        ({"cells_across": True}, "^cells_across must be an integer >= 1"),
        ({"length_cells": 0}, "^length_cells must be an integer >= 1"),
        ({"length_cells": 2.0}, "^length_cells must be an integer >= 1"),
    ]
    for change, pattern in bad_line:
        with pytest.raises(ValueError, match=pattern):
            FeedLine(**{**good, **change})
    feed = FeedLine(**good, length_cells=3)
    assert (feed.width, feed.cells_across, feed.cell_length, feed.length_cells) == (1.0, 2, 0.25,
                                                                                    3)
    kind = dict(width=1.0, cells_across=2, cell_length=0.25, length_cells=2, z_p=Z_P, z_g=0.0)
    bad_kind = [
        ({"width": -1.0}, "^width must be a finite real number > 0"),
        ({"cell_length": 0}, "^cell_length must be a finite real number > 0"),
        ({"cells_across": 0}, "^cells_across must be an integer >= 1"),
        ({"length_cells": 0}, "^length_cells must be an integer >= 1"),
        ({"length_cells": None}, "^length_cells must be an integer >= 1"),
        ({"z_g": Z_P}, "^a feed kind needs z_g < z_p"),
        ({"z_p": math.inf}, "^z_p must be a finite real number"),
        ({"s": 0.0}, "^s must be a finite real number > 0"),
        ({"r_0": -1.0}, "^r_0 must be a finite real number > 0"),
    ]
    for change, pattern in bad_kind:
        with pytest.raises(ValueError, match=pattern):
            FeedKind(**{**kind, **change})
    for bad in (None, kind):
        with pytest.raises(ValueError, match="^feed must be a pymom.deembed.FeedLine"):
            D.feed_line_cells(bad, 2)
    for bad in (0, 1.0, True, None):
        with pytest.raises(ValueError, match="^n_cells must be an integer >= 1"):
            D.feed_line_cells(feed, bad)
    for call in (D.standard_mesh, lambda k: D.check_line_mesh(k, 1)):
        for bad in (None, feed, kind):
            with pytest.raises(ValueError, match="^kind must be a pymom.deembed.FeedKind"):
                call(bad)
    for bad in (0, 3, 1.0, True, "1", None):
        with pytest.raises(ValueError, match="^k must be the integer 1 or 2"):
            D.check_line_mesh(FeedKind(**kind), bad)
    with pytest.raises(ValueError, match="^mesh must be a pymom.mom.Mesh"):
        D.cut_rooftops(None)
    log("test_AK_005d_checks", "refusals", count=len(bad_line) + len(bad_kind) + 17)


def test_AK_005d_grid():
    """WP-09a-1 Sec. 6.2 g (AK-005d amended oracle, Q299 (a)): every u0, u1, v0, v1, the plane
    and the end of feed_line_cells on the grid passed (default GRID: round(v 10^9) / 10^9;
    grid 8), the rows, plane and end moved onto grid 8 (cell length 0.3); standard_mesh and
    check_line_mesh build their mesh on the grid passed; a bad grid refused."""
    feed = FeedLine(FilamentPort(1.0, 2.0, Z_P, 0.0), "+x", 1.0, 3, 0.25)
    rows = ((0.875, 1.125), (1.125, 1.375))
    computed = [2.0 + (2 * j - 3) * (1.0 / 6) for j in range(4)]  # as the code computes v
    v_default = [round(v * 10**9) / 10**9 for v in computed]
    assert v_default == [1.5, 1.833333333, 2.166666667, 2.5]
    v_eight = [1.5, 1.875, 2.125, 2.5]

    def cells_of(u_rows, vs):
        return tuple((u0, vs[j], u1, vs[j + 1], Z_P) for u0, u1 in u_rows for j in range(3))

    line = D.feed_line_cells(feed, 2)
    assert line.cells == cells_of(rows, v_default)
    assert (line.plane, line.end) == (1.375, 0.875)
    built = mom.Mesh(line.cells)
    assert built.cells == line.cells
    meshes = [built]
    eight = D.feed_line_cells(feed, 2, grid=8)
    assert eight.cells == cells_of(rows, v_eight)
    assert (eight.plane, eight.end) == (1.375, 0.875)
    # plane and end on the grid: cell length 0.3, computed u 0.85, 1.15, 1.45
    long_cells = dataclasses.replace(feed, cell_length=0.3)
    moved = D.feed_line_cells(long_cells, 2, grid=8)
    assert moved.cells == cells_of(((0.875, 1.125), (1.125, 1.5)), v_eight)
    assert (moved.plane, moved.end) == (1.5, 0.875)
    meshes += [mom.Mesh(eight.cells, grid=8), mom.Mesh(moved.cells, grid=8)]
    kind = kind_of(2, 3)
    for geo in (D.standard_mesh(kind, grid=8), D.check_line_mesh(kind, 1, grid=8)):
        assert geo.mesh.grid == 8
        assert all(float(v * 8).is_integer() for c in geo.mesh.cells for v in c[:4])
        meshes.append(geo.mesh)
    for call in (lambda: D.feed_line_cells(feed, 2, grid=0),
                 lambda: D.standard_mesh(kind, grid=True),
                 lambda: D.check_line_mesh(kind, 1, grid=1.5)):
        with pytest.raises(ValueError, match="grid must be an integer"):
            call()
    for mesh in meshes:
        R.record_invariants(mesh)
    log("test_AK_005d_grid", "1/6 across", v_default=v_default, v_eight=v_eight,
        moved=(moved.plane, moved.end))



ACROSS = (-0.5, -0.125, 0.25, 0.75)
"""Offsets of three unequal cells, not symmetric, drawn width 1.0 (WP-09b-2, Q399, Q400)."""


def test_AK_005d_across():
    """WP-09b-2 (AK-005d draft 4, Q399): the standard, a check line and the feed line in four
    directions with unsymmetric offsets, by hand, the offsets ascending along +x or +y in all
    four; the refusals of `across`; the equal offsets written out give the cells of None."""
    kind = FeedKind(1.0, 3, 0.25, 1, Z_P, 0.0, across=ACROSS)
    sides = ((-0.5, -0.125), (-0.125, 0.25), (0.25, 0.75))
    standard = D.standard_mesh(kind)
    assert standard.mesh.cells == tuple((x0, v0, x1, v1, Z_P) for x0, x1 in
                                        ((-0.25, 0.0), (0.0, 0.25)) for v0, v1 in sides)
    assert standard.ports == (FilamentPort(-0.125, 0.0, Z_P, 0.0),
                              FilamentPort(0.125, 0.0, Z_P, 0.0))
    assert len(standard.cut) == 3
    line = D.check_line_mesh(kind, 1)
    assert line.mesh.cells == tuple((x0, v0, x1, v1, Z_P) for x0, x1 in
                                    ((-0.375, -0.125), (-0.125, 0.125), (0.125, 0.375))
                                    for v0, v1 in sides)
    rows = {"+x": ((0.875, 1.125), (1.125, 1.375)), "-x": ((0.875, 1.125), (0.625, 0.875)),
            "+y": ((1.875, 2.125), (2.125, 2.375)), "-y": ((1.875, 2.125), (1.625, 1.875))}
    along_x = ((1.5, 1.875), (1.875, 2.25), (2.25, 2.75))
    along_y = ((0.5, 0.875), (0.875, 1.25), (1.25, 1.75))
    for direction, pairs in rows.items():
        got = D.feed_line_cells(FeedLine(PORT_G, direction, 1.0, 3, 0.25, across=ACROSS), 2)
        if direction[1] == "x":
            want = tuple((u0, v0, u1, v1, Z_P) for u0, u1 in pairs for v0, v1 in along_x)
        else:
            want = tuple((v0, u0, v1, u1, Z_P) for u0, u1 in pairs for v0, v1 in along_y)
        assert got.cells == want, direction
    R.record_invariants(standard.mesh)
    R.record_invariants(line.mesh)
    # the equal offsets written out: the cells of None
    equal = (-0.5, 0.0, 0.5)
    for direction in rows:
        plain = FeedLine(PORT_G, direction, 1.0, 2, 0.25)
        assert plain.across is None
        assert (D.feed_line_cells(dataclasses.replace(plain, across=equal), 2)
                == D.feed_line_cells(plain, 2))
    plain, written = kind_of(2, 2), FeedKind(1.0, 2, 0.25, 2, Z_P, 0.0, across=equal)
    assert D.standard_mesh(written) == D.standard_mesh(plain)
    assert D.check_line_mesh(written, 2) == D.check_line_mesh(plain, 2)
    # stored as a tuple of float
    for given in ([-1, 1, 2, 3], np.array([-1.0, 1.0, 2.0, 3.0])):
        for item in (FeedLine(PORT_G, "+x", 1.0, 3, 0.25, across=given),
                     FeedKind(1.0, 3, 0.25, 1, Z_P, 0.0, across=given)):
            assert item.across == (-1.0, 1.0, 2.0, 3.0) and type(item.across) is tuple
            assert all(type(v) is float for v in item.across)
    bad = [
        (0.5, "^across must be None or a sequence"),
        ("abcd", r"^across\[0\] must be a finite real number"),
        ((-0.5, 0.0, 0.5), r"^across must hold cells_across \+ 1 = 4 offsets, got 3"),
        ((-0.5, -0.1, 0.0, 0.1, 0.5), r"^across must hold cells_across \+ 1 = 4 offsets, got 5"),
        ((), r"^across must hold cells_across \+ 1 = 4 offsets, got 0"),
        ((-0.5, math.nan, 0.25, 0.75), r"^across\[1\] must be a finite real number"),
        ((-0.5, -0.125, 0.25, math.inf), r"^across\[3\] must be a finite real number"),
        ((-0.5, True, 0.25, 0.75), r"^across\[1\] must be a finite real number"),
        ((-0.5, 0.25, 0.25, 0.75), "^across must be strictly increasing"),
        ((0.75, 0.25, -0.125, -0.5), "^across must be strictly increasing"),
        ((0.0, 0.125, 0.25, 0.75), "^across must run from below 0 to above 0"),
        ((-0.75, -0.5, -0.25, 0.0), "^across must run from below 0 to above 0"),
    ]
    for value, pattern in bad:
        with pytest.raises(ValueError, match=pattern):
            FeedLine(PORT_G, "+x", 1.0, 3, 0.25, across=value)
        with pytest.raises(ValueError, match=pattern):
            FeedKind(1.0, 3, 0.25, 1, Z_P, 0.0, across=value)
    log("test_AK_005d_across", "3 cells", across=ACROSS, refusals=len(bad))


# ============================================================================ AK-005e


MM = 1.0e-3
STACK_I = tl.Stack([layer(2.0), layer(10.0), layer(2.0), layer(1.0)],
                   [0.2 * MM, 0.5 * MM, 0.8 * MM], "pec", "halfspace", z_bottom=0.0)
"""Case (i) of test_AK_005e_length: the densest layer is neither the first nor touching the
level 0.8 mm."""
FEED_I = FeedLine(FilamentPort(0.0, 0.0, 0.8e-3, 0.0), "+x", 1e-3, 1, 0.3e-3)


def test_AK_005e_length():
    """feed_length (D106, D107, D112): (i) n_g = sqrt(10) from a layer that is neither the
    first nor touching the level; (ii) L_min wins; (iii) rounding directions by (i), (ii);
    (iv) the D112 snap; (v) length_cells = N_min accepted, N_min - 1 refused; (vi) a uniaxial
    layer counts with the largest of its three products (D182). Expected values by the test's own
    arithmetic."""
    n_g = math.sqrt(10.0)
    ratios = {}
    for f_max in (3e9, 10e9):
        ratios[f_max] = D.C_0 / (f_max * n_g) / (5 * 0.3e-3)
        assert abs(ratios[f_max] - round(ratios[f_max])) >= 0.05
    ratio_min = 5.0 * 1e-3 / 0.3e-3
    assert abs(ratio_min - round(ratio_min)) >= 0.05
    n_min = math.ceil(ratio_min)
    assert (math.floor(ratios[3e9]), math.floor(ratios[10e9]), n_min) == (21, 6, 17)
    got_i = D.feed_length(FEED_I, STACK_I, 3e9, k_l=5)
    got_ii = D.feed_length(FEED_I, STACK_I, 10e9, k_l=5)
    assert got_i == max(math.floor(ratios[3e9]), n_min) == 21
    assert got_ii == max(math.floor(ratios[10e9]), n_min) == 17
    # (iv) D112
    snapped = []
    for width, cell, expected in ((1.1e-3, 1.1e-3 / 3, 15), (0.7e-3, 0.7e-3 / 5, 25)):
        feed = FeedLine(FilamentPort(0.0, 0.0, 0.2e-3, 0.0), "+x", width, 1, cell)
        ratio = 5 * max(0.2e-3, width) / cell
        assert ratio != expected and math.ceil(ratio) == expected + 1
        # N_min wins (spec issue WP-07e-1b-2, resolved: the package's "< 1" holds for the first
        # case only; what the case needs is N_106 < N_min)
        assert math.floor(D.C_0 / (1e11 * n_g) / (5 * cell)) < expected
        got = D.feed_length(feed, STACK_I, 1e11, k_l=5)
        assert got == expected
        snapped.append((ratio, got))
    # (v)
    accepted = FeedLine(FEED_I.port, "+x", 1e-3, 1, 0.3e-3, length_cells=n_min)
    assert D.feed_length(accepted, STACK_I, 10e9, k_l=5) == n_min
    refused = FeedLine(FEED_I.port, "+x", 1e-3, 1, 0.3e-3, length_cells=n_min - 1)
    with pytest.raises(ValueError, match=r"length_cells = 16 is below N_min = 17"):
        D.feed_length(refused, STACK_I, 10e9, k_l=5)
    # (vi)
    for medium in ((10.0, 9.0, 1.0, 1.0), (2.0, 10.0, 1.0, 1.0), (4.0, 2.0, 1.0, 2.5)):
        aniso = tl.Stack([layer(2.0), tl.Layer(*medium), layer(1.0)], [0.2e-3, 0.5e-3],
                         "pec", "halfspace", z_bottom=0.0)
        assert D.feed_length(FEED_I, aniso, 3e9, k_l=5) == got_i
    # (vii) z_g != 0 (WP-07c-07e-fix 4.2.11): pec bottom at z_g = 1 mm, z_p = 1.5 mm, so
    # h = 0.5 mm > W = 0.2 mm; Delta = 0.35 mm, k_l = 5: N_min = ceil(7.14) = 8 with h, while
    # z_p would give ceil(21.4) = 22; N_106 = floor(1.14) = 1 does not win
    stack_g = tl.Stack([layer(2.25), layer(1.0)], [2e-3], "pec", "halfspace", z_bottom=1e-3)
    feed_g = FeedLine(FilamentPort(0.0, 0.0, 1.5e-3, 1e-3), "+x", 0.2e-3, 1, 0.35e-3)
    h = 1.5e-3 - 1e-3
    assert math.ceil(5 * h / 0.35e-3) == 8 and math.ceil(5 * 1.5e-3 / 0.35e-3) == 22
    assert math.floor(D.C_0 / (1e11 * 1.5) / (5 * 0.35e-3)) == 1
    got_g = D.feed_length(feed_g, stack_g, 1e11, k_l=5)
    assert got_g == 8
    # (viii) the D112 snap of floor (WP-07c-07e-fix 4.2.12): n_g = 1.5 (STACK_O), f_max = 1 GHz,
    # Delta = C_0 / (f_max n_g 5 m) with m = 13: lambda_g / (5 Delta) is 13 minus one ulp,
    # floor gives 12, the snap 13; W = Delta and h = 0.5 mm < W, k_l = 1: N_min = 1
    m = 13
    cell_m = D.C_0 / (1e9 * 1.5 * 5 * m)
    ratio_m = D.C_0 / (1e9 * 1.5) / (5 * cell_m)
    assert ratio_m != m and math.floor(ratio_m) == m - 1
    feed_m = FeedLine(FilamentPort(0.0, 0.0, 0.5e-3, 0.0), "+x", cell_m, 1, cell_m)
    n_min_m = math.ceil(1.0 * max(0.5e-3, cell_m) / cell_m)
    assert n_min_m == 1 < m  # N_106 wins
    got_m = D.feed_length(feed_m, STACK_O, 1e9, k_l=1.0)
    assert got_m == m
    log("test_AK_005e_length", "(i)-(viii)", ratio_i=ratios[3e9], ratio_ii=ratios[10e9],
        ratio_min=ratio_min, n_i=got_i, n_ii=got_ii, d112=snapped, n_z_g=got_g,
        ratio_floor_snap=ratio_m, n_floor_snap=got_m)


def test_AK_005e_scale_frequency():
    """f_s on case (i) (N3), exact in the documented operation order."""
    kind = D.feed_kind(FEED_I, STACK_I, 3e9, k_l=5)
    assert kind.length_cells == 21
    f_s = D.scale_frequency(kind, STACK_I)
    expected = 0.1 * D.C_0 / (2 * math.pi * (21 * 0.3e-3) * math.sqrt(10))
    assert f_s == expected
    log("test_AK_005e_scale_frequency", "(i)", f_s=f_s)


def lp(im_gamma_over_pi):
    """A hand-made available LineParameters with Im gamma = x pi (only Im gamma matters)."""
    gamma = 0.01 + 1j * im_gamma_over_pi * math.pi
    return LineParameters(True, gamma, 50.0 + 0j, 1.0 + 0j, False)


UNAVAILABLE = LineParameters(False, None, None, None, None)


def test_AK_005e_half_wave():
    """D108 report on hand-made lines (N4), ell_1 = L = 1.0, ell_2 = 2.0."""
    cases = [
        ("a", lp(0.4), lp(0.475), ("check line 2: Im γℓ = 0.950 π near 1 π",)),
        ("b", lp(0.475), lp(0.2), ("standard: 2βL = 0.950 π near 1 π",)),
        ("c", lp(0.025), lp(0.925), ()),
        ("d", UNAVAILABLE, lp(0.24), ("check line 1: line parameters unavailable",)),
        ("e", UNAVAILABLE, UNAVAILABLE, ("check line 1: line parameters unavailable",
                                         "check line 2: line parameters unavailable")),
    ]
    for name, line_1, line_2, expected in cases:
        got = D._half_wave_report(line_1, line_2, 1.0, 2.0, 1.0)
        assert got == expected, name
        log("test_AK_005e_half_wave", name, got=got)


STACK_O = tl.Stack([layer(2.25), layer(1.0)], [1e-3], "pec", "halfspace", z_bottom=0.0)
"""Stack of the orchestration test: n_g = 1.5."""
Z_LINE = 40.0
X_P = 0.3 * Z_LINE
B_P = 0.2 / Z_LINE
P_BOX = np.array([[1, 1j * X_P], [0, 1]]) @ np.array([[1, 0], [1j * B_P, 1]])
"""Port discontinuity of the orchestration test (a != d)."""


def gamma_of(omega):
    return omega / D.C_0 * (0.028 + 1.4j)


def test_AK_005e_orchestration(monkeypatch):
    """[D] calibrate with stubbed tables and solves of ideal lines behind P (review I3, I4):
    per frequency the box equals E(f) = P T(L) (rel 1e-13), both check lines give gamma, Z,
    eps_eff (rel 1e-12); line_parameters called with ell_1, ell_2 and beta_max = k0 * n_g;
    mesh_kernels once at omega_s on the standard, then once per frequency on check line 2;
    the scale box d = E(f_s).d (rel 1e-13); settings == {"k_l": 1.0, "z_s": 0.01}.
    What calibrate passes on (WP-07c-07e-fix 4.2.9): the stubs record their arguments;
    _half_wave_report gets the standard's length L, self_check gets ell_1 = L and ell_2 = 2L,
    and every solve gets the z_s = 0.01 of the call. Without the scale check (4.2.15): f_s,
    scale_box, scale_error None, scale_reported (), one solve set per frequency and none at
    f_s, feed_cells == 1 (the stub's value, from the first frequency's solve)."""
    feed = FeedLine(FilamentPort(0.0, 0.0, 0.5e-3, 0.0), "+x", 1e-3, 1, 1e-3, length_cells=20)
    length = 20 * 1e-3
    cell = 1e-3
    mesh_calls = []
    solve_calls = []

    def fake_mesh_kernels(mesh, stack, omega, *, engine, **options):
        mesh_calls.append((mesh, omega, options))
        return {"tables at": SimpleNamespace(omega=omega, engine="native", engine_reason="")}

    def fake_port_kernels(mesh, port_list, kernels, stack, omega, *, engine):
        return {"port tables at": SimpleNamespace(omega=omega, engine="native", engine_reason="")}

    def box_at(omega):
        return P_BOX @ line_abcd(Z_LINE, gamma_of(omega), length)

    def fake_solve(geometry, kernels, port_tables, stack, omega, z_s, orders, engine):
        solve_calls.append((geometry, omega, z_s))
        ell_tot = (geometry.ports[1].x - geometry.ports[0].x) + cell
        z_p = z_of(P_BOX @ line_abcd(Z_LINE, gamma_of(omega), ell_tot) @ rev(P_BOX))
        x = np.zeros((len(geometry.mesh.rooftops), 2), dtype=complex)
        if geometry.cut:
            e_inv = np.linalg.inv(box_at(omega))
            for j in range(2):
                current = np.zeros(2, dtype=complex)
                current[j] = 1.0
                v = z_p @ current
                _, i_t = e_inv @ np.array([v[0], current[0]])
                i_c = -i_t
                for i, sign in geometry.cut:
                    x[i, j] = sign * i_c / len(geometry.cut)
        pz = SimpleNamespace(z=z_p, x=x, reported=(), settings={}, feed_cells=((0,), (1,)),
                             engine="native", engine_reason="")
        return pz, SimpleNamespace(reported=(), engine="native", engine_reason="")

    lp_calls = []
    real_line_parameters = D.line_parameters

    def spy(z_d, ell, k0, beta_max=None):
        lp_calls.append((ell, k0, beta_max))
        return real_line_parameters(z_d, ell, k0, beta_max=beta_max)

    monkeypatch.setattr(mom, "mesh_kernels", fake_mesh_kernels)
    monkeypatch.setattr(ports, "port_kernels", fake_port_kernels)
    monkeypatch.setattr(D, "_solve_two_port", fake_solve)
    self_check_calls = []
    real_self_check = D.self_check

    def self_check_spy(line_1, ell_1, line_2, ell_2):
        self_check_calls.append((ell_1, ell_2))
        return real_self_check(line_1, ell_1, line_2, ell_2)

    half_wave_calls = []
    real_half_wave = D._half_wave_report

    def half_wave_spy(line_1, line_2, ell_1, ell_2, length_arg):
        half_wave_calls.append((ell_1, ell_2, length_arg))
        return real_half_wave(line_1, line_2, ell_1, ell_2, length_arg)

    monkeypatch.setattr(D, "line_parameters", spy)
    monkeypatch.setattr(D, "self_check", self_check_spy)
    monkeypatch.setattr(D, "_half_wave_report", half_wave_spy)
    freqs = (1e9, 2e9)
    cal = D.calibrate(feed, STACK_O, freqs, k_l=1.0, z_s=0.01)

    kind = D.feed_kind(feed, STACK_O, 2e9, k_l=1.0)
    assert cal.kind == kind
    assert cal.length == length and cal.ell_1 == length and cal.ell_2 == 2 * length
    assert cal.n_g == 1.5
    assert cal.settings == {"k_l": 1.0, "z_s": 0.01 + 0j}
    omega_s = 2 * math.pi * cal.f_s
    standard = D.standard_mesh(kind).mesh
    line_2 = D.check_line_mesh(kind, 2).mesh
    expected_calls = [(standard, omega_s, {})] + [(line_2, 2 * math.pi * f, {}) for f in freqs]
    assert mesh_calls == expected_calls
    expected_lp = []
    worst_box = worst_line = 0.0
    for f, point in zip(freqs, cal.points):
        omega = 2 * math.pi * f
        k0 = omega / D.C_0
        expected_lp += [(cal.ell_1, k0, k0 * 1.5), (cal.ell_2, k0, k0 * 1.5)]
        box = point.box
        err_box = rel([box.a, box.b, box.c, box.d], box_at(omega).ravel())
        gamma = gamma_of(omega)
        err_line = 0.0
        for line in (point.line_1, point.line_2):
            assert line.available
            err_line = max(err_line, rel(line.gamma, gamma), rel(line.z_c, Z_LINE),
                           rel(line.eps_eff, -(gamma / k0) ** 2))
        assert point.freq == f
        assert point.half_wave == ()
        assert point.reported == ()
        assert err_box <= REL_T1
        assert err_line <= REL_T2
        worst_box = max(worst_box, err_box)
        worst_line = max(worst_line, err_line)
    assert lp_calls == expected_lp
    assert self_check_calls == [(length, 2 * length)] * len(freqs)
    assert half_wave_calls == [(length, 2 * length, length)] * len(freqs)
    assert len(solve_calls) == 1 + 3 * len(freqs)
    assert all(z_s == 0.01 for _, _, z_s in solve_calls)
    err_d = rel(cal.scale_box.d, box_at(omega_s)[1, 1])
    assert err_d <= REL_T1
    assert cal.scale_error == cal.scale_box.d - 1
    assert cal.feed_cells == 1
    # without the scale check (4.2.15)
    mesh_calls.clear()
    solve_calls.clear()
    plain = D.calibrate(feed, STACK_O, freqs, k_l=1.0, scale_check=False)
    assert plain.f_s is None and plain.scale_box is None and plain.scale_error is None
    assert plain.scale_reported == ()
    assert mesh_calls == [(line_2, 2 * math.pi * f, {}) for f in freqs]
    assert [omega for _, omega, _ in solve_calls] == [2 * math.pi * f for f in freqs
                                                      for _ in range(3)]
    assert plain.feed_cells == 1
    # WP-09a-1 Sec. 6.2 i: on grid 2000 (unit 0.5 mm: every coordinate of the 1 mm standard
    # and check lines a whole number of units, none degenerate) with the same stubs
    mesh_calls.clear()
    solve_calls.clear()
    fine = D.calibrate(feed, STACK_O, freqs, k_l=1.0, z_s=0.01, grid=2000)
    assert fine.settings == {"k_l": 1.0, "z_s": 0.01 + 0j, "grid": 2000}
    omega_fine = 2 * math.pi * fine.f_s
    standard_2000 = D.standard_mesh(kind, grid=2000).mesh
    line_2000 = D.check_line_mesh(kind, 2, grid=2000).mesh
    assert mesh_calls == ([(standard_2000, omega_fine, {})]
                          + [(line_2000, 2 * math.pi * f, {}) for f in freqs])
    assert all(mesh.grid == 2000 for mesh, _, _ in mesh_calls)
    assert all(geometry.mesh.grid == 2000 for geometry, _, _ in solve_calls)
    worst_fine = 0.0
    for f, point in zip(freqs, fine.points):
        omega = 2 * math.pi * f
        k0 = omega / D.C_0
        box = point.box
        assert rel([box.a, box.b, box.c, box.d], box_at(omega).ravel()) <= REL_T1
        gamma = gamma_of(omega)
        for line in (point.line_1, point.line_2):
            assert line.available
            err = max(rel(line.gamma, gamma), rel(line.z_c, Z_LINE),
                      rel(line.eps_eff, -(gamma / k0) ** 2))
            assert err <= REL_T2
            worst_fine = max(worst_fine, err)
    assert rel(fine.scale_box.d, box_at(omega_fine)[1, 1]) <= REL_T1
    for mesh in (standard, line_2, standard_2000, line_2000):
        R.record_invariants(mesh)
    # the default grid given explicitly: no "grid" key
    explicit = D.calibrate(feed, STACK_O, freqs, k_l=1.0, scale_check=False, grid=mom.GRID)
    assert explicit.settings == {"k_l": 1.0}
    log("test_AK_005e_orchestration", "ideal line behind P", box=worst_box, lines=worst_line,
        d_fs=err_d, f_s=cal.f_s, tol_box=REL_T1, tol_lines=REL_T2, lines_grid_2000=worst_fine)


def test_AK_005e_checks(monkeypatch):
    """Every refusal of feed_length, scale_frequency and calibrate marked "before any table",
    with mom.mesh_kernels counted (zero calls); the z_g check with a half-space bottom."""
    calls = counted(monkeypatch, mom, "mesh_kernels")
    feed = FeedLine(FilamentPort(0.0, 0.0, 0.5e-3, 0.0), "+x", 1e-3, 1, 1e-3, length_cells=20)
    kind = D.feed_kind(feed, STACK_O, 2e9, k_l=1.0)
    negative = tl.Stack([layer(-2.0)], [], "pec", "halfspace", z_bottom=0.0)
    half_space = tl.Stack([layer(2.25), layer(1.0)], [1e-3], "halfspace", "halfspace")
    stack_bad = [(None, "^stack must be a pymom.tl.Stack"),
                 (negative, r"n_g = max Re sqrt\(eps mu\) = 0.0 <= 0")]
    short = FeedLine(feed.port, "+x", 1e-3, 1, 1e-3, length_cells=1)
    length_bad = [
        ((None, STACK_O, 1e9), {}, "^feed must be a pymom.deembed.FeedLine"),
        ((feed, STACK_O, 0.0), {}, "^f_max must be a finite real number > 0"),
        ((feed, STACK_O, 1e9), {"k_l": -1.0}, "^k_l must be a finite real number > 0"),
        ((feed, STACK_O, 1e9), {"k_l": 2.0, }, None),
        ((short, STACK_O, 1e9), {"k_l": 2.0}, "length_cells = 1 is below N_min = 2"),
        ((dataclasses.replace(feed, length_cells=None), STACK_O, 5e-324), {},
         "of D106/D107 is not finite"),
    ] + [((feed, stack, 1e9), {}, pattern) for stack, pattern in stack_bad]
    for args, kwargs, pattern in length_bad:
        if pattern is None:
            assert D.feed_length(*args, **kwargs) == 20
            continue
        with pytest.raises(ValueError, match=pattern):
            D.feed_length(*args, **kwargs)
    with pytest.raises(ValueError, match="^kind must be a pymom.deembed.FeedKind"):
        D.scale_frequency(feed, STACK_O)
    for stack, pattern in stack_bad:
        with pytest.raises(ValueError, match=pattern):
            D.scale_frequency(kind, stack)
    shifted = FeedLine(FilamentPort(0.0, 0.0, 0.5e-3, 0.1e-3), "+x", 1e-3, 1, 1e-3,
                       length_cells=20)
    calibrate_bad = [
        ((None, STACK_O, [1e9]), {}, "^feed must be a pymom.deembed.FeedLine"),
        ((feed, STACK_O, []), {}, "^freqs must hold at least one frequency"),
        ((feed, STACK_O, "abc"), {}, "^freqs must be a sequence of frequencies"),
        ((feed, STACK_O, None), {}, "^freqs must be a sequence of frequencies"),
        ((feed, STACK_O, [1e9, math.nan]), {}, r"^freqs\[1\] must be a finite real number"),
        ((feed, STACK_O, [0.0]), {}, r"^freqs\[0\] must be a finite real number > 0"),
        ((feed, STACK_O, [2e9, 1e9]), {}, "^freqs must be strictly increasing"),
        ((feed, STACK_O, [1e9, 1e9]), {}, "^freqs must be strictly increasing"),
        ((feed, STACK_O, [1e9]), {"f_max": 0.0}, "^f_max must be a finite real number > 0"),
        ((feed, STACK_O, [1e9, 2e9]), {"f_max": 1.5e9}, "is below the largest frequency"),
        ((feed, STACK_O, [1e9]), {"k_l": 0.0}, "^k_l must be a finite real number > 0"),
        ((feed, STACK_O, [1e9]), {"table_options": 1e-4}, "^table_options must be None or a dict"),
        ((feed, STACK_O, [1e9]), {"orders": [4]}, "^orders must be None or a dict"),
        ((feed, STACK_O, [1e9]), {"z_s": [0.0] * 40}, "a per-cell z_s is refused"),
        ((feed, STACK_O, [1e9]), {"z_s": np.zeros(40)}, "a per-cell z_s is refused"),
        ((feed, STACK_O, [1e9]), {"z_s": True}, "a per-cell z_s is refused"),
        ((feed, STACK_O, [1e9]), {"z_s": complex(math.nan, 0)}, "^z_s must be a finite number"),
        ((feed, STACK_O, [1e9]), {"z_s": -1.0 + 1j}, "^z_s must have a real part >= 0"),
        ((feed, STACK_O, [1e9]), {"scale_check": 1}, "^scale_check must be a bool"),
        ((feed, STACK_O, [1e9]), {"grid": 0}, "^grid must be an integer"),
        ((feed, STACK_O, [1e9]), {"grid": True}, "^grid must be an integer"),
        ((feed, STACK_O, [1e9]), {"grid": 2**53 + 1}, "^grid must be an integer"),
        ((short, STACK_O, [1e9]), {"k_l": 2.0}, "length_cells = 1 is below N_min = 2"),
        ((dataclasses.replace(feed, length_cells=None), STACK_O, [5e-324]), {},
         "of D106/D107 is not finite"),
        ((feed, half_space, [1e9]), {}, "is not on the bottom pec plane or bottom metal plane"),
        ((shifted, STACK_O, [1e9]), {}, "is not on the bottom pec plane or bottom metal plane"),
    ] + [((feed, stack, [1e9]), {}, pattern) for stack, pattern in stack_bad]
    for args, kwargs, pattern in calibrate_bad:
        with pytest.raises(ValueError, match=pattern):
            D.calibrate(*args, **kwargs)
    assert calls == []
    log("test_AK_005e_checks", "refusals", feed_length=len(length_bad),
        calibrate=len(calibrate_bad), mesh_kernels_calls=len(calls))


# ============================================================================ AK-005f


STACK_F = tl.Stack([layer(1.0), layer(1.0)], [1.0], "pec", "halfspace", z_bottom=0.0)
"""Stack of AK-005f: one layer eps_r = 1 on a pec bottom at 0 (n_g = 1), air above."""
FREQS_F = (1e8, 2e8, 3e8)
K_L_F = 0.5
PORT_1 = FilamentPort(1.0, 2.0, Z_P, 0.0)
PORT_2 = FilamentPort(3.0, 2.0, Z_P, 0.0)
PORT_3 = FilamentPort(1.875, 2.25, Z_P, 0.0)
FEED_1 = FeedLine(PORT_1, "+x", 1.0, 2, 0.25, length_cells=2)
FEED_2 = FeedLine(PORT_2, "-x", 1.0, 2, 0.25, length_cells=3)
CIRCUIT = tuple((x, y0, x + 0.25, y1, Z_P) for x in (1.375, 1.625, 1.875, 2.125)
                for y0, y1 in ROWS_ACROSS)
"""The circuit between the planes 1.375 and 2.375."""


def common_cells(feed_1=FEED_1, feed_2=FEED_2, circuit=CIRCUIT):
    return (D.feed_line_cells(feed_1, 2).cells + circuit + D.feed_line_cells(feed_2, 3).cells)


def kind_f(feed, f_max=3e8):
    return D.feed_kind(feed, STACK_F, f_max, k_l=K_L_F)


def random_box(rng):
    """A random reciprocal box with |a - d| >= 0.5 (a, b, c complex standard normal)."""
    while True:
        a, b, c = normal(rng, (3,))
        d = (1 + b * c) / a
        if abs(a - d) >= 0.5:
            return ErrorBox(complex(a), complex(b), complex(c), complex(d), None, None)


def calibration(kind, boxes_at, *, stack=STACK_F, feed_cells=2, settings=None, f_max=3e8):
    """A hand-made Calibration of a kind with one point per (freq, box) of boxes_at."""
    length = kind.length_cells * kind.cell_length
    points = tuple(CalibrationPoint(f, box, None, None, None, None, None, None, None, None,
                                    None) for f, box in boxes_at)
    return Calibration(kind, stack, length, 1.0, f_max, length, 2 * length, points, None, None,
                       None, (), feed_cells, {"k_l": K_L_F} if settings is None else settings)


def embed(z_d, boxes):
    """Z_M = (A Z_D + B)(C Z_D + D)^-1 (the embedding of item e, coded here)."""
    a = np.diag([b.a for b in boxes])
    b = np.diag([b.b for b in boxes])
    c = np.diag([b.c for b in boxes])
    d = np.diag([b.d for b in boxes])
    return (a @ z_d + b) @ np.linalg.inv(c @ z_d + d)


def common_case():
    """The synthetic case: (z_m, z_d, calibrations, boxes per kind per frequency)."""
    rng = np.random.default_rng(SEED)
    kinds = (kind_f(FEED_1), kind_f(FEED_2))
    boxes = {kind: [random_box(rng) for _ in FREQS_F] for kind in kinds}
    identity = ErrorBox(1 + 0j, 0j, 0j, 1 + 0j, None, None)
    z_m, z_d = [], []
    for i in range(len(FREQS_F)):
        g = normal(rng, (3, 3))
        z = g + g.T
        z_d.append(z)
        z_m.append(embed(z, [boxes[kinds[0]][i], boxes[kinds[1]][i], identity]))
    cals = [calibration(kind, list(zip(FREQS_F, boxes[kind]))) for kind in kinds]
    return np.array(z_m), np.array(z_d), cals, boxes


def run_common(z_m, cals, *, cells=None, port_list=(PORT_1, PORT_2, PORT_3),
               feeds=(FEED_1, FEED_2, None), freqs=FREQS_F, **kwargs):
    mesh = mom.Mesh(common_cells() if cells is None else cells)
    options = {"f_max": 3e8, "k_l": K_L_F}
    options.update(kwargs)
    return D.deembed(z_m, freqs, mesh, list(port_list), list(feeds), cals, STACK_F, **options)


def test_AK_005f_synthetic():
    """Oracle (T2 type, mrel 1e-12, D110): Z_M embedded here from a random symmetric Z_D with
    random reciprocal boxes (a != d) per kind and frequency and the identity box for port 3;
    deembed recovers Z_D; s_d = s_matrix(z_d); kinds, planes, coupling, d_c per port."""
    z_m, z_d, cals, _ = common_case()
    result = run_common(z_m, cals)
    assert isinstance(result, D.Deembedding)
    worst = 0.0
    for i in range(len(FREQS_F)):
        err = mrel(result.z_d[i], z_d[i])
        worst = max(worst, err)
        assert np.array_equal(result.s_d[i], ports.s_matrix(result.z_d[i], 50.0))
    assert worst <= REL_T2
    assert np.array_equal(result.freqs, FREQS_F)
    assert result.z0 == 50.0
    assert result.condition.shape == (3,) and result.asymmetry.shape == (3,)
    assert result.kinds == (kind_f(FEED_1), kind_f(FEED_2), None)
    assert result.planes == (D.feed_line_cells(FEED_1, 2), D.feed_line_cells(FEED_2, 3), None)
    assert result.planes[0].plane == 1.375 and result.planes[1].plane == 2.375
    assert result.coupling == ((), (), None)
    assert result.d_c == (3.0, 3.0, None)
    assert result.reported == ()
    assert result.settings == {"k_l": K_L_F}
    # z0 != 50, condition and asymmetry from deembed_z (WP-07c-07e-fix 4.2.10)
    _, _, _, boxes = common_case()
    kinds = (kind_f(FEED_1), kind_f(FEED_2))
    identity = ErrorBox(1 + 0j, 0j, 0j, 1 + 0j, None, None)
    result_35 = run_common(z_m, cals, z0=35.0)
    assert result_35.z0 == 35.0
    for i in range(len(FREQS_F)):
        assert np.array_equal(result_35.s_d[i], ports.s_matrix(result_35.z_d[i], 35.0))
        direct = D.deembed_z(z_m[i], [boxes[kinds[0]][i], boxes[kinds[1]][i], identity])
        assert result_35.condition[i] == direct.condition
        assert result_35.asymmetry[i] == direct.asymmetry
    log("test_AK_005f_synthetic", "M=3, F=3", mrel=worst, tol=REL_T2,
        condition=result.condition.tolist(), asymmetry=result.asymmetry.tolist())


def test_AK_005f_matching():
    """Matching refusals (kind, frequency, stack, solver settings, feeds vs ports, f_max) and
    accepted cases (an equal rebuilt stack, two calibrations of one kind with disjoint
    frequencies)."""
    z_m, z_d, cals, boxes = common_case()
    kind_1, kind_2 = kind_f(FEED_1), kind_f(FEED_2)
    first = boxes[kind_1]
    # a port's kind without a point at one frequency
    missing = calibration(kind_1, list(zip(FREQS_F[:2], first[:2])))
    with pytest.raises(ValueError, match=r"port 0: no calibration point of its kind at "
                                         r"f = 300000000.0 Hz"):
        run_common(z_m, [missing, cals[1]])
    # two points of one kind at one frequency
    extra = calibration(kind_1, [(FREQS_F[0], first[0])])
    with pytest.raises(ValueError, match=r"port 0: more than one calibration point of its kind "
                                         r"at f = 100000000.0 Hz"):
        run_common(z_m, cals + [extra])
    # stack by value (I1)
    other = tl.Stack([layer(1.0001), layer(1.0)], [1.0], "pec", "halfspace", z_bottom=0.0)
    equal = tl.Stack([layer(1.0), layer(1.0)], [1.0], "pec", "halfspace", z_bottom=0.0)
    assert D.feed_kind(FEED_1, other, 3e8, k_l=K_L_F) == kind_1
    with pytest.raises(ValueError, match="port 0: a calibration of its kind .* was made on "
                                         "another stack"):
        run_common(z_m, [calibration(kind_1, list(zip(FREQS_F, first)), stack=other), cals[1]])
    rebuilt = run_common(z_m, [calibration(kind_1, list(zip(FREQS_F, first)), stack=equal),
                               cals[1]])
    assert mrel(rebuilt.z_d[0], z_d[0]) <= REL_T2
    # solver settings (Q287 (a))
    settings_bad = [
        ({"k_l": K_L_F, "table_options": {"tau_tab": 1e-4}}, {}),
        ({"k_l": K_L_F}, {"table_options": {"tau_tab": 1e-4}}),
        ({"k_l": K_L_F, "orders": {"n_f": 6}}, {}),
        ({"k_l": K_L_F, "z_s": 0.01 + 0j}, {}),
        ({"k_l": K_L_F}, {"z_s": 0.01}),
    ]
    for cal_settings, deembed_settings in settings_bad:
        cal = calibration(kind_1, list(zip(FREQS_F, first)), settings=cal_settings)
        with pytest.raises(ValueError, match="port 0: a calibration of its kind .* other solver "
                                             "settings"):
            run_common(z_m, [cal, cals[1]], **deembed_settings)
    same = calibration(kind_1, list(zip(FREQS_F, first)),
                       settings={"table_options": {"tau_tab": 1e-4}, "z_s": 0.01 + 0j})
    cal_2 = calibration(kind_2, list(zip(FREQS_F, boxes[kind_2])),
                        settings={"table_options": {"tau_tab": 1e-4}, "z_s": 0.01 + 0j})
    accepted = run_common(z_m, [same, cal_2], table_options={"tau_tab": 1e-4}, z_s=0.01)
    assert accepted.settings == {"k_l": K_L_F, "table_options": {"tau_tab": 1e-4},
                                 "z_s": 0.01 + 0j}
    # feeds vs ports (I9)
    port_s = FilamentPort(1.0, 2.0, Z_P, 0.0, s=0.3)
    with pytest.raises(ValueError, match=r"feeds\[0\].port is not ports\[0\]"):
        run_common(z_m, cals, port_list=(port_s, PORT_2, PORT_3))
    with pytest.raises(ValueError, match=r"feeds\[0\].port is not ports\[0\]"):
        run_common(z_m, cals, feeds=(FEED_2, FEED_1, None))
    # f_max (N7): own sweep, port 1 without length_cells
    feed_n = FeedLine(PORT_1, "+x", 1.0, 2, 0.25)
    ratio_cal = D.C_0 / (5e7 * 1.25)
    ratio_run = D.C_0 / (4e7 * 1.25)
    assert math.floor(ratio_cal) == 4 and abs(ratio_run - round(ratio_run)) > 1e-3
    n_run = math.floor(ratio_run)
    assert n_run == 5
    kind_cal = kind_f(feed_n, 5e7)
    assert kind_cal.length_cells == 4
    cal_n = calibration(kind_cal, [(1e7, first[0])], f_max=5e7)
    mesh_n = D.feed_line_cells(feed_n, n_run).cells
    z_one = np.array([[[30.0 + 5.0j]]])
    run = dict(cells=mesh_n, port_list=(PORT_1,), feeds=(feed_n,), freqs=(1e7,))
    with pytest.raises(ValueError, match=r"port 0: no calibration point of its kind at "
                                         r"f = 10000000.0 Hz \(kind .*length_cells=5"):
        run_common(z_one, [cal_n], **run, f_max=4e7)
    same_f_max = run_common(z_one, [cal_n], **run, f_max=5e7)
    assert same_f_max.kinds == (kind_cal,)
    # two calibrations of one kind with disjoint frequencies
    split = [calibration(kind_1, [(FREQS_F[0], first[0])]),
             calibration(kind_1, list(zip(FREQS_F[1:], first[1:]))), cals[1]]
    result = run_common(z_m, split)
    worst = max(mrel(result.z_d[i], z_d[i]) for i in range(3))
    assert worst <= REL_T2
    log("test_AK_005f_matching", "refusals and accepted", ratio_cal=ratio_cal,
        ratio_run=ratio_run, split_mrel=worst)


def test_AK_005f_feed_line_check():
    """T8, a.4, I9: feed lines built by feed_line_cells accepted in all four directions;
    refused: Delta/2 cells, a missing row, a missing cell across, a feed area that differs;
    reported: a gap at the plane ("not continued", N6). WP-09a-1 Sec. 6.3 item 3 (PE T8:
    coordinates compared exactly, on the circuit mesh's grid): a feed line shifted by one grid
    unit away from the circuit (every x of port 2's line plus 1 / mom.GRID) refused; shifted by
    one ulp (spec issue WP-07e-1b-1, see the module docstring) accepted, the grid absorbs it."""
    z_m, z_d, cals, boxes = common_case()
    pattern = "is not in the mesh as feed_line_cells builds it"
    # four directions, one port each, a continuation row beyond the plane
    for direction in ("+x", "-x", "+y", "-y"):
        feed = FeedLine(PORT_1, direction, 1.0, 2, 0.25, length_cells=2)
        line = D.feed_line_cells(feed, 2)
        beyond = D.feed_line_cells(feed, 3).cells[-2:]
        mesh = mom.Mesh(line.cells + beyond)
        assert D.check_feed_line(mesh, feed, 2) is None
        cal = calibration(kind_f(feed), [(f, boxes[kind_f(FEED_1)][i])
                                         for i, f in enumerate(FREQS_F)])
        got = D.deembed(z_m[:, :1, :1], FREQS_F, mesh, [PORT_1], [feed], [cal], STACK_F,
                        f_max=3e8, k_l=K_L_F)
        assert got.reported == ()
    # Delta/2 cells on port 2's line
    halves = []
    for c in D.feed_line_cells(FEED_2, 3).cells:
        middle = (c[0] + c[2]) / 2
        halves += [(c[0], c[1], middle, c[3], c[4]), (middle, c[1], c[2], c[3], c[4])]
    refused = {
        "half cells": D.feed_line_cells(FEED_1, 2).cells + CIRCUIT + tuple(halves),
        "missing row": D.feed_line_cells(FEED_1, 2).cells[2:] + CIRCUIT
        + D.feed_line_cells(FEED_2, 3).cells,
        "missing cell across": D.feed_line_cells(FEED_1, 2).cells[:3] + CIRCUIT
        + D.feed_line_cells(FEED_2, 3).cells,
    }
    unit = 1 / mom.GRID
    shifted = tuple((c[0] + unit, c[1], c[2] + unit, c[3], c[4])
                    for c in D.feed_line_cells(FEED_2, 3).cells)
    refused["one grid unit towards +x"] = D.feed_line_cells(FEED_1, 2).cells + CIRCUIT + shifted
    for name, cells in refused.items():
        mesh = mom.Mesh(cells)
        R.record_invariants(mesh)
        feed = FEED_2 if name in ("half cells", "one grid unit towards +x") else FEED_1
        with pytest.raises(ValueError, match=pattern):
            D.check_feed_line(mesh, feed, 3 if feed is FEED_2 else 2)
        # D113 (WP-07c-07e-fix 4.1.2, 4.2.16): deembed prefixes "port <p>: ", p 0-based
        index = 1 if feed is FEED_2 else 0
        with pytest.raises(ValueError, match=f"^port {index}: feed line of the port at .*"
                                             + pattern):
            run_common(z_m, cals, cells=cells)
    # one ulp towards +x: on the grid the cells are those of feed_line_cells (accepted)
    ulp = tuple((math.nextafter(c[0], math.inf), c[1], math.nextafter(c[2], math.inf), c[3],
                 c[4]) for c in D.feed_line_cells(FEED_2, 3).cells)
    ulp_mesh = mom.Mesh(D.feed_line_cells(FEED_1, 2).cells + CIRCUIT + ulp)
    assert D.check_feed_line(ulp_mesh, FEED_2, 3) is None
    R.record_invariants(ulp_mesh)
    # a feed area that differs: s = 0.6 (4 cells in the standard) and an extra cell behind the
    # line end
    port_s = FilamentPort(1.0, 2.0, Z_P, 0.0, s=0.6)
    feed_s = FeedLine(port_s, "+x", 1.0, 2, 0.25, length_cells=2)
    kind_s = kind_f(feed_s)
    standard = D.standard_mesh(kind_s)
    standard_area = ports._feed_area(standard.mesh, standard.ports[0])[0]
    assert len(standard_area) == 4
    cal_s = calibration(kind_s, list(zip(FREQS_F, boxes[kind_f(FEED_1)])), feed_cells=4)
    behind = ((0.625, 2.0, 0.875, 2.5, Z_P),)
    with pytest.raises(ValueError, match=r"port 0: the circuit's feed area .* differs from the "
                                         r"standard's"):
        run_common(z_m, [cal_s, cals[1]], cells=common_cells(feed_1=feed_s) + behind,
                   port_list=(port_s, PORT_2, PORT_3), feeds=(feed_s, FEED_2, None))
    accepted = run_common(z_m, [cal_s, cals[1]], cells=common_cells(feed_1=feed_s),
                          port_list=(port_s, PORT_2, PORT_3), feeds=(feed_s, FEED_2, None))
    assert mrel(accepted.z_d[0], z_d[0]) <= REL_T2
    # the standard's count but not a subset (WP-07c-07e-fix 4.2.14): N = 1 (length_cells, k_l
    # = 0.25 so that N_min = 1), s = 0.6: the standard's feed area is 4 cells (its two rows);
    # the circuit's is 4 cells too, but 2 of them lie beyond port 1's plane (x = 1.125)
    feed_one = FeedLine(port_s, "+x", 1.0, 2, 0.25, length_cells=1)
    kind_one = D.feed_kind(feed_one, STACK_F, 3e8, k_l=0.25)
    assert kind_one.length_cells == 1
    standard_one = D.standard_mesh(kind_one)
    count_one = len(ports._feed_area(standard_one.mesh, standard_one.ports[0])[0])
    assert count_one == 4
    cells_one = (D.feed_line_cells(feed_one, 1).cells
                 + tuple((x, y0, x + 0.25, y1, Z_P) for x in (1.125, 1.375, 1.625, 1.875, 2.125)
                         for y0, y1 in ROWS_ACROSS)
                 + D.feed_line_cells(FEED_2, 3).cells)
    area_one = ports._feed_area(mom.Mesh(cells_one), port_s)[0]
    line_one = {mom.Mesh(cells_one).cells.index(c) for c in D.feed_line_cells(feed_one, 1).cells}
    assert len(area_one) == count_one and not set(area_one) <= line_one
    cal_one = calibration(kind_one, list(zip(FREQS_F, boxes[kind_f(FEED_1)])),
                          feed_cells=count_one)
    with pytest.raises(ValueError, match=r"port 0: the circuit's feed area .* differs from the "
                                         r"standard's"):
        run_common(z_m, [cal_one, cals[1]], cells=cells_one, port_list=(port_s, PORT_2, PORT_3),
                   feeds=(feed_one, FEED_2, None), k_l=0.25)
    # not continued: a gap at port 1's plane (the circuit's first column removed)
    gap = run_common(z_m, cals, cells=common_cells(circuit=CIRCUIT[2:]))
    assert gap.reported == ("port 0: feed line not continued beyond the reference plane",)
    log("test_AK_005f_feed_line_check", "a.4", refused=list(refused), standard_area=standard_area,
        gap_reported=gap.reported, ulp_accepted=True)


FEED_3 = FeedLine(PORT_1, "+x", 1.0, 3, 0.25, length_cells=2)
"""WP-09a-1 Sec. 6.2 h: 3 cells across, so that the feed line differs between the grids (v
boundaries 1.5, 1.875, 2.125, 2.5 on the 1/8 grid; 1.5, 1.833333333, 2.166666667, 2.5 on
GRID)."""


def test_AK_005f_grid(monkeypatch):
    """WP-09a-1 Sec. 6.2 h (AK-005f amended oracle, Q299 (a)): the calibration grid compared
    with mesh.grid (absent key = GRID) in both directions before deembed_z, "grid" in
    Deembedding.settings only when not GRID; on a grid-8 circuit whose feed line differs
    between the grids, check_feed_line, coupling_report and the planes on mesh.grid; the
    coupling band not on the grid (d_c_factor 1.07 and 1.2); Z_D recovered (mrel <= REL_T2)."""
    calls = counted(monkeypatch, D, "deembed_z")
    z_m, z_d, cals, boxes = common_case()
    kinds = (kind_f(FEED_1), kind_f(FEED_2))
    on_8 = [calibration(kind, list(zip(FREQS_F, boxes[kind])), settings={"k_l": K_L_F, "grid": 8})
            for kind in kinds]
    with pytest.raises(ValueError, match=r"^port 0: .* on the grid 8 .* the circuit mesh is on "
                                         r"the grid 1000000000"):
        run_common(z_m, on_8)
    assert calls == []
    mesh_8 = mom.Mesh(common_cells(), grid=8)
    options = {"f_max": 3e8, "k_l": K_L_F}
    port_list, feeds = [PORT_1, PORT_2, PORT_3], [FEED_1, FEED_2, None]
    accepted = D.deembed(z_m, FREQS_F, mesh_8, port_list, feeds, on_8, STACK_F, **options)
    assert accepted.settings == {"k_l": K_L_F, "grid": 8}
    assert accepted.planes[0] == D.feed_line_cells(FEED_1, 2, grid=8)
    assert max(mrel(accepted.z_d[i], z_d[i]) for i in range(len(FREQS_F))) <= REL_T2
    plain = run_common(z_m, cals)
    assert "grid" not in plain.settings
    calls.clear()
    with pytest.raises(ValueError, match=r"^port 0: .* on the grid 1000000000 .* the circuit "
                                         r"mesh is on the grid 8"):
        D.deembed(z_m, FREQS_F, mesh_8, port_list, feeds, cals, STACK_F, **options)
    assert calls == []
    meshes = [mesh_8]
    # grids that differ: 3 cells across
    line_3 = D.feed_line_cells(FEED_3, 2, grid=8)
    v_eight = (1.5, 1.875, 2.125, 2.5)
    assert {c[1] for c in line_3.cells} | {c[3] for c in line_3.cells} == set(v_eight)
    beyond_3 = tuple((1.375, v_eight[j], 1.625, v_eight[j + 1], Z_P) for j in range(3))
    strip_8 = mom.Mesh(line_3.cells, grid=8)
    assert D.check_feed_line(strip_8, FEED_3, 2) is None
    assert D.coupling_report(strip_8, FEED_3, 2) == ((), 3.0)
    strip_default = mom.Mesh(line_3.cells)
    with pytest.raises(ValueError, match="is not in the mesh as feed_line_cells builds it"):
        D.check_feed_line(strip_default, FEED_3, 2)
    # the coupling band is not snapped: v_hi = 2.0 + (0.5 + 1.07) = 3.5700000000000003 <
    # 3.625 (snapped to the 1/8 grid it would be 3.625 and report cell 6)
    apart = mom.Mesh(line_3.cells + ((0.875, 3.625, 1.125, 3.75, Z_P),), grid=8)
    assert 2.0 + (0.5 + 1.07) == 3.5700000000000003
    assert D.coupling_report(apart, FEED_3, 2, d_c_factor=1.07) == ((), 1.07)
    assert D.coupling_report(apart, FEED_3, 2, d_c_factor=1.2) == ((6,), 1.2)
    # deembed on the grid-8 circuit, one port, one calibration of kind_f(FEED_3)
    circuit_3 = mom.Mesh(line_3.cells + beyond_3, grid=8)
    rng = np.random.default_rng(SEED + 1)
    boxes_3 = [random_box(rng) for _ in FREQS_F]
    z_d_3 = np.array([normal(rng, (1, 1)) for _ in FREQS_F])
    z_m_3 = np.array([embed(z_d_3[i], [boxes_3[i]]) for i in range(len(FREQS_F))])
    cal_3 = calibration(kind_f(FEED_3), list(zip(FREQS_F, boxes_3)), feed_cells=1,
                        settings={"k_l": K_L_F, "grid": 8})
    result = D.deembed(z_m_3, FREQS_F, circuit_3, [PORT_1], [FEED_3], [cal_3], STACK_F,
                       **options)
    worst = max(mrel(result.z_d[i], z_d_3[i]) for i in range(len(FREQS_F)))
    assert worst <= REL_T2
    assert result.planes == (line_3,)
    assert result.coupling == ((),)
    assert result.reported == ()
    assert result.settings == {"k_l": K_L_F, "grid": 8}
    meshes += [strip_8, strip_default, apart, circuit_3]
    for mesh in meshes:
        R.record_invariants(mesh)
    log("test_AK_005f_grid", "grid 8", mrel=worst, tol=REL_T2, v_eight=v_eight,
        planes=(line_3.plane, line_3.end))


FEED_C = FeedLine(FilamentPort(0.0, 0.0, Z_P, 0.0), "+x", 1.0, 2, 0.25)
"""The feed line of the coupling cases: strip x in [-0.125, 0.875] (N = 4), plane 0.875."""
FEED_C_Y = FeedLine(FilamentPort(0.0, 0.0, Z_P, 0.0), "-y", 1.0, 2, 0.25)


def strip(x0, x1, y0, y1, z=Z_P, dx=0.25):
    """Cells of dx along x between x0 and x1, one cell across [y0, y1]."""
    count = round((x1 - x0) / dx)
    return tuple((x0 + k * dx, y0, x0 + (k + 1) * dx, y1, z) for k in range(count))


BLOCK = tuple((0.875 + 0.25 * i, -1.0 + 0.5 * j, 0.875 + 0.25 * (i + 1), -1.0 + 0.5 * (j + 1),
               Z_P) for i in range(4) for j in range(4))
"""The circuit conductor beyond the plane, cells 0.25 x 0.5, attached to the last feed row."""


def test_AK_005f_coupling():
    """a.5, D109, Q285 (a): d_c_factor = 1.0 (d_c = 1.0, band |v| <= 1.5); reported and not
    reported cells on hand-made meshes, one mesh per case; a "-y" feed line."""
    line = D.feed_line_cells(FEED_C, 4)
    assert line.plane == 0.875 and line.end == -0.125
    n_line = len(line.cells)
    cases = [
        ("strip inside +y", strip(0.125, 0.625, 1.4, 1.65), True),
        ("strip inside -y", strip(0.125, 0.625, -1.65, -1.4), True),
        ("strip touching", strip(0.125, 0.625, 1.5, 1.75), True),
        ("stub", ((0.375, 0.5, 0.625, 0.75, Z_P),), True),
        ("other level", ((0.375, -0.25, 0.625, 0.25, 0.7),), True),
        ("strip outside", strip(0.125, 0.625, 1.6, 1.85), False),
        ("block alone", BLOCK, False),
        ("separate beyond plane", ((1.0, 0.0, 1.25, 0.25, Z_P),), False),
        # the region is closed along the line (WP-07c-07e-fix 4.2.13): separate cells that
        # touch it only at u = end and only at u = plane
        ("separate touching at end", ((-0.375, 1.0, -0.125, 1.25, Z_P),), True),
        ("separate touching at plane", ((0.875, 1.0, 1.125, 1.25, Z_P),), True),
    ]
    for name, extra, reported in cases:
        mesh = mom.Mesh(line.cells + extra)
        got, d_c = D.coupling_report(mesh, FEED_C, 4, d_c_factor=1.0)
        assert d_c == 1.0
        expected = tuple(range(n_line, n_line + len(extra))) if reported else ()
        assert got == expected, name
        log("test_AK_005f_coupling", name, reported=got)
    back = (0.625, 0.5, 0.875, 1.0, Z_P)
    mesh = mom.Mesh(line.cells + BLOCK + (back,))
    got, _ = D.coupling_report(mesh, FEED_C, 4, d_c_factor=1.0)
    assert got == (n_line + len(BLOCK),)
    log("test_AK_005f_coupling", "block with a cell coming back", reported=got)
    line_y = D.feed_line_cells(FEED_C_Y, 4)
    for x0, reported in ((1.4, True), (1.6, False)):
        mesh = mom.Mesh(line_y.cells + ((x0, -0.5, x0 + 0.25, -0.25, Z_P),))
        got, _ = D.coupling_report(mesh, FEED_C_Y, 4, d_c_factor=1.0)
        assert got == ((len(line_y.cells),) if reported else ())
        log("test_AK_005f_coupling", f"-y line, cell at x0 = {x0}", reported=got)
    # z_g != 0 (WP-07c-07e-fix 4.2.11): pec bottom at z_g = 2.0, z_p = 2.5: h = 0.5 < W = 1.0,
    # d_c = 1.0 (z_p would give 2.5); a cell at |v| in [1.6, 1.85] lies outside the band
    # |v| <= 1.5 (inside |v| <= 3.0)
    feed_g = FeedLine(FilamentPort(0.0, 0.0, 2.5, 2.0), "+x", 1.0, 2, 0.25)
    line_g = D.feed_line_cells(feed_g, 4)
    mesh = mom.Mesh(line_g.cells + strip(0.125, 0.625, 1.6, 1.85, z=2.5))
    got, d_c = D.coupling_report(mesh, feed_g, 4, d_c_factor=1.0)
    assert d_c == 1.0
    assert got == ()
    log("test_AK_005f_coupling", "z_g = 2.0, z_p = 2.5", reported=got, d_c=d_c)


def test_AK_005f_checks(monkeypatch):
    """Every refusal of deembed (before deembed_z, counted: zero calls), check_feed_line and
    coupling_report of Sec. 4.4, each matched by a distinctive part of its message."""
    calls = counted(monkeypatch, D, "deembed_z")
    z_m, _, cals, _ = common_case()
    mesh = mom.Mesh(common_cells())
    good = dict(z=z_m, freqs=FREQS_F, mesh=mesh, ports=[PORT_1, PORT_2, PORT_3],
                feeds=[FEED_1, FEED_2, None], calibrations=cals, stack=STACK_F)
    options = {"f_max": 3e8, "k_l": K_L_F}
    bad_z = z_m.copy()
    bad_z[1, 0, 0] = math.nan
    deembed_bad = [
        ({"freqs": []}, {}, "^freqs must hold at least one frequency"),
        ({"freqs": (3e8, 2e8, 1e8)}, {}, "^freqs must be strictly increasing"),
        ({"ports": "abc"}, {}, "^ports must be a non-empty sequence of FilamentPort"),
        ({"ports": []}, {}, "^ports must be a non-empty sequence of FilamentPort"),
        ({"ports": [PORT_1, PORT_2, None]}, {}, r"^ports\[2\] must be a pymom.ports.FilamentPort"),
        ({"z": z_m[:, :2, :2]}, {}, r"^z must be a numeric array of shape \(3, 3, 3\)"),
        ({"z": z_m[:2]}, {}, r"^z must be a numeric array of shape \(3, 3, 3\)"),
        ({"z": bad_z}, {}, "^z must hold finite numbers"),
        ({"z": np.full((3, 3, 3), "a")}, {}, "^z must be a numeric array"),
        ({"feeds": [FEED_1, FEED_2]}, {}, "^feeds must be a sequence of M = 3 entries"),
        ({"feeds": None}, {}, "^feeds must be a sequence of M = 3 entries"),
        ({"feeds": [FEED_1, FEED_2, PORT_3]}, {}, r"^feeds\[2\] must be a pymom.deembed.FeedLine"),
        ({"feeds": [FEED_1, FEED_1, None]}, {}, r"^feeds\[1\].port is not ports\[1\]"),
        ({"calibrations": None}, {}, "^calibrations must be a sequence of Calibration"),
        ({"calibrations": cals + [None]}, {}, r"^calibrations\[2\] must be a "
                                              r"pymom.deembed.Calibration"),
        ({}, {"z0": 0.0}, "^z0 must be a finite real number > 0"),
        ({}, {"f_max": 2e8}, "is below the largest frequency"),
        ({}, {"k_l": 0.0}, "^k_l must be a finite real number > 0"),
        ({}, {"d_c_factor": -1.0}, "^d_c_factor must be a finite real number > 0"),
        ({}, {"table_options": "tau"}, "^table_options must be None or a dict"),
        ({}, {"orders": 4}, "^orders must be None or a dict"),
        ({}, {"z_s": [0.0, 0.0]}, "a per-cell z_s is refused"),
        ({}, {"z_s": -1.0}, "^z_s must have a real part >= 0"),
        ({"mesh": common_cells()}, {}, "^mesh must be a pymom.mom.Mesh"),
        ({"stack": None}, {}, "^stack must be a pymom.tl.Stack"),
        ({"mesh": mom.Mesh(common_cells()[1:])}, {}, "is not in the mesh as feed_line_cells "
                                                     "builds it"),
        ({"calibrations": cals[:1]}, {}, "port 1: no calibration point of its kind"),
    ]
    for change, extra, pattern in deembed_bad:
        args = {**good, **change}
        kwargs = {**options, **extra}
        with pytest.raises(ValueError, match=pattern):
            D.deembed(args["z"], args["freqs"], args["mesh"], args["ports"], args["feeds"],
                      args["calibrations"], args["stack"], **kwargs)
    assert calls == []
    feed_bad = [
        ((None, FEED_1, 2), "^mesh must be a pymom.mom.Mesh"),
        ((mesh, None, 2), "^feed must be a pymom.deembed.FeedLine"),
        ((mesh, FEED_1, 0), "^n_cells must be an integer >= 1"),
        ((mesh, FEED_1, 2.0), "^n_cells must be an integer >= 1"),
        ((mom.Mesh(common_cells()[1:]), FEED_1, 2),
         r"missing cell \(0.875, 1.5, 1.125, 2.0, 0.5\)"),
    ]
    for args, pattern in feed_bad:
        with pytest.raises(ValueError, match=pattern):
            D.check_feed_line(*args)
    assert D.check_feed_line(mesh, FEED_1, 2) is None
    for args, pattern in feed_bad[:4]:
        with pytest.raises(ValueError, match=pattern):
            D.coupling_report(*args)
    for bad in (0.0, -1.0, math.inf, True):
        with pytest.raises(ValueError, match="^d_c_factor must be a finite real number"):
            D.coupling_report(mesh, FEED_1, 2, d_c_factor=bad)
    log("test_AK_005f_checks", "refusals", deembed=len(deembed_bad), deembed_z_calls=len(calls))


def test_AK_005f_review_fixes():
    """Code-review fix round (2026-12-09): coupling_report refuses a feed line that is not in
    the mesh; deembed with no feed line needs no n_g (an anisotropic stack is accepted, Z_D =
    Z_M); the stack and settings comparison comes before the per-port geometry checks;
    feed_length with length_cells does not need lambda_g."""
    z_m, z_d, cals, _ = common_case()
    mesh = mom.Mesh(CIRCUIT)
    with pytest.raises(ValueError, match="is not in the mesh as feed_line_cells builds it"):
        D.coupling_report(mesh, FEED_1, 2)
    aniso = tl.Stack([tl.Layer(2.0, 3.0, 1.0, 1.0), layer(1.0)], [1.0], "pec", "halfspace",
                     z_bottom=0.0)
    plain = D.deembed(z_m[:, :1, :1], FREQS_F, mesh, [PORT_3], [None], [], aniso, f_max=3e8)
    assert np.array_equal(plain.z_d, z_m[:, :1, :1])
    other = tl.Stack([layer(1.0001), layer(1.0)], [1.0], "pec", "halfspace", z_bottom=0.0)
    cal_other = dataclasses.replace(cals[0], stack=other)
    missing_cell = D.feed_line_cells(FEED_1, 2).cells[:3] + CIRCUIT + D.feed_line_cells(
        FEED_2, 3).cells
    with pytest.raises(ValueError, match="was made on another stack"):
        run_common(z_m, [cal_other, cals[1]], cells=missing_cell)
    feed = FeedLine(FilamentPort(0.0, 0.0, 0.5e-3, 0.0), "+x", 1e-3, 1, 1e-3, length_cells=10)
    assert D.feed_length(feed, STACK_I, 1e-310, k_l=5) == 10
    log("test_AK_005f_review_fixes", "fix round", plain_equal=True)


def test_AK_005f_across():
    """WP-09b-2 (AK-005f, Q399, Q400): the offsets are part of the kind; other offsets, mirrored
    offsets, None against the equal offsets written out: different kinds, and `deembed` refuses
    the calibration of the other one; W stays the drawn width in `feed_length` and
    `coupling_report`."""
    given = {"none": None, "written": (-0.5, 0.0, 0.5), "other": (-0.5, 0.125, 0.5),
             "mirrored": (-0.5, -0.125, 0.5), "wider": (-0.5, 0.125, 0.625)}
    kinds = {}
    for name, across in given.items():
        kinds[name] = kind_f(dataclasses.replace(FEED_1, across=across))
        assert kinds[name].across == across
        assert kinds[name] == kind_f(dataclasses.replace(FEED_1, across=across))
    assert len(set(kinds.values())) == len(given)
    z_m, _, cals, boxes = common_case()
    points = list(zip(FREQS_F, boxes[kind_f(FEED_1)]))
    circuit = tuple((x, y0, x + 0.25, y1, Z_P) for x in (1.375, 1.625, 1.875, 2.125)
                    for y0, y1 in ((1.5, 2.125), (2.125, 2.5)))
    feed_1 = dataclasses.replace(FEED_1, across=given["other"])
    feed_2 = dataclasses.replace(FEED_2, across=given["other"])
    cells = common_cells(feed_1, feed_2, circuit)
    second = calibration(kind_f(feed_2), list(zip(FREQS_F, boxes[kind_f(FEED_2)])), feed_cells=1)

    def run(name):
        first = calibration(kinds[name], points, feed_cells=1)
        return run_common(z_m, [first, second], cells=cells, feeds=(feed_1, feed_2, None))

    result = run("other")
    assert result.kinds == (kinds["other"], kind_f(feed_2), None)
    assert np.array_equal(result.z_d, run_common(z_m, cals).z_d)  # the same boxes
    for name in ("none", "written", "mirrored", "wider"):
        with pytest.raises(ValueError, match="^port 0: no calibration point of its kind"):
            run(name)
    # the drawn width, not the outer offsets: k_l W / Delta = 0.5 * 1.0 / 0.25 = 2 (1.25: 3)
    wide = FeedLine(PORT_1, "+x", 1.0, 3, 0.25, across=ACROSS)
    assert D.feed_length(dataclasses.replace(wide, length_cells=2), STACK_F, 3e8, k_l=K_L_F) == 2
    # d_c = 3 max(0.5, 1.0) = 3, the band up to 2.0 + 0.5 + 3.0 = 5.5 (width 1.25: 6.375)
    far = ((1.0, 5.5, 1.25, 5.75, Z_P), (1.0, 5.875, 1.25, 6.125, Z_P))
    mesh = mom.Mesh(D.feed_line_cells(wide, 2).cells + far)
    assert D.coupling_report(mesh, wide, 2) == ((6,), 3.0)
    log("test_AK_005f_across", "kinds", kinds=len(kinds))


# ============================================================================ AK-005h


REL_BAND = 1.0e-12
"""Tolerance of the interpolation of boxes that are polynomials, relative to the largest modulus
of each entry.

Decision: D147
"""
BAND = (1e9, 3e9)
ENTRIES = ("a", "b", "c", "d")
SHIPPED = (5, 9, 17, 33)
"""The numbers of nodes of Sec. 4.6 item g 1, written out here."""


def t_of(f, band=BAND):
    """The band on -1 ... 1."""
    return (2 * f - band[0] - band[1]) / (band[1] - band[0])


def cheb(degree, t):
    return float(np.polynomial.Chebyshev.basis(degree)(t))


def nodes_by_hand(count, band=BAND):
    """x_j of Sec. 4.6 item g 1 with n = count - 1, coded here; the ends the band's own."""
    n = count - 1
    inner = [(band[0] + band[1]) / 2 - (band[1] - band[0]) / 2 * math.cos(math.pi * j / n)
             for j in range(1, n)]
    return [band[0], *inner, band[1]]


def grid_of(count, band=BAND):
    """`count` output frequencies, equally spaced, both ends of the band exactly."""
    inner = [band[0] + (band[1] - band[0]) * k / (count - 1) for k in range(1, count - 1)]
    return [band[0], *inner, band[1]]


def stub_calibrate(monkeypatch, entries_at):
    """Replace D.calibrate by a stub whose box at f is entries_at(f) = (a, b, c, d), with
    asymmetries that name the frequency; returns the list of calls (freqs, keywords)."""
    calls = []

    def fake(feed, stack, freqs, **kwargs):
        calls.append((tuple(freqs), dict(kwargs, feed=feed, stack=stack)))
        boxes = [ErrorBox(*(complex(v) for v in entries_at(f)), f, 2 * f) for f in freqs]
        f_max = max(freqs) if kwargs["f_max"] is None else kwargs["f_max"]
        cal = calibration(D.feed_kind(feed, stack, f_max, k_l=kwargs["k_l"]),
                          list(zip(freqs, boxes)), stack=stack, f_max=f_max)
        if kwargs["scale_check"]:
            cal = dataclasses.replace(cal, f_s=float(len(calls)), scale_error=0.5j,
                                      scale_reported=("scale check: x",))
        return cal

    monkeypatch.setattr(D, "calibrate", fake)
    return calls


def solved(calls):
    """All calibrated frequencies in the order of the calls."""
    return [f for freqs, _ in calls for f in freqs]


def band_error(got, entries_at, fs):
    """The largest error of got.box over fs, each entry relative to its largest modulus there."""
    exact = np.array([entries_at(f) for f in fs], dtype=complex)
    boxes = [got.box(f) for f in fs]
    found = np.array([[getattr(box, name) for name in ENTRIES] for box in boxes])
    scale = np.max(np.abs(exact), axis=0)
    return float(np.max(np.abs(found - exact) / np.where(scale == 0.0, 1.0, scale)))


def degree_four(t):
    return (1 + 0.3j * t - 0.2 * t**4, 40j * t + 3 * t**3, 1e-3 * (2 + 1j * t**4),
            0.7 - 0.4 * t**2 + 0.1j)


def with_t8(coefficient):
    """a = 1 + 0.8 t + coefficient T_8, its largest modulus 1.8 + coefficient at t = 1."""
    return lambda t: (1 + 0.8 * t + coefficient * cheb(8, t), *degree_four(t)[1:])


T_3 = -math.cos(3 * math.pi / 8)
"""The node j = 3 of 9."""


def zero_near_node(t):
    """b nearly 0 at the node t_3; c = 0 at every node."""
    return (1.1, (t - T_3 - 1e-3) * (1 + 0.3 * t) + 1e-5 * cheb(5, t), 0.0, 0.9 + 0.1j)


def resonance(t):
    """1 + 0.5 w^2 / ((t - 0.3)^2 + w^2), w = 0.05, in every entry."""
    q = 1 + 0.5 * 0.05**2 / ((t - 0.3)**2 + 0.05**2)
    return (q, 30j * q, 1e-3 * q, 0.8 * q)


def test_AK_005h_nodes(monkeypatch):
    """Sec. 4.6 g 1 to 3, F = 40: nested nodes, both ends included, nothing calibrated twice; delta
    by hand. T_8 is 1 at the 5 nodes and -1 at the 4 new ones, so delta = 2 |coefficient| /
    max|a|; T_5 = T_3 at the 5 nodes, |T_5 - T_3| = 2 sin(3 pi/8) at the new nodes next to the
    middle. The limit CAL_CHANGE from both sides: 2 c / (1.8 + c) = 1e-3 at c = 9.0045e-4, so
    c = 9.00e-4 (delta 9.995e-4) is taken at 9 nodes, c = 9.01e-4 (1.0006e-3) goes on to 17.
    (iv): against each value in place of the largest modulus delta would be 2e-2. At a
    node the calibrated box itself; between nodes the polynomial, asymmetries None."""
    largest_iv = (1 - T_3 - 1e-3) * 1.3 + 1e-5
    cases = [
        ("i", degree_four, 9, 0.0),
        ("ii", with_t8(2e-4), 9, 4e-4 / (1.8 + 2e-4)),
        ("iii", with_t8(0.2), 17, 0.0),
        ("just below the limit", with_t8(9.00e-4), 9, 1.8e-3 / (1.8 + 9.00e-4)),
        ("just above the limit", with_t8(9.01e-4), 17, 0.0),
        ("iv", zero_near_node, 9, 2e-5 * math.sin(3 * math.pi / 8) / largest_iv),
    ]
    assert 0.999e-3 < 2 * 9.00e-4 / (1.8 + 9.00e-4) < 1e-3 < 2 * 9.01e-4 / (1.8 + 9.01e-4)
    freqs = grid_of(40)
    between = freqs + [(x + y) / 2 for x, y in zip(freqs, freqs[1:])]
    for name, shape, count, delta in cases:
        def entries_at(f):
            return shape(t_of(f))

        calls = stub_calibrate(monkeypatch, entries_at)
        got = D.calibrate_band(FEED_1, STACK_F, freqs, k_l=K_L_F)
        assert isinstance(got, D.BandCalibration) and isinstance(got.points, Calibration)
        nodes = nodes_by_hand(count)
        assert [point.freq for point in got.points.points] == nodes, name
        assert len(solved(calls)) == count and sorted(solved(calls)) == nodes, name
        # nested: the first call has the 5 nodes, each further one those with odd j
        assert [len(fs) for fs, _ in calls] == {9: [5, 4], 17: [5, 4, 8]}[count]
        for (fs, _), size in zip(calls[1:], SHIPPED[1:]):
            assert list(fs) == nodes_by_hand(size)[1::2]
        assert got.direct is False and got.band == BAND
        assert abs(got.change - delta) <= REL_BAND, name
        for point in got.points.points:
            assert got.box(point.freq) is point.box
            assert point.box.asymmetry_z == point.freq
        error = band_error(got, entries_at, between)
        assert error <= REL_BAND, name
        inside = got.box(between[-1])
        assert inside.asymmetry_z is None and inside.asymmetry_i is None
        log("test_AK_005h_nodes", name, nodes=count, change=got.change, by_hand=delta,
            error=error, tol=REL_BAND)
    # the settings of D146
    assert D.CAL_NODES == SHIPPED and D.CAL_CHANGE == 1e-3


def test_AK_005h_ends(monkeypatch):
    """Sec. 4.6 g 1: x_0 and x_n are the first and the last output frequency themselves, at 9 and
    17 nodes."""
    band = (0.4e9, 4.1 * 1e9)
    freqs = grid_of(40, band)
    for shape, count in ((degree_four, 9), (with_t8(0.2), 17)):
        calls = stub_calibrate(monkeypatch, lambda f: shape(t_of(f, band)))
        got = D.calibrate_band(FEED_1, STACK_F, freqs, k_l=K_L_F)
        found = [point.freq for point in got.points.points]
        assert len(found) == count
        assert found[0] == freqs[0] and found[-1] == freqs[-1]
        assert got.band == (freqs[0], freqs[-1])
        assert calls[0][0][0] == freqs[0] and calls[0][0][-1] == freqs[-1]
        for f in (freqs[0], freqs[-1]):
            assert got.box(f).asymmetry_z == f
    log("test_AK_005h_ends", "0.4e9 to 4.1*1e9", band=got.band)


def test_AK_005h_direct_rule(monkeypatch):
    """Sec. 4.6 g 4: at most 9 output frequencies are calibrated directly in one call; after a
    failed doubling whose next set would have at least F nodes too, the nodes among the output
    frequencies reused, the others dropped (F 12: 9 + 10; F 11, whose middle is the middle node:
    9 + 8; F 17: direct, F 18: 17 nodes); 33 nodes without convergence: ValueError with delta (by
    scipy's barycentric formula) and the band, also with the resonance in one of a, b, c, d only
    (item g 3: the change is judged per entry)."""
    def smooth(f):
        return degree_four(t_of(f))

    def fails_once(f):
        return with_t8(0.2)(t_of(f))

    def resonant(f):
        return resonance(t_of(f))

    for count in (1, 2, 5, 9):
        freqs = [2e9] if count == 1 else grid_of(count)
        calls = stub_calibrate(monkeypatch, resonant)
        got = D.calibrate_band(FEED_1, STACK_F, freqs, k_l=K_L_F)
        assert [fs for fs, _ in calls] == [tuple(freqs)]
        assert got.direct is True and got.change is None
        assert got.band == (freqs[0], freqs[-1])
        assert [point.freq for point in got.points.points] == freqs
    calls = stub_calibrate(monkeypatch, smooth)
    assert D.calibrate_band(FEED_1, STACK_F, grid_of(10), k_l=K_L_F).direct is False
    assert len(solved(calls)) == 9

    for count, entries_at, sizes in ((12, fails_once, [5, 4, 10]), (11, fails_once, [5, 4, 8]),
                                     (17, fails_once, [5, 4, 14]),
                                     (20, resonant, [5, 4, 8, 18])):
        freqs = grid_of(count)
        calls = stub_calibrate(monkeypatch, entries_at)
        got = D.calibrate_band(FEED_1, STACK_F, freqs, k_l=K_L_F)
        assert [len(fs) for fs, _ in calls] == sizes, count
        assert len(set(solved(calls))) == sum(sizes)  # nothing twice
        assert got.direct is True and got.change is None and got.band == BAND
        assert [point.freq for point in got.points.points] == freqs
        for f in freqs:
            box = got.box(f)
            assert box.asymmetry_z == f
            assert tuple(getattr(box, name) for name in ENTRIES) == entries_at(f)
        # between two output frequencies, also at a node that was dropped
        for f in ((freqs[3] + freqs[4]) / 2, nodes_by_hand(9)[1]):
            with pytest.raises(ValueError, match="is not one of the calibrated frequencies"):
                got.box(f)
        log("test_AK_005h_direct_rule", f"F {count}", calls=sizes)
    calls = stub_calibrate(monkeypatch, fails_once)
    got = D.calibrate_band(FEED_1, STACK_F, grid_of(18), k_l=K_L_F)
    assert got.direct is False and [len(fs) for fs, _ in calls] == [5, 4, 8]

    calls = stub_calibrate(monkeypatch, resonant)
    with pytest.raises(ValueError, match="at 33 calibration nodes") as caught:
        D.calibrate_band(FEED_1, STACK_F, grid_of(40), k_l=K_L_F)
    assert [len(fs) for fs, _ in calls] == [5, 4, 8, 16]
    nodes = np.array(nodes_by_hand(33))
    values = np.array([resonant(f)[0] for f in nodes])
    old = BarycentricInterpolator(t_of(nodes[0::2]), values[0::2])(t_of(nodes[1::2]))
    delta = float(np.max(np.abs(old - values[1::2])) / np.max(values))
    message = str(caught.value)
    assert f"by {delta:.3g} (relative" in message
    assert f"band {BAND[0]!r} to {BAND[1]!r} Hz" in message
    log("test_AK_005h_direct_rule", "resonance, F 40", change=delta, message=message)

    for k, name in enumerate(ENTRIES):
        def one_resonant(f):
            entries = list(smooth(f))
            entries[k] = resonant(f)[k]
            return tuple(entries)

        calls = stub_calibrate(monkeypatch, one_resonant)
        with pytest.raises(ValueError, match=f"changes by {delta:.3g} .*at 33 calibration nodes"):
            D.calibrate_band(FEED_1, STACK_F, grid_of(40), k_l=K_L_F)
        assert [len(fs) for fs, _ in calls] == [5, 4, 8, 16], name


def test_AK_005h_passed_on(monkeypatch):
    """Every call of calibrate gets the feed, the stack, the same f_max (f_F when None) and the
    other arguments; scale_check in the first call only, whose scale fields the result keeps.
    Three calls to 17 nodes, the direct result after a given-up doubling, the direct result."""
    feed = dataclasses.replace(FEED_1, length_cells=None)
    given = {"k_l": 0.75, "table_options": {"tau_tab": 1e-4}, "orders": {"n_f": 6}, "z_s": 0.01,
             "grid": 2000, "engine": "python"}
    for count, sizes in ((40, [5, 4, 8]), (12, [5, 4, 10]), (6, [6])):
        for f_max, expected in ((None, BAND[1]), (4e9, 4e9)):
            calls = stub_calibrate(monkeypatch, lambda f: with_t8(0.2)(t_of(f)))
            got = D.calibrate_band(feed, STACK_F, grid_of(count), f_max=f_max, **given)
            assert [len(fs) for fs, _ in calls] == sizes
            for n, (_, kwargs) in enumerate(calls):
                assert kwargs == {**given, "f_max": expected, "scale_check": n == 0,
                                  "feed": feed, "stack": STACK_F}
            assert got.points.f_max == expected
            assert got.points.f_s == 1.0 and got.points.scale_error == 0.5j
            assert got.points.scale_reported == ("scale check: x",)
    calls = stub_calibrate(monkeypatch, lambda f: degree_four(t_of(f)))
    D.calibrate_band(feed, STACK_F, grid_of(40))
    assert all(kwargs == {"f_max": BAND[1], "k_l": D.K_L, "table_options": None, "orders": None,
                          "z_s": 0, "grid": mom.GRID, "engine": "auto", "scale_check": n == 0,
                          "feed": feed, "stack": STACK_F} for n, (_, kwargs) in enumerate(calls))
    log("test_AK_005h_passed_on", "all arguments", cases=7)


BAND_F = (FREQS_F[0], FREQS_F[-1])
FREQS_BAND = (1e8, 1.7e8, 2.9e8, 3e8)
"""Frequencies of the circuit: both ends of the band and two between its nodes."""


def band_case(monkeypatch):
    """The circuit of `common_case` at FREQS_BAND with boxes that are polynomials of degree 4 in f:
    (z_m, z_d, [band calibration per kind], calibrate as `calibration` builds it)."""
    def first(f):
        t = t_of(f, BAND_F)
        return (1 + 0.3j * t - 0.2 * t**4, 0.8j + 0.4 * t**3, 0.5 + 0.2j * t, 0.7 - 0.4 * t**2)

    def second(f):
        t = t_of(f, BAND_F)
        return (0.6 + 0.2j * t**3, 0.5 * t - 0.4j, 0.3j + 0.1 * t**4, 1.2 + 0.1j * t**2)

    bands = []
    for feed, entries_at in ((FEED_1, first), (FEED_2, second)):
        stub_calibrate(monkeypatch, entries_at)
        bands.append(D.calibrate_band(feed, STACK_F, grid_of(40, BAND_F), k_l=K_L_F))
    rng = np.random.default_rng(SEED + 2)
    identity = ErrorBox(1 + 0j, 0j, 0j, 1 + 0j, None, None)
    z_m, z_d = [], []
    for f in FREQS_BAND:
        g = normal(rng, (3, 3))
        z_d.append(g + g.T)
        boxes = [ErrorBox(*(complex(v) for v in at(f)), None, None) for at in (first, second)]
        z_m.append(embed(z_d[-1], [*boxes, identity]))

    def plain(which, freqs):
        feed, entries_at = ((FEED_1, first), (FEED_2, second))[which]
        return calibration(kind_f(feed), [(f, ErrorBox(*(complex(v) for v in entries_at(f)), None,
                                                       None)) for f in freqs])

    return np.array(z_m), np.array(z_d), bands, plain


def test_AK_005h_deembed(monkeypatch):
    """`deembed` with interpolated boxes, both ends of the band included: Z_D of the embedded
    circuit (mrel 1e-12); a `BandCalibration` beside a `Calibration`; a direct one serves the
    frequencies of its points; a band beside a calibration below it. Two direct ones of one kind
    whose bands overlap and whose frequencies interleave cover the list together, each frequency
    by the one that has it; a frequency that both have is refused."""
    z_m, z_d, bands, plain = band_case(monkeypatch)
    direct = D.BandCalibration(plain(1, FREQS_BAND), BAND_F, None, True)
    below = 0.9e8
    for name, cals in (("bands", bands), ("band and calibration", [bands[0], plain(1, FREQS_BAND)]),
                       ("band and direct", [bands[0], direct]),
                       ("band and points below", [plain(0, [below]), *bands])):
        result = run_common(z_m, cals, freqs=FREQS_BAND)
        worst = max(mrel(result.z_d[i], z_d[i]) for i in range(len(FREQS_BAND)))
        assert worst <= REL_BAND, name
        log("test_AK_005h_deembed", name, mrel=worst, tol=REL_BAND)
    assert result.kinds == (kind_f(FEED_1), kind_f(FEED_2), None)

    def direct_at(*freqs):
        return D.BandCalibration(plain(0, freqs), (freqs[0], freqs[-1]), None, True)

    f_1, f_2, f_3, f_4 = FREQS_BAND
    for pair in ([direct_at(f_1, f_3), direct_at(f_2, f_4)],
                 [direct_at(f_2, f_4), direct_at(f_1, f_3)]):
        result = run_common(z_m, [*pair, bands[1]], freqs=FREQS_BAND)
        worst = max(mrel(result.z_d[i], z_d[i]) for i in range(len(FREQS_BAND)))
        assert worst <= REL_BAND
        log("test_AK_005h_deembed", "two direct, interleaved", mrel=worst, tol=REL_BAND)
    with pytest.raises(ValueError, match="^port 0: more than one calibration point of its kind "
                                         f"at f = {f_3!r} Hz"):
        run_common(z_m, [direct_at(f_1, f_3), direct_at(f_2, f_3, f_4), bands[1]],
                   freqs=FREQS_BAND)


def test_AK_005h_refused(monkeypatch):
    """No extrapolation, by `box` and by `deembed`; the argument of `box`; stack, options and grid
    of a band compared as those of a calibration; a frequency covered twice; a direct one between
    its points; the type message; the refusals of `freqs` before any calibration, the others by
    `calibrate` before any table; a band too narrow for the nodes."""
    z_m, _, bands, plain = band_case(monkeypatch)
    band = bands[0]
    f_1, f_last = BAND_F
    for f in (math.nextafter(f_1, 0.0), math.nextafter(f_last, math.inf), 0.5e8, 1e9):
        with pytest.raises(ValueError, match="is outside the calibrated band"):
            band.box(f)
        low_or_high = (f, 2e8) if f < f_1 else (2e8, f)
        with pytest.raises(ValueError, match="^port 0: no calibration point of its kind at f = "):
            run_common(z_m[:2], bands, freqs=low_or_high, f_max=2e9)
    for bad in (0.0, -1e8, math.nan, math.inf, True, "1e8", None, 1e8 + 0j, [1e8]):
        with pytest.raises(ValueError, match="^f must be a finite real number"):
            band.box(bad)

    other = tl.Stack([layer(1.0001), layer(1.0)], [1.0], "pec", "halfspace", z_bottom=0.0)
    changed = [
        (dict(stack=other), "^port 0: a calibration of its kind .* on another stack"),
        (dict(settings={"table_options": {"tau_tab": 1e-4}}), "^port 0: .* other solver settings"),
        (dict(settings={"orders": {"n_f": 6}}), "^port 0: .* other solver settings"),
        (dict(settings={"z_s": 0.01 + 0j}), "^port 0: .* other solver settings"),
        (dict(settings={"grid": 8}), "^port 0: .* was made on the grid 8 "),
        (dict(feed_cells=3), "^port 0: the circuit's feed area .* differs from the standard's"),
    ]
    for change, pattern in changed:
        wrong = dataclasses.replace(band, points=dataclasses.replace(band.points, **change))
        with pytest.raises(ValueError, match=pattern):
            run_common(z_m, [wrong, bands[1]], freqs=FREQS_BAND)

    # covered twice: by a point between the nodes, by a band that meets this one at its end
    touching = dataclasses.replace(band, points=dataclasses.replace(
        band.points, points=tuple(dataclasses.replace(point, freq=point.freq + (f_last - f_1))
                                  for point in band.points.points)),
                                   band=(f_last, 2 * f_last - f_1))
    direct = D.BandCalibration(plain(0, FREQS_BAND[1:]), (FREQS_BAND[1], f_last), None, True)
    for extra, f in ((plain(0, [1.7e8]), 1.7e8), (touching, f_last), (band, f_1),
                     (direct, 1.7e8)):
        with pytest.raises(ValueError, match="^port 0: more than one calibration point of its "
                                             f"kind at f = {f!r} Hz"):
            run_common(z_m, [*bands, extra], freqs=FREQS_BAND)
    with pytest.raises(ValueError, match="^port 0: no calibration point of its kind at f = "
                                         "100000000.0 Hz"):
        run_common(z_m, [direct, bands[1]], freqs=FREQS_BAND)
    for wrong in (None, [bands[0], None]):
        with pytest.raises(ValueError, match="Calibration or BandCalibration, got"):
            run_common(z_m, wrong, freqs=FREQS_BAND)

    calls = stub_calibrate(monkeypatch, lambda f: degree_four(0.0))
    for freqs, pattern in (([], "^freqs must hold at least one"), (None, "^freqs must be a sequ"),
                           ([2e8, 1e8], "^freqs must be strictly increasing"),
                           ([1e8, 1e8], "^freqs must be strictly increasing"),
                           ([1e8, math.inf], r"^freqs\[1\] must be a finite")):
        with pytest.raises(ValueError, match=pattern):
            D.calibrate_band(FEED_1, STACK_F, freqs, k_l=K_L_F)
    assert calls == []
    narrow = [1e9]
    while len(narrow) < 10:
        narrow.append(math.nextafter(narrow[-1], math.inf))
    with pytest.raises(ValueError, match="too narrow for . different nodes"):
        D.calibrate_band(FEED_1, STACK_F, narrow, k_l=K_L_F)
    log("test_AK_005h_refused", "refusals", stack_settings=len(changed))


def test_AK_005h_calibrate_refuses(monkeypatch):
    """The refusals of `calibrate` arrive, before any table, for the direct and the interpolated
    route."""
    tables_made = counted(monkeypatch, mom, "mesh_kernels")
    cases = [({"f_max": 2e8}, "is below the largest frequency"),
             ({"k_l": 0.0}, "^k_l must be a finite real number > 0"),
             ({"table_options": 1e-4}, "^table_options must be None or a dict"),
             ({"orders": [4]}, "^orders must be None or a dict"),
             ({"z_s": -1.0}, "^z_s must have a real part >= 0"),
             ({"grid": 0}, "^grid must be an integer")]
    for count in (3, 40):
        for change, pattern in cases:
            with pytest.raises(ValueError, match=pattern):
                D.calibrate_band(FEED_1, STACK_F, grid_of(count, BAND_F),
                                 **{"k_l": K_L_F, **change})
    assert tables_made == []
    log("test_AK_005h_calibrate_refuses", "refusals", cases=2 * len(cases))
