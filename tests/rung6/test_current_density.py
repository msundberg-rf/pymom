"""WP-V1: the surface current density J_s = sum_i alpha_i T_i from the solved coefficients
(AD-124a: `mom.current_density`, `mom.cell_currents`) and the field `PortImpedance.x`
(AD-153, Q257 (a)).

Oracles and tolerances: WP-V1 Sec. 6 and the register entry
AD-124a (rel 1e-13; the single rooftop and the comparison with `rooftop` rel 1e-14, WP-V1
Sec. 6). Every check prints "R6LOG {json}" with its measured error (run with -s, or -rP).

Independence (declared): `_single_rooftop`, `_cut_current` and `_normal_continuity` check
D36 (alpha_i is the current in A through the common edge), D42 (direction) and the zero normal
current on the conductor edge against the coefficients themselves; `_against_rooftop` compares
with the sum of `mom.rooftop` (AD-123's function; `current_density` does not call it).
The comparison `cell_currents` = `current_density` at the centroids is not independent (both
use `_density`); the rooftop, cut and continuity oracles are.
"From both cells": J_s is linear on a cell (mom-assembly.md Sec. 5.6 step 1), so the limit of
the normal component at an edge from inside one cell is the linear extrapolation 3 J(c) - 2 J(q)
of the cell's values at its centroid c and at the point q a quarter cell length from c away
from the edge.
"""

import dataclasses

import numpy as np
import pytest
import test_mom as M
import test_port_impedance as P

from pymom import mom, ports

REL_124A = 1.0e-13
"""AD-124a tolerance (register): cut current, normal continuity."""
REL_EXACT = 1.0e-14
"""WP-V1 Sec. 6: the single rooftop (D36) and the comparison with `rooftop`."""
REL_153X = 1.0e-13
"""WP-V1 Sec. 6: Z = Z_dir - B^T X reproduces z."""
SEED = 20261208
MM = 1.0e-3
log = M.log


def edges(sizes):
    """Cumulative coordinates 0, s_0, s_0 + s_1, ... (m) of a row of cell sizes (mm)."""
    out = [0.0]
    for s in sizes:
        out.append(out[-1] + s * MM)
    return out


def grid_mesh(widths, heights, z=0.0, x0=0.0):
    """Cells of a grid with column widths and row heights (mm) on level z, cell index
    iy * len(widths) + ix."""
    xs = [x0 + v for v in edges(widths)]
    ys = edges(heights)
    return [(xs[ix], ys[iy], xs[ix + 1], ys[iy + 1], z)
            for iy in range(len(heights)) for ix in range(len(widths))]


def random_alpha(rng, n):
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def axis_index(axis):
    return 0 if axis == "x" else 1


def limit_from(mesh, alpha, cell, axis, at_hi):
    """The component `axis` of J_s at the midpoint of the side of `cell` normal to `axis`
    (at_hi: the side with the larger coordinate), as the limit from inside the cell (linear
    extrapolation, see the module docstring)."""
    x0, y0, x1, y1, z = cell
    k = axis_index(axis)
    lo, hi = (x0, x1) if axis == "x" else (y0, y1)
    c = 0.5 * (lo + hi)
    q = c - 0.25 * (hi - lo) if at_hi else c + 0.25 * (hi - lo)
    across = 0.5 * (y0 + y1) if axis == "x" else 0.5 * (x0 + x1)

    def j_at(t):
        point = (t, across) if axis == "x" else (across, t)
        return mom.current_density(mesh, alpha, z, *point)[k]

    return 3.0 * j_at(c) - 2.0 * j_at(q)


def edge_midpoint(cell, axis, at_hi):
    x0, y0, x1, y1, _ = cell
    if axis == "x":
        return (x1 if at_hi else x0), 0.5 * (y0 + y1)
    return 0.5 * (x0 + x1), (y1 if at_hi else y0)


# ======================================================================= AD-124a


def test_AD_124a_single_rooftop():
    """alpha = e_i on a 2 x 2 mesh of unequal cells: J . e_i at the common edge times w is 1
    (D36), directly on the edge evaluated on each of the two cells (`cell` given: a corner of
    the edge also lies in cells outside S_i, AD-124a convention) and as the limit from both
    cells, rel 1e-14; J is 0 exactly at
    the outer edges of S_i^+ and S_i^-; the component across e_i is 0 everywhere in S_i."""
    mesh = mom.Mesh(grid_mesh([1.0, 2.5], [1.5, 0.7]))
    assert len(mesh.rooftops) == 4
    worst = 0.0
    for i, (plus, minus, axis) in enumerate(mesh.rooftops):
        alpha = np.zeros(4, dtype=complex)
        alpha[i] = 1.0
        k = axis_index(axis)
        cp, cm = mesh.cells[plus], mesh.cells[minus]
        w = (cp[3] - cp[1]) if axis == "x" else (cp[2] - cp[0])
        z = cp[4]
        # common edge: three points along it, and the limits from both cells
        x_e, y_e = edge_midpoint(cp, axis, True)
        if axis == "x":
            points = [(x_e, cp[1] + f * w) for f in (0.0, 0.3, 0.5, 1.0)]
        else:
            points = [(cp[0] + f * w, y_e) for f in (0.0, 0.3, 0.5, 1.0)]
        values = [mom.current_density(mesh, alpha, z, x, y, cell=c)[k]
                  for x, y in points for c in (plus, minus)]
        values.append(limit_from(mesh, alpha, cp, axis, True))
        values.append(limit_from(mesh, alpha, cm, axis, False))
        for v in values:
            err = abs(v * w - 1.0)
            worst = max(worst, err)
            assert err <= REL_EXACT, (i, v * w)
        # outer edges: exactly zero
        for cell, at_hi in ((cp, False), (cm, True)):
            x_o, y_o = edge_midpoint(cell, axis, at_hi)
            assert mom.current_density(mesh, alpha, z, x_o, y_o) == (0j, 0j)
        # across e_i: exactly zero at interior points of both cells
        for cell in (cp, cm):
            for fx, fy in ((0.25, 0.25), (0.5, 0.5), (0.9, 0.1)):
                x = cell[0] + fx * (cell[2] - cell[0])
                y = cell[1] + fy * (cell[3] - cell[1])
                assert mom.current_density(mesh, alpha, z, x, y)[1 - k] == 0j
    log("test_AD_124a_single_rooftop", "2x2 unequal", max_rel=worst, tol=REL_EXACT)


def test_AD_124a_cut_current():
    """A strip of 6 x 3 cells of unequal sizes, random complex alpha: across every interior
    cut along cell edges (x = const and y = const), the integral of the normal component of
    J by the two-point Gauss rule on each cell side equals the sum of alpha_i of the rooftops
    crossing the cut (all point in +x or +y, D42), rel 1e-13 (D36)."""
    widths = [1.0, 2.2, 0.6, 1.7, 3.1, 0.9]
    heights = [0.8, 1.9, 1.1]
    cells = grid_mesh(widths, heights)
    mesh = mom.Mesh(cells)
    rng = np.random.default_rng(SEED)
    alpha = random_alpha(rng, len(mesh.rooftops))
    g = 0.5 / np.sqrt(3.0)
    xs, ys = edges(widths), edges(heights)
    worst = 0.0
    checked = 0
    for axis, cuts, spans in (("x", xs[1:-1], ys), ("y", ys[1:-1], xs)):
        k = axis_index(axis)
        for cut in cuts:
            total = 0j
            for a, b in zip(spans[:-1], spans[1:]):
                mid, half = 0.5 * (a + b), 0.5 * (b - a)
                for t in (mid - 2.0 * g * half, mid + 2.0 * g * half):
                    point = (cut, t) if axis == "x" else (t, cut)
                    total += half * mom.current_density(mesh, alpha, 0.0, *point)[k]
            crossing = 0j
            for i, (plus, _, ax) in enumerate(mesh.rooftops):
                if ax == axis and mesh.cells[plus][2 + k] == cut:
                    crossing += alpha[i]
            err = abs(total - crossing) / abs(crossing)
            worst = max(worst, err)
            checked += 1
            assert err <= REL_124A, (axis, cut, total, crossing)
    assert checked == 5 + 2
    log("test_AD_124a_cut_current", "6x3 strip", cuts=checked, max_rel=worst, tol=REL_124A)


def test_AD_124a_normal_continuity():
    """A 4 x 3 mesh, random alpha: at the midpoint of every interior edge the normal component
    of J is the same from both cells and on the edge itself, rel 1e-13 (relative to alpha_i /
    w, D36); at the midpoint of every outer edge it is 0 (exactly on the edge; the limit from
    inside below 1e-13 max |alpha| / w)."""
    widths = [1.3, 0.7, 2.4, 1.0]
    heights = [0.9, 1.6, 0.5]
    mesh = mom.Mesh(grid_mesh(widths, heights))
    rng = np.random.default_rng(SEED + 1)
    alpha = random_alpha(rng, len(mesh.rooftops))
    worst = 0.0
    for i, (plus, minus, axis) in enumerate(mesh.rooftops):
        k = axis_index(axis)
        cp, cm = mesh.cells[plus], mesh.cells[minus]
        w = (cp[3] - cp[1]) if axis == "x" else (cp[2] - cp[0])
        ref = alpha[i] / w
        on_edge = mom.current_density(mesh, alpha, 0.0, *edge_midpoint(cp, axis, True))[k]
        from_plus = limit_from(mesh, alpha, cp, axis, True)
        from_minus = limit_from(mesh, alpha, cm, axis, False)
        for v in (on_edge, from_plus, from_minus):
            err = abs(v - ref) / abs(ref)
            worst = max(worst, err)
            assert err <= REL_124A, (i, v, ref)
        assert abs(from_plus - from_minus) <= REL_124A * abs(ref)
    # outer boundary
    scale = max(abs(alpha)) / min(min(widths), min(heights)) / MM
    worst_outer = 0.0
    n_x, n_y = len(widths), len(heights)
    for iy in range(n_y):
        for ix in range(n_x):
            cell = mesh.cells[iy * n_x + ix]
            sides = []
            if ix == 0:
                sides.append(("x", False))
            if ix == n_x - 1:
                sides.append(("x", True))
            if iy == 0:
                sides.append(("y", False))
            if iy == n_y - 1:
                sides.append(("y", True))
            for axis, at_hi in sides:
                k = axis_index(axis)
                point = edge_midpoint(cell, axis, at_hi)
                assert mom.current_density(mesh, alpha, 0.0, *point)[k] == 0j
                inside = abs(limit_from(mesh, alpha, cell, axis, at_hi))
                worst_outer = max(worst_outer, inside / scale)
                assert inside <= REL_124A * scale
    log("test_AD_124a_normal_continuity", "4x3", max_rel=worst, outer_limit=worst_outer,
        tol=REL_124A)


def test_AD_124a_against_rooftop():
    """J = sum over the rooftops of level z of alpha_i `rooftop(mesh, i, x, y)` at 50 random
    points (two levels with overlapping footprints, so the level matters), rel 1e-14 in the
    vector norm; `cell_currents` equals `current_density` at the centroids."""
    cells = grid_mesh([1.3, 0.7, 2.4, 1.0], [0.9, 1.6, 0.5], z=0.0)
    cells += grid_mesh([1.1, 2.0, 0.8], [1.2, 0.6], z=0.5 * MM, x0=0.4 * MM)
    mesh = mom.Mesh(cells)
    rng = np.random.default_rng(SEED + 2)
    alpha = random_alpha(rng, len(mesh.rooftops))
    levels = (0.0, 0.5 * MM)
    worst = 0.0
    for _ in range(50):
        z = levels[int(rng.integers(2))]
        x = rng.uniform(0.0, 5.4 * MM)
        y = rng.uniform(0.0, 3.0 * MM)
        ref = np.zeros(2, dtype=complex)
        for i, (plus, _, _) in enumerate(mesh.rooftops):
            if mesh.cells[plus][4] == z:
                ref += alpha[i] * np.array(mom.rooftop(mesh, i, x, y))
        got = np.array(mom.current_density(mesh, alpha, z, x, y))
        norm = np.linalg.norm(ref)
        if norm == 0.0:
            assert np.all(got == 0)
            continue
        err = float(np.linalg.norm(got - ref) / norm)
        worst = max(worst, err)
        assert err <= REL_EXACT, (z, x, y, got, ref)
    per_cell = mom.cell_currents(mesh, alpha)
    assert per_cell.shape == (len(mesh.cells), 2) and per_cell.dtype == complex
    for p, cell in enumerate(mesh.cells):
        xc, yc = 0.5 * (cell[0] + cell[2]), 0.5 * (cell[1] + cell[3])
        assert tuple(per_cell[p]) == mom.current_density(mesh, alpha, cell[4], xc, yc)
    log("test_AD_124a_against_rooftop", "50 points, 2 levels", max_rel=worst, tol=REL_EXACT)


def test_AD_124a_shared_side():
    """A strip of 4 x 2 cells (rows of unequal heights w_0, w_1, W = w_0 + w_1) carrying a
    uniform x-current I: alpha_i = I w_r / W on every x-rooftop of row r, 0 on the y-rooftops.
    On the side between the rows (in the two inner columns, corners included) J_x = I / W
    evaluated on each containing cell (`cell` given) and with `cell` None, rel 1e-14; J_y = 0
    (AD-124a convention: one cell; the sum over both cells would give 2 I / W, cr-WP-V1
    finding 1). A `cell` that does not contain the point, or on another level, is refused.
    WP-09a-1 Sec. 6.3 item 2: the side coordinate and the x positions on cell sides are taken
    from `mesh.cells` (on the grid; 0.9 * MM is an ulp off the snapped 0.9 mm)."""
    widths = [1.0, 1.7, 0.8, 1.3]
    heights = [0.9, 1.6]
    cells = grid_mesh(widths, heights)
    cells.append((0.0, 0.0, 1.0 * MM, 1.0 * MM, 0.5 * MM))
    mesh = mom.Mesh(cells)
    current = 0.7 - 0.4j
    big_w = sum(heights) * MM
    alpha = np.zeros(len(mesh.rooftops), dtype=complex)
    for i, (plus, _, axis) in enumerate(mesh.rooftops):
        if axis == "x":
            cp = mesh.cells[plus]
            alpha[i] = current * (cp[3] - cp[1]) / big_w
    ref = current / big_w
    n_x = len(widths)
    # the cell sides as stored (on the grid): x of the sides of row 0, y of the side between
    # the rows
    xs = [mesh.cells[0][0]] + [mesh.cells[ix][2] for ix in range(n_x)]
    y_side = mesh.cells[0][3]
    worst = 0.0
    checked = 0
    for x in (xs[1], 0.5 * (xs[1] + xs[2]), xs[2], xs[2] + 0.3 * (xs[3] - xs[2]), xs[3]):
        containing = [p for p, c in enumerate(mesh.cells[:-1])
                      if c[0] <= x <= c[2] and c[1] <= y_side <= c[3]]
        assert len(containing) in (2, 4)
        for c in containing + [None]:
            j_x, j_y = mom.current_density(mesh, alpha, 0.0, x, y_side, cell=c)
            err = abs(j_x - ref) / abs(ref)
            worst = max(worst, err)
            checked += 1
            assert err <= REL_EXACT, (x, c, j_x, ref)
            assert j_y == 0j
    # the same field inside the cells, as a check of the setup
    for p in range(n_x, 2 * n_x - 1):
        c = mesh.cells[p]
        if 0 < p % n_x < n_x - 1:
            j_x, _ = mom.current_density(mesh, alpha, 0.0, 0.5 * (c[0] + c[2]),
                                         0.5 * (c[1] + c[3]))
            assert abs(j_x - ref) <= REL_EXACT * abs(ref)
    # refusals: a cell of level 0 not containing the point, the cell of the other level
    with pytest.raises(ValueError, match="^cell 0 does not contain"):
        mom.current_density(mesh, alpha, 0.0, xs[2], y_side + 0.1 * MM, cell=0)
    with pytest.raises(ValueError, match="^cell 3 does not contain"):
        mom.current_density(mesh, alpha, 0.0, xs[2], y_side, cell=3)
    with pytest.raises(ValueError, match="^cell 8 is on level"):
        mom.current_density(mesh, alpha, 0.0, 0.5 * MM, 0.5 * MM, cell=8)
    log("test_AD_124a_shared_side", "4x2 strip", points=checked, max_rel=worst, tol=REL_EXACT)


def test_AD_124a_default_cell():
    """WP-V1-07d-fix 4.2 item 1 (V1 finding 1): on the P8 mesh with random alpha, at a point
    on the side shared by two cells, where the tangential component differs between them,
    `cell=None` gives the value on the lowest-index containing cell (AD-124a convention),
    not the one on the highest-index cell."""
    mesh = P.case_geometry("P8")[0]
    rng = np.random.default_rng(SEED + 3)
    alpha = random_alpha(rng, len(mesh.rooftops))
    z = mesh.cells[0][4]
    a = P.A_CELL
    # the vertical side x = a between the cells of row 0: J_y is tangential there
    x, y = a, 0.3 * a
    containing = [p for p, c in enumerate(mesh.cells)
                  if c[4] == z and c[0] <= x <= c[2] and c[1] <= y <= c[3]]
    assert len(containing) == 2
    low = mom.current_density(mesh, alpha, z, x, y, cell=min(containing))
    high = mom.current_density(mesh, alpha, z, x, y, cell=max(containing))
    assert abs(low[1] - high[1]) > 1e-3 * max(abs(low[1]), abs(high[1]))
    got = mom.current_density(mesh, alpha, z, x, y)
    assert got == low
    assert got != high
    log("test_AD_124a_default_cell", "P8 shared side", cells=containing,
        jump=abs(low[1] - high[1]))


def test_AD_124a_outside():
    """A point in no cell, a point on a level without cells and a point inside a cell's
    footprint on another level give (0, 0)."""
    cells = grid_mesh([1.0, 1.0], [1.0], z=0.0) + grid_mesh([1.0, 1.0], [1.0], z=1.0 * MM,
                                                             x0=5.0 * MM)
    mesh = mom.Mesh(cells)
    alpha = np.array([1.0 + 2.0j, -0.5j])
    assert mom.current_density(mesh, alpha, 0.0, 1.0 * MM, 0.5 * MM) != (0j, 0j)
    assert mom.current_density(mesh, alpha, 0.0, 3.0 * MM, 0.5 * MM) == (0j, 0j)
    assert mom.current_density(mesh, alpha, 0.3 * MM, 1.0 * MM, 0.5 * MM) == (0j, 0j)
    assert mom.current_density(mesh, alpha, 1.0 * MM, 1.0 * MM, 0.5 * MM) == (0j, 0j)
    assert mom.current_density(mesh, alpha, 0.0, 6.0 * MM, 0.5 * MM) == (0j, 0j)
    # a mesh without rooftops: alpha of shape (0,)
    single = mom.Mesh([(0.0, 0.0, 1.0, 1.0, 0.0)])
    assert mom.current_density(single, [], 0.0, 0.5, 0.5) == (0j, 0j)
    assert np.all(mom.cell_currents(single, np.zeros(0)) == 0)


def test_AD_124a_checks(monkeypatch):
    """Every refusal of WP-V1 Sec. 4.1 (the `cell` argument included: not an integer in range,
    on another level, not containing the point), before any evaluation (`mom._density` not
    called)."""
    calls = []
    original = mom._density

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(mom, "_density", counted)
    mesh = mom.Mesh(grid_mesh([1.0, 1.0], [1.0, 1.0]))
    good = np.ones(len(mesh.rooftops), dtype=complex)
    bad_alpha = (None, "abc", 1.0, [1.0, 2.0], np.ones(5), np.ones((4, 1)), np.ones((2, 2)),
                 [1.0, np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0, 0.0], [True, False, True, False],
                 np.array([1, None, 2, 3]))
    for bad in (None, "mesh", [(0.0, 0.0, 1.0, 1.0, 0.0)]):
        with pytest.raises(ValueError, match="^mesh must"):
            mom.current_density(bad, good, 0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="^mesh must"):
            mom.cell_currents(bad, good)
    for bad in bad_alpha:
        with pytest.raises(ValueError, match="^alpha must"):
            mom.current_density(mesh, bad, 0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="^alpha must"):
            mom.cell_currents(mesh, bad)
    for name in ("z", "x", "y"):
        for bad in (np.nan, np.inf, -np.inf, 1.0j, True, None, "0"):
            args = {"z": 0.0, "x": 0.0, "y": 0.0, name: bad}
            with pytest.raises(ValueError, match=f"^{name} must"):
                mom.current_density(mesh, good, args["z"], args["x"], args["y"])
    for bad in (-1, 4, 1.0, True, "0", np.nan):
        with pytest.raises(ValueError, match="^cell must"):
            mom.current_density(mesh, good, 0.0, 0.0, 0.0, cell=bad)
    with pytest.raises(ValueError, match="^cell 0 is on level"):
        mom.current_density(mesh, good, 1.0, 0.0, 0.0, cell=0)
    with pytest.raises(ValueError, match="^cell 3 does not contain"):
        mom.current_density(mesh, good, 0.0, 0.0, 0.0, cell=3)
    assert calls == []
    # accepted: lists, integer and real arrays
    assert mom.current_density(mesh, [1, 0, 0, 0], 0, 1.0e-4, 1.0e-4)[0] != 0
    assert mom.cell_currents(mesh, np.ones(4)).shape == (4, 2)
    assert calls


# ======================================================================= AD-153 x


OLD_FIELDS = ("z", "z_dir", "b", "feed_cells", "feed_area", "side", "z_dir_jj",
              "amplification", "reactance_estimate", "asymmetry", "residual", "condition",
              "near", "far", "max_cell_d", "reported", "settings")

BEFORE_Z_DIR = (
    (23.682942805869978 - 1388.007199984206j), (4.44737420356714 - 233.4250388314688j),
    (0.09404568867957858 - 2.5997004270001525j), (4.44737420356714 - 233.4250388314688j),
    (23.682942805869974 - 1388.007199984206j), (0.32607936104409124 - 10.918955433881864j),
    (0.09404568867957858 - 2.5997004270001525j), (0.32607936104409124 - 10.918955433881864j),
    (23.68294280586997 - 1388.007199984206j))
"""Z_dir (Ohm, row by row) of the P8 case at 0.5 GHz from the code before WP-V1 (8610a6f,
`port_impedance` without the field x), stored 2026-12-08 (WP-V1 Sec. 10 item 2)."""
BEFORE_REPORT = {"near": 13, "far": 8, "max_cell_d": 1.8750000000000004,
                 "reactance_estimate": (None, None, None), "settings": {},
                 "reported": tuple(f"port {m}: no feed size s, the feed area follows the mesh "
                                   "(D61)" for m in range(3))}
"""The pair report, estimates and settings of the same case from the code before WP-V1."""


def test_AD_153_x_field():
    """On WP-07b's P8 case (0.5 GHz): `PortImpedance.x` solves C X = B with a residual not
    above the reported one, Z_dir - B^T X reproduces z to rel 1e-13, and every other field is
    the value WP-07b's code path gave before WP-V1 (WP-V1 Sec. 10 item 2):
    - recomputed without x: b, feed_cells, feed_area, side by `b_filament` per port (`==`);
      z, residual and condition by a second `mom.solve` of C X = B (`==`; x is the alpha of
      the one `solve` call from which z is formed); z_dir_jj, amplification and asymmetry from
      their definitions (`==`);
    - stored from the code before WP-V1 (8610a6f): z_dir, a literal on tables printed before
      WP-08g, by D133 (ii): max |z_dir - before| <= TABLE_LITERAL_FACTOR tau_tab max |before|,
      tau_tab of the case's tables (WP-08g-3; deviation logged, also as a fraction of the
      bound); the pair report, the estimates and the settings (`==`; max_cell_d rel 1e-13)."""
    d = P.case_data("P8", 0.5e9)
    res = d["res"]
    names = tuple(f.name for f in dataclasses.fields(ports.PortImpedance))
    assert names == OLD_FIELDS[:3] + ("x",) + OLD_FIELDS[3:] + ("engine", "engine_reason")
    c = d["matrix"].matrix
    x = res.x
    assert x.shape == res.b.shape == (len(d["mesh"].rooftops), 3) and x.dtype == complex
    residual = 0.0
    for k in range(x.shape[1]):
        r = np.linalg.norm(c @ x[:, k] - res.b[:, k]) / np.linalg.norm(res.b[:, k])
        residual = max(residual, float(r))
    assert residual <= res.residual
    z_from_x = res.z_dir - res.b.T @ x
    err = float(np.max(np.abs(z_from_x - res.z)) / np.max(np.abs(res.z)))
    assert err <= REL_153X
    # recomputed without x
    for j, port in enumerate(d["ports"]):
        one = ports.b_filament(d["mesh"], port, d["port_tables"], d["stack"], d["omega"],
                               orders=res.settings)
        assert np.array_equal(res.b[:, j], one.b), j
        assert (one.feed_cells, one.feed_area, one.side) == (
            res.feed_cells[j], res.feed_area[j], res.side[j]), j
    again = mom.solve(c, res.b)
    assert np.array_equal(again.alpha, x)
    assert np.array_equal(res.z_dir - res.b.T @ again.alpha, res.z)
    assert again.residual == res.residual and again.condition == res.condition
    assert res.z_dir_jj == tuple(complex(res.z_dir[j, j]) for j in range(3))
    assert res.amplification == tuple(abs(res.z_dir[j, j]) / abs(res.z[j, j]) for j in range(3))
    assert res.asymmetry == float(np.max(np.abs(res.z - res.z.T)))
    # stored from the code before WP-V1
    before = np.array(BEFORE_Z_DIR).reshape(3, 3)
    z_dir_err = float(np.max(np.abs(res.z_dir - before)) / np.max(np.abs(before)))
    taus = {table.tau_tab for table in d["kernels"].values()}
    assert len(taus) == 1
    z_dir_tol = M.TABLE_LITERAL_FACTOR * taus.pop()  # D133 (ii), WP-08g-3
    assert z_dir_err <= z_dir_tol, (z_dir_err, z_dir_tol)
    for name, value in BEFORE_REPORT.items():
        got = getattr(res, name)
        if name == "max_cell_d":
            assert abs(got - value) <= REL_153X * value
        else:
            assert got == value, name
    log("test_AD_153_x_field", "P8 0.5 GHz", residual=residual, reported=res.residual,
        z_rel=err, z_dir_before_rel=z_dir_err, tol=REL_153X, z_dir_tol=z_dir_tol,
        z_dir_of_bound=z_dir_err / z_dir_tol)
