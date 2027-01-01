"""Rung 6, WP-09a-1: the mesh on an integer grid, its typed edge records and blocks (AD-123a),
and the regression of the fill on the snapped mesh (AD-126 oracle (iv), D115). WP-08s: the
common sides looked for among neighbours only, against a double loop over all pairs.

Oracles and tolerances: WP-09a-1 Sec. 6.2 a-e and the register
entries AD-123a (identity, exact) and AD-126 (part (iv): rel `REL_UNCHANGED` = 1e-13 of the
largest reference entry per array, D115). Hand-worked values [D] are the package's. Every mesh
a test builds successfully is also passed to `mom_refs.record_invariants` (Sec. 6.2 k). Every
test prints "R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import json
import math

import mom_refs as R
import numpy as np
import pytest

from pymom import mom, tl

REL_UNCHANGED = 1.0e-13
"""Tolerance of `test_AD_126_unchanged`: per array max |value - ref| <= REL_UNCHANGED max |ref|
(WP-09a-1 Sec. 6.1 item 3, AD-126 oracle (iv)).

Decision: D115
"""


def log(test, case, **extra):
    rec = {"test": test, "case": case}
    rec.update(extra)
    print("R6LOG " + json.dumps(rec, default=str))


# ===================================================================== AD-123a


H_CELLS = [(0.0, 0.0, 0.001, 0.001, 0.001), (0.001, 0.0, 0.002, 0.001, 0.0005),
           (0.0, 0.0, 0.001, 0.001, 0.0005), (0.0, 0.001, 0.001, 0.003, 0.0005)]
"""Mesh H of Sec. 6.2 a (input order): cell 0 on the upper level first, cells 0 and 2 one
footprint on two levels, cells 1 and 3 touch at a corner only."""
H_INTS = [(0, 0, 1, 1), (1, 0, 2, 1), (0, 0, 1, 1), (0, 1, 1, 3)]
"""The grid integers (ix0, iy0, ix1, iy1) of H on grid = 1000."""
X, Y = (1.0, 0.0), (0.0, 1.0)
H_EDGES = [
    # (type, normal, edge_cells, edge_local, length (m), unknown) [D]
    ("inner", X, (2, 1), (1, 3), 0.001, 0),
    ("inner", Y, (2, 3), (2, 0), 0.001, 1),
    ("open", X, (2, -1), (3, -1), 0.001, -1),
    ("open", X, (1, -1), (1, -1), 0.001, -1),
    ("open", X, (3, -1), (3, -1), 0.002, -1),
    ("open", X, (3, -1), (1, -1), 0.002, -1),
    ("open", X, (0, -1), (3, -1), 0.001, -1),
    ("open", X, (0, -1), (1, -1), 0.001, -1),
    ("open", Y, (2, -1), (0, -1), 0.001, -1),
    ("open", Y, (3, -1), (2, -1), 0.001, -1),
    ("open", Y, (1, -1), (0, -1), 0.001, -1),
    ("open", Y, (1, -1), (2, -1), 0.001, -1),
    ("open", Y, (0, -1), (0, -1), 0.001, -1),
    ("open", Y, (0, -1), (2, -1), 0.001, -1),
]


def rect_vertices(ix0, iy0, ix1, iy1):
    """The vertices of Sec. 4.2 by hand: counter-clockwise from (x0, y0)."""
    return [(ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1)]


def check_structure(mesh, scale):
    """The fields of mesh H by hand (Sec. 6.2 a), the grid integers times `scale`."""
    assert mesh.levels == (0.0005, 0.001)
    assert np.array_equal(mesh.cell_level, [1, 0, 0, 0])
    assert np.array_equal(mesh.cell_type, [0, 0, 0, 0])
    assert np.array_equal(mesh.cell_row, [0, 1, 2, 3])
    assert len(mesh.blocks) == 1
    block = mesh.blocks[0]
    assert block.cell_type == 0
    assert np.array_equal(block.cells, [0, 1, 2, 3])
    want = [[(scale * a, scale * b) for a, b in rect_vertices(*ints)] for ints in H_INTS]
    assert np.array_equal(block.vertices, want)
    assert len(mesh.edge_cells) == 14
    for e, (kind, normal, cells, local, length, unknown) in enumerate(H_EDGES):
        assert mesh.edge_type[e] == mom.EDGE_TYPES.index(kind), e
        assert tuple(mesh.edge_normal[e]) == normal, e
        assert tuple(mesh.edge_cells[e]) == cells, e
        assert tuple(mesh.edge_local[e]) == local, e
        assert mesh.edge_length[e] == length, e
        assert mesh.edge_unknown[e] == unknown, e
    assert np.array_equal(block.edges, [[12, 7, 13, 6], [10, 3, 11, 0], [8, 0, 1, 2],
                                        [1, 5, 9, 4]])
    assert np.array_equal(block.signs, [[-1, 1, 1, -1]] * 4)
    assert mesh.rooftops == ((2, 1, "x"), (2, 3, "y"))
    assert mesh.n_x == 1


def test_AD_123a_structure():
    """Sec. 6.2 a [D]: mesh H on grid = 1000 (unit 1 mm): cells, levels, cell levels, types,
    rows, the block (vertices, edges, signs), the 14 edge records, rooftops and n_x by hand,
    exact; the same cells on the default grid: integers x 10^6, every other field equal."""
    mesh = mom.Mesh(H_CELLS, grid=1000)
    assert mesh.grid == 1000
    assert mesh.cells == tuple(H_CELLS)
    check_structure(mesh, 1)
    R.record_invariants(mesh)
    default = mom.Mesh(H_CELLS)
    assert default.grid == mom.GRID == 10**9
    assert default.cells == mesh.cells
    check_structure(default, 10**6)
    R.record_invariants(default)
    log("test_AD_123a_structure", "mesh H", edges=len(mesh.edge_cells), levels=mesh.levels,
        rooftops=mesh.rooftops)


def test_AD_123a_grid():
    """Sec. 6.2 b (Q297 (a), D114): ties to even on grid 4, decimals kept bit for bit on the
    default grid, k / grid arithmetic, a gap below half a unit closed, a one-ulp shift
    absorbed, z not snapped, -0.0 becomes 0.0."""
    four = mom.Mesh([(-0.375, 0.0, 0.375, 1.0, 0.0), (0.0, 0.0, 0.625, 1.0, 1.0)], grid=4)
    assert four.cells == ((-0.5, 0.0, 0.5, 1.0, 0.0), (0.0, 0.0, 0.5, 1.0, 1.0))
    assert np.array_equal(four.blocks[0].vertices[0], rect_vertices(-2, 0, 2, 4))
    assert np.array_equal(four.blocks[0].vertices[1], rect_vertices(0, 0, 2, 4))
    decimals = mom.Mesh([(0.3e-3, 0.6e-3, 7.62e-3, 12.448e-3, 0.0)])
    assert decimals.cells[0] == (0.3e-3, 0.6e-3, 7.62e-3, 12.448e-3, 0.0)
    assert 600000 * 1e-9 != 0.6e-3  # the unit-multiply form would not keep it
    third = mom.Mesh([(0.0, 0.0, 1e-3 / 3, 1e-3, 0.0)])
    assert third.blocks[0].vertices[0][1][0] == 333333
    assert third.cells[0][2] == 333333 / 10**9
    gap = mom.Mesh([(0.0, 0.0, 1e-3, 1e-3, 0.0), (1e-3 + 2e-13, 0.0, 2e-3, 1e-3, 0.0)])
    assert gap.rooftops == ((0, 1, "x"),)
    plain = mom.Mesh([(0.0, 0.0, 1e-3, 1e-3, 0.0), (1e-3, 0.0, 2e-3, 1e-3, 0.0)])
    ulp = mom.Mesh([(0.0, 0.0, math.nextafter(1e-3, 1.0), 1e-3, 0.0),
                    (1e-3, 0.0, 2e-3, 1e-3, 0.0)])
    assert ulp.cells == plain.cells and ulp.rooftops == plain.rooftops == ((0, 1, "x"),)
    z_exact = mom.Mesh([(0.0, 0.0, 1e-3, 1e-3, 0.1 + 0.2)])
    assert z_exact.cells[0][4] == 0.30000000000000004
    assert z_exact.levels == (0.30000000000000004,)
    zero = mom.Mesh([(-0.0, 0.0, 1e-3, 1e-3, 0.0)])
    assert math.copysign(1.0, zero.cells[0][0]) == 1.0
    for mesh in (four, decimals, third, gap, plain, ulp, z_exact, zero):
        R.record_invariants(mesh)
    log("test_AD_123a_grid", "snapping", grid_4=four.cells, third=third.cells[0][2],
        gap=gap.rooftops)


def test_AD_123a_grid_checks():
    """Sec. 6.2 c (D114): grid refusals (0, -1, True, 1.5, 2**53 + 1; 1 and 2**53 accepted),
    the grid range on both signs and at s = 2**51 exactly, the lossless round trip at k =
    2**51 - 1, degenerate on the grid; each message by a distinctive part."""
    cell = (0.0, 0.0, 1e-3, 1e-3, 0.0)
    for bad in (0, -1, True, 1.5, 2**53 + 1):
        with pytest.raises(ValueError, match="grid must be an integer"):
            mom.Mesh([cell], grid=bad)
    accepted = [mom.Mesh([(0.0, 0.0, 1e-16, 1e-16, 0.0)], grid=2**53),
                mom.Mesh([(0.0, 0.0, 2.0, 1.0, 0.0)], grid=1)]
    assert accepted[0].grid == 2**53 and accepted[1].grid == 1
    for bad in ((0.0, 0.0, 2.3e6, 1.0, 0.0), (-2.3e6, 0.0, 1.0, 1.0, 0.0),
                (0.0, 0.0, 2**51 / 10**9, 1.0, 0.0)):
        with pytest.raises(ValueError, match="grid range"):
            mom.Mesh([bad])
    assert (2**51 / 10**9) * 10**9 == 2**51
    accepted.append(mom.Mesh([(0.0, 0.0, 2.25e6, 1.0, 0.0)]))
    k = 2**51 - 1
    limit = mom.Mesh([(-k / 10**9, 0.0, k / 10**9, 1e-3, 0.0)])
    assert limit.blocks[0].vertices[0][0][0] == -k
    assert limit.blocks[0].vertices[0][1][0] == k
    assert limit.cells[0][2] == k / 10**9
    accepted.append(limit)
    with pytest.raises(ValueError, match="degenerate on the grid"):
        mom.Mesh([(0.0, 0.0, 0.125, 1.0, 0.0)], grid=4)
    with pytest.raises(ValueError, match="degenerate on the grid"):
        mom.Mesh([(0.0, 0.0, 1.0, 0.125, 0.0)], grid=4)
    for mesh in accepted:
        R.record_invariants(mesh)
    log("test_AD_123a_grid_checks", "refusals", round_trip_k=k)


def test_AD_123a_read_only():
    """Sec. 6.2 d: every array of Mesh and CellBlock read-only, dtypes of Sec. 4.2, hash,
    equality including grid, the empty mesh."""
    mesh = mom.Mesh(H_CELLS)
    block = mesh.blocks[0]
    dtypes = {
        (mesh, "cell_level"): np.int64, (mesh, "cell_row"): np.int64,
        (mesh, "edge_cells"): np.int64, (mesh, "edge_local"): np.int64,
        (mesh, "edge_unknown"): np.int64, (block, "vertices"): np.int64,
        (block, "edges"): np.int64, (block, "cells"): np.int64,
        (mesh, "cell_type"): np.int8, (mesh, "edge_type"): np.int8, (block, "signs"): np.int8,
        (mesh, "edge_length"): np.float64, (mesh, "edge_normal"): np.float64,
    }
    for (owner, name), dtype in dtypes.items():
        array = getattr(owner, name)
        assert array.dtype == dtype, name
        with pytest.raises(ValueError):
            array.flat[0] = array.flat[0]
    assert isinstance(hash(mesh), int)
    again = mom.Mesh(list(H_CELLS))
    assert again == mesh and hash(again) == hash(mesh)
    coarse = mom.Mesh(H_CELLS, grid=1000)
    assert coarse.cells == mesh.cells and coarse != mesh
    empty = mom.Mesh([])
    assert empty.cells == () and empty.rooftops == () and empty.n_x == 0
    assert empty.levels == ()
    assert empty.edge_cells.shape == (0, 2) and empty.edge_local.shape == (0, 2)
    assert empty.edge_normal.shape == (0, 2) and empty.edge_length.shape == (0,)
    assert empty.blocks[0].vertices.shape == (0, 4, 2)
    assert empty.blocks[0].edges.shape == (0, 4) and empty.blocks[0].signs.shape == (0, 4)
    for each in (mesh, again, coarse, empty):
        R.record_invariants(each)
    log("test_AD_123a_read_only", "arrays", checked=len(dtypes))


# ===================================================================== AD-123a, WP-08s


def pairs_by_double_loop(ints, group):
    """Oracle of WP-08s: all pairs of `group` (ascending) in input order, kept if the closed
    rectangles meet, i.e. neither ends before the other begins, in x and in y."""
    pairs = []
    for i, ka in enumerate(group):
        for kb in group[i + 1:]:
            a, b = ints[ka], ints[kb]
            apart = a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
            if not apart:
                pairs.append((ka, kb))
    return pairs


def records_by_double_loop(ints, zs):
    """Oracle of WP-08s, from all pairs of cells of one level: (edge_cells, edge_local, number
    of unknowns) as lists, or the first faulty pair in input order (lowest level first) as
    ("overlap" or "part", ka, kb). Written from the docstring of `Mesh` and Q182, Q300 (a)."""
    levels = sorted(set(zs))
    inner, shared = [], set()
    for level, z in enumerate(levels):
        group = [k for k in range(len(ints)) if zs[k] == z]
        for i, ka in enumerate(group):
            for kb in group[i + 1:]:
                a, b = ints[ka], ints[kb]
                wx = min(a[2], b[2]) - max(a[0], b[0])  # common length; 0: they touch
                wy = min(a[3], b[3]) - max(a[1], b[1])
                if wx > 0 and wy > 0:
                    return ("overlap", ka, kb)
                if wx == 0 and wy > 0:
                    if (a[1], a[3]) != (b[1], b[3]):
                        return ("part", ka, kb)
                    plus, minus = (ka, kb) if a[2] == b[0] else (kb, ka)
                    key, sides = (0, level, a[1], ints[plus][2]), (1, 3)
                elif wy == 0 and wx > 0:
                    if (a[0], a[2]) != (b[0], b[2]):
                        return ("part", ka, kb)
                    plus, minus = (ka, kb) if a[3] == b[1] else (kb, ka)
                    key, sides = (1, level, a[0], ints[plus][3]), (2, 0)
                else:
                    continue
                inner.append((key, (plus, minus), sides))
                shared |= {(plus, sides[0]), (minus, sides[1])}
    outer = []
    for k, (x0, y0, x1, y1) in enumerate(ints):
        level = levels.index(zs[k])
        for l, key in enumerate(((1, level, x0, y0), (0, level, y0, x1), (1, level, x0, y1),
                                 (0, level, y0, x0))):
            if (k, l) not in shared:
                outer.append((key, (k, -1), (l, -1)))
    records = sorted(inner) + sorted(outer)
    return [r[1] for r in records], [r[2] for r in records], len(inner)


def random_level(rng, columns, rows, keep):
    """Grid integers of the cells of a rectangular pattern with unequal columns and rows (2 to
    9 units), each cell kept with the probability `keep`."""
    xs = np.cumsum(rng.integers(2, 10, columns + 1)) - 20
    ys = np.cumsum(rng.integers(2, 10, rows + 1)) - 20
    return [(int(xs[c]), int(ys[r]), int(xs[c + 1]), int(ys[r + 1]))
            for c in range(columns) for r in range(rows) if rng.random() < keep]


def in_random_order(rng, per_level):
    """The cells of all levels (z = 0, 1 mm, ...) mixed at random: (ints, zs)."""
    cells = [(v, 1e-3 * n) for n, level in enumerate(per_level) for v in level]
    cells = [cells[int(k)] for k in rng.permutation(len(cells))]
    return [v for v, _ in cells], [z for _, z in cells]


def in_metres(ints, zs):
    """Cells of `Mesh` (grid 1000) from grid integers and levels."""
    return [tuple(k / 1000 for k in v) + (z,) for v, z in zip(ints, zs, strict=True)]


def test_AD_123a_near_pairs():
    """WP-08s Sec. 6: `_near_pairs` on 200 random sets of rectangles on a small integer grid
    (overlapping, touching along a side, at a corner, apart), every second one with a long
    cell across the others, and on a part of the cells only (a level); the same pairs in the
    same order as the double loop over all pairs."""
    rng = np.random.default_rng(1231)
    seen = {"overlap": 0, "touch x": 0, "touch y": 0, "corner": 0, "apart": 0, "long": 0}
    for n in range(200):
        ints = []
        for _ in range(int(rng.integers(2, 30))):
            x0, y0 = (int(v) for v in rng.integers(-8, 9, 2))
            w, h = (int(v) for v in rng.integers(1, 5, 2))
            ints.append((x0, y0, x0 + w, y0 + h))
        long_cell = None
        if n % 2:
            y0 = int(rng.integers(-8, 9))
            long_cell = (-9, y0, 14, y0 + 1) if n % 4 == 1 else (y0, -9, y0 + 1, 14)
            ints.append(long_cell)
        ints = [ints[int(k)] for k in rng.permutation(len(ints))]
        everything = list(range(len(ints)))
        want = pairs_by_double_loop(ints, everything)
        assert mom._near_pairs(ints, everything) == want, n
        part = [k for k in everything if rng.random() < 0.6]
        assert mom._near_pairs(ints, part) == pairs_by_double_loop(ints, part), n
        seen["apart"] += len(ints) * (len(ints) - 1) // 2 - len(want)
        for ka, kb in want:
            a, b = ints[ka], ints[kb]
            wx, wy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            kind = {(True, True): "overlap", (False, True): "touch x",
                    (True, False): "touch y", (False, False): "corner"}[wx > 0, wy > 0]
            seen[kind] += 1
            seen["long"] += long_cell in (a, b)
    assert min(seen.values()) > 100, seen
    # by hand: a long cell first, short ones that end before the last one begins
    row = [(9, 1, 10, 2), (0, 0, 10, 1), (0, 1, 1, 2), (3, 1, 4, 2), (12, 0, 13, 1)]
    assert mom._near_pairs(row, [0, 1, 2, 3, 4]) == [(0, 1), (1, 2), (1, 3)]
    assert mom._near_pairs(row, []) == [] and mom._near_pairs(row, [3]) == []
    log("test_AD_123a_near_pairs", "200 sets", pairs=seen)


def test_AD_123a_neighbours_mesh():
    """WP-08s Sec. 6: meshes with unequal cells and holes in random cell order, on one and on
    two levels (the second level a pattern of its own over the first, or the same cells
    again): `edge_cells`, `edge_local` and the number of unknowns equal the records of a
    double loop over all pairs of one level."""
    rng = np.random.default_rng(536)
    sizes = []
    for n in range(24):
        columns, rows = (int(v) for v in rng.integers(2, 13, 2))
        first = random_level(rng, columns, rows, 0.8)
        levels = [first]
        if n % 3 == 1:
            levels.append(random_level(rng, rows, columns, 0.8))
        elif n % 3 == 2:
            levels.append(list(first))
        ints, zs = in_random_order(rng, levels)
        assert len(ints) <= 500
        mesh = mom.Mesh(in_metres(ints, zs), grid=1000)
        cells, local, unknowns = records_by_double_loop(ints, zs)
        assert np.array_equal(mesh.edge_cells, cells), n
        assert np.array_equal(mesh.edge_local, local), n
        assert len(mesh.rooftops) == unknowns, n
        R.record_invariants(mesh)
        sizes.append((len(levels), len(ints), unknowns))
    assert max(s[2] for s in sizes) > 100
    log("test_AD_123a_neighbours_mesh", "24 meshes", levels_cells_unknowns=sizes)


def test_AD_123a_neighbours_fault():
    """WP-08s Sec. 6: meshes with two and three faulty cells at once (one side moved by a unit,
    or larger on every side: overlaps and contacts along part of a side), one and two levels,
    random cell order: the message names the first faulty pair in input order, the lowest level
    first."""
    rng = np.random.default_rng(182)
    kinds = {"overlap": 0, "part": 0}
    other_first = 0
    for n in range(60):
        levels = [random_level(rng, 6, 5, 1.0) for _ in range(1 + n % 2)]
        # distinct cells with neighbours on all sides (the cells of a level: 5 per column), so
        # that every move is a fault
        inside = [c * 5 + r for c in range(1, 5) for r in range(1, 4)]
        chosen = [int(k) for k in rng.permutation(inside)[:2 + n // 2 % 2]]
        for f, k in enumerate(chosen):
            level, moved = levels[f % len(levels)], list(levels[f % len(levels)][k])
            if rng.random() < 0.5:  # larger by a unit on every side
                moved = [moved[0] - 1, moved[1] - 1, moved[2] + 1, moved[3] + 1]
            else:
                moved[int(rng.integers(4))] += 1 if rng.random() < 0.5 else -1
            level[k] = tuple(moved)
        ints, zs = in_random_order(rng, levels)
        kind, ka, kb = records_by_double_loop(ints, zs)
        cells = in_metres(ints, zs)
        if kind == "overlap":
            want = f"cells {ka} and {kb} overlap: {cells[ka]!r}, {cells[kb]!r}"
        else:
            want = (f"cells {ka} and {kb} touch along part of a side only (non-conforming, "
                    f"Q182): {cells[ka]!r}, {cells[kb]!r}")
        with pytest.raises(ValueError) as caught:
            mom.Mesh(cells, grid=1000)
        assert str(caught.value) == want, n
        kinds[kind] += 1
        # the same cells from left to right: another pair would come first
        order = sorted(range(len(ints)), key=lambda k: ints[k][0])
        _, ja, jb = records_by_double_loop([ints[k] for k in order], [zs[k] for k in order])
        other_first += {order[ja], order[jb]} != {ka, kb}
    assert min(kinds.values()) >= 10 and other_first >= 10, (kinds, other_first)
    log("test_AD_123a_neighbours_fault", "60 meshes", kinds=kinds, other_first=other_first)


def test_AD_123a_neighbours_count(monkeypatch):
    """WP-08s Sec. 6: on 60 x 60 equal cells `_inner_edge` is called at most 5 times per cell
    (all pairs would be 1800 times)."""
    calls = []
    inner_edge = mom._inner_edge

    def counted(*args):
        calls.append(args[2:])
        return inner_edge(*args)

    monkeypatch.setattr(mom, "_inner_edge", counted)
    ints = [(c, r, c + 1, r + 1) for r in range(60) for c in range(60)]
    mesh = mom.Mesh(in_metres(ints, [0.0] * len(ints)), grid=1000)
    assert len(mesh.rooftops) == 2 * 60 * 59
    assert len(mesh.rooftops) <= len(calls) <= 5 * len(ints)
    log("test_AD_123a_neighbours_count", "60 x 60", calls=len(calls), cells=len(ints))


# ===================================================================== AD-126 (iv)


VAC = tl.Stack([tl.Layer(1, 1, 1, 1)], [], "halfspace", "halfspace")
OMEGA = 2.0 * math.pi * 1.0e9
K0 = R.k0_of(OMEGA)
# Reference values printed (repr) by the code at the WP-09a-1 merge commit
# b7dec6aaabc85f440e7079e086a51d863faf0c3d before any change to pymom/ (WP-09a-2 Sec. 6.2;
# script not published).
REF_ROOFTOPS = ((4, 2, "x"), (2, 0, "x"), (1, 3, "x"), (4, 1, "y"), (2, 3, "y"))
REF_C_UPPER = [
    (0.03975190993084435-4851.204600021276j), (0.02641703629410721+1083.115818371412j),
    (0.019750174743444725-1198.4316353147426j), (-2.409966391032614e-07-2362.804648831359j),
    (1.9279182248154378e-07+1291.4649485529317j), (0.03975190994036544-4851.204596532235j),
    (0.01974863452709081+65.40377744423839j), (-6.264979640241928e-07-274.37407160028715j),
    (-1.927918304640933e-07-1291.4649473653085j), (0.03975190994033352-4851.2045965322395j),
    (2.4098713188675637e-07+2362.80464653334j), (-1.9279183844664285e-07-1291.4649473653112j),
    (0.022112131350837148-5323.017894811382j), (0.00877687010807845-598.4952963167307j),
    (0.015445079080233298-3180.7983358657743j)]
REF_NEAR, REF_FAR = 42, 4
REF_B = [
    (0.0014998901882529027+0.0007499450941264513j), (0.001499890188252904+0.000749945094126452j),
    (0.0014992313756512154+0.0007496156878256077j),
    (3.1436524578851904e-06-2.0957683052567937e-06j),
    (1.2570467675827157e-05-8.380311783884771e-06j)]
REF_J = [
    ((-100.00000000000001+200.00000000000003j), 0j),
    ((250.00000000000003+0j), (50.00000000000001-150j)),
    ((250+150.00000000000003j), (-150+50.00000000000001j)),
    ((250.00000000000003+0j), (-150+50.00000000000001j)),
    ((350-50.00000000000001j), (50.00000000000001-150j))]


def test_AD_126_unchanged():
    """Sec. 6.2 e (D115, AD-126 oracle (iv)): on a 5-cell mesh on the 1 nm grid in vacuum with
    closed-form kernels, the 15 entries i <= j of C, b_i and the cell currents agree with the
    values printed by the base code, per array max |value - ref| <= REL_UNCHANGED max |ref|;
    rooftops, near and far pair counts equal. The literals are those of the product rule
    ("pair_rule" "product"; WP-08j-1 Sec. 6.1)."""
    kernels = {("g_a_xx", 0.0, 0.0): R.ClosedFormKernel("g_a_xx", K0, 1.0),
               ("k_phi", 0.0, 0.0): R.ClosedFormKernel("k_phi", K0, 1.0)}
    xs = (0.0, 1e-3, 3e-3, 4e-3)
    ys = (0.0, 1e-3, 2e-3)
    order = ((2, 0), (0, 1), (1, 0), (1, 1), (0, 0))
    cells = [(xs[c], ys[r], xs[c + 1], ys[r + 1], 0.0) for c, r in order]
    mesh = mom.Mesh(cells)
    assert mesh.cells == tuple(cells)  # the case is on the grid
    R.record_invariants(mesh)
    assert mesh.rooftops == REF_ROOFTOPS
    result = mom.z_matrix(mesh, kernels, VAC, OMEGA, z_s=0.02 + 0.01j,
                          orders={"pair_rule": "product"}, engine="python")
    n = len(mesh.rooftops)
    c_upper = np.array([result.matrix[i, j] for i in range(n) for j in range(i, n)])
    assert (result.near_pairs, result.far_pairs) == (REF_NEAR, REF_FAR)

    def field(x, y, z):
        return ((1 + 0.5j) * math.cos(K0 * y), (0.3 - 0.2j) * math.sin(K0 * x))

    b = np.array([mom.b_element(mesh, i, field).value for i in range(n)])
    alpha = np.array([0.7 - 0.1j, -0.2 + 0.4j, 0.5, 0.1 - 0.3j, -0.6 + 0.2j])
    j_cells = mom.cell_currents(mesh, alpha)
    deviations = {}
    for name, value, ref in (("C", c_upper, np.array(REF_C_UPPER)), ("b", b, np.array(REF_B)),
                             ("J", j_cells, np.array(REF_J))):
        assert value.shape == ref.shape, name
        deviation = float(np.max(np.abs(value - ref)) / np.max(np.abs(ref)))
        deviations[name] = deviation
        assert deviation <= REL_UNCHANGED, (name, deviation)
    log("test_AD_126_unchanged", "5 cells, vacuum", rel=deviations, tol=REL_UNCHANGED,
        near=result.near_pairs, far=result.far_pairs)
