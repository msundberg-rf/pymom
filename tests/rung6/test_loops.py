"""WP-10b: the loop unknowns `pymom.mom._loop_unknowns` (AR-062a, `spec/algorithms/
loop-unknowns.md`). Oracles in integers: the counts from the graph of cells and rooftops, the charge
of every cell of every closed path, and the rank of T modulo a prime.

The mesh "hairpin(h, k)" as in WP-10a (`tests/native`); "cross4": two lines of 1.6 mm that cross,
with a line end (port) at each of the four ends.
"""

import functools

import numpy as np
import pytest

from pymom import mom, tl
from pymom.circuit import LineEnd, mesh_circuit

H = 0.762e-3
PRIME = 2**31 - 1

# (x, y, width, height) in mm
HAIRPIN = ((4, 4, 5.6, 1.6), (4, 5.6, 1.6, 16.4), (8, 5.6, 1.6, 16.4), (10.6, 20.4, 5.6, 1.6),
           (10.6, 4, 1.6, 16.4), (14.6, 4, 1.6, 16.4), (17.2, 4, 5.6, 1.6), (17.2, 5.6, 1.6, 16.4),
           (21.2, 5.6, 1.6, 16.4), (0, 6.2, 4, 1.6), (22.8, 6.2, 4, 1.6))


def stack():
    eps = 3.66 * (1 - 0.0037j)
    return tl.Stack([tl.Layer(eps, eps, 1, 1), tl.Layer(1, 1, 1, 1)], [H], bottom="pec",
                    top="halfspace", z_bottom=0.0)


def box(x, y, width, height, z=H):
    x0, y0 = x * 1e-3, y * 1e-3
    x1, y1 = (x + width) * 1e-3, (y + height) * 1e-3
    return ([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z)


@functools.lru_cache(maxsize=None)
def hairpin(h, k):
    ports = [LineEnd(0.0, 7e-3, H, 0.0, width=1.6e-3),
             LineEnd(26.8e-3, 7e-3, H, 0.0, width=1.6e-3)]
    return mesh_circuit([box(*r) for r in HAIRPIN], ports, stack(), 3.8e9, h * 1e-3, k).mesh


@functools.lru_cache(maxsize=None)
def cross4():
    metal = [box(4, 8.2, 5.2, 1.6), box(10.8, 8.2, 5.2, 1.6), box(9.2, 8.2, 1.6, 1.6),
             box(9.2, 3, 1.6, 5.2), box(9.2, 9.8, 1.6, 5.2)]
    ports = [LineEnd(4e-3, 9e-3, H, 0.0, width=1.6e-3), LineEnd(16e-3, 9e-3, H, 0.0, width=1.6e-3),
             LineEnd(10e-3, 3e-3, H, 0.0, width=1.6e-3), LineEnd(10e-3, 15e-3, H, 0.0,
                                                                 width=1.6e-3)]
    return mesh_circuit(metal, ports, stack(), 3.8e9, 0.8e-3, 1).mesh


def grid_mesh(nx, ny, missing=(), z=H, shift=(0, 0)):
    """A mesh of unit cells (1 mm) of a grid nx x ny without the cells `missing`."""
    dx, dy = shift
    return [((i + dx) * 1e-3, (j + dy) * 1e-3, (i + 1 + dx) * 1e-3, (j + 1 + dy) * 1e-3, z)
            for j in range(ny) for i in range(nx) if (i, j) not in set(missing)]


SHAPES = {
    "full": (grid_mesh(4, 3), 6),
    "ring": (grid_mesh(3, 3, [(1, 1)]), 1),
    "two_holes": (grid_mesh(7, 5, [(1, 1), (1, 2), (4, 2), (5, 2)]), None),
    "slots": (grid_mesh(9, 9, [(i, j) for i in (1, 3, 5, 7) for j in (1, 3, 5, 7)]), None),
    "corner_touch": (grid_mesh(2, 2) + grid_mesh(2, 2, shift=(2, 2)), 2),
    "line": (grid_mesh(7, 1), 0),
    "one_cell_ring": (grid_mesh(5, 4, [(i, j) for i in (1, 2, 3) for j in (1, 2)]), 1),
    "tee": (grid_mesh(5, 1) + grid_mesh(1, 4, shift=(2, 1)), 0),
    "two_levels": (grid_mesh(3, 3) + grid_mesh(4, 4, [(1, 1)], z=H / 2, shift=(0.5, 0.5)), None),
    "one_cell": (grid_mesh(1, 1), 0),
    "touching_holes": (grid_mesh(4, 4, [(1, 1), (2, 2)]), None),
}


def pieces_of(cells, roofs):
    parent = list(range(cells))

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for plus, minus in roofs:
        parent[find(plus)] = find(minus)
    return len({find(n) for n in range(cells)})


def rank_modulo(columns, prime=PRIME):
    """The rank of the columns {row: value} over the field of `prime`."""
    pivots, rank = {}, 0
    for column in columns:
        column = {r: v % prime for r, v in column.items() if v % prime}
        while column:
            top = max(column)
            if top not in pivots:
                pivots[top] = column
                rank += 1
                break
            other = pivots[top]
            factor = column[top] * pow(other[top], -1, prime) % prime
            for r, v in other.items():
                new = (column.get(r, 0) - factor * v) % prime
                if new:
                    column[r] = new
                else:
                    column.pop(r, None)
    return rank


def check(result, cells, roofs, name):
    """The counts, no charge in any cell of a closed path, the rank."""
    total = len(roofs)
    closed = total - cells + pieces_of(cells, roofs)
    assert result.loops == closed, name
    assert result.start.dtype == np.int64 and result.row.dtype == np.int32
    assert result.sign.dtype == np.int8 and result.place.shape == (total, 2)
    assert result.start.shape == (total + 1,) and result.start[0] == 0
    assert result.start[-1] == len(result.row) == len(result.sign)
    assert (np.diff(result.start) >= 1).all()
    columns = []
    for j in range(total):
        rows = result.row[result.start[j]:result.start[j + 1]].tolist()
        signs = result.sign[result.start[j]:result.start[j + 1]].tolist()
        assert len(set(rows)) == len(rows), name
        assert set(signs) <= {-1, 1}
        columns.append(dict(zip(rows, signs)))
    for column in columns[:closed]:
        charge = {}
        for i, s in column.items():
            plus, minus = roofs[i]
            charge[plus] = charge.get(plus, 0) + s
            charge[minus] = charge.get(minus, 0) - s
        assert set(charge.values()) <= {0}, name
    # the rooftops of the tree are single
    for column in columns[closed:]:
        assert len(column) == 1 and list(column.values()) == [1]
    assert rank_modulo(columns) == total, name
    return columns


def roofs_of(mesh):
    return [(r[0], r[1]) for r in mesh.rooftops]


@pytest.mark.parametrize("name", list(SHAPES))
def test_AR_062a_counts(name):
    cells, loops = SHAPES[name]
    mesh = mom.Mesh(tuple(cells))
    result = mom._loop_unknowns(mesh)
    roofs = roofs_of(mesh)
    check(result, len(mesh.cells), roofs, name)
    if loops is not None:
        assert result.loops == loops
    # the places lie inside the extent of the metal
    if roofs:
        x = [c[0] for c in mesh.cells] + [c[2] for c in mesh.cells]
        y = [c[1] for c in mesh.cells] + [c[3] for c in mesh.cells]
        assert (result.place[:, 0] >= min(x)).all() and (result.place[:, 0] <= max(x)).all()
        assert (result.place[:, 1] >= min(y)).all() and (result.place[:, 1] <= max(y)).all()


@pytest.mark.parametrize("name", ["hairpin_1", "hairpin_2", "hairpin_coarse", "cross4"])
def test_AR_062a_counts_circuits(name):
    mesh = (hairpin(0.8, 1) if name == "hairpin_1" else hairpin(0.8, 2) if name == "hairpin_2"
            else hairpin(1.6, 1) if name == "hairpin_coarse" else cross4())
    result = mom._loop_unknowns(mesh)
    check(result, len(mesh.cells), roofs_of(mesh), name)
    assert result.loops > 0


def test_AR_062a_counts_places():
    """The places: a corner loop at its corner, the others in the middle of their side."""
    mesh = mom.Mesh(tuple(grid_mesh(3, 3, [(1, 1)]) + grid_mesh(2, 2, shift=(5, 0))))
    result = mom._loop_unknowns(mesh)
    check(result, len(mesh.cells), roofs_of(mesh), "places")
    assert result.loops == 2
    assert result.place[0] == pytest.approx((6e-3, 1e-3))  # the corner loop comes first
    for j in range(result.loops, len(mesh.rooftops)):
        i = int(result.row[result.start[j]])
        plus, minus = mesh.rooftops[i][:2]
        a, b = mesh.cells[plus], mesh.cells[minus]
        middle = ((max(a[0], b[0]) + min(a[2], b[2])) / 2, (max(a[1], b[1]) + min(a[3], b[3])) / 2)
        assert result.place[j] == pytest.approx(middle)


@pytest.mark.parametrize("seed", range(40))
def test_AR_062a_counts_missing_rooftops(seed):
    """Metals with holes and missing rooftops, through the private helper (AR-062a)."""
    rng = np.random.default_rng(seed)
    nx, ny = int(rng.integers(2, 9)), int(rng.integers(2, 9))
    levels = int(rng.integers(1, 3))
    cells, place = [], {}
    for level in range(levels):
        for j in range(ny):
            for i in range(nx):
                if rng.random() < 0.85:
                    place[level, i, j] = len(cells)
                    cells.append((i, j, i + 1, j + 1, level))
    roofs = []
    for (level, i, j), c in place.items():
        for other in ((level, i + 1, j), (level, i, j + 1)):
            if other in place and rng.random() < 0.8:
                pair = (c, place[other])
                roofs.append(pair if rng.random() < 0.5 else pair[::-1])
    order = rng.permutation(len(roofs))
    roofs = [roofs[i] for i in order]
    result = mom._loops_of(cells, roofs, 1000)
    check(result, len(cells), roofs, f"seed {seed}")


def test_AR_062a_counts_empty():
    result = mom._loop_unknowns(mom.Mesh(((0.0, 0.0, 1e-3, 1e-3, H),)))
    assert result.loops == 0 and result.start.tolist() == [0] and result.row.shape == (0,)
    assert result.place.shape == (0, 2)
