"""WP-10d-2: the integrals of the port excitation in C++ (native/src/port.cpp, `port_integrals` of
pymom/_native.py) and `engine` of `b_filament`, `port_impedance` and their callers. The oracle is
the Python way, for single integrals `mom._pair`. Limits: WP-10d-2 Sec. 6. The far rule of both ways
against the product rule: tests/rung6/test_port_impedance.py, `test_AD_152_far_rule`.

Boards: on 0.762 mm of eps_r 3.66 (1 - 0.0037j) over `pec`, at 2.45 GHz; the second level is 0.5 mm
higher, in air. Comparisons print "R10LOG {json}" (run with -s).
"""

import copy
import dataclasses
import functools
import inspect
import math
import sys
import types

import numpy as np
import pymom_native
import pytest
import test_native_fill as F
from test_native_connection import WORDS, fail

from pymom import _native, deembed, mom, ports, refine, sweep, tl
from pymom.circuit import LineEnd, mesh_circuit
from pymom.ports import FilamentPort

MM = 1.0e-3
H = F.H
UPPER = H + 0.5 * MM
B_LIMIT = 1.0e-12
"""Of b, Z_dir and I_P between the two ways, of the largest entry (Sec. 6)."""
Z_LIMIT = 1.0e-9
"""Of Z between the two ways, of the largest entry (Sec. 6)."""
OWN_LIMIT = 1.0e-10
"""Of one integral between the two ways, of itself, for h >= 0.5 mm (Sec. 6)."""
A = 1.5 * MM


def cells(columns, rows, a, z, x0=0.0, y0=0.0):
    return [(x0 + i * a, y0 + j * a, x0 + (i + 1) * a, y0 + (j + 1) * a, z)
            for j in range(rows) for i in range(columns)]


def at(column, row, s=None, a=A, x0=0.0):
    """A port at the centre of a cell of `cells`."""
    return FilamentPort(x0 + (column + 0.5) * a, (row + 0.5) * a, H, 0.0, s=s)


def l_patch():
    """6 x 3 and 3 x 3 cells, in one mesh of more than one row of cells per feed: ports in
    neighbouring cells, one far away, and one whose feed area is 3 x 3 cells and holds the cell of
    another port."""
    mesh = mom.Mesh(cells(6, 3, A, H) + cells(3, 3, A, H, 0.0, 3 * A))
    return mesh, [at(0, 0), at(1, 0), at(5, 2), at(1, 4, s=3 * A), at(1, 3)]


def two_levels():
    """A second level above, cells of other sizes, shifted."""
    upper = [(x + 0.9 * MM, y + 0.4 * MM, x + 0.9 * MM + w, y + 0.4 * MM + 1.1 * MM, UPPER)
             for y in (0.0, 1.1 * MM) for x, w in ((0.0, 0.8 * MM), (0.8 * MM, 2.0 * MM),
                                                   (2.8 * MM, 1.2 * MM))]
    return mom.Mesh(cells(4, 3, A, H) + upper), [at(1, 1), at(3, 2)]


def alone():
    """A line of four cells, first and last in the list a cell without a rooftop, both of sides of
    their own, with ports in both and in the line."""
    line = cells(4, 1, A, H)
    mesh = mom.Mesh([(9.0 * MM, 0.2 * MM, 9.7 * MM, 1.1 * MM, H), *line,
                     (6.1 * MM, 0.2 * MM, 6.5 * MM, 1.5 * MM, H)])
    return mesh, [at(0, 0), FilamentPort(9.3 * MM, 0.5 * MM, H, 0.0),
                  FilamentPort(6.3 * MM, 0.8 * MM, H, 0.0)]


def one_rooftop():
    return F.strip(2), [FilamentPort(0.5 * MM, 0.5 * MM, H, 0.0)]


def hairpin():
    """The hairpin filter with its two feed lines, cells up to 1.6 mm: more than one block."""
    metal = [([(x * MM, y * MM), ((x + w) * MM, y * MM), ((x + w) * MM, (y + h) * MM),
               (x * MM, (y + h) * MM)], H) for x, y, w, h in F.RECTS]
    ends = [LineEnd(0.0, 7.0 * MM, H, 0.0, width=1.6 * MM),
            LineEnd(26.8 * MM, 7.0 * MM, H, 0.0, width=1.6 * MM)]
    made = mesh_circuit(metal, ends, F.stack(), 3.8e9, 0.8 * MM, 1)
    return made.mesh, list(made.ports)


def large():
    """30 x 20 cells, more than one task (8 blocks, 512 cells) per feed cell: ports in the first and
    in the last cell and in between."""
    return mom.Mesh(cells(30, 20, A, H)), [at(0, 0), at(29, 19), at(14, 9)]


BOARDS = {"l_patch": l_patch, "two_levels": two_levels, "alone": alone, "hairpin": hairpin,
          "one_rooftop": one_rooftop, "large": large}


@functools.lru_cache(maxsize=None)
def board(name):
    """mesh, ports, the arguments after the ports of `port_impedance`, the port tables."""
    mesh, port_list = BOARDS[name]()
    kernels = F.kernels_of(mesh)
    port_tables = ports.port_kernels(mesh, port_list, kernels, F.stack(), F.OMEGA)
    matrix = mom.z_matrix(mesh, kernels, F.stack(), F.OMEGA, engine="python")
    return mesh, port_list, (matrix, kernels, port_tables, F.stack(), F.OMEGA), port_tables


def excited(name, engine="auto", port=0, **options):
    """`b_filament` of one port of a board."""
    mesh, port_list, _, port_tables = board(name)
    return ports.b_filament(mesh, port_list[port], options.pop("port_tables", port_tables),
                            F.stack(), F.OMEGA, engine=engine, **options)


def impedance(name, engine="auto", port_tables=None, matrix=None):
    """`port_impedance` of all ports of a board."""
    mesh, port_list, (of_board, kernels, built, *rest), _ = board(name)
    return ports.port_impedance(mesh, port_list, of_board if matrix is None else matrix, kernels,
                                built if port_tables is None else port_tables, *rest,
                                engine=engine)


def difference(found, expected):
    assert found.shape == expected.shape
    return float(np.max(np.abs(found - expected))) / float(np.max(np.abs(expected)))


COUNTS = ("feed_cells", "feed_area", "side", "near", "far", "max_cell_d", "reported", "settings")


# ---------------------------------------------------------------------- both ways, the same numbers


@pytest.mark.parametrize("name", BOARDS)
def test_AD_152_engines(name):
    """AD-152: b of every port alone: 1e-12 of the largest; counts and reports `==`."""
    for n in range(len(board(name)[1])):
        reference = excited(name, "python", n)
        assert (reference.engine, reference.engine_reason) == ("python", "")
        for engine in ("auto", "native"):
            found = excited(name, engine, n)
            assert (found.engine, found.engine_reason) == ("native", "")
            of_b = difference(found.b, reference.b)
            F.log("AD_152_engines", board=name, port=n, N=len(found.b), b=of_b)
            assert of_b <= B_LIMIT
            for field in COUNTS:
                assert getattr(found, field) == getattr(reference, field), field


@pytest.mark.parametrize("name", BOARDS)
def test_AD_153_engines(name):
    """AD-153: b, Z_dir and Z of all ports, in the same, neighbouring and far cells and on cells
    without a rooftop; counts and reports `==`. Z_dir is symmetric to the last bit on these boards;
    ports with several feed cells can differ by the order of the sums (1e-16)."""
    reference = impedance(name, "python")
    for engine in ("auto", "native"):
        found = impedance(name, engine)
        assert (found.engine, found.engine_reason) == ("native", "")
        of = {field: difference(getattr(found, field), getattr(reference, field))
              for field in ("b", "z_dir", "z")}
        F.log("AD_153_engines", board=name, **of)
        assert of["b"] <= B_LIMIT and of["z_dir"] <= B_LIMIT and of["z"] <= Z_LIMIT
        assert np.array_equal(found.z_dir, found.z_dir.T)
        for field in (*COUNTS, "reactance_estimate"):
            assert getattr(found, field) == getattr(reference, field), field
        for n in range(len(found.feed_cells)):  # of two feed cells the value of the lower index
            assert difference(found.b[:, n], excited(name, engine, n).b) <= B_LIMIT


def test_AD_153_engines_no_rooftop():
    """A port on a cell without a rooftop: its Z_dir_jj is there by both ways, its b too. Between two
    such ports as well. N = 0 is refused with the same message."""
    mesh, port_list, *_ = board("alone")
    lone = [n for n, one in enumerate(impedance("alone").feed_cells) if one[0] in (0, 5)]
    assert len(lone) == 2
    for engine in ("python", "native"):
        result = impedance("alone", engine)
        assert np.all(np.abs(result.z_dir) > 0.0) and np.all(np.abs(result.b) > 0.0)
        assert result.near + result.far == 3 * 4 + 3  # the line, and three pairs of the two cells
    messages = set()
    single = mom.Mesh([mesh.cells[1]])
    empty = mom.MatrixResult(matrix=np.zeros((0, 0), dtype=complex), near_pairs=0, far_pairs=0,
                             max_cell_d=0.0, reported=(), settings={})
    for engine in ("auto", "native", "python"):
        with pytest.raises(ValueError) as error:
            ports.port_impedance(single, port_list[:1], empty, {}, {}, F.stack(), F.OMEGA,
                                 engine=engine)
        messages.add(str(error.value))
    assert len(messages) == 1, messages


def by_hand(mesh, stack, omega, port_tables, feeds):
    """b of a port on the feed cells `feeds` as port-excitation.md Sec. 4.3 writes it, from single
    integrals on the absolute cells, and (near, far, max_cell_d) of its pairs, each unordered pair of
    a feed cell and a cell of a rooftop once: by `mom._classify` and the distances of the two levels
    to the planes of the stack. Independent of `ports._port_pairs` and `ports._near_pairs`."""
    all_cells, values, near, largest = mesh.cells, {}, 0, 0.0
    z_p = all_cells[feeds[0]][4]
    for e in feeds:
        for p in {cell for plus, minus, _ in mesh.rooftops for cell in (plus, minus)}:
            lo, hi = min(e, p), max(e, p)
            if (lo, hi) in values:
                continue
            one, two = all_cells[lo], all_cells[hi]
            values[lo, hi] = mom.cell_pair_integral(port_tables["p_phi", 0.0, z_p, all_cells[p][4]],
                                                    stack, one, "1", two, "1").value
            if mom._classify(one, two)[0]:
                near += 1
                d = min(abs(plane - cell[4]) for cell in (one, two) for plane in stack.heights
                        if math.isfinite(plane) and plane != cell[4])
                largest = max(largest, *((cell[k + 2] - cell[k]) / d for cell in (one, two)
                                         for k in (0, 1)))

    def area(cell):
        x0, y0, x1, y1, _ = all_cells[cell]
        return (x1 - x0) * (y1 - y0)

    b = [sum(sign * values[min(e, p), max(e, p)] / area(p) for e in feeds
             for p, sign in ((plus, 1.0), (minus, -1.0))) for plus, minus, _ in mesh.rooftops]
    return (np.array(b) / sum(map(area, feeds)) / (1j * omega * tl.EPS_0),
            (near, len(values) - near, largest))


def check_by_hand(name, mesh, stack, port, feeds):
    kernels = mom.mesh_kernels(mesh, stack, F.OMEGA, tau_tab=1.0e-5)
    port_tables = ports.port_kernels(mesh, [port], kernels, stack, F.OMEGA)
    b, (near, far, largest) = by_hand(mesh, stack, F.OMEGA, port_tables, feeds)
    for engine in ("python", "native"):
        found = ports.b_filament(mesh, port, port_tables, stack, F.OMEGA, engine=engine)
        assert found.engine == engine and found.feed_cells == feeds
        of_b = difference(found.b, b)
        F.log("AD_152_pairs", board=name, engine=engine, b=of_b, near=near, far=far,
              max_cell_d=largest)
        assert of_b <= B_LIMIT
        assert (found.near, found.far) == (near, far)
        assert found.max_cell_d == pytest.approx(largest, rel=1.0e-12)
    return near, far, largest


def test_AD_152_pairs_mixed_feed():
    """AD-152: a feed area over the end of a line and a cell without a rooftop beside it: b and the
    counts against the sum by hand (`by_hand`). The end of the line comes first in the mesh, so the
    pair of the two feed cells belongs to b in the order that comes second."""
    line = cells(4, 1, A, H)
    lone = (4 * A + 0.1 * MM, 0.0, 5 * A + 0.1 * MM, 0.9 * A, H)
    mesh = mom.Mesh([*line, lone])
    assert len(mesh.rooftops) == 3
    port = FilamentPort(4 * A - 0.1 * MM, 0.5 * A, H, 0.0, s=2.0 * A)
    near, far, _ = check_by_hand("mixed_feed", mesh, F.stack(), port, (3, 4))
    assert near + far == 8 and near == 2  # with a pair of the lone cell with itself: 9 and 3


def test_AD_152_pairs_upper_level():
    """AD-152: `max_cell_d` where the upper level lies closer to another interface than the level of
    the ports to any (D97): b, counts and `max_cell_d` by hand."""
    upper = H + 0.5 * MM
    air = tl.Layer(1, 1, 1, 1)
    eps = 3.66 * (1 - 0.0037j)
    stack = tl.Stack([tl.Layer(eps, eps, 1, 1), tl.Layer(2.2, 2.2, 1, 1), air],
                     [H, upper + 0.05 * MM], "pec", "halfspace", z_bottom=0.0)
    mesh = mom.Mesh(cells(4, 1, A, H) + cells(3, 1, A, upper, 0.3 * MM, 0.2 * MM))
    *_, largest = check_by_hand("upper_level", mesh, stack, at(1, 0), (1,))
    assert largest == pytest.approx(A / (0.05 * MM), rel=1.0e-9)


@pytest.mark.parametrize("orders", [{"far_tol": 1.0e-6}, {"pair_tol": 1.0e-5}])
def test_AD_152_engines_orders(orders):
    """The tolerances of `orders` reach the C++: they change b, by both ways alike."""
    plain, reference = excited("l_patch", "native"), excited("l_patch", "python", orders=orders)
    found = excited("l_patch", "native", orders=orders)
    assert difference(found.b, reference.b) <= B_LIMIT < difference(found.b, plain.b)
    assert found.settings == reference.settings and orders.items() <= found.settings.items()


# --------------------------------------------------------------------------- the integrals themselves


def mixed_mesh():
    """Cells of unequal sides on two levels, some of them apart, more than two blocks in all."""
    x = np.cumsum([0.0, 1.0, 0.6, 1.7, 0.4, 0.9, 2.2, 1.0, 1.3]) * MM
    y = np.cumsum([0.0, 0.8, 1.9, 0.5, 1.2, 1.0, 0.7, 1.1, 2.0, 0.6]) * MM
    grid = [(x[i], y[j], x[i + 1], y[j + 1]) for j in range(9) for i in range(8)]
    apart = [(40.0 * MM, 3.0 * MM, 43.0 * MM, 5.0 * MM), (20.0 * MM, 0.0, 20.5 * MM, 0.8 * MM)]
    upper = [tuple(one + 0.3 * MM for one in cell) for cell in grid[:40]]
    return mom.Mesh([(*map(float, cell), z) for part, z in ((grid + apart, H), (upper, UPPER))
                     for cell in part])


def integrals(mesh, of_level, feeds, *, given=None, in_plan=None, **options):
    plan = mom._cell_plan(mesh, np.arange(len(mesh.cells)) if in_plan is None else in_plan,
                          np.zeros((2, len(mesh.cells)), dtype=np.int64))
    return _native.port_integrals(mesh, F.stack(), of_level, given or {}, plan,
                                  np.array(feeds, dtype=np.int64), **options)


@functools.lru_cache(maxsize=None)
def mixed():
    mesh = mixed_mesh()
    kernels = F.kernels_of(mesh)
    port_tables = ports.port_kernels(mesh, [FilamentPort(0.5 * MM, 0.4 * MM, H, 0.0)], kernels,
                                     F.stack(), F.OMEGA)
    assert mesh.levels == (H, UPPER)
    return mesh, {n: port_tables["p_phi", 0.0, H, z] for n, z in enumerate(mesh.levels)}


def test_native_port_integrals():
    """Every I_P of five feed cells with every cell against `mom._pair`: close and far, one level and
    two, the feed cell with the lower and with the higher index, with itself. `close` is the rule
    of `mom._pair`. A cell that is not in the mesh of the call: 0 and False."""
    mesh, of_level = mixed()
    feeds = (0, 9, 41, 71, 72)
    values, close = integrals(mesh, of_level, feeds)
    assert values.shape == close.shape == (5, len(mesh.cells))
    assert values.dtype == complex and close.dtype == bool
    expected, rules = np.empty_like(values), np.empty_like(close)
    for row, feed in enumerate(feeds):
        for cell in range(len(mesh.cells)):
            table = of_level[int(mesh.cell_level[cell])]
            _, p, q = mom._relative_cells(mesh, min(feed, cell), max(feed, cell))
            one = mom._pair(((table.kind, table, (("1", "1"),)),), F.stack(), p, q, {})[
                table.kind, "1", "1"]
            expected[row, cell], rules[row, cell] = one.value, "pair_tol" in one.orders
    assert np.array_equal(close, rules)
    index = np.arange(len(mesh.cells))[None, :]
    upper = mesh.cell_level[None, :] == 1
    of = np.array(feeds)[:, None]
    for close_ones in (True, False):
        for level in (False, True):
            for lower in (True, False):  # the feed cell has the lower index
                chosen = (close == close_ones) & (upper == level) & ((of < index) == lower)
                assert chosen.any() or (level and not lower)  # the upper cells come last
    errors = np.abs(values - expected)
    largest = float(errors.max() / np.abs(expected).max())
    own = float((errors / np.abs(expected)).max())
    F.log("native_port_integrals", pairs=values.size, close=int(close.sum()), largest=largest,
          own=own)
    assert largest <= B_LIMIT and own <= OWN_LIMIT
    some = np.delete(np.arange(len(mesh.cells)), 73)  # without the other cell without a rooftop
    fewer, fewer_close = integrals(mesh, of_level, (9, 72), in_plan=some)
    assert not fewer[:, 73].any() and not fewer_close[:, 73].any()
    assert np.array_equal(fewer[:, some], values[np.ix_((1, 4), some)])
    assert np.array_equal(fewer_close[:, some], close[np.ix_((1, 4), some)])


def test_native_port_threads():
    """1, 2, 7 and 28 threads give the same bits, more threads than tasks too, also with more than
    one task per feed cell."""
    of_large = board("large")
    large_tables = {0: of_large[3]["p_phi", 0.0, H, H]}
    for mesh, of_level, feeds in ((*mixed(), tuple(range(0, 72, 5))), (*mixed(), (9,)),
                                  (of_large[0], large_tables, (0, 284, 599))):
        values, close = integrals(mesh, of_level, feeds, threads=1)
        for threads in (2, 7, 28):
            again, again_close = integrals(mesh, of_level, feeds, threads=threads)
            assert np.array_equal(again, values) and np.array_equal(again_close, close)


def native_arguments(monkeypatch):
    """The arguments that `pymom_native.port_integrals` gets for the two-level board, and the
    function."""
    seen, original = [], pymom_native.port_integrals
    with monkeypatch.context() as patch:
        patch.setattr(pymom_native, "port_integrals",
                      lambda *args: seen.append(args) or original(*args))
        impedance("two_levels", "native")
    (args,) = seen
    return list(args), original


def test_native_port_arguments(monkeypatch):
    """The call into the module checks what would make it read outside its arrays."""
    args, call = native_arguments(monkeypatch)
    feed, size = args[10], args[11]
    values, close, report = call(*args)
    assert values.shape == close.shape == (len(feed), size)
    assert set(report) == {"classes", "seconds_close", "seconds_blocks"} and report["classes"] > 0
    int64 = functools.partial(np.array, dtype=np.int64)
    changes = [("ascend", {10: feed[::-1].copy()}), ("ascend", {10: int64([feed[0], feed[0]])}),
               ("not in the mesh", {10: int64([-1])}), ("not in the mesh", {10: int64([size])}),
               ("feed", {10: int64([[feed[0]]])}), ("below a cell", {11: size - 1}),
               ("threads", {12: 0}), ("no table", {1: [None] * len(args[1])})]
    for text, change in changes:
        with pytest.raises(ValueError, match=text):
            call(*(change.get(n, one) for n, one in enumerate(args)))
    none = call(*(int64([]) if n == 10 else one for n, one in enumerate(args)))
    assert none[0].shape == (0, size)


def test_native_port_kept(monkeypatch):
    """The points and weights: those of the matrix where the caller has them, else the ones kept
    from the call before; a cell without a rooftop, whose sides the matrix does not know, never
    changes those of the matrix; after an error none are kept."""
    makes, original = [], mom._axis_rules

    def counted(*args):
        makes.append(None)
        return original(*args)

    monkeypatch.setattr(mom, "_axis_rules", counted)
    monkeypatch.setattr(_native, "_KEPT", _native._Kept())
    for name, own in (("l_patch", True), ("alone", False)):
        mesh, port_list, (_, kernels, *rest), _ = board(name)
        prepared = _native.Prepared()
        light = _native.native_matrix(mesh, kernels, F.stack(), F.OMEGA, prepared=prepared)
        light = _native.NativeMatrix(len(mesh.rooftops), light.settings)
        sides, data = prepared.sides, prepared.data
        makes.clear()
        for repeat in range(2):
            ports._port_excitation(mesh, port_list, light, kernels, *rest, prepared=prepared)
            assert prepared.sides == sides and prepared.data is data
            assert bool(makes) == (not own and repeat == 0)
            makes.clear()
    kept = _native._KEPT.prepared
    assert kept is not None
    with monkeypatch.context() as patch:
        F.poisoned(patch, "far")
        with pytest.raises(ValueError):
            excited("alone", "native", 1)
    assert _native._KEPT.prepared is None


# ------------------------------------------------------------------------------ the choice of the way


def with_table(name, change):
    """The port tables of a board with `change` applied to that of the ports' level."""
    port_tables = dict(board(name)[3])
    port_tables["p_phi", 0.0, H, H] = change(port_tables["p_phi", 0.0, H, H])
    return port_tables


def many_pieces(table):
    table = copy.copy(table)
    object.__setattr__(table, "starts", tuple(n * 1.0e-9 for n in range(256)))
    return table


def test_AD_153_engine_choice(monkeypatch):
    """Where the C++ cannot be used, "auto" takes Python and says why, "native" raises the same;
    "python" never touches the module; a bad word is refused before any work."""
    def absent(patch):
        patch.setitem(sys.modules, "pymom_native", None)

    def old(patch):
        patch.setattr(_native, "_processor", lambda: False)

    of_matrix = board("two_levels")[2][0]
    key = repr(("p_phi", 0.0, H, H))
    cases = [("not installed", absent, {}, None), ("the processor lacks", old, {}, None),
             ("product rule of the pairs", None, {"pair_rule": "product"}, None),
             ("product rule of the pairs", None, {"n_o": 8}, None),
             ("product rule of the far pairs", None, {"far_rule": "product"}, None),
             ("product rule of the far pairs", None, {"n_f": 5}, None),
             (f"{key} has no wavelength", None, {}, F.NoWavelength),
             (f"{key} is not a VoltageKernelTable", None, {}, F.Wrapped),
             (f"{key} has more than 255 pieces", None, {}, many_pieces)]
    for text, prepare, orders, change in cases:
        port_tables = None if change is None else with_table("two_levels", change)
        matrix = dataclasses.replace(of_matrix, settings=orders)
        calls = [functools.partial(impedance, "two_levels", port_tables=port_tables,
                                   matrix=matrix),
                 functools.partial(excited, "two_levels", orders=orders,
                                   port_tables=port_tables or board("two_levels")[3])]
        for call in calls:
            with monkeypatch.context() as patch:
                if prepare is not None:
                    prepare(patch)
                if change is many_pieces:  # only the choice is looked at
                    patch.setattr(ports, "_python_integrals", fail("Python"))
                    with pytest.raises(AssertionError, match="Python was called"):
                        call(engine="auto")
                    with pytest.raises(ValueError) as error:
                        call(engine="native")
                    assert text in str(error.value)
                    continue
                result = call(engine="auto")
                assert result.engine == "python" and text in result.engine_reason, text
                assert all(text not in one for one in result.reported)
                with pytest.raises(ValueError) as error:
                    call(engine="native")
                assert str(error.value) == result.engine_reason
                asked = call(engine="python")
                assert (asked.engine, asked.engine_reason) == ("python", "")
                assert np.array_equal(asked.b, result.b)
    with monkeypatch.context() as patch:  # "python" leaves the module alone
        patch.setattr(_native, "_module", fail("_native._module"))
        patch.setattr(_native, "why_not_ports", fail("_native.why_not_ports"))
        patch.setattr(_native, "port_integrals", fail("_native.port_integrals"))
        patch.setitem(sys.modules, "pymom_native", types.ModuleType("pymom_native"))
        for call in (excited, impedance):
            result = call("two_levels", "python")
            assert (result.engine, result.engine_reason) == ("python", "")
    for name in ("_check_mesh", "_cell_plan", "_check_orders"):
        monkeypatch.setattr(mom, name, fail(name))
    for call in (excited, impedance):
        for word in WORDS:
            with pytest.raises(ValueError, match="engine must be one of .*'auto'.*'native'.*"
                               "'python'"):
                call("two_levels", word)
    for function in (ports.b_filament, ports.port_impedance):
        parameter = inspect.signature(function).parameters["engine"]
        assert parameter.default == "auto" and parameter.kind is parameter.KEYWORD_ONLY


def test_AD_153_engine_choice_lengths():
    """More than 32 lengths L and L^2 > 10 N (D169): not by the C++; the lengths are those of the
    cells of the call, a feed cell without a rooftop included."""
    given = board("l_patch")[3]
    for lengths, unknowns, taken in ((32, 1, True), (33, 108, False), (33, 109, True)):
        reason = _native.why_not_ports(given, {}, lengths, unknowns)
        assert (reason is None) == taken
        assert taken or f"{lengths} different side lengths" in reason
    ends = np.cumsum([0.0] + [0.4 * MM + 1.0e-6 * n for n in range(32)]).tolist()
    line = [(a, 0.0, b, 0.4 * MM, H) for a, b in zip(ends, ends[1:])]
    inside = FilamentPort(ends[1] + 0.2 * MM, 0.2 * MM, H, 0.0)
    lone = FilamentPort(5.5 * MM, 6.0 * MM, H, 0.0)
    for further, port_list, engine in (((), [inside], "native"),
                                       (((5.0 * MM, 5.0 * MM, 6.0 * MM, 7.0 * MM, H),), [inside],
                                        "native"),
                                       (((5.0 * MM, 5.0 * MM, 6.0 * MM, 7.0 * MM, H),),
                                        [inside, lone], "python")):
        mesh = mom.Mesh([*line, *further])
        kernels = F.kernels_of(mesh)
        port_tables = ports.port_kernels(mesh, port_list, kernels, F.stack(), F.OMEGA)
        matrix = mom.MatrixResult(matrix=np.eye(len(mesh.rooftops), dtype=complex), near_pairs=0,
                                  far_pairs=0, max_cell_d=0.0, reported=(), settings={})
        result = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, F.stack(),
                                      F.OMEGA)
        assert result.engine == engine
        assert (result.engine_reason == "") == (engine == "native")


def test_AD_153_engine_checks_first():
    """The checks of the arguments come before the choice, with the same message for the three."""
    short = with_table("two_levels", lambda table: dataclasses.replace(table, rho_max=MM))
    for change in ({"orders": {"n": 3}}, {"port_tables": {}}, {"port_tables": short}):
        messages = set()
        for engine in ("auto", "native", "python"):
            with pytest.raises(ValueError) as error:
                excited("two_levels", engine, **change)
            messages.add(str(error.value))
        assert len(messages) == 1, messages


# ----------------------------------------------------------------------------- the callers

COARSE = {"tau_tab": 1.0e-4}
STUB = [([(0.0, 0.0), (6.0 * MM, 0.0), (6.0 * MM, 1.6 * MM), (0.0, 1.6 * MM)], H)]
END = LineEnd(0.0, 0.8 * MM, H, 0.0)


@functools.lru_cache(maxsize=None)
def stub():
    return mesh_circuit(STUB, (END,), F.stack(), 5.0e9, 1.6 * MM, 0)


def swept(engine, **options):
    made = stub()
    return sweep.frequency_sweep(made.mesh, made.ports, F.stack(),
                                 options.pop("freqs", (2.0e9, 3.0e9)),
                                 **{"method": "all", "table_options": COARSE, "engine": engine,
                                    **options})


def swept_smart(engine):
    return swept(engine, method="smart", freqs=tuple(np.linspace(2.0e9, 3.0e9, 12)))


def calibrated(engine):
    return deembed.calibrate(stub().feeds[0], F.stack(), (2.0e9,), f_max=5.0e9,
                             table_options=COARSE, engine=engine)


def refined(engine):
    return refine.refine_circuit(STUB, (END,), F.stack(), (2.0e9,), h=1.6 * MM, step=0, tol=0.9,
                                 max_unknowns=1000, table_options=COARSE, engine=engine)


@pytest.mark.parametrize("call, in_files", [(swept, False), (swept_smart, False), (swept, True),
                                            (swept_smart, True), (calibrated, False),
                                            (refined, False)])
def test_AD_153_engine_reaches(monkeypatch, call, in_files):
    """`engine` of the sweep (also with the matrices left in the C++, `in_files`), the calibration and the
    refinement reaches every port excitation; the way of the excitation counts in their `engine`
    like that of a fill, with its reason, and "native" raises it."""
    if in_files:
        monkeypatch.setattr(sweep, "_native_way", lambda unknowns, engine: (engine != "python",
                                                                             False))
    given, original = [], ports._integrals

    def recorded(mesh, stack, port_tables, orders, pairs, engine, prepared=None):
        given.append(engine)
        return original(mesh, stack, port_tables, orders, pairs, engine, prepared)

    monkeypatch.setattr(ports, "_integrals", recorded)
    of_result = (lambda result: result.steps[0].sweep) if call is refined else (lambda one: one)
    for engine in ("auto", "native", "python"):
        given.clear()
        result = of_result(call(engine))
        assert given and set(given) == {engine}
        assert result.engine == ("python" if engine == "python" else "native")
    monkeypatch.setattr(_native, "why_not_ports", lambda *args: "mocked")
    result = of_result(call("auto"))
    assert (result.engine, result.engine_reason) == ("python", "mocked")
    with pytest.raises(ValueError, match="mocked"):
        call("native")


def test_AD_153_engine_calibration(monkeypatch):
    """Each port excitation of a calibration alone made by Python (the scale check and the three
    standards): the result says "python" with its reason, whichever one it is."""
    count = []
    monkeypatch.setattr(_native, "why_not_ports", lambda *args: count.append(None))
    assert calibrated("auto").engine == "native"
    calls = len(count)
    assert calls >= 4
    for chosen in range(calls):
        count.clear()

        def one(*args, chosen=chosen):
            count.append(None)
            return "mocked" if len(count) == chosen + 1 else None

        monkeypatch.setattr(_native, "why_not_ports", one)
        result = calibrated("auto")
        assert (result.engine, result.engine_reason) == ("python", "mocked"), chosen
        assert len(count) == calls


def nan_table(table, start=0.0):
    """A port table whose numbers are nan in every piece from `start` on."""
    return dataclasses.replace(table, pieces=tuple(
        (one[0], one[1], np.full_like(one[2], math.nan), *one[3:]) if one[0] >= start else one
        for one in table.pieces))


@pytest.mark.parametrize("engine", ["auto", "native"])
def test_AD_153_engine_error(monkeypatch, engine):
    """A nan in a port table: the message of the Python way with the kind, the rule and two cells,
    for a close and for a far pair; Python is not called after it. Missing memory and an internal
    error come out too."""
    message = (r"cell-pair integral \({} rule\) is nan or inf, 'p_phi' with the weights '1', '1'"
               r" of the cells \d+ and \d+: ")
    port_tables = with_table("l_patch", nan_table)
    of_python = r"cell-pair integral \((border|far) rule\) is nan or inf, 'p_phi' with the weights"
    for call in (excited, impedance):
        with pytest.raises(ValueError, match=of_python):
            call("l_patch", "python", port_tables=port_tables)
    # nan beyond 10 mm only: no close pair of the hairpin (sides up to 1.6 mm) reaches it
    distant = with_table("hairpin", functools.partial(nan_table, start=10.0 * MM))
    for call in (excited, impedance):
        for way in ("python", engine):
            with pytest.raises(ValueError, match=message.format("far")):
                call("hairpin", way, port_tables=distant)
    monkeypatch.setattr(ports, "_python_integrals", fail("Python"))
    original = _native._table_arrays
    for call in (excited, impedance):
        with pytest.raises(ValueError, match=message.format("(border|far)")):
            call("l_patch", engine, port_tables=port_tables)
        # the last index holds re K, im K, re G, im G in `far` and re G, im G, re K, im K in `close`
        for place, column, rule in ((5, 0, "far"), (5, 1, "far"), (6, 2, "border"),
                                    (6, 3, "border")):
            def arrays(*args, place=place, column=column):
                out = original(*args)
                out[place][..., column] = math.nan
                return out

            with monkeypatch.context() as patch:
                patch.setattr(_native, "_table_arrays", arrays)
                with pytest.raises(ValueError, match=message.format(rule)):
                    call("l_patch", engine)
        for number, error in ((1, MemoryError), (4, RuntimeError)):
            with monkeypatch.context() as patch:
                patch.setattr(pymom_native, "port_integrals",
                              lambda *args: (None, None, (number, 0, 0, 0, 0j)))
                with pytest.raises(error):
                    call("l_patch", engine)
        assert call("l_patch", engine).engine == "native"
