"""WP-10c-1: the C++ fill in the public functions (`engine` of `z_matrix`, `frequency_sweep`,
`calibrate`, `calibrate_band`, `refine_circuit`). The oracle is the same call with "python"; limits:
WP-10c-1 Sec. 6 (matrices D164). Comparisons are lines "R10LOG {json}" (run with -s).

The meshes, tables and helpers are those of test_native_fill.py.
"""

import functools
import inspect
import math
import sys
import threading
import weakref

import numpy as np
import pymom_native
import pytest
import test_native_fill as F

from pymom import _native, circuit, deembed, mom, ports, refine, sweep, tables
from pymom.circuit import LineEnd, mesh_circuit
from pymom.ports import FilamentPort

GHZ = 1.0e9
COARSE = {"tau_tab": 1.0e-4}
WORDS = ("Native", "", None, 1, True, b"auto", ("auto",), "c++")


@pytest.fixture(autouse=True)
def nothing_kept(monkeypatch):
    """Every test starts without points and weights kept from another one."""
    monkeypatch.setattr(_native, "_KEPT", _native._Kept())


TABLES = {}
"""The tables made by the tests of this file, by the arguments of their calls."""


@pytest.fixture(autouse=True)
def tables_once(monkeypatch):
    """The same tables are made once per `engine`. Returns a function that takes the tables of 2.5
    GHz for all later frequencies, for the tests that look only at the way each fill is made (that
    of the tables: test_native_integral.py)."""
    make, make_ports = mom.mesh_kernels, ports.port_kernels
    fixed = []

    def mesh_kernels(mesh, stack, omega, *, engine="auto", **options):
        omega = fixed[0] if fixed else omega
        key = mesh, stack, omega, engine, *sorted(options.items())
        if key not in TABLES:
            TABLES[key] = make(mesh, stack, omega, engine=engine, **options)
        return TABLES[key]

    def port_kernels(mesh, port_list, kernels, stack, omega, *, engine="auto"):
        omega = fixed[0] if fixed else omega
        key = mesh, tuple(port_list), id(kernels), stack, omega, engine
        if key not in TABLES:  # with the kernels, so that their id is not given again
            TABLES[key] = (make_ports(mesh, port_list, kernels, stack, omega, engine=engine),
                           kernels)
        return TABLES[key][0]

    monkeypatch.setattr(mom, "mesh_kernels", mesh_kernels)
    monkeypatch.setattr(ports, "port_kernels", port_kernels)
    return lambda: fixed.append(5.0 * math.pi * GHZ)


def fail(what):
    def call(*args, **kwargs):
        raise AssertionError(f"{what} was called")
    return call


def no_python_fill(monkeypatch):
    monkeypatch.setattr(mom, "_block_integrals", fail("the Python fill"))


def no_native(monkeypatch):
    monkeypatch.setattr(_native, "_module", fail("_native._module"))
    monkeypatch.setattr(pymom_native, "fill", fail("the C++ fill"))


def filled(mesh, engine, **options):
    return mom.z_matrix(mesh, options.pop("kernels", None) or F.kernels_of(mesh), F.stack(),
                        options.pop("omega", F.OMEGA), engine=engine, **options)


def close(found, expected, limit=1.0e-12):
    """The largest difference over the largest entry of `expected`, asserted."""
    largest = float(np.max(np.abs(expected), initial=0.0))
    difference = float(np.max(np.abs(found - expected), initial=0.0)) / (largest or 1.0)
    assert found.shape == expected.shape and difference <= limit
    return difference


# ----------------------------------------------------------------------------- the matrix


def large_cells():
    """Cells above lambda_g / 10, so that the matrix has a report."""
    lines = [0.0, 8e-3, 16e-3, 17e-3, 25e-3]
    return mom.Mesh(tuple((lines[i], lines[j], lines[i + 1], lines[j + 1], F.H)
                          for j in range(4) for i in range(4)))


@pytest.mark.parametrize("case", ["one_level", "two_levels", "metal_loss", "settings", "strip",
                                  "N0", "N1"])
def test_AD_126_engines(case):
    options = {}
    if case == "one_level":
        mesh = F.hairpin(0.8, 1, 1)
    elif case in ("two_levels", "metal_loss"):
        mesh = F.hairpin(1.6, 1, 2)
        if case == "metal_loss":  # per cell and per direction of the current
            options["z_s"] = np.array([F.z_s_per_cell(mesh), 2.0 * F.z_s_per_cell(mesh)[::-1]])
    elif case == "settings":
        mesh, options["orders"] = large_cells(), {"pair_tol": 1e-6, "far_tol": 1e-7}
    else:
        mesh = F.strip({"strip": 66, "N0": 1, "N1": 2}[case])
    reference = filled(mesh, "python", **options)
    assert (reference.engine, reference.engine_reason) == ("python", "")
    for engine in ("native", "auto"):
        result = filled(mesh, engine, **options)
        assert (result.engine, result.engine_reason) == ("native", "")
        matrix = result.matrix
        assert type(matrix) is np.ndarray and matrix.dtype == complex and matrix.flags.writeable
        assert matrix.shape == (len(mesh.rooftops),) * 2
        F.log("engines", case=case, engine=engine, N=len(matrix),
              difference=close(matrix, reference.matrix))
        assert (result.near_pairs, result.far_pairs) == (reference.near_pairs, reference.far_pairs)
        assert result.max_cell_d == pytest.approx(reference.max_cell_d, rel=1e-14)
        assert result.reported == reference.reported and result.settings == reference.settings
    if case == "settings":
        assert reference.reported and reference.settings == options["orders"]


def two_strips():
    """Four cells in a row on each of two levels."""
    return mom.Mesh(tuple((n * 1e-3, 0.0, (n + 1) * 1e-3, 1e-3, z)
                          for z in (F.H / 2, F.H) for n in range(4)))


def test_AD_126_engine_choice(monkeypatch):
    """Where the C++ cannot be used, "auto" takes Python and says why; "native" says the same."""
    mesh = two_strips()
    kernels = F.kernels_of(mesh)
    key = ("k_phi", *mesh.levels)

    def absent(patch):
        patch.setitem(sys.modules, "pymom_native", None)

    def old(patch):
        patch.setattr(_native, "_processor", lambda: False)

    cases = [("not installed", absent, {}), ("the processor lacks", old, {}),
             ("product rule of the pairs", None, {"orders": {"pair_rule": "product"}}),
             ("product rule of the far pairs", None, {"orders": {"far_rule": "product"}}),
             ("not a KernelTable", None, {"kernels": {**kernels, key: F.Wrapped(kernels[key])}}),
             ("no wavelength", None, {"kernels": {**kernels, key: F.NoWavelength(kernels[key])}})]
    for text, prepare, options in cases:
        with monkeypatch.context() as patch:
            if prepare is not None:
                prepare(patch)
            result = filled(mesh, "auto", **options)
            assert result.engine == "python" and text in result.engine_reason, text
            assert all(text not in one for one in result.reported)
            with pytest.raises(ValueError) as error:
                filled(mesh, "native", **options)
            assert str(error.value) == result.engine_reason
            asked = filled(mesh, "python", **options)
            assert (asked.engine, asked.engine_reason) == ("python", "")
            assert np.array_equal(asked.matrix, result.matrix)
    assert filled(mesh, "auto").engine == "native"


def test_AD_126_engine_checks_first():
    """The checks of the arguments are the same for the three, with the same message."""
    mesh = F.strip(4)
    kernels = F.kernels_of(mesh)
    short = {key: tables.kernel_table(key[0], F.stack(), F.OMEGA, key[1], key[2], 2e-3,
                                      **COARSE) for key in kernels}
    for change in ({"z_s": (1.0, 2.0)}, {"orders": {"n": 3}}, {"omega": -1.0},
                   {"kernels": short}, {"kernels": {("k_phi", F.H, F.H): kernels[
                       "k_phi", F.H, F.H]}}):
        messages = set()
        for engine in ("auto", "native", "python"):
            with pytest.raises(ValueError) as error:
                filled(mesh, engine, **change)
            messages.add(str(error.value))
        assert len(messages) == 1, messages


def test_AD_126_engine_bad_word(monkeypatch):
    """A bad `engine` is refused by each of the five functions before any work."""
    mesh, port_list, feed = small_circuit()
    kernels = F.kernels_of(mesh)
    for module, name in ((mom, "_fill_plan"), (mom, "mesh_kernels"), (ports, "port_kernels"),
                         (circuit, "mesh_circuit"), (deembed, "standard_mesh"),
                         (_native, "_module")):
        monkeypatch.setattr(module, name, fail(name))
    freqs = (2.0 * GHZ, 3.0 * GHZ)
    calls = {
        "z_matrix": lambda word: mom.z_matrix(mesh, kernels, F.stack(), F.OMEGA, engine=word),
        "frequency_sweep": lambda word: sweep.frequency_sweep(mesh, port_list, F.stack(), freqs,
                                                              engine=word),
        "calibrate": lambda word: deembed.calibrate(feed, F.stack(), freqs, engine=word),
        "calibrate_band": lambda word: deembed.calibrate_band(feed, F.stack(), freqs,
                                                              engine=word),
        "refine_circuit": lambda word: refine.refine_circuit(STUB, (END,), F.stack(), freqs,
                                                             engine=word)}
    for name, call in calls.items():
        for word in WORDS:
            with pytest.raises(ValueError, match="engine must be one of .*'auto'.*'native'.*"
                               "'python'"):
                call(word)
        with pytest.raises(AssertionError, match="was called"):  # a good one goes on to the work
            call("native")
        module = {"z_matrix": mom, "frequency_sweep": sweep, "refine_circuit": refine}.get(
            name, deembed)
        parameter = inspect.signature(getattr(module, name)).parameters["engine"]
        assert parameter.default == "auto" and parameter.kind is parameter.KEYWORD_ONLY


@pytest.mark.parametrize("engine", ["auto", "native"])
def test_AD_126_engine_no_second_try(monkeypatch, engine):
    """An error of the C++ comes out; the Python fill is not called."""
    mesh = F.hairpin(0.8, 1, 1)
    F.kernels_of(mesh)
    no_python_fill(monkeypatch)
    for which in ("far", "close"):
        with monkeypatch.context() as patch:
            F.poisoned(patch, which)
            with pytest.raises(ValueError, match="cell-pair integral .* is nan or inf"):
                filled(mesh, engine)
    with monkeypatch.context() as patch:
        patch.setattr(mom, "_l_value", lambda *args: complex(math.nan, 0.0))
        with pytest.raises(ValueError, match=r"C\[0, 0\] is nan or inf"):
            filled(mesh, engine, z_s=0.01)
    with monkeypatch.context() as patch:
        patch.setattr(_native, "_available_memory", lambda: 1000)
        with pytest.raises(MemoryError, match=r"needs \d+ bytes, 1000 are available"):
            filled(mesh, engine)
    for number, error in ((1, MemoryError), (4, RuntimeError)):
        with monkeypatch.context() as patch:
            patch.setattr(pymom_native, "fill", lambda *args: (None, (number, 0, 0, 0, 0j)))
            with pytest.raises(error):
                filled(mesh, engine)
    assert filled(mesh, engine).engine == "native"


def test_AD_126_engine_memory(monkeypatch):
    """The full copy and the points and weights not kept yet are counted; the half matrix is gone
    after the return."""
    mesh = F.hairpin(0.8, 1, 1)
    kernels = F.kernels_of(mesh)
    unknowns = len(mesh.rooftops)
    free = [int(1.25 * 16 * unknowns**2)]
    monkeypatch.setattr(_native, "_available_memory", lambda: free[0])
    handles = []
    make = pymom_native.fill

    def watched(*args):
        handle, report = make(*args)
        handles.append(weakref.ref(handle))
        return handle, report

    monkeypatch.setattr(pymom_native, "fill", watched)
    for engine in ("auto", "native"):
        with pytest.raises(MemoryError, match=r"needs \d+ bytes, \d+ are .*engine='python'"):
            filled(mesh, engine)
    assert handles == []
    alone = _native.native_matrix(mesh, kernels, F.stack(), F.OMEGA)
    assert alone.handle.unknowns == unknowns and handles.pop()() is alone.handle
    # exactly the half matrix and the copy: too little while the points and weights are missing
    needed = _native._matrix_bytes(unknowns, pymom_native.tile) + 16 * unknowns**2
    free[0] = needed
    with pytest.raises(MemoryError):
        filled(mesh, "native")
    free[0] = 100 * needed
    first = filled(mesh, "native")
    free[0] = needed
    second = filled(mesh, "native")  # they are kept now
    assert [one() for one in handles] == [None, None]
    close(second.matrix, first.matrix, 1e-13)
    free[0] = needed - 1
    with pytest.raises(MemoryError):
        filled(mesh, "native")


def test_AD_126_engine_details():
    mesh = F.hairpin(1.6, 1, 2)
    lossless = filled(mesh, "python").matrix
    for cell in (1, len(mesh.cells) - 1):
        z_s = [0.0] * len(mesh.cells)
        z_s[cell] = 5.0 + 3.0j
        reference = filled(mesh, "python", z_s=z_s).matrix
        assert np.abs(reference - lossless).max() > 1e-6 * np.abs(lossless).max()
        close(filled(mesh, "native", z_s=z_s).matrix, reference)
    along_y = np.array([np.zeros(len(mesh.cells)), F.z_s_per_cell(mesh)])
    reference = filled(mesh, "python", z_s=along_y).matrix
    assert np.abs(reference - lossless).max() > 1e-6 * np.abs(lossless).max()
    close(filled(mesh, "native", z_s=along_y).matrix, reference)
    result = filled(mesh, "native")
    result.matrix[:] = 7.0
    again = filled(mesh, "native")
    assert not np.shares_memory(result.matrix, again.matrix)
    close(again.matrix, lossless)
    assert (result.matrix == 7.0).all()


def test_AD_126_engine_resistance(monkeypatch):
    """No pair is visited without a surface impedance."""
    mesh = F.strip(6)
    monkeypatch.setattr(mom, "_l_value", fail("_l_value"))
    assert filled(mesh, "native", z_s=[0.0] * 6).engine == "native"
    with pytest.raises(AssertionError, match="_l_value was called"):
        filled(mesh, "native", z_s=[0.0] * 5 + [1.0])


def lengths_strip(lengths, unknowns, further=()):
    """`unknowns` + 1 cells in a row with `lengths` different lengths, the width one of them."""
    steps = [0.4e-3 + 1e-6 * (n % lengths) for n in range(unknowns + 1)]
    ends = [0.0, *np.cumsum(steps).tolist()]
    return mom.Mesh((*((a, 0.0, b, 0.4e-3, F.H) for a, b in zip(ends, ends[1:])), *further))


def test_AD_126_engine_lengths():
    """More than 32 lengths L and L^2 > 10 N (D169): not by the C++."""
    alone = ((0.0, 5e-3, 3e-3, 7e-3, F.H),)  # a cell without a half function does not count
    for lengths, unknowns, further, taken in (
            (32, 32, (), True), (32, 32, alone, True), (33, 108, (), False), (33, 109, (), True),
            (40, 159, (), False), (40, 160, (), True), (40, 160, alone, True)):
        mesh = lengths_strip(lengths, unknowns, further)
        assert len(mesh.rooftops) == unknowns
        reason = _native.refused(mesh, {}, None)
        assert (reason is None) == taken, (lengths, unknowns)
        assert taken or f"{lengths} different side lengths" in reason
    mesh = lengths_strip(33, 40)
    result = filled(mesh, "auto")
    assert (result.engine, result.engine_reason) == (
        "python", _native.refused(mesh, F.kernels_of(mesh), None))
    with pytest.raises(ValueError) as error:
        filled(mesh, "native")
    assert str(error.value) == result.engine_reason
    mesh = lengths_strip(32, 40)
    assert filled(mesh, "auto").engine == "native"
    along_y = mom.Mesh([(y0, x0, y1, x1, z) for x0, y0, x1, y1, z in lengths_strip(33, 40).cells])
    assert "33 different side lengths" in _native.refused(along_y, {}, None)


# ----------------------------------------------------------------------------- the points kept


def test_AD_126_prepared_some_more():
    """A shorter wavelength that needs more points for some pairs of side lengths only: those kept
    are made anew, and every pair has the points and weights of a new `Prepared`."""
    sides, grid = np.array([1, 40, 200]), 1.0e5
    kept = _native.Prepared()
    _native._rules(kept, pymom_native, sides, grid, 0.1, mom.FAR_TOL)
    before, wavelength = kept.most.copy(), 1.0e-3  # half of the longest side
    new = _native.Prepared()
    data, start = _native._rules(new, pymom_native, sides, grid, wavelength, mom.FAR_TOL)
    assert (new.most > before).any() and (new.most <= before).any()
    kept_data, kept_start = _native._rules(kept, pymom_native, sides, grid, wavelength,
                                           mom.FAR_TOL)
    lane = pymom_native.register
    for m, one in zip(*np.nonzero(start >= 0)):
        assert kept_start[m, one] >= 0
        size = 5 * ((m + lane - 1) // lane * lane)
        np.testing.assert_array_equal(
            kept_data[kept_start[m, one]:kept_start[m, one] + size],
            data[start[m, one]:start[m, one] + size])


def test_AD_126_prepared_kept(monkeypatch):
    made = []
    original = mom._axis_rules

    def counted(a, c, m):
        made.append(m)
        return original(a, c, m)

    first, other = F.hairpin(0.8, 1, 1), F.hairpin(1.6, 1, 2)
    omega = 1.02 * F.OMEGA
    later = mom.mesh_kernels(first, F.stack(), omega, tau_tab=1e-5)
    references = [filled(first, "python").matrix,
                  filled(first, "python", kernels=later, omega=omega).matrix,
                  filled(other, "python").matrix]
    monkeypatch.setattr(mom, "_axis_rules", counted)
    close(filled(first, "native").matrix, references[0])
    count = len(made)
    assert count > 0
    close(filled(first, "native", kernels=later, omega=omega).matrix, references[1])
    assert len(made) == count
    close(filled(other, "native").matrix, references[2])
    assert len(made) > count
    close(filled(first, "native").matrix, references[0])


def test_AD_126_prepared_errors(monkeypatch):
    """Points and weights of a fill that did not succeed are dropped, whatever the error."""
    mesh = F.hairpin(0.8, 1, 1)
    reference = filled(mesh, "python").matrix
    original = mom._axis_rules
    calls = []

    def broken(a, c, m):
        calls.append(m)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return original(a, c, m)

    with monkeypatch.context() as patch:
        patch.setattr(mom, "_axis_rules", broken)
        with pytest.raises(KeyboardInterrupt):
            filled(mesh, "native")
    assert _native._KEPT.prepared is None
    close(filled(mesh, "native").matrix, reference)
    assert _native._KEPT.prepared is not None
    with monkeypatch.context() as patch:
        F.poisoned(patch, "far")
        with pytest.raises(ValueError, match="nan or inf"):
            filled(mesh, "native")
    assert _native._KEPT.prepared is None
    close(filled(mesh, "native").matrix, reference)


def test_AD_126_prepared_in_use(monkeypatch):
    """While a fill runs, its points and weights are not to be had by another one."""
    first, other = F.hairpin(0.8, 1, 1), F.hairpin(1.6, 1, 2)
    references = [filled(mesh, "python").matrix for mesh in (first, other)]
    filled(first, "native")
    kept = _native._KEPT.prepared
    original = _native._mesh_input
    inner = []

    def nested(*args):
        if not inner:
            inner.append(None)
            assert _native._KEPT.prepared is None
            inner[0] = filled(other, "native").matrix
            assert _native._KEPT.prepared is not kept
        return original(*args)

    monkeypatch.setattr(_native, "_mesh_input", nested)
    close(filled(first, "native").matrix, references[0])
    close(inner[0], references[1])
    assert _native._KEPT.prepared is kept


def test_AD_126_prepared_threads():
    """Two Python threads with two meshes, 10 fills each, at the same time."""
    meshes = F.hairpin(0.8, 1, 1), F.hairpin(1.6, 1, 2)
    references = [filled(mesh, "python").matrix for mesh in meshes]
    start = threading.Barrier(2)
    errors = []

    def run(n):
        try:
            start.wait(30)
            for k in range(10):
                which = (n + k) % 2
                close(filled(meshes[which], "native").matrix, references[which])
        except BaseException as error:  # noqa: B036 (handed to the test)
            errors.append(error)

    threads = [threading.Thread(target=run, args=(n,), daemon=True) for n in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
        assert not thread.is_alive()
    assert errors == []


def test_AD_126_farthest():
    """`_farthest_pair` for the cells of one level, against the largest distance of all pairs."""
    generator = np.random.default_rng(5)
    more_than_two_rows = 0
    for _ in range(200):
        counts = generator.integers(1, 9, 2)
        x, y = (np.concatenate(([0.0], np.cumsum(generator.integers(1, 9, count)))) * 1e-4
                for count in counts)
        cells = [(x[i], y[j], x[i + 1], y[j + 1], 0.0)
                 for i in range(counts[0]) for j in range(counts[1])]
        keep = max(1, int(generator.uniform(0.2, 1.0) * len(cells)))
        mesh = mom.Mesh([cells[n] for n in generator.permutation(len(cells))[:keep].tolist()])
        some = np.arange(len(mesh.cells))
        lo, hi = mom._farthest_pair(mesh, some, some)
        assert lo <= hi
        largest = max(mom._max_lateral(p, q) for n, p in enumerate(mesh.cells)
                      for q in mesh.cells[n:])
        assert mom._max_lateral(mesh.cells[lo], mesh.cells[hi]) == largest
        more_than_two_rows += len({cell[1] for cell in mesh.cells}) > 2
    assert more_than_two_rows > 100


def test_AD_126_farthest_heights():
    """As `test_AD_126_farthest`, with columns apart from each other, each with rows of its own:
    cells that begin at the same y and have different heights."""
    generator = np.random.default_rng(6)
    for _ in range(200):
        cells, x = [], 0.0
        for _ in range(int(generator.integers(2, 7))):
            width = 1e-4 * int(generator.integers(1, 9))
            y = np.concatenate(([0.0], np.cumsum(generator.integers(1, 9, 3)))) * 1e-4
            cells += [(x, y[j], x + width, y[j + 1], 0.0) for j in range(3)]
            x += width + 1e-4 * int(generator.integers(1, 9))
        keep = max(2, int(generator.uniform(0.2, 1.0) * len(cells)))
        mesh = mom.Mesh([cells[n] for n in generator.permutation(len(cells))[:keep].tolist()])
        some = np.arange(len(mesh.cells))
        lo, hi = mom._farthest_pair(mesh, some, some)
        largest = max(mom._max_lateral(p, q) for n, p in enumerate(mesh.cells)
                      for q in mesh.cells[n:])
        assert mom._max_lateral(mesh.cells[lo], mesh.cells[hi]) == largest


# ----------------------------------------------------------------------------- the callers


STUB = [([(0.0, 0.0), (6e-3, 0.0), (6e-3, 1.6e-3), (0.0, 1.6e-3)], F.H)]
"""An open stub of 6 mm x 1.6 mm."""
END = LineEnd(0.0, 0.8e-3, F.H, 0.0)


@functools.lru_cache(maxsize=None)
def small_circuit():
    """The stub with its feed line: mesh, ports, feed line."""
    meshed = mesh_circuit(STUB, (END,), F.stack(), 5.0 * GHZ, 1.6e-3, 0)
    return meshed.mesh, meshed.ports, meshed.feeds[0]


def points_of(count):
    return tuple(np.linspace(2.0 * GHZ, 3.0 * GHZ, count).tolist())


def swept(engine, method="smart", count=9, **options):
    mesh, port_list, _ = small_circuit()
    return sweep.frequency_sweep(mesh, port_list, F.stack(), points_of(count), method=method,
                                 table_options=COARSE, engine=engine, **options)


def calibrated(engine, count=1, band=False):
    make = deembed.calibrate_band if band else deembed.calibrate
    return make(small_circuit()[2], F.stack(), points_of(count), f_max=5.0 * GHZ,
                table_options=COARSE, engine=engine)


@pytest.mark.parametrize("engine", ["python", "native"])
def test_AD_126_engine_reaches(monkeypatch, tables_once, engine):
    """Every fill of every function gets `engine`: the other way fails here."""
    tables_once()
    if engine == "python":
        no_native(monkeypatch)
    else:
        no_python_fill(monkeypatch)
    result = swept(engine)
    assert result.method_used == "smart" and len(result.fills) >= 4
    results = [result, swept(engine, "all", 2)]
    with monkeypatch.context() as patch:
        patch.setattr(sweep, "BASIS_BLOCKS", 1)
        results.append(swept(engine))
        assert results[-1].method_used == "all" and results[-1].fills
    results.append(calibrated(engine))
    assert results[-1].scale_box is not None
    interpolated, direct = calibrated(engine, 12, band=True), calibrated(engine, 2, band=True)
    assert not interpolated.direct and direct.direct
    results += [interpolated.points, direct.points]
    refined = refine.refine_circuit(STUB, (END,), F.stack(), (2.0 * GHZ, 3.0 * GHZ), h=1.6e-3,
                                    step=0, tol=0.9, max_unknowns=1000, table_options=COARSE,
                                    engine=engine)
    assert len(refined.steps) == 2
    results += [one.sweep for one in refined.steps]
    for one in results:
        assert (one.engine, one.engine_reason) == (engine, "")
        assert one.settings["engine"] == engine
    assert refined.settings["engine"] == engine


def refused_at(monkeypatch, *numbers):
    """`_native.refused` gives the reason "reason n" at the fills n of `numbers` (from 1) only;
    returns the list of the calls."""
    calls = []

    def refused(*args, **kwargs):
        calls.append(None)
        return f"reason {len(calls)}" if len(calls) in numbers else None

    monkeypatch.setattr(_native, "refused", refused)
    return calls


def test_AD_126_engine_reason_sweep(monkeypatch, tables_once):
    tables_once()
    for numbers in ((1,), (3,), (4,), (2, 3)):  # in the smart part
        calls = refused_at(monkeypatch, *numbers)
        result = swept("auto")
        assert result.method_used == "smart" and len(calls) == len(result.fills) >= 4
        assert (result.engine, result.engine_reason) == ("python", f"reason {numbers[0]}")
        assert "engine" not in result.settings
        assert not any("reason" in text for text in result.reported)
    for numbers in ((1,), (2,), (3,), (2, 3)):  # in "all"
        refused_at(monkeypatch, *numbers)
        result = swept("auto", "all", 3)
        assert (result.engine, result.engine_reason) == ("python", f"reason {numbers[0]}")
    monkeypatch.setattr(sweep, "BASIS_BLOCKS", 1)
    calls = refused_at(monkeypatch)
    plain = swept("auto")
    smart = len(plain.fills)
    assert plain.method_used == "all" and len(calls) == smart + 9
    assert (plain.engine, plain.engine_reason) == ("native", "")
    # in the smart attempt, in "all" after it, in both
    for numbers in ((2,), (smart + 4,), (3, smart + 1)):
        refused_at(monkeypatch, *numbers)
        result = swept("auto")
        assert result.method_used == "all"
        assert (result.engine, result.engine_reason) == ("python", f"reason {numbers[0]}")


def test_AD_126_engine_reason_calibration(monkeypatch, tables_once):
    tables_once()
    for numbers in ((), (1,), (2,), (3,), (4,), (7,), (3, 5)):  # scale check, then three per point
        calls = refused_at(monkeypatch, *numbers)
        result = calibrated("auto", 2)
        assert len(calls) == 7 and "engine" not in result.settings
        assert (result.engine, result.engine_reason) == (
            ("python", f"reason {numbers[0]}") if numbers else ("native", ""))
    # 5 nodes with the scale check: fills 1 to 16; 4 new nodes: 17 to 28
    for numbers in ((), (5,), (20,), (28,), (16, 17)):
        calls = refused_at(monkeypatch, *numbers)
        result = calibrated("auto", 12, band=True)
        assert len(calls) == 28 and not result.direct
        assert (result.points.engine, result.points.engine_reason) == (
            ("python", f"reason {numbers[0]}") if numbers else ("native", ""))
    # a doubling given up: the 12 frequencies directly, two of them nodes already: 29 to 58
    monkeypatch.setattr(deembed, "_band_change", lambda old, new: 1.0)
    for numbers in ((40,), (20,)):
        calls = refused_at(monkeypatch, *numbers)
        result = calibrated("auto", 12, band=True)
        assert len(calls) == 58 and result.direct
        assert (result.points.engine, result.points.engine_reason) == (
            "python", f"reason {numbers[0]}")


def test_AD_153a_engines():
    """The hairpin filter, N 543, 21 frequencies: the same fills and S by both ways."""
    metal = [([(x * 1e-3, y * 1e-3), ((x + w) * 1e-3, y * 1e-3), ((x + w) * 1e-3, (y + h) * 1e-3),
               (x * 1e-3, (y + h) * 1e-3)], F.H) for x, y, w, h in F.RECTS]
    ends = [LineEnd(x, 7e-3, F.H, 0.0, width=1.6e-3) for x in (0.0, 26.8e-3)]
    meshed = mesh_circuit(metal, ends, F.stack(), 3.0 * GHZ, 0.8e-3, 1)
    assert len(meshed.mesh.rooftops) == 543
    results = [sweep.frequency_sweep(meshed.mesh, meshed.ports, F.stack(), points_of(21),
                                     engine=engine) for engine in ("python", "native")]
    reference, result = results
    assert (reference.engine, result.engine) == ("python", "native")
    assert result.method_used == reference.method_used == "smart"
    # a fill at a resonance differs in the last digits, as the resonance comes from the matrices
    assert result.fills == pytest.approx(reference.fills, rel=1e-9)
    assert len(result.reported) == len(reference.reported)
    difference = float(np.max(np.abs(result.s - reference.s)))
    F.log("sweep", N=543, fills=len(result.fills), difference=difference)
    assert difference <= 1e-9


def test_AK_005_engines():
    """The error boxes by both ways; `deembed` takes a calibration made the other way."""
    mesh, port_list, feed = small_circuit()
    found = {engine: calibrated(engine, 2) for engine in ("python", "native")}
    assert [one.engine for one in found.values()] == ["python", "native"]
    worst = 0.0
    boxes = [[point.box for point in one.points] + [one.scale_box] for one in found.values()]
    for reference, box in zip(*boxes):
        for name in "abcd":
            expected = getattr(reference, name)
            worst = max(worst, abs(getattr(box, name) - expected) / abs(expected))
    F.log("calibration", difference=worst)
    assert worst <= 1e-9
    z = {engine: swept(engine, "all", 2).z for engine in found}
    s = [deembed.deembed(z[of_circuit], points_of(2), mesh, port_list, [feed], [found[of_line]],
                         F.stack(), f_max=5.0 * GHZ, table_options=COARSE).s_d
         for of_circuit, of_line in (("python", "python"), ("python", "native"),
                                     ("native", "python"), ("native", "native"))]
    difference = max(float(np.max(np.abs(one - s[0]))) for one in s[1:])
    F.log("deembed", difference=difference)
    assert difference <= 1e-9


def test_AD_123d_engine(monkeypatch, tables_once):
    """`refine_circuit` passes `engine` to every calibration and every sweep, not to `deembed`, and
    records it only when it is not "auto"."""
    tables_once()
    given = []

    def recorded(module, name):
        original = getattr(module, name)

        def call(*args, **kwargs):
            given.append((name, kwargs.get("engine", "none")))
            return original(*args, **kwargs)
        monkeypatch.setattr(module, name, call)

    for module, name in ((deembed, "calibrate_band"), (sweep, "frequency_sweep"),
                         (deembed, "deembed")):
        recorded(module, name)
    for options, passed in (({}, "auto"), ({"engine": "native"}, "native"),
                            ({"engine": "python"}, "python")):
        given.clear()
        result = refine.refine_circuit(STUB, (END,), F.stack(), (2.0 * GHZ,), h=1.6e-3, step=0,
                                       tol=0.9, max_unknowns=1000, table_options=COARSE, **options)
        assert given == [("calibrate_band", passed), ("frequency_sweep", passed),
                         ("deembed", "none")] * 2
        assert result.settings.get("engine", "auto") == passed
        assert ("engine" in result.settings) == bool(options)
        assert [one.sweep.engine for one in result.steps] == [
            "python" if passed == "python" else "native"] * 2


def test_AD_126_engine_ports():
    """A `MatrixResult` of the C++ goes on to the ports as one of Python does."""
    mesh, port_list, _ = small_circuit()
    assert all(isinstance(port, FilamentPort) for port in port_list)
    kernels = mom.mesh_kernels(mesh, F.stack(), F.OMEGA, **COARSE)
    port_tables = ports.port_kernels(mesh, port_list, kernels, F.stack(), F.OMEGA)
    z = [ports.port_impedance(mesh, port_list, filled(mesh, engine, kernels=kernels), kernels,
                              port_tables, F.stack(), F.OMEGA).z for engine in ("python", "native")]
    close(z[1], z[0], 1e-9)
