"""Rung 6, WP-09b-3: refining the mesh of a circuit until S no longer changes (AD-123d).

Oracles and tolerances: WP-09b-3 Sec. 6 and AD-123d (D147): the loop with given numbers of unknowns,
S matrices and errors against steps, stop, error and reports worked out by hand (`==`); kappa
against finite differences of `deembed_z` (1e-4); the steps of one small circuit against separate
calls of the functions (`==`).

`Script` replaces mesh, sweep, calibration and de-embedding by the numbers of a list, one item per
mesh asked for. The numbers are binary fractions, so sums are exact. Only `test_AD_123d_steps`,
`test_AD_123d_error_safe` and one mesh of `test_AD_123d_first_h` run the real functions.
"""

import ctypes
import dataclasses
import inspect
import itertools
import json
import math
import os
import types
import weakref

import numpy as np
import pytest
import test_deembed_procedure as P
import test_mesher as T
import test_mom as M

from pymom import _native, circuit, deembed, mesher, mom, ports, refine, sweep, tl
from pymom.circuit import CircuitMesh, LineEnd
from pymom.deembed import ErrorBox, FeedLine
from pymom.ports import FilamentPort
from pymom.refine import largest_unknowns, refine_circuit

REL_KAPPA = 1.0e-4
"""Tolerance of `test_AD_123d_kappa`, relative, against finite differences.

Decision: D147
"""
Z = M.Z_SP
"""The level of the metal: 0.8 mm above the ground plane of `M.SP`."""
FREQS = (1.0e9, 2.0e9)
STRIP = [T.rect(0, 0, 4000, 1600, z=Z)]
END = LineEnd(0.0, 0.8e-3, Z, 0.0)
"""The left end of `STRIP`, 1.6 mm wide."""
FAR_END = LineEnd(4.0e-3, 0.8e-3, Z, 0.0)
PROBE = FilamentPort(3.0e-3, 0.8e-3, Z, 0.0, 0.5e-3)
"""A port without a feed line on `STRIP`."""


def log(test, **extra):
    print("R6LOG " + json.dumps({"test": test, **extra}, default=str))


# ===================================================================== given numbers


def box_of(kappa):
    """An error box with s22 = 0 for 50 Ohm, whose kappa is 1 or 2 whatever S is: a = d, b / 50 =
    50 c: s12 = a - 50 c, s21 = 1 / (a + 50 c)."""
    if kappa == 1:
        return ErrorBox(1 + 0j, 0j, 0j, 1 + 0j, None, None)
    return ErrorBox(3 + 0j, 50 + 0j, 0.02 + 0j, 3 + 0j, None, None)


def s_of(value, ports_count=1, at=None):
    """S over `FREQS`, all 0 but one entry `at` = (frequency, i, j); None: all equal `value`."""
    s = np.zeros((len(FREQS), ports_count, ports_count), dtype=complex)
    s[at if at is not None else ...] = value
    return s


REPLACED = {name: (module, inspect.signature(getattr(module, name))) for module, name in (
    (circuit, "mesh_circuit"), (deembed, "check_line_mesh"), (deembed, "calibrate_band"),
    (sweep, "frequency_sweep"), (deembed, "deembed"))}
"""The functions that `Script` replaces, with their real signatures."""


class Script:
    """Stand-ins for the functions that `refine_circuit` calls. `items`: one dict per mesh asked
    for:

    refuse : the text of the ValueError of the mesher; the rest is then unused
    n, line : unknowns of the circuit and of check line 2 (a number, or a dict width -> number)
    s      : S after the de-embedding (or of the sweep, without a feed line)
    e, tables : error_sweep, error_tables
    kappa  : 1 or 2 (`box_of`), or a dict (width, frequency) -> `ErrorBox`
    cell   : side in m of the one cell around each port without a feed line, moved by a quarter of
             it along x (default 0.1 mm)
    above  : True: also a cell of 0.1 mm on another level, 1 mm higher, its centre at the port
    reported : reports of the sweep
    raises : dict of the function name -> exception raised there

    `calls` holds (name, number of the mesh, arguments by name) in order.
    """

    def __init__(self, monkeypatch, *items):
        self.items = items
        self.calls = []
        self.n = 0
        for name, fake in (("mesh_circuit", self.mesh), ("check_line_mesh", self.line),
                           ("calibrate_band", self.calibrate), ("frequency_sweep", self.sweep),
                           ("deembed", self.deembed)):
            module, signature = REPLACED[name]
            monkeypatch.setattr(module, name, self.bound(signature, name, fake))

    def bound(self, signature, name, fake):
        def call(*args, **kwargs):
            given = signature.bind(*args, **kwargs)
            given.apply_defaults()
            if name == "mesh_circuit":
                self.n += 1
            self.calls.append((name, self.n, given.arguments))
            error = self.item.get("raises", {}).get(name)
            if error is not None:
                raise error
            return fake(**given.arguments)
        return call

    @property
    def item(self):
        return self.items[self.n - 1]

    def names(self, n=None):
        """The names called, without the check lines, all or for mesh number n."""
        return [name for name, at, _ in self.calls
                if name != "check_line_mesh" and n in (None, at)]

    def of(self, name):
        return [given for called, _, given in self.calls if called == name]

    def mesh(self, ports, h, step, **rest):
        if "refuse" in self.item:
            raise ValueError(self.item["refuse"])
        filaments, feeds, cells = [], [], []
        side = self.item.get("cell", 1.0e-4)
        for port in ports:
            if isinstance(port, FilamentPort):
                filaments.append(port)
                feeds.append(None)
                x0, y0 = port.x - 0.25 * side, port.y - 0.5 * side
                cells.append((x0, y0, x0 + side, y0 + side, port.z_p))
                if self.item.get("above"):
                    cells.append((port.x - 5e-5, port.y - 5e-5, port.x + 5e-5, port.y + 5e-5,
                                  port.z_p + 1e-3))
                continue
            filaments.append(FilamentPort(port.x, port.y, port.z_p, port.z_g, port.s, port.r_0))
            feeds.append(FeedLine(filaments[-1], "+x", port.width or 1.6e-3, 2, h))
        mesh = types.SimpleNamespace(rooftops=range(self.item["n"]), cells=cells, grid=mom.GRID)
        outline = mesher.OutlineMesh(mesh, (), (f"outline {self.n}",), {})
        options = {name: rest[name] for name in ("edge_cut", "height")
                   if rest[name] != {"edge_cut": 0.2, "height": None}[name]}
        return CircuitMesh(mesh, tuple(filaments), tuple(feeds), outline, options)

    def line(self, kind, k, grid):
        assert k == 2
        count = self.item.get("line", 1)
        count = count[kind.width] if isinstance(count, dict) else count
        return types.SimpleNamespace(mesh=types.SimpleNamespace(rooftops=range(count)))

    def calibrate(self, feed, stack, freqs, f_max, k_l, **rest):
        kind = deembed.feed_kind(feed, stack, f_max, k_l=k_l)
        kappa = self.item.get("kappa", 1)
        found = P.calibration(kind, [
            (f, kappa[feed.width, f] if isinstance(kappa, dict) else box_of(kappa))
            for f in freqs])
        points = tuple(dataclasses.replace(point, reported=(f"line {feed.width}",),
                                             half_wave=(f"half wave {point.freq}",))
                       for point in found.points)
        found = dataclasses.replace(found, points=points, scale_reported=("scale check",))
        return deembed.BandCalibration(found, (freqs[0], freqs[-1]), None, True)

    def sweep(self, freqs, method, tol, z0, table_options, orders, z_s, **rest):
        e, tables = self.item.get("e", 0.0), self.item.get("tables", 0.0)
        s = self.item["s"]
        if any(isinstance(port, FilamentPort) and port.s is None for port in rest["ports"]):
            s = s + 10.0  # a circuit with a line end: this is not S at the planes
        return sweep.SweepResult(
            freqs=np.array(freqs), z=s + self.n, s=s, z0=z0, method=method,
            method_used="all" if e is None else "smart", tol=tol, error_sweep=e,
            error_tables=tables, fills=(), history=(), resonances=(), basis=0,
            back_substitutions=0, parked=0, phase=0.0, condition=1.0, residual=0.0,
            reported=(f"sweep {self.n}", *self.item.get("reported", ())),
            settings=sweep._settings(method, tol, z_s, table_options, orders, rest["engine"],
                                     rest["accuracy"]))

    def deembed(self, **rest):
        return types.SimpleNamespace(s_d=self.item["s"], reported=(f"planes {self.n}",))


def refined(script, ports=(END,), metal=STRIP, **options):
    """`refine_circuit` on `STRIP` with the numbers of the script; by default 10 000 unknowns are
    allowed."""
    options.setdefault("max_unknowns", 10000)
    options.setdefault("h", 1.6e-3)
    return refine_circuit(metal, ports, M.SP, FREQS, **options)


SOLVED = ["mesh_circuit", "calibrate_band", "frequency_sweep", "deembed"]
"""The calls of a solved step, in order."""


def loop_reports(result):
    """The reports of the loop itself: those after the last report of a function called."""
    last = max(k for k, text in enumerate(result.reported)
               if text == f"step {len_of(result)}: planes {len_of(result)}"
               or text == f"step {len_of(result)}: sweep {len_of(result)}")
    return result.reported[last + 1:]


def len_of(result):
    """The number of the last solved step, from its edge step (k_1 = 1)."""
    return result.steps[-1].step


# ===================================================================== the loop


def test_AD_123d_loop(monkeypatch):
    """Two line ends, stops at steps 2 and 4: every step has half the cell length and the next edge
    step; the change is the largest over frequencies and entries, against the step just before; the
    error is change + kappa (error_sweep + error_tables), at `tol` accepted and just above not."""
    changes = (s_of(0.0, 2), s_of(0.5, 2, (1, 0, 1)), s_of(0.5 + 0.25j, 2, (1, 0, 1)),
               s_of(0.5 + 0.125j, 2, (1, 0, 1)))
    items = [dict(n=100, line=10, s=changes[0], e=0.5, tables=0.25, kappa=2),
             dict(n=200, line=250, s=changes[1], e=0.0625, tables=0.03125, kappa=2),
             dict(n=400, line=300, s=changes[2], e=0.0625, tables=0.03125, kappa=1),
             dict(n=800, line=350, s=changes[3], e=0.03125, tables=0.015625, kappa=2)]
    error_2 = 0.5 + 2 * 0.09375
    error_3 = 0.25 + 0.09375
    error_4 = 0.125 + 2 * 0.046875
    assert (error_2, error_3, error_4) == (0.6875, 0.34375, 0.21875)

    script = Script(monkeypatch, *items)
    result = refined(script, (END, FAR_END), tol=error_2)
    assert (result.stopped, result.converged, result.error) == ("tol", True, 0.6875)
    assert script.names() == SOLVED * 2
    assert len(result.steps) == 2 and result.next_unknowns is None
    assert np.array_equal(result.s, changes[1])

    below = math.nextafter(error_2, 0.0)
    for tol, count in ((below, 3), (error_3, 3), (0.34, 4), (error_4, 4)):
        script = Script(monkeypatch, *items)
        result = refined(script, (END, FAR_END), tol=tol)
        assert (result.stopped, result.converged) == ("tol", True)
        assert script.names() == SOLVED * count and len(result.steps) == count
        assert np.array_equal(result.s, changes[count - 1])
        assert result.s is result.steps[-1].s
        assert result.error == result.steps[-1].error == (error_3, error_4)[count - 3]
    assert [one.change for one in result.steps] == [None, 0.5, 0.25, 0.125]
    assert [one.error for one in result.steps] == [None, error_2, error_3, error_4]
    assert [one.kappa for one in result.steps] == [2.0, 2.0, 1.0, 2.0]
    assert [one.h for one in result.steps] == [1.6e-3, 0.8e-3, 0.4e-3, 0.2e-3]
    assert [one.step for one in result.steps] == [1, 2, 3, 4]
    assert [one.unknowns for one in result.steps] == [100, 200, 400, 800]
    assert [one.unknowns_calibration for one in result.steps] == [10, 250, 300, 350]
    assert all(np.array_equal(one.s, s) for one, s in zip(result.steps, changes))
    assert [(given["h"], given["step"]) for given in script.of("mesh_circuit")] == [
        (one.h, one.step) for one in result.steps]
    assert list(result.freqs) == list(FREQS)
    assert not any("not converged" in text for text in result.reported)

    # the largest change in another entry, frequency and step; without a feed line kappa is 1 and
    # S is that of the sweep; k_1 = 0
    given = s_of(0.0, 2)
    given[0, 1, 0], given[1, 0, 0] = 0.5j, 0.25
    script = Script(monkeypatch, dict(n=1, s=s_of(0.0, 2)), dict(n=2, s=given, e=0.25))
    result = refined(script, (PROBE, FilamentPort(1.0e-3, 0.8e-3, Z, 0.0, 0.5e-3)), tol=0.75,
                     max_unknowns=2, step=0)
    assert script.names() == ["mesh_circuit", "frequency_sweep"] * 2
    assert (result.stopped, result.converged, result.error) == ("tol", True, 0.5 + 0.25)
    assert [one.step for one in result.steps] == [0, 1]
    assert all(one.deembedding is None and one.kappa == 1.0 and one.unknowns_calibration == 0
               for one in result.steps)


# ===================================================================== the limits


GROWING = [dict(n=100, line=50, s=s_of(0.0)), dict(n=200, line=150, s=s_of(0.5)),
           dict(n=300, line=500, s=s_of(0.75)), dict(n=600, line=700, s=s_of(0.76))]
"""Four steps whose errors are None, 0.5, 0.25, 0.01; the check line is the larger one from step 3
on."""


@pytest.mark.parametrize("limit, solved, larger, error", [
    (150, 1, 200, None), (199, 1, 200, None), (200, 2, 500, 0.5), (400, 2, 500, 0.5),
    (499, 2, 500, 0.5), (500, 3, 700, 0.25)])
def test_AD_123d_limit(limit, solved, larger, error, monkeypatch):
    """The larger of the unknowns of the circuit and of check line 2 against N_max, after the mesh
    and before anything is solved: N_max itself is allowed. The result is the last solved step."""
    script = Script(monkeypatch, *GROWING)
    result = refined(script, max_unknowns=limit, tol=0.02)
    assert (result.stopped, result.converged) == ("unknowns", False)
    assert (result.error, result.next_unknowns) == (error, larger)
    assert len(result.steps) == solved
    assert script.names() == SOLVED * solved + ["mesh_circuit"]
    assert np.array_equal(result.s, GROWING[solved - 1]["s"])
    assert (result.max_unknowns, result.memory) == (limit, None)
    refusal, end = loop_reports(result)
    assert refusal.startswith(f"step {solved + 1}: {larger} unknowns")
    assert f"N_max = {limit}, given as max_unknowns" in refusal
    assert end.startswith("not converged, the loop ended with 'unknowns'")
    assert ("no error to state" in end) == (error is None)


def test_AD_123d_limit_first(monkeypatch):
    """The first step above a limit: ValueError with the numbers, nothing solved."""
    for item in (dict(n=1000, s=s_of(0.0)), dict(n=10, line=1000, s=s_of(0.0))):
        script = Script(monkeypatch, item)
        with pytest.raises(ValueError, match=r"step 1: 1000 unknowns .* N_max = 999, given as "
                                             r"max_unknowns.*no step is solved yet"):
            refined(script, max_unknowns=999)
        assert script.names() == ["mesh_circuit"]
    system(monkeypatch, {"SC_PHYS_PAGES": 480, "SC_PAGE_SIZE": 4000})
    script = Script(monkeypatch, dict(refuse="too coarse"), dict(n=151, s=s_of(0.0)))
    with pytest.raises(ValueError, match="step 2: 151 unknowns .* N_max = 150, from 1920000 bytes"):
        refined(script, max_unknowns=None)
    assert script.names() == ["mesh_circuit"] * 2

    def full(*args):
        raise sweep._FolderError("the folder '/x' has 5 bytes free, up to 160 are needed")

    monkeypatch.setattr(sweep, "_files_folder", full)
    script = Script(monkeypatch, GROWING[0])
    with pytest.raises(ValueError, match="100 unknowns: .*5 bytes free, up to 160 are needed.*no "
                                         "step is solved yet"):
        refined(script)
    assert script.names() == ["mesh_circuit"]


@pytest.mark.parametrize("text", ["the folder '/x' has 5 bytes free, up to 160 are needed",
                                  "work_dir must be an existing folder, got '/x'"])
@pytest.mark.parametrize("where", ["before", "sweep"])
def test_AD_123d_limit_disk(where, text, monkeypatch):
    """No folder, or no room in it, at step 3: before the step, or only in its sweep, after the
    calibration. The folder found is the one the sweep gets."""
    asked = []

    def folder(work_dir, method, stack, freqs, n):
        asked.append((work_dir, method, stack, freqs, n))
        if where == "before" and len(asked) == 3:
            raise sweep._FolderError(text)
        return None if len(asked) == 1 else f"/found/{len(asked)}"

    monkeypatch.setattr(sweep, "_files_folder", folder)
    items = [dict(item) for item in GROWING]
    if where == "sweep":
        items[2]["raises"] = {"frequency_sweep": sweep._FolderError(text)}
    script = Script(monkeypatch, *items)
    result = refined(script, work_dir="/given", method="smart", tol=0.02)
    assert (result.stopped, result.converged, result.error) == ("disk", False, 0.5)
    assert result.next_unknowns == 500 and len(result.steps) == 2
    assert np.array_equal(result.s, GROWING[1]["s"])
    assert script.names(3) == SOLVED[:1 if where == "before" else 3]
    assert asked == [("/given", "smart", M.SP, FREQS, n) for n in (100, 200, 300)]
    assert [given["work_dir"] for given in script.of("frequency_sweep")][:2] == [
        "/given", "/found/2"]
    refusal, end = loop_reports(result)
    assert refusal == f"step 3: {text}"
    assert end.startswith("not converged, the loop ended with 'disk'")

    # after one solved step
    asked.clear()
    if where == "sweep":
        items[1]["raises"] = items[2]["raises"]
        result = refined(Script(monkeypatch, *items), tol=0.02)
        assert (result.stopped, result.error, result.next_unknowns) == ("disk", None, 200)
        items[0]["raises"] = items[2]["raises"]
        with pytest.raises(ValueError, match="step 1, 100 unknowns: .*no step is solved yet"):
            refined(Script(monkeypatch, *items), tol=0.02)


def test_AD_123d_limit_user(monkeypatch):
    """The number of the user replaces the one from the memory (150 here), larger or smaller."""
    system(monkeypatch, {"SC_PHYS_PAGES": 480, "SC_PAGE_SIZE": 4000})
    assert largest_unknowns(engine="python") == 150
    for given, solved, limit, memory in ((None, 1, 150, 1920000), (499, 2, 499, None),
                                         (120, 1, 120, None)):
        script = Script(monkeypatch, *GROWING)
        result = refined(script, max_unknowns=given, tol=0.02)
        assert (len(result.steps), result.max_unknowns, result.memory) == (solved, limit, memory)
        assert ("max_unknowns" in result.settings) == (given is not None)
    with pytest.raises(ValueError, match="step 1: 100 unknowns .* N_max = 99, given"):
        refined(Script(monkeypatch, *GROWING), max_unknowns=99)


MIDDLE = {"SC_PHYS_PAGES": 192000, "SC_PAGE_SIZE": 4000}
"""768 MB installed: N_max = 3000 in Python, floor(sqrt(24e6)) = 4898 in the C++."""


def test_AD_123d_limit_engines(monkeypatch):
    """`largest_unknowns` by hand for every engine: 24 N^2 bytes in the C++ and 64 N^2 in Python, in
    three quarters of the memory; "auto" follows what can be used here."""
    system(monkeypatch, MIDDLE)
    for usable, auto in ((True, 4898), (False, 3000)):
        monkeypatch.setattr(_native, "solve_available", lambda: (usable, "" if usable else "why"))
        assert largest_unknowns() == largest_unknowns(engine="auto") == auto
        assert largest_unknowns(engine="native") == 4898
        assert largest_unknowns(engine="python") == 3000
    assert largest_unknowns(memory=48 * 10**9, engine="native") == 38729
    assert type(largest_unknowns(engine="native")) is int
    for engine in ("Python", None, 1):
        with pytest.raises(ValueError, match="engine must be"):
            largest_unknowns(engine=engine)


@pytest.mark.parametrize("engine, n, line, usable, refused", [
    ("auto", 3000, 1, True, None), ("auto", 3001, 1, True, None), ("auto", 4898, 3000, True, None),
    ("auto", 4899, 1, True, (4899, 4898)),
    ("native", 4898, 3000, True, None), ("native", 4899, 1, True, (4899, 4898)),
    ("python", 3000, 3000, True, None), ("python", 3001, 1, True, (3001, 3000)),
    ("auto", 3001, 1, False, (3001, 3000)),
    ("auto", 2500, 3001, True, (3001, 3000)), ("auto", 3500, 3001, True, (3001, 3000)),
    ("auto", 5000, 4000, True, (4000, 3000)), ("auto", 5000, 6000, True, (6000, 3000))])
def test_AD_123d_limit_native(engine, n, line, usable, refused, monkeypatch):
    """Two limits: the circuit against that of its way, the check lines, solved in Python, always
    against the smaller one. A circuit that only the C++ has room for is swept with "native", so
    that a refusal cannot end in the sweep with files; the settings keep the engine of the user."""
    system(monkeypatch, MIDDLE)
    monkeypatch.setattr(_native, "solve_available", lambda: (usable, "" if usable else "why"))
    items = [dict(n=1000, s=s_of(0.0)), dict(n=n, line=line, s=s_of(0.0))]
    script = Script(monkeypatch, *items)
    result = refined(script, max_unknowns=None, engine=engine)
    if refused is None:
        assert (result.stopped, len(result.steps)) == ("tol", 2)
        native = engine == "native" or usable and engine == "auto"
        assert result.max_unknowns == (4898 if native else 3000)
        ways = [given["engine"] for given in script.of("frequency_sweep")]
        assert ways == [engine, "native" if native and n > 3000 else engine]
        assert {given["engine"] for given in script.of("calibrate_band")} == {engine}
        assert result.settings.get("engine", "auto") == engine
        return
    assert (result.stopped, result.next_unknowns) == ("unknowns", max(n, line))
    said = loop_reports(result)[0]
    assert said.startswith(f"step 2: {refused[0]} unknowns (circuit {n}, longest check line of a "
                           f"feed line {line})")
    assert f"N_max = {refused[1]}, from 768000000 bytes" in said
    with pytest.raises(ValueError, match=f"step 1: {refused[0]} unknowns .* N_max = {refused[1]},"):
        refined(Script(monkeypatch, items[1]), max_unknowns=None, engine=engine)


def test_AD_123d_limit_native_user(monkeypatch):
    """The number of the user counts for both; the circuit then keeps "auto"."""
    system(monkeypatch, {})
    for n, line, solved in ((5000, 5000, 2), (5001, 1, 1), (2500, 5001, 1)):
        script = Script(monkeypatch, dict(n=1000, s=s_of(0.0)), dict(n=n, line=line, s=s_of(0.0)))
        result = refined(script, max_unknowns=5000)
        assert (len(result.steps), result.max_unknowns) == (solved, 5000)
        assert [given["engine"] for given in script.of("frequency_sweep")] == ["auto"] * solved


def test_AD_123d_limit_native_refused(monkeypatch):
    """A circuit above the limit of Python that the C++ cannot take: the error of the sweep, with
    its reason, is passed on; nothing asks for a folder."""
    system(monkeypatch, MIDDLE)
    monkeypatch.setattr(_native, "solve_available", lambda: (True, ""))
    monkeypatch.setattr(sweep, "_files_folder", lambda *args: pytest.fail("a folder was asked for"))
    script = Script(monkeypatch, dict(n=3001, s=s_of(0.0), raises={
        "frequency_sweep": ValueError("mocked refusal")}))
    with pytest.raises(ValueError, match="mocked refusal"):
        refined(script, max_unknowns=None)


@pytest.mark.parametrize("engine, solved", [("auto", 2), ("native", 2), ("python", 1)])
def test_AD_123d_limit_native_disk(engine, solved, monkeypatch):
    """A full disk: no refusal where the C++ sweeps the circuit, "disk" with "python"."""
    monkeypatch.setattr(_native, "solve_available", lambda: (True, ""))
    asked = []

    def folder(work_dir, method, stack, freqs, n):
        asked.append(n)
        if n >= 2000:
            raise sweep._FolderError("mocked, full")

    monkeypatch.setattr(sweep, "_files_folder", folder)
    script = Script(monkeypatch, dict(n=1999, s=s_of(0.0)), dict(n=2000, s=s_of(0.0)))
    result = refined(script, engine=engine, work_dir="/given")
    assert len(result.steps) == solved
    assert result.stopped == ("tol" if solved == 2 else "disk")
    assert asked == ([1999] if solved == 2 else [1999, 2000])
    assert {given["work_dir"] for given in script.of("frequency_sweep")} == {"/given"}


# ===================================================================== the memory


def system(monkeypatch, table):
    """`os.sysconf` replaced by a table; a missing name is unknown, an exception is raised."""
    def sysconf(name):
        if name not in table:
            raise ValueError("unrecognized configuration name")
        if isinstance(table[name], Exception):
            raise table[name]
        return table[name]

    monkeypatch.setattr(os, "sysconf", sysconf)


def windows(monkeypatch, total, answer=1):
    """`ctypes.windll` with a GlobalMemoryStatusEx that tells `total` bytes installed, 1e9 free."""
    def status_of(pointer):
        status = pointer._obj
        assert status.dwLength == 64 == ctypes.sizeof(status)
        status.ullTotalPhys, status.ullAvailPhys = total, 10**9
        return answer

    kernel32 = types.SimpleNamespace(GlobalMemoryStatusEx=status_of)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False)


def test_AD_123d_memory(monkeypatch):
    """N_max = floor(sqrt(0.75 M / 64)) by hand; M the installed memory, not the free one; no
    answer of the system: ValueError that asks for max_unknowns."""
    assert (refine.MEMORY_PART, refine.MEMORY_MATRICES) == (0.75, 4)
    for memory, count in ((16 * 10**9, 13693), (48 * 10**9, 23717), (48.0e9, 23717),
                          (1920000, 150), (1919999, 149), (1, 0)):
        assert largest_unknowns(memory=memory, engine="python") == count
        assert type(largest_unknowns(memory=memory, engine="python")) is int
    monkeypatch.delattr(ctypes, "windll", raising=False)
    pages = {"SC_PHYS_PAGES": 4 * 10**6, "SC_AVPHYS_PAGES": 10**6, "SC_PAGE_SIZE": 4000}
    system(monkeypatch, pages)
    assert largest_unknowns(engine="python") == 13693
    script = Script(monkeypatch, *GROWING)
    result = refined(script, max_unknowns=None, tol=0.5)
    assert (result.memory, result.max_unknowns) == (16 * 10**9, 13693)

    for name, value in itertools.product(("SC_PHYS_PAGES", "SC_PAGE_SIZE"),
                                         (None, -1, 0, OSError(22, "no"))):
        table = {**pages, name: value}
        if value is None:
            del table[name]
        system(monkeypatch, table)
        for call in (largest_unknowns, lambda: refined(Script(monkeypatch), max_unknowns=None)):
            with pytest.raises(ValueError, match="give the largest number .* max_unknowns"):
                call()
    system(monkeypatch, {**pages, "SC_PHYS_PAGES": -1, "SC_PAGE_SIZE": -1})
    with pytest.raises(ValueError, match="max_unknowns"):
        largest_unknowns()
    refined(Script(monkeypatch, *GROWING), max_unknowns=300, tol=0.5)  # nothing is asked

    windows(monkeypatch, 48 * 10**9)
    assert largest_unknowns(engine="python") == 23717
    monkeypatch.delattr(os, "sysconf")
    assert largest_unknowns(engine="python") == 23717
    for total, answer in ((48 * 10**9, 0), (0, 1)):
        windows(monkeypatch, total, answer)
        with pytest.raises(ValueError, match="max_unknowns"):
            largest_unknowns()
    monkeypatch.delattr(ctypes, "windll")
    with pytest.raises(ValueError, match="max_unknowns"):
        largest_unknowns()

    for memory in (0, -1.0, math.inf, math.nan, True, "16"):
        with pytest.raises(ValueError, match="memory must be"):
            largest_unknowns(memory=memory)


# ===================================================================== the first mesh


class Stop(Exception):
    """Ends a call of `refine_circuit` at its first sweep or calibration."""


def first_mesh(monkeypatch, metal, ports, stack=M.SP, f_max=1.0e9, **options):
    """(h, step) of the first mesh asked for."""
    script = Script(monkeypatch, dict(n=1, s=None, raises={"calibrate_band": Stop(),
                                                          "frequency_sweep": Stop()}))
    with pytest.raises(Stop):
        refine_circuit(metal, ports, stack, (1.0e8, f_max), max_unknowns=10, **options)
    (given,) = script.of("mesh_circuit")
    return given["h"], given["step"]


STEPPED = [T.rect(0, 0, 4000, 1600, z=Z), T.rect(4000, 400, 8000, 1200, z=Z)]
"""A strip of 1.6 mm that goes on 0.8 mm wide."""
NARROW_END = LineEnd(8.0e-3, 0.8e-3, Z, 0.0)


def tenth(index, f):
    """A tenth of the wavelength in a medium of refractive index `index`."""
    return 1.0 / (f * math.sqrt(tl.MU_0 * tl.EPS_0)) / index / 10.0


def test_AD_123d_first_h(monkeypatch):
    """h_1: the narrower port line, a tenth of the shortest wavelength, or the user's value; k_1 = 1
    unless given."""
    assert first_mesh(monkeypatch, STEPPED, (END, NARROW_END)) == (0.8e-3, 1)
    assert first_mesh(monkeypatch, STEPPED, (NARROW_END, END)) == (0.8e-3, 1)
    assert first_mesh(monkeypatch, STEPPED, (END,)) == (1.6e-3, 1)
    assert first_mesh(monkeypatch, STEPPED, (END, NARROW_END), grid=2 * 10**9) == (0.8e-3, 1)
    assert first_mesh(monkeypatch, STEPPED, (END, NARROW_END), h=5.0e-3, step=3) == (5.0e-3, 3)
    assert first_mesh(monkeypatch, STEPPED, (END,), h=0.1e-3, step=0) == (0.1e-3, 0)

    # the wavelength of eps_r 4.34 (1 - 0.02j) decides at 100 GHz, and without a port line
    index = np.sqrt(4.34 * (1 - 0.02j)).real
    h, step = first_mesh(monkeypatch, STEPPED, (END, NARROW_END), f_max=1.0e11)
    assert step == 1 and h < 0.8e-3 and h == pytest.approx(tenth(index, 1.0e11), rel=1e-12)
    h, step = first_mesh(monkeypatch, STRIP, (PROBE,))
    assert step == 1 and h == pytest.approx(tenth(index, 1.0e9), rel=1e-12)
    assert h == mom._guided_wavelength(M.SP, 2.0 * math.pi * 1.0e9, Z) / 10

    # the smallest over the levels with metal; one where it is not defined left out
    def slab(eps):
        return tl.Layer(eps, eps, 1.0, 1.0)

    stack = tl.Stack([slab(4.0), slab(-2.0), slab(9.0), slab(1.0)], [1e-3, 2e-3, 3e-3], "pec",
                     "halfspace", z_bottom=0.0)
    low, middle, high = (T.rect(0, 0, 4000, 1600, z=z) for z in (0.5e-3, 1.5e-3, 2.5e-3))
    probe = FilamentPort(3.0e-3, 0.8e-3, 0.5e-3, 0.0, 0.5e-3)
    for metal, n in (([low], 2.0), ([low, high], 3.0), ([high, low], 3.0), ([low, middle], 2.0)):
        h, _ = first_mesh(monkeypatch, metal, (probe,), stack)
        assert h == pytest.approx(tenth(n, 1.0e9), rel=1e-12)
    lost = FilamentPort(3.0e-3, 0.8e-3, 1.5e-3, 0.0, 0.5e-3)
    script = Script(monkeypatch)
    with pytest.raises(ValueError, match="no first cell length: .*give h"):
        refine_circuit([middle], (lost,), stack, FREQS, max_unknowns=10)
    assert script.calls == []
    assert first_mesh(monkeypatch, [middle], (lost,), stack, h=1.0e-3) == (1.0e-3, 1)
    line = LineEnd(0.0, 0.8e-3, 1.5e-3, 0.0)
    assert first_mesh(monkeypatch, [middle], (line,), stack) == (1.6e-3, 1)


def test_AD_123d_first_h_meshed(monkeypatch):
    """A line of 1.6 mm into a patch, other metal 0.8 mm beside it: a tenth of the wavelength (14
    mm) moves the edges of the patch by more than the gap and is refused, h_1 = 1.6 mm is meshed at
    the first try. The real mesher."""
    metal = [T.rect(0, 0, 4000, 1600, z=Z), T.rect(4000, -4000, 14000, 6000, z=Z),
             T.rect(14800, -4000, 24800, 6000, z=Z)]
    with pytest.raises(ValueError, match="meet"):
        circuit.mesh_circuit(metal, (END,), M.SP, 1.0e9, tenth(2.0833, 1.0e9), 1)
    calls = P.counted(monkeypatch, circuit, "mesh_circuit")

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(deembed, "calibrate_band", stop)
    with pytest.raises(Stop):
        refine_circuit(metal, (END,), M.SP, FREQS[:1], max_unknowns=1000)
    assert [args[4:] for args, _ in calls] == [(1.6e-3, 1)]


# ===================================================================== refused meshes


def test_AD_123d_refused_mesh(monkeypatch):
    """A first step that the mesher refuses is tried up to step 5; the first one solved has no
    error; a refusal after a solved step ends the loop."""
    solved = [dict(n=100, s=s_of(0.0)), dict(n=200, s=s_of(0.25)), dict(n=300, s=s_of(0.5))]
    refusals = [dict(refuse=f"edges meet at try {n}") for n in range(1, 6)]
    for count in range(1, 5):
        script = Script(monkeypatch, *refusals[:count], *solved)
        result = refined(script, tol=0.25)
        assert (result.stopped, result.error, len(result.steps)) == ("tol", 0.25, 2)
        assert [one.step for one in result.steps] == [count + 1, count + 2]
        assert [one.h for one in result.steps] == [1.6e-3 / 2**count, 0.8e-3 / 2**count]
        assert result.steps[0].error is None and result.steps[0].change is None
        assert script.names() == ["mesh_circuit"] * count + SOLVED * 2
        assert loop_reports(result) == tuple(
            f"step {n}: edges meet at try {n}" for n in range(1, count + 1))

    script = Script(monkeypatch, *refusals)
    with pytest.raises(ValueError, match="^edges meet at try 5$"):
        refined(script)
    assert script.names() == ["mesh_circuit"] * 5

    for count, error in ((1, None), (2, 0.25)):
        script = Script(monkeypatch, refusals[0], *solved[:count], dict(refuse="a cell is short"))
        result = refined(script, tol=0.02)
        assert (result.stopped, result.converged, result.error) == ("mesh", False, error)
        assert result.next_unknowns is None and len(result.steps) == count
        assert np.array_equal(result.s, solved[count - 1]["s"])
        assert script.names() == ["mesh_circuit"] + SOLVED * count + ["mesh_circuit"]
        first, last, end = loop_reports(result)
        assert first == "step 1: edges meet at try 1"
        assert last == f"step {count + 2}: a cell is short"
        assert end.startswith("not converged, the loop ended with 'mesh'")

    # an internal error of the mesher is not a refusal
    script = Script(monkeypatch, dict(raises={"mesh_circuit": RuntimeError("internal")}))
    with pytest.raises(RuntimeError, match="internal"):
        refined(script)


# ===================================================================== errors


def test_AD_123d_errors_tables(monkeypatch):
    """A kernel table accepted at its limit: the error is infinite with either method, also without
    any change of S; it is finite again as soon as the tables are."""
    limit = dict(reported=(sweep._LIMIT_TEXT,))
    for bad in (dict(e=0.0, tables=math.inf), dict(e=None, tables=None, **limit),
                dict(e=0.0, tables=0.0, **limit)):
        script = Script(monkeypatch, dict(n=1, s=s_of(0.0)), dict(n=2, s=s_of(0.0), **bad),
                        dict(n=3, s=s_of(0.0), **bad), dict(n=4, line=9, s=s_of(0.0)))
        result = refined(script, max_unknowns=8)
        assert [one.error for one in result.steps] == [None, math.inf, math.inf]
        assert (result.stopped, result.converged, result.error) == ("unknowns", False, math.inf)
        assert sum("error_tables counts as infinite" in text for text in result.reported) == 2
        script = Script(monkeypatch, *script.items[:3], dict(n=4, s=s_of(0.0)))
        result = refined(script)
        assert (result.stopped, result.converged, result.error) == ("tol", True, 0.0)
        assert len(result.steps) == 4

    # "all" gives no errors: they count as 0, reported
    script = Script(monkeypatch, dict(n=1, s=s_of(0.0), e=None, tables=None),
                    dict(n=2, s=s_of(0.0078125), e=None, tables=None))
    result = refined(script)
    assert (result.stopped, result.error) == ("tol", 0.0078125)
    texts = [text for text in result.reported if "gives no error of its own" in text]
    assert [text[:7] for text in texts] == ["step 1:", "step 2:"]
    assert all("error_sweep and error_tables counted as 0" in text for text in texts)


def test_AD_123d_errors_raised(monkeypatch):
    """N not larger than in the step before, of the circuit alone or of the larger number, is an
    internal error; an error of the solver in a later step is passed on, a full disk in the middle
    of a sweep too."""
    for n, line in ((100, 60), (99, 300), (120, 200)):
        script = Script(monkeypatch, dict(n=100, line=200, s=s_of(0.0)),
                        dict(n=n, line=line, s=s_of(0.5)))
        with pytest.raises(RuntimeError, match="internal error: step 2"):
            refined(script)
        assert script.names(2) == ["mesh_circuit"]
    for name in SOLVED[1:]:
        for error in (ValueError("not smooth"), MemoryError("full"), OSError(28, "disk full"),
                      RuntimeError("no")):
            script = Script(monkeypatch, dict(n=100, s=s_of(0.0)),
                            dict(n=200, s=s_of(0.0), raises={name: error}))
            with pytest.raises(type(error)) as caught:
                refined(script)
            assert caught.value is error


def test_AD_123d_errors_alone(monkeypatch):
    """kappa times the errors of the last sweep alone above `tol`: reported, whatever the change is
    (Q428 (a)); kappa 2 with half the sum is the same as kappa 1."""
    for kappa, e, tables, above in ((1, 0.0078125, 0.0078125, True),
                                    (1, 0.0078125, 0.00390625, False),
                                    (2, 0.0078125, 0.0, True), (2, 0.005859375, 0.0, False)):
        script = Script(monkeypatch, dict(n=1, s=s_of(0.0), e=0.5),
                        dict(n=2, s=s_of(0.0), e=e, tables=tables, kappa=kappa),
                        dict(n=3, s=s_of(0.0)))
        result = refined(script, tol=0.01171875, max_unknowns=2)
        assert (result.stopped, result.converged) == (("unknowns", False) if above
                                                      else ("tol", True))
        assert result.error == kappa * (e + tables)
        assert any("of the last step alone, kappa = " in text
                   for text in result.reported) == above


def test_AD_123d_errors_feed_area(monkeypatch):
    """A `FilamentPort` without a cell centre in its square of 0.5 mm: the error of the step and of
    the next is infinite, though S does not change. The cells of `Script` have their centre a
    quarter of their side from the port: 1 mm lies on the border, just more outside."""
    def run(*cells, ports=(END, PROBE)):
        items = [dict(n=n, s=s_of(0.0, 2), cell=cell) for n, cell in enumerate(cells, start=1)]
        return refined(Script(monkeypatch, *items), ports)

    wide, border, fine = 1.1e-3, 1.0e-3, 0.5e-3
    result = run(fine, wide, fine, fine)
    assert [one.error for one in result.steps] == [None, math.inf, math.inf, 0.0]
    assert (result.stopped, result.converged) == ("tol", True)
    (text,) = [text for text in result.reported if "follows the mesh" in text]
    assert text.startswith("step 2: ports[1] at (0.003, 0.0008) m: no cell centre")
    assert "0.0005 m" in text and "larger s or a smaller h" in text
    result = run(wide, wide, fine, fine)
    assert [one.error for one in result.steps] == [None, math.inf, math.inf, 0.0]
    result = run(wide, border, border)
    assert [one.error for one in result.steps] == [None, math.inf, 0.0]
    result = run(border, border)
    assert [one.error for one in result.steps] == [None, 0.0]
    # a cell with its centre in the square, but on another level, does not help
    items = [dict(n=n, s=s_of(0.0, 2), cell=cell, above=True)
             for n, cell in enumerate((wide, wide, fine, fine), start=1)]
    result = refined(Script(monkeypatch, *items), (END, PROBE))
    assert [one.error for one in result.steps] == [None, math.inf, math.inf, 0.0]
    # any port counts; a line end with a square without a cell centre does not (de-embedded)
    result = run(wide, fine, fine, ports=(PROBE, END))
    assert [one.error for one in result.steps] == [None, math.inf, 0.0]
    result = run(wide, wide, ports=(LineEnd(0.0, 0.8e-3, Z, 0.0, 1.0e-6), FAR_END))
    assert [one.error for one in result.steps] == [None, 0.0]


@pytest.mark.parametrize("edge_cut, said", [(0.1, False), (0.2, False), (0.3, True)])
def test_AD_123d_errors_edge_cut(edge_cut, said, monkeypatch):
    """An edge cut above 0.2 is allowed and reported."""
    script = Script(monkeypatch, dict(n=1, s=s_of(0.0)), dict(n=2, s=s_of(0.0)))
    result = refined(script, edge_cut=edge_cut)
    assert result.converged
    assert any("edge_cut" in text and "smaller than the error left" in text
               for text in result.reported) == said


# ===================================================================== kappa


def spread(s, z0):
    """Z of S for the reference z0, written here."""
    one = np.eye(len(s))
    return z0 * np.linalg.solve(one - s, one + s)


def embedded(s_d, boxes, z0):
    """S before the de-embedding, from S between the planes: Z_M = (A Z_D + B)(C Z_D + D)^-1."""
    given = [box_of(1) if box is None else box for box in boxes]
    z_m = P.embed(spread(s_d, z0), given)
    one = np.eye(len(s_d))
    return np.linalg.solve((z_m + z0 * one).T, (z_m - z0 * one).T).T


def deembedded(s, boxes, z0):
    given = [box_of(1) if box is None else box for box in boxes]
    return ports.s_matrix(deembed.deembed_z(spread(s, z0), given).z_d, z0)


@pytest.mark.parametrize("count, seed", [(1, 1), (1, 2), (3, 3), (3, 4)])
def test_AD_123d_kappa(count, seed):
    """Made-up boxes and S at two frequencies, 1 and 3 ports, the second of 3 without a feed line.
    dS_D of small random changes of S before the de-embedding is never above kappa max |dS| (equal
    for one port), and kappa is the largest sum over a row of all derivatives."""
    rng = np.random.default_rng(seed)
    z0, small = 35.0, 1.0e-7
    s_d, boxes, largest = [], [], []
    for _ in FREQS:
        s = 0.8 * P.normal(rng, (count, count)) / (1.0 + count)
        row = []
        for p in range(count):
            a, b, c = P.normal(rng, 3)
            row.append(None if p == 1 else ErrorBox(1 + a / 3, 40j + 10 * b, 0.01j + c / 200,
                                                    1 - a / 4, None, None))
        s_d.append(s)
        boxes.append(row)
        before = embedded(s, row, z0)
        assert np.max(np.abs(deembedded(before, row, z0) - s)) < 1e-12
        slopes = np.zeros((count,) * 4)
        for k, m in itertools.product(range(count), repeat=2):
            change = np.zeros((count, count), dtype=complex)
            change[k, m] = small
            slopes[:, :, k, m] = np.abs(deembedded(before + change, row, z0) - s) / small
        largest.append(float(np.max(np.sum(slopes, axis=(2, 3)))))
        alone = refine._kappa([s], [row], z0)
        assert abs(alone / largest[-1] - 1.0) < REL_KAPPA
        for _ in range(50):
            change = small * np.exp(2j * np.pi * rng.random((count, count)))
            grown = np.max(np.abs(deembedded(before + change, row, z0) - s)) / small
            assert grown <= alone * (1.0 + REL_KAPPA)
            if count == 1:
                assert abs(grown / alone - 1.0) < REL_KAPPA
    kappa = refine._kappa(np.array(s_d), boxes, z0)
    log("test_AD_123d_kappa", count=count, kappa=kappa, differences=largest)
    assert abs(kappa / max(largest) - 1.0) < REL_KAPPA
    assert min(largest) < 0.95 * max(largest)  # the frequencies differ
    assert refine._kappa(np.array(s_d), [[None] * count] * 2, z0) == 1.0


def test_AD_123d_kappa_infinite():
    """A box that cannot be inverted (a d = b c) gives no finite kappa: refused."""
    box = ErrorBox(1 + 0j, 0j, 0j, 0j, None, None)
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="kappa.*de-embedding"):
        refine._kappa(s_of(0.5), [[box], [box]], 50.0)


# ===================================================================== refusals


@pytest.mark.parametrize("options, words", [
    *((dict(tol=tol), "tol must be") for tol in (0.0, 1.0, -0.1, 2, math.nan, math.inf, True,
                                                "0.1", None, 0.1j)),
    *((dict(max_unknowns=n), "max_unknowns must be an integer >= 1")
      for n in (0, -5, 10.0, True, "10", math.inf)),
    *((dict(step=step), "step must be an integer >= 0") for step in (-1, 1.0, True, None, "1")),
    *((dict(h=h), "h must be") for h in (0.0, -1.0e-3, math.nan, math.inf, True, "1")),
    *((dict(z_s=z_s), "z_s must") for z_s in ([1.0, 1.0], -1.0, math.nan, None)),
    *((dict(grid=grid), "grid") for grid in (0, 1.5)),
    *((dict(accuracy=word), "accuracy must be one of") for word in ("High", "", None, 1)),
])
def test_AD_123d_refused(options, words, monkeypatch):
    """Inputs out of range are refused before any mesh."""
    script = Script(monkeypatch)
    with pytest.raises(ValueError, match=words):
        refined(script, **options)
    assert script.calls == []


def test_AD_123d_refused_circuit(monkeypatch):
    """Frequencies, ports, stack and metal that no mesh can help are refused at once; a
    `FilamentPort` needs its s."""
    script = Script(monkeypatch)
    free = FilamentPort(3.0e-3, 0.8e-3, Z, 0.0)
    no_decay = tl.Stack([tl.Layer(-4.0, 3.0, 1.0, 1.0), tl.Layer(1, 1, 1, 1)], [Z], "pec",
                        "halfspace", z_bottom=0.0)
    good = dict(metal=STRIP, ports=(END,), stack=M.SP, freqs=FREQS)
    for changed, words in (
            (dict(ports=(END, free)), r"ports\[1\] is a FilamentPort without its feed size s"),
            (dict(ports=(free,)), r"ports\[0\] is a FilamentPort without its feed size s"),
            (dict(ports=()), "ports must be a non-empty sequence"),
            (dict(ports=(END, 3)), r"ports\[1\] must be"),
            (dict(ports=(END, END)), "are on one line end"),
            (dict(ports=(LineEnd(2.0e-3, 0.0008, Z, 0.0),)), "not on the border of the metal"),
            (dict(ports=(LineEnd(0.0, 0.8e-3, 2 * Z, 0.0),)), "no metal on its level"),
            (dict(metal=[([(0, 0), (1, 1), (1, 0), (0, 1)], Z)]), "not parallel"),
            (dict(metal=3), "metal must be a sequence"),
            (dict(freqs=()), "at least one frequency"),
            (dict(freqs=(2.0e9, 1.0e9)), "strictly increasing"),
            (dict(freqs=(0.0, 1.0e9)), r"freqs\[0\] must be"),
            (dict(stack=None), "stack must be"),
            (dict(stack=no_decay), "layer 1 .*nothing decays")):
        for h in (None, 1.6e-3):
            with pytest.raises(ValueError, match=words):
                refine_circuit(**{**good, **changed}, h=h, max_unknowns=100)
    assert script.calls == []
    items = [dict(n=n, s=s_of(0.0)) for n in (1, 2)]
    assert refined(Script(monkeypatch, *items), (PROBE,)).converged  # with s


# ===================================================================== passed on


WIDE = [T.rect(0, 0, 4000, 1600, z=Z), T.rect(4000, 400, 8000, 1200, z=Z)]


def test_AD_123d_passed_on(monkeypatch):
    """Every argument reaches the functions that take it, the same in every step; the settings hold
    what differs from the defaults, the `tol` of the sweep as "sweep_tol"."""
    options = dict(tau_tab=1.0e-4)
    orders = dict(n_f=3)
    given_ports = (LineEnd(0.0, 0.8e-3, Z, 0.0, width=1.6e-3), PROBE)
    script = Script(monkeypatch, *(dict(n=n, s=s_of(0.25, 2), kappa=2) for n in (1, 2)))
    asked = []

    def folder(*args):
        asked.append(args)

    monkeypatch.setattr(sweep, "_files_folder", folder)
    result = refine_circuit(iter(STRIP), given_ports, M.SP, iter(FREQS), h=1.0e-3, step=2, tol=0.5,
                            max_unknowns=77, method="all", sweep_tol=0.25, z0=75.0, z_s=0.5,
                            k_l=2.0, work_dir="/given", edge_cut=0.3, shift=False, height=1.0e-3,
                            grid=2 * 10**9, table_options=options, orders=orders, engine="python",
                            accuracy="high", keep_currents=True)
    assert result.converged and len(result.steps) == 2
    assert asked == [("/given", "all", M.SP, FREQS, n) for n in (1, 2)]
    solver = dict(table_options=options, orders=orders, z_s=0.5)
    for n, one in enumerate(result.steps):
        mesh = script.of("mesh_circuit")[n]
        assert [(list(points), z) for points, z in mesh.pop("metal")] == [
            ([tuple(p) for p in points], z) for points, z in STRIP]
        assert mesh == dict(ports=given_ports, stack=M.SP, f_max=2.0e9, h=1.0e-3 / 2**n,
                            step=2 + n, k_l=2.0, edge_cut=0.3, shift=False, height=1.0e-3,
                            grid=2 * 10**9)
        kind = deembed.feed_kind(one.circuit.feeds[0], M.SP, 2.0e9, k_l=2.0)
        assert script.of("check_line_mesh")[n] == dict(kind=kind, k=2, grid=2 * 10**9)
        assert script.of("calibrate_band")[n] == dict(
            feed=one.circuit.feeds[0], stack=M.SP, freqs=FREQS, f_max=2.0e9, k_l=2.0,
            grid=2 * 10**9, engine="python", **solver)
        assert script.of("frequency_sweep")[n] == dict(
            mesh=one.circuit.mesh, ports=one.circuit.ports, stack=M.SP, freqs=FREQS, method="all",
            tol=0.25, z0=75.0, work_dir="/given", engine="python", accuracy="high",
            keep_currents=True, progress=None, **solver)
        taken = dict(script.of("deembed")[n])
        (calibration,) = taken.pop("calibrations")
        assert calibration.points.kind == kind
        assert taken.pop("z") is one.sweep.z
        assert taken == dict(freqs=FREQS, mesh=one.circuit.mesh, ports=one.circuit.ports,
                             feeds=one.circuit.feeds, stack=M.SP, z0=75.0, f_max=2.0e9, k_l=2.0,
                             d_c_factor=deembed.D_C_FACTOR, **solver)
        assert one.kappa == refine._kappa(one.s, [[box_of(2), None]] * 2, 75.0) != refine._kappa(
            one.s, [[box_of(2), None]] * 2, 50.0)
    assert result.settings == dict(h=1.0e-3, step=2, tol=0.5, max_unknowns=77, sweep_tol=0.25,
                                   edge_cut=0.3, height=1.0e-3, method="all", engine="python",
                                   accuracy="high", **solver)


def test_AD_123d_passed_on_defaults(monkeypatch):
    """The defaults: those of the functions called, and no settings."""
    system(monkeypatch, {"SC_PHYS_PAGES": 4 * 10**6, "SC_PAGE_SIZE": 4000})
    script = Script(monkeypatch, *(dict(n=n, s=s_of(0.0)) for n in (1, 2)))
    result = refine_circuit(STRIP, (END,), M.SP, FREQS)
    assert result.converged and result.settings == {}
    assert refine.REFINE_TOL == 0.02
    mesh = script.of("mesh_circuit")[0]
    assert (mesh["h"], mesh["step"], mesh["k_l"]) == (1.6e-3, 1, deembed.K_L)
    assert (mesh["edge_cut"], mesh["shift"], mesh["height"], mesh["grid"]) == (
        mesher.EDGE_CUT, True, None, mom.GRID)
    taken = script.of("frequency_sweep")[0]
    assert (taken["method"], taken["tol"], taken["z0"], taken["z_s"], taken["work_dir"]) == (
        "smart", sweep.SWEEP_TOL, 50.0, 0, None)
    assert (taken["keep_currents"], taken["progress"]) == (False, None)
    assert taken["table_options"] is None and taken["orders"] is None
    script = Script(monkeypatch, *(dict(n=n, s=s_of(0.0)) for n in (1, 2)))
    result = refine_circuit(STRIP, (END,), M.SP, FREQS, h=1.6e-3, step=1, tol=0.02,
                            sweep_tol=1.0e-3, max_unknowns=100)
    assert result.settings == {"h": 1.6e-3, "max_unknowns": 100}


def test_AD_123d_passed_on_kinds(monkeypatch):
    """One calibration for two ports of one kind, two for two kinds, each with a port of its kind;
    the largest check line counts; the reports in the order of the package, equal ones of a step
    once."""
    items = [dict(n=n, s=s_of(0.0, 2), line={1.6e-3: 5 * n, 0.8e-3: 30 * n}) for n in (1, 2)]
    script = Script(monkeypatch, *items)
    result = refined(script, (END, FAR_END))
    assert script.names() == SOLVED * 2
    assert [one.unknowns_calibration for one in result.steps] == [5, 10]
    assert all(len(given["calibrations"]) == 1 for given in script.of("deembed"))

    # the check line is that of the user's k_l
    script = Script(monkeypatch, *items)
    refined(script, k_l=2 * deembed.K_L)
    feed = script.of("calibrate_band")[0]["feed"]
    kind = script.of("check_line_mesh")[0]["kind"]
    assert kind == deembed.feed_kind(feed, M.SP, FREQS[-1], k_l=2 * deembed.K_L)
    assert kind != deembed.feed_kind(feed, M.SP, FREQS[-1])

    ends = (LineEnd(0.0, 0.8e-3, Z, 0.0, width=1.6e-3),
            LineEnd(8.0e-3, 0.8e-3, Z, 0.0, width=0.8e-3))
    for given_ports in (ends, ends[::-1]):
        script = Script(monkeypatch, *items)
        result = refined(script, given_ports, WIDE)
        assert script.names() == ["mesh_circuit", "calibrate_band", "calibrate_band",
                                  "frequency_sweep", "deembed"] * 2
        assert [one.unknowns_calibration for one in result.steps] == [30, 60]
        widths = [port.width for port in given_ports]
        assert [given["feed"].width for given in script.of("calibrate_band")] == widths * 2
        for given in script.of("deembed"):
            assert [one.points.kind.width for one in given["calibrations"]] == widths
        assert result.reported == tuple(
            f"step {n}: {text}" for n in (1, 2) for text in (
                f"outline {n}", f"sweep {n}", "scale check", f"line {widths[0]}",
                f"half wave {FREQS[0]}", f"half wave {FREQS[1]}", f"line {widths[1]}",
                f"planes {n}"))

    # kappa takes the box of the kind of each port at each frequency
    boxes = {(width, f): ErrorBox(1 + width * 100, 20j, 0.002j + f * 1e-12, 1 - f * 1e-10, None,
                                  None) for width in widths for f in FREQS}
    s = s_of(0.0, 3)
    s[:, 0, 2], s[:, 2, 2] = 0.5, 0.25j
    script = Script(monkeypatch, *(dict(n=n, s=s, line=5 * n, kappa=boxes) for n in (1, 2)))
    (one, _) = refined(script, (ends[0], PROBE, ends[1]), WIDE).steps
    rows = [[boxes[1.6e-3, f], None, boxes[0.8e-3, f]] for f in FREQS]
    assert one.kappa == refine._kappa(s, rows, 50.0)
    assert one.kappa not in (refine._kappa(s, rows[:1] * 2, 50.0),
                             refine._kappa(s, [row[::-1] for row in rows], 50.0))


# ===================================================================== currents and progress


class Telling(Script):
    """A `Script` whose sweeps do with `keep_currents` and `progress` what `frequency_sweep` does:
    currents that name their mesh, and two fills told. `alive` holds, at the start of every
    de-embedding, the numbers of the meshes whose currents are still in memory."""

    def __init__(self, monkeypatch, *items):
        self.made, self.alive = {}, []
        super().__init__(monkeypatch, *items)

    def sweep(self, keep_currents, progress, **rest):
        result = super().sweep(**rest)
        if progress is not None:
            for done, f in enumerate(FREQS, start=1):
                progress(sweep.SweepProgress("fill", f, done, None, None, rest["tol"]))
        if not keep_currents:
            return result
        currents = sweep.SweepCurrents(band=FREQS, freqs=None, residual=float(self.n))
        self.made[self.n] = weakref.ref(currents)
        return dataclasses.replace(result, currents=currents)

    def deembed(self, **rest):
        self.alive.append([n for n, one in self.made.items() if one() is not None])
        return super().deembed(**rest)


def test_AD_123d_currents(monkeypatch):
    """With `keep_currents` only the last solved step has currents, those of its own sweep, however
    the loop ends; those of the step before are gone before the next de-embedding. `progress` is
    called with what the sweep of each step says, `step` 1, 2, ...; a refused mesh counts. Without
    them no currents, and the same S and errors."""
    items = [dict(n=100, s=s_of(0.0)), dict(n=200, s=s_of(0.5)), dict(n=300, s=s_of(0.51))]
    plain = refined(Telling(monkeypatch, *items), tol=0.02)
    assert [one.sweep.currents for one in plain.steps] == [None] * 3
    for options, count in ((dict(tol=0.02), 3), (dict(tol=0.02, max_unknowns=250), 2),
                           (dict(tol=0.02, max_unknowns=150), 1)):
        script, told = Telling(monkeypatch, *items), []
        result = refined(script, keep_currents=True, progress=told.append, **options)
        assert len(result.steps) == count and result.converged == (count == 3)
        assert [one.sweep.currents is not None for one in result.steps] == (
            [False] * (count - 1) + [True])
        assert result.steps[-1].sweep.currents.residual == count
        assert script.alive == [[n] for n in range(1, count + 1)]
        assert told == [sweep.SweepProgress("fill", f, done, None, None, sweep.SWEEP_TOL, step=n)
                        for n in range(1, count + 1) for done, f in enumerate(FREQS, start=1)]
        for one, other in zip(result.steps, plain.steps):
            assert np.array_equal(one.s, other.s) and one.error == other.error
            assert np.array_equal(one.sweep.z, other.sweep.z)

    told = []
    script = Telling(monkeypatch, dict(refuse="too coarse"), *items[1:])
    result = refined(script, tol=0.02, progress=told.append)
    assert [one.step for one in told] == [2, 2, 3, 3]
    assert any(text.startswith("step 1: too coarse") for text in result.reported)
    assert [one.sweep.currents for one in result.steps] == [None] * 2

    stop = RuntimeError("enough")

    def stops(one):
        if one.step == 2:
            raise stop

    with pytest.raises(RuntimeError) as error:
        refined(Telling(monkeypatch, *items), tol=0.02, progress=stops)
    assert error.value is stop


@pytest.mark.parametrize("options, words", [
    *((dict(keep_currents=value), "keep_currents must be a bool") for value in (None, 1, "yes")),
    *((dict(progress=value), "progress must be None or a function") for value in (1, "told", []))])
def test_AD_125c_refused_refine(options, words, monkeypatch):
    """A wrong `keep_currents` or `progress` is refused before any mesh or calibration."""
    script = Script(monkeypatch)
    with pytest.raises(ValueError, match=words):
        refined(script, **options)
    assert script.calls == []


# ===================================================================== a real circuit


STUB = [T.rect(0, 0, 6000, 1600, z=Z)]
"""An open stub of 6 mm x 1.6 mm, um."""
STUB_FREQS = (1.0e9, 3.0e9, 5.0e9)
TABLES = {"tau_tab": 1.0e-4}


def separate(h, step):
    """S at the line end of `STUB`, by the public functions alone; also the mesh and the
    calibration."""
    meshed = circuit.mesh_circuit(STUB, (END,), M.SP, 5.0e9, h, step)
    swept = sweep.frequency_sweep(meshed.mesh, meshed.ports, M.SP, STUB_FREQS,
                                  table_options=TABLES, engine="python")
    calibration = deembed.calibrate_band(meshed.feeds[0], M.SP, STUB_FREQS, f_max=5.0e9,
                                         table_options=TABLES, engine="python")
    planes = deembed.deembed(swept.z, STUB_FREQS, meshed.mesh, meshed.ports, meshed.feeds,
                             [calibration], M.SP, f_max=5.0e9, table_options=TABLES)
    return meshed, swept, calibration, planes


def test_AD_123d_steps():
    """An open stub, h 1.6 mm, that ends at step 2: S of both steps equal separate calls; the
    unknowns of check line 2 from its cells: 4 N rows of m cells have (4 N - 1) m + 4 N (m - 1)."""
    result = refine_circuit(STUB, (END,), M.SP, STUB_FREQS, h=1.6e-3, tol=0.9,
                            max_unknowns=1000, table_options=TABLES, engine="python")
    assert (result.stopped, result.converged, len(result.steps)) == ("tol", True, 2)
    for one, (h, step) in zip(result.steps, ((1.6e-3, 1), (0.8e-3, 2))):
        meshed, swept, calibration, planes = separate(h, step)
        assert (one.h, one.step) == (h, step)
        assert one.circuit.mesh.cells == meshed.mesh.cells
        assert one.unknowns == len(meshed.mesh.rooftops)
        (feed,) = meshed.feeds
        rows, m = 4 * feed.length_cells, feed.cells_across
        assert one.unknowns_calibration == (rows - 1) * m + rows * (m - 1)
        assert np.array_equal(one.sweep.z, swept.z) and one.sweep.method_used == "all"
        assert np.array_equal(one.s, planes.s_d)
        assert np.array_equal(one.deembedding.z_d, planes.z_d)
        assert one.kappa == refine._kappa(planes.s_d, [[calibration.box(f)] for f in STUB_FREQS],
                                          50.0)
        assert 1.0 < one.kappa < 1.3  # meshing.md Sec. 7: 1.1 to 1.2 on lines 1.6 mm wide
    change = np.max(np.abs(result.steps[1].s - result.steps[0].s))
    log("test_AD_123d_steps", unknowns=[one.unknowns for one in result.steps], change=change,
        kappa=[one.kappa for one in result.steps])
    assert result.error == result.steps[1].change == change > 0.0


@pytest.mark.skipif(not M.SLOW_REFS, reason="mesh of 0.4 mm and step 4: run only with "
                    "PYMOM_SLOW_TAIL_REFS=1 (make slow-refs)")
def test_AD_123d_error_safe():
    """The same stub: the error stated after two steps is at least the true one, against the mesh of
    0.4 mm and step 4."""
    result = refine_circuit(STUB, (END,), M.SP, STUB_FREQS, h=1.6e-3, tol=0.9,
                            max_unknowns=1000, table_options=TABLES)
    finest = separate(0.4e-3, 4)[3]
    true = float(np.max(np.abs(result.s - finest.s_d)))
    log("test_AD_123d_error_safe", stated=result.error, true=true)
    assert len(result.steps) == 2
    assert result.error >= true > 0.0
