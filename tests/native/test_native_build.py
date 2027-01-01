"""WP-10a: the build of the module pymom_native: the headers are those of spec/, the module is that
of this work copy, the layout of a group (memory-layout.md G5, Sec. 10), and pymom without the
module. Not part of `make native-sanitize`.
"""

import hashlib
import json
import pathlib
import subprocess
import sys

import pymom_native

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCES = ROOT / "native" / "src"


def test_native_headers():
    specified = sorted((ROOT / "spec" / "cpp" / "headers").glob("*.hpp"))
    own = sorted(SOURCES.glob("*.hpp"))
    assert len(specified) == 13
    assert [path.name for path in own] == [path.name for path in specified]
    for mine, theirs in zip(own, specified):
        assert mine.read_bytes() == theirs.read_bytes(), mine.name
    # as native/CMakeLists.txt forms it
    listing = "".join(f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                      for path in sorted(SOURCES.glob("*.[ch]pp"), key=lambda p: p.name))
    assert pymom_native.source_hash == hashlib.sha256(listing.encode()).hexdigest()


def lines_of(arrays, parts):
    """Per L1 set (address modulo 4096, in lines of 64 bytes) the lines of the byte ranges
    `parts` of (array, offset, bytes)."""
    lines = set()
    for name, offset, count in parts:
        address, size = arrays[name]
        assert 0 <= offset and offset + count <= size
        lines.update(range((address + offset) // 64, (address + offset + count - 1) // 64 + 1))
    per_set = [0] * 64
    for line in lines:
        per_set[line % 64] += 1
    return per_set


def test_native_layout():
    layout = pymom_native.test_layout()
    assert layout["sizes"] == {"Pair": 32, "Group": 222464, "BlockIntegrals": 512 * 1024,
                               "Cells": 8192, "ClassKey": 32}
    arrays = layout["group"]
    lanes, places = layout["lanes"], layout["places"]
    assert all(address % layout["line"] == 0 for address, _ in arrays.values())
    row = 8 * lanes                     # bytes of one [point][pair] row
    found = {}
    for points in (5, 8):
        in_use = [("x0", 0, row), ("y0", 0, row)]
        for axis in ("x", "y"):
            in_use += [(axis, 8 * lanes * (5 * i + r), row)
                       for i in range(points) for r in range(5)]
        in_use += [("value", 8 * places * value, row * points) for value in range(4)]
        in_use += [(name, 0, row * points) for name in ("over_rho", "scaled", "rho")]
        in_use += [("result", row * n, row) for n in range(16)]
        found[points] = max(lines_of(arrays, in_use))
        assert found[points] <= 12, found
        # written in one loop, at the same place: at most 4 lines of any set
        for group in (["value"] * 4, ["over_rho", "scaled", "rho"], ["result"] * 16):
            step = 8 * places if group[0] == "value" else row if group[0] == "result" else 0
            for offset in range(0, row * points, 64):
                parts = [(name, step * n + (offset % row if name == "result" else offset), 64)
                         for n, name in enumerate(group)]
                assert max(lines_of(arrays, parts)) <= 4, group
    print("R10LOG " + json.dumps({"test": "layout", "lines_per_set": found}))


def in_own_process(code):
    """The code in a Python of its own; fails with its output."""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


HIDDEN = """
import importlib, pkgutil, sys
sys.modules["pymom_native"] = None          # an import raises ImportError
import pymom
for module in pkgutil.walk_packages(pymom.__path__, "pymom."):
    importlib.import_module(module.name)
from pymom import _native
assert _native.available() is False
try:
    _native.native_matrix(None, {}, None, 1.0)
except RuntimeError as error:
    assert "not installed" in str(error), error
else:
    raise AssertionError("no RuntimeError")
"""

NO_AVX2 = """
import sys
import numpy._core._multiarray_umath as umath
for feature in ("AVX2", "FMA3", "BMI", "BMI2"):
    saved = dict(umath.__cpu_features__)
    umath.__cpu_features__[feature] = False
    from pymom import _native
    assert _native.available() is False, feature
    try:
        _native.native_matrix(None, {}, None, 1.0)
    except RuntimeError as error:
        assert "processor" in str(error), error
    else:
        raise AssertionError("no RuntimeError")
    umath.__cpu_features__.update(saved)
assert "pymom_native" not in sys.modules
del umath.__cpu_features__["AVX2"]          # a missing name counts as no
assert _native.available() is False
del umath.__cpu_features__                  # so does a missing table
assert _native.available() is False
assert "pymom_native" not in sys.modules
"""


def test_native_absent():
    in_own_process(HIDDEN)
    in_own_process(NO_AVX2)
