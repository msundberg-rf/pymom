"""Test configuration shared by all rungs.

Puts tests/rung2 on sys.path so that the rung 3 tests can import the shared sample set
`rung2_samples` (WP-03 Sec. 6), and tests/rung4 so that the rung 5 tests can import the tail
reference helpers `tail_refs` (WP-05a Sec. 4; `tail_refs` itself imports `test_path`).
Neither helper module is collected twice: rung2_samples and tail_refs are not test modules,
and pytest imports test_path under the same name from tests/rung4.
"""

import pathlib
import sys

for _rung in ("rung2", "rung4"):
    _path = str(pathlib.Path(__file__).parent / _rung)
    if _path not in sys.path:
        sys.path.insert(0, _path)
