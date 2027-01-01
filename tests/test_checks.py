"""Tests of the shared input checks `pymom._checks` (Q148 (i), WP-04c Sec. 4 item 2, Sec. 6).

A private module, so no register ID: the tests are named test_checks_*. Each helper: the
accepted values (and the type of the returned value) and the rejected ones (ValueError, never
TypeError or OverflowError).
"""

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from pymom import _checks

NOT_REAL = (1j, 1 + 0j, np.complex128(1.0), np.complex64(1.0), True, False, np.bool_(True),
            "1.0", None, [1.0], 10**400)


def test_checks_real():
    for v, expected in ((1, 1.0), (2.5, 2.5), (-3.0, -3.0), (0, 0.0), (np.float64(1.5), 1.5),
                        (np.float32(0.5), 0.5), (np.int64(7), 7.0), (Decimal("0.25"), 0.25),
                        (Fraction(1, 4), 0.25)):
        out = _checks.real("x", v)
        assert type(out) is float and out == expected, (v, out)
    for v in (*NOT_REAL, math.nan, math.inf, -math.inf, np.float64(math.nan), Decimal("nan"),
              Decimal("inf")):
        with pytest.raises(ValueError):
            _checks.real("x", v)
    # finite=False: +-inf admitted, nan not
    for v in (math.inf, -math.inf, 1.0):
        out = _checks.real("x", v, finite=False)
        assert type(out) is float and out == v
    for v in (math.nan, *NOT_REAL[:-1]):
        with pytest.raises(ValueError):
            _checks.real("x", v, finite=False)


def test_checks_real_signaling_nan():
    """A `Decimal('sNaN')` makes the check itself raise ValueError; the error names the
    argument, for `real` (both finite modes), `positive` and `non_negative`."""
    for check in (_checks.real, _checks.positive, _checks.non_negative,
                  lambda name, v: _checks.real(name, v, finite=False)):
        with pytest.raises(ValueError, match="^the_arg must be "):
            check("the_arg", Decimal("sNaN"))


def test_checks_positive():
    for v in (1, 1e-300, Decimal("2"), np.float64(3.0)):
        out = _checks.positive("x", v)
        assert type(out) is float and out == float(v)
    for v in (0, 0.0, -0.0, -1.0, math.inf, math.nan, *NOT_REAL):
        with pytest.raises(ValueError):
            _checks.positive("x", v)


def test_checks_non_negative():
    for v in (0, 0.0, -0.0, 1, np.float64(2.0), Decimal("0.5")):
        out = _checks.non_negative("x", v)
        assert type(out) is float and out == float(v)
    for v in (-1e-300, -1.0, math.inf, math.nan, *NOT_REAL):
        with pytest.raises(ValueError):
            _checks.non_negative("x", v)


def test_checks_integer():
    for v in (2, 3, np.int64(5), np.int32(2), 10**30):
        out = _checks.integer("n", v, 2)
        assert type(out) is int and out == v
    for v in (1, 0, -2, 2.0, 2.5, np.float64(3.0), True, np.bool_(True), "3", None, math.nan,
              math.inf):
        with pytest.raises(ValueError):
            _checks.integer("n", v, 2)
    assert _checks.integer("m", 1, 1) == 1


def test_checks_medium():
    for v in (1, 4.0, 4 - 0.4j, -2.0 + 1j, 4 + 0.1j, np.int64(3), np.float32(2.0),
              np.complex128(2 - 1j), Decimal("2.5"), Fraction(3, 2)):
        out = _checks.medium("eps", v)
        assert type(out) is complex and out == complex(v), (v, out)
    for v in (0, 0.0, 0j, math.nan, math.inf, -math.inf, complex(math.nan, 0.0),
              complex(1.0, math.inf), np.complex128(complex(1.0, math.nan)), True, False,
              np.bool_(False), "4", None, [4.0], Decimal("nan"), Decimal("snan"), 10**400):
        with pytest.raises(ValueError):
            _checks.medium("eps", v)


def test_checks_finite_value():
    for v in (0.0, 1.0, 1 + 2j, -1e300, np.complex128(1 - 1j)):
        assert _checks.finite_value("f returned nan or inf", v) is None
    for v in (math.nan, math.inf, -math.inf, complex(math.nan, 0.0), complex(0.0, math.inf),
              np.float64(math.nan)):
        with pytest.raises(ValueError) as info:
            _checks.finite_value("f returned nan or inf on the path", v)
        assert "f returned nan or inf on the path" in str(info.value)


def test_checks_count_guard():
    assert _checks.count_guard(10, 10, "never raised") is None
    assert _checks.count_guard(0, 10, lambda: 1 / 0) is None  # the message is not formed
    with pytest.raises(ValueError) as info:
        _checks.count_guard(11, 10, "too many panels")
    assert "too many panels" in str(info.value)
    with pytest.raises(ValueError) as info:
        _checks.count_guard(11, 10, lambda: "formed on raise")
    assert "formed on raise" in str(info.value)
