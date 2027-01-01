"""Rung 5, WP-05b: E_x of an x-directed point dipole from pymom's G^A_xx and K^Phi through
(58) against empymod 2.6.1 (AA-058, level L4; D30, D31).

Oracles, cases and tolerances: spec/algorithms/sommerfeld-driver.md Sec. 8.4, ladder rung 5,
spec/register/AA-058.yaml and WP-05b Sec. 5, 6. The wrapper of the mapping pymom <-> empymod
(spec/conventions.md Sec. 8) is tests/rung5/empymod_wrap.py. 5 GHz throughout; z upward,
z = 0 at the air interface; offsets along x, y = y'.

Every value checked prints one line "EMPLOG {json}" (run with -s); the session note's log
(worst error per stack and tan d, worst gate, worst DLF/QWE) is read from them.
"""

import json
import math

import numpy as np
import pytest

import empymod_wrap as ew

EMPYMOD_REL = 1.0e-4
"""Tolerance against empymod: |E_x - empymod| <= EMPYMOD_REL |empymod| (ladder rung 5;
AA-058 tolerance; WP-05b Sec. 5).

Decision: D30
"""
DLF_QWE_AGREE = 1.0e-5
"""empymod self-consistency: DLF and QWE must agree to rel DLF_QWE_AGREE, else the test fails
(sommerfeld-driver.md Sec. 8.4; WP-05b Sec. 5).

Decision: D30
"""
XDIRECT_AGREE = 1.0e-5
"""Calibration (i): empymod with xdirect=False against xdirect=True, rel XDIRECT_AGREE
(sommerfeld-driver.md Sec. 8.4 "Calibration"; ladder rung 5; WP-05b Sec. 5).

Decision: D30
"""
FD_GATE = 1.0e-4
"""Finite-difference gate: |E_x(h) - E_x(h/2)| <= FD_GATE |E_x(h/2)| (sommerfeld-driver.md
Sec. 8.4, review F1; WP-05b Sec. 5).

Decision: D31
"""

F = 5.0e9
MM = 1.0e-3
OFFSETS = tuple(o * MM for o in (1.0, 2.0, 5.0, 10.0, 20.0))
TAN_D = (1.0, 5.0)

# Calibration: all layers identical, eps_r = 1, one-layer description; z' = 0, z = 0.3 mm.
CAL_Z = (0.0, 0.3 * MM)

# Cases (WP-05b Sec. 6.2): (eps_r per layer, bottom first; interfaces in pymom's z).
STACKS = {
    "HS": ((3.66, 1.0), (0.0,)),
    "S3": ((10.0, 3.66, 1.0), (-0.508 * MM, 0.0)),
}
PAIRS = ((0.1 * MM, 0.3 * MM), (-0.254 * MM, 0.1 * MM), (-0.204 * MM, -0.304 * MM),
         (-0.708 * MM, 0.1 * MM))
CASES = [(name, tan_d, pair) for name in STACKS for tan_d in TAN_D for pair in PAIRS]


def spec_of(eps_list, interfaces, tan_d):
    """Plain stack description of `empymod_wrap` with the same tan d in every layer."""
    return tuple((e, tan_d) for e in eps_list), tuple(interfaces)


def case_id(case):
    name, tan_d, (zp, z) = case
    return f"{name}-tan{tan_d:g}-zp{zp / MM:g}-z{z / MM:g}"


def log(test, **fields):
    print("EMPLOG " + json.dumps({"test": test, **fields}))


def rel(a, b):
    return abs(a - b) / abs(b)


def require_finite(values, what):
    """An empymod value that is not finite fails the test (WP-05b Sec. 4a), never skips it."""
    for v in values:
        assert np.isfinite(v.real) and np.isfinite(v.imag), f"{what}: not finite: {v!r}"


def check_field(test, label, stack, zp, z, offset, oracle):
    """pymom_ex against the oracle value; the FD gate first, with its own message."""
    ex, gate, h = ew.pymom_ex(stack, F, zp, z, offset)
    err = rel(ex, oracle)
    log(test, case=label, offset_mm=offset / MM, h_mm=h / MM, gate=gate, err_rel=err,
        pymom=[ex.real, ex.imag], empymod=[oracle.real, oracle.imag])
    assert math.isfinite(gate) and gate <= FD_GATE, (
        f"FD gate failed ({label}, offset {offset / MM:g} mm): |E_x(h) - E_x(h/2)| / "
        f"|E_x(h/2)| = {gate:.3e} > {FD_GATE:g} (h = {h / MM:.4g} mm)")
    assert err <= EMPYMOD_REL, (
        f"{label}, offset {offset / MM:g} mm: |E_x - empymod| / |empymod| = {err:.3e} > "
        f"{EMPYMOD_REL:g}; pymom {ex!r}, empymod {oracle!r}")


# =========================================================================== 6.1 calibration


@pytest.mark.parametrize("tan_d", TAN_D)
def test_AA_058_calibration_xdirect(tan_d):
    """Calibration (i): whole space eps_r = 1, empymod's Hankel transform (xdirect=False)
    against its analytic field (xdirect=True), both DLF; rel XDIRECT_AGREE (driver Sec. 8.4)."""
    spec = spec_of((1.0,), (), tan_d)
    zp, z = CAL_Z
    analytic = ew.empymod_ex(spec, F, zp, z, OFFSETS, "dlf", xdirect=True)
    transform = ew.empymod_ex(spec, F, zp, z, OFFSETS, "dlf", xdirect=False)
    require_finite(analytic, "xdirect=True")
    require_finite(transform, "xdirect=False")
    for offset, a, t in zip(OFFSETS, analytic, transform):
        err = rel(t, a)
        log("test_AA_058_calibration_xdirect", case=f"whole-tan{tan_d:g}",
            offset_mm=offset / MM, err_rel=err)
        assert err <= XDIRECT_AGREE, (tan_d, offset, err)


@pytest.mark.parametrize("tan_d", TAN_D)
def test_AA_058_calibration_pymom(tan_d):
    """Calibration (ii): whole space eps_r = 1, pymom's E_x (FD gate passing) against
    empymod's analytic whole-space field (xdirect=True); rel EMPYMOD_REL (driver Sec. 8.4)."""
    spec = spec_of((1.0,), (), tan_d)
    stack = ew.pymom_stack(spec)
    zp, z = CAL_Z
    analytic = ew.empymod_ex(spec, F, zp, z, OFFSETS, "dlf", xdirect=True)
    require_finite(analytic, "xdirect=True")
    for offset, a in zip(OFFSETS, analytic):
        check_field("test_AA_058_calibration_pymom", f"whole-tan{tan_d:g}", stack, zp, z,
                    offset, a)


# =========================================================================== 6.2 cases


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_AA_058_dlf_qwe(case):
    """Each of the 80 oracle values: empymod DLF against QWE, rel DLF_QWE_AGREE; a
    disagreement fails (D30; driver Sec. 8.4)."""
    name, tan_d, (zp, z) = case
    spec = spec_of(*STACKS[name], tan_d)
    dlf = ew.empymod_ex(spec, F, zp, z, OFFSETS, "dlf")
    qwe = ew.empymod_ex(spec, F, zp, z, OFFSETS, "qwe")
    require_finite(dlf, "DLF")
    require_finite(qwe, "QWE")
    for offset, d, q in zip(OFFSETS, dlf, qwe):
        err = rel(d, q)
        log("test_AA_058_dlf_qwe", case=case_id(case), stack=name, tan_d=tan_d,
            offset_mm=offset / MM, err_rel=err)
        assert err <= DLF_QWE_AGREE, (
            f"{case_id(case)}, offset {offset / MM:g} mm: DLF {d!r} and QWE {q!r} differ by "
            f"{err:.3e} > {DLF_QWE_AGREE:g}")


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_AA_058_field(case):
    """Each of the 80 values: pymom's E_x (58) against empymod DLF, rel EMPYMOD_REL, the FD
    gate passing first (D30, D31; driver Sec. 8.4)."""
    name, tan_d, (zp, z) = case
    spec = spec_of(*STACKS[name], tan_d)
    stack = ew.pymom_stack(spec)
    dlf = ew.empymod_ex(spec, F, zp, z, OFFSETS, "dlf")
    require_finite(dlf, "DLF")
    for offset, d in zip(OFFSETS, dlf):
        check_field("test_AA_058_field", case_id(case), stack, zp, z, offset, d)
