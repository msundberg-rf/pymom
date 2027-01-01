"""Rung 6, WP-07c: loaded ports, input impedance and S for one real Z_0 (AD-154, AD-155,
AD-156, AD-156a).

Oracles and tolerances: WP-07c Sec. 6 and the register
entries AD-154 (one port, rel 1e-13), AD-155 (substitution into AD-154 as corrected by D59, rel
1e-13 of max|U|), AD-156 (one port, open and shorted port 2; rel 1e-12, the open limit rel
1e-9), AD-156a (the wave definition of port-excitation.md Sec. 4.4, rel 1e-12; one port rel
1e-13; the limits; unitarity, symmetry; the lossy three-port of WP-07b at 1 + 1e-9).

Matrices are hand-made (fixed seeds) except in `test_AD_156a_passive_case`, which takes Z of
WP-07b's P8 case from `test_port_impedance.case_data` (built once per worker).

Independence (declared): `test_AD_156a_definition` builds a and b from V = Z I and I as Sec.
4.4 writes them and compares b with S a; it does not form (Z - Z_0 1)(Z + Z_0 1)^-1. The
one-port, open/short and limit oracles are closed scalar formulas. Every accuracy check prints
"R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import numpy as np
import pytest
import test_mom as M
from test_port_impedance import REL_153, case_data

from pymom import ports

REL_154 = 1.0e-13
"""AD-154 tolerance (one port)."""
REL_155 = 1.0e-13
"""AD-155 tolerance, relative to max|U|."""
REL_156 = 1.0e-12
"""AD-156 tolerance (one port, shorted port 2)."""
REL_156_OPEN = 1.0e-9
"""AD-156, port 2 open with Z_L2 = 1e12 Ohm: the neglected term Z_12 Z_21 / (Z_22 + Z_L2) is
about 1e-10 relative (Sec. 6)."""
REL_156A = 1.0e-12
"""AD-156a tolerance (definition, unitarity, symmetry)."""
REL_156A_ONE = 1.0e-13
"""AD-156a one port (Sec. 6)."""
TOL_156A_OPEN = 1.0e-11
"""S = +1 for Z = 1e12 Z_0 (the remainder is about 2 Z_0 / Z = 2e-12; Sec. 6)."""
Z0 = 50.0

log = M.log


def rel(value, ref):
    return abs(value - ref) / abs(ref)


def random_complex(rng, shape, scale=100.0):
    return scale * (rng.uniform(-1.0, 1.0, shape) + 1j * rng.uniform(-1.0, 1.0, shape))


# ============================================================================ AD-154, AD-155


def test_AD_154_one_port():
    """AD-154 oracle: one port, I = U / (Z_L + Z_11)."""
    worst = 0.0
    for z11 in (50.0, 12.5 - 37.0j, 3.0e3 + 250.0j, 0.01 - 0.2j):
        for z_load in (50.0, 0.0, 75.0 + 10.0j, 1.0e6):
            for u in (1.0, 2.0 - 0.5j, 1.0e-3j):
                i = ports.loaded_currents(np.array([[z11]]), [z_load], [u])
                assert i.shape == (1,)
                worst = max(worst, rel(i[0], u / (z_load + z11)))
    log("AD-154", "one port", max_rel=worst, tol=REL_154)
    assert worst <= REL_154


def test_AD_155_identity():
    """AD-155 oracle: substitution into AD-154 in the form corrected by D59,
    (Z_L + Z) I = U, for a random complex 3 x 3 Z, Z_L and U (fixed seed)."""
    rng = np.random.default_rng(155)
    z = random_complex(rng, (3, 3))
    z_load = random_complex(rng, 3)
    u = random_complex(rng, 3, 1.0)
    i = ports.loaded_currents(z, z_load, u)
    back = (np.diag(z_load) + z) @ i
    err = float(np.max(np.abs(back - u)) / np.max(np.abs(u)))
    log("AD-155", "3 x 3 identity", max_rel=err, tol=REL_155, cond=np.linalg.cond(np.diag(z_load) + z))
    assert err <= REL_155


# ======================================================================================= AD-156


def test_AD_156_limits():
    """AD-156 oracle: one port Z_IN = Z_11 for any U and Z_L; two ports, port 2 open
    (Z_L2 = 1e12 Ohm): Z_IN1 = Z_11 (rel 1e-9); port 2 shorted (Z_L2 = 0, U_2 = 0):
    Z_IN1 = Z_11 - Z_12 Z_21 / Z_22 (rel 1e-12); mirrored, port 1 shorted (Z_L1 = 0, U_1 = 0)
    and port 2 driven: Z_IN2 = Z_22 - Z_12 Z_21 / Z_11 (rel 1e-12). U_2 = 0 in both two-port cases: the open-port
    bound of Sec. 6 (the neglected term Z_12 Z_21 / (Z_22 + Z_L2)) is that of an undriven port 2."""
    worst_one = 0.0
    z11 = 37.0 - 12.0j
    for z_load in (50.0, 0.0, 75.0 + 10.0j, 1.0e6, -20.0 + 5.0j):
        for u in (1.0, 2.0 - 0.5j, 1.0e-3j, 1.0e3):
            z_in = ports.input_impedance(np.array([[z11]]), [z_load], [u])
            worst_one = max(worst_one, rel(z_in[0], z11))
    log("AD-156", "one port", max_rel=worst_one, tol=REL_156)
    assert worst_one <= REL_156

    z = np.array([[40.0 + 15.0j, 12.0 - 30.0j], [11.0 - 28.0j, 65.0 - 45.0j]])
    worst_open = 0.0
    worst_short = 0.0
    for z_load1, u1 in ((50.0, 1.0), (0.0, 2.0 - 1.0j), (25.0 + 5.0j, 1.0e-2)):
        z_in = ports.input_impedance(z, [z_load1, 1.0e12], [u1, 0.0])
        worst_open = max(worst_open, rel(z_in[0], z[0, 0]))
        z_in = ports.input_impedance(z, [z_load1, 0.0], [u1, 0.0])
        short = z[0, 0] - z[0, 1] * z[1, 0] / z[1, 1]
        worst_short = max(worst_short, rel(z_in[0], short))
    # the mirrored short case (AD-156 oracle with the ports swapped): port 1 shorted
    # (Z_L1 = 0, U_1 = 0), port 2 driven: Z_IN2 = Z_22 - Z_12 Z_21 / Z_11 (rel 1e-12)
    worst_mirror = 0.0
    mirror = z[1, 1] - z[0, 1] * z[1, 0] / z[0, 0]
    for z_load2, u2 in ((50.0, 1.0), (0.0, 2.0 - 1.0j), (25.0 + 5.0j, 1.0e-2)):
        z_in = ports.input_impedance(z, [0.0, z_load2], [0.0, u2])
        worst_mirror = max(worst_mirror, rel(z_in[1], mirror))
    log("AD-156", "port 2 open", max_rel=worst_open, tol=REL_156_OPEN)
    log("AD-156", "port 2 shorted", max_rel=worst_short, tol=REL_156)
    log("AD-156", "port 1 shorted, port 2 driven", max_rel=worst_mirror, tol=REL_156)
    assert worst_open <= REL_156_OPEN
    assert worst_short <= REL_156
    assert worst_mirror <= REL_156


def test_AD_156_zero_current():
    """Q254 (a): I_2 == 0 exactly raises ValueError naming the port by its
    index 1 (D113). U = (Z_L + Z) I for
    I = (1, 0), every number exact in binary (Z_L + Z = [[4, 1], [2, 3]], U = (4, 2))."""
    z = np.array([[3.0, 1.0], [2.0, 2.0]])
    z_load = [1.0, 1.0]
    u = [4.0, 2.0]
    i = ports.loaded_currents(z, z_load, u)
    assert i[1] == 0 and i[0] == 1, i  # precondition: the solve returns I_2 = 0 exactly
    with pytest.raises(ValueError, match=r"port 1: carries no current"):
        ports.input_impedance(z, z_load, u)


# ====================================================================================== AD-156a


def test_AD_156a_one_port():
    """AD-156a one port: S_11 = (Z - Z_0)/(Z + Z_0) (rel 1e-13); S = -1 for Z = 0, S = +1 to
    1e-11 for Z = 1e12 Z_0 (Sec. 8)."""
    worst = 0.0
    for z in (50.0, 10.0 - 40.0j, 3.0e3 + 250.0j, 0.01 - 0.2j, 75.0, 1.0j):
        for z0 in (Z0, 75.0, 1.0):
            s = ports.s_matrix(np.array([[z]]), z0)
            assert s.shape == (1, 1)
            ref = (z - z0) / (z + z0)
            err = abs(s[0, 0] - ref) / abs(ref) if ref != 0 else abs(s[0, 0])
            worst = max(worst, err)
    short = abs(ports.s_matrix(np.array([[0.0]]), Z0)[0, 0] + 1.0)
    open_ = abs(ports.s_matrix(np.array([[1.0e12 * Z0]]), Z0)[0, 0] - 1.0)
    log("AD-156a", "one port", max_rel=worst, tol=REL_156A_ONE, short=short, open=open_,
        tol_open=TOL_156A_OPEN)
    assert worst <= REL_156A_ONE
    assert short <= REL_156A_ONE
    assert open_ <= TOL_156A_OPEN


def test_AD_156a_definition():
    """AD-156a oracle, independent of the code's matrix algebra: for a random complex 3 x 3 Z
    (not symmetric) and three random current vectors I, V = Z I, a = (V + Z_0 I)/(2 sqrt(Z_0)),
    b = (V - Z_0 I)/(2 sqrt(Z_0)) (port-excitation.md Sec. 4.4): ||b - S a|| <= 1e-12 ||a||."""
    rng = np.random.default_rng(1561)
    worst = 0.0
    for z0 in (Z0, 75.0):
        z = random_complex(rng, (3, 3))
        z = z + 3.0 * z0 * np.eye(3)  # keep Z + Z_0 1 well away from singular
        s = ports.s_matrix(z, z0)
        for _ in range(3):
            current = random_complex(rng, 3, 1.0e-2)
            voltage = z @ current
            a = (voltage + z0 * current) / (2.0 * np.sqrt(z0))
            b = (voltage - z0 * current) / (2.0 * np.sqrt(z0))
            err = float(np.linalg.norm(b - s @ a) / np.linalg.norm(a))
            worst = max(worst, err)
    log("AD-156a", "definition", max_rel=worst, tol=REL_156A)
    assert worst <= REL_156A


def test_AD_156a_lossless():
    """Z = jX with X real symmetric (lossless, reciprocal): S unitary, ||S^H S - 1|| <= 1e-12
    (spectral norm)."""
    rng = np.random.default_rng(1562)
    worst = 0.0
    for m in (1, 2, 3):
        x = rng.uniform(-100.0, 100.0, (m, m))
        x = x + x.T
        s = ports.s_matrix(1j * x, Z0)
        err = float(np.linalg.norm(s.conj().T @ s - np.eye(m), 2))
        worst = max(worst, err)
    log("AD-156a", "lossless unitary", max_err=worst, tol=REL_156A)
    assert worst <= REL_156A


def test_AD_156a_symmetric():
    """S = S^T for a symmetric Z (Sec. 8): max|S - S^T| <= 1e-12."""
    rng = np.random.default_rng(1563)
    worst = 0.0
    for m in (2, 3):
        z = random_complex(rng, (m, m))
        z = z + z.T + 2.0 * Z0 * np.eye(m)
        s = ports.s_matrix(z, Z0)
        worst = max(worst, float(np.max(np.abs(s - s.T))))
    log("AD-156a", "symmetric", max_err=worst, tol=REL_156A)
    assert worst <= REL_156A


@pytest.mark.parametrize("freq", [0.5e9, 2.5e9])
def test_AD_156a_passive_case(freq):
    """S of WP-07b's lossy three-port P8 (Z_0 = 50 Ohm): largest singular value of S <=
    1 + REL_153 (Sec. 8; the margin is AD-153's passivity tolerance), max|S - S^T| <= REL_153
    (rounding: Z = Z^T by construction)."""
    z = case_data("P8", freq)["res"].z
    s = ports.s_matrix(z, Z0)
    sigma = float(np.linalg.svd(s, compute_uv=False)[0])
    asym = float(np.max(np.abs(s - s.T)))
    log("AD-156a", f"P8 {freq:g} Hz passive", sigma_max=sigma, excess=sigma - 1.0,
        asymmetry=asym, tol=REL_153)
    assert sigma <= 1.0 + REL_153
    assert asym <= REL_153


# =============================================================================== input checks


def counted_solve(monkeypatch):
    """Count the calls of numpy.linalg.solve (the checks must come first)."""
    calls = []
    solve = np.linalg.solve

    def wrapper(*args, **kwargs):
        calls.append(args)
        return solve(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "solve", wrapper)
    return calls


GOOD_Z = np.array([[40.0 + 15.0j, 12.0 - 30.0j], [11.0 - 28.0j, 65.0 - 45.0j]])
BAD_Z = [
    ("z", None),
    ("z", "abc"),
    ("z", [[1.0, 2.0], [3.0]]),
    ("z", np.array([True])),
    ("z", np.array([[True]])),
    ("z", 50.0),
    ("z", np.array([50.0])),
    ("z", np.zeros((0, 0))),
    ("z", np.zeros((2, 3))),
    ("z", np.zeros((2, 2, 2))),
    ("z", np.array([[np.nan]])),
    ("z", np.array([[1.0, np.inf], [0.0, 1.0]])),
    ("z", np.array([[complex(1.0, np.nan)]])),
    ("z", np.array([[object()]])),
]


@pytest.mark.parametrize("function", ["loaded_currents", "input_impedance"])
def test_AD_154_checks(monkeypatch, function):
    """Every refusal of WP-07c Sec. 4 for `loaded_currents` and `input_impedance`, one call
    each, before any numpy.linalg.solve; a singular Z_L + Z after it."""
    calls = counted_solve(monkeypatch)
    call = getattr(ports, function)
    good_load = [50.0, 50.0]
    good_u = [1.0, 0.0]
    cases = [(name, (value, good_load, good_u)) for name, value in BAD_Z]
    for name, ok in (("z_load", good_load), ("u", good_u)):
        for bad in (None, "abc", [1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], 1.0,
                    [1.0, np.nan], [np.inf, 1.0], [True, False], np.array([1, None])):
            args = {"z_load": good_load, "u": good_u, name: bad}
            cases.append((name, (GOOD_Z, args["z_load"], args["u"])))
    for name, args in cases:
        with pytest.raises(ValueError, match=f"^{name} must"):
            call(*args)
    assert calls == []
    # accepted: plain lists, int arrays, real arrays
    assert call([[50]], [0], [1]).shape == (1,)
    assert len(calls) == 1
    with pytest.raises(ValueError, match=r"Z_L \+ Z is singular"):
        call(np.array([[1.0, 0.0], [0.0, 2.0]]), [-1.0, 0.0], [1.0, 1.0])
    assert len(calls) == 2


def test_AD_156a_checks(monkeypatch):
    """Every refusal of WP-07c Sec. 4 for `s_matrix`, one call each, before any
    numpy.linalg.solve; a singular Z + Z_0 1 after it."""
    calls = counted_solve(monkeypatch)
    cases = [(name, (value, Z0)) for name, value in BAD_Z]
    for bad in (0.0, -50.0, np.nan, np.inf, -np.inf, True, np.True_, 50.0 + 0.0j,
                np.complex128(50.0), "50", None, [50.0]):
        cases.append(("z0", (GOOD_Z, bad)))
    for name, args in cases:
        with pytest.raises(ValueError, match=f"^{name} must"):
            ports.s_matrix(*args)
    assert calls == []
    assert ports.s_matrix([[50]], 50).shape == (1, 1)
    assert len(calls) == 1
    with pytest.raises(ValueError, match=r"Z \+ Z_0 1 is singular"):
        ports.s_matrix(np.array([[-50.0, 0.0], [0.0, 10.0]]), 50.0)
    assert len(calls) == 2


def test_AD_155_overflow():
    """Finite huge inputs whose Z_L + Z overflows raise ValueError (no nan or inf returned).
    Also the check after the solve (cr-WP-07c): Z_L + Z = [[1e-300]] is finite, but
    I = 1e300 / 1e-300 overflows to inf."""
    with pytest.raises(ValueError, match=r"Z_L \+ Z overflows"):
        ports.loaded_currents([[1e308]], [1e308], [1.0])
    with pytest.raises(ValueError, match=r"port currents of AD-155 are not finite"):
        ports.loaded_currents([[1e-300]], [0], [1e300])


def test_AD_156_overflow():
    """`input_impedance`: the same overflow raises; so does a Z_IN = V / I that overflows."""
    with pytest.raises(ValueError, match=r"Z_L \+ Z overflows"):
        ports.input_impedance([[1e308]], [1e308], [1.0])
    with pytest.raises(ValueError, match="Z_IN"):
        ports.input_impedance([[1e300]], [-0.9999999999e300], [1e305])


def test_AD_156a_overflow():
    """`s_matrix`: Z + Z_0 1 overflowing raises ValueError."""
    with pytest.raises(ValueError, match=r"Z \+ Z_0 1 overflows"):
        ports.s_matrix([[1e308]], 1e308)
    # the check after the solve (cr-WP-07c): Z - Z_0 1 and Z + Z_0 1 are finite, but the
    # nearly singular Z + Z_0 1 (entry 1e-10 on the diagonal) with the entry 1e300 makes S nan
    with pytest.raises(ValueError, match=r"S of D60 is not finite"):
        ports.s_matrix([[1, 1e300], [0, -50 + 1e-10]], 50)
