"""Rung 6, WP-07e-1a: the algebra of short-open calibration (AK-004, AK-005, AK-005a, AK-005b,
AK-005c), no MoM.

Oracles and tolerances: WP-07e-1a Sec. 6 and the register
entries; tolerances D110 (T1 1e-13, T2 1e-12 and the 1e-3 detection threshold).

Ideal lines (port-excitation.md Sec. 4.6 item d): ABCD T(l) = [cosh gl, Z sinh gl;
sinh gl / Z, cosh gl]; the Z of a two-port from its ABCD, rev(T) and the embedding of item e
are coded here, independently of `pymom.deembed`. Constructions marked [D] in the package are
derivations for the tests only.

Comparison rules (Sec. 6.1): "rel" per entry, max over the entries of |x - x_ref| / |x_ref|
(scalars, the Y triple, ABCD); "mrel" max|X - X_ref| / max|X_ref| (Z matrices). Every accuracy
check prints "R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import json
import math

import numpy as np
import pytest

from pymom import deembed
from pymom.deembed import Deembedded, ErrorBox, LineParameters, SelfCheck

REL_T1 = 1.0e-13
"""T1 tolerance (D110): AK-004, AK-005, AK-005a, AK-005c."""
REL_T2 = 1.0e-12
"""T2 tolerance (D110): AK-005b."""
DETECT = 1.0e-3
"""D110: a reversed box is detected when Z_D changes by more than this (mrel)."""
C_0 = 299792458.0
"""Speed of light in vacuum, m/s (SI, exact)."""
K0 = 2.0 * math.pi * 1.0e9 / C_0
"""k0 at 1 GHz (Sec. 6.1; only eps_eff depends on it), rad/m."""
SEED = 20261209
"""Seed of every random test (Sec. 6.1), one generator per test function."""

LINES = [("lossless", 50.0 + 0.0j, 30.0j), ("lossy", 37.0 + 2.0j, 0.8 + 41.0j)]
"""The ideal lines of Sec. 4.6 item d: (name, Z in Ohm, gamma in 1/m)."""
LENGTHS = (0.010, 0.020, 0.030)
"""L of the standard tests (N5), m."""
SHIFT_LENGTHS = (0.015, 0.020, 0.025)
"""L of the shift and blind tests (Sec. 6.4/6.5), m."""
STANDARD = [(name, z, g, ell) for name, z, g in LINES for ell in LENGTHS]
SHIFTED = [(name, z, g, ell) for name, z, g in LINES for ell in SHIFT_LENGTHS]
J = np.array([[0.0, 1.0], [1.0, 0.0]])


# ================================================================================== helpers


def log(test, case, **extra):
    rec = {"test": test, "case": case}
    rec.update(extra)
    print("R6LOG " + json.dumps(rec, default=str))


def line_abcd(z, gamma, ell):
    """ABCD of the ideal line, Sec. 4.6 item d."""
    gl = gamma * ell
    return np.array([[np.cosh(gl), z * np.sinh(gl)], [np.sinh(gl) / z, np.cosh(gl)]])


def z_of(t):
    """Z of a two-port from its ABCD: [[A/C, (AD - BC)/C], [1/C, D/C]] (Sec. 6.1)."""
    a, b, c, d = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
    return np.array([[a / c, (a * d - b * c) / c], [1 / c, d / c]])


def rev(t):
    """rev(T) = [[D, B], [C, A]]."""
    return np.array([[t[1, 1], t[0, 1]], [t[1, 0], t[0, 0]]])


def box_of(t):
    """An ErrorBox holding the ABCD t (asymmetry fields None)."""
    return ErrorBox(complex(t[0, 0]), complex(t[0, 1]), complex(t[1, 0]), complex(t[1, 1]),
                    None, None)


def box_abcd(box):
    return np.array([[box.a, box.b], [box.c, box.d]])


def rel(x, ref):
    """Per entry: max |x - x_ref| / |x_ref|."""
    x = np.atleast_1d(np.asarray(x, dtype=complex))
    ref = np.atleast_1d(np.asarray(ref, dtype=complex))
    return float(np.max(np.abs(x - ref) / np.abs(ref)))


def mrel(x, ref):
    """max|X - X_ref| / max|X_ref|."""
    return float(np.max(np.abs(x - ref)) / np.max(np.abs(ref)))


def normal(rng, shape):
    """Complex standard normal (Sec. 6.1)."""
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def assert_standard_range(z, gamma, ell):
    """N5: |gamma L| >= 0.3 and Im gamma 2L <= 0.8 pi for the 2L standard."""
    assert abs(gamma * ell) >= 0.3
    assert (gamma * 2 * ell).imag <= 0.8 * math.pi


def standard_y(z, gamma, ell):
    """Y^S (first two columns) of the 2L standard with its centre shorted (test of AK-004, N4).

    Y^S_jk = (Y_2L)_jk; third row: unit voltage at port k (other port 0), I = Y_2L V,
    [V_c; I_out] = T(L)^-1 [V_1; I_1], Y^S_3k = -I_out (the current through the cut into the
    port-1 half)."""
    y2l = np.linalg.inv(z_of(line_abcd(z, gamma, 2 * ell)))
    t_inv = np.linalg.inv(line_abcd(z, gamma, ell))
    y_s = np.zeros((3, 2), dtype=complex)
    for k in range(2):
        v = np.zeros(2, dtype=complex)
        v[k] = 1.0
        i = y2l @ v
        y_s[0, k] = y2l[0, k]
        y_s[1, k] = y2l[1, k]
        _, i_out = t_inv @ np.array([v[0], i[0]])
        y_s[2, k] = -i_out
    return y_s


def counted_solve(monkeypatch):
    """Count the calls of numpy.linalg.solve (the checks must come first)."""
    calls = []
    solve = np.linalg.solve

    def wrapper(*args, **kwargs):
        calls.append(args)
        return solve(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "solve", wrapper)
    return calls


BAD_2X2 = [None, "abc", [[1.0, 2.0], [3.0]], np.array([[True, False], [False, True]]),
           np.zeros((3, 3)), np.zeros((2,)), np.zeros((2, 2, 1)), [[1.0, np.nan], [1.0, 1.0]],
           [[1.0, 1.0], [complex(0, np.inf), 1.0]], np.array([[1, None], [1, 1]])]
"""Arrays that are not finite complex (2, 2)."""
BAD_POSITIVE = [0.0, -1.0, np.nan, np.inf, True, np.True_, 1.0 + 0.0j, "1", None, [1.0]]
"""Values `_checks.positive` refuses."""


# ================================================================================== AK-004, AK-005


@pytest.mark.parametrize("name,z,gamma,ell", STANDARD)
def test_AK_004_ideal_line(name, z, gamma, ell):
    """RO2005 (4) on the 2L standard of an ideal line (T1)."""
    assert_standard_range(z, gamma, ell)
    gl = gamma * ell
    ref = (1 / (np.tanh(gl) * z), -1 / (z * np.sinh(gl)), np.tanh(gl) / z)
    got = deembed.soc_short_open(standard_y(z, gamma, ell))
    err = rel(got, ref)
    log("test_AK_004_ideal_line", f"{name} L={ell}", rel=err, tol=REL_T1)
    assert err <= REL_T1


@pytest.mark.parametrize("name,z,gamma,ell", STANDARD)
def test_AK_005_ideal_line(name, z, gamma, ell):
    """RO2005 (5) returns the line's ABCD; ad - bc = 1; the reversed cut sign gives -ABCD."""
    assert_standard_range(z, gamma, ell)
    ref = line_abcd(z, gamma, ell)
    ye11, ye21, ym11 = deembed.soc_short_open(standard_y(z, gamma, ell))
    box = deembed.soc_error_box(ye11, ye21, ym11)
    assert box.asymmetry_z is None and box.asymmetry_i is None
    err = rel(box_abcd(box), ref)
    det = abs(box.a * box.d - box.b * box.c - 1)
    flipped = deembed.soc_error_box(ye11, -ye21, ym11)
    err_flip = rel(box_abcd(flipped), -ref)
    log("test_AK_005_ideal_line", f"{name} L={ell}", rel=err, det=det, rel_flip=err_flip,
        tol=REL_T1)
    assert err <= REL_T1
    assert det <= REL_T1
    assert err_flip <= REL_T1


def test_AK_004_checks():
    """Every refusal of Sec. 4.2 for `soc_short_open`, one call each."""
    good = np.ones((3, 2), dtype=complex)
    for bad in (None, "abc", [[1.0, 2.0], [3.0, 4.0], [5.0]], np.ones((3, 2), dtype=bool),
                np.ones((2, 2)), np.ones((3, 3)), np.ones(6), [[1, 1], [1, np.nan], [1, 1]],
                [[1, 1], [1, 1], [1, complex(1, np.inf)]]):
        with pytest.raises(ValueError, match="^y_s must"):
            deembed.soc_short_open(bad)
    assert len(deembed.soc_short_open(good)) == 3
    with pytest.raises(ValueError, match="not finite"):
        deembed.soc_short_open([[1e308, -1e308], [0, 0], [0, 0]])


def test_AK_005_checks():
    """Every refusal of Sec. 4.2 for `soc_error_box`, one call each; the overflow case."""
    good = {"ye11": 1.0 + 1.0j, "ye21": -0.5j, "ym11": 0.2j}
    for name in good:
        for bad in (np.nan, complex(1, np.inf), None, "1", True, np.True_, [1.0]):
            args = dict(good, **{name: bad})
            with pytest.raises(ValueError, match=f"^{name} must"):
                deembed.soc_error_box(**args)
    with pytest.raises(ValueError, match="ye21 is zero"):
        deembed.soc_error_box(1.0, 0.0, 2.0)
    with pytest.raises(ValueError, match="ym11 = ye11"):
        deembed.soc_error_box(1.0 + 1.0j, 1.0, 1.0 + 1.0j)
    with pytest.raises(ValueError, match="overflows"):
        deembed.soc_error_box(1.0, 1e-310, 2.0)
    # code review: no intermediate larger than c (Y^M_11 Y^E_21 alone would overflow)
    large = deembed.soc_error_box(-1e200, 1e200, 1e200)
    assert large.c == 5e199 and large.a == 0.5
    assert isinstance(deembed.soc_error_box(**good), ErrorBox)


# ================================================================================== AK-005a


def test_AK_005a_cut_current():
    """Signs and membership of the cut sum on a synthetic X (exact in binary)."""
    x = np.arange(12).reshape(6, 2) * (1 + 0.5j)
    got = deembed.cut_current(x, [(4, -1), (1, 1), (np.int64(5), 1)])
    assert got.shape == (2,)
    assert got[0] == 4 + 2j and got[1] == 5 + 2.5j
    again = deembed.cut_current(x, [(np.int64(5), 1), (4, -1), (1, 1)])
    assert again[0] == 4 + 2j and again[1] == 5 + 2.5j
    # the same cut as an (n, 2) integer NumPy array, rows as pairs (WP-07c-07e-fix 4.1.3)
    as_array = deembed.cut_current(x, np.array([(4, -1), (1, 1), (np.int64(5), 1)]))
    assert np.all(as_array == got)
    log("test_AK_005a_cut_current", "synthetic", got=list(got))


def test_AK_005a_cut_current_checks():
    """Refusals of `cut_current` (Sec. 4.2 and the list of Sec. 6.3), one call each."""
    x = np.arange(12).reshape(6, 2) * (1 + 0.5j)
    cuts = [[(-1, 1)], [(6, 1)], [(1, 1), (1, -1)], [(1.0, 1)], [(True, 1)], [(1, 0)],
            [(1, 2)], [(1, True)], [(1, 1.0)], [(1, -1.0)], [], None, 5, "ab", [(1,)],
            [(1, 1, 1)], [3],
            # NumPy arrays (WP-07c-07e-fix 4.1.3): wrong shapes and non-integers stay refused
            np.zeros((0, 2), dtype=int), np.array([4, 1]), np.ones((2, 3), dtype=int),
            np.array([[1.0, 1.0]]), np.array([[True, True]]), np.array([[1, 1], [1, -1]])]
    for cut in cuts:
        with pytest.raises(ValueError, match="^cut"):
            deembed.cut_current(x, cut)
    for bad in (np.arange(6.0), np.zeros((6, 3)), np.zeros((0, 2)), None, "abc",
                np.ones((6, 2), dtype=bool), np.where(np.eye(6, 2) > 0, np.nan, x)):
        with pytest.raises(ValueError, match="^x must"):
            deembed.cut_current(bad, [(1, 1)])
    with pytest.raises(ValueError, match="not finite"):
        deembed.cut_current([[1e308, 0], [1e308, 0]], [(0, 1), (1, 1)])


@pytest.mark.parametrize("name,z,gamma,ell", STANDARD)
def test_AK_005a_even_odd(name, z, gamma, ell):
    """[D, N3] Z' = Z of T(2L), I_c = (-1, +1) / (2 cosh gamma L): the box is T(L).

    Derivation (test only): the drive I_1 = 1, I_2 = -1 gives I_A = -1/cosh gamma L, so
    d = -1/I_A = cosh gamma L; equivalently from item d's Y^E_21 = -1/(Z sinh gamma L)
    through Y^S_3k."""
    assert_standard_range(z, gamma, ell)
    z_std = z_of(line_abcd(z, gamma, 2 * ell))
    half = 1 / (2 * np.cosh(gamma * ell))
    box = deembed.error_box(z_std, np.array([-half, half]))
    err = rel(box_abcd(box), line_abcd(z, gamma, ell))
    log("test_AK_005a_even_odd", f"{name} L={ell}", rel=err, tol=REL_T1,
        asymmetry_z=box.asymmetry_z, asymmetry_i=box.asymmetry_i)
    assert err <= REL_T1
    assert box.asymmetry_z == 0.0 and box.asymmetry_i == 0.0


def test_AK_005a_vs_rautio():
    """Oracle (i): the even/odd form equals RO2005 (4), (5) on random mirror-symmetric Z'."""
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for draw in range(20):
        while True:
            p, q = normal(rng, (2,))
            i_c = normal(rng, (2,))
            z_std = np.array([[p, q], [q, p]])
            if np.linalg.cond(z_std) <= 30 and abs(i_c[0] - i_c[1]) >= 0.5:
                break
        z_inv = np.linalg.inv(z_std)
        y_s = np.zeros((3, 2), dtype=complex)
        y_s[0:2, :] = z_inv
        for k in range(2):
            y_s[2, k] = i_c[0] * z_inv[0, k] + i_c[1] * z_inv[1, k]
        ref = deembed.soc_error_box(*deembed.soc_short_open(y_s))
        got = deembed.error_box(z_std, i_c)
        worst = max(worst, rel(box_abcd(got), box_abcd(ref)))
    log("test_AK_005a_vs_rautio", "20 draws", rel=worst, tol=REL_T1)
    assert worst <= REL_T1


def test_AK_005a_symmetrisation():
    """Z' with Z'11 != Z'22: the boxes of Z', J Z' J and (Z' + J Z' J)/2 agree (review I2).
    Z' + E with E antisymmetric (E12 = -E21 != 0, diagonal 0) gives the box of Z': only
    (Z'12 + Z'21)/2 enters (WP-07c-07e-fix 4.2.7)."""
    rng = np.random.default_rng(SEED)
    worst = 0.0
    worst_anti = 0.0
    for draw in range(20):
        g = normal(rng, (2, 2))
        z_std = g + g.T
        i_c = normal(rng, (2,))
        ref = box_abcd(deembed.error_box(z_std, i_c))
        mirrored = J @ z_std @ J
        for other in (mirrored, (z_std + mirrored) / 2):
            worst = max(worst, rel(box_abcd(deembed.error_box(other, i_c)), ref))
        e12 = normal(rng, ())
        anti = np.array([[0.0, e12], [-e12, 0.0]])
        worst_anti = max(worst_anti, rel(box_abcd(deembed.error_box(z_std + anti, i_c)), ref))
    log("test_AK_005a_symmetrisation", "20 draws", rel=worst, rel_antisymmetric=worst_anti,
        tol=REL_T1)
    assert worst <= REL_T1
    assert worst_anti <= REL_T1


def test_AK_005a_asymmetry():
    """Hand values of both asymmetry ratios (review I6; |q| > |1.1 p|)."""
    p, q = 2 + 1j, 5 - 3j
    box = deembed.error_box(np.array([[1.1 * p, q], [q, p]]), np.array([1.0, -0.8]))
    err_z = rel(box.asymmetry_z, 0.1 / 1.1)
    err_i = rel(box.asymmetry_i, 0.2 / 1.8)
    log("test_AK_005a_asymmetry", "hand", rel_z=err_z, rel_i=err_i, tol=REL_T1)
    assert err_z <= REL_T1
    assert err_i <= REL_T1
    # second hand case, not collinear (WP-07c-07e-fix 4.2.3): Z'11 = 3 + 4j and Z'22 = 4 + 3j
    # (same modulus 5, different phase): |Z'11 - Z'22| / |Z'11| = |-1 + 1j| / 5 = sqrt(2) / 5
    # (the difference of the moduli would give 0); I_c = (2 + 1j, -1 + 1j), complex, not
    # opposite: |I1 + I2| / |I1 - I2| = |1 + 2j| / |3| = sqrt(5) / 3 (the moduli would give
    # (sqrt(5) - sqrt(2)) / (sqrt(5) + sqrt(2)) = 0.225).
    box = deembed.error_box(np.array([[3 + 4j, q], [q, 4 + 3j]]), np.array([2 + 1j, -1 + 1j]))
    err_z = rel(box.asymmetry_z, math.sqrt(2) / 5)
    err_i = rel(box.asymmetry_i, math.sqrt(5) / 3)
    log("test_AK_005a_asymmetry", "hand, not collinear", rel_z=err_z, rel_i=err_i, tol=REL_T1)
    assert err_z <= REL_T1
    assert err_i <= REL_T1


def test_AK_005a_checks():
    """Every refusal of Sec. 4.2 for `error_box`, one call each."""
    z_good = np.array([[3.0, 1.0], [1.0, 3.0]])
    i_good = np.array([1.0, -1.0])
    for bad in BAD_2X2:
        with pytest.raises(ValueError, match="^z_std must"):
            deembed.error_box(bad, i_good)
    for bad in (None, "abc", [1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], 1.0, [1.0, np.nan],
                [np.inf, 1.0], [True, False]):
        with pytest.raises(ValueError, match="^i_c must"):
            deembed.error_box(z_good, bad)
    with pytest.raises(ValueError, match="I_A"):
        deembed.error_box(z_good, [1.0 + 1.0j, 1.0 + 1.0j])
    with pytest.raises(ValueError, match="Z\\^E = Z\\^M"):
        deembed.error_box([[3.0, 1.0], [-1.0, 3.0]], i_good)
    with pytest.raises(ValueError, match="Z'11 = 0"):
        deembed.error_box([[0.0, 1.0], [1.0, 3.0]], i_good)
    with pytest.raises(ValueError, match="overflows"):
        deembed.error_box(z_good, [1e-310, 0.0])
    assert isinstance(deembed.error_box(z_good, i_good), ErrorBox)


# ================================================================================== AK-005b


def test_AK_005b_random():
    """T2: random reciprocal boxes (port 1: |a - d| >= 0.5) and random symmetric Z_D,
    M = 1 ... 4, the embedding coded here: Z_D recovered; port 1's box reversed is detected;
    the condition number."""
    rng = np.random.default_rng(SEED)
    worst, smallest_change, worst_cond, largest_cond = 0.0, math.inf, 0.0, 0.0
    for m in range(1, 5):
        for draw in range(20):
            coeffs = []
            for p in range(m):
                while True:
                    a, b, c = normal(rng, (3,))
                    d = (1 + b * c) / a
                    if p > 0 or abs(a - d) >= 0.5:
                        break
                coeffs.append((a, b, c, d))
            g = normal(rng, (m, m))
            z_d = g + g.T
            a_m = np.diag([k[0] for k in coeffs])
            b_m = np.diag([k[1] for k in coeffs])
            c_m = np.diag([k[2] for k in coeffs])
            d_m = np.diag([k[3] for k in coeffs])
            z_m = (a_m @ z_d + b_m) @ np.linalg.inv(c_m @ z_d + d_m)
            boxes = [ErrorBox(a, b, c, d, None, None) for a, b, c, d in coeffs]
            result = deembed.deembed_z(z_m, boxes)
            assert isinstance(result, Deembedded)
            worst = max(worst, mrel(result.z_d, z_d))
            a0, b0, c0, d0 = coeffs[0]
            reversed_boxes = [ErrorBox(d0, b0, c0, a0, None, None)] + boxes[1:]
            changed = deembed.deembed_z(z_m, reversed_boxes).z_d
            smallest_change = min(smallest_change, mrel(changed, z_d))
            cond_ref = np.linalg.cond(a_m - z_m @ c_m)
            worst_cond = max(worst_cond, rel(result.condition, cond_ref))
            largest_cond = max(largest_cond, float(cond_ref))
    log("test_AK_005b_random", "M=1..4, 20 draws", mrel=worst, tol=REL_T2,
        min_change=smallest_change, rel_cond=worst_cond, max_cond=largest_cond)
    assert worst <= REL_T2
    assert smallest_change > DETECT
    assert worst_cond <= REL_T2


@pytest.mark.parametrize("name,z,gamma,ell", STANDARD)
def test_AK_005b_mirror_port(name, z, gamma, ell):
    """Item e: E = P T(L) at both ports of P T(3L) rev(P) gives T(L); rev(E) on port 2 does
    not (review I3)."""
    x = 0.2 * abs(z)
    b = 0.3 / abs(z)
    p = np.array([[1, 1j * x], [0, 1]]) @ np.array([[1, 0], [1j * b, 1]])
    e = p @ line_abcd(z, gamma, ell)
    z_m = z_of(p @ line_abcd(z, gamma, 3 * ell) @ rev(p))
    ref = z_of(line_abcd(z, gamma, ell))
    got = deembed.deembed_z(z_m, [box_of(e), box_of(e)])
    err = mrel(got.z_d, ref)
    wrong = deembed.deembed_z(z_m, [box_of(e), box_of(rev(e))])
    change = mrel(wrong.z_d, ref)
    log("test_AK_005b_mirror_port", f"{name} L={ell}", mrel=err, tol=REL_T2, change=change)
    assert err <= REL_T2
    assert change > DETECT


def test_AK_005b_asymmetry():
    """Hand values of the asymmetry report (review I6); Z_D = 0 gives 0.0."""
    box = ErrorBox(2.0, 0.0, 0.0, 0.5, None, None)
    z_m = np.array([[1.0, 2.0], [2.5, 4.0]])
    result = deembed.deembed_z(z_m, [box, box])
    assert np.all(result.z_d == z_m / 4)
    assert result.asymmetry == 0.125
    # complex Z_M (WP-07c-07e-fix 4.2.5): Z_D = Z_M / 4 stays exact, max|Z_D - Z_D^T| /
    # max|Z_D| = |(1 + 1j)(2 - 2.5)/4| / |(1 + 1j) 4/4| = 0.125 (Z_D - Z_D^H would not vanish
    # on the diagonal)
    complex_m = (1 + 1j) * z_m
    complex_result = deembed.deembed_z(complex_m, [box, box])
    assert np.all(complex_result.z_d == complex_m / 4)
    err_complex = rel(complex_result.asymmetry, 0.125)
    assert err_complex <= 1e-15
    zero = deembed.deembed_z([[1.0]], [ErrorBox(1.0, 1.0, 0.0, 1.0, None, None)])
    assert np.all(zero.z_d == 0)
    assert zero.asymmetry == 0.0
    log("test_AK_005b_asymmetry", "hand", asymmetry=result.asymmetry, zero=zero.asymmetry,
        complex_asymmetry=complex_result.asymmetry, rel_complex=err_complex)


def test_AK_005b_checks(monkeypatch):
    """Every refusal of Sec. 4.2 for `deembed_z`, one call each, before any
    numpy.linalg.solve; the singular A - Z_M C and a non-finite Z_D after it."""
    calls = counted_solve(monkeypatch)
    good_box = ErrorBox(1.0, 0.5, 0.0, 1.0, None, None)
    good_z = np.array([[40.0 + 15.0j, 12.0 - 30.0j], [11.0 - 28.0j, 65.0 - 45.0j]])
    for bad in (None, "abc", [[1.0, 2.0], [3.0]], np.array([[True]]), np.zeros((2, 3)),
                np.zeros((0, 0)), np.zeros(2), 50.0, [[np.nan]], [[complex(0, np.inf)]]):
        with pytest.raises(ValueError, match="^z_m must"):
            deembed.deembed_z(bad, [good_box])
    for bad in (None, good_box, [good_box], [good_box] * 3, "ab", (good_box,)):
        with pytest.raises(ValueError, match="^boxes must"):
            deembed.deembed_z(good_z, bad)
    for bad in ((1.0, 0.0, 0.0, 1.0), None, ErrorBox(np.nan, 0.0, 0.0, 1.0, None, None),
                ErrorBox(1.0, complex(0, np.inf), 0.0, 1.0, None, None),
                ErrorBox(None, 0.0, 0.0, 1.0, None, None), ErrorBox(1.0, "0", 0.0, 1.0, None, None),
                ErrorBox(1.0, 0.0, np.zeros(2), 1.0, None, None)):
        with pytest.raises(ValueError, match="^boxes\\[1\\]"):
            deembed.deembed_z(good_z, [good_box, bad])
    assert calls == []
    assert deembed.deembed_z(good_z, [good_box, good_box]).z_d.shape == (2, 2)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="A - Z_M C"):
        deembed.deembed_z([[1.0]], [ErrorBox(1.0, 0.0, 1.0, 1.0, None, None)])
    assert len(calls) == 2
    with pytest.raises(ValueError, match="Z_M D - B is not finite"):
        deembed.deembed_z([[1e308]], [ErrorBox(1.0, 0.0, 0.0, 10.0, None, None)])
    assert len(calls) == 2
    with pytest.raises(ValueError, match="Z_D of item e is not finite"):
        deembed.deembed_z([[1e308]], [ErrorBox(1e-10, 0.0, 0.0, 1.0, None, None)])
    assert len(calls) == 3


# ================================================================================== AK-005c


@pytest.mark.parametrize("name,z,gamma,ell", STANDARD)
def test_AK_005c_ideal_line(name, z, gamma, ell):
    """abcd_from_z, gamma, Z_c (Re Z_c > 0), eps_eff and gain on the ideal lines (T1)."""
    assert_standard_range(z, gamma, ell)
    t = line_abcd(z, gamma, ell)
    z_d = z_of(t)
    err_abcd = rel(deembed.abcd_from_z(z_d), t)
    line = deembed.line_parameters(z_d, ell, K0)
    assert isinstance(line, LineParameters) and line.available
    err_gamma = rel(line.gamma, gamma)
    err_zc = rel(line.z_c, z)
    err_eps = rel(line.eps_eff, -(gamma / K0) ** 2)
    log("test_AK_005c_ideal_line", f"{name} L={ell}", rel_abcd=err_abcd, rel_gamma=err_gamma,
        rel_zc=err_zc, rel_eps=err_eps, tol=REL_T1)
    assert err_abcd <= REL_T1
    assert err_gamma <= REL_T1
    assert err_zc <= REL_T1
    assert line.z_c.real > 0
    assert err_eps <= REL_T1
    assert line.gain is False


def test_AK_005c_ideal_line_near_lossless():
    """N1: Re gamma = -1e-6 is reported (gain True), not forced."""
    gamma, z, ell = -1e-6 + 30j, 50.0, 0.030
    line = deembed.line_parameters(z_of(line_abcd(z, gamma, ell)), ell, K0)
    err = rel(line.gamma, gamma)
    log("test_AK_005c_ideal_line_near_lossless", "near-lossless", rel_gamma=err, tol=REL_T1, gain=line.gain)
    assert err <= REL_T1
    assert line.gain is True


@pytest.mark.parametrize("shift_ratio", [0.1, -0.1])
@pytest.mark.parametrize("name,z,gamma,ell", SHIFTED)
def test_AK_005c_shift(name, z, gamma, ell, shift_ratio):
    """[D] A plane shifted by s: the de-embedded lines are ell_k - 2s long (built directly):
    delta_Z = 0, delta_gamma = |s/L|/(1 - s/L), Re shift = s, Im shift ~ 0, beta_ell_1."""
    s = shift_ratio * ell
    assert abs(gamma * (ell - 2 * s)) >= 0.3
    assert (gamma * (2 * ell - 2 * s)).imag <= 0.8 * math.pi
    lines = [deembed.line_parameters(z_of(line_abcd(z, gamma, ell_k - 2 * s)), ell_k, K0)
             for ell_k in (ell, 2 * ell)]
    check = deembed.self_check(lines[0], ell, lines[1], 2 * ell)
    assert isinstance(check, SelfCheck)
    err_dg = rel(check.delta_gamma, abs(s / ell) / (1 - s / ell))
    err_re = rel(check.shift.real, s)
    im_over_l = abs(check.shift.imag) / ell
    err_bl = rel(check.beta_ell_1, gamma.imag * (ell - 2 * s))
    log("test_AK_005c_shift", f"{name} L={ell} s={s}", delta_z=check.delta_z, rel_dg=err_dg,
        rel_re_s=err_re, im_s_over_l=im_over_l, rel_beta_ell=err_bl, tol=REL_T1)
    assert check.delta_z <= REL_T1
    assert err_dg <= REL_T1
    assert err_re <= REL_T1
    assert im_over_l <= REL_T1
    assert err_bl <= REL_T1


@pytest.mark.parametrize("name,z,gamma,ell", SHIFTED)
def test_AK_005c_blind_scale(name, z, gamma, ell):
    """[D] The blind family of item f: a scale error k of the cut current.

    Derivation (test only): with E' = E diag(k, 1/k) at both ports, E' M rev(E') = E T rev(E)
    gives M = diag(1/k, k) T diag(k, 1/k) (rev(diag(k, 1/k)) = diag(1/k, k)); both lines give
    the same gamma, so delta_gamma = delta_Z = 0, and Z_c comes out as Z/k^2."""
    k = 1.2
    left, right = np.diag([1 / k, k]), np.diag([k, 1 / k])
    lines = [deembed.line_parameters(z_of(left @ line_abcd(z, gamma, ell_k) @ right), ell_k, K0)
             for ell_k in (ell, 2 * ell)]
    check = deembed.self_check(lines[0], ell, lines[1], 2 * ell)
    err_z1 = rel(lines[0].z_c, z / k**2)
    err_z2 = rel(lines[1].z_c, z / k**2)
    log("test_AK_005c_blind_scale", f"{name} L={ell}", delta_gamma=check.delta_gamma,
        delta_z=check.delta_z, rel_zc1=err_z1, rel_zc2=err_z2, tol=REL_T1)
    assert check.delta_gamma <= REL_T1
    assert check.delta_z <= REL_T1
    assert err_z1 <= REL_T1
    assert err_z2 <= REL_T1


def assert_unavailable(line):
    assert line.available is False
    assert line.gamma is None and line.z_c is None and line.eps_eff is None
    assert line.gain is None


def test_AK_005c_unavailable():
    """N2, Q282: half wave, Im w = 0, the beta bound, and the self-check of an unavailable
    line."""
    # (i) half wave
    ell_half = math.pi / 30
    for z in (50.0, 37.0 + 2.0j):
        z_d = z_of(line_abcd(z, 30j, ell_half))
        abcd = deembed.abcd_from_z(z_d)
        mean = (abcd[0, 0] + abcd[1, 1]) / 2
        assert mean == -1
        w = np.arccosh(complex(mean))
        if w.imag < 0:
            w = -w
        assert w == 1j * math.pi
        assert_unavailable(deembed.line_parameters(z_d, ell_half, K0))
        log("test_AK_005c_unavailable", f"(i) half wave Z={z}", mean=mean, w=w)
    exact = np.array([[-1.0, 1.0 + 1.0j], [1.0, -1.0]])
    abcd = deembed.abcd_from_z(exact)
    assert (abcd[0, 0] + abcd[1, 1]) / 2 == -1
    assert_unavailable(deembed.line_parameters(exact, ell_half, K0))
    # (ii) Im w = 0
    real_case = np.array([[2.0, 1.0], [1.0, 2.0]])
    abcd = deembed.abcd_from_z(real_case)
    assert (abcd[0, 0] + abcd[1, 1]) / 2 == 2
    assert_unavailable(deembed.line_parameters(real_case, 0.010, K0))
    # (iii) the beta bound
    ell_long = 1.2 * math.pi / 30
    z_long = z_of(line_abcd(50.0, 30j, ell_long))
    aliased = deembed.line_parameters(z_long, ell_long, K0)
    assert aliased.available
    err_alias = rel(aliased.gamma, 20j)
    log("test_AK_005c_unavailable", "(iii) alias", rel_gamma=err_alias, tol=REL_T1)
    assert err_alias <= REL_T1
    assert_unavailable(deembed.line_parameters(z_long, ell_long, K0, beta_max=30.0))
    ell_short = 0.9 * math.pi / 30
    z_short = z_of(line_abcd(50.0, 30j, ell_short))
    assert deembed.line_parameters(z_short, ell_short, K0,
                                   beta_max=0.99 * math.pi / ell_short).available
    assert_unavailable(deembed.line_parameters(z_short, ell_short, K0,
                                               beta_max=1.01 * math.pi / ell_short))
    # at equality beta_max ell = pi the line is unavailable (WP-07c-07e-fix 4.2.6):
    # gamma = 0.1 + 2j, ell = 0.5 (Im gamma ell = 1 < pi), beta_max = 2 pi
    assert 0.5 * (2 * math.pi) == math.pi
    z_equal = z_of(line_abcd(50.0, 0.1 + 2j, 0.5))
    assert deembed.line_parameters(z_equal, 0.5, K0).available
    assert_unavailable(deembed.line_parameters(z_equal, 0.5, K0, beta_max=2 * math.pi))
    # (iv) self-check with one unavailable line, both orders, ell_1 < ell_2 kept
    ell = 0.020
    good = deembed.line_parameters(z_of(line_abcd(50.0, 30j, ell)), ell, K0)
    assert good.available
    half = deembed.line_parameters(z_of(line_abcd(50.0, 30j, ell_half)), ell_half, K0)
    for first, second in ((good, half), (half, good)):
        check = deembed.self_check(first, ell, second, ell_half)
        assert check == SelfCheck(None, None, None, None)


def test_AK_005c_delta_z():
    """Hand case of delta_Z (WP-07c-07e-fix 4.2.4): hand-made available lines with the same
    gamma = 30j (eps_eff = -(gamma / k0)^2), Z_c,1 = 60, Z_c,2 = 50: delta_Z = |60 - 50| / |50|
    = 0.2 (rel 1e-15; normalised by |Z_c,1| it would be 1/6)."""
    gamma = 30j
    eps_eff = -((gamma / K0) ** 2)
    line_1 = LineParameters(True, gamma, 60.0 + 0j, eps_eff, False)
    line_2 = LineParameters(True, gamma, 50.0 + 0j, eps_eff, False)
    check = deembed.self_check(line_1, 0.010, line_2, 0.020)
    err = rel(check.delta_z, 0.2)
    log("test_AK_005c_delta_z", "hand", delta_z=check.delta_z, rel=err, tol=1e-15)
    assert err <= 1e-15


def test_AK_005c_checks():
    """Every refusal of Sec. 4.2 for `abcd_from_z`, `line_parameters`, `self_check`, one call
    each."""
    good_z = np.array([[3.0, 1.0 + 1.0j], [1.0 + 1.0j, 3.0]])
    for bad in BAD_2X2:
        with pytest.raises(ValueError, match="^z must"):
            deembed.abcd_from_z(bad)
        with pytest.raises(ValueError, match="^z_d must"):
            deembed.line_parameters(bad, 0.01, K0)
    with pytest.raises(ValueError, match="Z21 is zero"):
        deembed.abcd_from_z([[1.0, 1.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="Z21 is zero"):
        deembed.line_parameters([[1.0, 1.0], [0.0, 1.0]], 0.01, K0)
    with pytest.raises(ValueError, match="overflows"):
        deembed.abcd_from_z([[1e300, 1.0], [1e-10, 1.0]])
    for bad in BAD_POSITIVE:
        with pytest.raises(ValueError, match="^ell must"):
            deembed.line_parameters(good_z, bad, K0)
        with pytest.raises(ValueError, match="^k0 must"):
            deembed.line_parameters(good_z, 0.01, bad)
        if bad is not None:
            with pytest.raises(ValueError, match="^beta_max must"):
                deembed.line_parameters(good_z, 0.01, K0, beta_max=bad)
    assert deembed.abcd_from_z(good_z).shape == (2, 2)
    line = LineParameters(True, 30j, 50.0 + 0j, -1.0 + 0j, False)
    for bad in (None, (True, 30j, 50.0, -1.0, False), SelfCheck(None, None, None, None)):
        with pytest.raises(ValueError, match="^line_1 must"):
            deembed.self_check(bad, 0.01, line, 0.02)
        with pytest.raises(ValueError, match="^line_2 must"):
            deembed.self_check(line, 0.01, bad, 0.02)
    for bad in BAD_POSITIVE:
        with pytest.raises(ValueError, match="^ell_1 must"):
            deembed.self_check(line, bad, line, 0.02)
        with pytest.raises(ValueError, match="^ell_2 must"):
            deembed.self_check(line, 0.01, line, bad)
    for ell_2 in (0.01, 0.005):
        with pytest.raises(ValueError, match="^ell_2 must be > ell_1"):
            deembed.self_check(line, 0.01, line, ell_2)
    with pytest.raises(ValueError, match="line_2.gamma is zero"):
        deembed.self_check(line, 0.01, LineParameters(True, 0j, 50.0, -1.0, False), 0.02)
    with pytest.raises(ValueError, match="line_2.z_c is zero"):
        deembed.self_check(line, 0.01, LineParameters(True, 30j, 0j, -1.0, False), 0.02)
    with pytest.raises(ValueError, match="gamma_d"):
        deembed.self_check(LineParameters(True, 2j, 50.0, -1.0, False), 1.0,
                           LineParameters(True, 1j, 50.0, -1.0, False), 2.0)
    with pytest.raises(ValueError, match="^line_1.gamma must"):
        deembed.self_check(LineParameters(True, None, 50.0, -1.0, False), 0.01, line, 0.02)
    assert isinstance(deembed.self_check(line, 0.01, line, 0.02), SelfCheck)
