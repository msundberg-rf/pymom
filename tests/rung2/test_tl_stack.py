"""Rung 2 tests, first part: layer stack, per-layer constants, reflection recursions, ray terms.

Work package: WP-02a, Sec. 6.
Register entries: AA-059a, AA-059b, AA-059, AA-060, AA-063, AA-064, AA-065; each test uses
the `test.tolerance` of the entry it is named after.

Tolerance form (spec/ladder.md, rungs 4, 5): |value - oracle| <= max(rel |oracle|, abs).
Sample set as in WP-02a Sec. 6: fixed values, no random numbers, f = 1 GHz.
Decided spec issues (D70, D71), tolerances unchanged:
WP-02a-1, at the k_s (1 +- 1e-9) samples test_AA_059b_closed_form checks k_z by the radicand
residual (as test_AA_017_closed_form) and Z_n, t_n from the code's own k_z;
WP-02a-2, the layer-split and zero-thickness tests leave out the k_s samples.
"""

import math

import mpmath
import numpy as np
import pytest
from rung2_samples import (  # shared sample set (moved here for WP-02b)
    E434,
    K0,
    KRHO_EVAN,
    LOSSY,
    MODES,
    MU_UNI,
    OMEGA,
    SPLITS,
    STACK_MODE,
    STACK_MODE_059B,
    STACKS,
    STACKS_059B,
    VAC,
    close,
    finite_layers,
    is_lossless,
    krho_all,
    krho_near_branch,
    krho_no_branch,
    krho_real,
    krho_regular,
    mirror,
    mpc,
    recursions,
    scale_of,
)

from pymom import kernels, ports, tl

# Tolerances of the register entries (spec/register/*.yaml, test.tolerance).
TOL_059B = dict(rel=1.0e-12)
TOL_059 = dict(rel=1.0e-12, abs_=1.0e-15)
TOL_060 = dict(rel=1.0e-12, abs_=1.0e-15)
TOL_063 = dict(rel=1.0e-13)
TOL_064 = dict(rel=1.0e-14)
TOL_065 = dict(rel=1.0e-14, abs_=1.0e-18)


# ------------------------------------------------------------------- AA-059a


@pytest.mark.parametrize("name", STACKS)
def test_AA_059a_layer_of(name):
    st = STACKS[name]
    h = st.heights
    big_n = st.n_layers
    for n in range(2, big_n + 1):
        assert st.layer_of(h[n - 1]) == n
        assert st.layer_of(math.nextafter(h[n - 1], -math.inf)) == n - 1
    if st.bottom == "halfspace":
        ref = h[1] if big_n > 1 else 0.0
        for dz in (1e-3, 1.0, 1e3, 1e30):
            assert st.layer_of(ref - dz) == 1
    else:
        assert st.layer_of(h[0]) == 1
        with pytest.raises(ValueError):
            st.layer_of(math.nextafter(h[0], -math.inf))
    if st.top == "halfspace":
        ref = h[-2] if big_n > 1 else 0.0
        for dz in (1e-3, 1.0, 1e3, 1e30):
            assert st.layer_of(ref + dz) == big_n
    else:
        assert st.layer_of(h[-1]) == big_n  # D65
        with pytest.raises(ValueError):
            st.layer_of(math.nextafter(h[-1], math.inf))
    if big_n == 1:  # D66
        lo = h[0] if st.bottom == "pec" else -1.0
        hi = h[-1] if st.top == "pec" else 1.0
        for z in (lo, 0.25 * (3 * lo + hi), 0.5 * (lo + hi), hi):
            assert st.layer_of(z) == 1


def test_AA_059a_thickness():
    given = {
        # name: (n_layers, heights)
        "H1": (1, (-math.inf, math.inf)),
        "P1": (1, (0.0, 1e-3)),
        "H2": (2, (-math.inf, 0.0, math.inf)),
        "H3": (3, (-math.inf, 0.0, 1e-3, math.inf)),
        "HS": (2, (-math.inf, 0.0, math.inf)),
        "MS": (2, (0.0, 1.524e-3, math.inf)),
        "M5": (5, (0.0, 0.635e-3, 0.835e-3, 1.335e-3, 2.335e-3, math.inf)),
        "SL": (2, (0.0, 0.8e-3, 1.6e-3)),
    }
    for name, st in STACKS.items():
        big_n, heights = given[name]
        assert st.n_layers == big_n, name
        assert st.heights == heights, name
        assert len(st.layers) == big_n, name
        for n in range(1, big_n + 1):
            lo, hi = heights[n - 1], heights[n]
            if math.isinf(lo) or math.isinf(hi):
                assert st.thickness(n) is None, (name, n)
            else:
                assert st.thickness(n) == hi - lo, (name, n)


INVALID = {
    "equal heights": dict(layers=[E434, E434, E434], interfaces=[0.0, 0.0]),
    "decreasing heights": dict(layers=[E434, E434, E434], interfaces=[1e-3, 0.0]),
    "pec bottom without height": dict(layers=[E434, VAC], interfaces=[0.0], bottom="pec"),
    "pec top without height": dict(layers=[E434, VAC], interfaces=[0.0], top="pec"),
    "height for half-space bottom": dict(layers=[E434, VAC], interfaces=[0.0], z_bottom=-1e-3),
    "height for half-space top": dict(layers=[E434, VAC], interfaces=[0.0], z_top=1e-3),
    "bottom pec on the interface": dict(
        layers=[E434, VAC], interfaces=[0.0], bottom="pec", z_bottom=0.0),
    "bottom pec above the interface": dict(
        layers=[E434, VAC], interfaces=[0.0], bottom="pec", z_bottom=1e-3),
    "top pec on the interface": dict(
        layers=[E434, VAC], interfaces=[0.0], top="pec", z_top=0.0),
    "top pec below the interface": dict(
        layers=[E434, VAC], interfaces=[0.0], top="pec", z_top=-1e-3),
    "N=1 pec planes reversed": dict(
        layers=[E434], interfaces=[], bottom="pec", top="pec", z_bottom=1e-3, z_top=0.0),
    "N=1 pec planes equal": dict(
        layers=[E434], interfaces=[], bottom="pec", top="pec", z_bottom=0.0, z_top=0.0),
    "unknown bottom": dict(layers=[E434, VAC], interfaces=[0.0], bottom="pmc"),
    "unknown top": dict(layers=[E434, VAC], interfaces=[0.0], top="open"),
    "no layers": dict(layers=[], interfaces=[]),
    "too many interfaces": dict(layers=[E434, VAC], interfaces=[0.0, 1e-3]),
    "too few interfaces": dict(layers=[E434, E434, VAC], interfaces=[0.0]),
}


@pytest.mark.parametrize("case", INVALID)
def test_AA_059a_invalid(case):
    with pytest.raises(ValueError):
        tl.Stack(**INVALID[case])


LAYER_BAD = (math.nan, math.inf, -math.inf, complex(1.0, math.nan), complex(math.inf, 0.0),
             0, 0.0, 0j, True, False, np.bool_(True), "4.0", None, [4.0])
LAYER_GOOD = (4, 4.0, 4 - 0.1j, np.int64(4), np.float32(4.0), np.float64(4.0),
              np.complex128(4 - 0.1j), 4 + 0.1j)  # the last one: an active medium


@pytest.mark.parametrize("index", range(4))
def test_AA_059a_layer_checks(index):
    """`Layer` checks each of its four parameters once at construction (Q148 (iv), WP-04c
    Sec. 6): nan, +-inf, 0, a bool or numpy.bool_, a string, None raise ValueError; int,
    float, complex and NumPy scalars are accepted and stored as `complex` (exact); an active
    medium (Im eps > 0) is accepted."""
    for bad in LAYER_BAD:
        args = [2.0, 2.0, 1.0, 1.0]
        args[index] = bad
        with pytest.raises(ValueError):
            tl.Layer(*args)
    for good in LAYER_GOOD:
        args = [2.0, 2.0, 1.0, 1.0]
        args[index] = good
        layer = tl.Layer(*args)
        stored = (layer.eps_t, layer.eps_z, layer.mu_t, layer.mu_z)
        assert all(type(v) is complex for v in stored), stored
        assert stored[index] == complex(good)


# ------------------------------------------------------------------- AA-059b


def oracle_constants(mode, st, krho):
    """k_zn (AA-017), Z_n (AA-018), t_n in mpmath (50 digits) from the Layer data."""
    with mpmath.workdps(50):
        omega = mpmath.mpf(OMEGA)
        eps0 = mpmath.mpf(tl.EPS_0)
        mu0 = mpmath.mpf(tl.MU_0)
        k0 = omega * mpmath.sqrt(mu0 * eps0)
        kr = mpc(krho)
        out = []
        for n in range(1, st.n_layers + 1):
            layer = st.layers[n - 1]
            eps_t, eps_z = mpc(layer.eps_t), mpc(layer.eps_z)
            mu_t, mu_z = mpc(layer.mu_t), mpc(layer.mu_z)
            kt2 = k0**2 * mu_t * eps_t
            nu = eps_t / eps_z if mode == "e" else mu_t / mu_z
            r = mpmath.sqrt(kt2 - nu * kr**2)
            if r.imag > 0:
                r = -r
            z = r / (omega * eps0 * eps_t) if mode == "e" else omega * mu0 * mu_t / r
            lo, hi = st.heights[n - 1], st.heights[n]
            if math.isinf(lo) or math.isinf(hi):
                t = None
            else:
                d = mpmath.mpf(hi) - mpmath.mpf(lo)
                t = mpmath.exp(-2j * r * d)
            out.append((complex(r), complex(z), None if t is None else complex(t)))
        return out


def check_closed_form(mode, st, samples):
    bad = []
    for krho in samples:
        kz, zc, t = tl.layer_constants(mode, st, OMEGA, krho)
        for n, (kz_o, z_o, t_o) in enumerate(oracle_constants(mode, st, krho), start=1):
            i = n - 1
            ok = close(kz[i], kz_o, **TOL_059B) and close(zc[i], z_o, **TOL_059B)
            if t_o is None:
                ok = ok and t[i] is None
            else:
                ok = ok and close(t[i], t_o, **TOL_059B)
            if not ok:
                bad.append((n, krho, abs(kz[i] - kz_o) / abs(kz_o)))
    assert not bad, bad[:5]


def check_near_branch(mode, st, samples):
    """k_s (1 +- 1e-9) samples (decision WP-02a-1). k_z is ill-conditioned there (~2.5e8 with
    respect to k_t^2), so k_z is checked by the residual |k_z^2 - w| / max(|k_t^2|, |nu k_rho^2|)
    with w = k_t^2 - nu k_rho^2 from the Layer data (as test_AA_017_closed_form), and Z_n, t_n
    by AA-018 and t_n = exp(-j 2 k_zn d_n) from the code's own k_zn, all in mpmath."""
    bad = []
    with mpmath.workdps(50):
        omega = mpmath.mpf(OMEGA)
        eps0 = mpmath.mpf(tl.EPS_0)
        mu0 = mpmath.mpf(tl.MU_0)
        k0 = omega * mpmath.sqrt(mu0 * eps0)
        for krho in samples:
            kz, zc, t = tl.layer_constants(mode, st, OMEGA, krho)
            kr = mpc(krho)
            for n in range(1, st.n_layers + 1):
                i = n - 1
                layer = st.layers[i]
                eps_t, eps_z = mpc(layer.eps_t), mpc(layer.eps_z)
                mu_t, mu_z = mpc(layer.mu_t), mpc(layer.mu_z)
                kt2 = k0**2 * mu_t * eps_t
                nu = eps_t / eps_z if mode == "e" else mu_t / mu_z
                w = kt2 - nu * kr**2
                k = mpc(kz[i])
                res = abs(k**2 - w) / max(abs(kt2), abs(nu * kr**2))
                ok = res <= TOL_059B["rel"] and k.imag <= 0
                z = k / (omega * eps0 * eps_t) if mode == "e" else omega * mu0 * mu_t / k
                ok = ok and close(zc[i], complex(z), **TOL_059B)
                lo, hi = st.heights[i], st.heights[n]
                if math.isinf(lo) or math.isinf(hi):
                    ok = ok and t[i] is None
                else:
                    t_o = mpmath.exp(-2j * k * (mpmath.mpf(hi) - mpmath.mpf(lo)))
                    ok = ok and close(t[i], complex(t_o), **TOL_059B)
                if not ok:
                    bad.append((n, krho, float(res)))
    assert not bad, bad[:5]


@pytest.mark.parametrize("samples", ["regular", "near_branch"])
@pytest.mark.parametrize("name, mode", STACK_MODE_059B)
def test_AA_059b_closed_form(name, mode, samples):
    st = STACKS_059B[name]
    if samples == "regular":
        check_closed_form(mode, st, krho_regular(st, mode))
    else:
        ks = krho_near_branch(st, mode)
        assert ks
        check_near_branch(mode, st, ks)


@pytest.mark.parametrize("name, mode", STACK_MODE_059B)
def test_AA_059b_lossless_unit_modulus(name, mode):
    st = STACKS_059B[name]
    count = 0
    for krho in krho_real(st, mode):
        _, _, t = tl.layer_constants(mode, st, OMEGA, krho)
        for n in finite_layers(st):
            layer = st.layers[n - 1]
            if is_lossless(layer) and krho < scale_of(layer, mode):
                assert close(abs(t[n - 1]), 1.0, **TOL_059B), (n, krho, t[n - 1])
                count += 1
    if any(is_lossless(st.layers[n - 1]) for n in finite_layers(st)):
        assert count > 0


@pytest.mark.parametrize("name, mode", STACK_MODE_059B)
def test_AA_059b_exponent(name, mode):
    st = STACKS_059B[name]
    for krho in krho_all(st, mode):
        kz, _, t = tl.layer_constants(mode, st, OMEGA, krho)
        for n in range(1, st.n_layers + 1):
            d = st.thickness(n)
            if d is None:
                assert t[n - 1] is None, (n, krho)
            else:
                assert (-2j * kz[n - 1] * d).real <= 0, (n, krho, kz[n - 1])


# ------------------------------------------------------------------- AA-059


@pytest.mark.parametrize("name, mode", STACK_MODE)
def test_AA_059_start_values(name, mode):
    st = STACKS[name]
    for krho in krho_all(st, mode):
        _, zc, _, gl, _ = recursions(mode, st, krho)
        if st.bottom == "halfspace":
            assert gl[0] == 0
            if st.n_layers > 1:
                assert gl[1] == tl.gamma_interface(zc[0], zc[1])
        else:
            assert gl[0] == -1


IDENTICAL = [(label, sp) for label, _, _, sp in SPLITS] + [("H2", STACKS["H2"]), ("H3", STACKS["H3"])]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("label, st", IDENTICAL, ids=[x[0] for x in IDENTICAL])
def test_AA_059_identical_layers(label, st, mode):
    pairs = [n for n in range(1, st.n_layers) if st.layers[n - 1] == st.layers[n]]
    assert pairs
    for krho in krho_all(st, mode):
        _, zc, t, gl, _ = recursions(mode, st, krho)
        for n in pairs:
            assert tl.gamma_interface(zc[n - 1], zc[n]) == 0
            if n == 1 and st.bottom == "halfspace":
                expected = 0.0
            else:
                expected = gl[n - 1] * t[n - 1]
            assert close(gl[n], expected, **TOL_059), (n, krho)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("label, st, n, sp", SPLITS, ids=[x[0] for x in SPLITS])
def test_AA_059_layer_split(label, st, n, sp, mode):
    for krho in krho_no_branch(st, mode):
        gl = recursions(mode, st, krho)[3]
        gl_sp = recursions(mode, sp, krho)[3]
        for j in range(n + 1, st.n_layers + 1):  # original layer j is layer j+1 after the split
            assert close(gl_sp[j], gl[j - 1], **TOL_059), (j, krho, gl_sp[j], gl[j - 1])


def evanescent_constants(st, mode):
    kz, zc, t, gl, gr = recursions(mode, st, KRHO_EVAN)
    for n in finite_layers(st):
        assert abs(t[n - 1]) <= 1e-30, (n, t[n - 1])  # precondition, not a tolerance
    return kz, zc, t, gl, gr


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ("M5", "MS"))
def test_AA_059_thick_lossy(name, mode):
    st = STACKS[name]
    _, zc, _, gl, _ = evanescent_constants(st, mode)
    for n in finite_layers(st):
        if n < st.n_layers:
            g_int = tl.gamma_interface(zc[n - 1], zc[n])
            assert abs(gl[n] - g_int) <= TOL_059["abs_"], (n, gl[n], g_int)


@pytest.mark.parametrize("name, mode", STACK_MODE)
def test_AA_059_zero_thickness(name, mode):
    st = STACKS[name]
    layers = [n for n in finite_layers(st) if n < st.n_layers]
    if not layers:
        pytest.skip(f"{name} has no finite layer with a layer above it")
    for krho in krho_no_branch(st, mode):
        _, zc, t = tl.layer_constants(mode, st, OMEGA, krho)
        for n in layers:
            i = n - 1
            t_one = list(t)
            t_one[i] = 1.0  # d_n -> 0, fed directly
            gl_one = tl.gamma_left(zc, t_one, st.bottom)
            gl_wo = tl.gamma_left(zc[:i] + zc[i + 1:], t[:i] + t[i + 1:], st.bottom)
            for j in range(n + 1, st.n_layers + 1):  # layer j is layer j-1 without layer n
                assert close(gl_one[j - 1], gl_wo[j - 2], **TOL_059), (n, j, krho)


# ------------------------------------------------------------------- AA-060


@pytest.mark.parametrize("name, mode", STACK_MODE)
def test_AA_060_start_values(name, mode):
    st = STACKS[name]
    big_n = st.n_layers
    for krho in krho_all(st, mode):
        _, zc, _, _, gr = recursions(mode, st, krho)
        if st.top == "halfspace":
            assert gr[big_n - 1] == 0
            if big_n > 1:
                assert gr[big_n - 2] == tl.gamma_interface(zc[big_n - 1], zc[big_n - 2])
        else:
            assert gr[big_n - 1] == -1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("label, st", IDENTICAL, ids=[x[0] for x in IDENTICAL])
def test_AA_060_identical_layers(label, st, mode):
    big_n = st.n_layers
    pairs = [n for n in range(2, big_n + 1) if st.layers[n - 1] == st.layers[n - 2]]
    assert pairs
    for krho in krho_all(st, mode):
        _, zc, t, _, gr = recursions(mode, st, krho)
        for n in pairs:
            assert tl.gamma_interface(zc[n - 1], zc[n - 2]) == 0
            if n == big_n and st.top == "halfspace":
                expected = 0.0
            else:
                expected = gr[n - 1] * t[n - 1]
            assert close(gr[n - 2], expected, **TOL_060), (n, krho)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", list(STACKS))
def test_AA_060_mirror(name, mode):
    st = STACKS[name]
    mi = mirror(st)
    big_n = st.n_layers
    assert mi.n_layers == big_n
    for krho in krho_all(st, mode):
        _, _, _, gl, gr = recursions(mode, st, krho)
        _, _, _, gl_m, gr_m = recursions(mode, mi, krho)
        for n in range(1, big_n + 1):
            assert close(gr_m[n - 1], gl[big_n - n], **TOL_060), (n, krho)
            assert close(gl_m[n - 1], gr[big_n - n], **TOL_060), (n, krho)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ("M5", "MS"))
def test_AA_060_thick_lossy(name, mode):
    st = STACKS[name]
    _, zc, _, _, gr = evanescent_constants(st, mode)
    checked = 0
    for n in finite_layers(st):
        if n > 1:
            g_int = tl.gamma_interface(zc[n - 1], zc[n - 2])
            assert abs(gr[n - 2] - g_int) <= TOL_060["abs_"], (n, gr[n - 2], g_int)
            checked += 1
    if name == "M5":
        assert checked == 3


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("label, st, n, sp", SPLITS, ids=[x[0] for x in SPLITS])
def test_AA_060_layer_split(label, st, n, sp, mode):
    for krho in krho_no_branch(st, mode):
        gr = recursions(mode, st, krho)[4]
        gr_sp = recursions(mode, sp, krho)[4]
        for j in range(1, n):  # layers below the split keep their number
            assert close(gr_sp[j - 1], gr[j - 1], **TOL_060), (j, krho, gr_sp[j - 1], gr[j - 1])


# ------------------------------------------------------------------- AA-063


@pytest.mark.parametrize("name, mode", STACK_MODE)
def test_AA_063_limits(name, mode):
    st = STACKS[name]
    for krho in krho_all(st, mode):
        _, _, t, gl, gr = recursions(mode, st, krho)
        for n in range(1, st.n_layers + 1):
            i = n - 1
            if t[i] is None:
                assert tl.d_resonant(gl[i], gr[i], None) == 1
                continue
            assert close(tl.d_resonant(0.0, gr[i], t[i]), 1.0, **TOL_063)
            assert close(tl.d_resonant(gl[i], 0.0, t[i]), 1.0, **TOL_063)
            if gl[i] == 0 or gr[i] == 0:
                assert close(tl.d_resonant(gl[i], gr[i], t[i]), 1.0, **TOL_063)
    if name in ("M5", "MS"):
        _, _, t, gl, gr = evanescent_constants(st, mode)
        for n in finite_layers(st):
            i = n - 1
            assert close(tl.d_resonant(gl[i], gr[i], t[i]), 1.0, **TOL_063), (n,)


def pec_plate_errors(name, mode):
    """(n, k_rho, rel error, ok) of D_n against 1 - exp(-j 2 k_z d) in a one-medium pec-pec
    stack (AA-063, Q155 = D91): k_z of layer_constants (D76), samples D72, mpmath (50 digits)."""
    st = STACKS[name]
    assert st.bottom == "pec" and st.top == "pec", name
    assert all(layer == st.layers[0] for layer in st.layers), name
    out = []
    with mpmath.workdps(50):
        d = mpmath.mpf(st.heights[-1]) - mpmath.mpf(st.heights[0])
        for krho in krho_no_branch(st, mode):
            kz, _, t, gl, gr = recursions(mode, st, krho)
            for n in range(1, st.n_layers + 1):
                i = n - 1
                got = tl.d_resonant(gl[i], gr[i], t[i])
                oracle = 1 - mpmath.exp(-2j * mpc(kz[i]) * d)
                err = float(abs(mpc(got) - oracle) / abs(oracle))
                out.append((n, krho, err, close(got, complex(oracle), **TOL_063)))
    return out


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ["P1", "SL"])
def test_AA_063_pec_plate(name, mode):
    bad = [(n, krho, err) for n, krho, err, ok in pec_plate_errors(name, mode) if not ok]
    assert not bad, (len(bad), bad[:5])


# ------------------------------------------------------------------- AA-064


@pytest.mark.parametrize("name, mode", STACK_MODE)
def test_AA_064_products(name, mode):
    st = STACKS[name]
    for krho in krho_all(st, mode):
        _, _, _, gl, gr = recursions(mode, st, krho)
        for i in range(st.n_layers):
            r1, r2, r3, r4 = tl.r_coeffs(gl[i], gr[i])
            prod = gl[i] * gr[i]
            assert close(r1, gr[i], **TOL_064)
            assert close(r2, gl[i], **TOL_064)
            assert close(r3, prod, **TOL_064)
            assert close(r4, prod, **TOL_064)
            assert close(r3, r1 * r2, **TOL_064)


# ------------------------------------------------------------------- AA-065


def layer_points(st, n):
    lo, hi = st.heights[n - 1], st.heights[n]
    d = st.thickness(n)
    pts = [lo, lo + d / 3, lo + d / 2, math.nextafter(hi, -math.inf)]
    if n == st.n_layers and st.top == "pec":
        pts.append(hi)  # D65
    for z in pts:
        assert st.layer_of(z) == n
    return pts


AA065_CASES = [(name, n) for name in ("M5", "SL", "P1") for n in finite_layers(STACKS[name])]


@pytest.mark.parametrize("name, n", AA065_CASES)
def test_AA_065_identities(name, n):
    st = STACKS[name]
    lo, hi = st.heights[n - 1], st.heights[n]
    d = st.thickness(n)
    pts = layer_points(st, n)
    for z in pts:
        for zp in pts:
            g = tl.path_lengths(z, zp, lo, hi)
            for s, gs in enumerate(g, start=1):
                assert gs is not None and gs >= 0, (s, z, zp, gs)
            assert close(g[0] + g[1], 2 * d, **TOL_065), (z, zp)
            assert close(g[2] + g[3], 4 * d, **TOL_065), (z, zp)


def test_AA_065_halfspace():
    cases = [
        (STACKS["HS"], 1, (-1e-3, -1.0)),
        (STACKS["HS"], 2, (1e-3, 1.0)),
        (STACKS["H1"], 1, (0.0, 1e-3, -1e-3, 1.0, -1.0)),
    ]
    for st, n, pts in cases:
        lo, hi = st.heights[n - 1], st.heights[n]
        for z in pts:
            assert st.layer_of(z) == n
            for zp in pts:
                g = tl.path_lengths(z, zp, lo, hi)
                for gs in g:
                    assert gs is None or math.isfinite(gs), (n, z, zp, g)
                if st.n_layers == 1:
                    assert g == (None, None, None, None)
                elif n == 1:
                    assert g[0] is not None and g[1:] == (None, None, None), g
                else:
                    assert g[1] is not None, g
                    assert g[0] is None and g[2] is None and g[3] is None, g


# ------------------------------------------------- AA-059b: both modes together (WP-08f)

MM = 1.0e-3
SP_08F = tl.Stack([LOSSY, VAC], [0.8 * MM], "pec", "halfspace", z_bottom=0.0)
"""SP of the rung 6 tests (4.34 (1 - 0.02j), 0.8 mm on `pec` | air), from the rung 2 media."""
MASK_08F = tl.Stack([LOSSY, tl.Layer(3.5 * (1 - 0.025j), 3.5 * (1 - 0.025j), 1.0, 1.0), VAC],
                    [0.8 * MM, 0.82 * MM], "pec", "halfspace", z_bottom=0.0)
"""MASK of the rung 6 tests (SP with a 20 um mask layer 3.5 (1 - 0.025j) on top)."""
UNI_08F = tl.Stack([tl.Layer(4.3 - 0.01j, 3.1 - 0.008j, 1.0, 1.0), tl.Layer(1.0, 1.0, 1.0, 1.0)],
                   [0.8 * MM], "pec", "halfspace", z_bottom=0.0)
"""WP-08f test f: a uniaxial lossy layer (nu^e != nu^h) under air."""
MU_UNI_08F = tl.Stack([MU_UNI, tl.Layer(1.0, 1.0, 1.0, 1.0)], [0.8 * MM], "pec", "halfspace",
                      z_bottom=0.0)
"""WP-08f-tests: the magnetic layer MU_UNI (mu_t = 2, mu_z = 1.5; nu^e = 1, nu^h = 2/1.5) under
air."""
NU_IMAG_08F = tl.Stack([tl.Layer(2.0 + 0.02j, 2.0, 1.0, 1.0), tl.Layer(1.0, 1.0, 1.0, 1.0)],
                       [0.8 * MM], "pec", "halfspace", z_bottom=0.0)
"""WP-08f-tests: a lossy layer with nu^e = 1 + 0.01j, nu^h = 1 (equal real parts, different
imaginary parts) under air."""
MODES_08F = {"SP": (SP_08F, 2), "MASK": (MASK_08F, 3), "UNI": (UNI_08F, 3),
             "MU_UNI": (MU_UNI_08F, 3), "NU_IMAG": (NU_IMAG_08F, 3)}
"""Stack and the `tl.kz` calls per `_v_i_pair` (one per layer with nu^e and nu^h the same float,
two per other layer)."""
KRHO_08F = (0.0 + 0j, 0.37 * K0, 2.9 * K0, 50.0 * K0, (0.8 + 0.4j) * K0, (3.1 + 0.05j) * K0)
"""The k_rho of WP-08f test f: four real (0 included), two complex."""
POINTS_08F = {
    "SP": ((0.2 * MM, 0.5 * MM), (0.3 * MM, 1.5 * MM), (0.8 * MM, 0.3 * MM), (0.0, 0.5 * MM)),
    "MASK": ((0.2 * MM, 0.5 * MM), (0.81 * MM, 1.5 * MM), (0.82 * MM, 0.8 * MM),
             (0.0, 0.81 * MM)),
    "UNI": ((0.2 * MM, 0.5 * MM), (0.3 * MM, 1.5 * MM), (0.8 * MM, 0.3 * MM), (0.0, 0.5 * MM)),
    "MU_UNI": ((0.2 * MM, 0.5 * MM), (0.3 * MM, 1.5 * MM), (0.8 * MM, 0.3 * MM),
               (0.0, 0.5 * MM)),
    "NU_IMAG": ((0.2 * MM, 0.5 * MM), (0.3 * MM, 1.5 * MM), (0.8 * MM, 0.3 * MM),
                (0.0, 0.5 * MM)),
}
"""(z, z') per stack: the same layer, different layers, on an interface, on the bottom `pec`
plane."""


def _bits(a, b):
    """a and b the same: both None, or complex numbers with equal parts and equal signs of zero
    (math.copysign)."""
    if a is None or b is None:
        return a is None and b is None
    a, b = complex(a), complex(b)
    return all(x == y and math.copysign(1.0, x) == math.copysign(1.0, y)
               for x, y in ((a.real, b.real), (a.imag, b.imag)))


def _count(monkeypatch, names):
    """Counters around the functions `names` of `pymom.tl` (monkeypatch; `tl`, `kernels` and
    `ports` call them through the module `tl`)."""
    counts = dict.fromkeys(names, 0)
    for name in names:
        real = getattr(tl, name)

        def wrapper(*args, _name=name, _real=real, **kwargs):
            counts[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(tl, name, wrapper)
    return counts


@pytest.mark.parametrize("name", list(MODES_08F))
def test_AA_059b_modes_shared(name, monkeypatch):
    """AA-059b oracle, both modes together (WP-08f Sec. 6.2 f; tlgf.md Sec. 4 "Between the two
    modes", D130), on SP, MASK, UNI, MU_UNI and NU_IMAG (nu^e != nu^h in layer 1 of the last
    three; WP-08f-tests: nu^h = mu_t/mu_z on MU_UNI, equal real parts of nu^e and nu^h on
    NU_IMAG) at 1 GHz, k_rho of KRHO_08F:
    (i) `tl._mode_constants` equals the two `tl._line_constants` calls element by element, signs of
    zero included (k_zn, Z_n those of `layer_constants` too), None where s_n is not formed, as t_n
    (the digits of s_n: AA-062a); (ii) one `tl.kz` call per layer with nu^e and nu^h the same float
    and two per other layer, per `_v_i_pair` call and per `kernels.spectral_kernels` call; (iii)
    `_v_i_pair` equals (v_i("h"), v_i("e")) with the signs of zero, in the same layer, across
    layers, on an interface and on the bottom `pec` plane (0j), and both raise ValueError with the
    same message for z outside the stack;
    (iv) on SP one `ports._voltage_kernel` call (z_g = 0, z_p = 0.8 mm; two and three cut
    points) makes one `kz` call per layer and one set of impedances (`tl._loads`), of the TM mode
    only."""
    stack, per_call = MODES_08F[name]
    for krho in KRHO_08F:
        # (i)
        both = tl._mode_constants(stack, OMEGA, krho)
        for mode, got in zip(("e", "h"), both):
            want = tl._line_constants(mode, stack, OMEGA, krho)
            kz, zc, t = tl.layer_constants(mode, stack, OMEGA, krho)
            for got_list, want_list in zip((*got, *got[:2]), (*want, kz, zc), strict=True):
                assert len(got_list) == len(want_list) == stack.n_layers
                assert all(_bits(g, w) for g, w in zip(got_list, want_list)), (krho, mode)
            assert [s is None for s in got[2]] == [t_n is None for t_n in t]
        # (iii)
        for z, zp in POINTS_08F[name]:
            pair = tl._v_i_pair(stack, OMEGA, krho, z, zp)
            single = (tl.v_i("h", stack, OMEGA, krho, z, zp),
                      tl.v_i("e", stack, OMEGA, krho, z, zp))
            assert _bits(pair[0], single[0]) and _bits(pair[1], single[1]), (krho, z, zp)
            if z == 0.0:
                assert pair == (0j, 0j)
        with pytest.raises(ValueError) as pair_error:
            tl._v_i_pair(stack, OMEGA, krho, -0.1 * MM, 0.5 * MM)
        with pytest.raises(ValueError) as single_error:
            tl.v_i("h", stack, OMEGA, krho, -0.1 * MM, 0.5 * MM)
        assert str(pair_error.value) == str(single_error.value)
    # (ii)
    counts = _count(monkeypatch, ("kz",))
    for krho in KRHO_08F:
        counts["kz"] = 0
        tl._v_i_pair(stack, OMEGA, krho, 0.2 * MM, 0.5 * MM)
        assert counts["kz"] == per_call, (krho, counts)
        if krho != 0:
            counts["kz"] = 0
            kernels.spectral_kernels(stack, OMEGA, krho, 0.2 * MM, 0.5 * MM)
            assert counts["kz"] == per_call, (krho, counts)
    monkeypatch.undo()
    # (iv)
    if name == "SP":
        counts = _count(monkeypatch, ("kz", "z_char", "_loads"))
        for krho in (0.37 * K0, (0.8 + 0.4j) * K0):
            for zp in (0.8 * MM, 0.4 * MM):
                for key in counts:
                    counts[key] = 0
                ports._voltage_kernel(stack, OMEGA, krho, 0.0, 0.8 * MM, zp)
                assert counts == {"kz": 2, "z_char": 2, "_loads": 1}, (krho, zp)
