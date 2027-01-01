"""Rung 4, WP-04a: detour integral from 0 to the break point a (AA-035a).

Oracles and tolerances: spec/algorithms/integration-path.md Sec. 8 and the register entry
AA-035a; cases: WP-04a Sec. 6. All tolerances are relative to A of the call under test unless
stated. Frequency 10 GHz. Calls are cached, so tests that need the same call share it.
"""

import functools
import math
import warnings
from dataclasses import dataclass
from decimal import Decimal

import mpmath
import numpy as np
import pytest
from scipy.special import j0, jv

from pymom import kernels, sommerfeld, tl
from rung2_samples import STACKS

OMEGA = 2.0 * math.pi * 10.0e9
K0 = OMEGA * math.sqrt(tl.MU_0 * tl.EPS_0)

# Test constants of the break-point reference (WP-04a Sec. 6; Decision: D80).
# Two successive reference results agree to this fraction of their size (D84: size = A_seg).
REF_AGREE = 1.0e-15
REF_MAX_DOUBLINGS = 12  # then the test fails instead of looping

VAC = tl.Layer(1.0, 1.0, 1.0, 1.0)
LOSSY434 = tl.Layer(4.34 * (1 - 0.02j), 4.34 * (1 - 0.02j), 1.0, 1.0)
E102 = tl.Layer(10.2, 10.2, 1.0, 1.0)

FULL = (0.0, 1e-6, 1e-3, 0.1, 1.0, 10.0, 100.0, 600.0)
KERNEL_RHOS = (0.0, 1e-3, 1.0, 10.0, 100.0)


def eps_layer(eps):
    return tl.Layer(eps, eps, 1.0, 1.0)


def slab(eps, d):
    """Slab on pec (z = 0), vacuum half-space above."""
    return tl.Stack([eps_layer(eps), VAC], [d], "pec", "halfspace", z_bottom=0.0)


def ab055(stack, eps, z):
    """The kernel exp(-j kz |z|)/(j kz) of AB-055, kz from `tl.kz` of the medium."""
    kt2 = K0**2 * eps

    def f(krho):
        kz = tl.kz(kt2, 1.0, krho)
        return np.exp(-1j * kz * abs(z)) / (1j * kz)

    return f


def one(krho):
    return 1.0


@dataclass
class Case:
    name: str
    stack: tl.Stack
    f: object
    rhos: tuple  # k0 rho values
    large: bool = False  # large vertical separation (stress case)


def make_cases():
    cases = []
    cases.append(Case("one_H1", STACKS["H1"], one, FULL))
    cases.append(Case("one_slab10.2", slab(10.2, 3.175e-3), one, FULL))
    for eps in (1.0, 16 - 0.1j, 4 - 0.4j):
        for z_mm in (0.0, 1.0, 30.0, 100.0):
            st = tl.Stack([eps_layer(eps)], [])
            cases.append(Case(f"ab_{eps}_{z_mm}mm", st, ab055(st, eps, z_mm * 1e-3), FULL))

    def both(name, stack, z, zp, rhos=KERNEL_RHOS, large=False, g_rhos=None):
        cases.append(Case(name + "_g", stack, lambda k: kernels.g_a_vv_spectral(
            stack, OMEGA, k, z, zp), g_rhos or rhos, large))
        cases.append(Case(name + "_k", stack, lambda k: kernels.k_phi_spectral(
            stack, OMEGA, k, z, zp), rhos, large))

    hs = STACKS["HS"]
    both("hs_0", hs, 0.0, 0.0)
    both("hs_x", hs, -0.5e-3, 0.5e-3)
    for eps, d in ((2.2, 0.1e-3), (4.0, 1.5e-3), (9.8, 0.5e-3), (9.8 - 0.01j, 0.5e-3),
                   (10.2, 3.175e-3)):
        both(f"slab_{eps}_{d}", slab(eps, d), d, d,
             g_rhos=KERNEL_RHOS + (600.0,) if eps == 10.2 else None)
    three = tl.Stack([E102, LOSSY434, VAC], [0.635e-3, 1.635e-3], "pec", "halfspace",
                     z_bottom=0.0)
    both("three_top", three, 1.635e-3, 1.635e-3)
    both("three_mid", three, 0.3175e-3, 2.635e-3)
    both("large_sep", slab(4.0, 1.5e-3), 1.5e-3 + 0.5, 1.5e-3, large=True)
    return cases


CASES = {c.name: c for c in make_cases()}
CASE_PARAMS = [pytest.param(c, id=c.name) for c in CASES.values()]
# One representative set (run time): every case at k0 rho in 0, 1, 10 where the case has it.
REP = [(c.name, r) for c in CASES.values() for r in (0.0, 1.0, 10.0) if r in c.rhos]


@dataclass
class Run:
    result: sommerfeld.PathResult
    nodes: list  # k_rho of the final M panels, in node order
    n_calls: int


@functools.lru_cache(maxsize=None)
def run(name, k0rho, **kw):
    case = CASES[name]
    calls = []

    def rec(krho):
        calls.append(krho)
        return case.f(krho)

    res = sommerfeld.path_integral(rec, case.stack, OMEGA, k0rho / K0, **dict(kw))
    return Run(res, calls[-sommerfeld.N_GAUSS * res.panels:], len(calls))


def check_ah(name, r, k0rho, c_h=sommerfeld.C_H, a_default=True, stack=None):
    """Default a (step 2, D14) and h (step 3, D13) of a result, exact, as in sommerfeld.py."""
    k0, n_max = sommerfeld._scales(stack or CASES[name].stack, OMEGA)
    rho = k0rho / K0
    if a_default:
        assert r.a == k0 * (n_max + 1.0), (name, k0rho, r.a)
    assert r.h == (k0 if k0 * rho <= c_h else c_h / rho), (name, k0rho, c_h, r.h)


def gl_sum(f, a, h, rho, m_panels, npts):
    """Independent path sum of steps 4, 5, 7 with npts-point panels; returns (I, A)."""
    x, w = np.polynomial.legendre.leggauss(npts)
    total = 0.0j
    absolute = 0.0
    for m in range(m_panels):
        for xi, wi in zip(x, w):
            t = (math.pi / m_panels) * (m + (1 + xi) / 2)
            k = a * math.sin(t / 2) ** 2 + 1j * h * math.sin(t)
            dk = (a / 2) * math.sin(t) + 1j * h * math.cos(t)
            v = (math.pi / (2 * m_panels)) * wi * f(k) * jv(0, k * rho) * k * dk
            total += v
            absolute += abs(v)
    return total, absolute


# ------------------------------------------------------------------ closed form


A_CLOSED = 2 * K0  # WP-04a Sec. 6 closed-form row: a = 2 k0


@pytest.mark.parametrize("name", ["one_H1", "one_slab10.2"])
def test_AA_035a_closed_form(name):
    case = CASES[name]
    a_row = A_CLOSED if name == "one_H1" else K0 * (math.sqrt(10.2) + 1.0)
    worst = 0.0
    for k0rho in case.rhos:
        if name == "one_H1":  # the row fixes a = 2 k0
            r = run(name, k0rho, a=a_row).result
            assert r.a == a_row
            check_ah(name, r, k0rho, a_default=False)
        else:  # slab: default a = k0 (n_max + 1) = k0 (sqrt(10.2) + 1), independent of r.a
            r = run(name, k0rho).result
            check_ah(name, r, k0rho)
        rho = k0rho / K0
        exact = a_row**2 / 2 if rho == 0 else a_row * float(mpmath.besselj(1, a_row * rho)) / rho
        err = abs(r.integral - exact) / r.abs_integral
        worst = max(worst, err)
        assert err <= 1e-12, (name, k0rho, err)
        assert r.settings == {}
    print(f"closed form {name}: worst {worst:.2e} of A")


def test_AA_035a_settings_recorded():
    st = STACKS["H1"]
    r = sommerfeld.path_integral(one, st, OMEGA, 1.0 / K0, a=2 * K0, tau=1e-10, m_max=1024)
    assert r.settings == {"tau": 1e-10, "m_max": 1024}
    assert r.a == 2 * K0


# ----------------------------------------------------------------------- height


@pytest.mark.parametrize("case", CASE_PARAMS)
def test_AA_035a_height(case):
    worst = 0.0
    for k0rho in case.rhos:
        if k0rho < 1.0:
            continue
        ref = run(case.name, k0rho).result
        check_ah(case.name, ref, k0rho)
        for c_h in (0.5, 1.0, 4.0):
            r = run(case.name, k0rho, c_h=c_h).result
            check_ah(case.name, r, k0rho, c_h=c_h)
            err = abs(r.integral - ref.integral) / ref.abs_integral
            worst = max(worst, err)
            assert err <= 1e-12, (case.name, k0rho, c_h, err)
    print(f"height {case.name}: worst {worst:.2e}")


# ------------------------------------------------------------------ break point

# Cases with n_max > 1, selected by stack name (a_2 = 2 k0 n_max); H1 has n_max = 1 (a_2 = 3 k0).
NMAX_GT1 = {"ab_(4-0.4j)_1.0mm", "slab_4.0_0.0015_k"}
BREAK_CASES = [("one_H1", (0.0, 1.0, 10.0, 100.0)),
               ("ab_(4-0.4j)_1.0mm", (0.0, 1.0, 10.0, 100.0)),
               ("slab_4.0_0.0015_k", (0.0, 1.0, 10.0, 100.0))]


def real_axis_reference(f, rho, a1, a2):
    """32-point panels on [a1, a2], j0 of the real argument, doubled until two agree."""
    x, w = np.polynomial.legendre.leggauss(32)

    def total(n):
        s = 0.0j
        absolute = 0.0
        for m in range(n):
            lo = a1 + (a2 - a1) * m / n
            hi = a1 + (a2 - a1) * (m + 1) / n
            for xi, wi in zip(x, w):
                k = 0.5 * (hi - lo) * xi + 0.5 * (hi + lo)
                v = 0.5 * (hi - lo) * wi * f(k) * j0(k * rho) * k
                s += v
                absolute += abs(v)
        return s, absolute

    n = 4
    prev, _ = total(n)
    for _ in range(REF_MAX_DOUBLINGS):
        n *= 2
        cur, size = total(n)
        if abs(cur - prev) <= REF_AGREE * size:
            return cur
        prev = cur
    pytest.fail("real-axis reference did not converge")


@pytest.mark.parametrize("name,rhos", BREAK_CASES)
def test_AA_035a_break_point(name, rhos):
    """Reference reading: "size" in "agree to 1e-15 of their size" is the absolute-value
    integral A_seg of the segment (D84)."""
    case = CASES[name]
    k0, n_max = sommerfeld._scales(case.stack, OMEGA)
    a1 = k0 * (n_max + 1)
    assert (n_max > 1.0) == (name in NMAX_GT1), (name, n_max)
    a2 = 2 * k0 * n_max if name in NMAX_GT1 else 3 * k0
    for k0rho in rhos:
        rho = k0rho / K0
        r1 = sommerfeld.path_integral(case.f, case.stack, OMEGA, rho, a=a1)
        r2 = sommerfeld.path_integral(case.f, case.stack, OMEGA, rho, a=a2)
        ref = real_axis_reference(case.f, rho, a1, a2)
        err = abs(r2.integral - r1.integral - ref) / r2.abs_integral
        assert err <= 1e-12, (name, k0rho, err)
        print(f"break {name} k0rho={k0rho}: {err:.2e} of A")


# ------------------------------------------------------------------------ order


@pytest.mark.parametrize("name,k0rho", REP)
def test_AA_035a_order(name, k0rho):
    case = CASES[name]
    r = run(name, k0rho).result
    check_ah(name, r, k0rho)
    i32, _ = gl_sum(case.f, r.a, r.h, k0rho / K0, r.panels, 32)
    err = abs(r.integral - i32) / r.abs_integral
    assert err <= 1e-12, err
    print(f"order {name} {k0rho}: {err:.2e}")


# ----------------------------------------------------------------------- mpmath


def mp_gl(n):
    """Gauss-Legendre nodes and weights, Newton-refined in the current mpmath precision."""
    x0, _ = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for x in x0:
        x = mpmath.mpf(float(x))
        for _ in range(6):
            p = mpmath.legendre(n, x)
            dp = n * (x * p - mpmath.legendre(n - 1, x)) / (x * x - 1)
            x = x - p / dp
        dp = n * (x * mpmath.legendre(n, x) - mpmath.legendre(n - 1, x)) / (x * x - 1)
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws


def mp_path(eps, z, rho, a, h, m_panels, xs, ws):
    k0 = mpmath.mpf(K0)
    kt2 = k0**2 * mpmath.mpmathify(eps)
    total = mpmath.mpc(0)
    absolute = mpmath.mpf(0)
    for m in range(m_panels):
        for x, w in zip(xs, ws):
            t = (mpmath.pi / m_panels) * (m + (1 + x) / 2)
            k = mpmath.mpf(a) * mpmath.sin(t / 2) ** 2 + 1j * mpmath.mpf(h) * mpmath.sin(t)
            dk = mpmath.mpf(a) / 2 * mpmath.sin(t) + 1j * mpmath.mpf(h) * mpmath.cos(t)
            kz = mpmath.sqrt(kt2 - k * k)
            if kz.imag > 0:
                kz = -kz
            f = mpmath.exp(-1j * kz * abs(z)) / (1j * kz)
            v = mpmath.pi / (2 * m_panels) * w * f * mpmath.besselj(0, k * rho) * k * dk
            total += v
            absolute += abs(v)
    return total, absolute


@pytest.mark.parametrize("eps,z,k0rho", [(1.0, 1e-3, 1.0), (4 - 0.4j, 0.0, 10.0)])
def test_AA_035a_mpmath(eps, z, k0rho):
    st = tl.Stack([eps_layer(eps)], [])
    f = ab055(st, eps, z)
    rho = k0rho / K0
    r = sommerfeld.path_integral(f, st, OMEGA, rho)
    k0, n_max = sommerfeld._scales(st, OMEGA)
    assert r.a == k0 * (n_max + 1.0)
    assert r.h == (k0 if k0 * rho <= sommerfeld.C_H else sommerfeld.C_H / rho)
    with mpmath.workdps(30):
        xs, ws = mp_gl(32)
        i1, a1 = mp_path(eps, z, rho, r.a, r.h, r.panels, xs, ws)
        i2, _ = mp_path(eps, z, rho, r.a, r.h, 2 * r.panels, xs, ws)
        assert abs(i1 - i2) <= mpmath.mpf("1e-20") * a1
        err = float(abs(mpmath.mpmathify(r.integral) - i2) / r.abs_integral)
    assert err <= 1e-12, err
    print(f"mpmath eps={eps} z={z} k0rho={k0rho}: {err:.2e} of A")


# --------------------------------------------------------------- error estimate


@pytest.mark.parametrize("case", CASE_PARAMS + [pytest.param(None, id="stagnation")])
def test_AA_035a_error_estimate(case):
    if case is None:  # the stagnation case of test_AA_035a_stagnation: <= 10 E (flag set)
        st, f = stagnation_setup(2.15)
        k0rho = STAG_K0RHO
        r = stagnation_run(2.15)
        assert r.stagnated
        check_ah("stagnation", r, k0rho, stack=st)
        ref, _ = gl_sum(f, r.a, r.h, k0rho / K0, 4 * r.panels, 32)
        err = abs(r.integral - ref)
        print(f"error estimate stagnation: {err / r.error:.2f} E")
        assert err <= 10 * r.error, (err, r.error)
        return
    worst_ordinary = 0.0
    worst_other = 0.0
    for k0rho in case.rhos:
        r = run(case.name, k0rho).result
        check_ah(case.name, r, k0rho)
        ref, _ = gl_sum(case.f, r.a, r.h, k0rho / K0, 4 * r.panels, 32)
        err = abs(r.integral - ref)
        ordinary = (not r.stagnated) and r.error <= 1e-13 * r.abs_integral and not case.large
        if ordinary:
            worst_ordinary = max(worst_ordinary, err / r.error)
            assert err <= r.error, (case.name, k0rho, err, r.error)
        else:
            worst_other = max(worst_other, err / r.error)
            assert err <= 10 * r.error, (case.name, k0rho, err, r.error)
    print(f"error estimate {case.name}: ordinary {worst_ordinary:.2f} E, "
          f"other {worst_other:.2f} E")


# ------------------------------------------------------------------ stagnation


STAG_K0RHO = 13.3  # k0 rho of the stagnation case (WP-04a Sec. 6)


def stagnation_setup(dz):
    d = 0.12e-3
    st = slab(24.9, d)
    f = lambda k: kernels.k_phi_spectral(st, OMEGA, k, d + dz, d)  # noqa: E731
    return st, f


@functools.lru_cache(maxsize=None)
def stagnation_run(dz):
    st, f = stagnation_setup(dz)
    return sommerfeld.path_integral(f, st, OMEGA, STAG_K0RHO / K0)


def test_AA_035a_stagnation():
    r = stagnation_run(2.15)
    print(f"stagnation: M = {r.panels}, E = {r.error / r.abs_integral:.2e} A")
    assert r.stagnated
    assert r.panels <= 1024
    r0 = stagnation_run(0.0)
    assert not r0.stagnated
    for case in CASES.values():  # every k0 rho of every ordinary case
        if not case.large:
            for k0rho in case.rhos:
                assert not run(case.name, k0rho).result.stagnated, (case.name, k0rho)


def test_AA_035a_stagnation_error():
    r = stagnation_run(2.15)
    assert r.error <= 3e-10 * r.abs_integral  # D83


# ---------------------------------------------------------------- scope guard


def test_AA_035a_scope_guard():
    bad = [
        tl.Stack([VAC, tl.Layer(-2.0, -2.0, 1.0, 1.0)], [0.0]),
        tl.Stack([tl.Layer(-1 - 0.1j, -1 - 0.1j, -1 - 0.1j, -1 - 0.1j)], []),
        # synthetic (Q111): passes the single-parameter checks, fails the product checks
        tl.Stack([tl.Layer(1.0, 1 - 2j, 1 - 2j, 1.0)], []),
    ]
    for st in bad:
        calls = []

        def f(k, calls=calls):
            calls.append(k)
            return 1.0

        with pytest.raises(ValueError):
            sommerfeld.path_integral(f, st, OMEGA, 1.0 / K0)
        assert not calls


# ------------------------------------------------------------------- node floor


@pytest.mark.parametrize("name,k0rho", REP)
def test_AA_035a_node_floor(name, k0rho):
    assert min(abs(k) for k in run(name, k0rho).nodes) >= kernels.KRHO_MIN


def test_AA_035a_node_floor_raises():
    calls = []

    def f(k):
        calls.append(k)
        return 1.0

    with pytest.raises(ValueError):
        sommerfeld.path_integral(f, STACKS["H1"], OMEGA, 1.0, a=1e-148, c_h=1e-149)
    assert len(calls) == 0


# ----------------------------------------------------------------------- branch


def halfspace_constants(stack):
    out = []
    for n in range(1, stack.n_layers + 1):
        if stack.thickness(n) is None:
            lay = stack.layers[n - 1]
            kt2 = K0**2 * lay.mu_t * lay.eps_t
            out += [(kt2, lay.eps_t / lay.eps_z), (kt2, lay.mu_t / lay.mu_z)]
    return out


@pytest.mark.parametrize("name,k0rho", REP)
def test_AA_035a_branch(name, k0rho):
    nodes = run(name, k0rho).nodes
    for kt2, nu in halfspace_constants(CASES[name].stack):
        for k in nodes:
            assert (kt2 - nu * k**2).imag <= 0


def test_AA_035a_branch_raises():
    # synthetic (Q111): nu^e = (1 + j)/2, passive, but Im w > 0 on part of the path
    st = tl.Stack([tl.Layer(1.0, 1 - 1j, 1.0, 1.0), VAC], [0.0])
    calls = []

    def f(k):
        calls.append(k)
        return 1.0

    with pytest.raises(ValueError):
        sommerfeld.path_integral(f, st, OMEGA, 0.0)
    assert len(calls) == 0


# --------------------------------------------------------------------- geometry


@pytest.mark.parametrize("name,k0rho", REP)
def test_AA_035a_geometry(name, k0rho):
    r = run(name, k0rho).result
    check_ah(name, r, k0rho)
    for k in run(name, k0rho).nodes:
        assert k.real > 0 and k.imag > 0
        on = ((k.real - r.a / 2) / (r.a / 2)) ** 2 + (k.imag / r.h) ** 2
        assert abs(on - 1) <= 1e-14
        assert k.imag <= r.h


@pytest.mark.parametrize("name,k0rho", REP)
def test_AA_035a_kz_continuity(name, k0rho):
    nodes = run(name, k0rho).nodes
    for lay in CASES[name].stack.layers:
        kt2 = K0**2 * lay.mu_t * lay.eps_t
        for nu in (lay.eps_t / lay.eps_z, lay.mu_t / lay.mu_z):
            ks = [tl.kz(kt2, nu, k) for k in nodes]
            lip = 2 * abs(nu) * max(abs(k) for k in nodes) / min(abs(q) for q in ks)
            for ka, kb, qa, qb in zip(nodes, nodes[1:], ks, ks[1:]):
                assert abs(qb - qa) <= lip * abs(kb - ka), (name, k0rho, ka, kb)


# ----------------------------------------------------------------------- bessel


def test_AA_035a_bessel():
    worst = 0.0
    with mpmath.workdps(30):
        for x in (0.1, 1, 10, 100, 1000, 5000):
            for y in (-4, -1, 0, 1, 4):
                z = complex(x, y)
                ref = complex(mpmath.besselj(0, mpmath.mpc(x, y)))
                env = math.exp(abs(y)) / math.sqrt(2 * math.pi * max(abs(z), 1.0))
                err = abs(jv(0, z) - ref) / env
                worst = max(worst, err)
                assert err <= 1e-13, (z, err)
    print(f"bessel worst {worst:.2e} of the envelope")


# -------------------------------------------------------------- non-convergence


def test_AA_035a_non_convergence():
    st = STACKS["H1"]
    calls = []

    def f(k):
        calls.append(k)
        return 1.0

    with pytest.raises(ValueError):
        sommerfeld.path_integral(f, st, OMEGA, 100.0 / K0, a=2 * K0, m_max=8)
    assert len(calls) == 0
    with pytest.raises(ValueError):
        sommerfeld.path_integral(f, st, OMEGA, 10.0 / K0, a=2 * K0, m_max=8)
    assert len(calls) == 7 * sommerfeld.N_GAUSS


@pytest.mark.parametrize("m_max", [0, 2.5, float("nan"), float("inf"), True, np.float64(8.0)])
def test_AA_035a_m_max_check(m_max):
    calls = []

    def f(k):
        calls.append(k)
        return 1.0

    with pytest.raises(ValueError):
        sommerfeld.path_integral(f, STACKS["H1"], OMEGA, 1.0 / K0, m_max=m_max)
    assert not calls


def test_AA_035a_m_max_numpy_int():
    r = sommerfeld.path_integral(one, STACKS["H1"], OMEGA, 1.0 / K0, a=2 * K0, m_max=np.int64(8))
    assert r.settings == {"m_max": np.int64(8)}


def test_AA_035a_input_check():
    st = STACKS["H1"]
    for rho, omega in ((-1.0, OMEGA), (float("nan"), OMEGA), (1e-3, 0.0), (1e-3, -OMEGA)):
        with pytest.raises(ValueError):
            sommerfeld.path_integral(one, st, omega, rho)


def test_AA_035a_lossy_condition():
    r = run("ab_(4-0.4j)_30.0mm", 600.0).result
    assert r.abs_integral / abs(r.integral) >= 1e9


# ----------------------------------------------------------- argument types, nan (WP-04c)


@pytest.mark.parametrize("kw", [
    {"rho": np.complex128(1.0 / K0 + 0.5j / K0)},  # was: imaginary part dropped, ComplexWarning
    {"rho": True},
    {"c_h": "2.0"},
])
def test_AA_035a_argument_types(kw):
    """Q148 (iv), WP-04c Sec. 6: a NumPy complex rho, a bool rho and a string c_h raise
    ValueError before f is called, without a ComplexWarning (warnings are errors here). A
    `Decimal` rho gives the result of the `float` rho, exactly (the check returns a float)."""
    calls = []

    def f(k):
        calls.append(k)
        return 1.0

    args = {"rho": 1.0 / K0, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            sommerfeld.path_integral(f, STACKS["H1"], OMEGA, **args)
    assert not calls
    rho = 1.0 / K0
    r_f = sommerfeld.path_integral(one, STACKS["H1"], OMEGA, rho)
    r_d = sommerfeld.path_integral(one, STACKS["H1"], OMEGA, Decimal(rho))
    assert r_d == r_f


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_AA_035a_nan(bad):
    """f returning nan (or inf) at one path node: ValueError whose message names f, raised on
    the first M (Q148 (iv)), not "not converged" after m_max."""
    calls = []

    def f(k):
        calls.append(k)
        return bad if len(calls) == 5 else 1.0

    with pytest.raises(ValueError) as info:
        sommerfeld.path_integral(f, STACKS["H1"], OMEGA, 1.0 / K0)
    assert "f returned nan or inf" in str(info.value)
    assert len(calls) == sommerfeld.M0_MIN * sommerfeld.N_GAUSS  # M_0 = 4 at k0 rho = 1


# ---------------------------------------------------------------- Gauss rule once (WP-08c-1)


def counting_leggauss(monkeypatch):
    """Wrap `numpy.polynomial.legendre.leggauss` (monkeypatch), counting; the original is
    called. Returns (orders of the calls, the original)."""
    orders = []
    original = np.polynomial.legendre.leggauss

    @functools.wraps(original)
    def counted(n):
        orders.append(n)
        return original(n)

    monkeypatch.setattr(np.polynomial.legendre, "leggauss", counted)
    return orders, original


def test_AA_035a_gauss_once(monkeypatch):
    """WP-08c-1 item 4.1 (test e): the path computes the Gauss-Legendre rule once per order
    (`sommerfeld._gauss_legendre`), not per call: two calls (M = 8 and 128) make one
    `leggauss(16)` call (2 at the base commit); with N_GAUSS = 8 one more call, of order 8,
    and the cached rule equals `leggauss(8)` as two tuples of float (the cache is keyed by
    the order)."""
    sommerfeld._gauss_legendre.cache_clear()
    orders, original = counting_leggauss(monkeypatch)
    for k0rho in (1.0, 100.0):
        sommerfeld.path_integral(one, CASES["one_H1"].stack, OMEGA, k0rho / K0)
    assert orders == [sommerfeld.N_GAUSS] == [16]
    monkeypatch.setattr(sommerfeld, "N_GAUSS", 8)
    sommerfeld.path_integral(one, CASES["one_H1"].stack, OMEGA, 1.0 / K0)
    assert orders == [16, 8]
    x, w = original(8)
    want = (tuple(float(v) for v in x), tuple(float(v) for v in w))
    got = sommerfeld._gauss_legendre(8)
    assert got == want
    assert all(type(v) is float for part in got for v in part)
    assert orders == [16, 8]
