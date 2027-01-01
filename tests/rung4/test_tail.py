"""Rung 4, WP-04b: real-axis tail by partition-extrapolation (AC-062, AC-066, AC-067, AC-077,
AC-078).

Oracles and tolerances: spec/algorithms/tail-extrapolation.md Sec. 8, the register entries and
WP-04b Sec. 6. Tolerances are relative to the scale T returned by the call under test unless
stated. Frequency 10 GHz. Tail calls are cached, so tests that need the same call share it.
Reference helpers: tests/rung4/tail_refs.py; helpers of the path tests are imported from
tests/rung4/test_path.py (not copied).
"""

import functools
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass

import mpmath
import numpy as np
import pytest
from scipy.special import j0, jn_zeros, jv

import tail_refs
from pymom import kernels, sommerfeld, tl
from rung2_samples import STACKS
from test_path import (K0, OMEGA, ab055, counting_leggauss, eps_layer, real_axis_reference,
                       slab)

VAC = tl.Layer(1.0, 1.0, 1.0, 1.0)
E102 = tl.Layer(10.2, 10.2, 1.0, 1.0)
LOSSY434 = tl.Layer(4.34 * (1 - 0.02j), 4.34 * (1 - 0.02j), 1.0, 1.0)

K0RHOS = (1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 600.0)  # spec Sec. 8 coverage
AB_EPS = {"e1": 1.0, "e4l": 4 - 0.4j, "e16l": 16 - 0.1j}
AB_Z = {"z0": 0.0, "z1": 1e-3, "z30": 30e-3}


def c_two(la, lb):
    """C of `spectral-kernels.md` Sec. 6.2, rows "adjacent layers" / "z = z' on the
    interface", in pymom's normalisation: (C_G, C_K) = (mu_a mu_b/(mu_a + mu_b),
    1/(eps_a + eps_b)) (as `c_two` of tests/rung3/test_kernels.py)."""
    return la.mu_t * lb.mu_t / (la.mu_t + lb.mu_t), 1 / (la.eps_t + lb.eps_t)


@dataclass
class Case:
    name: str
    stack: tl.Stack
    f: object
    zeta: float
    c: complex = None  # C of the leading term C/k_rho (zeta = 0 rung 3 cases only)
    eps: complex = None  # AB-055 cases
    z: float = None  # AB-055 cases


def make_cases():
    cases = []
    for et, eps in AB_EPS.items():
        for zt, z in AB_Z.items():
            st = tl.Stack([eps_layer(eps)], [])
            cases.append(Case(f"ab_{et}_{zt}", st, ab055(st, eps, z), abs(z), eps=eps, z=z))

    def both(name, stack, z, zp, cs=None):
        cases.append(Case(name + "_g", stack, lambda k: kernels.g_a_vv_spectral(
            stack, OMEGA, k, z, zp), abs(z - zp), None if cs is None else cs[0]))
        cases.append(Case(name + "_k", stack, lambda k: kernels.k_phi_spectral(
            stack, OMEGA, k, z, zp), abs(z - zp), None if cs is None else cs[1]))

    hs = STACKS["HS"]
    both("hs_0", hs, 0.0, 0.0, c_two(*hs.layers))
    both("hs_x", hs, -0.5e-3, 0.5e-3)
    for tag, eps, d in (("s1", 9.8, 0.01e-3), ("s2", 4.0, 4.8e-3), ("s3", 4.0, 30e-3)):
        st = slab(eps, d)
        both(f"{tag}_0", st, d, d, c_two(st.layers[0], VAC))
        both(f"{tag}_x", st, d / 2, d + 1e-3)
    three = tl.Stack([E102, LOSSY434, VAC], [0.635e-3, 1.635e-3], "pec", "halfspace",
                     z_bottom=0.0)
    both("three_0", three, 1.635e-3, 1.635e-3, c_two(LOSSY434, VAC))
    both("three_x", three, 0.3175e-3, 2.635e-3)
    both("three_same", three, 0.2e-3, 0.5e-3)
    return cases


CASES = {c.name: c for c in make_cases()}
CASE_PARAMS = [pytest.param(n, id=n) for n in CASES]


def scales(case):
    """(k_s, a) as the driver forms them (sommerfeld-driver.md step 2)."""
    k0, n_max = sommerfeld._scales(case.stack, OMEGA)
    return k0 * n_max, k0 * (n_max + 1.0)


@functools.lru_cache(maxsize=None)
def run(name, k0rho, **kw):
    case = CASES[name]
    k_s, a = scales(case)
    return sommerfeld.tail(case.f, k0rho / K0, a, k_s, case.zeta, **dict(kw))


def expected_mode(case, k0rho):
    return "direct" if case.zeta * math.pi > sommerfeld.C_CUT * (k0rho / K0) else "pe"


def intervals(case, k0rho, r):
    """The intervals of step 3 used by one tail call (bridge and partial integrals, or the
    direct interval)."""
    k_s, a = scales(case)
    if r.mode == "direct":
        return [(a, a + sommerfeld.C_CUT / case.zeta)]
    bp = r.break_points
    return [(a, bp[0])] + list(zip(bp[:-1], bp[1:]))


# ------------------------------------------------------------- reference subset (D85)

# Decision: D85. AB-055 at these k0 rho for all media and |z|; 100 and 600 for eps 1, z = 0.
REF_AB_RHOS = (1e-6, 1e-3, 0.1, 1.0, 10.0)
REF_AB_LARGE = (100.0, 600.0)
REF_HALF_PERIODS = 200  # D85: rung 3, zeta > 0, where (90/zeta)/q <= 200
REF_ZETA0_MAX = 10.0  # D85: rung 3, zeta = 0, k0 rho <= 10


def reference_subset():
    out = []
    for name, case in CASES.items():
        for k0rho in K0RHOS:
            rho = k0rho / K0
            if case.eps is not None:
                if k0rho in REF_AB_RHOS or (name == "ab_e1_z0" and k0rho in REF_AB_LARGE):
                    out.append((name, k0rho))
            elif case.zeta > 0:
                if (tail_refs.QUAD_END / case.zeta) / (math.pi / rho) <= REF_HALF_PERIODS:
                    out.append((name, k0rho))
            elif k0rho <= REF_ZETA0_MAX:
                out.append((name, k0rho))
    return out


REF_SUBSET = reference_subset()


# Decision: D85 (amended 2026-11-25, Q133). zeta = 0 rung 3 references take 40-60 s each
# (mpmath.quadosc on a double-precision kernel, D86). One case runs in every make check; the
# other 69 only with PYMOM_SLOW_TAIL_REFS=1, run before merging any change to the tail or the
# rung 3 kernels (about 1 h).
ZETA0_ALWAYS = {("s2_0_k", 1.0)}
SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"


def skip_slow(name, k0rho):
    case = CASES[name]
    if (case.eps is None and case.zeta == 0 and (name, k0rho) not in ZETA0_ALWAYS
            and not SLOW_REFS):
        pytest.skip("zeta = 0 rung 3 reference, slow (40-60 s): runs only with "
                    "PYMOM_SLOW_TAIL_REFS=1 (Decision: D85, amended)")


@functools.lru_cache(maxsize=None)
def _reference(name, k0rho):
    """Independent reference of the tail (spec Sec. 8 "References (RF3)"; D86), computed once
    per call and shared by the reference and error-estimate tests (cache, Q135).

    Returns (S_ref, agree, A): for zeta > 0 the agreement |I_1 - I_2| / A of the two mpmath
    quadratures and A; else (S_ref, None, None) (the AB-055 path gate is checked here)."""
    case = CASES[name]
    k_s, a = scales(case)
    rho = k0rho / K0
    if case.eps is not None:
        ref, agree, a_path = tail_refs.ab_reference(case.eps, case.z, k0rho)
        assert a_path == a
        assert agree <= tail_refs.PATH_AGREE, (name, k0rho, agree)
        return ref, None, None
    if case.zeta > 0:
        return tail_refs.quad_reference(case.f, rho, a, case.zeta)
    return tail_refs.zeta0_reference(case.f, case.c, rho, a), None, None


def reference(name, k0rho, r):
    """S_ref for the tail call r; for zeta > 0 the two D86 gates are checked first.

    Decision: D86 (amended 2026-11-25, Q132): agreement <= QUAD_AGREE A and <= QUAD_AGREE_T T,
    T the scale of r; a reference that misses either gate fails the test."""
    ref, agree, absval = _reference(name, k0rho)
    if agree is not None:
        ok = (agree <= tail_refs.QUAD_AGREE
              and agree * absval <= tail_refs.QUAD_AGREE_T * r.scale)
        assert ok, (f"D86 gate not met by the zeta > 0 reference {name}, k0 rho = {k0rho}: "
                    f"agreement {agree * absval:.3e} = {agree:.2e} A (gate "
                    f"{tail_refs.QUAD_AGREE:.0e} A) = {agree * absval / r.scale:.2e} T (gate "
                    f"{tail_refs.QUAD_AGREE_T:.0e} T); A = {absval:.6e}, T = {r.scale:.6e}")
    return ref


# ======================================================================== AC-062


SIGMA1 = 0.604898643421630  # AC-063, printed
SIGMA2 = math.log(5.0)  # AC-064
SIGMA3 = math.pi**2 / 6  # AC-065


def extrapolate(terms, mu, variant):
    """`mosig_michalski` alone on the partial sums S_0 ... S_{n-1} of the terms u_i, with
    numerical Omega_k = omega_k/omega_{k-1}, x_n = 1 + n; t-variant omega_n = u_n, u-variant
    omega_n = x_n u_n. "n terms" read as n partial sums (WP-04b Sec. 6, proposed)."""
    xs = [1.0 + n for n in range(len(terms))]
    om = [u if variant == "t" else x * u for u, x in zip(terms, xs)]
    r = []
    s = 0.0
    val = None
    for k, u in enumerate(terms):
        s += u
        big_omega = 0.0 if k == 0 else om[k] / om[k - 1]
        val = sommerfeld.mosig_michalski(mu, k, s, big_omega, xs, r)
    return val


def test_AC_062_sigma1():
    terms = [(-1) ** i / math.sqrt(i + 1) for i in range(15)]
    err = abs(extrapolate(terms, 2, "t") - SIGMA1) / SIGMA1
    print(f"sigma1: {err:.2e}")
    assert err <= 1e-13


def test_AC_062_sigma2():
    terms = [0.8 ** (i + 1) / (i + 1) for i in range(20)]
    err = abs(extrapolate(terms, 2, "t") - SIGMA2) / SIGMA2
    print(f"sigma2: {err:.2e}")
    assert err <= 1e-9


def test_AC_062_sigma3():
    terms = [1 / (i + 1) ** 2 for i in range(12)]
    err = abs(extrapolate(terms, 1, "u") - SIGMA3) / SIGMA3
    print(f"sigma3: {err:.2e}")
    assert err <= 1e-9


@pytest.mark.parametrize("s0,s1,om1", [(1.0, 0.5, -0.7), (0.3 - 2j, 1.7 + 0.1j, -0.123456789),
                                       (-4.5e-7, 2.25e-6, -0.999)])
def test_AC_062_first_step(s0, s1, om1):
    r = []
    xs = [1.0, 2.5]
    assert sommerfeld.mosig_michalski(2, 0, s0, 0.0, xs, r) == s0
    val = sommerfeld.mosig_michalski(2, 1, s1, om1, xs, r)
    assert val == (s1 - om1 * s0) / (1 - om1)  # MM2016 (56), bit for bit


SECOND_STEP_REL = 1e-14  # WP-04b-fix Sec. 4 item 10 (Q140): operation order only, as item 5


@pytest.mark.parametrize("s0,s1,s2,om1,om2,x0,x1,x2", [
    (1.0, 0.5, 0.8, -0.7, -0.6, 1.0, 2.5, 4.0),
    (0.3 - 2j, 1.7 + 0.1j, -0.4 + 0.9j, -0.123456789, -0.987654321, 3.75, 4.5, 6.125),
    (2.25e-6, -4.5e-7, 1.1e-6, -0.95, -0.9, 0.7, 7.0, 13.3),
])
def test_AC_062_second_step(s0, s1, s2, om1, om2, x0, x1, x2):
    """Algorithm 5 after k = 2 (step 6 pseudocode of tail-extrapolation.md; AC-062, D18),
    written out term by term here, not by the module's recursion (Q140).

    Decision: D18

    k = 0: R(0) = S_0. k = 1, j = 1: eta = Omega_1 / (1 + mu 0 (X(1) - X(0)) / X(0)),
    R(0) = (R(1) - eta R(0)) / (1 - eta) with R(1) = S_1. k = 2: R(2) = S_2;
    j = 1: eta = Omega_2 / (1 + mu 0 (X(2) - X(1)) / X(1)), R(1) = (S_2 - eta R(1)) / (1 - eta);
    j = 2: eta = Omega_2 / (1 + mu 1 (X(1) - X(0)) / X(0)), R(0) = (R(1) - eta R(0)) / (1 - eta).
    One Omega_k per counterdiagonal (D18), each eta with its own X(k - j). mu = 2. Compared with
    the `mosig_michalski` sequence k = 0, 1, 2 to a relative 1e-14."""
    mu = 2
    xs = [x0, x1, x2]
    # k = 0
    r0_k0 = s0
    # k = 1, j = 1 (X(k - j) = X(0))
    eta_11 = om1 / (1 + mu * 0 * (x1 - x0) / x0)
    r0_k1 = (s1 - eta_11 * r0_k0) / (1 - eta_11)
    r1_k1 = s1
    # k = 2, j = 1 (X(k - j) = X(1)), then j = 2 (X(k - j) = X(0))
    eta_21 = om2 / (1 + mu * 0 * (x2 - x1) / x1)
    r1_k2 = (s2 - eta_21 * r1_k1) / (1 - eta_21)
    eta_22 = om2 / (1 + mu * 1 * (x1 - x0) / x0)
    r0_k2 = (r1_k2 - eta_22 * r0_k1) / (1 - eta_22)

    r = []
    v0 = sommerfeld.mosig_michalski(mu, 0, s0, 0.0, xs, r)
    v1 = sommerfeld.mosig_michalski(mu, 1, s1, om1, xs, r)
    v2 = sommerfeld.mosig_michalski(mu, 2, s2, om2, xs, r)
    devs = [abs(v - e) / abs(e) for v, e in ((v0, r0_k0), (v1, r0_k1), (v2, r0_k2))]
    devs.append(abs(r[1] - r1_k2) / abs(r1_k2))
    print(f"second step: deviations {', '.join(f'{d:.1e}' for d in devs)}")
    assert all(d <= SECOND_STEP_REL for d in devs), devs


# ======================================================================== AC-077


@pytest.mark.parametrize("zq", [0.0, 1.0, 10.0, 50.0, 100.0])
def test_AC_077_mpmath(zq):
    q = math.pi  # rho = 1 m
    zeta = zq / math.pi
    with mpmath.workdps(30):
        j01 = float(mpmath.besseljzero(0, 1))
        xs = [j01 + (n + 1) * math.pi for n in range(41)]  # proposed break points

        def omega(n):
            return ((-1) ** (n + 1) * mpmath.exp(-n * mpmath.mpf(q) * mpmath.mpf(zeta))
                    / mpmath.sqrt(mpmath.mpf(xs[n])))

        worst = 0.0
        for k in range(1, 41):
            ref = omega(k) / omega(k - 1)
            val = sommerfeld.omega_ratio(k, xs[k - 1], xs[k], q, zeta, 0.5)
            err = float(abs(val - ref) / abs(ref))
            worst = max(worst, err)
            assert err <= 1e-13, (zq, k, err)
    print(f"omega ratio zq={zq}: {worst:.2e}")


def test_AC_077_omega_zero():
    assert sommerfeld.omega_ratio(0, 1.0, 2.0, math.pi, 0.1, 0.5) == 0.0
    assert sommerfeld.omega_ratio(0, None, 2.0, math.pi, 0.0, 0.5) == 0.0


# ======================================================================== AC-067


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_AC_067_halved_panels(name):
    """Every u_k and B (pe) or S (direct) against 32-point panels, each panel of step 3 with
    c_z = 2 halved; summed difference <= 1e-10 T (AC-067 (i))."""
    case = CASES[name]
    k_s, a = scales(case)
    worst = 0.0
    for k0rho in K0RHOS:
        rho = k0rho / K0
        r = run(name, k0rho)
        assert r.mode == expected_mode(case, k0rho)
        if r.mode == "direct":
            ref = tail_refs.halved_panel_integral(case.f, rho, a, a + sommerfeld.C_CUT
                                                  / case.zeta, k_s, case.zeta)
            diff = abs(r.integral - ref)
        else:
            parts = [r.bridge] + [s - p for s, p in zip(r.partial_sums,
                                                        (r.bridge,) + r.partial_sums[:-1])]
            diff = 0.0
            for (lo, hi), part in zip(intervals(case, k0rho, r), parts):
                diff += abs(part - tail_refs.halved_panel_integral(case.f, rho, lo, hi, k_s,
                                                                   case.zeta))
        worst = max(worst, diff / r.scale)
        assert diff <= 1e-10 * r.scale, (name, k0rho, diff / r.scale)
    print(f"halved panels {name}: worst {worst:.2e} T")


def _mp_ab_kernel(eps, z):
    kt2 = mpmath.mpf(K0) ** 2 * mpmath.mpmathify(eps)

    def f(x):
        kz = mpmath.sqrt(kt2 - x * x)
        if kz.imag > 0:
            kz = -kz
        return mpmath.exp(-1j * kz * abs(z)) / (1j * kz)

    return f


S2 = slab(4.0, 4.8e-3)


@pytest.mark.parametrize("which", ["ab_e1_z1_1", "ab_e4l_z0_10", "s2_0_k_1"])
def test_AC_067_mpmath(which):
    """Bridge and the first three partial integrals against mpmath.quad at 30 digits with
    mpmath.besselj; 1e-13 of the absolute-value integral of the interval (AC-067 (ii))."""
    name, k0rho = {"ab_e1_z1_1": ("ab_e1_z1", 1.0), "ab_e4l_z0_10": ("ab_e4l_z0", 10.0),
                   "s2_0_k_1": ("s2_0_k", 1.0)}[which]
    case = CASES[name]
    k_s, a = scales(case)
    rho = k0rho / K0
    r = run(name, k0rho)
    assert r.mode == "pe" and r.last_index >= 2
    if case.eps is not None:
        fm = _mp_ab_kernel(case.eps, case.z)
    else:
        def fm(x):  # K~^Phi in double precision at mpmath's nodes (Sec. 9 item 4)
            return mpmath.mpmathify(complex(case.f(float(x))))
    worst = 0.0
    with mpmath.workdps(30):
        for lo, hi in intervals(case, k0rho, r)[:4]:
            p = sommerfeld.partial_integral(case.f, rho, lo, hi, k_s, case.zeta)
            pts = mpmath.linspace(mpmath.mpf(lo), mpmath.mpf(hi), 9)
            ref = mpmath.quad(lambda x: fm(x) * mpmath.besselj(0, x * rho) * x, pts)
            err = float(abs(mpmath.mpmathify(p.integral) - ref)) / p.abs_integral
            worst = max(worst, err)
            assert err <= 1e-13, (which, lo, hi, err)
    print(f"mpmath partial integrals {which}: worst {worst:.2e} of A_interval")


F11_CASES = [("ab_e4l_z30", 1e-3), ("ab_e4l_z30", 1e-2), ("ab_e4l_z30", 0.1),
             ("ab_e1_z0", 1e-3)]


def _ab_ref(name, k0rho):
    case = CASES[name]
    ref, agree, a_path = tail_refs.ab_reference(case.eps, case.z, k0rho)
    assert agree <= tail_refs.PATH_AGREE
    assert a_path == scales(case)[1]
    return ref


@pytest.mark.parametrize("name,k0rho", F11_CASES)
def test_AC_067_f11_regression(name, k0rho, monkeypatch):
    case = CASES[name]
    k_s, a = scales(case)
    ref = _ab_ref(name, k0rho)
    r = run(name, k0rho)
    err = abs(r.integral - ref) / r.scale
    print(f"F11 {name} {k0rho}: {err:.2e} T, mode {r.mode}")
    assert err <= 1e-12, err
    monkeypatch.setattr(sommerfeld, "_tail_panels", lambda lo, hi, k_s, zeta, c_z: [lo, hi])
    bad = sommerfeld.tail(case.f, k0rho / K0, a, k_s, case.zeta, c_cut=math.inf)
    wrong = abs(bad.integral - ref) / abs(ref)
    print(f"F11 one panel {name} {k0rho}: {wrong:.2e} |S_ref|")
    assert wrong > 1e-6, wrong


def _relaxed_panels(lo, hi, k_s, zeta, c_z):
    """Step 3 with the bound 2 (x_m - k_s) and c_z = 16, the D22 remnant rule kept."""
    def bound(x):
        return min(2 * (x - k_s), 16.0 / zeta) if zeta > 0 else 2 * (x - k_s)

    ends = [lo]
    x = lo
    while True:
        b = bound(x)
        if x + b >= hi:
            return ends + [hi]
        if hi - (x + b) < 0.5 * bound(x + b):
            return ends + [(x + hi) / 2, hi]
        x = x + b
        ends.append(x)


@pytest.mark.parametrize("k0rho", [1e-3, 0.1])
def test_AC_067_panel_margin(k0rho, monkeypatch):
    name = "ab_e16l_z30"
    case = CASES[name]
    k_s, a = scales(case)
    ref = _ab_ref(name, k0rho)
    r = run(name, k0rho)
    err = abs(r.integral - ref) / r.scale
    monkeypatch.setattr(sommerfeld, "_tail_panels", _relaxed_panels)
    rr = sommerfeld.tail(case.f, k0rho / K0, a, k_s, case.zeta)
    err_relaxed = abs(rr.integral - ref) / rr.scale
    print(f"panel margin {k0rho}: default {err:.2e} T, relaxed {err_relaxed:.2e} T")
    assert err <= 1e-14, err
    assert err_relaxed > 1e-14, err_relaxed


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_AC_067_panels(name):
    """`_tail_panels` on every interval of every call: contiguous, ends exact, every panel
    <= its bound, last panel >= LAST_PANEL_FRACTION L_m (Decision: D88; L_m the bound at the
    left end of the step that ends the interval)."""
    case = CASES[name]
    k_s, _ = scales(case)
    zeta = case.zeta

    def bound(x):
        return min(x - k_s, sommerfeld.C_Z / zeta) if zeta > 0 else x - k_s

    worst_ratio = math.inf
    for k0rho in K0RHOS:
        r = run(name, k0rho)
        for lo, hi in intervals(case, k0rho, r):
            ends = sommerfeld._tail_panels(lo, hi, k_s, zeta, sommerfeld.C_Z)
            assert ends[0] == lo and ends[-1] == hi
            for x0, x1 in zip(ends[:-1], ends[1:]):
                assert x1 > x0
                assert x1 - x0 <= bound(x0) * (1 + 1e-12), (name, k0rho, x0, x1)
            n = len(ends) - 1
            if n >= 2:
                # The step that ends the interval starts at x_m: m = n - 2 for a D22 cut (the
                # pair [x_m, mid], [mid, hi]), else m = n - 1 (a plain finish).
                x2 = ends[n - 2]
                d22 = x2 + bound(x2) < hi and ends[n - 1] == (x2 + hi) / 2
                m = n - 2 if d22 else n - 1
                lm = bound(ends[m])
                last = hi - ends[n - 1]
                ratio = last / lm
                worst_ratio = min(worst_ratio, ratio)
                assert last >= sommerfeld.LAST_PANEL_FRACTION * lm * (1 - 1e-12), (
                    name, k0rho, lo, hi, ratio)
    print(f"panels {name}: smallest last/L_m {worst_ratio:.3f}")


@pytest.mark.parametrize("m", [1, 2, 10, 100, 400, 1200])
def test_AC_067_bessel_zeros(m):
    zs = jn_zeros(0, m)
    check = range(1, m + 1) if m <= 100 else (1, m // 2, m)
    worst = 0.0
    for j in check:
        ref = tail_refs.j0_zero(j)
        err = float(abs(zs[j - 1] - ref) / ref)
        worst = max(worst, err)
        assert err <= 1e-14, (m, j, err)
    print(f"jn_zeros m={m}: {worst:.2e}")


# ======================================================================== AC-066


@pytest.mark.parametrize("name,k0rho", REF_SUBSET)
def test_AC_066_reference(name, k0rho):
    """S against an independent reference on the reference subset (Decision: D85, D86)."""
    skip_slow(name, k0rho)
    r = run(name, k0rho)
    ref = reference(name, k0rho, r)
    err = abs(r.integral - ref) / r.scale
    print(f"reference {name} {k0rho}: {err:.2e} T, error/E {err * r.scale / r.error:.3f}, "
          f"K {r.last_index}, mode {r.mode}, calls {r.calls}")
    assert err <= 1e-12, err


@pytest.mark.parametrize("name,k0rho", REF_SUBSET)
def test_AC_066_error_estimate(name, k0rho):
    """True error <= E, pe and direct mode (Decision: D85, D86)."""
    skip_slow(name, k0rho)
    r = run(name, k0rho)
    ref = reference(name, k0rho, r)
    err = abs(r.integral - ref)
    assert err <= r.error, (err / r.error, r.mode)


# Decision: D89 (amended 2026-11-26, Q137). AB-055 at z = 0 for the three media at
# k0 rho in {1e-6, 1e-3, 0.1} (at k0 rho = 10 mu = 1 is only 2-5 times worse).
ORDER_RHOS = (1e-6, 1e-3, 0.1)
ORDER_CASES = [(n, k0rho) for n in ("ab_e1_z0", "ab_e4l_z0", "ab_e16l_z0")
               for k0rho in ORDER_RHOS]
ORDER_FACTOR = 10.0  # D89: max error(mu = 2) <= max error(mu = 1) / 10


def test_AC_066_order(monkeypatch):
    """The order mu of the weighted averages (Decision: D89, D18).

    On the cases of D89 (amended 2026-11-26, Q137: AB-055, z = 0, the three media,
    k0 rho in {1e-6, 1e-3, 0.1}), the tail with the default mu = MM_ORDER = 2 and with
    MM_ORDER = 1 (monkeypatch); the largest error (relative to the T of each call) with mu = 2
    is at most 1/10 of the largest with mu = 1. Errors against the same references."""
    default_order = sommerfeld.MM_ORDER
    cases = [(n, k0rho) for n, k0rho in ORDER_CASES if (n, k0rho) in REF_SUBSET]
    assert len(cases) == len(ORDER_CASES) == 9
    errs2, errs1 = [], []
    for name, k0rho in cases:
        case = CASES[name]
        assert case.zeta == 0
        r2 = run(name, k0rho)
        errs2.append(abs(r2.integral - reference(name, k0rho, r2)) / r2.scale)
    monkeypatch.setattr(sommerfeld, "MM_ORDER", 1)
    for name, k0rho in cases:
        case = CASES[name]
        k_s, a = scales(case)
        r1 = sommerfeld.tail(case.f, k0rho / K0, a, k_s, case.zeta)
        errs1.append(abs(r1.integral - reference(name, k0rho, r1)) / r1.scale)
    for (name, k0rho), e2, e1 in zip(cases, errs2, errs1):
        print(f"order {name} {k0rho}: mu = 2 {e2:.2e} T, mu = 1 {e1:.2e} T")
    ratio = max(errs1) / max(errs2)
    print(f"order: max mu = 2 {max(errs2):.2e} T, max mu = 1 {max(errs1):.2e} T, "
          f"ratio {ratio:.1f}")
    assert max(errs2) <= max(errs1) / ORDER_FACTOR, ratio
    assert default_order == 2


E_FORMULA_REL = 1e-14  # WP-04b-fix Sec. 4 item 5: operation order only
# Decision: D20. c_E = 200 and the factor 2 of 2 xi_K rho in E of step 8, written here as the
# values of D20 (WP-04b-fix item 9, Q139), not read from the module, so that a wrong
# sommerfeld.TAIL_C_E or sommerfeld.BESSEL_ROUNDING_FACTOR fails this test.
D20_C_E = 200.0
D20_BESSEL_FACTOR = 2.0


def test_AC_066_error_formula():
    """E of step 8 recomputed from the recorded partial sums and break points (Q134 (5)).

    Decision: D20

    For every pe-mode call of the reference and error-estimate tests (the cached tail calls):
    val_k for k = 0 ... K by the public `omega_ratio` and `mosig_michalski` on `partial_sums`
    and `break_points` (the recursion of step 6, so not independent of these two functions,
    which have their own tests: AC-077, and AC-062 with `test_AC_062_second_step`); val_K = S and
    E = Delta_K + eps_mach (c_E + 2 xi_K rho) T with xi_K = break_points[-1], each to a
    relative 1e-14. Delta_K as defined in `tail-extrapolation.md` step 7,
    max(|val_K - val_{K-1}|, |val_K - val_{K-2}|) (Q136). c_E = 200 and the factor 2 are the
    D20 values written in the test (Q139), not the module's constants. Direct mode is not
    covered (A_last is not recorded)."""
    worst_val = worst_e = 0.0
    n_pe = 0
    for name, k0rho in REF_SUBSET:
        case = CASES[name]
        rho = k0rho / K0
        r = run(name, k0rho)
        if r.mode != "pe":
            continue
        n_pe += 1
        q = math.pi / rho
        xs = r.break_points[1:]
        big_r = []
        vals = []
        for k, s_k in enumerate(r.partial_sums):
            om = sommerfeld.omega_ratio(k, xs[k - 1] if k >= 1 else None, xs[k], q,
                                        case.zeta, r.alpha)
            vals.append(sommerfeld.mosig_michalski(sommerfeld.MM_ORDER, k, s_k, om, xs, big_r))
        big_k = r.last_index
        assert len(vals) == big_k + 1 and big_k >= 2
        dev_val = abs(vals[big_k] - r.integral) / abs(r.integral)
        delta = max(abs(vals[big_k] - vals[big_k - 1]), abs(vals[big_k] - vals[big_k - 2]))
        e = delta + sommerfeld.EPS_MACH * (D20_C_E + D20_BESSEL_FACTOR
                                           * r.break_points[-1] * rho) * r.scale
        dev_e = abs(r.error - e) / e
        worst_val = max(worst_val, dev_val)
        worst_e = max(worst_e, dev_e)
        assert dev_val <= E_FORMULA_REL, (name, k0rho, dev_val)
        assert dev_e <= E_FORMULA_REL, (name, k0rho, dev_e)
    print(f"error formula: {n_pe} pe calls, worst val_K {worst_val:.2e}, worst E {worst_e:.2e}")
    assert n_pe > 0


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_AC_066_levin_sidi(name):
    """val_K against Algorithms 3 and 6 (t-variant) on the same partial sums; 1e-11 T."""
    worst = 0.0
    n_pe = 0
    for k0rho in K0RHOS:
        r = run(name, k0rho)
        if r.mode != "pe":
            continue
        val = tail_refs.levin_sidi(r.partial_sums, r.break_points, r.bridge)
        if val is None:  # a u_k is 0
            continue
        n_pe += 1
        err = abs(val - r.integral) / r.scale
        worst = max(worst, err)
        assert err <= 1e-11, (name, k0rho, err)
    if n_pe == 0:
        pytest.skip("no pe-mode call with nonzero u_k")
    print(f"levin-sidi {name}: worst {worst:.2e} T over {n_pe} calls")


BREAK_CASES = ["ab_e1_z0", "ab_e1_z1", "ab_e4l_z0", "ab_e4l_z1", "s2_0_k"]


@pytest.mark.parametrize("name", BREAK_CASES)
@pytest.mark.parametrize("k0rho", [1e-3, 1.0, 100.0])
def test_AC_066_break_point(name, k0rho):
    """tail(a_1) - tail(a_2) against the real-axis integral from a_1 to a_2; 1e-11 T of the
    a_1 call; reference: the D80/D84 rule of the path test (Decision: D87)."""
    case = CASES[name]
    k0, n_max = sommerfeld._scales(case.stack, OMEGA)
    k_s, a1 = scales(case)
    rho = k0rho / K0
    t1 = run(name, k0rho)
    for a2 in (2 * k0 * n_max + 0.37 * k0, 3.3 * a1):
        t2 = sommerfeld.tail(case.f, rho, a2, k_s, case.zeta)
        ref = real_axis_reference(case.f, rho, a1, a2)
        err = abs(t1.integral - t2.integral - ref) / t1.scale
        print(f"break point {name} {k0rho} a2={a2 / k0:.3f} k0: {err:.2e} T")
        assert err <= 1e-11, (a2, err)


@pytest.mark.parametrize("zq", [51.0, 80.0, 2000.0])
def test_AC_066_mode_boundary(zq):
    """Direct result against pe mode (c_cut = inf); 1e-13 of T of the direct call
    (Decision: D87)."""
    case = CASES["ab_e1_z1"]
    k_s, a = scales(case)
    rho = math.pi * case.zeta / zq
    d = sommerfeld.tail(case.f, rho, a, k_s, case.zeta)
    p = sommerfeld.tail(case.f, rho, a, k_s, case.zeta, c_cut=math.inf)
    assert d.mode == "direct" and p.mode == "pe"
    err = abs(d.integral - p.integral) / d.scale
    print(f"mode boundary zq={zq} (k0rho {rho * K0:.3g}): {err:.2e} T, pe calls {p.calls}")
    assert err <= 1e-13, err


@pytest.mark.parametrize("name", ["ab_e1_z1", "ab_e1_z30", "ab_e4l_z1", "ab_e4l_z30"])
@pytest.mark.parametrize("factor", [3.0, 10.0])
def test_AC_066_direct_guard(name, factor):
    case = CASES[name]
    k_s, a = scales(case)
    with pytest.raises(sommerfeld.TailResidualError):
        sommerfeld.tail(case.f, 1e-3 / K0, a, k_s, factor * case.zeta)


def test_AC_066_lossy_raise():
    eps, z, k0rho = 1 - 100j, 30e-3, 1e-3
    st = tl.Stack([eps_layer(eps)], [])
    f = ab055(st, eps, z)
    k0, n_max = sommerfeld._scales(st, OMEGA)
    k_s, a = k0 * n_max, k0 * (n_max + 1.0)
    rho = k0rho / K0
    with pytest.raises(sommerfeld.TailResidualError):
        sommerfeld.tail(f, rho, a, k_s, z)
    r = sommerfeld.tail(f, rho, a, k_s, z, c_cut=math.inf)
    ref, agree, a_path = tail_refs.ab_reference(eps, z, k0rho)
    assert agree <= tail_refs.PATH_AGREE and a_path == a
    err = abs(r.integral - ref) / r.scale
    print(f"lossy pe: {err:.2e} T, K {r.last_index}, calls {r.calls}")
    assert r.mode == "pe"
    assert err <= 1e-12, err


def test_AC_066_a_margin():
    st = tl.Stack([eps_layer(4.0)], [])
    f = ab055(st, 4.0, 0.0)
    k_s = 2 * K0
    with pytest.raises(ValueError):
        sommerfeld.tail(f, 1.0 / K0, k_s * (1 + 1e-12), k_s, 0.0)


def test_AC_066_non_convergence():
    case = CASES["ab_e1_z0"]
    k_s, a = scales(case)
    with pytest.raises(ValueError) as info:
        sommerfeld.tail(case.f, 1.0 / K0, a, k_s, 0.0, k_max=3)
    assert not isinstance(info.value, sommerfeld.TailResidualError)


@pytest.mark.parametrize("args,kw", [
    ((-1.0, 3.0, 1.0, 0.1), {}),  # rho < 0
    ((1.0, 3.0, 1.0, -0.1), {}),  # zeta < 0
    ((1.0, 1.0, 1.0, 0.1), {}),  # a = k_s
    ((1.0, 0.5, 1.0, 0.1), {}),  # a < k_s
    ((0.0, 3.0, 1.0, 0.0), {}),  # rho = 0, zeta = 0
    ((math.nan, 3.0, 1.0, 0.1), {}), ((math.inf, 3.0, 1.0, 0.1), {}),
    ((1.0, 3.0, 1.0, math.nan), {}), ((1.0, 3.0, 1.0, math.inf), {}),
    ((1.0, math.nan, 1.0, 0.1), {}), ((1.0, math.inf, 1.0, 0.1), {}),
    ((1.0, 3.0, math.nan, 0.1), {}), ((1.0, 3.0, math.inf, 0.1), {}),
    ((1.0, 3.0, -1.0, 0.1), {}),  # k_s < 0
    ((1.0, 0.0, 0.0, 0.1), {}),  # k_s = 0, a = 0
    *[((1.0, 3.0, 1.0, 0.1), {"tau": v}) for v in (0.0, -1.0, math.nan, math.inf)],
    *[((1.0, 3.0, 1.0, 0.1), {"c_z": v}) for v in (0.0, -1.0, math.nan, math.inf)],
    *[((1.0, 3.0, 1.0, 0.1), {"c_cut": v}) for v in (0.0, -1.0, math.nan)],
    *[((1.0, 3.0, 1.0, 0.1), {"k_max": v}) for v in (1, 2.5, True)],
    ((0.0, 3.0, 1.0, 0.1), {"c_cut": math.inf}),  # rho = 0, zeta > 0, c_cut = inf
    # WP-04b-fix item 14 (Q142): alpha a finite real number, not bool
    *[((1.0, 3.0, 1.0, 0.1), {"alpha": v}) for v in (math.nan, math.inf, 1j, True, "0.5")],
    # WP-04b-fix item 15 (Q142): non-numeric or complex settings raise ValueError, not TypeError
    ((1.0, 3.0, 1.0, 0.1), {"c_cut": "50"}), ((1.0, 3.0, 1.0, 0.1), {"tau": None}),
    ((1.0, 3.0, 1.0, 0.1), {"c_z": 1j}), (("1", 3.0, 1.0, 0.1), {}),
    # WP-04b-fix item 17 (Q144 (a)): one real-number rule (numpy complex and bool, overflow)
    ((1.0, 3.0, 1.0, np.complex128(0.1 + 0.05j)), {}),  # zeta
    ((1.0, 3.0, np.complex128(0.1 + 0.05j), 0.1), {}),  # k_s
    ((1.0, 3.0, 1.0, 0.1), {"alpha": np.True_}), ((1.0, 3.0, 1.0, 0.1), {"tau": True}),
    ((10**400, 3.0, 1.0, 0.1), {}), ((1.0, 3.0, 1.0, 0.1), {"c_cut": 10**400}),
])
def test_AC_066_argument_checks(args, kw):
    """Step 1 and the argument checks of WP-04b Sec. 4 and WP-04b-fix items 14, 15, 17:
    ValueError (not TypeError, OverflowError or a ComplexWarning) before any call of f."""
    calls = []

    def f(x):
        calls.append(x)
        return 1.0 / x

    with pytest.raises(ValueError):
        sommerfeld.tail(f, *args, **kw)
    assert not calls


@pytest.mark.parametrize("rho", [0.0, 1e-3])
def test_AC_066_residual_nan(rho):
    """Direct mode with a kernel that returns nan at one node (the first): a `ValueError` that
    is not a `TailResidualError` (Q159: the finiteness check of the partial integral comes
    before the residual check; was `TailResidualError`, WP-04b-fix item 12, Q142). rho = 0,
    and rho = 1e-3 with zeta = 1 (zeta pi > c_cut rho).

    Decision: D19
    """
    calls = []

    def f(x):
        calls.append(x)
        return math.nan if len(calls) == 1 else math.exp(-x) / x

    with pytest.raises(ValueError) as info:
        sommerfeld.tail(f, rho, 3.0, 0.0, 1.0)
    assert not isinstance(info.value, sommerfeld.TailResidualError)
    assert "nan or inf" in str(info.value)
    assert len(calls) > sommerfeld.N_GAUSS  # the nan is not in the last panel


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_AC_066_nan_pe(bad):
    """Pe mode (rho = 1, zeta = 1: zeta pi <= c_cut rho), f returns nan (or inf) for every
    k_rho beyond the bridge end xi_{-1}: a `ValueError`, not a `TailResidualError`, raised on
    the first partial integral after the bridge (u_0), so no node beyond xi_0 is requested
    and f's call count stays far below that of k_max intervals (Q159)."""
    rho, a, zeta = 1.0, 3.0, 1.0
    xi_m1 = sommerfeld._bridge_end(a, rho)
    calls = []

    def f(x):
        calls.append(x)
        return bad if x > xi_m1 else math.exp(-x) / x

    with pytest.raises(ValueError) as info:
        sommerfeld.tail(f, rho, a, 0.0, zeta)
    assert not isinstance(info.value, sommerfeld.TailResidualError)
    assert "nan or inf" in str(info.value)
    assert max(calls) <= xi_m1 + math.pi / rho  # stopped on u_0
    assert len(calls) < (sommerfeld.K_MAX + 1) * sommerfeld.N_GAUSS


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_AC_066_nan_bridge(bad):
    """Pe mode (rho = 1, zeta = 1), f returns nan (or inf) only for k_rho < xi_{-1}, i.e. on
    the bridge B: a `ValueError` naming nan or inf, not a `TailResidualError`, raised on the
    bridge itself, so f is never called beyond xi_{-1} (Q159; spec review finding 1)."""
    rho, a, zeta = 1.0, 3.0, 1.0
    xi_m1 = sommerfeld._bridge_end(a, rho)
    calls = []

    def f(x):
        calls.append(x)
        return bad if x < xi_m1 else math.exp(-x) / x

    with pytest.raises(ValueError) as info:
        sommerfeld.tail(f, rho, a, 0.0, zeta)
    assert not isinstance(info.value, sommerfeld.TailResidualError)
    assert "nan or inf" in str(info.value)
    assert "bridge B" in str(info.value)
    assert calls and max(calls) <= xi_m1  # not called beyond the bridge end


HANG_TIMEOUT = 60.0  # s; WP-04b-fix item 20 (Q144 (d)): a guard against a hang, not a tolerance

_ISOLATED_CALL = """
import json, sys
from pymom import sommerfeld
# Cap the address space at 1 GiB above the size after the imports, so that a panel loop
# without end (a regression) fails with MemoryError instead of filling the memory. The soft
# limit is clamped to the hard limit (a container or CI host may have a lower one); without
# `resource` or /proc/self/status (macOS) there is no cap, and the timeout alone guards
# against a hang (WP-M1 deliverable 12).
try:
    import resource
except ImportError:
    resource = None
vm = None
if resource is not None:
    try:
        with open("/proc/self/status") as fh:
            vm = next(int(line.split()[1]) for line in fh if line.startswith("VmSize:")) * 1024
    except (OSError, StopIteration, ValueError, IndexError):
        vm = None
if vm is not None:
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    soft = vm + 2**30
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
args, kw = json.loads(sys.argv[1])
calls = []
def f(x):
    calls.append(x)
    return 1.0 / x
try:
    sommerfeld.tail(f, *args, **kw)
    out = {"raised": None, "value_error": False, "residual": False, "msg": ""}
except Exception as exc:
    out = {"raised": type(exc).__name__, "value_error": isinstance(exc, ValueError),
           "residual": isinstance(exc, sommerfeld.TailResidualError), "msg": str(exc)}
out["calls"] = len(calls)
print(json.dumps(out))
"""


def _isolated_tail(args, kw):
    """`sommerfeld.tail(f, *args, **kw)` with f = 1/x, run in a subprocess
    (`sys.executable -c`) with a timeout of HANG_TIMEOUT, so that a panel loop without end
    fails the test instead of hanging `make check` (WP-04b-fix item 20, Q144 (d)). Returns
    the dict printed by the subprocess: the exception raised (name, ValueError or not,
    TailResidualError or not, message) and the number of calls of f."""
    try:
        proc = subprocess.run([sys.executable, "-c", _ISOLATED_CALL, json.dumps([args, kw])],
                              capture_output=True, text=True, timeout=HANG_TIMEOUT)
    except subprocess.TimeoutExpired:
        pytest.fail(f"tail{(args, kw)} did not return within {HANG_TIMEOUT} s (a panel loop "
                    "without end?)")
    assert proc.returncode == 0, f"subprocess failed:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("args,kw", [
    ((1.0, 400.0, 200.0, 1e15), {}),  # direct mode: c_z/zeta = 8e-15 below the spacing at 400
    ((1.0, 3.0, 1.0, 0.1), {"c_z": 1e-20}),  # pe mode, ordinary arguments, c_z = 1e-20
])
def test_AC_067_no_progress(args, kw):
    """A panel of `_tail_panels` that does not advance x raises ValueError naming x, the
    bound, c_z and zeta (WP-04b-fix item 13, Q142), before f is called. The call runs in a
    subprocess with a timeout (item 20, Q144 (d)), so that a regression fails instead of
    hanging `make check`."""
    out = _isolated_tail(args, kw)
    assert out["value_error"] and not out["residual"], out
    assert "does not advance x" in out["msg"], out
    c_z = kw.get("c_z", sommerfeld.C_Z)
    assert f"c_z = {c_z!r}" in out["msg"] and f"zeta = {args[3]!r}" in out["msg"], out
    assert out["calls"] == 0, out


@pytest.mark.parametrize("args,kw,error", [
    ((1.0, 3.0, 1.0, 0.1), {"c_z": 1e-12}, "panels"),  # the review's case: 2.5e11 panels
    ((1.0, 400.0, 200.0, 1e15), {}, "no_progress"),  # still the no-progress error
])
def test_AC_067_panel_limit(args, kw, error):
    """An interval that would need more than MAX_PANELS panels raises ValueError naming lo,
    hi, the current x, the bound and MAX_PANELS, before f is called (WP-04b-fix item 21,
    Q147 = D90 amended); a panel that does not advance x still raises the no-progress error
    (item 13). In a subprocess with a timeout (item 20)."""
    out = _isolated_tail(args, kw)
    assert out["value_error"] and not out["residual"], out
    assert out["calls"] == 0, out
    if error == "no_progress":
        assert "does not advance x" in out["msg"], out
        return
    msg = out["msg"]
    assert f"MAX_PANELS = {sommerfeld.MAX_PANELS!r}" in msg, out
    assert f"lo = {args[1]!r}" in msg and "hi = " in msg and "at x = " in msg, out
    assert f"L = {kw['c_z'] / args[3]!r}" in msg, out


def test_AC_067_panel_count_default():
    """The largest panel count over every interval of every default call (all cases, all
    K0RHOS) is far below MAX_PANELS (WP-04b-fix item 21: the limit does not touch the
    default coverage set; 22 in the WP-04b-fix-4 session note)."""
    largest = 0
    for name, case in CASES.items():
        k_s, _ = scales(case)
        for k0rho in K0RHOS:
            for lo, hi in intervals(case, k0rho, run(name, k0rho)):
                n = len(sommerfeld._tail_panels(lo, hi, k_s, case.zeta, sommerfeld.C_Z)) - 1
                largest = max(largest, n)
    print(f"largest panel count of the default calls: {largest}")
    assert largest * 1000 <= sommerfeld.MAX_PANELS, largest


def test_AC_066_settings_recorded():
    f = lambda x: math.exp(-x) / x  # noqa: E731
    r = sommerfeld.tail(f, 1.0, 3.0, 0.0, 1.0)
    assert r.settings == {}
    r = sommerfeld.tail(f, 1.0, 3.0, 0.0, 1.0, tau=1e-11, k_max=30, c_z=4.0, c_cut=math.inf)
    assert r.settings == {"tau": 1e-11, "k_max": 30, "c_z": 4.0, "c_cut": math.inf}
    r = sommerfeld.tail(f, 1.0, 3.0, 0.0, 1.0, tau=sommerfeld.TAIL_TAU, c_z=8.0)
    assert r.settings == {}


@pytest.mark.parametrize("name,k0rho", [("ab_e4l_z1", 1.0), ("ab_e4l_z30", 1e-3),
                                        ("s2_0_k", 1e-3), ("three_x_g", 10.0),
                                        ("three_x_g", 1e-4)])
def test_AC_066_records(name, k0rho):
    """The records of a tail call. Pe mode: xi_{-1} = break_points[0] is the smallest zero
    j_{0,m}/rho of J_0(xi rho) above a (step 5; mpmath zeros, relative 1e-14 of the "Zeros"
    test, Sec. 8; Q141) and break_points[k + 1] = xi_{-1} + (k + 1) (pi/rho) exactly (step 6,
    product form, the expression of `sommerfeld.py`); B and the S_k recomputed bit for bit;
    T = max |S_k|. Direct mode: S, T, E and the call count of the one partial integral."""
    case = CASES[name]
    k_s, a = scales(case)
    rho = k0rho / K0
    r = run(name, k0rho)
    if r.mode == "pe":
        bp = r.break_points
        assert bp[0] > a
        m = 1
        while tail_refs.j0_zero(m) / mpmath.mpf(rho) <= a:
            m += 1
        zero = tail_refs.j0_zero(m) / mpmath.mpf(rho)
        dev = float(abs(bp[0] - zero) / zero)
        print(f"records {name} {k0rho}: xi_-1 = j_0,{m}/rho, rel. dev. {dev:.1e}")
        assert dev <= 1e-14, (m, dev)
        q = math.pi / rho
        for k in range(r.last_index + 1):
            assert bp[k + 1] == bp[0] + (k + 1) * q, k
        assert len(bp) == r.last_index + 2 and len(r.partial_sums) == r.last_index + 1
        s = sommerfeld.partial_integral(case.f, rho, a, bp[0], k_s, case.zeta).integral
        assert s == r.bridge
        for k in range(r.last_index + 1):
            s = s + sommerfeld.partial_integral(case.f, rho, bp[k], bp[k + 1], k_s,
                                                case.zeta).integral
            assert s == r.partial_sums[k]
        assert r.scale == max(abs(v) for v in r.partial_sums)
    else:
        p = sommerfeld.partial_integral(case.f, rho, a, a + sommerfeld.C_CUT / case.zeta,
                                        k_s, case.zeta)
        assert r.last_index == 0 and r.bridge == 0
        assert r.break_points == () and r.partial_sums == ()
        assert r.integral == p.integral
        assert r.scale == p.abs_integral
        assert r.error == p.abs_last + sommerfeld.TAIL_C_E * sommerfeld.EPS_MACH * p.abs_integral
        assert r.calls == sommerfeld.N_GAUSS * p.panels


# ======================================================================== AC-078


STATIC_CASES = ([(3.247, 0.0, 7.5), (3.247, 1.0, 7.5)]
                + [(3.0, z, rho) for z in (0.0, 0.01, 1.0)
                   for rho in (1e-3, 1e-2, 0.1, 1.0, 7.5, 30.0)])


@pytest.mark.parametrize("a,z,rho", STATIC_CASES)
def test_AC_078_static(a, z, rho):
    def f(x):
        return math.exp(-x * z) / x

    r = sommerfeld.tail(f, rho, a, 0.0, z, alpha=0.5)
    assert r.mode == ("direct" if z == 1.0 and rho <= 1e-2 else "pe")
    ref = tail_refs.static_reference(a, z, rho)
    err = abs(r.integral - ref) / r.scale
    print(f"static I0({a}, {z}, {rho}): {err:.2e} T, mode {r.mode}, K {r.last_index}")
    assert err <= 1e-12, err


@pytest.mark.parametrize("z", [0.01, 1.0, 30.0])
def test_AC_078_rho_zero(z):
    def f(x):
        return math.exp(-x * z) / x

    r = sommerfeld.tail(f, 0.0, 3.0, 0.0, z)
    assert r.mode == "direct"
    ref = tail_refs.static_reference(3.0, z, 0.0)
    err = abs(r.integral - ref) / r.scale
    print(f"static rho=0 z={z}: {err:.2e} T")
    assert err <= 1e-12, err


# ---------------------------------------------------------------- Gauss rule once (WP-08c-1)


def test_AC_067_gauss_once(monkeypatch):
    """WP-08c-1 item 4.1 (test f): the tail panels compute the Gauss-Legendre rule once per
    order (`sommerfeld._gauss_legendre`), not per panel set: two direct `tail` calls of
    hs_0_k (pe mode, 12 and 15 break points) make one `leggauss(16)` call (27 at the base
    commit); with N_GAUSS = 8 one more call, of order 8, and the cached rule equals
    `leggauss(8)` as two tuples of float (the cache is keyed by the order)."""
    case = CASES["hs_0_k"]
    k_s, a = scales(case)
    sommerfeld._gauss_legendre.cache_clear()
    orders, original = counting_leggauss(monkeypatch)
    for k0rho in (1.0, 10.0):
        r = sommerfeld.tail(case.f, k0rho / K0, a, k_s, case.zeta)
        assert r.mode == "pe"
    assert orders == [sommerfeld.N_GAUSS] == [16]
    monkeypatch.setattr(sommerfeld, "N_GAUSS", 8)
    sommerfeld.tail(case.f, 1.0 / K0, a, k_s, case.zeta)
    assert orders == [16, 8]
    x, w = original(8)
    want = (tuple(float(v) for v in x), tuple(float(v) for v in w))
    got = sommerfeld._gauss_legendre(8)
    assert got == want
    assert all(type(v) is float for part in got for v in part)
    assert orders == [16, 8]


J0_ENVELOPE = 1.0e-14
"""J_0 of real argument against mpmath: |j0(x) - J_0(x)| <= J0_ENVELOPE min(1, sqrt(2 / (pi x)))
(Decision: D129)."""
J0_CASES = ((1e-3, 10.0, 3000.0, 1.0, 0.0), (0.0, 5.0, 50.0, 1.0, 0.0),
            (0.05, 1.0e5, 1.2e5, 1.0, 1.0e-4))
"""WP-08f test d (i): (rho, lo, hi, k_s, zeta) of the three partial integrals."""
J0_POINTS = 2000
J0_SEED = 67


def _hand_partial(f, rho, lo, hi, k_s, zeta, bessel):
    """The plain sum of the `partial_integral` docstring: panels of `sommerfeld._tail_panels`
    (c_z = sommerfeld.C_Z), nodes and weights of `sommerfeld._gauss_legendre(N_GAUSS)`, sum over
    panels, then nodes, of half w (f(node) J_0(node rho) node), J_0 = bessel(node rho); returns
    (integral, abs_integral, abs_last, panels) in the operation order of the code."""
    ends = sommerfeld._tail_panels(lo, hi, k_s, zeta, sommerfeld.C_Z)
    x, wts = sommerfeld._gauss_legendre(sommerfeld.N_GAUSS)
    total = 0.0j
    absolute = 0.0
    abs_last = 0.0
    for x0, x1 in zip(ends[:-1], ends[1:]):
        half = (x1 - x0) / 2.0
        mid = (x1 + x0) / 2.0
        panel_abs = 0.0
        for xi, wi in zip(x, wts):
            node = half * xi + mid
            v = half * wi * (f(node) * bessel(node * rho) * node)
            total += v
            panel_abs += abs(v)
        absolute += panel_abs
        abs_last = panel_abs
    return total, absolute, abs_last, len(ends) - 1


def test_AC_067_j0():
    """AC-067 oracle (iv), (v) (WP-08f Sec. 6.2 d; D15 as amended, D129): (i) code identity: for
    three partial integrals of the AB-055 kernel ab_e4l_z1 (one at rho = 0) the plain sum with
    J_0 by `scipy.special.j0` equals (`==`) `partial_integral` in integral, abs_integral,
    abs_last and panels; guard: the same sum with `float(scipy.special.jv(0, x))` differs in at
    least one integral (so the test tells the two routines apart). (ii) `scipy.special.j0`
    against `mpmath.besselj(0, x)` at 30 digits for 2000 x log-uniform in [1e-6, 1e6] (fixed
    seed): max |j0 - J_0| / min(1, sqrt(2/(pi x))) <= J0_ENVELOPE, logged."""
    f = CASES["ab_e4l_z1"].f
    differs = []
    for rho, lo, hi, k_s, zeta in J0_CASES:
        r = sommerfeld.partial_integral(f, rho, lo, hi, k_s, zeta)
        got = (r.integral, r.abs_integral, r.abs_last, r.panels)
        assert _hand_partial(f, rho, lo, hi, k_s, zeta, lambda x: float(j0(x))) == got, rho
        with_jv = _hand_partial(f, rho, lo, hi, k_s, zeta, lambda x: float(jv(0, x)))
        differs.append(with_jv[:3] != got[:3])
    assert any(differs), differs
    rng = np.random.default_rng(J0_SEED)
    xs = 10.0 ** rng.uniform(-6.0, 6.0, J0_POINTS)
    worst = 0.0
    with mpmath.workdps(30):
        for x in xs:
            x = float(x)
            err = abs(float(j0(x)) - float(mpmath.besselj(0, mpmath.mpf(x))))
            worst = max(worst, err / min(1.0, math.sqrt(2.0 / (math.pi * x))))
    print(f"AC-067 j0: jv sum differs {differs}; envelope error {worst:.2e} "
          f"(tol {J0_ENVELOPE:.0e})")
    assert worst <= J0_ENVELOPE, worst
