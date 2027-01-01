"""Rung 4, WP-04c: the Sommerfeld driver s0, S_0 = (I + S)/(2 pi) (AA-035, AB-055).

Oracles and tolerances: spec/algorithms/sommerfeld-driver.md Sec. 7, 8.1, the register entries
AA-035 and AB-055 and WP-04c Sec. 6. Frequency 10 GHz (the driver's [N] set-up). The AB-055
kernel is the one of tests/rung4/test_path.py (`ab055`: homogeneous `Stack` of one
`Layer(eps, eps, 1, 1)`, f = e^{-j k_z |z|}/(j k_z), k_z by `tl.kz`), zeta = |z|. Driver calls
of the closed-form cases are computed once per module (`run`) and shared by the tests that
read them.

Tolerance "D23": |S_0 - oracle| <= max(1e-9 |oracle|, c_N N), N from the call, c_N = 1e-12, or
1e-10 when the path floor is high (`path.stagnated` or path.error > 1e-13 path.abs_integral).
The test computes this condition itself (`d23`), with its own constants; it does not use g_p.
Oracle e^{-jkr}/(2 pi r), r = sqrt(rho^2 + z^2), k = k0 sqrt(eps) with Im k <= 0 (AB-055),
in mpmath at 30 digits.
"""

import cmath
import functools
import math
from decimal import Decimal

import mpmath
import numpy as np
import pytest

from pymom import kernels, sommerfeld, tl
from test_path import K0, OMEGA, ab055, eps_layer

# Test tolerance of D23 (sommerfeld-driver.md Sec. 5.1, 7; WP-04c Sec. 6).
D23_REL = 1.0e-9
"""D23 test tolerance, relative part: |S_0 - oracle| <= max(D23_REL |oracle|, c_N N).

Decision: D23
"""
D23_N = 1.0e-12
"""D23 test tolerance, scale part c_N when the path floor is not high.

Decision: D23
"""
D23_N_HIGH = 1.0e-10
"""D23 test tolerance, scale part c_N when the path floor is high.

Decision: D23
"""
D23_FLOOR = 1.0e-13
"""D23 "path floor high": path.stagnated or path.error > D23_FLOOR path.abs_integral.

Decision: D23
"""
ORACLE_DPS = 30
"""Working precision of the closed-form oracle, digits (AB-055 test block: 30 digits)."""
MPMATH_REL = 1.0e-13
"""Relative tolerance of the two cases against mpmath (AB-055 test block: rel 1e-13)."""
IDENTITY_N = 1.0e-12
"""Break point and height identities, <= IDENTITY_N N (sommerfeld-driver.md Sec. 8.1)."""
CONDITION_N = 1.0e-12
"""Condition-number case, |S_0 - oracle| <= CONDITION_N N (sommerfeld-driver.md Sec. 8.1)."""
KERNEL_REL = 1.0e-12
"""Hand-written pec-image kernels against pymom's (the tolerance of AA-042)."""

MEDIA = {"e1": 1.0, "e4l": 4 - 0.4j, "e16l": 16 - 0.1j}
ZS = (0.0, 1e-3, 30e-3, 100e-3)  # |z|, m
K0RHOS = (1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 600.0)
CLOSED = [(m, z, kr) for m in MEDIA for z in ZS for kr in K0RHOS]  # 108 cases
CLOSED_IDS = [f"{m}-z{z * 1e3:g}mm-k0rho{kr:g}" for m, z, kr in CLOSED]
RHO0_ZS = (0.01e-3, 1e-3, 30e-3, 1.0)  # rho = 0 cases (D26)
IDENT = [(m, z, kr) for m in MEDIA for z in (0.0, 30e-3)
         for kr in (1e-4, 1e-2, 1.0, 10.0, 100.0, 600.0)]  # break point, height: 36 cases
IDENT_IDS = [f"{m}-z{z * 1e3:g}mm-k0rho{kr:g}" for m, z, kr in IDENT]


@functools.lru_cache(maxsize=None)
def stack_of(eps):
    return tl.Stack([eps_layer(eps)], [])


def mp_k(eps):
    """k = k0 sqrt(eps) with Im k <= 0 (AB-055), in the current mpmath precision."""
    k = mpmath.mpf(K0) * mpmath.sqrt(mpmath.mpmathify(eps))
    return -k if k.imag > 0 else k


def oracle(eps, rho, z):
    """S_0 of the AB-055 kernel: e^{-jkr}/(2 pi r), r = sqrt(rho^2 + z^2), at 30 digits."""
    with mpmath.workdps(ORACLE_DPS):
        r = mpmath.sqrt(mpmath.mpf(rho) ** 2 + mpmath.mpf(z) ** 2)
        return complex(mpmath.exp(-1j * mp_k(eps) * r) / (2 * mpmath.pi * r))


def high_floor(res):
    return res.path.stagnated or res.path.error > D23_FLOOR * res.path.abs_integral


def d23(res, ref):
    """The D23 tolerance of one call against its oracle."""
    return max(D23_REL * abs(ref), (D23_N_HIGH if high_floor(res) else D23_N) * res.scale)


class Counter:
    """f wrapped to record its arguments: complex on the path, float in the tail."""

    def __init__(self, f):
        self.f = f
        self.args = []

    def __call__(self, krho):
        self.args.append(krho)
        return self.f(krho)

    @property
    def tail_calls(self):
        return sum(1 for k in self.args if isinstance(k, float))


@functools.lru_cache(maxsize=None)
def run(medium, z, k0rho, zeta=None, **kw):
    """s0 of the AB-055 kernel of one case (cached); zeta defaults to |z|."""
    eps = MEDIA[medium] if medium in MEDIA else medium
    st = stack_of(eps)
    return sommerfeld.s0(ab055(st, eps, z), st, OMEGA, k0rho / K0,
                         abs(z) if zeta is None else zeta, **dict(kw))


def ratios(res, ref):
    err = abs(res.value - ref)
    return err, err / d23(res, ref), (err / res.error if res.error > 0 else
                                      (0.0 if err == 0 else math.inf))


# ===================================================================== AB-055


@pytest.mark.parametrize("medium,z,k0rho", CLOSED, ids=CLOSED_IDS)
def test_AB_055_closed_form(medium, z, k0rho):
    """S_0{e^{-j k_z |z|}/(j k_z)} = e^{-jkr}/(2 pi r) (AB-055 with AA-035), 108 cases, D23."""
    r = run(medium, z, k0rho)
    ref = oracle(MEDIA[medium], k0rho / K0, z)
    err, to_tol, to_es = ratios(r, ref)
    print(f"closed {medium} z={z} k0rho={k0rho}: err/tol {to_tol:.2e}, err/E_S {to_es:.2e}, "
          f"kappa {r.kappa:.1e}, g_p {r.g_p}")
    assert err <= d23(r, ref), (err, d23(r, ref))


@functools.lru_cache(maxsize=None)
def rho0_run(medium, z):
    return run(medium, z, 0.0)


@pytest.mark.parametrize("medium", list(MEDIA))
@pytest.mark.parametrize("z", RHO0_ZS)
def test_AB_055_rho_zero(medium, z):
    """rho = 0, z != 0 (D26): direct mode, against e^{-jk|z|}/(2 pi |z|), D23."""
    r = rho0_run(medium, z)
    assert r.tail.mode == "direct"
    ref = oracle(MEDIA[medium], 0.0, z)
    err, to_tol, to_es = ratios(r, ref)
    print(f"rho=0 {medium} z={z}: err/tol {to_tol:.2e}, err/E_S {to_es:.2e}")
    assert err <= d23(r, ref), (err, d23(r, ref))


def test_AB_055_rho_zero_no_retry():
    """eps_r = 1 - 100j, |z| = 30 mm, rho = 0, retry=True: `TailResidualError`, no retry at
    rho = 0 (D26, driver step 4): f's tail calls are those of one direct-mode tail."""
    eps, z = 1 - 100j, 30e-3
    st = stack_of(eps)
    k0, n_max = sommerfeld._scales(st, OMEGA)
    one = Counter(ab055(st, eps, z))
    with pytest.raises(sommerfeld.TailResidualError):
        sommerfeld.tail(one, 0.0, k0 * (n_max + 1.0), k0 * n_max, z)
    f = Counter(ab055(st, eps, z))
    with pytest.raises(sommerfeld.TailResidualError):
        sommerfeld.s0(f, st, OMEGA, 0.0, z, retry=True)
    assert f.tail_calls == len(one.args) > 0


@pytest.mark.parametrize("medium", ["e1", "e4l"])
def test_AB_055_mpmath(medium):
    """|z| = 1 mm, k0 rho = 1, against the closed form at 30 digits, rel 1e-13 (AB-055 test
    block); kappa <= 10 asserted first."""
    r = run(medium, 1e-3, 1.0)
    assert r.kappa <= 10.0, r.kappa
    ref = oracle(MEDIA[medium], 1.0 / K0, 1e-3)
    rel = abs(r.value - ref) / abs(ref)
    print(f"mpmath {medium}: rel {rel:.2e}, kappa {r.kappa:.2f}")
    assert rel <= MPMATH_REL, rel


# ===================================================================== AA-035


def test_AA_035_two_pi():
    """S_0 == (I + S)/(2 pi) bit for bit from the records, on the 108 cases (driver step 5,
    Sec. 8.1; RF9). A consistency check, not an independent oracle."""
    for case in CLOSED:
        r = run(*case)
        assert r.value == (r.path.integral + r.tail.integral) / (2 * math.pi), case


def test_AA_035_error_formula():
    """g_p by the three triggers, g_t, E_S, N, kappa from the records by the formulas of driver
    step 6, same operation order, exact (on the 108 cases and the rho = 0 cases). A
    consistency check, not an independent oracle."""
    assert sommerfeld.G_P == 10.0 and sommerfeld.PATH_FLOOR == 1e-13
    assert sommerfeld.SEPARATION_LIMIT == 30.0
    assert sommerfeld.G_T == 4.0 and sommerfeld.C_RETRY == 2e5
    seen = {"stagnated": 0, "floor": 0, "separation": 0, "none": 0}
    cases = [(c, run(*c)) for c in CLOSED] + [((m, z, 0.0), rho0_run(m, z))
                                              for m in MEDIA for z in RHO0_ZS]
    for (medium, z, _), r in cases:
        k0, n_max = sommerfeld._scales(stack_of(MEDIA[medium]), OMEGA)
        triggers = {"stagnated": r.path.stagnated,
                    "floor": r.path.error > 1e-13 * r.path.abs_integral,
                    "separation": k0 * n_max * abs(z) >= 30.0}
        for name, on in triggers.items():
            seen[name] += on
        seen["none"] += not any(triggers.values())
        g_p = 10.0 if any(triggers.values()) else 1.0
        assert r.g_p == g_p, (medium, z, triggers)
        assert r.g_t == 1.0 and not r.retried
        assert r.error == (g_p * r.path.error + 1.0 * r.tail.error) / (2 * math.pi)
        assert r.scale == (r.path.abs_integral + r.tail.scale) / (2 * math.pi)
        assert r.kappa == (math.inf if r.value == 0 else r.scale / abs(r.value))
    print(f"g_p triggers over the cases: {seen}")
    assert seen["separation"] > 0 and seen["none"] > 0
    r = retry_run()  # g_t after a retry
    assert r.retried and r.g_t == 4.0
    assert r.error == (r.g_p * r.path.error + 4.0 * r.tail.error) / (2 * math.pi)


STAGNATION_TAU = 1e-16
"""Path tau of the stagnation cases (the path option `tau`, D12): small enough that the path of
these cases ends by the stagnation rule (spec review of WP-04c, finding 2; no new constant).

Decision: D12
"""


@pytest.mark.parametrize("medium,z,k0rho", [("e1", 1e-3, 10.0), ("e4l", 0.0, 1.0)])
def test_AA_035_error_formula_stagnated(medium, z, k0rho):
    """path_options tau = 1e-16: the path stagnates, and `stagnated` is the only g_p trigger
    (path floor and separation off), so g_p = 10 by the stagnation trigger alone; E_S, N,
    kappa by the formulas of driver step 6 (D92), exact. A consistency check, not an
    independent oracle."""
    eps = MEDIA[medium]
    st = stack_of(eps)
    k0, n_max = sommerfeld._scales(st, OMEGA)
    r = sommerfeld.s0(ab055(st, eps, z), st, OMEGA, k0rho / K0, abs(z),
                      path_options={"tau": STAGNATION_TAU})
    print(f"stagnated {medium} z={z} k0rho={k0rho}: "
          f"E_p/A {r.path.error / r.path.abs_integral:.2e}")
    assert r.path.stagnated
    assert not r.path.error > 1e-13 * r.path.abs_integral  # floor trigger off
    assert not k0 * n_max * abs(z) >= 30.0  # separation trigger off
    assert r.g_p == 10.0 and r.g_t == 1.0 and not r.retried
    assert r.error == (10.0 * r.path.error + 1.0 * r.tail.error) / (2 * math.pi)
    assert r.scale == (r.path.abs_integral + r.tail.scale) / (2 * math.pi)
    assert r.kappa == (math.inf if r.value == 0 else r.scale / abs(r.value))


def _identity(medium, z, k0rho, **kw):
    base = run(medium, z, k0rho)
    other = run(medium, z, k0rho, **kw)
    return abs(other.value - base.value) / base.scale


@pytest.mark.parametrize("medium,z,k0rho", IDENT, ids=IDENT_IDS)
def test_AA_035_break_point(medium, z, k0rho):
    """S_0 with a = 2 k0 n_max + 0.37 k0 and a = 3.3 k0 (n_max + 1) against the default a,
    <= 1e-12 N of the default call (driver Sec. 8.1)."""
    k0, n_max = sommerfeld._scales(stack_of(MEDIA[medium]), OMEGA)
    for a in (2 * k0 * n_max + 0.37 * k0, 3.3 * k0 * (n_max + 1.0)):
        d = _identity(medium, z, k0rho, a=a)
        print(f"break point {medium} z={z} k0rho={k0rho} a={a / k0:.3f} k0: {d:.2e} N")
        assert d <= IDENTITY_N, (a, d)


@pytest.mark.parametrize("medium,z,k0rho", IDENT, ids=IDENT_IDS)
def test_AA_035_height(medium, z, k0rho):
    """S_0 with c_h = 0.5, 1, 4 against c_h = 2, <= 1e-12 N of the c_h = 2 call (Sec. 8.1)."""
    for c_h in (0.5, 1.0, 4.0):
        d = _identity(medium, z, k0rho, c_h=c_h)
        print(f"height {medium} z={z} k0rho={k0rho} c_h={c_h}: {d:.2e} N")
        assert d <= IDENTITY_N, (c_h, d)


def test_AA_035_condition():
    """eps_r = 4 - 0.4j, z = 0: k0 rho = 600 returns kappa >= 1e12 without raising and
    |S_0 - oracle| <= 1e-12 N; k0 rho = 1 returns kappa <= 10 (driver Sec. 8.1)."""
    r = run("e4l", 0.0, 600.0)
    ref = oracle(MEDIA["e4l"], 600.0 / K0, 0.0)
    print(f"condition: kappa {r.kappa:.2e}, err {abs(r.value - ref) / r.scale:.2e} N")
    assert r.kappa >= 1e12
    assert abs(r.value - ref) <= CONDITION_N * r.scale
    assert run("e4l", 0.0, 1.0).kappa <= 10.0


RETRY_EPS = 1 - 100j


@functools.lru_cache(maxsize=None)
def retry_run():
    return run(RETRY_EPS, 30e-3, 1e-2, retry=True)


def test_AA_035_retry():
    """eps_r = 1 - 100j, z = 30 mm, k0 rho = 1e-2 (D25): with retry, `retried`, g_t = 4, D23,
    error <= E_S; with c_retry = 1 or without retry, `TailResidualError`; z = 3 mm with retry
    does not retry; the retry's tail record has alpha = 1/2."""
    r = retry_run()
    ref = oracle(RETRY_EPS, 1e-2 / K0, 30e-3)
    err, to_tol, to_es = ratios(r, ref)
    print(f"retry: err/tol {to_tol:.2e}, err/E_S {to_es:.2e}, tail calls {r.tail.calls}, "
          f"|S_0| {abs(ref):.2e}")
    assert r.retried and r.g_t == 4.0 and r.tail.mode == "pe"
    assert r.tail.settings.get("c_cut") == math.inf
    assert r.tail.alpha == 0.5  # driver step 4: alpha = 1/2 in the retry call too
    assert err <= d23(r, ref)
    assert err <= r.error
    with pytest.raises(sommerfeld.TailResidualError):
        run(RETRY_EPS, 30e-3, 1e-2, retry=True, c_retry=1.0)
    with pytest.raises(sommerfeld.TailResidualError):
        run(RETRY_EPS, 30e-3, 1e-2)
    r3 = run(RETRY_EPS, 3e-3, 1e-2, retry=True)
    assert not r3.retried and r3.g_t == 1.0


def test_AA_035_wrong_zeta():
    """eps_r = 1, z = 3 mm, zeta = 30 mm declared, k0 rho = 1e-2 (RF5, D25 amended): without
    retry `TailResidualError`; with retry the value within D23 and `retried` set."""
    with pytest.raises(sommerfeld.TailResidualError):
        run("e1", 3e-3, 1e-2, zeta=30e-3)
    r = run("e1", 3e-3, 1e-2, zeta=30e-3, retry=True)
    ref = oracle(1.0, 1e-2 / K0, 3e-3)
    err, to_tol, to_es = ratios(r, ref)
    print(f"wrong zeta: err/tol {to_tol:.2e}, err/E_S {to_es:.2e}, tail calls {r.tail.calls}")
    assert r.retried
    assert err <= d23(r, ref)


# ------------------------------------------------------- large vertical separation


LS_MEDIA = (4 - 0.4j, 24.9)
LS_ZP = 0.5e-3
LS_ZS = (LS_ZP + 101.0 / K0, 2.15)
LS_K0RHOS = (0.1, 13.3, 600.0)
LS = [(kind, eps, z, kr) for kind in ("g", "k") for eps in LS_MEDIA for z in LS_ZS
      for kr in LS_K0RHOS]
LS_IDS = [f"{kind}-eps{eps}-z{z:.4g}-k0rho{kr:g}" for kind, eps, z, kr in LS]


@functools.lru_cache(maxsize=None)
def pec_stack(eps):
    """Half-space of eps_r over a pec plane at z_1 = 0."""
    return tl.Stack([eps_layer(eps)], [], "pec", "halfspace", z_bottom=0.0)


def pec_image_kernel(kind, eps, z, zp):
    """Hand-written pec-image kernels (WP-04c Sec. 6; driver Sec. 8.1), z_1 = 0, mu_r = 1:
    V^p = (Z^p/2) [e^{-j k_z |z - z'|} - e^{-j k_z (z + z' - 2 z_1)}] (AA-062 test oracle, pec
    plane with Gamma = -1), Z^h = omega mu0/k_z, Z^e = k_z/(omega eps0 eps_r) (AA-018);
    G~^A_vv = V^h/(j omega mu0); K~^Phi = -j omega eps0 (V^h - V^e)/k_rho^2, the difference
    formed first (as `kernels._k_from_v`)."""
    kt2 = K0**2 * eps
    wmu = OMEGA * tl.MU_0
    weps = OMEGA * tl.EPS_0

    def bracket(kz):
        return cmath.exp(-1j * kz * abs(z - zp)) - cmath.exp(-1j * kz * (z + zp))

    def g(krho):
        kz = tl.kz(kt2, 1.0, krho)
        v_h = (wmu / kz) / 2 * bracket(kz)
        return v_h / (1j * wmu)

    def k(krho):
        kz = tl.kz(kt2, 1.0, krho)
        b = bracket(kz)
        v_h = (wmu / kz) / 2 * b
        v_e = (kz / (weps * eps)) / 2 * b
        return -1j * weps * (v_h - v_e) / complex(krho) ** 2

    return g if kind == "g" else k


def pec_image_oracle(kind, eps, rho, z, zp):
    """Image form of AB-055, each exponential by the Sommerfeld identity [D]:
    G^A_xx = (mu_r/4 pi) [e^{-jkR}/R - e^{-jkR_i}/R_i], K^Phi = (1/(4 pi eps_r)) [same],
    R = sqrt(rho^2 + (z - z')^2), R_i = sqrt(rho^2 + (z + z' - 2 z_1)^2), z_1 = 0, mu_r = 1.
    Reduction: Z^h - Z^e = k_rho^2/(omega eps0 eps_r k_z), so K~^Phi = (1/eps_r) [...]/(2j k_z)
    and G~^A_vv = [...]/(2j k_z); S_0{e^{-j k_z |d|}/(j k_z)} = e^{-jkr}/(2 pi r) (AB-055)."""
    with mpmath.workdps(ORACLE_DPS):
        k = mp_k(eps)
        rho, z, zp = mpmath.mpf(rho), mpmath.mpf(z), mpmath.mpf(zp)
        big_r = mpmath.sqrt(rho**2 + (z - zp) ** 2)
        r_i = mpmath.sqrt(rho**2 + (z + zp) ** 2)
        br = mpmath.exp(-1j * k * big_r) / big_r - mpmath.exp(-1j * k * r_i) / r_i
        pre = 1 / (4 * mpmath.pi) if kind == "g" else 1 / (4 * mpmath.pi * mpmath.mpmathify(eps))
        return complex(pre * br)


@functools.lru_cache(maxsize=None)
def ls_run(kind, eps, z, k0rho):
    st = pec_stack(eps)
    return sommerfeld.s0(pec_image_kernel(kind, eps, z, LS_ZP), st, OMEGA, k0rho / K0,
                         abs(z - LS_ZP))


@pytest.fixture(scope="module")
def checked_kernels():
    """The kernel check below, run once per module (per worker) before the first case."""
    test_AA_035_large_separation_kernels()


def test_AA_035_large_separation_kernels():
    """The hand-written kernels against `kernels.g_a_vv_spectral` and `kernels.k_phi_spectral`
    of the same stack at k_rho = 0.3 k0 and 2 k0, rel 1e-12 (AA-042 tolerance), so that a slip
    in the hand-written form is caught before the cases run."""
    worst = 0.0
    for eps in LS_MEDIA:
        st = pec_stack(eps)
        for z in LS_ZS:
            for krho in (0.3 * K0, 2.0 * K0):
                for kind, ref_fn in (("g", kernels.g_a_vv_spectral),
                                     ("k", kernels.k_phi_spectral)):
                    mine = pec_image_kernel(kind, eps, z, LS_ZP)(krho)
                    ref = ref_fn(st, OMEGA, krho, z, LS_ZP)
                    assert ref != 0
                    rel = abs(mine - ref) / abs(ref)
                    worst = max(worst, rel)
                    assert rel <= KERNEL_REL, (kind, eps, z, krho, rel)
    print(f"hand-written kernels: worst rel {worst:.1e}")


@pytest.mark.parametrize("kind,eps,z,k0rho", LS, ids=LS_IDS)
def test_AA_035_large_separation(kind, eps, z, k0rho, checked_kernels):
    """Pec-image kernels, k0 |z - z'| >= 101 (RF1, RF2): D23 with its exception, g_p = 10,
    error <= E_S (driver Sec. 8.1). The K^Phi cases have little margin on E_S (driver Sec. 7);
    the ratio is printed."""
    r = ls_run(kind, eps, z, k0rho)
    ref = pec_image_oracle(kind, eps, k0rho / K0, z, LS_ZP)
    err, to_tol, to_es = ratios(r, ref)
    print(f"large sep {kind} eps={eps} z={z:.4g} k0rho={k0rho}: err/tol {to_tol:.2e}, "
          f"err/E_S {to_es:.2e}, high floor {high_floor(r)}, kappa {r.kappa:.1e}")
    assert r.g_p == 10.0
    assert err <= d23(r, ref), (err, d23(r, ref))
    assert err <= r.error, (err, r.error)


def test_AA_035_error_estimate():
    """True error <= E_S on every case of the closed-form, rho = 0, retry and large-separation
    tests (driver Sec. 8.1)."""
    worst = (0.0, None)
    items = [((m, z, kr), run(m, z, kr), oracle(MEDIA[m], kr / K0, z)) for m, z, kr in CLOSED]
    items += [((m, z, 0.0), rho0_run(m, z), oracle(MEDIA[m], 0.0, z))
              for m in MEDIA for z in RHO0_ZS]
    items.append((("retry",), retry_run(), oracle(RETRY_EPS, 1e-2 / K0, 30e-3)))
    items += [(c, ls_run(*c), pec_image_oracle(c[0], c[1], c[3] / K0, c[2], LS_ZP)) for c in LS]
    for case, r, ref in items:
        err = abs(r.value - ref)
        assert err <= r.error, (case, err, r.error)
        if r.error > 0 and err / r.error > worst[0]:
            worst = (err / r.error, case)
    print(f"error estimate: worst err/E_S {worst[0]:.2e} at {worst[1]}")


def test_AA_035_lossy_pe_raise():
    """eps_r = 1 - 1e5j, z = 3 mm, k0 rho = 1 (RF6, not covered by D25): the tail's k_max
    ValueError, not a `TailResidualError`."""
    with pytest.raises(ValueError) as info:
        run(1 - 1e5j, 3e-3, 1.0)
    assert not isinstance(info.value, sommerfeld.TailResidualError)
    assert "k_max" in str(info.value), info.value


def test_AA_035_underflow():
    """eps_r = 11.7 - 18000j, z = 100 mm, k0 rho = 1e-2: S_0 == 0, kappa == inf, no raise
    (driver Sec. 6)."""
    r = run(11.7 - 18000j, 100e-3, 1e-2)
    assert r.value == 0
    assert r.kappa == math.inf


@pytest.mark.parametrize("rho", [1e-12, 1e-100])
def test_AA_035_small_rho(rho):
    """eps_r = 1, z = 0, rho = 1e-12 m and 1e-100 m against the closed form, D23."""
    r = run("e1", 0.0, rho * K0)
    ref = oracle(1.0, rho * K0 / K0, 0.0)
    err, to_tol, to_es = ratios(r, ref)
    print(f"small rho {rho}: err/tol {to_tol:.2e}, err/E_S {to_es:.2e}")
    assert err <= d23(r, ref), (err, d23(r, ref))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_AA_035_nan(bad):
    """f returning nan (or inf): (i) at one path node, ValueError naming f, not "not
    converged"; (ii) only for real k_rho > a, in pe mode (zeta = 0) and direct mode
    (zeta = 30 mm, k0 rho = 1e-3): a ValueError that is not a `TailResidualError`, and with
    retry=True no retry (f's tail calls stay within one tail pass) (Q51, Q159)."""
    st = stack_of(1.0)
    k0, n_max = sommerfeld._scales(st, OMEGA)
    a = k0 * (n_max + 1.0)

    base = ab055(st, 1.0, 0.0)
    calls = []

    def f_path(k):
        calls.append(k)
        return bad if len(calls) == 5 else base(k)

    with pytest.raises(ValueError) as info:
        sommerfeld.s0(f_path, st, OMEGA, 1.0 / K0, 0.0)
    assert "f returned nan or inf" in str(info.value)
    assert len(calls) == sommerfeld.M0_MIN * sommerfeld.N_GAUSS  # first M

    for z, k0rho in ((0.0, 1.0), (30e-3, 1e-3)):
        clean = ab055(st, 1.0, z)
        one = Counter(clean)  # one tail pass of the clean kernel, for the call count
        ref = sommerfeld.tail(one, k0rho / K0, a, k0 * n_max, z)
        f = Counter(lambda k, clean=clean: bad if isinstance(k, float) and k > a else clean(k))
        with pytest.raises(ValueError) as info:
            sommerfeld.s0(f, st, OMEGA, k0rho / K0, z, retry=True)
        assert not isinstance(info.value, sommerfeld.TailResidualError)
        assert "nan or inf" in str(info.value)
        assert ref.mode == ("pe" if z == 0 else "direct")
        assert 0 < f.tail_calls <= len(one.args), (z, f.tail_calls, len(one.args))


def test_AA_035_overflow():
    """Driver step 7 (Q51): f = c times the AB-055 kernel (eps_r = 1, z = 0, k0 rho = 1), c
    such that A = 1.5e308 and T ~ 0.58e308. I, S, A and T are finite (the path and the tail
    do not raise), but N = (A + T)/(2 pi) overflows in the sum A + T: the step 7 ValueError,
    not a `TailResidualError`."""
    st = stack_of(1.0)
    base_run = run("e1", 0.0, 1.0)
    c = 1.5e308 / base_run.path.abs_integral
    base = ab055(st, 1.0, 0.0)
    assert math.isfinite(c * base_run.tail.scale)
    assert not math.isfinite(float(c * base_run.path.abs_integral)
                             + float(c * base_run.tail.scale))
    # The overflow of A + T is the point of the case: NumPy's warning on it is silenced.
    with np.errstate(over="ignore"), pytest.raises(ValueError) as info:
        sommerfeld.s0(lambda k: c * base(k), st, OMEGA, 1.0 / K0, 0.0)
    assert not isinstance(info.value, sommerfeld.TailResidualError)
    assert "driver step 7" in str(info.value)


# ------------------------------------------------------------------ argument checks


def _arg_base():
    st = stack_of(1.0)
    return {"stack": st, "omega": OMEGA, "rho": 1.0 / K0, "zeta": 1e-3}


NONREAL = (math.nan, math.inf, -math.inf, 1j, np.complex128(1 + 1j), True, "1.0", None)
_K0, _NMAX = sommerfeld._scales(stack_of(1.0), OMEGA)
ARG_CASES = [
    {"rho": -1.0}, {"zeta": -1e-3}, {"rho": 0.0, "zeta": 0.0},
    *[{name: v} for name in ("rho", "zeta", "omega", "a", "c_h", "c_retry") for v in NONREAL
      if not (name == "a" and v is None)],  # a = None is the default
    {"omega": 0.0}, {"omega": -OMEGA}, {"c_retry": 0.0}, {"c_retry": -1.0},
    {"a": 0.0}, {"c_h": 0.0},
    {"retry": 1}, {"retry": "yes"},
    {"path_options": {"k_max": 3}}, {"path_options": {"bogus": 1}},
    # tau_s is a tail key since WP-06a (step 4a): a value out of range, not an unknown key
    {"tail_options": {"tau_s": -1.0}}, {"tail_options": {"m_max": 8}},
    {"path_options": [("tau", 1e-12)]},
    {"tail_options": {"tau": -1}}, {"tail_options": {"k_max": 1}},
    {"tail_options": {"c_z": math.nan}}, {"tail_options": {"c_cut": math.inf}, "rho": 0.0},
    {"path_options": {"tau": -1.0}}, {"path_options": {"m_max": 0}},
    {"a": _K0 * _NMAX * (1 + 1e-7)},  # explicit a < k_s (1 + 1e-6) (D21)
    {"stack": tl.Stack([tl.Layer(-2.0, -2.0, 1.0, 1.0)], [])},  # not ordinary
]


ARG_IDS = [f"{i}-" + "-".join(sorted(c)) for i, c in enumerate(ARG_CASES)]  # stable under xdist


@pytest.mark.parametrize("kw", ARG_CASES, ids=ARG_IDS)
def test_AA_035_argument_checks(kw):
    """Every argument error raises ValueError before f is called (Sec. 4a; Q160)."""
    args = {**_arg_base(), **kw}
    f = Counter(ab055(stack_of(1.0), 1.0, 1e-3))
    with pytest.raises(ValueError):
        sommerfeld.s0(f, args.pop("stack"), args.pop("omega"), args.pop("rho"),
                      args.pop("zeta"), **args)
    assert not f.args


def test_AA_035_argument_types():
    """A `Decimal` and a NumPy float rho give the result of the `float` rho, exactly."""
    st = stack_of(1.0)
    f = ab055(st, 1.0, 1e-3)
    rho = 1.0 / K0
    ref = sommerfeld.s0(f, st, OMEGA, rho, 1e-3)
    assert sommerfeld.s0(f, st, OMEGA, Decimal(rho), 1e-3) == ref
    assert sommerfeld.s0(f, st, OMEGA, np.float64(rho), 1e-3) == ref


def test_AA_035_errors_passed_on():
    """eps_r = 1, z = 0: path_options m_max = 8 at k0 rho = 100 raises the path's error before
    f is called (M_0 = 64 > 8); tail_options k_max = 3 with zeta = 0 raises the tail's
    (driver Sec. 8.1)."""
    st = stack_of(1.0)
    f = Counter(ab055(st, 1.0, 0.0))
    with pytest.raises(ValueError) as info:
        sommerfeld.s0(f, st, OMEGA, 100.0 / K0, 0.0, path_options={"m_max": 8})
    assert "M_0" in str(info.value) and not f.args
    f = Counter(ab055(st, 1.0, 0.0))
    with pytest.raises(ValueError) as info:
        sommerfeld.s0(f, st, OMEGA, 1.0 / K0, 0.0, tail_options={"k_max": 3})
    assert "k_max" in str(info.value)
    assert not isinstance(info.value, sommerfeld.TailResidualError)
    assert f.tail_calls > 0


def test_AA_035_one_a():
    """f records its arguments: max |k_rho| on the path <= result.a, min k_rho of the tail
    >= result.a, and result.a == result.path.a (driver step 2: one a)."""
    eps = 4 - 0.4j
    st = stack_of(eps)
    for z, k0rho in ((1e-3, 1.0), (30e-3, 1e-3)):
        f = Counter(ab055(st, eps, z))
        r = sommerfeld.s0(f, st, OMEGA, k0rho / K0, z)
        path_args = [k for k in f.args if not isinstance(k, float)]
        tail_args = [k for k in f.args if isinstance(k, float)]
        assert path_args and tail_args
        assert max(abs(k) for k in path_args) <= r.a
        assert min(tail_args) >= r.a
        assert r.a == r.path.a


def test_AA_035_settings_recorded():
    """settings: {} for a default call; c_h, retry, c_retry and a recorded when given (D50)."""
    st = stack_of(1.0)
    f = ab055(st, 1.0, 1e-3)
    assert sommerfeld.s0(f, st, OMEGA, 1.0 / K0, 1e-3).settings == {}
    assert sommerfeld.s0(f, st, OMEGA, 1.0 / K0, 1e-3, c_h=sommerfeld.C_H,
                         c_retry=sommerfeld.C_RETRY, retry=False).settings == {}
    a = 3.0 * K0
    r = sommerfeld.s0(f, st, OMEGA, 1.0 / K0, 1e-3, a=a, c_h=1.0, retry=True, c_retry=1e3)
    assert r.settings == {"c_h": 1.0, "retry": True, "c_retry": 1e3, "a": a}
