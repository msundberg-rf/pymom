"""Rung 5, WP-05a: space-domain kernels G^A_xx, K^Phi of a stack (AA-034, AA-036, AA-052,
AA-056).

Oracles and tolerances: spec/algorithms/sommerfeld-driver.md Sec. 8.2, 8.3, ladder rung 5,
the register entries and WP-05a Sec. 6. Frequency 10 GHz unless stated; k0 = omega
sqrt(mu0 eps0) with `tl.MU_0`, `tl.EPS_0` in every oracle, never omega/c (WP-05a Sec. 10
item 1). Tolerance "D23 rung 5": |value - oracle| <= max(RUNG5_REL |oracle|, RUNG5_N N), N =
`result.scale`. Identities: |difference| <= E_S,1 + E_S,2 + RUNG5_N max(N_1, N_2).

Every accuracy test prints one line "R5LOG {json}" per s0 call it checks (run with -s); the
session note's rung 5 test log and the re-measurements of WP-05a Sec. 6.7 are read from them.
The mpmath references (Sec. 6.3, and the tail references of Sec. 6.4 (ii)) run only with
PYMOM_SLOW_TAIL_REFS=1 (Q166 (a); `make slow-refs`).
"""

import dataclasses
import functools
import json
import math
import os
from decimal import Decimal

import mpmath
import pytest

import greens_refs
import tail_refs
from pymom import greens, kernels, sommerfeld, tl

RUNG5_REL = 1.0e-8
"""D23 rung 5 test tolerance, relative part: max(RUNG5_REL |oracle|, RUNG5_N N) (ladder
rung 5).

Decision: D23
"""
RUNG5_N = 1.0e-11
"""D23 rung 5 test tolerance, scale part c_N (provisional; re-measured in the session note).

Decision: D23
"""
HALVED_T = 1.0e-10
"""Halved-panel re-check of the tail (driver Sec. 8.3 (i)): summed difference <= HALVED_T T.

Decision: D16
"""
ORACLE_DPS = 30
"""Working precision of the closed-form oracles, digits (as test_driver.py, AB-055 block; a
writer's choice, not a register field)."""
INFO_REL = 1.0e-10
"""Driver Sec. 8.2: the error against the mpmath references is compared with INFO_REL |oracle|
and logged only, never asserted."""

OMEGA = 2.0 * math.pi * 10.0e9
K0 = OMEGA * math.sqrt(tl.MU_0 * tl.EPS_0)
MM = 1.0e-3

SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"
slow = pytest.mark.skipif(not SLOW_REFS, reason="mpmath reference, 1 to 3 min per value: runs "
                          "only with PYMOM_SLOW_TAIL_REFS=1 (Q166 (a); make slow-refs)")

KERNEL = {"g": greens.g_a_xx, "k": greens.k_phi}
SPECTRAL = {"g": "g_a_vv_spectral", "k": "k_phi_spectral"}


# =========================================================================== helpers


def layer(eps, mu=1.0):
    return tl.Layer(eps, eps, mu, mu)


@functools.lru_cache(maxsize=None)
def make_stack(spec):
    """A `tl.Stack` from a hashable spec (layers ((eps, mu), ...), interfaces, bottom,
    z_bottom); the top is always a half-space."""
    layers, interfaces, bottom, z_bottom = spec
    return tl.Stack([layer(e, m) for e, m in layers], interfaces, bottom, "halfspace",
                    z_bottom=z_bottom)


def spectral(kind, stack, omega, z, zp):
    """f(k_rho) of one case: the rung 3 kernel looked up in `kernels` at call time."""
    fn = getattr(kernels, SPECTRAL[kind])
    return lambda krho: fn(stack, omega, krho, z, zp)


def mp_k(eps, mu, k0=K0):
    """k = k0 sqrt(eps mu) with Im k <= 0, in the current mpmath precision."""
    k = mpmath.mpf(k0) * mpmath.sqrt(mpmath.mpmathify(eps) * mpmath.mpmathify(mu))
    return -k if k.imag > 0 else k


def _prefactor(kind, eps, mu):
    return (mpmath.mpmathify(mu) / (4 * mpmath.pi) if kind == "g"
            else 1 / (4 * mpmath.pi * mpmath.mpmathify(eps)))


def homogeneous_oracle(kind, eps, mu, rho, z, zp):
    """G^A_xx = mu_r e^{-jkr}/(4 pi r), K^Phi = e^{-jkr}/(4 pi eps_r r),
    r = sqrt(rho^2 + (z - z')^2) (AA-052, AA-056 test (i)), mpmath at ORACLE_DPS."""
    with mpmath.workdps(ORACLE_DPS):
        r = mpmath.sqrt(mpmath.mpf(rho) ** 2 + (mpmath.mpf(z) - mpmath.mpf(zp)) ** 2)
        return complex(_prefactor(kind, eps, mu) * mpmath.exp(-1j * mp_k(eps, mu) * r) / r)


def image_oracle(kind, eps, mu, rho, z, zp, z1=0.0, k0=K0):
    """Half-space on pec at z_1: (prefactor) (e^{-jkR}/R - e^{-jkR_i}/R_i), R_i to the image
    point 2 z_1 - z' (AA-052, AA-056 test (ii)), mpmath at ORACLE_DPS."""
    with mpmath.workdps(ORACLE_DPS):
        k = mp_k(eps, mu, k0)
        rho, z, zp, z1 = (mpmath.mpf(v) for v in (rho, z, zp, z1))
        big_r = mpmath.sqrt(rho**2 + (z - zp) ** 2)
        r_i = mpmath.sqrt(rho**2 + (z - (2 * z1 - zp)) ** 2)
        br = mpmath.exp(-1j * k * big_r) / big_r - mpmath.exp(-1j * k * r_i) / r_i
        return complex(_prefactor(kind, eps, mu) * br)


def ratio(num, den):
    """num/den for the log lines; inf (or 0.0 for num = 0) if den = 0, so that a zero E_S,
    E_t or tolerance never hides an assertion (code review nit 5)."""
    if den == 0:
        return 0.0 if num == 0 else math.inf
    return num / den


def tol(res, ref):
    """The D23 rung 5 tolerance of one call against its oracle."""
    return max(RUNG5_REL * abs(ref), RUNG5_N * res.scale)


def log(test, case, res, **extra):
    """One R5LOG line: the records of an s0 result plus the test's own numbers."""
    rec = {"test": test, "case": case, "K": res.tail.last_index, "kappa": res.kappa,
           "retried": res.retried, "stagnated": res.path.stagnated, "mode": res.tail.mode,
           "E_S": res.error, "N": res.scale}
    rec.update(extra)
    print("R5LOG " + json.dumps(rec, default=str))


def check_closed(test, case, kind, res, ref, k0rho, zeta, rho, assert_es):
    """D23 rung 5 against a closed form; error <= E_S asserted only if `assert_es` (Q167:
    G^A_xx yes, K^Phi logged)."""
    err = abs(res.value - ref)
    t = tol(res, ref)
    log(test, case, res, kind=kind, k0rho=k0rho, zeta_over_rho=(zeta / rho if rho > 0 else
        math.inf), err=err, tol=t, err_tol=ratio(err, t), err_es=ratio(err, res.error),
        err_n=ratio(err, res.scale), n_limited=RUNG5_N * res.scale > RUNG5_REL * abs(ref),
        err_rel=ratio(err, abs(ref)))
    assert err <= t, (case, err, t)
    if assert_es:
        assert err <= res.error, (case, err, res.error)


def check_identity(test, case, kind, r1, r2, k0rho):
    diff = abs(r1.value - r2.value)
    t = r1.error + r2.error + RUNG5_N * max(r1.scale, r2.scale)
    for r in (r1, r2):
        log(test, case, r, kind=kind, k0rho=k0rho, diff=diff, tol=t, err_tol=ratio(diff, t))
    assert diff <= t, (case, diff, t)


class Counter:
    """Counts the calls of a wrapped function."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        return self.fn(*args)


@pytest.fixture
def counted(monkeypatch):
    """Both spectral kernels in `pymom.kernels` replaced by counting wrappers."""
    out = {}
    for kind, name in SPECTRAL.items():
        c = Counter(getattr(kernels, name))
        monkeypatch.setattr(kernels, name, c)
        out[kind] = c
    return out


# ======================================================== 6.1 geometry, n = 0 transform


@pytest.mark.parametrize("sx,sy", [(1, 1), (-1, 1), (-1, -1), (1, -1)])
def test_AA_036_exact(sx, sy):
    """3-4-5 offsets in the four quadrants give 5e-3 exactly; zero offset 0.0; exchange of the
    two points gives the identical float; 1e-200 and 1e+200 offsets to rel 1e-15 (AA-036)."""
    x, y = sx * 3e-3, sy * 4e-3
    assert greens.lateral_distance(x, y, 0.0, 0.0) == 5e-3
    assert greens.lateral_distance(0.0, 0.0, x, y) == 5e-3
    assert greens.lateral_distance(x, y, 0.0, 0.0) == greens.lateral_distance(0.0, 0.0, x, y)
    # a general pair, exchanged
    p = (sx * 1.234e-3, sy * 0.71e-3, -0.3e-3, 2.9e-3)
    assert (greens.lateral_distance(*p) == greens.lateral_distance(p[2], p[3], p[0], p[1]))
    assert greens.lateral_distance(x, y, x, y) == 0.0
    assert greens.lateral_distance(0.0, 0.0, 0.0, 0.0) == 0.0
    for scale, ref in ((1e-200, 5e-200), (1e200, 5e200)):
        val = greens.lateral_distance(sx * 3 * scale, sy * 4 * scale, 0.0, 0.0)
        assert abs(val - ref) <= 1e-15 * ref, (scale, val)


BAD_REALS = [math.nan, math.inf, -math.inf, True, 1j, "1", None]


@pytest.mark.parametrize("pos", range(4))
@pytest.mark.parametrize("bad", BAD_REALS, ids=repr)
def test_AA_036_argument_checks(pos, bad):
    """nan, +-inf, a bool, a complex, a string, None in each argument: ValueError (Sec. 4a)."""
    args = [1e-3, 2e-3, 0.0, 0.0]
    args[pos] = bad
    with pytest.raises(ValueError):
        greens.lateral_distance(*args)


def test_AA_036_overflow():
    """x - x' overflowing, and math.hypot overflowing (it returns inf without an exception):
    ValueError (Sec. 4a, review [R])."""
    with pytest.raises(ValueError, match="overflow"):
        greens.lateral_distance(1e308, 0.0, -1e308, 0.0)
    with pytest.raises(ValueError, match="overflow"):
        greens.lateral_distance(0.0, 1e308, 0.0, -1e308)
    assert math.hypot(1.5e308, 1.5e308) == math.inf
    with pytest.raises(ValueError, match="overflow"):
        greens.lateral_distance(1.5e308, 1.5e308, 0.0, 0.0)


# Homogeneous stacks: N = 1 (both half-space ends), N = 2 (interface at 0), N = 3 (0, 0.508 mm).
HOM_INTERFACES = {1: (), 2: (0.0,), 3: (0.0, 0.508 * MM)}
HOM_MEDIA = {"e1": (1.0, 1.0), "e4": (4.0, 1.0), "e4l": (4 - 0.4j, 1.0), "e4m2": (4.0, 2.0)}


def hom_stack(medium, n):
    eps, mu = HOM_MEDIA[medium]
    return make_stack((((eps, mu),) * n, HOM_INTERFACES[n], "halfspace", None))


@functools.lru_cache(maxsize=None)
def hom_run(kind, medium, n, k0rho, z, zp):
    return KERNEL[kind](hom_stack(medium, n), OMEGA, k0rho / K0, z, zp)


def hom_check(test, kind, medium, n, k0rho, z, zp, assert_es):
    eps, mu = HOM_MEDIA[medium]
    rho = k0rho / K0
    res = hom_run(kind, medium, n, k0rho, z, zp)
    ref = homogeneous_oracle(kind, eps, mu, rho, z, zp)
    case = f"{kind}-{medium}-N{n}-k0rho{k0rho:g}-z{z / MM:g}-zp{zp / MM:g}"
    check_closed(test, case, kind, res, ref, k0rho, abs(z - zp), rho, assert_es)
    return res


@pytest.mark.parametrize("k0rho", [0.1, 1.0, 10.0])
def test_AA_034_homogeneous(k0rho):
    """The n = 0 transform through G^A_xx: eps_r = 1, N = 2, z = z' = 0.2 mm (AA-034 test
    (i), shared with AA-052, D27): mu_r e^{-jkr}/(4 pi r), D23 rung 5."""
    hom_check("test_AA_034_homogeneous", "g", "e1", 2, k0rho, 0.2 * MM, 0.2 * MM, True)


HS = ((((4 - 0.4j), 1.0), (1.0, 1.0)), (0.0,), "halfspace", None)


def test_AA_034_directions():
    """Offsets (3, 4), (-4, 3), (5, 0), (0, -5) mm give the same float 0.005 through
    `lateral_distance`, and `g_a_xx` and `k_phi` give identical values for them (AA-034 test
    (ii)); this also covers G^A_yy = G^A_xx (WP-05a Sec. 6.5)."""
    offsets = [(3e-3, 4e-3), (-4e-3, 3e-3), (5e-3, 0.0), (0.0, -5e-3)]
    rhos = [greens.lateral_distance(x, y, 0.0, 0.0) for x, y in offsets]
    assert rhos == [0.005] * 4
    st = make_stack(HS)
    for kind in ("g", "k"):
        vals = [KERNEL[kind](st, OMEGA, r, 0.2e-3, -0.1e-3).value for r in rhos]
        assert all(v == vals[0] for v in vals), (kind, vals)


# ========================================================= 6.2 closed-form limits

HOM_K0RHOS = (1e-6, 1e-3, 0.1, 1.0, 10.0, 100.0, 600.0)
HOM_PAIRS = ((0.2 * MM, 0.2 * MM), (0.0, 0.0), (0.7 * MM, 0.2 * MM), (-0.3 * MM, 0.6 * MM))
HOM_CASES = [(m, n, kr, z, zp) for m in HOM_MEDIA for n in (1, 2, 3) for z, zp in HOM_PAIRS
             for kr in HOM_K0RHOS + ((0.0,) if z != zp else ())]
HOM_IDS = [f"{m}-N{n}-z{z / MM:g}-zp{zp / MM:g}-k0rho{kr:g}" for m, n, kr, z, zp in HOM_CASES]


@pytest.mark.parametrize("medium,n,k0rho,z,zp", HOM_CASES, ids=HOM_IDS)
def test_AA_052_homogeneous(medium, n, k0rho, z, zp):
    """All layers identical (N = 1, 2, 3): G^A_xx = mu_r e^{-jkr}/(4 pi r); D23 rung 5 and
    true error <= E_S (Q167)."""
    hom_check("test_AA_052_homogeneous", "g", medium, n, k0rho, z, zp, True)


@pytest.mark.parametrize("medium,n,k0rho,z,zp", HOM_CASES, ids=HOM_IDS)
def test_AA_056_homogeneous(medium, n, k0rho, z, zp):
    """All layers identical (N = 1, 2, 3): K^Phi = e^{-jkr}/(4 pi eps_r r); D23 rung 5;
    error/E_S logged only (Q167)."""
    hom_check("test_AA_056_homogeneous", "k", medium, n, k0rho, z, zp, False)


PEC_MEDIA = {"e1": (1.0, 1.0), "e2.2": (2.2, 1.0), "e4l": (4 - 0.4j, 1.0), "e4m2": (4.0, 2.0)}
PEC_CASES = [(m, kr, z, zp, 0.0) for m in PEC_MEDIA for zp in (0.1 * MM, 1.0 * MM)
             for z in (zp, zp + 0.3 * MM, 3.0 * MM)
             for kr in HOM_K0RHOS + ((0.0,) if z != zp else ())]
# One case with the pec plane at z_1 = -0.5 mm (spec review note 4): the image point
# 2 z_1 - z' then differs from z_1 - z'.
PEC_CASES += [("e2.2", kr, 0.4 * MM, 0.1 * MM, -0.5 * MM) for kr in (0.1, 10.0)]
PEC_IDS = [f"{m}-z{z / MM:g}-zp{zp / MM:g}-k0rho{kr:g}" + (f"-z1{z1 / MM:g}" if z1 else "")
           for m, kr, z, zp, z1 in PEC_CASES]


def pec_stack(medium, z1=0.0):
    eps, mu = PEC_MEDIA[medium]
    return make_stack((((eps, mu),), (), "pec", z1))


def pec_check(test, kind, medium, k0rho, z, zp, z1, assert_es):
    eps, mu = PEC_MEDIA[medium]
    rho = k0rho / K0
    res = KERNEL[kind](pec_stack(medium, z1), OMEGA, rho, z, zp)
    ref = image_oracle(kind, eps, mu, rho, z, zp, z1)
    case = f"{kind}-pec-{medium}-k0rho{k0rho:g}-z{z / MM:g}-zp{zp / MM:g}-z1{z1 / MM:g}"
    check_closed(test, case, kind, res, ref, k0rho, abs(z - zp), rho, assert_es)


@pytest.mark.parametrize("medium,k0rho,z,zp,z1", PEC_CASES, ids=PEC_IDS)
def test_AA_052_pec_image(medium, k0rho, z, zp, z1):
    """One medium on pec at z_1 (0, and -0.5 mm in one case): G^A_xx = mu_r (e^{-jkR}/R -
    e^{-jkR_i}/R_i)/(4 pi), image point 2 z_1 - z'; D23 rung 5 and true error <= E_S
    (Q167)."""
    pec_check("test_AA_052_pec_image", "g", medium, k0rho, z, zp, z1, True)


@pytest.mark.parametrize("medium,k0rho,z,zp,z1", PEC_CASES, ids=PEC_IDS)
def test_AA_056_pec_image(medium, k0rho, z, zp, z1):
    """One medium on pec at z_1 (0, and -0.5 mm in one case): K^Phi = (e^{-jkR}/R -
    e^{-jkR_i}/R_i)/(4 pi eps_r), image point 2 z_1 - z'; D23 rung 5; error/E_S logged only
    (Q167)."""
    pec_check("test_AA_056_pec_image", "k", medium, k0rho, z, zp, z1, False)


# Two layers on pec (the SP stack of tests/rung6): the level on the pec plane (Q176).
PEC_PLANE_STACK = (((4.34 * (1 - 0.02j), 1.0), (1.0, 1.0)), (0.0,), "pec", -0.8 * MM)


@pytest.mark.parametrize("kind", ["g", "k"])
def test_AA_052_AA_056_pec_plane_zero(kind):
    """z = z' on the pec plane of a two-layer stack, rho = 1 mm: G^A_xx and K^Phi are 0
    (V_i = 0 there, Q176; driver Sec. 6 row "z or z' on a `pec` plane")."""
    assert KERNEL[kind](make_stack(PEC_PLANE_STACK), OMEGA, 1.0 * MM, -0.8 * MM,
                        -0.8 * MM).value == 0


RETRY_EPS = 1 - 100j
RETRY_STACK = (((RETRY_EPS, 1.0),), (), "halfspace", None)


def retry_check(test, kind):
    st = make_stack(RETRY_STACK)
    rho = 1e-2 / K0
    res = KERNEL[kind](st, OMEGA, rho, 30 * MM, 0.0)
    assert res.retried and res.g_t == sommerfeld.G_T
    assert res.settings == {"retry": True}
    ref = homogeneous_oracle(kind, RETRY_EPS, 1.0, rho, 30 * MM, 0.0)
    check_closed(test, f"{kind}-retry", kind, res, ref, 1e-2, 30 * MM, rho, False)
    with pytest.raises(sommerfeld.TailResidualError):
        KERNEL[kind](st, OMEGA, rho, 30 * MM, 0.0, c_retry=1.0)
    r3 = KERNEL[kind](st, OMEGA, rho, 3 * MM, 0.0)
    assert r3.settings == {"retry": True}
    assert not r3.retried and r3.g_t == 1.0


def test_AA_052_retry():
    """eps_r = 1 - 100j, z' = 0, z = 30 mm, k0 rho = 1e-2 (D25): `retried`, settings
    {"retry": True}, D23 rung 5; c_retry = 1 raises TailResidualError; z = 3 mm does not
    retry."""
    retry_check("test_AA_052_retry", "g")


def test_AA_056_retry():
    """As `test_AA_052_retry` for K^Phi."""
    retry_check("test_AA_056_retry", "k")


UNIAXIAL = [tl.Stack([tl.Layer(-4.0, 2.0, 1.0, 1.0)], []),
            tl.Stack([tl.Layer(1.0, 1.0, 1.0, 1.0), tl.Layer(1.0, 1.0, -2.0, 1.0)], [0.0])]
"""A layer in which nothing decays: Re sqrt(eps_t/eps_z) or Re sqrt(mu_t/mu_z) = 0 (WP-08t)."""


@pytest.mark.parametrize("which", [0, 1], ids=["eps", "mu"])
def test_AA_052_uniaxial(which, counted):
    """A layer in which nothing decays raises a ValueError that names it; no kernel call. Uniaxial
    layers as such are accepted (D182; tests/rung6/test_uniaxial.py)."""
    with pytest.raises(ValueError, match=f"^layer {which + 1} .*nothing decays"):
        greens.g_a_xx(UNIAXIAL[which], OMEGA, 1e-3, 0.2e-3, 0.1e-3)
    assert counted["g"].calls == 0 and counted["k"].calls == 0


@pytest.mark.parametrize("which", [0, 1], ids=["eps", "mu"])
def test_AA_056_uniaxial(which, counted):
    """As `test_AA_052_uniaxial` for K^Phi."""
    with pytest.raises(ValueError, match=f"^layer {which + 1} .*nothing decays"):
        greens.k_phi(UNIAXIAL[which], OMEGA, 1e-3, 0.2e-3, 0.1e-3)
    assert counted["g"].calls == 0 and counted["k"].calls == 0


TOP_PEC = tl.Stack([layer(1.0)], [], "halfspace", "pec", z_top=1e-3)
BAD_Z = [math.nan, math.inf, -math.inf, True, 0.1e-3 + 0j, "0.1e-3", None]
ARG_CASES = (
    [("stack", s) for s in ("stack", None, [layer(1.0)], layer(1.0))]
    + [("omega", w) for w in (True, 0, 0.0, -OMEGA, math.nan, math.inf, Decimal("NaN"),
                             1j, "1e10")]
    + [("z", v) for v in BAD_Z] + [("zp", v) for v in BAD_Z]
    + [("z_above_pec", 2e-3), ("zp_above_pec", 2e-3), ("rho0_same_z", 0.0),
       ("zeta_overflow", (1e308, -1e308))])
ARG_IDS = [f"{name}-{v!r}" for name, v in ARG_CASES]


def arg_call(kind, name, value):
    args = {"stack": make_stack(HS), "omega": OMEGA, "rho": 1e-3, "z": 0.2e-3, "zp": 0.1e-3}
    if name in ("stack", "omega", "z", "zp"):
        args[name] = value
    elif name in ("z_above_pec", "zp_above_pec"):
        args["stack"] = TOP_PEC
        args[name[:-10]] = value
    elif name == "zeta_overflow":
        args["z"], args["zp"] = value
    else:
        args["rho"] = value
        args["z"] = args["zp"]
    KERNEL[kind](args["stack"], args["omega"], args["rho"], args["z"], args["zp"])


def argument_check(kind, name, value, counted):
    with pytest.raises(ValueError) as info:
        arg_call(kind, name, value)
    if name == "zeta_overflow":  # greens' own message naming z and z', not s0's "zeta"
        assert "z = 1e+308" in str(info.value) and "zp = -1e+308" in str(info.value)
    assert counted["g"].calls == 0 and counted["k"].calls == 0


def decimal_omega(kind, counted):
    """A valid `Decimal` omega is checked and the checked float reaches the kernel: same
    result as the float omega, no TypeError (Sec. 4a, review [R])."""
    st = make_stack(HS)
    res = KERNEL[kind](st, Decimal(repr(OMEGA)), 1.0 / K0, 0.2e-3, 0.1e-3)
    assert counted[kind].calls > 0
    ref = KERNEL[kind](st, OMEGA, 1.0 / K0, 0.2e-3, 0.1e-3)
    assert res.value == ref.value and res.error == ref.error


@pytest.mark.parametrize("name,value", ARG_CASES, ids=ARG_IDS)
def test_AA_052_argument_checks(name, value, counted):
    """Not a Stack; omega a bool, 0, < 0, nan, inf, Decimal('NaN'), a complex, a string; z or
    z' nan, +-inf, a bool, a complex, a string, None; z or z' above a top pec plane; rho = 0
    with z = z' (D26); z = 1e308, z' = -1e308 in a half-space stack (|z - z'| overflows,
    code review nit 4): ValueError (never TypeError) with 0 kernel calls (Sec. 4a)."""
    argument_check("g", name, value, counted)


@pytest.mark.parametrize("name,value", ARG_CASES, ids=ARG_IDS)
def test_AA_056_argument_checks(name, value, counted):
    """As `test_AA_052_argument_checks` for K^Phi."""
    argument_check("k", name, value, counted)


def test_AA_052_argument_checks_decimal(counted):
    """omega a valid `Decimal`: no TypeError, the same result as the float (Sec. 4a)."""
    decimal_omega("g", counted)


def test_AA_056_argument_checks_decimal(counted):
    """As `test_AA_052_argument_checks_decimal` for K^Phi."""
    decimal_omega("k", counted)


def passthrough(kind):
    """Non-default accuracy settings reach s0 and its S0Result comes back unchanged (WP-05a
    Sec. 4; spec review must 1, 2): every field equals that of a direct s0 call on the same
    spectral kernel with the same settings (exact equality), and `settings` records them.
    The values are test inputs, not settings: a = 1.2 x the default, c_h = 3, c_retry = 1e5,
    path tau = tail tau = 1e-13."""
    st = make_stack(HS)
    z, zp, rho = 0.2 * MM, -0.1 * MM, 1.0 / K0
    default = KERNEL[kind](st, OMEGA, rho, z, zp)
    opts = {"a": 1.2 * default.a, "c_h": 3.0, "c_retry": 1.0e5,
            "path_options": {"tau": 1.0e-13}, "tail_options": {"tau": 1.0e-13}}
    res = KERNEL[kind](st, OMEGA, rho, z, zp, **opts)
    direct = sommerfeld.s0(spectral(kind, st, OMEGA, z, zp), st, OMEGA, rho, abs(z - zp),
                           retry=True, **opts)
    for fld in dataclasses.fields(sommerfeld.S0Result):
        assert getattr(res, fld.name) == getattr(direct, fld.name), fld.name
    assert res.settings == {"retry": True, "a": opts["a"], "c_h": 3.0, "c_retry": 1.0e5}
    assert res.path.settings == {"c_h": 3.0, "tau": 1.0e-13}
    assert res.tail.settings == {"tau": 1.0e-13}
    assert res.a != default.a


def test_AA_052_passthrough():
    """G^A_xx with non-default a, c_h, c_retry, path_options, tail_options: equal to the direct
    s0 call in every field; settings recorded."""
    passthrough("g")


def test_AA_056_passthrough():
    """As `test_AA_052_passthrough` for K^Phi."""
    passthrough("k")


# ================================================ 6.3 independent mpmath references (D32)

OMEGA5 = 2.0 * math.pi * 5.0e9
K05 = OMEGA5 * math.sqrt(tl.MU_0 * tl.EPS_0)
D32_CASES = {"low_loss": (3.66 * (1 - 0.02j), 0.508 * MM), "lossy": (4 - 1j, 1.0 * MM),
             "air": (1.0, 0.508 * MM)}
D32_RHOS = (1 * MM, 10 * MM)
REVIEW_VALUES = {  # review of rung 5, item 1, low-loss point (WP-05a Sec. 6.3)
    ("g", 1 * MM): 24.00970134773 - 0.01769674792j,
    ("k", 1 * MM): 6.095746249365 + 0.163742626170j,
    ("g", 10 * MM): 0.0576984032000 - 0.0141619047579j,
    ("k", 10 * MM): -0.00682751774972 + 0.0210918344988j,
}
REF_A_REL = 1.0e-12
"""Reference check (a): eps_r = 1 against the pec-image closed form (WP-05a Sec. 6.3)."""
REF_B_REL = 1.0e-10
"""Reference check (b): the printed digits of the rung 5 oracle review (WP-05a Sec. 6.3)."""


def slab_stack(case):
    eps, d = D32_CASES[case]
    return make_stack((((eps, 1.0), (1.0, 1.0)), (d,), "pec", 0.0))


@functools.lru_cache(maxsize=None)
def d32_run(kind, case, rho):
    d = D32_CASES[case][1]
    return KERNEL[kind](slab_stack(case), OMEGA5, rho, d, d)


@functools.lru_cache(maxsize=None)
def d32_reference(kind, case, rho):
    eps, d = D32_CASES[case]
    return greens_refs.s0_reference(kind, OMEGA5, eps, d, rho, d32_run(kind, case, rho).a)


def d32_check(test, kind, case, rho):
    res = d32_run(kind, case, rho)
    ref, i_ref, s_ref = d32_reference(kind, case, rho)
    err = abs(res.value - ref)
    t = tol(res, ref)
    log(test, f"{kind}-{case}-rho{rho / MM:g}mm", res, kind=kind, k0rho=K05 * rho,
        zeta_over_rho=0.0, err=err, tol=t, err_tol=ratio(err, t),
        err_es=ratio(err, res.error), err_n=ratio(err, res.scale),
        n_limited=RUNG5_N * res.scale > RUNG5_REL * abs(ref), err_rel=ratio(err, abs(ref)),
        info=err <= INFO_REL * abs(ref),
        path_err=abs(res.path.integral - i_ref), tail_err=abs(res.tail.integral - s_ref),
        tail_E=res.tail.error)
    print(f"{test} {kind} {case} rho={rho}: value {res.value!r}, reference {ref!r}, "
          f"err/|ref| {ratio(err, abs(ref)):.2e} (INFO_REL {INFO_REL:g}), err/E_S "
          f"{ratio(err, res.error):.3f}")
    assert err <= t, (case, err, t)
    # K^Phi too: driver Sec. 8.2 references paragraph applies (Q167: closed forms only), 2026-12-01
    assert err <= res.error, (case, err, res.error)


@slow
@pytest.mark.parametrize("rho", D32_RHOS, ids=["1mm", "10mm"])
def test_AA_052_mpmath_low_loss(rho):
    """Low-loss operating point (D32): 5 GHz, d = 0.508 mm, eps_r = 3.66 (1 - 0.02j) on pec,
    z = z' = d: D23 rung 5 and error <= E_S; err/|ref| against INFO_REL logged."""
    d32_check("test_AA_052_mpmath_low_loss", "g", "low_loss", rho)


@slow
@pytest.mark.parametrize("rho", D32_RHOS, ids=["1mm", "10mm"])
def test_AA_056_mpmath_low_loss(rho):
    """As `test_AA_052_mpmath_low_loss` for K^Phi."""
    d32_check("test_AA_056_mpmath_low_loss", "k", "low_loss", rho)


@slow
@pytest.mark.parametrize("rho", D32_RHOS, ids=["1mm", "10mm"])
def test_AA_052_mpmath_lossy(rho):
    """One lossy slab (Q165): d = 1 mm, eps_r = 4 - 1j, 5 GHz, z = z' = d; as the low-loss
    test."""
    d32_check("test_AA_052_mpmath_lossy", "g", "lossy", rho)


@slow
@pytest.mark.parametrize("rho", D32_RHOS, ids=["1mm", "10mm"])
def test_AA_056_mpmath_lossy(rho):
    """As `test_AA_052_mpmath_lossy` for K^Phi."""
    d32_check("test_AA_056_mpmath_lossy", "k", "lossy", rho)


def reference_check_air(kind, rho):
    """Reference check (a): with eps_r = 1 the reference reproduces the pec-image closed form
    at z = z' = d to rel REF_A_REL."""
    d = D32_CASES["air"][1]
    ref = d32_reference(kind, "air", rho)[0]
    exact = image_oracle(kind, 1.0, 1.0, rho, d, d, k0=K05)
    rel = abs(ref - exact) / abs(exact)
    print(f"reference check (a) {kind}: rel {rel:.2e}")
    assert rel <= REF_A_REL, (kind, rel)


@slow
def test_AA_052_reference_check_air():
    """Reference check (a) for G^A_xx: with eps_r = 1 the reference reproduces the pec-image
    closed form at z = z' = d to rel 1e-12 (Q165; AA-052 test (ii)); path independence with
    height k0/4 printed once."""
    rho = 1 * MM
    reference_check_air("g", rho)
    eps, d0 = D32_CASES["low_loss"]
    g, _ = greens_refs.slab_kernels(OMEGA5, eps, d0)
    a = d32_run("g", "low_loss", rho).a
    i2 = greens_refs.path_reference(g, rho, a, K05 / 2)
    i4 = greens_refs.path_reference(g, rho, a, K05 / 4)
    print(f"path independence (height k0/2 vs k0/4), low loss, rho = 1 mm: "
          f"{abs(i2 - i4) / abs(i2):.2e} relative")


@slow
def test_AA_056_reference_check_air():
    """Reference check (a) for K^Phi: as `test_AA_052_reference_check_air`, without the path
    independence print (code review nit 2)."""
    reference_check_air("k", 1 * MM)


@slow
@pytest.mark.parametrize("kind,rho", list(REVIEW_VALUES), ids=["g1", "k1", "g10", "k10"])
def test_AA_052_reference_check(kind, rho):
    """Reference check (b): at the low-loss point the reference reproduces the rung 5 oracle
    review's printed values to rel 1e-10 (Q165)."""
    ref = d32_reference(kind, "low_loss", rho)[0]
    want = REVIEW_VALUES[(kind, rho)]
    rel = abs(ref - want) / abs(want)
    print(f"reference check (b) {kind} rho={rho}: {ref!r} vs {want!r}, rel {rel:.2e}")
    assert rel <= REF_B_REL, (kind, rho, rel)


# ================================== 6.4, 6.5 stacks (10 GHz; heights in mm, z = 0 on top)


def slab(d):
    return (((2.2, 1.0), (1.0, 1.0)), (0.0,), "pec", -d)


def l3(mu_mid):
    return (((10 - 0.1j, 1.0), (2.2, mu_mid), (1.0, 1.0)), (-0.5 * MM, 0.0), "pec", -0.8 * MM)


STACKS = {"HS": HS, "S0.1": slab(0.1 * MM), "S0.508": slab(0.508 * MM), "S5": slab(5 * MM),
          "L3": l3(1.0), "L3m2": l3(2.0)}


def _geometry(name):
    """(z, z') of the four geometries of Sec. 6.4: on an interface, inside a layer (both
    z = z'), same layer and different layers (z != z')."""
    if name == "HS":
        return {"on": (0.0, 0.0), "in": (-0.2 * MM, -0.2 * MM),
                "same": (-0.1 * MM, -0.4 * MM), "diff": (0.2 * MM, -0.3 * MM)}
    if name.startswith("S"):
        d = -STACKS[name][3]
        return {"on": (0.0, 0.0), "in": (-d / 2, -d / 2), "same": (-d / 4, -3 * d / 4),
                "diff": (0.2 * MM, -d / 2)}
    return {"on": (-0.5 * MM, -0.5 * MM), "in": (-0.65 * MM, -0.65 * MM),
            "same": (-0.1 * MM, -0.4 * MM), "diff": (0.3 * MM, -0.65 * MM)}


GEOM = {name: _geometry(name) for name in STACKS}


@functools.lru_cache(maxsize=None)
def run(kind, spec, k0rho, z, zp):
    return KERNEL[kind](make_stack(spec), OMEGA, k0rho / K0, z, zp)


def k_s_of(spec):
    """k_s = k0 n_max of driver step 2 (isotropic layers: n_max^2 = max Re(eps mu))."""
    return K0 * math.sqrt(max((complex(e) * complex(m)).real for e, m in spec[0]))


def large_krho_constant(kind, spec, z):
    """C of spectral-kernels.md Sec. 6.2 for z = z' (zeta = 0): interface row if z is an
    interface height, else the inside-one-layer row."""
    st = make_stack(spec)
    n = st.layer_of(z)
    eps, mu = spec[0][n - 1]
    if z in spec[1]:
        eps_b, mu_b = spec[0][n - 2]
        return mu * mu_b / (mu + mu_b) if kind == "g" else 1 / (eps + eps_b)
    return mu / 2 if kind == "g" else 1 / (2 * eps)


TAIL_K0RHOS = (1e-6, 1e-3, 1.0)
TAIL_CASES = [(s, g, kind) for s in STACKS for g in ("on", "in", "same", "diff")
              for kind in ("g", "k")]
TAIL_IDS = [f"{s}-{g}-{kind}" for s, g, kind in TAIL_CASES]


def halved_check(test, name, geom, kind):
    spec = STACKS[name]
    z, zp = GEOM[name][geom]
    zeta = abs(z - zp)
    k_s = k_s_of(spec)
    f = spectral(kind, make_stack(spec), OMEGA, z, zp)
    for k0rho in TAIL_K0RHOS:
        rho = k0rho / K0
        res = run(kind, spec, k0rho, z, zp)
        t = res.tail
        if t.mode == "direct":
            ref = tail_refs.halved_panel_integral(f, rho, res.a, res.a + sommerfeld.C_CUT / zeta,
                                                  k_s, zeta)
            diff = abs(t.integral - ref)
        else:
            bp = t.break_points
            ivals = [(res.a, bp[0])] + list(zip(bp[:-1], bp[1:]))
            parts = [t.bridge] + [s - p for s, p in
                                  zip(t.partial_sums, (t.bridge,) + t.partial_sums[:-1])]
            diff = 0.0
            for (lo, hi), part in zip(ivals, parts):
                diff += abs(part - tail_refs.halved_panel_integral(f, rho, lo, hi, k_s, zeta))
        log(test, f"{name}-{geom}-{kind}-k0rho{k0rho:g}", res, kind=kind, k0rho=k0rho,
            zeta_over_rho=zeta / rho, diff_t=ratio(diff, t.scale),
            err_tol=ratio(diff, HALVED_T * t.scale))
        assert diff <= HALVED_T * t.scale, (name, geom, kind, k0rho, diff / t.scale)


@pytest.mark.parametrize("name,geom", [(s, g) for s, g, k in TAIL_CASES if k == "g"],
                         ids=[i[:-2] for i in TAIL_IDS if i.endswith("-g")])
def test_AA_052_tail_halved(name, geom):
    """Every tail piece of the s0 call against 32-point panels with c_z = 2, each halved
    (driver Sec. 8.3 (i), D16): summed difference <= HALVED_T T."""
    halved_check("test_AA_052_tail_halved", name, geom, "g")


@pytest.mark.parametrize("name,geom", [(s, g) for s, g, k in TAIL_CASES if k == "k"],
                         ids=[i[:-2] for i in TAIL_IDS if i.endswith("-k")])
def test_AA_056_tail_halved(name, geom):
    """As `test_AA_052_tail_halved` for K^Phi."""
    halved_check("test_AA_056_tail_halved", name, geom, "k")


REF_HALF_PERIODS = 200
"""D85 subset: z != z' only where (90/zeta)/q <= 200 half-periods, q = pi/rho.

Decision: D85
"""
REF_ZETA0_MAX = 10.0
"""D85 subset: z = z' for k0 rho <= 10.

Decision: D85
"""


def in_d85_subset(zeta, k0rho):
    rho = k0rho / K0
    if zeta > 0:
        return (tail_refs.QUAD_END / zeta) / (math.pi / rho) <= REF_HALF_PERIODS
    return k0rho <= REF_ZETA0_MAX


REF_CASES = [(s, g, kr) for s in STACKS for g in ("on", "in", "same", "diff")
             for kr in TAIL_K0RHOS
             if in_d85_subset(abs(GEOM[s][g][0] - GEOM[s][g][1]), kr)]
REF_IDS = [f"{s}-{g}-k0rho{kr:g}" for s, g, kr in REF_CASES]


def tail_reference_check(test, name, geom, kind, k0rho):
    spec = STACKS[name]
    z, zp = GEOM[name][geom]
    zeta = abs(z - zp)
    rho = k0rho / K0
    res = run(kind, spec, k0rho, z, zp)
    f = spectral(kind, make_stack(spec), OMEGA, z, zp)
    if zeta > 0:
        ref, agree, absval = tail_refs.quad_reference(f, rho, res.a, zeta)
        assert agree <= tail_refs.QUAD_AGREE, (name, geom, kind, k0rho, agree)
        assert agree * absval <= tail_refs.QUAD_AGREE_T * res.tail.scale, (agree * absval,)
    else:
        ref = tail_refs.zeta0_reference(f, large_krho_constant(kind, spec, z), rho, res.a)
    err = abs(res.tail.integral - ref)
    log(test, f"{name}-{geom}-{kind}-k0rho{k0rho:g}", res, kind=kind, k0rho=k0rho,
        zeta_over_rho=zeta / rho, err=err, E_t=res.tail.error,
        err_tol=ratio(err, res.tail.error), err_t=ratio(err, res.tail.scale))
    assert err <= res.tail.error, (name, geom, kind, k0rho, err, res.tail.error)


@slow
@pytest.mark.parametrize("name,geom,k0rho", REF_CASES, ids=REF_IDS)
def test_AA_052_tail_reference(name, geom, k0rho):
    """The tail S of the s0 call against a reference that does not use the procedure (driver
    Sec. 8.3 (ii), D86): z != z' quad_reference to a + 90/zeta, z = z' zeta0_reference with C
    of spectral-kernels.md Sec. 6.2; true error <= E_t (D85 subset)."""
    tail_reference_check("test_AA_052_tail_reference", name, geom, "g", k0rho)


@slow
@pytest.mark.parametrize("name,geom,k0rho", REF_CASES, ids=REF_IDS)
def test_AA_056_tail_reference(name, geom, k0rho):
    """As `test_AA_052_tail_reference` for K^Phi."""
    tail_reference_check("test_AA_056_tail_reference", name, geom, "k", k0rho)


# ========================================================================= 6.5 identities

ID_K0RHOS = (1e-3, 1.0, 30.0)


def recip_check(test, kind, name, geom):
    spec = STACKS[name]
    z, zp = GEOM[name][geom]
    for k0rho in ID_K0RHOS:
        check_identity(test, f"{name}-{geom}-{kind}-k0rho{k0rho:g}", kind,
                       run(kind, spec, k0rho, z, zp), run(kind, spec, k0rho, zp, z), k0rho)


RECIP_CASES = [(s, g) for s in STACKS for g in ("same", "diff")]
RECIP_IDS = [f"{s}-{g}" for s, g in RECIP_CASES]


@pytest.mark.parametrize("name,geom", RECIP_CASES, ids=RECIP_IDS)
def test_AA_052_reciprocity(name, geom):
    """G^A_xx(rho; z|z') against G^A_xx(rho; z'|z), z != z' in the same and in different
    layers; |difference| <= E_S,1 + E_S,2 + RUNG5_N max(N_1, N_2)."""
    recip_check("test_AA_052_reciprocity", "g", name, geom)


@pytest.mark.parametrize("name,geom", RECIP_CASES, ids=RECIP_IDS)
def test_AA_056_reciprocity(name, geom):
    """As `test_AA_052_reciprocity` for K^Phi."""
    recip_check("test_AA_056_reciprocity", "k", name, geom)


def split_spec(spec, n, avoid):
    """The stack `spec` with layer n (0-based) split in two identical layers at a height in
    its interior that is not in `avoid`."""
    layers, interfaces, bottom, z_bottom = spec
    heights = ([z_bottom if bottom == "pec" else -math.inf] + list(interfaces) + [math.inf])
    lo, hi = heights[n], heights[n + 1]
    if math.isinf(lo):
        h = hi - 0.45 * MM
    elif math.isinf(hi):
        h = lo + 0.45 * MM
    else:
        h = lo + (hi - lo) * 0.45
    assert lo < h < hi and h not in avoid
    new_layers = layers[:n] + (layers[n],) + layers[n:]
    new_interfaces = tuple(sorted(interfaces + (h,)))
    return (new_layers, new_interfaces, bottom, z_bottom), h


SPLIT_CASES = [(s, n) for s in STACKS for n in range(len(STACKS[s][0]))]
SPLIT_IDS = [f"{s}-layer{n + 1}" for s, n in SPLIT_CASES]


def split_check(test, kind, name, n):
    spec = STACKS[name]
    z, zp = GEOM[name]["diff"]
    split, h = split_spec(spec, n, (z, zp))
    for k0rho in ID_K0RHOS:
        check_identity(test, f"{name}-layer{n + 1}-at{h / MM:g}mm-{kind}-k0rho{k0rho:g}", kind,
                       run(kind, spec, k0rho, z, zp), run(kind, split, k0rho, z, zp), k0rho)


@pytest.mark.parametrize("name,n", SPLIT_CASES, ids=SPLIT_IDS)
def test_AA_052_layer_split(name, n):
    """Each stack against the same stack with layer n split in two identical layers (z, z' in
    different layers; every layer split once: the layer of z, of z' and any other)."""
    split_check("test_AA_052_layer_split", "g", name, n)


@pytest.mark.parametrize("name,n", SPLIT_CASES, ids=SPLIT_IDS)
def test_AA_056_layer_split(name, n):
    """As `test_AA_052_layer_split` for K^Phi."""
    split_check("test_AA_056_layer_split", "k", name, n)


def _continuity_cases():
    """Per interface z_i: z' in the layer below, z' = z_i, and for the three-layer stacks
    (L3, L3m2) z' in the third layer, the one not adjacent to z_i (code review nit 6)."""
    out = []
    for name, spec in STACKS.items():
        layers, interfaces, bottom, z_bottom = spec
        heights = [z_bottom if bottom == "pec" else -math.inf] + list(interfaces)
        for i, z_i in enumerate(interfaces):
            below = z_i - heights[i]
            out.append((name, z_i, z_i - min(0.2 * MM, below / 2)))
            out.append((name, z_i, z_i))
            if len(layers) == 3:
                j = 2 if i == 0 else 0  # the layer adjacent to neither side of z_i
                bounds = heights + [math.inf]
                lo, hi = bounds[j], bounds[j + 1]
                out.append((name, z_i, lo + 0.3 * MM if math.isinf(hi) else (lo + hi) / 2))
    return out


CONT_CASES = _continuity_cases()
CONT_IDS = [f"{s}-zi{zi / MM:g}-zp{zp / MM:g}" for s, zi, zp in CONT_CASES]


def cont_check(test, kind, name, z_i, zp):
    spec = STACKS[name]
    below = math.nextafter(z_i, -math.inf)
    st = make_stack(spec)
    assert st.layer_of(below) == st.layer_of(z_i) - 1
    for k0rho in ID_K0RHOS:
        check_identity(test, f"{name}-zi{z_i / MM:g}-zp{zp / MM:g}-{kind}-k0rho{k0rho:g}", kind,
                       run(kind, spec, k0rho, z_i, zp), run(kind, spec, k0rho, below, zp),
                       k0rho)


@pytest.mark.parametrize("name,z_i,zp", CONT_CASES, ids=CONT_IDS)
def test_AA_052_continuity(name, z_i, zp):
    """z on every interface z_i that is not a pec plane (layer above, D4) against
    z = nextafter(z_i, -inf) (layer below), z' fixed in the layer below, z' = z_i, and (L3,
    L3m2) z' in the third layer."""
    cont_check("test_AA_052_continuity", "g", name, z_i, zp)


@pytest.mark.parametrize("name,z_i,zp", CONT_CASES, ids=CONT_IDS)
def test_AA_056_continuity(name, z_i, zp):
    """As `test_AA_052_continuity` for K^Phi."""
    cont_check("test_AA_056_continuity", "k", name, z_i, zp)
