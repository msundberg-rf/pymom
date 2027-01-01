"""Rung 6, WP-06a: regular part F at z = z' and static parts (AD-145, AD-146, AD-147).

Oracles and tolerances: WP-06a Sec. 6, driver Sec. 8.5,
the register entries AD-145, AD-146, AD-147. Frequencies 1 and 5 GHz; k0 = omega
sqrt(mu0 eps0) with `tl.MU_0`, `tl.EPS_0` in every oracle (WP-05a Sec. 10 item 1).
Tolerance "D23": |value - oracle| <= max(RUNG5_REL |oracle|, RUNG5_N N) with the returned N.

Every accuracy test prints one line "R6LOG {json}" per checked value (run with -s); the
session note's numbers are read from them. The mpmath reference of Sec. 6.5 runs only with
PYMOM_SLOW_TAIL_REFS=1 (Q166; `make slow-refs`).
"""

import functools
import json
import math
import os

import mpmath
import pytest

from pymom import greens, kernels, sommerfeld, tl

RUNG5_REL = 1.0e-8
"""D23 rung 5 test tolerance, relative part (driver Sec. 7; the kernels are the rung 3 kernels
through `greens`, WP-06a Sec. 6).

Decision: D23
"""
RUNG5_N = 1.0e-11
"""D23 rung 5 test tolerance, scale part c_N (driver Sec. 7).

Decision: D23
"""
AD145_REL = 1.0e-8
"""AD-145 register tolerance: rel 1e-8 (of the full kernel for rho > 0 in the split identity;
of |F(0)| at rho = 0 and in the continuity check)."""
ZERO_REL = 1.0e-10
"""F(0) against a closed form: |error| <= max(ZERO_REL |oracle|, ZERO_ES E_S) (driver
Sec. 8.5, RV2; WP-06a Sec. 6.1)."""
ZERO_ES = 2.0
"""Factor of E_S in the rho = 0 tolerance (driver Sec. 8.5; WP-06a Sec. 6.1)."""
STATIC_REL = 1.0e-3
"""AD-146, AD-147 register tolerance of the static constant: rel 1e-3."""
CONT_R = 1.0e-6
"""Continuity check: r = CONT_R free-space wavelengths (Q171; AD-145, driver Sec. 8.5)."""
STATIC_RHO = 1.0e-4
"""Static constant check: rho = STATIC_RHO free-space wavelengths (AD-146, AD-147)."""
ORACLE_DPS = 30
"""Working precision of the closed-form oracles, digits (as tests/rung5; a writer's choice)."""
REF_DPS = 50
"""Working precision of the Sec. 6.5 mpmath reference: at least 50 digits (WP-06a Sec. 6.5)."""
EPS_MACH = 2.0**-52

MM = 1.0e-3
UM = 1.0e-6
FREQS = (1.0e9, 5.0e9)
OMEGAS = tuple(2.0 * math.pi * f for f in FREQS)
OMEGA1, OMEGA5 = OMEGAS
FREQ_IDS = ("1GHz", "5GHz")


def k0_of(omega):
    return omega * math.sqrt(tl.MU_0 * tl.EPS_0)


def lambda0(omega):
    return 2.0 * math.pi / k0_of(omega)


SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"
slow = pytest.mark.skipif(not SLOW_REFS, reason="mpmath reference: runs only with "
                          "PYMOM_SLOW_TAIL_REFS=1 (Q166; make slow-refs)")

REGULAR = {"g": greens.regular_g_a_xx, "k": greens.regular_k_phi}
STATIC = {"g": greens.static_part_a, "k": greens.static_part_phi}
FULL = {"g": greens.g_a_xx, "k": greens.k_phi}
SPECTRAL = {"g": "g_a_vv_spectral", "k": "k_phi_spectral"}


# =========================================================================== helpers


def layer(eps, mu=1.0):
    return tl.Layer(eps, eps, mu, mu)


@functools.lru_cache(maxsize=None)
def make_stack(spec):
    """A `tl.Stack` from a hashable spec (layers ((eps, mu), ...), interfaces, bottom,
    z_bottom, top, z_top)."""
    layers, interfaces, bottom, z_bottom, top, z_top = spec
    return tl.Stack([layer(e, m) for e, m in layers], interfaces, bottom, top,
                    z_bottom=z_bottom, z_top=z_top)


def homog(eps, mu=1.0):
    return (((eps, mu),), (), "halfspace", None, "halfspace", None)


def on_pec(eps, mu=1.0):
    """Half-space eps, mu on a `pec` plane at z = 0."""
    return (((eps, mu),), (), "pec", 0.0, "halfspace", None)


# The stacks of WP-06a Sec. 6 (bottom first).
SP = (((4.34 * (1 - 0.02j), 1.0), (1.0, 1.0)), (0.0,), "pec", -0.8 * MM, "halfspace", None)
HS = (((3.66, 1.0), (1.0, 1.0)), (0.0,), "halfspace", None, "halfspace", None)
L3 = (((10.0, 1.0), (3.66 * (1 - 0.02j), 1.0), (1.0, 1.0)), (-0.508 * MM, 0.0), "halfspace",
      None, "halfspace", None)
L3MU = (((10.0, 2.0), (3.66, 5.0), (1.0, 1.0)), (-0.508 * MM, 0.0), "halfspace", None,
        "halfspace", None)
LEVELS = {"SP": (SP, 0.0), "HS": (HS, 0.0), "L3-top": (L3, 0.0),
          "L3-bottom": (L3, -0.508 * MM), "L3-inside": (L3, -0.2 * MM),
          "L3mu": (L3MU, -0.508 * MM)}


@functools.lru_cache(maxsize=None)
def regular(kind, spec, omega, rho, z):
    return REGULAR[kind](make_stack(spec), omega, rho, z)


@functools.lru_cache(maxsize=None)
def full(kind, spec, omega, rho, z):
    return FULL[kind](make_stack(spec), omega, rho, z, z)


def mp_k(eps, mu, k0):
    """k = k0 sqrt(eps mu) with Im k <= 0, in the current mpmath precision."""
    k = mpmath.mpf(k0) * mpmath.sqrt(mpmath.mpmathify(eps) * mpmath.mpmathify(mu))
    return -k if k.imag > 0 else k


def base(kind, eps, mu):
    """mu_r (G^A) or 1/eps_r (K^Phi), mpmath."""
    return mpmath.mpmathify(mu) if kind == "g" else 1 / mpmath.mpmathify(eps)


def closed_regular(kind, eps, mu, omega, rho, h=None):
    """F of a homogeneous medium: base (e^{-jk rho} - 1)/(4 pi rho), at 0: -jk base/(4 pi)
    (AD-145, derived); with a `pec` plane at distance h, minus base e^{-jk R_i}/(4 pi R_i),
    R_i = sqrt(rho^2 + 4 h^2) (the image enters with a minus sign for both kernels).
    mpmath at ORACLE_DPS. Returns complex."""
    with mpmath.workdps(ORACLE_DPS):
        k = mp_k(eps, mu, k0_of(omega))
        b = base(kind, eps, mu)
        r = mpmath.mpf(rho)
        if rho == 0:
            val = -1j * k * b / (4 * mpmath.pi)
        else:
            val = b * (mpmath.exp(-1j * k * r) - 1) / (4 * mpmath.pi * r)
        if h is not None:
            r_i = mpmath.sqrt(r**2 + 4 * mpmath.mpf(h) ** 2)
            val -= b * mpmath.exp(-1j * k * r_i) / (4 * mpmath.pi * r_i)
        return complex(val)


def closed_full(kind, eps, mu, omega, rho):
    """Full homogeneous kernel at z = z': base e^{-jk rho}/(4 pi rho) (AB-055 form)."""
    with mpmath.workdps(ORACLE_DPS):
        k = mp_k(eps, mu, k0_of(omega))
        r = mpmath.mpf(rho)
        return complex(base(kind, eps, mu) * mpmath.exp(-1j * k * r) / (4 * mpmath.pi * r))


def ratio(num, den):
    if den == 0:
        return 0.0 if num == 0 else math.inf
    return num / den


def log(test, case, res=None, **extra):
    rec = {"test": test, "case": case}
    if res is not None:
        rec.update({"mode": res.tail.mode, "J": res.tail.last_index,
                    "stagnated": res.tail.stagnated, "E_S": res.error, "N": res.scale,
                    "kappa": res.kappa})
    rec.update(extra)
    print("R6LOG " + json.dumps(rec, default=str))


def k_s_part(res, rho):
    """C_s/(2 pi rho) from the C_s the regular part used."""
    return res.c_s / (2.0 * math.pi * rho)


# ============================================================ 6.1 closed forms (AD-145)

HOMOG_EPS = (1.0, 4.34, 4.34 * (1 - 0.02j), 11.7 - 18j)
K0RHOS = (0.0, 1e-10, 1e-6, 1e-3, 0.1, 1.0, 10.0, 100.0)
PEC_EPS = (1.0, 4.34 * (1 - 0.02j), 11.7 - 18j)
PEC_H = (1 * UM, 10 * UM, 0.8 * MM, 5 * MM)

HOMOG_CASES = [(kind, eps, i) for kind in ("g", "k") for eps in HOMOG_EPS for i in range(2)]
PEC_CASES = [(kind, eps, h, i) for kind in ("g", "k") for eps in PEC_EPS for h in PEC_H
             for i in range(2)]


def closed_values(kind, eps, i, h=None):
    """(k0 rho, result, oracle) of one closed-form case over K0RHOS."""
    omega = OMEGAS[i]
    spec = homog(eps) if h is None else on_pec(eps)
    z = 0.0 if h is None else h
    out = []
    for k0rho in K0RHOS:
        rho = k0rho / k0_of(omega)
        res = regular(kind, spec, omega, rho, z)
        out.append((k0rho, res, closed_regular(kind, eps, 1.0, omega, rho, h)))
    return out


def check_closed(test, case, kind, eps, i, h=None):
    for k0rho, res, ref in closed_values(kind, eps, i, h):
        err = abs(res.value - ref)
        extra = {}
        if k0rho == 0:
            t = max(ZERO_REL * abs(ref), ZERO_ES * res.error)
            t_reg = AD145_REL * abs(ref)  # AD-145 at zero distance
        else:
            t = max(RUNG5_REL * abs(ref), RUNG5_N * res.scale)
            t_reg = math.inf  # rho > 0: D23 (the register's rho > 0 oracle is the split)
            rho = k0rho / k0_of(OMEGAS[i])
            extra["err_full"] = ratio(err, abs(ref + k_s_part(res, rho)))
        log(test, case, res, k0rho=k0rho, err=err, tol=t, err_tol=ratio(err, t),
            err_es=ratio(err, res.error), err_rel=ratio(err, abs(ref)), **extra)
        assert err <= t, (case, k0rho, err, t)
        assert err <= t_reg, (case, k0rho, err, t_reg)


@pytest.mark.parametrize("kind,eps,i", HOMOG_CASES,
                         ids=[f"{k}-{e}-{FREQ_IDS[i]}" for k, e, i in HOMOG_CASES])
def test_AD_145_homogeneous(kind, eps, i):
    """F of both kernels in a homogeneous medium against (e^{-jk rho} - 1)/(4 pi eps_r rho)
    and mu_r (e^{-jk rho} - 1)/(4 pi rho), at 0 against -jk/(4 pi eps_r), -jk mu_r/(4 pi):
    D23 for rho > 0; at 0 max(1e-10 |oracle|, 2 E_S) and AD-145 rel 1e-8."""
    check_closed("homogeneous", f"{kind} eps={eps} {FREQ_IDS[i]}", kind, eps, i)


@pytest.mark.parametrize("kind,eps,h,i", PEC_CASES,
                         ids=[f"{k}-{e}-h{h}-{FREQ_IDS[i]}" for k, e, h, i in PEC_CASES])
def test_AD_145_pec_image(kind, eps, h, i):
    """As `test_AD_145_homogeneous` with a `pec` plane at distance h below the level: the
    oracle minus base e^{-jk R_i}/(4 pi R_i), R_i = sqrt(rho^2 + 4 h^2)."""
    check_closed("pec_image", f"{kind} eps={eps} h={h} {FREQ_IDS[i]}", kind, eps, i, h)


ESTIMATE_CASES = ([(kind, eps, None, i) for kind, eps, i in HOMOG_CASES] + PEC_CASES)


@pytest.mark.parametrize("kind,eps,h,i", ESTIMATE_CASES,
                         ids=[f"{k}-{e}-h{h}-{FREQ_IDS[i]}" for k, e, h, i in ESTIMATE_CASES])
def test_AD_145_error_estimate(kind, eps, h, i):
    """Every value of the two closed-form tests: true error <= E_S, both kernels (driver
    Sec. 8.5; WP-06a Sec. 6.1)."""
    for k0rho, res, ref in closed_values(kind, eps, i, h):
        err = abs(res.value - ref)
        log("error_estimate", f"{kind} eps={eps} h={h} {FREQ_IDS[i]}", res, k0rho=k0rho,
            err=err, err_es=ratio(err, res.error))
        assert err <= res.error, (kind, eps, h, i, k0rho, err, res.error)


# ================================================ 6.2 split identity and continuity

SPLIT_LEVELS = list(LEVELS) + ["homog"]
SPLIT_FRACS = (1e-3, 1e-2, 0.1, 1.0)
SPLIT_CASES = [(name, kind, i) for name in SPLIT_LEVELS for kind in ("g", "k")
               for i in range(2)]


@pytest.mark.parametrize("name,kind,i", SPLIT_CASES,
                         ids=[f"{n}-{k}-{FREQ_IDS[i]}" for n, k, i in SPLIT_CASES])
def test_AD_145_split(name, kind, i):
    """C_s/(2 pi rho) + F against the full kernel of `greens.g_a_xx` / `k_phi` at z = z',
    rho = lambda0 x {1e-3, 1e-2, 0.1, 1}: |difference| <= E_S,1 + E_S,2 + 1e-11 max(N_1, N_2)
    and <= 1e-8 of the full kernel (AD-145); the homogeneous 4.34 case also against the
    closed form (AB-055 form) with D23 and rel 1e-8."""
    omega = OMEGAS[i]
    spec, z = (homog(4.34), 0.0) if name == "homog" else LEVELS[name]
    for frac in SPLIT_FRACS:
        rho = frac * lambda0(omega)
        res = regular(kind, spec, omega, rho, z)
        ful = full(kind, spec, omega, rho, z)
        total = k_s_part(res, rho) + res.value
        diff = abs(total - ful.value)
        t = res.error + ful.error + RUNG5_N * max(res.scale, ful.scale)
        t_reg = AD145_REL * abs(ful.value)
        log("split", f"{name} {kind} {FREQ_IDS[i]} rho/lambda0={frac}", res, diff=diff, tol=t,
            err_tol=ratio(diff, t), err_reg=ratio(diff, t_reg))
        assert diff <= t, (name, kind, i, frac, diff, t)
        assert diff <= t_reg, (name, kind, i, frac, diff, t_reg)
        # kappa with C_s at rho > 0 (spec review finding 3, Q179 (a)): N/|K_s + F|.
        assert res.kappa == res.scale / abs(res.c_s / (2 * math.pi * rho) + res.value)
        if name == "homog":
            res0 = regular(kind, spec, omega, 0.0, z)  # kappa with C_s at rho = 0: N/|F|
            assert res0.kappa == res0.scale / abs(res0.value)
            ref = closed_full(kind, 4.34, 1.0, omega, rho)
            err = abs(total - ref)
            t2 = max(RUNG5_REL * abs(ref), RUNG5_N * res.scale)
            log("split_ab055", f"{kind} {FREQ_IDS[i]} rho/lambda0={frac}", res, err=err,
                tol=t2, err_tol=ratio(err, t2))
            assert err <= t2, (kind, i, frac, err, t2)
            assert err <= AD145_REL * abs(ref), (kind, i, frac, err)


CONT_CASES = [(name, kind, i) for name in LEVELS for kind in ("g", "k") for i in range(2)]


@pytest.mark.parametrize("name,kind,i", CONT_CASES,
                         ids=[f"{n}-{k}-{FREQ_IDS[i]}" for n, k, i in CONT_CASES])
def test_AD_145_continuity(name, kind, i):
    """F(0) against the quadratic extrapolation 3 F(r) - 3 F(2r) + F(3r), r = 1e-6 lambda0
    (Q171), every level at least 0.2 mm from the nearest other interface: rel 1e-8 of
    |F(0)| (AD-145)."""
    omega = OMEGAS[i]
    spec, z = LEVELS[name]
    r = CONT_R * lambda0(omega)
    f0 = regular(kind, spec, omega, 0.0, z)
    f1, f2, f3 = (regular(kind, spec, omega, m * r, z).value for m in (1, 2, 3))
    extrap = 3 * f1 - 3 * f2 + f3
    diff = abs(f0.value - extrap)
    t = AD145_REL * abs(f0.value)
    log("continuity", f"{name} {kind} {FREQ_IDS[i]}", f0, diff=diff, tol=t,
        err_tol=ratio(diff, t), rel=ratio(diff, abs(f0.value)),
        linear=ratio(abs(f1 - f0.value), abs(f0.value)))
    assert diff <= t, (name, kind, i, diff, t)


# ============================================================ 6.3 static parts

AD146_CASES = {
    "free": (homog(1.0), 0.0),
    "mu2-air": ((((1.0, 2.0), (1.0, 1.0)), (0.0,), "halfspace", None, "halfspace", None), 0.0),
    "mu2-mu5": ((((1.0, 2.0), (1.0, 5.0)), (0.0,), "halfspace", None, "halfspace", None), 0.0),
}
AD147_CASES = {
    "hs-lossless": ((((4.34, 1.0), (1.0, 1.0)), (0.0,), "halfspace", None, "halfspace", None),
                    0.0, OMEGAS),
    "hs-lossy": ((((4.34 * (1 - 0.02j), 1.0), (1.0, 1.0)), (0.0,), "halfspace", None,
                  "halfspace", None), 0.0, OMEGAS),
    "homog": (homog(4.34), 0.0, OMEGAS),
    "grounded": ((((4.34, 1.0), (1.0, 1.0)), (0.0,), "pec", -0.8 * MM, "halfspace", None), 0.0,
                 (OMEGA1,)),
}


def static_constant_check(test, kind, name, spec, z, omega):
    """rho K_s against 2 rho K(rho) - 2 rho K(2 rho) of the full kernel, rho = 1e-4 lambda0:
    rel 1e-3 (AD-146, AD-147)."""
    rho = STATIC_RHO * lambda0(omega)
    st = make_stack(spec)
    want = rho * STATIC[kind](st, rho, z)
    k1 = full(kind, spec, omega, rho, z).value
    k2 = full(kind, spec, omega, 2 * rho, z).value
    extrap = 2 * rho * k1 - 2 * rho * k2
    rel = abs(want - extrap) / abs(extrap)
    log(test, f"{name} {omega / (2 * math.pi):.0e} Hz", rel=rel, tol=STATIC_REL,
        err_tol=rel / STATIC_REL)
    assert rel <= STATIC_REL, (name, omega, rel)


@pytest.mark.parametrize("name", list(AD146_CASES))
@pytest.mark.parametrize("i", range(2), ids=FREQ_IDS)
def test_AD_146_constant(name, i):
    """Static part of G^A_xx against the two-point extrapolation of the full kernel (AD-146):
    free space; mu_r = 2 half-space under air, level on the interface; between half-spaces
    of mu_r 2 and 5."""
    spec, z = AD146_CASES[name]
    static_constant_check("AD146_constant", "g", name, spec, z, OMEGAS[i])


@pytest.mark.parametrize("name", list(AD147_CASES))
def test_AD_147_constant(name):
    """Static part of K^Phi against the two-point extrapolation of the full kernel (AD-147):
    half-space 4.34 under air (lossless and tan delta 0.02), level on the interface;
    homogeneous 4.34; grounded 4.34, 0.8 mm, level on top, 1 GHz."""
    spec, z, omegas = AD147_CASES[name]
    for omega in omegas:
        static_constant_check("AD147_constant", "k", name, spec, z, omega)


# Row stacks: complex eps and mu_r != 1; pec at the bottom, and a second one with pec on top.
ROW_EPS = (4.34 * (1 - 0.02j), 3.66 - 0.5j, 2.2)
ROW_MU = (2.0, 5.0 - 0.1j, 1.0)
ROW_BOTTOM = (tuple(zip(ROW_EPS, ROW_MU)), (-0.5 * MM, 0.0), "pec", -0.8 * MM, "halfspace",
              None)
ROW_TOP = (tuple(zip(ROW_EPS, ROW_MU)), (-0.5 * MM, 0.0), "halfspace", None, "pec", 0.7 * MM)


def row_table(kind):
    """The table of spectral-kernels.md Sec. 6.2, written out: (stack spec, z, C)."""
    e = [complex(v) for v in ROW_EPS]
    m = [complex(v) for v in ROW_MU]
    if kind == "g":
        inside = [m[n] / 2 for n in range(3)]
        iface = [m[0] * m[1] / (m[0] + m[1]), m[1] * m[2] / (m[1] + m[2])]
    else:
        inside = [1 / (2 * e[n]) for n in range(3)]
        iface = [1 / (e[0] + e[1]), 1 / (e[1] + e[2])]
    return [
        (ROW_BOTTOM, -0.65 * MM, inside[0]), (ROW_BOTTOM, -0.2 * MM, inside[1]),
        (ROW_BOTTOM, 0.3 * MM, inside[2]), (ROW_BOTTOM, -0.5 * MM, iface[0]),
        (ROW_BOTTOM, 0.0, iface[1]), (ROW_BOTTOM, -0.8 * MM, 0j),
        (ROW_TOP, -3.0 * MM, inside[0]), (ROW_TOP, 0.0, iface[1]), (ROW_TOP, 0.7 * MM, 0j),
        (homog(ROW_EPS[1], ROW_MU[1]), 1.0, inside[1]),
    ]


def rows_check(kind):
    rho = 1.3 * MM
    for spec, z, c in row_table(kind):
        got = STATIC[kind](make_stack(spec), rho, z)
        assert got == c / (2.0 * math.pi * rho), (kind, spec, z, got, c)
    # The regular part reports the same C_s (one table, one place); two levels, rho > 0.
    for spec, z, c in (row_table(kind)[4], row_table(kind)[1]):
        assert regular(kind, spec, OMEGA5, 1.0 * MM, z).c_s == c, (kind, z)


def test_AD_146_rows():
    """C_s of G~^A_vv through `static_part_a` and `regular_g_a_xx`: mu_r/2 inside a layer,
    mu_a mu_b/(mu_a + mu_b) on an interface, 0 on a `pec` plane (bottom and top), complex
    and mu_r != 1: exact (==)."""
    rows_check("g")


def test_AD_147_rows():
    """C_s of K~^Phi through `static_part_phi` and `regular_k_phi`: 1/(2 eps_r) inside,
    1/(eps_a + eps_b) on an interface, 0 on a `pec` plane: exact (==)."""
    rows_check("k")


# ======================================================== 6.4 guards and kernel noise


class Counter:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        return self.fn(*args)


def homog_kernel(kind, eps, omega):
    st = make_stack(homog(eps))
    fn = getattr(kernels, SPECTRAL[kind])
    return st, Counter(lambda krho: fn(st, omega, krho, 0.0, 0.0))


GUARD_CASES = [
    ({"zeta": 1e-3, "c_s": 0.5}, 1.0),  # C_s with zeta > 0
    ({"zeta": 0.0}, 0.0),  # rho = 0, zeta = 0, no C_s
    *[({"zeta": 0.0, "c_s": v}, 0.0) for v in (math.nan, math.inf, complex(math.nan, 0),
                                                 complex(0, math.inf), True, "0.5", [0.5])],
    *[({"zeta": 0.0, "c_s": 0.5, "tail_options": {key: v}}, rho)
      for key, vals in (("c_r", (0.0, -1.0, math.nan, math.inf, True)),
                        ("tau_s", (0.0, -1.0, math.nan, math.inf)),
                        ("j_max", (3, 0, 4.5, True, "40")))
      for v in vals for rho in (0.0, 1.0)],
]


@pytest.mark.parametrize("kw,k0rho", GUARD_CASES, ids=[str(i) for i in range(len(GUARD_CASES))])
def test_AD_145_guards(kw, k0rho):
    """`s0` and `tail` raise ValueError before f is called: C_s with zeta > 0; rho = 0 and
    zeta = 0 without C_s; C_s nan, inf, bool, str, list; c_r, tau_s, j_max out of range."""
    st, f = homog_kernel("k", 4.34, OMEGA5)
    kw = dict(kw)
    zeta = kw.pop("zeta")
    rho = k0rho / k0_of(OMEGA5)
    with pytest.raises(ValueError):
        sommerfeld.s0(f, st, OMEGA5, rho, zeta, **kw)
    assert f.calls == 0
    k_s = k0_of(OMEGA5) * math.sqrt(4.34)
    with pytest.raises(ValueError):
        sommerfeld.tail(f, rho, 2 * k_s, k_s, zeta, c_s=kw.get("c_s"),
                        **kw.get("tail_options", {}))
    assert f.calls == 0


@pytest.mark.parametrize("kind", ["g", "k"])
def test_AD_145_wrong_cs(kind):
    """C_s 1 % off: at rho = 0 the algebraic mode raises the j_max error (ValueError); at
    k0 rho = 0.1 (homogeneous 4.34) C_s/(2 pi rho) + F with that C_s equals the full kernel
    within D23."""
    st, f = homog_kernel(kind, 4.34, OMEGA5)
    c_s = 1.01 * (0.5 if kind == "g" else 1 / (2 * 4.34))
    with pytest.raises(ValueError) as info:
        sommerfeld.s0(f, st, OMEGA5, 0.0, 0.0, c_s=c_s)
    assert "j_max" in str(info.value)
    rho = 0.1 / k0_of(OMEGA5)
    res = sommerfeld.s0(f, st, OMEGA5, rho, 0.0, c_s=c_s)
    ref = closed_full(kind, 4.34, 1.0, OMEGA5, rho)
    err = abs(c_s / (2.0 * math.pi * rho) + res.value - ref)
    t = max(RUNG5_REL * abs(ref), RUNG5_N * res.scale)
    log("wrong_cs", kind, res, err=err, tol=t, err_tol=ratio(err, t))
    assert err <= t, (kind, err, t)


PEC_LEVEL = {
    # SP (two layers): V_i is exactly 0 on the plane (Q176, `tl.v_i`), so both kernels are 0.
    "SP": (SP, -0.8 * MM),
    "image": (on_pec(4.34 * (1 - 0.02j)), 0.0),
}


@pytest.mark.parametrize("spec,z", list(PEC_LEVEL.values()), ids=list(PEC_LEVEL))
@pytest.mark.parametrize("kind", ["g", "k"])
def test_AD_145_pec_level(kind, spec, z):
    """Level on a `pec` plane (SP; half-space 4.34 (1 - 0.02j) on pec): C_s = 0, F = 0 at
    rho = 0 and rho > 0, static parts 0."""
    st = make_stack(spec)
    assert STATIC[kind](st, 1.0 * MM, z) == 0
    for rho in (0.0, 1.0 * MM):
        res = REGULAR[kind](st, OMEGA5, rho, z)
        assert res.c_s == 0
        assert res.value == 0


NOISE_CASES = [(kind, case, eta) for kind in ("g", "k") for case in ("homog", "image")
               for eta in (8, 128)]


@pytest.mark.parametrize("kind,case,eta", NOISE_CASES,
                         ids=[f"{k}-{c}-{e}" for k, c, e in NOISE_CASES])
def test_AD_145_kernel_noise(kind, case, eta, monkeypatch):
    """f~ times (1 + eta eps_mach), eta = 8 and 128, at rho = 0 (homogeneous 4.34; `pec`
    image, 4.34 (1 - 0.02j), h = 0.8 mm): no raise, true error <= E_S (RV1)."""
    name = SPECTRAL[kind]
    clean = getattr(kernels, name)
    factor = 1.0 + eta * EPS_MACH
    monkeypatch.setattr(kernels, name, lambda *args: factor * clean(*args))
    if case == "homog":
        eps, spec, z, h = 4.34, homog(4.34), 0.0, None
    else:
        eps, spec, z, h = 4.34 * (1 - 0.02j), on_pec(4.34 * (1 - 0.02j)), 0.8 * MM, 0.8 * MM
    res = REGULAR[kind](make_stack(spec), OMEGA5, 0.0, z)
    ref = closed_regular(kind, eps, 1.0, OMEGA5, 0.0, h)
    err = abs(res.value - ref)
    log("kernel_noise", f"{kind} {case} eta={eta}", res, err=err, err_es=ratio(err, res.error),
        err_rel=ratio(err, abs(ref)))
    assert err <= res.error, (kind, case, eta, err, res.error)


STEP4A_ULP = 4
"""Records test: the recomputed val_J, T_J and E agree with the returned ones to this many
units of the last place (same operations, possibly in another order; WP-06a round 2)."""


def step4a_recompute(tail_res, f_r, c_s, extra):
    """Step 4a of tail-extrapolation.md recomputed from the returned records: X_j =
    `break_points`, I_j = `partial_sums`, plus I_{J+1} = I_J + `extra` if extra is not None,
    and P_j = X_j^2 g(X_j) with g(xi) = f_r(xi) xi (one call of f_r per X_j). Returns
    (stagnated, J, val_J, T_J, E) of the first stop, or None if no stop within the records."""
    xs = list(tail_res.break_points)
    sums = list(tail_res.partial_sums)
    if extra is not None:
        xs.append(2.0 * xs[-1])
        sums.append(sums[-1] + extra)
    p = [x**2 * (f_r(x) * x) for x in xs]
    val = {j: sums[j - 1] + (p[j] - (2.0 / 9.0) * (p[j - 1] - p[j])) / xs[j]
           for j in range(1, len(xs))}
    t = {}
    for j in range(1, len(xs)):
        t[j] = max(t.get(j - 1, 0.0), abs(val[j]))
    rounding = sommerfeld.C_R * EPS_MACH * abs(c_s)
    delta = {}
    for j in range(3, len(xs)):
        delta[j] = max(abs(val[j] - val[j - 1]), abs(val[j] - val[j - 2]))
        if delta[j] <= sommerfeld.TAIL_TAU * t[j] + rounding * xs[j]:
            return False, j, val[j], t[j], delta[j] + rounding * xs[j]
        if j >= 4 and delta[j] >= delta[j - 1] and delta[j - 1] <= sommerfeld.ALG_TAU_S * t[j]:
            big_j = j - 1
            return (True, big_j, val[big_j], t[big_j],
                    2.0 * max(delta[big_j], delta[j]) + rounding * xs[j])
    return None


def close_ulp(a, b):
    return abs(a - b) <= STEP4A_ULP * EPS_MACH * max(abs(a), abs(b))


RECORD_CASES = ([(kind, case, eta) for kind, case, eta in NOISE_CASES] + [("k", "homog", 0)]
                + [(kind, "homog", "sin") for kind in ("g", "k")])
RECORD_SIN = 5.0e-13
"""Records test, "sin" cases: f~ times (1 + RECORD_SIN sin(1e3 Re k_rho)), real k_rho noise
of 5e-13 relative. The stagnation exit then fires with Delta_{J+1} > tau_s T_{J+1} (found by a
scan, WP-06a round 2), so an exit tested on Delta_j instead of Delta_{j-1} is seen."""


def noisy(clean, eta):
    """The kernel `clean` with the noise of one records case: factor 1 + eta eps_mach, or the
    "sin" noise of RECORD_SIN."""
    if eta == "sin":
        return lambda *args: clean(*args) * (1.0 + RECORD_SIN * math.sin(
            1.0e3 * complex(args[2]).real))
    factor = 1.0 + eta * EPS_MACH
    return lambda *args: factor * clean(*args)


def test_AD_145_step4a_records(monkeypatch):
    """Step 4a recomputed from `TailResult.break_points`, `partial_sums` and P_j = X_j^2
    g(X_j) (spec review finding 1): in the kernel-noise cases (stagnated and converged) and in
    the clean homogeneous 4.34 case at rho = 0, and two cases with the noise of RECORD_SIN,
    the stop index (`last_index`, ==), val_J
    (`integral`), T_J (`scale`) and E (`error`) agree to STEP4A_ULP ulp. The stagnated stop
    needs I_{J+1}: the integral over [X_J, 2 X_J] is taken from the `partial_integral` call
    of the tail (recorded by a wrapper); a converged stop must not have made that call."""
    branches = set()
    for kind, case, eta in RECORD_CASES:
        with monkeypatch.context() as mp:
            name = SPECTRAL[kind]
            mp.setattr(kernels, name, noisy(getattr(kernels, name), eta))
            calls = []
            orig = sommerfeld.partial_integral

            def spy(f, rho, lo, hi, *args, **kw):
                res = orig(f, rho, lo, hi, *args, **kw)
                calls.append((lo, hi, res.integral))
                return res

            mp.setattr(sommerfeld, "partial_integral", spy)
            if case == "homog":
                spec, z = homog(4.34), 0.0
            else:
                spec, z = on_pec(4.34 * (1 - 0.02j)), 0.8 * MM
            st = make_stack(spec)
            res = REGULAR[kind](st, OMEGA5, 0.0, z)
            tr = res.tail
            assert tr.mode == "algebraic"
            kern = getattr(kernels, name)

            def f_r(krho, kern=kern, st=st, z=z, c_s=res.c_s):
                return kern(st, OMEGA5, krho, z, z) - c_s / krho

            x_j = tr.break_points[-1]
            nxt = [c[2] for c in calls if c[0] == x_j and c[1] == 2.0 * x_j]
            assert len(nxt) == (1 if tr.stagnated else 0), (kind, case, eta, len(nxt))
            got = step4a_recompute(tr, f_r, res.c_s, nxt[0] if nxt else None)
        assert got is not None, (kind, case, eta)
        stag, big_j, val, t, err = got
        log("step4a_records", f"{kind} {case} eta={eta}", res, J_re=big_j, stag_re=stag)
        assert stag == tr.stagnated, (kind, case, eta)
        assert big_j == tr.last_index, (kind, case, eta, big_j, tr.last_index)
        assert close_ulp(val, tr.integral), (kind, case, eta, val, tr.integral)
        assert close_ulp(t, tr.scale), (kind, case, eta, t, tr.scale)
        assert close_ulp(err, tr.error), (kind, case, eta, err, tr.error)
        branches.add(stag)
    assert branches == {True, False}


def test_AD_145_jmax_boundary():
    """j_max at its boundary (spec review finding 2): `tail` in algebraic mode on the
    homogeneous K~^Phi (4.34, 5 GHz, rho = 0, C_s subtracted) stops at J (found with the
    default j_max); j_max = J returns the same result, j_max = J - 1 raises ValueError."""
    st, f = homog_kernel("k", 4.34, OMEGA5)
    c_s = 1 / (2 * complex(4.34))
    k_s = k0_of(OMEGA5) * math.sqrt(4.34)

    def f_r(krho):
        return f(krho) - c_s / krho

    a = 2 * k_s
    ref = sommerfeld.tail(f_r, 0.0, a, k_s, 0.0, c_s=c_s)
    big_j = ref.last_index
    assert ref.mode == "algebraic" and big_j >= 5, big_j
    res = sommerfeld.tail(f_r, 0.0, a, k_s, 0.0, c_s=c_s, j_max=big_j)
    assert (res.integral, res.error, res.last_index) == (ref.integral, ref.error, big_j)
    with pytest.raises(ValueError) as info:
        sommerfeld.tail(f_r, 0.0, a, k_s, 0.0, c_s=c_s, j_max=big_j - 1)
    assert "j_max" in str(info.value)


@pytest.mark.parametrize("kind", ["g", "k"])
def test_AD_145_cut_unused(kind):
    """With C_s and rho = 0 the tail is in algebraic mode and does not use c_cut (tail step 1,
    code review nit): tail_options {"c_cut": inf} gives the same F(0) as without it."""
    st = make_stack(homog(4.34))
    res = REGULAR[kind](st, OMEGA5, 0.0, 0.0, tail_options={"c_cut": math.inf})
    ref = REGULAR[kind](st, OMEGA5, 0.0, 0.0)
    assert res.value == ref.value and res.error == ref.error


def test_AD_145_settings():
    """c_r, tau_s, j_max given with other values are recorded in `TailResult.settings`; the
    defaults are not; `S0Result.c_s` is the C_s given and not in `settings`."""
    st = make_stack(homog(4.34))
    res = greens.regular_k_phi(st, OMEGA5, 0.0, 0.0)
    assert res.tail.settings == {} and res.settings == {}
    res = greens.regular_k_phi(st, OMEGA5, 0.0, 0.0, tail_options={
        "c_r": sommerfeld.C_R, "tau_s": sommerfeld.ALG_TAU_S, "j_max": sommerfeld.J_MAX})
    assert res.tail.settings == {}
    opts = {"c_r": 16.0, "tau_s": 1e-8, "j_max": 30}
    res = greens.regular_k_phi(st, OMEGA5, 0.0, 0.0, tail_options=opts)
    assert res.tail.settings == opts
    assert res.c_s == 1 / (2 * complex(4.34))
    _, f = homog_kernel("k", 4.34, OMEGA5)
    for c_s in (0.11, 0.11 - 0.002j):  # not the kernel's C_s: rho > 0 (no j_max error)
        res = sommerfeld.s0(f, st, OMEGA5, 1.0 / k0_of(OMEGA5), 0.0, c_s=c_s)
        assert res.c_s == c_s
        assert res.settings == {}
    assert sommerfeld.s0(f, st, OMEGA5, 1.0, 1e-3).c_s is None


def test_AD_145_uniaxial(monkeypatch):
    """The four functions of WP-06a with a layer in which nothing decays (Re sqrt(eps_t/eps_z) or
    Re sqrt(mu_t/mu_z) = 0; WP-08t): ValueError that names it, kernel not called."""
    counters = []
    for name in SPECTRAL.values():
        c = Counter(getattr(kernels, name))
        monkeypatch.setattr(kernels, name, c)
        counters.append(c)
    for st in (tl.Stack([tl.Layer(-4.34, 2.0, 1.0, 1.0), layer(1.0)], [0.0]),
               tl.Stack([tl.Layer(4.34, 4.34, 1.0, -2.0), layer(1.0)], [0.0])):
        for fn in (greens.regular_g_a_xx, greens.regular_k_phi):
            with pytest.raises(ValueError, match="^layer 1 .*nothing decays"):
                fn(st, OMEGA5, 1.0 * MM, 0.0)
        for fn in (greens.static_part_a, greens.static_part_phi):
            with pytest.raises(ValueError, match="^layer 1 .*nothing decays"):
                fn(st, 1.0 * MM, 0.0)
    assert all(c.calls == 0 for c in counters)


# ============================================ 6.5 independent reference (mpmath, slow)


def mp_kz(kt2, krho):
    """k_z = sqrt(k_t^2 - k_rho^2) with Im k_z <= 0 (AA-017, isotropic), mpmath."""
    r = mpmath.sqrt(kt2 - krho**2)
    return -r if r.imag > 0 else r


def mp_kernels(omega, eps1, d, eps_b):
    """G~^A_vv and K~^Phi at z = z' on the air interface of a layer eps1 of thickness d on
    `pec` (eps_b None) or on a half-space eps_b, air above, mu_r = 1, in mpmath arithmetic
    (the `greens_refs.slab_kernels` formula; [D] from AA-018, AA-022):
    V^p = Z_a Z_s/(Z_a + Z_s), Z^e = k_z/(omega eps0 eps), Z^h = omega mu0/k_z,
    Z_s = Z_1 (Z_b + j Z_1 tan(k_z1 d))/(Z_1 + j Z_b tan(k_z1 d)) (Z_b = 0 on `pec`);
    G~ = V^h/(j omega mu0), K~ = -j omega eps0 (V^h - V^e)/k_rho^2. Returns (g, k), functions
    of one mpmath k_rho."""
    w = mpmath.mpf(omega)
    mu0 = mpmath.mpf(tl.MU_0)
    eps0 = mpmath.mpf(tl.EPS_0)
    k02 = w**2 * mu0 * eps0
    e1 = mpmath.mpmathify(eps1)
    eb = None if eps_b is None else mpmath.mpmathify(eps_b)
    dd = mpmath.mpf(d)

    def voltages(krho):
        kz_a = mp_kz(k02, krho)
        kz_1 = mp_kz(k02 * e1, krho)
        tan_1 = mpmath.tan(kz_1 * dd)
        kz_b = None if eb is None else mp_kz(k02 * eb, krho)
        out = []
        for mode in ("h", "e"):
            if mode == "h":
                z_a, z_1 = w * mu0 / kz_a, w * mu0 / kz_1
                z_b = 0 if eb is None else w * mu0 / kz_b
            else:
                z_a, z_1 = kz_a / (w * eps0), kz_1 / (w * eps0 * e1)
                z_b = 0 if eb is None else kz_b / (w * eps0 * eb)
            z_s = z_1 * (z_b + 1j * z_1 * tan_1) / (z_1 + 1j * z_b * tan_1)
            out.append(z_a * z_s / (z_a + z_s))
        return out

    def g(krho):
        v_h, _ = voltages(krho)
        return v_h / (1j * w * mu0)

    def k(krho):
        v_h, v_e = voltages(krho)
        return -1j * w * eps0 * (v_h - v_e) / krho**2

    return g, k


def mp_regular_zero(kind, omega, eps1, d, eps_b, a):
    """Reference F(0) (WP-06a Sec. 6.5, driver Sec. 8.5) at REF_DPS digits: detour from 0 to
    a (semi-ellipse of height k0/2, J_0 = 1) and the real axis from a to
    X_b = max(4000/d, 1e5 a) of (f~ - C_s/k_rho) k_rho by mpmath.quad (points at a 2^n), plus
    the remainder C_3/X_b + C_5/(3 X_b^3) with C_3 of driver Sec. 8.5 (eps_b there: the layer
    just below the level, eps1) and C_5 from one evaluation at X_b. Never to infinity (RV3).
    Returns (F_ref, details)."""
    with mpmath.workdps(REF_DPS):
        g, k = mp_kernels(omega, eps1, d, eps_b)
        f = g if kind == "g" else k
        e1 = mpmath.mpmathify(eps1)
        c_s = mpmath.mpf(1) / 2 if kind == "g" else 1 / (1 + e1)
        k0 = mpmath.mpf(k0_of(omega))
        c_3 = k0**2 * (1 + e1) / 8 if kind == "g" else k0**2 * e1 / (1 + e1) ** 2
        am = mpmath.mpf(a)
        h = k0 / 2

        def path(t):
            krho = am / 2 * (1 - mpmath.cos(t)) + 1j * h * mpmath.sin(t)
            dk = am / 2 * mpmath.sin(t) + 1j * h * mpmath.cos(t)
            return (f(krho) - c_s / krho) * krho * dk

        pts = [mpmath.pi * j / 16 for j in range(17)]
        i_path = mpmath.quad(path, pts)

        def real(x):
            return (f(x) - c_s / x) * x

        x_b = max(mpmath.mpf(4000) / mpmath.mpf(d), 10**5 * am)
        pts = [am]
        while 2 * pts[-1] < x_b:
            pts.append(2 * pts[-1])
        pts.append(x_b)
        i_tail = mpmath.quad(real, pts)
        c_5 = (real(x_b) * x_b**2 - c_3) * x_b**2
        rem = c_3 / x_b + c_5 / (3 * x_b**3)
        value = (i_path + i_tail + rem) / (2 * mpmath.pi)
        details = {"X_b": float(x_b), "C3_check": float(abs(real(x_b) * x_b**2 / c_3 - 1)),
                   "rem_rel": float(abs(rem / (i_path + i_tail + rem)))}
        return complex(value), details


REF_CASES = {
    # (i) driver Sec. 8.2 (ii): 5 GHz, 0.508 mm of 3.66 (1 - 0.02j) on pec, level on air.
    "low_loss": (3.66 * (1 - 0.02j), 0.508 * MM, None),
    # (ii) thin film for G^A: 1 um of 4.34 on an 11.7 half-space, air above, 5 GHz.
    "film": (4.34, 1 * UM, 11.7),
}
REF_RUNS = [("low_loss", "g"), ("low_loss", "k"), ("film", "g")]


@slow
@pytest.mark.parametrize("case,kind", REF_RUNS, ids=[f"{c}-{k}" for c, k in REF_RUNS])
def test_AD_145_reference(case, kind):
    """F(0) against the mpmath reference of Sec. 6.5: true error <= E_S and <= 1e-8
    |reference|; the error is logged."""
    eps1, d, eps_b = REF_CASES[case]
    if eps_b is None:
        spec = (((eps1, 1.0), (1.0, 1.0)), (d,), "pec", 0.0, "halfspace", None)
    else:
        spec = (((eps_b, 1.0), (eps1, 1.0), (1.0, 1.0)), (0.0, d), "halfspace", None,
                "halfspace", None)
    res = regular(kind, spec, OMEGA5, 0.0, d)
    ref, details = mp_regular_zero(kind, OMEGA5, eps1, d, eps_b, res.a)
    err = abs(res.value - ref)
    log("reference", f"{case} {kind}", res, err=err, err_es=ratio(err, res.error),
        err_rel=ratio(err, abs(ref)), value=str(res.value), ref=str(ref), **details)
    assert err <= res.error, (case, kind, err, res.error)
    assert err <= AD145_REL * abs(ref), (case, kind, err, abs(ref))
