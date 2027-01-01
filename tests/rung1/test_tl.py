"""Rung 1 tests: k_z (AA-017), Z^p (AA-018), Gamma_ij (AA-061).

Work packages: WP-01, Sec. 6;
WP-01b, Sec. 6 (test_AA_018_vacuum_constants).
Tolerance: rel 1e-13 (spec/ladder.md Rung 1; the three register entries).

Sample set as in WP-01 Sec. 6: fixed values, no random numbers, f = 1 GHz.
Decisions on the sample set and the PEC test: spec issues WP-01-1, WP-01-2.
"""

import cmath
import math

import mpmath
import pytest

from pymom import tl

REL = 1.0e-13
ABS = 1.0e-15

F = 1.0e9
OMEGA = 2.0 * math.pi * F
K0 = OMEGA * math.sqrt(tl.MU_0 * tl.EPS_0)
ETA_0 = math.sqrt(tl.MU_0 / tl.EPS_0)

MODES = ("e", "h")

# name: (eps_t, eps_z, mu_t, mu_z), relative
MEDIA = {
    "vacuum": (1.0, 1.0, 1.0, 1.0),
    "eps4.34": (4.34, 4.34, 1.0, 1.0),
    "eps4.34_lossy": (4.34 * (1 - 0.02j), 4.34 * (1 - 0.02j), 1.0, 1.0),
    "eps10.2": (10.2, 10.2, 1.0, 1.0),
    "uniaxial": (5.12, 3.4, 1.0, 1.0),
    "magnetic": (3.0, 3.0, 2.0, 2.0),
}
ISOTROPIC = [name for name, (et, ez, mt, mz) in MEDIA.items() if et == ez and mt == mz]
NON_MAGNETIC_ISOTROPIC = [name for name in ISOTROPIC if MEDIA[name][2] == 1.0]
LOSSLESS = [name for name, m in MEDIA.items() if all(complex(x).imag == 0 for x in m)]

# real k_rho / k_t * sqrt(nu)
S_REAL = (0.0, 0.3, 1.0 - 1e-9, 1.0 + 1e-9, 1.5, 10.0, 1e3, 1e6)
N_ARC = 2001

PAIRS = [("vacuum", name) for name in MEDIA if name != "vacuum"] + [("eps4.34_lossy", "eps10.2")]


def kt2_of(name):
    """k_t^2 = k_0^2 mu_t eps_t (note of AA-017)."""
    eps_t, _, mu_t, _ = MEDIA[name]
    return complex(K0**2 * mu_t * eps_t)


def nu_of(name, mode):
    """nu^e = eps_t/eps_z, nu^h = mu_t/mu_z (note of AA-017). Real for every medium here."""
    eps_t, eps_z, mu_t, mu_z = MEDIA[name]
    nu = eps_t / eps_z if mode == "e" else mu_t / mu_z
    nu = complex(nu)
    assert nu.imag == 0 and nu.real > 0
    return nu.real


def scale_of(name, mode):
    """k_t / sqrt(nu). For the lossy medium Re k_t is used, so that the "real k_rho"
    samples are real and the arc lies in the first quadrant (spec issue WP-01-1,
    decided 2026-11-16)."""
    return cmath.sqrt(kt2_of(name)).real / math.sqrt(nu_of(name, mode))


def krho_real(name, mode):
    return [s * scale_of(name, mode) for s in S_REAL]


def krho_arc(name, mode):
    """k_rho = k_t/sqrt(nu) * (1 + e^{j theta})/2 * 2.5, theta from pi to 0."""
    scale = scale_of(name, mode)
    out = []
    for i in range(N_ARC):
        theta = math.pi * (1.0 - i / (N_ARC - 1))
        if i == N_ARC - 1:
            theta = 0.0
        out.append(scale * (1.0 + cmath.exp(1j * theta)) / 2.0 * 2.5)
    return out


def krho_all(name, mode):
    return krho_real(name, mode) + krho_arc(name, mode)


def z_of(name, mode, krho):
    eps_t, _, mu_t, _ = MEDIA[name]
    k = tl.kz(kt2_of(name), nu_of(name, mode), krho)
    return tl.z_char(mode, k, OMEGA, eps_t, mu_t)


def on_branch(k):
    """-pi < arg k <= 0."""
    arg = cmath.phase(k)
    return -math.pi < arg <= 0.0


def branch_sqrt(x):
    """Independent root of x with Im <= 0, and >= 0 when real (branch of AA-017)."""
    r = cmath.sqrt(x)
    return -r if r.imag > 0 else r


def rel_err(a, b):
    return abs(a - b) / abs(b)


MEDIUM_MODE = [(name, mode) for name in MEDIA for mode in MODES]


# ---------------------------------------------------------------- AA-017


@pytest.mark.parametrize("name,mode", MEDIUM_MODE)
def test_AA_017_closed_form(name, mode):
    kt2, nu = kt2_of(name), nu_of(name, mode)
    mpmath.mp.dps = 50
    for krho in krho_all(name, mode):
        k = tl.kz(kt2, nu, krho)
        nu_krho2 = mpmath.mpf(nu) * mpmath.mpc(krho) ** 2
        w = mpmath.mpc(kt2) - nu_krho2
        norm = max(abs(mpmath.mpc(kt2)), abs(nu_krho2))
        err = abs(mpmath.mpc(k) ** 2 - w) / norm
        assert err <= REL, (name, mode, krho, float(err))


@pytest.mark.parametrize("name,mode", MEDIUM_MODE)
def test_AA_017_branch(name, mode):
    kt2, nu = kt2_of(name), nu_of(name, mode)
    for krho in krho_all(name, mode):
        k = tl.kz(kt2, nu, krho)
        assert on_branch(k), (name, mode, krho, k)
        assert k.imag <= 0


@pytest.mark.parametrize("re_w", [4.0, -4.0])
@pytest.mark.parametrize("im_w", [0.0, -0.0])
def test_AA_017_signed_zeros(re_w, im_w):
    # Radicand w = kt2 - nu * krho^2 with krho = 0, so that w = kt2 exactly,
    # including the sign of its zero imaginary part.
    kt2 = complex(re_w, im_w)
    assert math.copysign(1.0, kt2.imag) == math.copysign(1.0, im_w)
    k = tl.kz(kt2, 1.0, 0.0)
    assert on_branch(k), (kt2, k)
    expected = 2.0 if re_w > 0 else -2.0j
    assert k == expected


@pytest.mark.parametrize("name,mode", MEDIUM_MODE)
def test_AA_017_continuity(name, mode):
    # Without a sign jump, kz(a) - kz(b) = nu (b - a)(b + a) / (kz(a) + kz(b)), so
    # |kz(a) - kz(b)| <= nu max|krho| / min|kz| * |a - b|. A sign jump gives
    # |kz(a) - kz(b)| ~ 2 |kz|. The factor 2 below is margin for the discrete max/min.
    kt2, nu = kt2_of(name), nu_of(name, mode)
    arc = krho_arc(name, mode)
    assert abs(arc[0]) < 1e-12 * abs(arc[-1])  # starts at 0
    assert abs(arc[-1]) > scale_of(name, mode)  # ends beyond k_t/sqrt(nu)
    ks = [tl.kz(kt2, nu, krho) for krho in arc]
    lipschitz = 2.0 * nu * max(abs(q) for q in arc) / min(abs(k) for k in ks)
    max_step = max(abs(b - a) for a, b in zip(arc, arc[1:]))
    # the bound must be able to see a jump at every sample
    assert lipschitz * max_step < 0.1 * min(abs(k) for k in ks)
    for a, b, ka, kb in zip(arc, arc[1:], ks, ks[1:]):
        assert abs(kb - ka) <= lipschitz * abs(b - a), (name, mode, a, b, ka, kb)


@pytest.mark.parametrize("name,mode", MEDIUM_MODE)
def test_AA_017_radicand_condition(name, mode):
    kt2, nu = kt2_of(name), nu_of(name, mode)
    assert kt2.imag <= 0  # passive layer
    for krho in krho_all(name, mode):
        assert krho.real >= 0 and krho.imag >= 0  # closed first quadrant
        w = kt2 - nu * krho**2
        assert w.imag <= 0, (name, mode, krho, w)


# ---------------------------------------------------------------- AA-018


@pytest.mark.parametrize("name", ISOTROPIC)
def test_AA_018_product(name):
    eps, _, mu, _ = MEDIA[name]
    expected = ETA_0**2 * mu / eps
    for krho in krho_all(name, "e"):  # nu = 1: same samples for both modes
        ze = z_of(name, "e", krho)
        zh = z_of(name, "h", krho)
        assert rel_err(ze * zh, expected) <= REL, (name, krho)


def ratio_errors(name):
    """Rel errors of Z^e/Z^h against k_z^2 / (omega^2 mu_0 eps_0 mu eps) (AA-018, Q155),
    one k_z per sample passed to both modes, oracle in mpmath (50 digits)."""
    eps, _, mu, _ = MEDIA[name]
    out = []
    with mpmath.workdps(50):
        omega = mpmath.mpf(OMEGA)
        mu0 = mpmath.mpf(tl.MU_0)
        eps0 = mpmath.mpf(tl.EPS_0)
        mu_m = mpmath.mpc(complex(mu).real, complex(mu).imag)
        eps_m = mpmath.mpc(complex(eps).real, complex(eps).imag)
        for krho in krho_all(name, "e"):  # nu = 1: same samples for both modes
            k = tl.kz(kt2_of(name), nu_of(name, "e"), krho)
            ze = tl.z_char("e", k, OMEGA, eps, mu)
            zh = tl.z_char("h", k, OMEGA, eps, mu)
            ratio = mpmath.mpc(ze.real, ze.imag) / mpmath.mpc(zh.real, zh.imag)
            k_m = mpmath.mpc(k.real, k.imag)
            expected = k_m**2 / (omega**2 * mu0 * eps0 * mu_m * eps_m)
            out.append((krho, float(abs(ratio - expected) / abs(expected))))
    return out


@pytest.mark.parametrize("name", ISOTROPIC)
def test_AA_018_ratio(name):
    bad = [(krho, err) for krho, err in ratio_errors(name) if not err <= REL]
    assert not bad, (name, bad[:5])


@pytest.mark.parametrize("name", ISOTROPIC)
def test_AA_018_normal_incidence(name):
    eps, _, mu, _ = MEDIA[name]
    expected = ETA_0 * branch_sqrt(mu * eps) / eps
    for mode in MODES:
        z = z_of(name, mode, 0.0)
        assert rel_err(z, expected) <= REL, (name, mode)


def test_AA_018_mode_argument():
    for mode in ("E", "tm", "", None):
        with pytest.raises(ValueError):
            tl.z_char(mode, 1.0 + 0j, OMEGA, 1.0, 1.0)


def test_AA_018_vacuum_constants():
    """EPS_0, MU_0 are the fixed numbers of spec/conventions.md Sec. 2 rev. 4 (D69).

    Named after AA-018 (WP-01b Sec. 6): the constants have no entry of their own and
    Z^p is the entry that uses them. Exact comparison.
    """
    assert tl.EPS_0 == 8.8541878188e-12
    assert tl.MU_0 == 1.25663706127e-6


# ---------------------------------------------------------------- AA-061


def krho_pair(name_i, name_j, mode):
    """Samples of both media of a pair (k_rho is common to the two layers)."""
    return krho_all(name_i, mode) + krho_all(name_j, mode)


@pytest.mark.parametrize("name_i,name_j", PAIRS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_061_antisymmetry(name_i, name_j, mode):
    for krho in krho_pair(name_i, name_j, mode):
        z_i = z_of(name_i, mode, krho)
        z_j = z_of(name_j, mode, krho)
        g_ij = tl.gamma_interface(z_i, z_j)
        g_ji = tl.gamma_interface(z_j, z_i)
        assert abs(g_ij + g_ji) <= REL * abs(g_ij), (name_i, name_j, mode, krho)
        assert abs(tl.gamma_interface(z_i, z_i)) <= ABS
        assert abs(tl.gamma_interface(z_j, z_j)) <= ABS


@pytest.mark.parametrize(
    "name_i,name_j",
    [p for p in PAIRS if p[0] in NON_MAGNETIC_ISOTROPIC and p[1] in NON_MAGNETIC_ISOTROPIC],
)
def test_AA_061_normal_incidence(name_i, name_j):
    eps_i, eps_j = MEDIA[name_i][0], MEDIA[name_j][0]
    root_i, root_j = branch_sqrt(eps_i), branch_sqrt(eps_j)
    expected = (root_j - root_i) / (root_j + root_i)
    gammas = {}
    for mode in MODES:
        g = tl.gamma_interface(z_of(name_i, mode, 0.0), z_of(name_j, mode, 0.0))
        assert rel_err(g, expected) <= REL, (name_i, name_j, mode)
        gammas[mode] = g
    assert rel_err(gammas["e"], gammas["h"]) <= REL


@pytest.mark.parametrize("name,mode", MEDIUM_MODE)
def test_AA_061_pec(name, mode):
    # abs 1e-15 (tolerance of AA-061) on all samples: the complex division -z_j / z_j
    # is not exact for general complex z_j (spec issue WP-01-2, decided 2026-11-16).
    for krho in krho_all(name, mode):
        g = tl.gamma_interface(0.0, z_of(name, mode, krho))
        assert abs(g + 1.0) <= ABS, (name, mode, krho, g)


@pytest.mark.parametrize(
    "name_i,name_j", [p for p in PAIRS if p[0] in LOSSLESS and p[1] in LOSSLESS]
)
@pytest.mark.parametrize("mode", MODES)
def test_AA_061_magnitude(name_i, name_j, mode):
    checked = 0
    for krho in krho_real(name_i, mode) + krho_real(name_j, mode):
        k_i = tl.kz(kt2_of(name_i), nu_of(name_i, mode), krho)
        k_j = tl.kz(kt2_of(name_j), nu_of(name_j, mode), krho)
        if k_i.imag != 0 or k_j.imag != 0:
            continue  # only real k_z on both sides
        g = tl.gamma_interface(z_of(name_i, mode, krho), z_of(name_j, mode, krho))
        assert abs(g) <= 1.0 + REL, (name_i, name_j, mode, krho, g)
        checked += 1
    assert checked >= 3
