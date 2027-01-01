"""Rung 3 tests: spectral kernels G~^A_vv (AA-042), K~^Phi (AA-050) and the pair (AA-050a).

Work package: WP-03, Sec. 6.
Algorithm and test list: spec/algorithms/spectral-kernels.md Sec. 8. Tolerances from the
register entries (spec/register/AA-042.yaml, AA-050.yaml, AA-050a.yaml) and D77, D78.

- Closed-form, limit and error-model rows (homogeneous): no abs part (D77). AA-042 rel 1e-12;
  AA-050 rel 1e-14 max(100, kappa_c), kappa_c from the closed form. Oracles in mpmath
  (50 digits) from k_z, Z of `layer_constants` (D76, carried over by D77).
- Stack comparisons (symmetry, layer split, continuity), D77: abs part 1e-12 S^h/(omega mu0)
  (G) and 1e-12 (S^h + S^e) omega eps0/|k_rho|^2 (K), S^p of D73 per mode, the larger over the
  layers of all evaluation points; samples of D72 for both modes and |k_rho| >= 1e-3 k0.
- Stack limit: D78.
Stacks, points and samples: tests/rung2/rung2_samples.py (WP-02b Sec. 6), plus the media and
stacks proposed in WP-03 Sec. 6 (mu-uniaxial medium, homogeneous H2/H3 per medium, HM).
"""

import cmath
import math
import struct

import mpmath
import pytest
from rung2_samples import (
    ARC_STEP,
    K0,
    LOSSY,
    MAG,
    MEDIA,
    MODES,
    MU_UNI,
    OMEGA,
    SPLITS,
    STACKS,
    VAC,
    VI_STACKS,
    all_pairs,
    finite_ks,
    krho_arc,
    krho_vi_all,
    mpc,
    mpf,
    near_pec,
    points,
)
from test_tl_impedance import REL, log, phi_measure, port_measure

from pymom import kernels, ports, tl

# Tolerances of the register entries (spec/register/*.yaml, test.tolerance and test.oracle).
REL_042 = 1.0e-12  # AA-042 rel
ABS_042 = 1.0e-12  # AA-042 abs, in units of S^h / (omega mu0) (D77), stack comparisons only
KAPPA_REL = 1.0e-14  # AA-050: rel 1e-14 max(KAPPA_MIN, kappa_c) (spectral-kernels.md Sec. 8)
KAPPA_MIN = 100.0  # gives the register rel 1e-12 for kappa_c <= 100
ABS_050 = 1.0e-12  # AA-050 abs, in units of (S^h + S^e) omega eps0 / |k_rho|^2 (D77)
REL_LIMIT = 1.0e-5  # spectral-kernels.md Sec. 8 "Limit"
R_LO, R_HI = 3.98, 4.02  # spectral-kernels.md Sec. 8 "Finite limit in a stack", D78
ERR_MODEL_MAX = 10.0  # spectral-kernels.md Sec. 8 "Error model"
REL_CONST = 1.0e-3  # spectral-kernels.md Sec. 8 "Large k_rho", constants at 3000 k0
REL_DELTA = 1.0e-2  # spectral-kernels.md Sec. 8 "Large k_rho", 300 k0 against 3000 k0
EPS_MACH = 2.0**-52
KRHO_STACK_MIN = 1.0e-3 * K0  # D77: stack comparisons use |k_rho| >= 1e-3 k0 only

# ------------------------------------------------------------------- media and stacks

MEDIA_G = dict(MEDIA, **{"mu-uniaxial": MU_UNI})  # isotropic, magnetic, eps- and mu-uniaxial
MEDIA_K = {k: MEDIA[k] for k in ("vacuum", "eps4.34", "eps4.34_lossy", "eps10.2", "magnetic")}

# HM: magnetic half-space below a vacuum half-space, z_2 = 0 (WP-03 Sec. 6).
HM = tl.Stack([MAG, VAC], [0.0])


def homogeneous(layer, name):
    """H2 (two half-spaces of one medium, z_2 = 0) or H3 (z_2 = 0, z_3 = 1e-3)."""
    if name == "H2":
        return tl.Stack([layer, layer], [0.0])
    return tl.Stack([layer, layer, layer], [0.0, 1e-3])


def k_ref(layer):
    """Re k, k = k0 sqrt(mu_t eps_t) on the branch of AA-017 (WP-03 Sec. 6)."""
    return tl.kz(K0**2 * layer.mu_t * layer.eps_t, 1.0, 0.0).real


S_HOM = (1e-6, 1e-4, 1e-2, 0.3, 1.5, 10.0, 1e3)


def krho_homogeneous(st, layer):
    """k_rho of the homogeneous rows: S_HOM k_ref and every 10th arc point with
    |k_rho| >= 1e-6 k_ref (arc of the TE mode, the mode of G~^A_vv)."""
    kr = k_ref(layer)
    arc = [k for k in krho_arc(st, "h")[::ARC_STEP] if abs(k) >= 1e-6 * kr]
    return [s * kr for s in S_HOM] + arc


def krho_kernels(st):
    """k_rho of the stack comparisons (D77): the WP-02b samples of both modes (real, k_s
    (1 +- 1e-9) per lossless layer, every 10th arc point), without the finite-layer k_s of
    either mode (D72) and without |k_rho| < 1e-3 k0."""
    out = []
    for mode in MODES:
        for k in krho_vi_all(st, mode):
            if k not in out:
                out.append(k)
    bad = finite_ks(st, "e") + finite_ks(st, "h")
    return [k for k in out
            if abs(k) >= KRHO_STACK_MIN and all(abs(k - ks) > 1e-8 * ks for ks in bad)]


# ------------------------------------------------------------------- tolerance helpers


def s_mode(st, mode, krho, pts):
    """S^p of D73: max |Z_n^p| / 2 over the layers of the points `pts` (D77)."""
    _, zc, _ = tl.layer_constants(mode, st, OMEGA, krho)
    return max(abs(zc[st.layer_of(p) - 1]) for p in pts) / 2


def ok_g(val, ref, s_h):
    """D77, G~^A_vv: |G - ref| <= max(1e-12 |ref|, 1e-12 S^h / (omega mu0))."""
    return abs(val - ref) <= max(REL_042 * abs(ref), ABS_042 * s_h / (OMEGA * tl.MU_0))


def kappa_c(st, krho, z, zp):
    """kappa_c = (|V_i^h| + |V_i^e|) / |V_i^h - V_i^e| from the computed V_i (stacks,
    |k_rho| >= 1e-3 k0, spectral-kernels.md Sec. 8)."""
    vh = tl.v_i("h", st, OMEGA, krho, z, zp)
    ve = tl.v_i("e", st, OMEGA, krho, z, zp)
    num, den = abs(vh) + abs(ve), abs(vh - ve)
    if num == 0:  # V_i^h = V_i^e = 0 (pec plane): no cancellation, the abs part decides
        return 0.0
    if den == 0:  # exact zero of the difference: kappa_c -> inf (spectral-kernels.md Sec. 6)
        return math.inf
    return num / den


def ok_k(val, ref, s_h, s_e, krho, evals):
    """D77, K~^Phi: |K - ref| <= max(1e-14 max(100, kappa_c) |ref|,
    1e-12 (S^h + S^e) omega eps0 / |k_rho|^2). kappa_c is the larger over the evaluations
    `evals` = [(stack, z, z'), ...] (as S); it only loosens the bound, so it is computed only
    when the bound with kappa_c <= 100 fails."""
    err = abs(val - ref)
    abs_part = ABS_050 * (s_h + s_e) * OMEGA * tl.EPS_0 / abs(krho) ** 2
    if err <= max(KAPPA_REL * KAPPA_MIN * abs(ref), abs_part):
        return True
    kap = max(kappa_c(s, krho, z, zp) for s, z, zp in evals)
    return err <= max(KAPPA_REL * max(KAPPA_MIN, kap) * abs(ref), abs_part)


# ------------------------------------------------------------------- closed forms


def g_closed(mu_t, kz_h, z, zp):
    """G~^A_vv = mu_t exp(-j k_z^h |z - z'|) / (2 j k_z^h), homogeneous medium (mpmath)."""
    with mpmath.workdps(50):
        k = mpc(kz_h)
        return complex(mpc(mu_t) * mpmath.exp(-1j * k * abs(mpf(z) - mpf(zp))) / (2j * k))


def k_closed(eps_r, kz_e, z, zp):
    """K~^Phi = exp(-j k_z |z - z'|) / (2 j k_z eps_r), homogeneous isotropic medium."""
    with mpmath.workdps(50):
        k = mpc(kz_e)
        return complex(mpmath.exp(-1j * k * abs(mpf(z) - mpf(zp))) / (2j * k * mpc(eps_r)))


def kappa_closed(st, krho):
    """kappa_c = (|Z^h| + |Z^e|) / |Z^h - Z^e|, Z^h - Z^e = k_rho^2 / (omega eps0 eps_r k_z)
    (homogeneous isotropic; spectral-kernels.md Sec. 8). Not from the rounded difference."""
    kz_e, zc_e, _ = tl.layer_constants("e", st, OMEGA, krho)
    _, zc_h, _ = tl.layer_constants("h", st, OMEGA, krho)
    eps_r = st.layers[0].eps_t
    with mpmath.workdps(50):
        diff = mpc(krho) ** 2 / (mpf(OMEGA) * mpf(tl.EPS_0) * mpc(eps_r) * mpc(kz_e[0]))
        return float((abs(mpc(zc_h[0])) + abs(mpc(zc_e[0]))) / abs(diff))


def k_bound(kap):
    """AA-050 rel bound 1e-14 max(100, kappa_c) (no abs part, D77)."""
    return KAPPA_REL * max(KAPPA_MIN, kap)


# ------------------------------------------------------------------- AA-042, AA-050: closed forms


@pytest.mark.parametrize("hname", ["H2", "H3"])
@pytest.mark.parametrize("medium", MEDIA_G)
def test_AA_042_homogeneous(medium, hname):
    """G~^A_vv = mu_t exp(-j k_z^h |z-z'|) / (2 j k_z^h), all point pairs (spectral-kernels.md
    Sec. 8 first bullet; isotropic, magnetic, eps-uniaxial, mu-uniaxial)."""
    layer = MEDIA_G[medium]
    st = homogeneous(layer, hname)
    bad = []
    for krho in krho_homogeneous(st, layer):
        kz_h = tl.layer_constants("h", st, OMEGA, krho)[0][0]
        for z, zp in all_pairs(st):
            g = kernels.g_a_vv_spectral(st, OMEGA, krho, z, zp)
            o = g_closed(layer.mu_t, kz_h, z, zp)
            if not abs(g - o) <= REL_042 * abs(o):
                bad.append((krho, z, zp, abs(g - o) / abs(o)))
    assert not bad, bad[:5]


@pytest.mark.parametrize("hname", ["H2", "H3"])
@pytest.mark.parametrize("medium", MEDIA_K)
def test_AA_050_homogeneous(medium, hname):
    """K~^Phi = exp(-j k_z |z-z'|) / (2 j k_z eps_r), all point pairs, k_rho from 1e-6 k_ref;
    rel 1e-14 max(100, kappa_c), kappa_c from the closed form (Sec. 8 second bullet)."""
    layer = MEDIA_K[medium]
    st = homogeneous(layer, hname)
    bad = []
    for krho in krho_homogeneous(st, layer):
        kz_e = tl.layer_constants("e", st, OMEGA, krho)[0][0]
        tol = k_bound(kappa_closed(st, krho))
        for z, zp in all_pairs(st):
            k = kernels.k_phi_spectral(st, OMEGA, krho, z, zp)
            o = k_closed(layer.eps_t, kz_e, z, zp)
            if not abs(k - o) <= tol * abs(o):
                bad.append((krho, z, zp, abs(k - o) / abs(o), tol))
    assert not bad, bad[:5]


@pytest.mark.parametrize("medium", MEDIA_K)
def test_AA_050_limit(medium):
    """H3, k_rho = 1e-3 k_ref: K~^Phi against exp(-j k |z-z'|) / (2 j eps_r k), k = k_z at
    k_rho = 0; rel 1e-5 (Sec. 8 "Limit")."""
    layer = MEDIA_K[medium]
    st = homogeneous(layer, "H3")
    krho = 1e-3 * k_ref(layer)
    k0z = tl.layer_constants("e", st, OMEGA, 0.0)[0][0]
    bad = []
    for z, zp in all_pairs(st):
        k = kernels.k_phi_spectral(st, OMEGA, krho, z, zp)
        o = k_closed(layer.eps_t, k0z, z, zp)
        if not abs(k - o) <= REL_LIMIT * abs(o):
            bad.append((z, zp, abs(k - o) / abs(o)))
    assert not bad, bad[:5]


def test_AA_050_error_model():
    """H3 of eps = 4.34 (1 - 0.02j), all point pairs: error / (eps_mach kappa_c) <= 10 for
    k_rho/k0 in {1e-6, ..., 0.1} where kappa_c >= 100 (Sec. 8 "Error model")."""
    st = homogeneous(LOSSY, "H3")
    bad = []
    n_checked = 0
    for e in range(-6, 0):
        krho = 10.0**e * K0
        kap = kappa_closed(st, krho)
        if kap < KAPPA_MIN:
            continue
        kz_e = tl.layer_constants("e", st, OMEGA, krho)[0][0]
        for z, zp in all_pairs(st):
            k = kernels.k_phi_spectral(st, OMEGA, krho, z, zp)
            o = k_closed(LOSSY.eps_t, kz_e, z, zp)
            ratio = abs(k - o) / abs(o) / (EPS_MACH * kap)
            n_checked += 1
            if not ratio <= ERR_MODEL_MAX:
                bad.append((krho, z, zp, ratio))
    assert n_checked > 0
    assert not bad, bad[:5]


# ------------------------------------------------------------------- AA-050: stack limit

LIMIT_STACKS = ["M5", "MS", "SL", "P1", "HS", "PI"]
LIMIT_KRHO = (4e-2, 2e-2, 1e-2)


@pytest.mark.parametrize("name", LIMIT_STACKS)
@pytest.mark.parametrize("ray", ["real", "45deg"])
def test_AA_050_stack_limit(name, ray):
    """K~^Phi at k_rho = 4e-2, 2e-2, 1e-2 k0: |r| of the ratio of successive differences in
    [3.98, 4.02]; points on or within 1 ulp of a pec plane left out (Sec. 8, D78)."""
    st = VI_STACKS[name]
    pts = points(st)
    for n in range(1, st.n_layers + 1):  # electrically thin (Sec. 8)
        d = st.thickness(n)
        if d is not None:
            lay = st.layers[n - 1]
            assert K0 * d * math.sqrt(abs(lay.eps_t * lay.mu_t)) <= 1
    assert K0 * (max(pts) - min(pts)) <= 1
    phase = 1.0 if ray == "real" else cmath.exp(1j * math.pi / 4)
    bad = []
    n_checked = 0
    for z, zp in all_pairs(st):
        if near_pec(st, z) or near_pec(st, zp):
            continue
        k = [kernels.k_phi_spectral(st, OMEGA, c * K0 * phase, z, zp) for c in LIMIT_KRHO]
        r = abs((k[0] - k[1]) / (k[1] - k[2]))
        n_checked += 1
        if not R_LO <= r <= R_HI:
            bad.append((z, zp, r))
    assert n_checked > 0
    assert not bad, bad[:5]


# ------------------------------------------------------------------- stack comparisons (D77)


def kernel_g(st, krho, z, zp):
    return kernels.g_a_vv_spectral(st, OMEGA, krho, z, zp)


def kernel_k(st, krho, z, zp):
    return kernels.k_phi_spectral(st, OMEGA, krho, z, zp)


def check_symmetry(st, which):
    """kernel(z|z') = kernel(z'|z), all point pairs, samples of D77."""
    pairs = [(z, zp) for z, zp in all_pairs(st) if z != zp]
    bad = []
    for krho in krho_kernels(st):
        f = kernel_g if which == "g" else kernel_k
        val = {(z, zp): f(st, krho, z, zp) for z, zp in pairs}
        for z, zp in pairs:
            v, ref = val[(z, zp)], val[(zp, z)]
            s_h = s_mode(st, "h", krho, (z, zp))
            if which == "g":
                ok = ok_g(v, ref, s_h)
            else:
                s_e = s_mode(st, "e", krho, (z, zp))
                ok = ok_k(v, ref, s_h, s_e, krho, [(st, z, zp), (st, zp, z)])
            if not ok:
                bad.append((krho, z, zp, v, ref))
    return bad


@pytest.mark.parametrize("name", VI_STACKS)
def test_AA_042_symmetry(name):
    """G~^A_vv(z|z') = G~^A_vv(z'|z), all point pairs (Sec. 8 "Identity", from AA-024; weak,
    WP-03 Sec. 9 item 2); D77."""
    bad = check_symmetry(VI_STACKS[name], "g")
    assert not bad, bad[:5]


@pytest.mark.parametrize("name", VI_STACKS)
def test_AA_050_symmetry(name):
    """K~^Phi(z|z') = K~^Phi(z'|z), all point pairs (Sec. 8 "Identity"; weak); D77."""
    bad = check_symmetry(VI_STACKS[name], "k")
    assert not bad, bad[:5]


def check_split(st, sp, which):
    """Kernel of the split stack sp equals that of st, all point pairs of st, samples of D77
    of sp; S^p from st (same media at the same points)."""
    bad = []
    for krho in krho_kernels(sp):
        for z, zp in all_pairs(st):
            s_h = s_mode(st, "h", krho, (z, zp))
            if which == "g":
                v, ref = kernel_g(sp, krho, z, zp), kernel_g(st, krho, z, zp)
                ok = ok_g(v, ref, s_h)
            else:
                v, ref = kernel_k(sp, krho, z, zp), kernel_k(st, krho, z, zp)
                s_e = s_mode(st, "e", krho, (z, zp))
                ok = ok_k(v, ref, s_h, s_e, krho, [(st, z, zp), (sp, z, zp)])
            if not ok:
                bad.append((krho, z, zp, v, ref))
    return bad


@pytest.mark.parametrize("label,st,n,sp", SPLITS, ids=[s[0] for s in SPLITS])
def test_AA_042_layer_split(label, st, n, sp):
    """M5, SL with finite layer n cut at its midpoint: G~^A_vv unchanged (Sec. 8); D77."""
    bad = check_split(st, sp, "g")
    assert not bad, bad[:5]


@pytest.mark.parametrize("label,st,n,sp", SPLITS, ids=[s[0] for s in SPLITS])
def test_AA_050_layer_split(label, st, n, sp):
    """M5, SL with finite layer n cut at its midpoint: K~^Phi unchanged (Sec. 8); D77."""
    bad = check_split(st, sp, "k")
    assert not bad, bad[:5]


def check_continuity(st, which):
    """Kernel at z_k and nextafter(z_k, -inf), every interface, in z and in z'; D77 with S^p
    over the layers of all three evaluation points."""
    f = kernel_g if which == "g" else kernel_k
    bad = []
    for krho in krho_kernels(st):
        for zk in st.heights[1:-1]:
            below = math.nextafter(zk, -math.inf)
            for other in points(st):
                pts = (zk, below, other)
                s_h = s_mode(st, "h", krho, pts)
                s_e = s_mode(st, "e", krho, pts) if which == "k" else None
                for at, bl in (((zk, other), (below, other)), ((other, zk), (other, below))):
                    ref = f(st, krho, *at)
                    v = f(st, krho, *bl)
                    if which == "g":
                        ok = ok_g(v, ref, s_h)
                    else:
                        ok = ok_k(v, ref, s_h, s_e, krho, [(st, *at), (st, *bl)])
                    if not ok:
                        bad.append((zk, krho, at, v, ref))
    return bad


INTERFACE_STACKS = [k for k in VI_STACKS if VI_STACKS[k].n_layers > 1]


@pytest.mark.parametrize("name", INTERFACE_STACKS)
def test_AA_042_continuity(name):
    """G~^A_vv continuous in z and z' across every interface (Sec. 8 "Continuity"); D77."""
    bad = check_continuity(VI_STACKS[name], "g")
    assert not bad, bad[:5]


@pytest.mark.parametrize("name", INTERFACE_STACKS)
def test_AA_050_continuity(name):
    """K~^Phi continuous in z and z' across every interface (Sec. 8 "Continuity"); D77."""
    bad = check_continuity(VI_STACKS[name], "k")
    assert not bad, bad[:5]


# ------------------------------------------------------------------- large k_rho (Sec. 6.2)


def c_same(layer):
    """Row "z, z' inside one layer": C_G = mu_r/2, C_K = 1/(2 eps_r)."""
    return layer.mu_t / 2, 1 / (2 * layer.eps_t)


def c_two(la, lb):
    """Rows "adjacent layers" and "z = z' on the interface": C_G = mu_a mu_b/(mu_a + mu_b),
    C_K = 1/(eps_a + eps_b)."""
    return la.mu_t * lb.mu_t / (la.mu_t + lb.mu_t), 1 / (la.eps_t + lb.eps_t)


M5 = STACKS["M5"]
HS = STACKS["HS"]
Z4 = M5.heights[3]
Z5 = M5.heights[4]

# (label, stack, z, z', (C_G, C_K) or None for "layers further apart") - WP-03 Sec. 6.
LARGE_CASES = [
    ("HS-same", HS, -1e-3, -1e-3 + 1e-5, c_same(HS.layers[0])),
    ("HM-same", HM, -1e-3, -1e-3 + 1e-5, c_same(HM.layers[0])),
    ("HS-adjacent", HS, -5e-6, 5e-6, c_two(*HS.layers)),
    ("HM-adjacent", HM, -5e-6, 5e-6, c_two(*HM.layers)),
    ("M5-adjacent", M5, Z4 - 5e-6, Z4 + 5e-6, c_two(M5.layers[2], M5.layers[3])),
    ("HS-interface", HS, 0.0, 0.0, c_two(*HS.layers)),
    ("HM-interface", HM, 0.0, 0.0, c_two(*HM.layers)),
    ("M5-interface", M5, Z4, Z4, c_two(M5.layers[2], M5.layers[3])),
    ("M5-apart", M5, Z4 - 1e-5, Z5 + 1e-5, None),
]


def margin(st, z, zp, krho):
    """Reflection margin of WP-03 Sec. 6: k_rho (2 x distance from z or z' to the nearest
    interface other than one between z and z' - |z - z'|)."""
    lo, hi = min(z, zp), max(z, zp)
    others = [h for h in st.heights if math.isfinite(h) and not lo <= h <= hi]
    dist = min(min(abs(z - h), abs(zp - h)) for h in others) if others else math.inf
    return krho * (2 * dist - abs(z - zp))


def check_large(which, label, st, z, zp, consts):
    # Conditions of WP-03 Sec. 6: isotropic layers (those from the layer of z to that of z'),
    # k0 |z - z'| <= 0.2, reflection margins.
    m, n = sorted((st.layer_of(z), st.layer_of(zp)))
    assert all(lay.eps_t == lay.eps_z and lay.mu_t == lay.mu_z for lay in st.layers[m - 1:n])
    assert K0 * abs(z - zp) <= 0.2
    if consts is not None:
        # The margin formula is negative for the "layers further apart" geometry of WP-03
        # Sec. 6 (2 x 0.49 mm - 1.02 mm); not checked there (spec issue WP-03-1).
        assert margin(st, z, zp, 3000 * K0) >= 7
        assert margin(st, z, zp, 300 * K0) >= 5
    f = kernel_g if which == "g" else kernel_k

    def scaled(krho):
        return krho * math.exp(krho * abs(z - zp)) * f(st, krho, z, zp)

    s300, s3000 = scaled(300 * K0), scaled(3000 * K0)
    bad = []
    if not abs(s300 - s3000) <= REL_DELTA * abs(s3000):
        bad.append(("300/3000", s300, s3000))
    if consts is not None:
        c = consts[0] if which == "g" else consts[1]
        if not abs(s3000 - c) <= REL_CONST * abs(c):
            bad.append(("constant", s3000, c, abs(s3000 - c) / abs(c)))
    return bad


@pytest.mark.parametrize("label,st,z,zp,consts", LARGE_CASES, ids=[c[0] for c in LARGE_CASES])
def test_AA_042_large_krho(label, st, z, zp, consts):
    """k_rho exp(k_rho |z-z'|) G~^A_vv at 3000 k0 against C_G (Sec. 6.2, three rows), rel 1e-3;
    300 k0 against 3000 k0, rel 1e-2 (delta = 1); layers further apart: only the latter."""
    bad = check_large("g", label, st, z, zp, consts)
    assert not bad, bad


@pytest.mark.parametrize("label,st,z,zp,consts", LARGE_CASES, ids=[c[0] for c in LARGE_CASES])
def test_AA_050_large_krho(label, st, z, zp, consts):
    """k_rho exp(k_rho |z-z'|) K~^Phi at 3000 k0 against C_K (Sec. 6.2, three rows), rel 1e-3;
    300 k0 against 3000 k0, rel 1e-2 (delta = 1); layers further apart: only the latter."""
    bad = check_large("k", label, st, z, zp, consts)
    assert not bad, bad


# ------------------------------------------------------------------- argument check (D11)

FUNCS = {
    "AA_042": kernels.g_a_vv_spectral,
    "AA_050": kernels.k_phi_spectral,
    "AA_050a": kernels.spectral_kernels,
}


def check_arguments(func):
    st = STACKS["M5"]
    for krho in (0.0, 1e-170, 1e-155):
        with pytest.raises(ValueError):
            func(st, OMEGA, krho, 1e-4, 5e-4)
    func(st, OMEGA, 1e-149, 1e-4, 5e-4)  # does not raise


def test_AA_042_argument_check():
    """|k_rho| in {0, 1e-170, 1e-155} rad/m raises ValueError, 1e-149 does not (D11, Q103)."""
    check_arguments(FUNCS["AA_042"])


def test_AA_050_argument_check():
    """As test_AA_042_argument_check, for k_phi_spectral (D11)."""
    check_arguments(FUNCS["AA_050"])


def test_AA_050a_argument_check():
    """As test_AA_042_argument_check, for spectral_kernels (D11)."""
    check_arguments(FUNCS["AA_050a"])


# ------------------------------------------------------------------- AA-050a: pair


def bits(c):
    return struct.pack("<dd", c.real, c.imag)


@pytest.mark.parametrize("name", ["M5", "SL", "HS", "H3"])
def test_AA_050a_pair(name):
    """`spectral_kernels` returns bit for bit the numbers of `g_a_vv_spectral` and
    `k_phi_spectral`; all samples of both modes at or above the floor (k_s included), all point
    pairs (AA-050a, abs 0)."""
    st = STACKS[name]
    samples = []
    for mode in MODES:
        for k in krho_vi_all(st, mode):
            if abs(k) >= kernels.KRHO_MIN and k not in samples:
                samples.append(k)
    bad = []
    for krho in samples:
        for z, zp in all_pairs(st):
            g, k = kernels.spectral_kernels(st, OMEGA, krho, z, zp)
            g1 = kernels.g_a_vv_spectral(st, OMEGA, krho, z, zp)
            k1 = kernels.k_phi_spectral(st, OMEGA, krho, z, zp)
            if bits(g) != bits(g1) or bits(k) != bits(k1):
                bad.append((krho, z, zp, g, g1, k, k1))
    assert not bad, bad[:5]


# ---------------------------------------- AA-050a, AA-028: values unchanged by WP-08f (A7)

MM_08F = 1.0e-3
UM_08F = 1.0e-6
OMEGA_08F = 2.0 * math.pi * 2.5e9
K0_08F = OMEGA_08F * math.sqrt(tl.MU_0 * tl.EPS_0)
KRHO_08F = (0.0 + 0j, 0.37 * K0_08F, 2.9 * K0_08F, 50.0 * K0_08F, (0.8 + 0.4j) * K0_08F,
            (3.1 + 0.05j) * K0_08F)
"""The k_rho of WP-08f test g (those of test f, at 2.5 GHz); index into it in REFS_050A."""
STACKS_08F = {
    "SP": (tl.Stack([LOSSY, VAC], [0.8 * MM_08F], "pec", "halfspace", z_bottom=0.0),
           0.8 * MM_08F),
    "MASK": (tl.Stack([LOSSY, tl.Layer(3.5 * (1 - 0.025j), 3.5 * (1 - 0.025j), 1.0, 1.0), VAC],
                      [0.8 * MM_08F, 0.8 * MM_08F + 20.0 * UM_08F], "pec", "halfspace",
                      z_bottom=0.0),
             0.8 * MM_08F + 20.0 * UM_08F),
    "UNI": (tl.Stack([tl.Layer(4.3 - 0.01j, 3.1 - 0.008j, 1.0, 1.0), VAC], [0.8 * MM_08F],
                     "pec", "halfspace", z_bottom=0.0),
            0.8 * MM_08F),
}
"""SP, MASK (as the rung 6 tests) and UNI (WP-08f test f) with the z_p of the port kernel (the
first interface; MASK: the top of the mask, a span with a cut inside)."""

# WP-08f Sec. 6.2 g: printed at the base commit 1a54dd2 (design/top-level) before any change to
# pymom/, by the throwaway script (not published). Key (stack, index into
# KRHO_08F, z, z'): (spectral_kernels G, spectral_kernels K, k_phi_spectral, g_a_vv_spectral);
# key (stack, index, "p"): voltage_kernel_spectral(stack, omega, krho, 0.0, z_p, z_p).
REFS_050A = {
    ('SP', 0, "p"): complex(0.00018455660935417297, -4.0706230267410335e-06),
    ('SP', 1, 0.0008, 0.0008): (
        complex(0.0008007516300326182, -3.1300812626863324e-05),
        complex(0.00018698877698129112, 2.336301211591895e-05),
        complex(0.00018698877698129112, 2.336301211591895e-05),
        complex(0.0008007516300326182, -3.1300812626863324e-05),
    ),
    ('SP', 1, 0.0004, 0.0008): (
        complex(0.00040074539544583183, -1.5672509046419185e-05),
        complex(9.35809844606154e-05, 1.1690512687485146e-05),
        complex(9.35809844606154e-05, 1.1690512687485146e-05),
        complex(0.00040074539544583183, -1.5672509046419185e-05),
    ),
    ('SP', 1, "p"): complex(0.00018451489930121207, -4.397543652586765e-06),
    ('SP', 2, 0.0008, 0.0008): (
        complex(0.0007165339147113723, -3.25946590954112e-08),
        complex(0.00017286207790094508, 3.5645502376783577e-06),
        complex(0.00017286207790094508, 3.5645502376783577e-06),
        complex(0.0007165339147113723, -3.25946590954112e-08),
    ),
    ('SP', 2, 0.0004, 0.0008): (
        complex(0.00035794694505372684, -2.3102515620878975e-08),
        complex(8.635387075592967e-05, 1.779037904583872e-06),
        complex(8.635387075592967e-05, 1.779037904583872e-06),
        complex(0.00035794694505372684, -2.3102515620878975e-08),
    ),
    ('SP', 2, "p"): complex(0.00018121393861618396, 3.508867883559124e-06),
    ('SP', 3, 0.0008, 0.0008): (
        complex(0.00018805885252624367, -1.448468628642244e-09),
        complex(6.97386725967736e-05, 1.1399878418651994e-06),
        complex(6.97386725967736e-05, 1.1399878418651994e-06),
        complex(0.00018805885252624367, -1.448468628642244e-09),
    ),
    ('SP', 3, 0.0004, 0.0008): (
        complex(5.8766345149826206e-05, -1.2879199063511788e-09),
        complex(2.1792581427183977e-05, 3.559240425449771e-07),
        complex(2.1792581427183977e-05, 3.559240425449771e-07),
        complex(5.8766345149826206e-05, -1.2879199063511788e-09),
    ),
    ('SP', 3, "p"): complex(6.978463474664214e-05, 1.1395437466784814e-06),
    ('SP', 4, 0.0008, 0.0008): (
        complex(0.0007879513463593089, -2.7036126902500634e-05),
        complex(0.00017658906659965133, 2.2584511502701288e-05),
        complex(0.00017658906659965133, 2.2584511502701288e-05),
        complex(0.0007879513463593089, -2.7036126902500634e-05),
    ),
    ('SP', 4, 0.0004, 0.0008): (
        complex(0.0003943077389430332, -1.359250906587027e-05),
        complex(8.837124246676238e-05, 1.1287721436141816e-05),
        complex(8.837124246676238e-05, 1.1287721436141816e-05),
        complex(0.0003943077389430332, -1.359250906587027e-05),
    ),
    ('SP', 4, "p"): complex(0.00018666064838957945, -3.945268341457963e-06),
    ('SP', 5, 0.0008, 0.0008): (
        complex(0.0007104250166314165, -1.543318498135372e-06),
        complex(0.00017292664326469922, 3.5451633458741374e-06),
        complex(0.00017292664326469922, 3.5451633458741374e-06),
        complex(0.0007104250166314165, -1.543318498135372e-06),
    ),
    ('SP', 5, 0.0004, 0.0008): (
        complex(0.00035480189219473993, -8.016640162390907e-07),
        complex(8.636354287254625e-05, 1.763012309335359e-06),
        complex(8.636354287254625e-05, 1.763012309335359e-06),
        complex(0.00035480189219473993, -8.016640162390907e-07),
    ),
    ('SP', 5, "p"): complex(0.00018057737480114424, 3.3332002723462534e-06),
    ('MASK', 0, "p"): complex(0.00019027942289208492, -4.369156928636821e-06),
    ('MASK', 1, 0.00082, 0.00082): (
        complex(0.0008207789882614463, -3.2889756074014e-05),
        complex(0.00019288547696255052, 2.4399464811731766e-05),
        complex(0.00019288547696255052, 2.4399464811731766e-05),
        complex(0.0008207789882614463, -3.2889756074014e-05),
    ),
    ('MASK', 1, 0.0004, 0.00082): (
        complex(0.0004007743528320026, -1.6067760410970404e-05),
        complex(9.364418781758798e-05, 1.191148702912651e-05),
        complex(9.364418781758798e-05, 1.191148702912651e-05),
        complex(0.0004007743528320026, -1.6067760410970404e-05),
    ),
    ('MASK', 1, "p"): complex(0.000190234604184883, -4.7129344433554675e-06),
    ('MASK', 2, 0.00082, 0.00082): (
        complex(0.0007324725186342193, -3.493078835931686e-08),
        complex(0.00017798152122522315, 3.69835024063238e-06),
        complex(0.00017798152122522315, 3.69835024063238e-06),
        complex(0.0007324725186342193, -3.493078835931686e-08),
    ),
    ('MASK', 2, 0.0004, 0.00082): (
        complex(0.00035696282540837365, -2.428317480116058e-08),
        complex(8.620729845730296e-05, 1.7766110724900003e-06),
        complex(8.620729845730296e-05, 1.7766110724900003e-06),
        complex(0.00035696282540837365, -2.428317480116058e-08),
    ),
    ('MASK', 2, "p"): complex(0.000186717913375192, 3.6392460892902532e-06),
    ('MASK', 3, 0.00082, 0.00082): (
        complex(0.00018834527950457674, -1.4660299125899415e-09),
        complex(7.115151564750233e-05, 1.1873363671078626e-06),
        complex(7.115151564750233e-05, 1.1873363671078626e-06),
        complex(0.00018834527950457674, -1.4660299125899415e-09),
    ),
    ('MASK', 3, 0.0004, 0.00082): (
        complex(5.5768518118711975e-05, -1.2726569864571239e-09),
        complex(2.0812350095076464e-05, 3.4046938113354825e-07),
        complex(2.0812350095076464e-05, 3.4046938113354825e-07),
        complex(5.5768518118711975e-05, -1.2726569864571239e-09),
    ),
    ('MASK', 3, "p"): complex(7.119828949118071e-05, 1.1868915845862999e-06),
    ('MASK', 4, 0.00082, 0.00082): (
        complex(0.0008073383147601158, -2.839331981966063e-05),
        complex(0.0001819801304932917, 2.3604187219419366e-05),
        complex(0.0001819801304932917, 2.3604187219419366e-05),
        complex(0.0008073383147601158, -2.839331981966063e-05),
    ),
    ('MASK', 4, 0.0004, 0.00082): (
        complex(0.0003941776886603833, -1.3930145315446163e-05),
        complex(8.830740239080348e-05, 1.1507381159208774e-05),
        complex(8.830740239080348e-05, 1.1507381159208774e-05),
        complex(0.0003941776886603833, -1.3930145315446163e-05),
    ),
    ('MASK', 4, "p"): complex(0.0001924938961602035, -4.239180566626922e-06),
    ('MASK', 5, 0.00082, 0.00082): (
        complex(0.0007260784251824972, -1.615912487609997e-06),
        complex(0.00017804257744299305, 3.6759994974383538e-06),
        complex(0.00017804257744299305, 3.6759994974383538e-06),
        complex(0.0007260784251824972, -1.615912487609997e-06),
    ),
    ('MASK', 5, 0.0004, 0.00082): (
        complex(0.00035374739488085546, -8.201603913044752e-07),
        complex(8.621453817097738e-05, 1.7594316898971346e-06),
        complex(8.621453817097738e-05, 1.7594316898971346e-06),
        complex(0.00035374739488085546, -8.201603913044752e-07),
    ),
    ('MASK', 5, "p"): complex(0.00018604346801897478, 3.453042244974128e-06),
    ('UNI', 0, "p"): complex(0.00025828649519582617, -1.0187784938201182e-05),
    ('UNI', 1, 0.0008, 0.0008): (
        complex(0.000800735683752719, -3.126331282697144e-05),
        complex(0.0002604569630727972, 1.3931337823382357e-05),
        complex(0.0002604569630727972, 1.3931337823382357e-05),
        complex(0.000800735683752719, -3.126331282697144e-05),
    ),
    ('UNI', 1, 0.0004, 0.0008): (
        complex(0.00040073415681446574, -1.5646840539418682e-05),
        complex(0.0001303802330979709, 6.970373745977036e-06),
        complex(0.0001303802330979709, 6.970373745977036e-06),
        complex(0.00040073415681446574, -1.5646840539418682e-05),
    ),
    ('UNI', 1, "p"): complex(0.00025823060451149563, -1.0497339994904168e-05),
    ('UNI', 2, 0.0008, 0.0008): (
        complex(0.0007165188963059393, -3.754952488841239e-09),
        complex(0.00024328540039969117, 6.279957371175351e-07),
        complex(0.00024328540039969117, 6.279957371175351e-07),
        complex(0.0007165188963059393, -3.754952488841239e-09),
    ),
    ('UNI', 2, 0.0004, 0.0008): (
        complex(0.0003579363003213885, -2.661439510691393e-09),
        complex(0.00012147658296014275, 3.1317238009080966e-07),
        complex(0.00012147658296014275, 3.1317238009080966e-07),
        complex(0.0003579363003213885, -2.661439510691393e-09),
    ),
    ('UNI', 2, "p"): complex(0.000250379711098195, 6.181094939475992e-07),
    ('UNI', 3, 0.0008, 0.0008): (
        complex(0.00018805818505256196, -1.6687219547559713e-10),
        complex(8.117747871977659e-05, 1.5736061353477491e-07),
        complex(8.117747871977659e-05, 1.5736061353477491e-07),
        complex(0.00018805818505256196, -1.6687219547559713e-10),
    ),
    ('UNI', 3, 0.0004, 0.0008): (
        complex(5.876575166463426e-05, -1.4837554179935523e-10),
        complex(2.1800240233750608e-05, 3.932684944787113e-08),
        complex(2.1800240233750608e-05, 3.932684944787113e-08),
        complex(5.876575166463426e-05, -1.4837554179935523e-10),
    ),
    ('UNI', 3, "p"): complex(8.120294760413147e-05, 1.572958777397171e-07),
    ('UNI', 4, 0.0008, 0.0008): (
        complex(0.0007879355723071555, -2.6999978580177696e-05),
        complex(0.0002515640655862923, 1.3387669501664967e-05),
        complex(0.0002515640655862923, 1.3387669501664967e-05),
        complex(0.0007879355723071555, -2.6999978580177696e-05),
    ),
    ('UNI', 4, 0.0004, 0.0008): (
        complex(0.0003942966119249243, -1.356764414453092e-05),
        complex(0.00012591735982302312, 6.673215007553132e-06),
        complex(0.00012591735982302312, 6.673215007553132e-06),
        complex(0.0003942966119249243, -1.356764414453092e-05),
    ),
    ('UNI', 4, "p"): complex(0.0002603490204287902, -9.817136136773986e-06),
    ('UNI', 5, 0.0008, 0.0008): (
        complex(0.0007104103800430127, -1.5149126565411976e-06),
        complex(0.00024278625489661764, 4.889710767843648e-07),
        complex(0.00024278625489661764, 4.889710767843648e-07),
        complex(0.0007104103800430127, -1.5149126565411976e-06),
    ),
    ('UNI', 5, 0.0004, 0.0008): (
        complex(0.0003547914826370776, -7.81489998746642e-07),
        complex(0.00012118301015541211, 2.321780978592304e-07),
        complex(0.00012118301015541211, 2.321780978592304e-07),
        complex(0.0003547914826370776, -7.81489998746642e-07),
    ),
    ('UNI', 5, "p"): complex(0.00024926852582605037, 3.3946217165031747e-07),
}


def test_AA_050a_unchanged():
    """AA-050a, AA-028 (WP-08f Sec. 6.2 g; D130): `spectral_kernels` (both values),
    `k_phi_spectral`, `g_a_vv_spectral` (k_rho != 0) and `ports.voltage_kernel_spectral` (z_g = 0
    on the `pec` plane, z' = z_p) on SP, MASK and UNI at 2.5 GHz, the six k_rho of KRHO_08F and
    two (z, z') per stack (same level; two levels) against the values printed at the base commit
    (REFS_050A), within the limits of D171 since WP-10d-1 (V_i from impedances, AA-062a): G~^A
    relative, K~^Phi and P~^Phi times the cancellation of their formulas. The pair and the single
    functions stay equal (`==`)."""
    seen = 0
    worst = 0.0
    for key, want in REFS_050A.items():
        name, index = key[:2]
        stack, z_p = STACKS_08F[name]
        krho = KRHO_08F[index]
        if key[2] == "p":
            got = ports.voltage_kernel_spectral(stack, OMEGA_08F, krho, 0.0, z_p, z_p)
            ratio = abs(got - want) / port_measure(stack, OMEGA_08F, krho, 0.0, z_p, z_p)
        else:
            z, zp = key[2:]
            got = kernels.spectral_kernels(stack, OMEGA_08F, krho, z, zp) + (
                kernels.k_phi_spectral(stack, OMEGA_08F, krho, z, zp),
                kernels.g_a_vv_spectral(stack, OMEGA_08F, krho, z, zp))
            assert got[:2] == got[:1:-1], key
            size = phi_measure(*(tl.v_i(mode, stack, OMEGA_08F, krho, z, zp) for mode in "he"),
                               OMEGA_08F, krho)
            ratio = max(abs(got[0] - want[0]) / abs(want[0]), abs(got[1] - want[1]) / size)
        worst = max(worst, ratio)
        assert ratio <= REL, key
        seen += 1
    log("test_AA_050a_unchanged", "all", worst=worst, tol=REL)
    assert seen == 3 * (6 + 5 * 2)
