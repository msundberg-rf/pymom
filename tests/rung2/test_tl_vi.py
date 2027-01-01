"""Rung 2 tests, second part: V_i in the same and in different layers.

Work package: WP-02b, Sec. 6.
Register entries: AA-062, AA-067, AA-068, AA-069, AA-022, AA-024; each test uses the
`test.tolerance` of the entry it is named after.

V_i comparisons (D73): |V - oracle| <= max(rel |oracle|, abs S), S = max(|Z_m|, |Z_n|)/2 of
the layers containing z and z'. Samples (D72): every V_i value comparison leaves out the
k_s (1 +- 1e-9) samples of the lossless finite layers; the k_s samples of half-space layers
stay in. Closed-form oracles in mpmath (50 digits) from k_z, Z of `layer_constants` (D76).
Stacks and k_rho samples: tests/rung2/rung2_samples.py (WP-02a Sec. 6), plus PI and PI-lossy.
"""

import cmath
import math

import mpmath
import pytest
from rung2_samples import (
    ARC_STEP,
    E102,
    LOSSY,
    MAG,
    MODES,
    OMEGA,
    SPLITS,
    VI_STACKS,
    all_pairs,
    close,
    close_s,
    finite_layers,
    krho_arc,
    krho_no_branch,
    krho_regular,
    krho_vi,
    krho_vi_all,
    mpc,
    mpf,
    near_pec,
    pec_planes,
    points,
    recursions,
    scale_s,
)

from pymom import tl

# Tolerances of the register entries (spec/register/*.yaml, test.tolerance).
TOL_062 = dict(rel=1.0e-12, abs_s=1.0e-12)  # abs in units of S (D73)
TOL_067 = dict(rel=1.0e-12, abs_s=1.0e-12)
TOL_024 = dict(rel=1.0e-12, abs_s=1.0e-12)
TOL_068 = dict(rel=1.0e-12)
TOL_069 = dict(rel=1.0e-13)

PEC_STACKS = [k for k, st in VI_STACKS.items() if "pec" in (st.bottom, st.top)]

# ------------------------------------------------------------------- helpers


def layer_args(st, n, rec):
    """Arguments of `v_i_same_layer` for layer n (1-based) from `recursions` output."""
    kz, zc, t, gl, gr = rec
    i = n - 1
    return kz[i], zc[i], gl[i], gr[i], t[i], st.heights[i], st.heights[i + 1]


def same_layer_pairs(st, n):
    pts = [z for z in points(st) if st.layer_of(z) == n]
    return [(z, zp) for z in pts for zp in pts]


def check_v_i(mode, st, oracle, tol, pairs=None, samples=None):
    """Compare `v_i` with oracle(kz, zc, z, zp, m, n) over point pairs and samples (D73)."""
    bad = []
    pairs = all_pairs(st) if pairs is None else pairs
    for krho in (krho_vi(st, mode) if samples is None else samples):
        kz, zc, _ = tl.layer_constants(mode, st, OMEGA, krho)
        for z, zp in pairs:
            m, n = st.layer_of(z), st.layer_of(zp)
            v = tl.v_i(mode, st, OMEGA, krho, z, zp)
            o = oracle(kz, zc, z, zp, m, n)
            if not close_s(v, o, scale_s(zc, m, n), **tol):
                bad.append((m, n, krho, z, zp, v, o))
    return bad


# ------------------------------------------------------------------- AA-062


def oracle_homogeneous(kz, zc, z, zp):
    with mpmath.workdps(50):
        return complex(mpc(zc) / 2 * mpmath.exp(-1j * mpc(kz) * abs(mpf(z) - mpf(zp))))


@pytest.mark.parametrize("name", ["H2", "H3"])
@pytest.mark.parametrize("mode", MODES)
def test_AA_062_homogeneous(name, mode):
    """All point pairs through `v_i` (same and different layers), and same-layer pairs through
    `v_i_same_layer`, against (Z/2) exp(-j k_z |z - z'|) (tlgf.md Sec. 8 first item)."""
    st = VI_STACKS[name]
    bad = check_v_i(mode, st, lambda kz, zc, z, zp, m, n: oracle_homogeneous(kz[0], zc[0], z, zp),
                    TOL_062)
    for krho in krho_vi(st, mode):
        rec = recursions(mode, st, krho)
        kz, zc = rec[0], rec[1]
        for n in range(1, st.n_layers + 1):
            args = layer_args(st, n, rec)
            for z, zp in same_layer_pairs(st, n):
                v = tl.v_i_same_layer(*args[:5], z, zp, *args[5:])
                o = oracle_homogeneous(kz[n - 1], zc[n - 1], z, zp)
                if not close_s(v, o, scale_s(zc, n, n), **TOL_062):
                    bad.append((n, krho, z, zp, abs(v - o) / abs(o)))
    assert not bad, bad[:5]


@pytest.mark.parametrize("mode", MODES)
def test_AA_062_two_halfspaces(mode):
    """HS: source and observation in the same half-space; one reflection term, Gamma from
    AA-061 (tlgf.md Sec. 8 second item)."""
    st = VI_STACKS["HS"]
    z2 = st.heights[1]
    bad = []
    for krho in krho_vi(st, mode):
        rec = recursions(mode, st, krho)
        kz, zc = rec[0], rec[1]
        for n in (1, 2):
            args = layer_args(st, n, rec)
            for z, zp in same_layer_pairs(st, n):
                v = tl.v_i_same_layer(*args[:5], z, zp, *args[5:])
                with mpmath.workdps(50):
                    k, zn = mpc(kz[n - 1]), mpc(zc[n - 1])
                    zo = mpc(zc[2 - n])  # the other half-space
                    g = (zo - zn) / (zo + zn)  # Gamma seen from layer n looking into the other
                    if n == 1:
                        length = 2 * mpf(z2) - mpf(z) - mpf(zp)
                    else:
                        length = mpf(z) + mpf(zp) - 2 * mpf(z2)
                    o = complex(zn / 2 * (mpmath.exp(-1j * k * abs(mpf(z) - mpf(zp)))
                                          + g * mpmath.exp(-1j * k * length)))
                if not close_s(v, o, scale_s(zc, n, n), **TOL_062):
                    bad.append((n, krho, z, zp, abs(v - o) / abs(o)))
    assert not bad, bad[:5]


def halfspace_layers(st):
    return [n for n in range(1, st.n_layers + 1) if st.thickness(n) is None]


@pytest.mark.parametrize("name", [k for k in VI_STACKS if halfspace_layers(VI_STACKS[k])])
@pytest.mark.parametrize("mode", MODES)
def test_AA_062_skipped_terms(name, mode):
    """In a half-space layer the gamma_ns that are None belong to R_ns that are exactly 0, and
    `v_i_same_layer` is finite (tlgf.md Sec. 4 step 6, Sec. 6 row 3). All k_s samples in."""
    st = VI_STACKS[name]
    bad = []
    for krho in krho_vi_all(st, mode):
        rec = recursions(mode, st, krho)
        for n in halfspace_layers(st):
            args = layer_args(st, n, rec)
            r = tl.r_coeffs(args[2], args[3])
            for z, zp in same_layer_pairs(st, n):
                gam = tl.path_lengths(z, zp, args[5], args[6])
                for s in range(4):
                    if gam[s] is None and r[s] != 0:
                        bad.append(("R != 0", n, s + 1, krho, z, zp, r[s]))
                v = tl.v_i_same_layer(*args[:5], z, zp, *args[5:])
                if not cmath.isfinite(v):
                    bad.append(("not finite", n, krho, z, zp, v))
    assert not bad, bad[:5]


# ------------------------------------------------------------------- AA-068


def finite_layer_samples(st, mode, samples):
    """(Gamma-left_k, t_k, theta_k) for every finite layer k and k_rho sample."""
    out = []
    for krho in samples:
        kz, _, t, gl, _ = recursions(mode, st, krho)
        for k in finite_layers(st):
            theta = cmath.exp(-1j * kz[k - 1] * st.thickness(k))
            out.append((k, krho, gl[k - 1], t[k - 1], theta))
    return out


@pytest.mark.parametrize("name", [k for k in VI_STACKS if finite_layers(VI_STACKS[k])])
@pytest.mark.parametrize("mode", MODES)
def test_AA_068_no_reflection(name, mode):
    """Gamma-left_k = 0 fed directly gives T_k = theta_k (weak, WP-02b Sec. 9 item 6)."""
    st = VI_STACKS[name]
    bad = []
    for k, krho, _, t, theta in finite_layer_samples(st, mode, krho_vi_all(st, mode, 1)):
        v = tl.t_section(0j, t, theta)
        if not close(v, theta, **TOL_068):
            bad.append((k, krho, v, theta))
    assert not bad, bad[:5]


@pytest.mark.parametrize("label,st,n,sp", SPLITS, ids=[s[0] for s in SPLITS])
@pytest.mark.parametrize("mode", MODES)
def test_AA_068_merged(label, st, n, sp, mode):
    """Split stack: T_{n+1} T_n of the two halves equals T_n of the merged layer n (samples as D71)."""
    bad = []
    for krho in krho_no_branch(st, mode):
        kz, _, t, gl, _ = recursions(mode, st, krho)
        kz_s, _, t_s, gl_s, _ = recursions(mode, sp, krho)
        merged = tl.t_section(gl[n - 1], t[n - 1], cmath.exp(-1j * kz[n - 1] * st.thickness(n)))
        lower = tl.t_section(gl_s[n - 1], t_s[n - 1],
                             cmath.exp(-1j * kz_s[n - 1] * sp.thickness(n)))
        upper = tl.t_section(gl_s[n], t_s[n], cmath.exp(-1j * kz_s[n] * sp.thickness(n + 1)))
        if not close(upper * lower, merged, **TOL_068):
            bad.append((krho, upper * lower, merged))
    assert not bad, bad[:5]


# ------------------------------------------------------------------- AA-069


@pytest.mark.parametrize("name", VI_STACKS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_069_values(name, mode):
    """tau_m(z_m) = 1 + Gamma-left_m; tau = 1 for Gamma-left_m = 0 fed directly and for the
    bottom half-space (z_lo = -inf). Weak (WP-02b Sec. 9 item 6)."""
    st = VI_STACKS[name]
    bad = []
    for krho in krho_vi_all(st, mode, 1):
        kz, _, _, gl, _ = recursions(mode, st, krho)
        for m in range(1, st.n_layers + 1):
            z_lo = st.heights[m - 1]
            if math.isinf(z_lo):
                v = tl.tau_left(gl[m - 1], kz[m - 1], st.heights[m] - 1e-4, z_lo)
                if v != 1:
                    bad.append(("bottom half-space", m, krho, v))
                continue
            v = tl.tau_left(gl[m - 1], kz[m - 1], z_lo, z_lo)
            if not close(v, 1 + gl[m - 1], **TOL_069):
                bad.append(("tau(z_m)", m, krho, v, 1 + gl[m - 1]))
            for z in points(st):
                if st.layer_of(z) == m:
                    v = tl.tau_left(0j, kz[m - 1], z, z_lo)
                    if not close(v, 1.0, **TOL_069):
                        bad.append(("Gamma = 0", m, krho, z, v))
    assert not bad, bad[:5]


# ------------------------------------------------------------------- AA-062 with v_i


@pytest.mark.parametrize("name", ["PI", "PI-lossy"])
@pytest.mark.parametrize("mode", MODES)
def test_AA_062_pec_image(name, mode):
    """pec bottom, slab and half-space of the same medium: image form of tlgf.md Sec. 8 third
    item, V_i = (Z/2)[exp(-j k_z |z-z'|) - exp(-j k_z (z + z' - 2 z_1))], all point pairs."""
    st = VI_STACKS[name]
    z1 = st.heights[0]

    def oracle(kz, zc, z, zp, m, n):
        with mpmath.workdps(50):
            k, zn = mpc(kz[0]), mpc(zc[0])
            return complex(zn / 2 * (mpmath.exp(-1j * k * abs(mpf(z) - mpf(zp)))
                                     - mpmath.exp(-1j * k * (mpf(z) + mpf(zp) - 2 * mpf(z1)))))

    bad = check_v_i(mode, st, oracle, TOL_062)
    assert not bad, bad[:5]


@pytest.mark.parametrize("name", PEC_STACKS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_062_pec_plane(name, mode):
    """|V_i(z|z')| <= 1e-12 S for z on a pec plane and every z' of the point set (D73, oracle 0)."""
    st = VI_STACKS[name]
    pairs = [(z, zp) for z in pec_planes(st) for zp in points(st)]
    bad = check_v_i(mode, st, lambda *a: 0j, TOL_062, pairs=pairs)
    assert not bad, bad[:5]


# Two layers with pec at both ends (Q176, WP-06a round 2).
PEC2 = tl.Stack([LOSSY, E102], [0.5e-3], "pec", "pec", z_bottom=0.0, z_top=1.6e-3)


@pytest.mark.parametrize("mode", MODES)
def test_AA_022_pec_plane_zero(mode):
    """z or z' on a `pec` plane (Q176, driver Sec. 6 row "z or z' on a `pec` plane"):
    V_i == 0j exactly, both planes, both arguments, real and complex k_rho."""
    samples = krho_regular(PEC2, mode) + krho_arc(PEC2, mode)[::ARC_STEP]
    assert any(k.imag != 0 for k in map(complex, samples))
    bad = []
    for krho in samples:
        for p in pec_planes(PEC2):
            for other in points(PEC2) + pec_planes(PEC2):
                for z, zp in ((p, other), (other, p)):
                    v = tl.v_i(mode, PEC2, OMEGA, krho, z, zp)
                    if v != 0j:
                        bad.append((krho, z, zp, v))
    assert len(pec_planes(PEC2)) == 2
    assert not bad, bad[:5]


# ------------------------------------------------------------------- AA-067


@pytest.mark.parametrize("name", [k for k in VI_STACKS if VI_STACKS[k].n_layers > 1])
@pytest.mark.parametrize("mode", MODES)
def test_AA_067_continuity_step(name, mode):
    """Source in layer n >= 2: `transfer_below` with m = n - 1 at z = z_n equals
    `v_i_same_layer` at z_n. Weak (WP-02b Sec. 9 item 6)."""
    st = VI_STACKS[name]
    bad = []
    for krho in krho_vi(st, mode):
        rec = recursions(mode, st, krho)
        kz, zc, t, gl, _ = rec
        for n in range(2, st.n_layers + 1):
            args = layer_args(st, n, rec)
            z_n = st.heights[n - 1]
            for zp in [p for p in points(st) if st.layer_of(p) == n]:
                v_zn = tl.v_i_same_layer(*args[:5], z_n, zp, *args[5:])
                v = tl.transfer_below(v_zn, n - 1, n, z_n, kz, gl, t, st)
                if not close_s(v, v_zn, scale_s(zc, n - 1, n), **TOL_067):
                    bad.append((n, krho, zp, v, v_zn))
    assert not bad, bad[:5]


@pytest.mark.parametrize("name", [k for k in VI_STACKS if VI_STACKS[k].n_layers > 1])
@pytest.mark.parametrize("mode", MODES)
def test_AA_067_continuity_interfaces(name, mode):
    """V_i at z = z_k and at nextafter(z_k, -inf), for every interface z_k and every source
    point; and the same in z'. S of D73: the larger of the two evaluation points' S, since
    each value carries its own D73 error (implementer's reading, spec issue
    WP-02b-1, decided by the user 2026-11-22; the smaller S fails at half-space k_s samples)."""
    st = VI_STACKS[name]
    bad = []
    for krho in krho_vi(st, mode):
        _, zc, _ = tl.layer_constants(mode, st, OMEGA, krho)
        for zk in st.heights[1:-1]:
            below = math.nextafter(zk, -math.inf)
            for other in points(st):
                for at, bl in (((zk, other), (below, other)), ((other, zk), (other, below))):
                    va = tl.v_i(mode, st, OMEGA, krho, *at)
                    vb = tl.v_i(mode, st, OMEGA, krho, *bl)
                    s = max(scale_s(zc, st.layer_of(at[0]), st.layer_of(at[1])),
                            scale_s(zc, st.layer_of(bl[0]), st.layer_of(bl[1])))
                    if not close_s(vb, va, s, **TOL_067):
                        bad.append((zk, krho, at, va, vb))
    assert not bad, bad[:5]


def test_AA_067_invalid():
    """`transfer_below` raises ValueError unless 1 <= m < n <= N and z in [z_m, z_{m+1}]."""
    st = VI_STACKS["M5"]
    kz, _, t, gl, _ = recursions("e", st, 0.3 * 1.0)
    h = st.heights
    for m, n, z in ((2, 2, h[1]), (3, 2, h[2]), (0, 2, 0.0), (1, 6, 0.0), (1, 2, h[1] + 1e-6),
                    (2, 3, h[1] - 1e-6), (1.0, 2, 0.0)):
        with pytest.raises(ValueError):
            tl.transfer_below(1.0, m, n, z, kz, gl, t, st)
    tl.transfer_below(1.0, 1, 2, h[1], kz, gl, t, st)  # closed upper end accepted


# ------------------------------------------------------------------- AA-024


@pytest.mark.parametrize("name", VI_STACKS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_024_reciprocity(name, mode):
    """V_i(z|z') = V_i(z'|z) for all point pairs. Weak for m != n (WP-02b Sec. 9 item 6)."""
    st = VI_STACKS[name]

    def oracle(kz, zc, z, zp, m, n):
        return tl.v_i(mode, st, OMEGA, krho_now[0], zp, z)

    bad = []
    for krho in krho_vi(st, mode):
        krho_now = [krho]
        bad += check_v_i(mode, st, oracle, TOL_024, samples=[krho])
    assert not bad, bad[:5]


@pytest.mark.parametrize("name", PEC_STACKS)
def test_AA_024_outside(name):
    """z or z' beyond a pec plane raises ValueError; z = z_{N+1} on a top pec plane is accepted (D65)."""
    st = VI_STACKS[name]
    inside = points(st)[1]
    beyond = []
    if st.bottom == "pec":
        beyond.append(math.nextafter(st.heights[0], -math.inf))
    if st.top == "pec":
        beyond.append(math.nextafter(st.heights[-1], math.inf))
        for a, b in ((st.heights[-1], inside), (inside, st.heights[-1])):
            assert cmath.isfinite(tl.v_i("e", st, OMEGA, 1.0, a, b))
    for zb in beyond + [math.nan]:
        for a, b in ((zb, inside), (inside, zb)):
            with pytest.raises(ValueError):
                tl.v_i("e", st, OMEGA, 1.0, a, b)


# ------------------------------------------------------------------- AA-067: invariance


def insert_layer(st, n_at, z_new, layer):
    """Stack with `layer` inserted as layer number n_at (1-based), whose upper height is z_new
    (the layer occupies [z_k, z_new]); z_new is added to the heights; the old layer n_at and those above move up by one."""
    h = list(st.heights)
    layers = list(st.layers)
    layers.insert(n_at - 1, layer)
    h = sorted(h + [z_new])
    return tl.Stack(layers, h[1:-1], bottom=st.bottom, top=st.top,
                    z_bottom=h[0] if st.bottom == "pec" else None,
                    z_top=h[-1] if st.top == "pec" else None)


def cut(st, c):
    """Stack with the layer containing c cut at c into two identical layers (c strictly inside)."""
    n = st.layer_of(c)
    assert st.heights[n - 1] < c < st.heights[n], (n, c)
    h = list(st.heights)
    layers = list(st.layers)
    layers.insert(n, layers[n - 1])
    h.insert(n, c)
    return tl.Stack(layers, h[1:-1], bottom=st.bottom, top=st.top,
                    z_bottom=h[0] if st.bottom == "pec" else None,
                    z_top=h[-1] if st.top == "pec" else None)


def check_same_v_i(mode, st_ref, st_new, pairs, samples):
    """V_i of st_new equals V_i of st_ref (D73, S from st_ref)."""
    bad = []
    for krho in samples:
        _, zc, _ = tl.layer_constants(mode, st_ref, OMEGA, krho)
        for z, zp in pairs:
            v_ref = tl.v_i(mode, st_ref, OMEGA, krho, z, zp)
            v_new = tl.v_i(mode, st_new, OMEGA, krho, z, zp)
            s = scale_s(zc, st_ref.layer_of(z), st_ref.layer_of(zp))
            if not close_s(v_new, v_ref, s, **TOL_067):
                bad.append((krho, z, zp, v_new, v_ref))
    return bad


@pytest.mark.parametrize("label,st,n,sp", SPLITS, ids=[s[0] for s in SPLITS])
@pytest.mark.parametrize("mode", MODES)
def test_AA_067_layer_split(label, st, n, sp, mode):
    """(i) M5, SL: finite layer n cut at its midpoint; V_i unchanged for all point pairs."""
    bad = check_same_v_i(mode, st, sp, all_pairs(st), krho_vi(sp, mode))
    assert not bad, bad[:5]


def below_source_cuts(st):
    """(z', cut height) of WP-02b Sec. 6 (ii): for every z' strictly above z_n of its layer n,
    cut at (z_n + z')/2 if z_n is finite, else at z' - 1e-4; z' on a pec plane skipped."""
    out = []
    for zp in points(st):
        if zp in pec_planes(st):
            continue
        n = st.layer_of(zp)
        z_n = st.heights[n - 1]
        if zp == z_n:
            continue
        out.append((zp, zp - 1e-4 if math.isinf(z_n) else 0.5 * (z_n + zp)))
    return out


@pytest.mark.parametrize("name", ["M5", "SL", "HS"])
@pytest.mark.parametrize("mode", MODES)
def test_AA_067_layer_split_below_source(name, mode):
    """(ii) M5, SL, HS: the source layer cut below z'; V_i(z|z') unchanged for every z.
    Samples: D72 applied to the cut stack (a cut half-space becomes a finite layer)."""
    st = VI_STACKS[name]
    bad = []
    for zp, c in below_source_cuts(st):
        st_cut = cut(st, c)
        pairs = [(z, zp) for z in points(st)]
        bad += check_same_v_i(mode, st, st_cut, pairs, krho_vi(st_cut, mode))
    assert not bad, bad[:5]


THIN = 1e-17  # m, D75


@pytest.mark.parametrize("case", ["magnetic@z2", "eps10.2@z4"])
@pytest.mark.parametrize("mode", MODES)
def test_AA_067_thin_layer(case, mode):
    """M5 with a layer of 1e-17 m inserted (D75): magnetic at z_2, eps = 10.2 at z_4; V_i for
    all point pairs of M5 equals that of M5; S from M5."""
    st = VI_STACKS["M5"]
    if case == "magnetic@z2":
        st_thin = insert_layer(st, 2, st.heights[1] + THIN, MAG)
    else:
        st_thin = insert_layer(st, 4, st.heights[3] + THIN, E102)
    bad = check_same_v_i(mode, st, st_thin, all_pairs(st), krho_vi(st, mode))
    assert not bad, bad[:5]


# ------------------------------------------------------------------- AA-022 (D74)

TOL_022 = dict(rel=1.0e-6)
H_ODE = 1e-3  # h |k_z| of the residual stencil (D74)
H_JUMP = 1e-4  # h |k_z| of the one-sided jump stencils (D74)


def in_layer(st, n, a, b):
    """[a, b] inside layer n (closed ends; V_i is continuous at the ends)."""
    return st.heights[n - 1] <= a and b <= st.heights[n]


@pytest.mark.parametrize("name", VI_STACKS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_022_ode_residual(name, mode):
    """Inside every layer, away from z' and the interfaces: d2V_i/dz2 = -k_z^2 V_i by the
    central second difference of D74, h = 1e-3/|k_z|, stencil in one layer on one side of z',
    relative to |k_z|^2 max|V| over the stencil; z' on or within 1 ulp of a pec plane skipped.
    Samples: all k_s (1 +- 1e-9) samples left out, of finite layers (D72) and of half-space
    layers (spec issue WP-02b-2, decided by the user 2026-11-22)."""
    st = VI_STACKS[name]
    bad = []
    n_checked = 0
    for krho in krho_regular(st, mode) + krho_arc(st, mode)[::ARC_STEP]:
        kz, _, _ = tl.layer_constants(mode, st, OMEGA, krho)
        for zp in points(st):
            if near_pec(st, zp):
                continue
            for z in points(st):
                m = st.layer_of(z)
                k = kz[m - 1]
                h = H_ODE / abs(k)
                lo, hi = z - h, z + h
                if not in_layer(st, m, lo, hi) or (lo < zp < hi):
                    continue
                v = [tl.v_i(mode, st, OMEGA, krho, x, zp) for x in (lo, z, hi)]
                res = (v[0] - 2 * v[1] + v[2]) / h**2 + k**2 * v[1]
                ref = abs(k) ** 2 * max(abs(x) for x in v)
                n_checked += 1
                if not abs(res) <= TOL_022["rel"] * ref:
                    bad.append((m, krho, z, zp, abs(res) / ref))
    assert n_checked > 0
    assert not bad, bad[:5]


@pytest.mark.parametrize("name", VI_STACKS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_022_source_jump(name, mode):
    """z' strictly inside a layer: dV_i/dz jumps by -j k_z Z at z' (one-sided second-order
    differences, h = 1e-4/|k_z|, relative to |k_z Z|, D74); V_i continuous at z'
    (nextafter(z', +-inf) against V_i(z'|z'), rel 1e-6)."""
    st = VI_STACKS[name]
    bad = []
    n_checked = 0
    for krho in krho_vi(st, mode):
        kz, zc, _ = tl.layer_constants(mode, st, OMEGA, krho)
        for zp in points(st):
            n = st.layer_of(zp)
            if zp in st.heights or near_pec(st, zp):
                continue
            k, zn = kz[n - 1], zc[n - 1]
            h = H_JUMP / abs(k)
            if not in_layer(st, n, zp - 2 * h, zp + 2 * h):
                continue
            def vv(x):
                return tl.v_i(mode, st, OMEGA, krho, x, zp)
            v0 = vv(zp)
            d_plus = (-3 * v0 + 4 * vv(zp + h) - vv(zp + 2 * h)) / (2 * h)
            d_minus = (3 * v0 - 4 * vv(zp - h) + vv(zp - 2 * h)) / (2 * h)
            jump = -1j * k * zn
            n_checked += 1
            if not abs(d_plus - d_minus - jump) <= TOL_022["rel"] * abs(k * zn):
                bad.append(("jump", n, krho, zp, abs(d_plus - d_minus - jump) / abs(k * zn)))
            for x in (math.nextafter(zp, -math.inf), math.nextafter(zp, math.inf)):
                if not close(vv(x), v0, **TOL_022):
                    bad.append(("continuity", n, krho, zp, x))
    assert n_checked > 0
    assert not bad, bad[:5]


# ------------------------------------------------------------------- AA-024: exponents


@pytest.mark.parametrize("name", VI_STACKS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_024_exponent(name, mode):
    """Partial exponent check (WP-02b Sec. 9 item 7), all k_s samples in: Im k_z <= 0 in every
    layer; same layer: every gamma_ns from `path_lengths` >= 0; m < n (after the exchange of
    step 8): the lengths entering `tau_left` and `t_section` are z - z_m >= 0,
    z_{m+1} - z >= 0, d_k > 0, and the gamma_ns of the step-6 call at (z_n, z') are >= 0."""
    st = VI_STACKS[name]
    bad = []
    for krho in krho_vi_all(st, mode):
        kz, _, _ = tl.layer_constants(mode, st, OMEGA, krho)
        bad += [("Im kz", i + 1, krho, k) for i, k in enumerate(kz) if k.imag > 0]
    for z, zp in all_pairs(st):
        m, n = st.layer_of(z), st.layer_of(zp)
        if m > n:
            z, zp, m, n = zp, z, n, m
        h = st.heights
        if m == n:
            gam = tl.path_lengths(z, zp, h[n - 1], h[n])
        else:
            gam = tl.path_lengths(h[n - 1], zp, h[n - 1], h[n])
            lengths = [h[m] - z] + [st.thickness(k) for k in range(m + 1, n)]
            if not math.isinf(h[m - 1]):
                lengths.append(z - h[m - 1])
            bad += [("length", m, n, z, zp, x) for x in lengths if not x >= 0]
            bad += [("d_k", k) for k in range(m + 1, n) if not st.thickness(k) > 0]
        bad += [("gamma", m, n, z, zp, g) for g in gam if g is not None and not g >= 0]
    assert not bad, bad[:5]
