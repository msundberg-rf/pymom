"""Rung 2, WP-12b: the ground plane with loss in the transmission lines (AS-072a, AA-061a, AA-059a).

Oracles and tolerances: WP-12b Sec. 6 and the register entries (D160). Z_s of the plane against
mpmath with 40 digits and against twice the sheet of `pymom.metal` with twice the thickness; V_i of
one layer against a line of length h ended by Z_s, in mpmath; V_i of three stacks against the same
metal as a real layer with air below; the values of `pec` and `halfspace` stacks against those
printed by the code before the package.

`own_ground` and `own_v` share no code with `pymom.tl`. f, sigma, t of the grounds: copper, and a
poor and rough metal whose Z_s is large enough to show in every digit.

The accuracy checks print "R2LOG {json}" (run with -s, or -rP for passed tests).
"""

import cmath
import json
import math
import warnings

import mpmath as mp
import pytest
from rung2_samples import E434, K0, LOSSY, MODES, OMEGA, STACKS, UNI, VAC
from test_tl_impedance import REL, phi_measure, port_measure

from pymom import kernels, metal, mom, ports, tl
from pymom.metal import Metal
from pymom.tl import Ground, Stack

REL_SHEET = 1.0e-13
"""Tolerance of Z_s of the plane, relative.

Decision: D160
"""
ABS_START = 1.0e-15
"""Tolerance of the start value Gamma-left_1, absolute.

Decision: D160
"""
REL_CLOSED = 1.0e-12
"""Tolerance of the closed forms, relative (of V_i: to |V_i(z'|z')|).

Decision: D160
"""
REL_LAYER = 1.0e-4
"""Tolerance against the metal as a layer, relative to the difference between metal and `pec`.

Decision: D160
"""
R_LO, R_HI = 3.98, 4.02  # spectral-kernels.md Sec. 8 "Finite limit in a stack", D78

GHZ = 1.0e9
MM = 1.0e-3
COPPER = Ground(5.8e7, 18.0e-6)
POOR = Ground(1.0e5, 35.0e-6, 1.7)
GROUNDS = {"copper": COPPER, "poor": POOR}
E355 = tl.Layer(3.55, 3.55, 1.0, 1.0)
H = 0.762 * MM


def log(test, case, **extra):
    print("R2LOG " + json.dumps({"test": test, "case": case, **extra}, default=str))


def on_ground(layers, heights, ground=COPPER, **kwargs):
    """A stack of `layers` on a metal plane at heights[0], the interfaces at the other heights."""
    return Stack(layers, heights[1:], "metal", z_bottom=heights[0], ground=ground, **kwargs)


def omega_of(f):
    return 2.0 * math.pi * f


def omega_at(ground, u):
    """The angular frequency at which t/delta = u."""
    return 2.0 * (u / ground.t) ** 2 / (tl.MU_0 * ground.sigma)


def own_ground(ground, omega):
    """Z_s of AS-072a by mpmath: E/H at the face of metal without a field behind it, in the form
    -j omega mu/k_c cot(k_c t), k_c = (1 - j)/delta, times the roughness."""
    omega, sigma, t, mu = (mp.mpf(v) for v in (omega, ground.sigma, ground.t, tl.MU_0))
    k_c = mp.mpc(1, -1) / mp.sqrt(2 / (omega * mu * sigma))
    return -1j * omega * mu / k_c * mp.cot(k_c * t) * mp.mpf(ground.roughness)


# =========================================================================== AS-072a


@pytest.mark.parametrize("roughness", [1.0, 1.7])
def test_AS_072a_values(roughness):
    """Z_s for t/delta from 1e-3 to 1e3: against mpmath with 40 digits, and against twice
    `metal.surface_impedance` of the sheet of twice the thickness: 1e-13 of |Z_s|."""
    worst = worst_twice = 0.0
    with mp.workdps(40):
        for sigma, t in ((5.8e7, 18.0e-6), (3.0e5, 1.0e-3)):
            ground = Ground(sigma, t, roughness=roughness)
            sheet = Metal(sigma, 2.0 * t, roughness=roughness)
            for k in range(61):
                omega = omega_at(ground, 10.0 ** (-3.0 + 0.1 * k))
                got = tl.ground_impedance(ground, omega)
                assert isinstance(got, complex)
                ref = own_ground(ground, omega)
                worst = max(worst, float(abs(got - ref) / abs(ref)))
                twice = 2.0 * metal.surface_impedance(sheet, omega)
                worst_twice = max(worst_twice, abs(got - twice) / abs(twice))
    log("test_AS_072a_values", roughness, worst=worst, worst_twice=worst_twice, tol=REL_SHEET)
    assert worst <= REL_SHEET and worst_twice <= REL_SHEET


@pytest.mark.parametrize("roughness", [1.0, 1.7])
def test_AS_072a_limits(roughness):
    """The limits 1/(sigma t) and (1 + j)/(sigma delta), both times the roughness; finite and
    without a warning for metal of 1 nm to 1 m from 1 Hz to 100 GHz."""
    ground = Ground(5.8e7, 18.0e-6, roughness)
    ref = roughness / (ground.sigma * ground.t)
    assert abs(tl.ground_impedance(ground, omega_at(ground, 1.0e-8)) - ref) <= REL_SHEET * ref
    thick = omega_at(ground, 1.0e3)
    ref = roughness * (1 + 1j) * math.sqrt(thick * tl.MU_0 / (2.0 * ground.sigma))
    assert abs(tl.ground_impedance(ground, thick) - ref) <= REL_SHEET * abs(ref)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for t in (1.0e-9, 1.0e-6, 18.0e-6, 1.0e-3, 1.0):
            for f in (1.0, 1.0e3, 1.0e6, 1.0e9, 1.0e11):
                z = tl.ground_impedance(Ground(5.8e7, t, roughness), omega_of(f))
                assert cmath.isfinite(z) and z.real > 0.0 and z.imag > 0.0


def test_AS_072a_ground_checks():
    """`Ground`: compared by value, frozen, checked when it is made; a bad ground or frequency."""
    assert Ground(5.8e7, 18e-6) == Ground(58000000, 18e-6, 1) == COPPER
    assert len({COPPER, Ground(5.8e7, 18e-6)}) == 1
    assert (COPPER.sigma, COPPER.t, COPPER.roughness) == (5.8e7, 18e-6, 1.0)
    for other in (Ground(5.7e7, 18e-6), Ground(5.8e7, 35e-6), Ground(5.8e7, 18e-6, 1.5)):
        assert other != COPPER
    with pytest.raises(AttributeError):
        COPPER.t = 1.0
    for given, text in (((0.0, 1e-6), "^sigma must"), ((math.nan, 1e-6), "^sigma must"),
                        ((-5.8e7, 1e-6), "^sigma must"), ((True, 1e-6), "^sigma must"),
                        ((5.8e7, 0.0), "^t must"), ((5.8e7, -1e-6), "^t must"),
                        ((5.8e7, "18"), "^t must"), ((5.8e7, math.inf), "^t must"),
                        ((5.8e7, 1e-6, 0.99), "^roughness must"),
                        ((5.8e7, 1e-6, math.inf), "^roughness must"),
                        ((5.8e7, 1e-6, math.nan), "^roughness must"),
                        ((5.8e7, 1e-6, True), "^roughness must")):
        with pytest.raises(ValueError, match=text):
            Ground(*given)
    for bad in (0.01, None, Metal(5.8e7, 18e-6)):
        with pytest.raises(ValueError, match="^ground must be a pymom.tl.Ground"):
            tl.ground_impedance(bad, OMEGA)
    for omega in (0.0, -1.0, math.nan, 1j):
        with pytest.raises(ValueError, match="^omega must"):
            tl.ground_impedance(COPPER, omega)


# =========================================================================== AA-061a: the start


def test_AA_061a_start():
    """Gamma-left_1 of a metal plane: -1 for Z_s = 0, 0 for Z_s = Z_1, and (Z_s - Z_1)/(Z_s + Z_1)
    for copper and for the poor metal, 1e-15; the list over three layers by (59) in mpmath, 1e-12.
    One Z_s for both modes; missing for "metal" or given for another bottom it is refused."""
    stack = on_ground([E355, LOSSY, VAC], [0.0, 0.3 * MM, H])
    worst_start = worst_list = 0.0
    for krho in (0.5 * K0, 1.7 * K0, 20.0 * K0, (1.2 + 0.4j) * K0):
        for mode in MODES:
            _, zc, t = tl.layer_constants(mode, stack, OMEGA, krho)
            assert abs(tl.gamma_left(zc, t, "metal", 0.0)[0] + 1.0) <= ABS_START
            assert tl.gamma_left(zc, t, "metal", zc[0])[0] == 0.0
            for ground in GROUNDS.values():
                z_s = tl.ground_impedance(ground, OMEGA)
                got = tl.gamma_left(zc, t, "metal", z_s)
                with mp.workdps(40):
                    own = [(mp.mpc(z_s) - zc[0]) / (mp.mpc(z_s) + zc[0])]
                    for n in (0, 1):
                        step = (mp.mpc(zc[n]) - zc[n + 1]) / (mp.mpc(zc[n]) + zc[n + 1])
                        round_trip = own[n] * t[n]
                        own.append((step + round_trip) / (1 + step * round_trip))
                    worst_start = max(worst_start, float(abs(got[0] - own[0])))
                    assert len(got) == 3
                    worst_list = max(worst_list, *(float(abs(a - b) / abs(b))
                                                   for a, b in zip(got, own)))
            for bottom, z_s in (("metal", None), ("pec", 0.0), ("pec", 0.01), ("halfspace", 0.01)):
                with pytest.raises(ValueError, match="z_s is needed for the bottom 'metal'"):
                    tl.gamma_left(zc, t, bottom, z_s)
    log("test_AA_061a_start", "three layers", start=worst_start, tol_start=ABS_START,
        worst=worst_list, tol=REL_CLOSED)
    assert worst_start <= ABS_START and worst_list <= REL_CLOSED


# =========================================================================== AA-061a: V_i


def own_v(mode, eps, h, ground, f, krho, z, zp):
    """V_i(z|z') of one layer of permittivity eps and height h on the plane, air above, in mpmath:
    the line from z' down, ended by Z_s, parallel to the line up, ended by the air; the voltage
    away from z' follows the standing wave of the end."""
    omega = 2 * mp.pi * mp.mpf(f)
    eps_0, mu_0, h, z, zp = (mp.mpf(v) for v in (tl.EPS_0, tl.MU_0, h, z, zp))
    krho = mp.mpmathify(krho)

    def line(eps_r):
        k_z = mp.sqrt(omega**2 * mu_0 * eps_0 * eps_r - krho**2)
        if k_z.imag > 0:
            k_z = -k_z
        return k_z, (k_z / (omega * eps_0 * eps_r) if mode == "e" else omega * mu_0 / k_z)

    k_1, z_1 = line(mp.mpf(eps))
    k_0, z_0 = line(mp.mpf(1))
    z_s = own_ground(ground, omega)

    def wave(end, length):
        """The voltage and Z_1 times the current of the line at `length` from an end impedance."""
        c, s = mp.cos(k_1 * length), 1j * mp.sin(k_1 * length)
        return end * c + z_1 * s, end * s + z_1 * c

    v_down, i_down = wave(z_s, zp)
    v_up, i_up = wave(z_0, h - zp)
    at_source = 1 / (i_down / (z_1 * v_down) + i_up / (z_1 * v_up))
    if z <= zp:
        return at_source * wave(z_s, z)[0] / v_down, at_source
    if z <= h:
        return at_source * wave(z_0, h - z)[0] / v_up, at_source
    return at_source * z_0 / v_up * mp.exp(-1j * k_0 * (z - h)), at_source


@pytest.mark.parametrize("ground", GROUNDS)
@pytest.mark.parametrize("mode", MODES)
def test_AA_061a_closed_form(mode, ground):
    """V_i of one layer (0.762 mm, 3.55) under air at 1, 5 and 20 GHz, k_rho real and complex, z at
    the strip, inside the layer, above it and **on the plane**, z' at the strip and inside the
    layer: 1e-12 of |V_i(z'|z')|. On the plane V_i is not 0: with the poor metal it is more than
    1e-6 of V_i(z'|z') at the strip, a million times the tolerance."""
    stack = on_ground([E355, VAC], [0.0, H], GROUNDS[ground])
    worst, least = 0.0, math.inf
    with mp.workdps(40):
        for f in (GHZ, 5.0 * GHZ, 20.0 * GHZ):
            k_0 = omega_of(f) * math.sqrt(tl.MU_0 * tl.EPS_0)
            for krho in (0.0, 0.4 * k_0, 1.5 * k_0, 6.0 * k_0, 1000.0, (1.2 + 0.4j) * k_0,
                         (0.6 + 0.2j) * k_0):
                for zp in (H, 0.3 * MM):
                    for z in (0.0, 0.1 * MM, 0.3 * MM, 0.5 * MM, H, 1.0 * MM):
                        ref, scale = own_v(mode, 3.55, H, GROUNDS[ground], f, krho, z, zp)
                        for got in (tl.v_i(mode, stack, omega_of(f), krho, z, zp),
                                    tl.v_i(mode, stack, omega_of(f), krho, zp, z)):
                            worst = max(worst, float(abs(got - ref) / abs(scale)))
                        if z == 0.0:
                            least = min(least, float(abs(ref / scale)))
    log("test_AA_061a_closed_form", f"{mode}, {ground}", worst=worst, on_plane=least,
        tol=REL_CLOSED)
    assert worst <= REL_CLOSED
    assert least > (1.0e-6 if ground == "poor" else 1.0e3 * REL_CLOSED)


def test_AA_061a_both_on_plane():
    """z = z' on the plane: V_i is Z_s parallel to the line above it, computed like any other value
    (Sec. 4a), 1e-12 of the larger of |V_i| and |Z_1|, both modes, with and without the pair."""
    stack = on_ground([E355, VAC], [0.0, H], POOR)
    for krho in (0.4 * K0, 3.0 * K0):
        pair = tl._v_i_pair(stack, OMEGA, krho, 0.0, 0.0)
        for mode, second in zip("he", pair):
            z_1 = tl.layer_constants(mode, stack, OMEGA, krho)[1][0]
            with mp.workdps(40):
                ref = complex(own_v(mode, 3.55, H, POOR, GHZ, krho, 0.0, 0.0)[0])
            got = tl.v_i(mode, stack, OMEGA, krho, 0.0, 0.0)
            assert got == second and got != 0.0
            assert abs(got - ref) <= REL_CLOSED * max(abs(ref), abs(z_1))


LAYERED = {
    "microstrip": ([E355, VAC], (0.0, H)),
    "thin": ([E434, VAC], (0.0, 0.1 * MM)),
    "three layers": ([tl.Layer(3.0, 3.0, 1.0, 1.0), LOSSY, UNI, VAC],
                     (0.0, 0.2 * MM, 0.5 * MM, H)),
}
"""Stacks on the plane: layers, heights. Not higher than 0.762 mm: the effect of the plane falls as
exp(-2 k_rho h), at 5000/m and 1.2 mm it is 3e-12 of V_i, 1e-4 of which is below the rounding."""


@pytest.mark.parametrize("t", [18.0e-6, 35.0e-6])
@pytest.mark.parametrize("name", LAYERED)
def test_AA_061a_metal_layer(name, t):
    """V_i on the metal plane against V_i of the stack with the same metal as its lowest layer,
    eps = 1 - j sigma/(omega eps_0), and air below, 1 to 20 GHz, k_rho up to 5000/m, both modes: at
    most 1e-4 of the difference between metal and `pec`. Heights: on the plane, in the lowest layer,
    on the interfaces, in the air; the source at the top interface and in the lowest layer."""
    layers, heights = LAYERED[name]
    plane = on_ground(layers, heights, Ground(5.8e7, t))
    lossless = Stack(layers, heights[1:], "pec", z_bottom=heights[0])
    inside = heights[1] / 3.0
    worst = 0.0
    for f in (GHZ, 2.45 * GHZ, 6.0 * GHZ, 20.0 * GHZ):
        omega = omega_of(f)
        k_0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
        copper = tl.Layer(*(1.0 - 1j * 5.8e7 / (omega * tl.EPS_0),) * 2, 1.0, 1.0)
        layered = Stack([VAC, copper, *layers], [heights[0] - t, *heights])
        for krho in (0.5 * k_0, 1.3 * k_0, 4.0 * k_0, 1000.0, 2500.0, 5000.0, (1.2 + 0.5j) * k_0):
            for mode in MODES:
                for zp in (heights[-1], inside):
                    for z in (0.0, inside, *heights[1:], heights[-1] + 0.2 * MM):
                        got, ref, ideal = (tl.v_i(mode, st, omega, krho, z, zp)
                                           for st in (plane, layered, lossless))
                        worst = max(worst, abs(got - ref) / abs(ref - ideal))
    log("test_AA_061a_metal_layer", f"{name}, {t * 1e6:g} um", worst=worst, tol=REL_LAYER)
    assert worst <= REL_LAYER


def test_AA_061a_perfect_metal():
    """sigma -> infinity tends to `pec`: the difference falls as 1/sqrt(sigma)."""
    lossless = Stack([E355, VAC], [H], "pec", z_bottom=0.0)
    for mode in MODES:
        ref = tl.v_i(mode, lossless, OMEGA, 1.5 * K0, H, H)
        change = [abs(tl.v_i(mode, on_ground([E355, VAC], [0.0, H], Ground(sigma, 1.0e-3)), OMEGA,
                             1.5 * K0, H, H) - ref) / abs(ref) for sigma in (1e8, 1e12, 1e16)]
        assert change[0] < 1.0e-2 and change[2] < 1.0e-6
        assert abs(change[0] / change[1] - 100.0) < 2.0 and abs(change[1] / change[2] - 100.0) < 2.0


@pytest.mark.parametrize("name", LAYERED)
def test_AA_061a_pair(name):
    """`tl._v_i_pair` == (`v_i("h")`, `v_i("e")`) on a metal bottom, heights on the plane included,
    also where the first layer is anisotropic."""
    layers, heights = LAYERED[name]
    for stack in (on_ground(layers, heights), on_ground([UNI, *layers[1:]], heights, POOR)):
        zs = (0.0, heights[1] / 3.0, *heights[1:], heights[-1] + 0.2 * MM)
        for omega in (OMEGA, 20.0 * OMEGA):
            for krho in (0.5 * K0, 30.0 * K0, (1.2 + 0.4j) * K0):
                for z in zs:
                    for zp in zs:
                        single = tuple(tl.v_i(m, stack, omega, krho, z, zp) for m in "he")
                        assert tl._v_i_pair(stack, omega, krho, z, zp) == single
                        assert 0.0 not in single


@pytest.mark.parametrize("ground", GROUNDS)
@pytest.mark.parametrize("f", [GHZ, 20.0 * GHZ])
def test_AA_061a_small_k(f, ground):
    """K~^Phi at k_rho = 4e-2, 2e-2, 1e-2 k_0 on a metal bottom: finite and even in k_rho, so the
    factor of the successive differences lies in [3.98, 4.02] (spectral-kernels.md Sec. 8). Points:
    the strip, inside the layer, and one height on the plane."""
    stack = on_ground([E355, VAC], [0.0, H], GROUNDS[ground])
    omega = omega_of(f)
    k_0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    for z, zp in ((H, H), (0.3 * MM, H), (0.3 * MM, 0.3 * MM), (0.0, H)):
        k = [kernels.k_phi_spectral(stack, omega, c * k_0, z, zp) for c in (4e-2, 2e-2, 1e-2)]
        ratio = abs((k[0] - k[1]) / (k[1] - k[2]))
        log("test_AA_061a_small_k", f"{f / GHZ:g} GHz, {ground}, {z}, {zp}", ratio=ratio)
        assert R_LO <= ratio <= R_HI


# =========================================================================== AA-059a: the stack


def test_AA_059a_metal_bottom():
    """The metal bottom: heights, thickness and lookup as on `pec`, `ground` stored. Refused: a
    metal bottom without ground or height, a ground without a metal bottom, a metal top (also in
    `gamma_right`), a `Metal` as ground (the message names `Ground`), a `Ground` as `z_s` (the
    message names `Metal`), points below the plane."""
    layers = [E355, LOSSY, VAC]
    stack = on_ground(layers, [-0.1 * MM, 0.3 * MM, H])
    twin = Stack(layers, [0.3 * MM, H], "pec", z_bottom=-0.1 * MM)
    assert stack.ground is COPPER and twin.ground is None and Stack([VAC], []).ground is None
    assert (stack.bottom, stack.top, stack.n_layers) == ("metal", "halfspace", 3)
    assert stack.heights == twin.heights == (-0.1 * MM, 0.3 * MM, H, math.inf)
    assert [stack.thickness(n) for n in (1, 2, 3)] == [twin.thickness(n) for n in (1, 2, 3)]
    assert stack.thickness(1) == 0.3 * MM + 0.1 * MM and stack.thickness(3) is None
    below = math.nextafter(-0.1 * MM, -1.0)
    for z, n in ((-0.1 * MM, 1), (0.0, 1), (0.3 * MM, 2), (0.5 * MM, 2), (H, 3), (1.0, 3)):
        assert stack.layer_of(z) == n
    with pytest.raises(ValueError, match="is below the bottom metal plane"):
        stack.layer_of(below)
    with pytest.raises(ValueError, match="is below the bottom pec plane"):
        twin.layer_of(below)
    for mode in MODES:
        with pytest.raises(ValueError, match="is below the bottom metal plane"):
            tl.v_i(mode, stack, OMEGA, K0, H, below)
    covered = Stack([E355, VAC], [H], "metal", "pec", z_bottom=0.0, z_top=3.0 * MM, ground=POOR)
    assert covered.ground == POOR and covered.layer_of(3.0 * MM) == 2
    assert covered.thickness(2) == 3.0 * MM - H
    for mode in MODES:  # V_i = 0 on the pec top only
        assert tl.v_i(mode, covered, OMEGA, 1.5 * K0, 3.0 * MM, H) == 0j
        assert tl.v_i(mode, covered, OMEGA, 1.5 * K0, 0.0, H) != 0j

    metal_, half = {"bottom": "metal"}, {"bottom": "halfspace"}
    for kwargs, text in (
            ({**metal_, "z_bottom": 0.0}, r"needs ground, the pymom\.tl\.Ground"),
            ({**metal_, "z_bottom": 0.0, "ground": Metal(5.8e7, 18e-6)},
             r"needs ground, the pymom\.tl\.Ground .*got Metal\("),
            ({**metal_, "z_bottom": 0.0, "ground": 0.01}, r"needs ground, the pymom\.tl\.Ground"),
            ({**metal_, "ground": COPPER}, "bottom == 'metal' needs z_bottom"),
            ({**metal_, "z_bottom": math.nan, "ground": COPPER}, "heights must be finite"),
            ({**metal_, "z_bottom": H, "ground": COPPER}, "strictly increasing"),
            ({"bottom": "pec", "z_bottom": 0.0, "ground": COPPER}, "ground given for a bottom"),
            ({**half, "ground": COPPER}, "ground given for a bottom"),
            ({"bottom": "pec"}, "bottom == 'pec' needs z_bottom"),
            ({**half, "z_bottom": 0.0}, "z_bottom given for a half-space"),
            ({"bottom": "copper", "z_bottom": 0.0},
             "^bottom must be 'halfspace', 'pec' or 'metal'"),
            ({"top": "metal", "z_top": 2.0 * MM}, "^top must be 'halfspace' or 'pec'"),
            ({"top": "metal", "z_top": 2.0 * MM, "ground": COPPER}, "^top must be")):
        with pytest.raises(ValueError, match=text):
            Stack([E355, VAC], [H], **kwargs)
    with pytest.raises(TypeError):  # keyword only
        Stack([E355, VAC], [H], "metal", "halfspace", 0.0, None, COPPER)
    _, zc, t = tl.layer_constants("e", stack, OMEGA, K0)
    with pytest.raises(ValueError, match="termination"):
        tl.gamma_right(zc, t, "metal")
    with pytest.raises(ValueError, match="termination"):
        tl.gamma_left(zc, t, "copper")


def test_AA_059a_ground_as_strip():
    """A `Ground` given in `z_s`, the metal of the strips, is refused, naming `Metal` (at the entry
    of a sweep: test_ground_loss.py)."""
    mesh = mom.Mesh([(0.0, 0.0, MM, MM, H), (MM, 0.0, 2.0 * MM, MM, H)])
    for z_s, text in ((COPPER, r"^z_s must be a pymom\.metal\.Metal .*got Ground\("),
                      ({H: COPPER}, r"^z_s must hold a pymom\.metal\.Metal .*got Ground\(")):
        with pytest.raises(ValueError, match=text):
            metal.cell_impedances(mesh, z_s, OMEGA)


# The values below were printed by the code at commit b788748, the last one before WP-12b, for each
# k_rho of UNCHANGED_K: V_i^h, V_i^e, G~^A_vv, K~^Phi at (z|z'), P~^Phi of the span from z_g up to
# z' at z'. Places: z, z', z_g in metres.
UNCHANGED_K = (1.5 * K0, 200.0 * K0, (1.2 + 0.3j) * K0)
UNCHANGED_PLACES = {
    "HS": (0.0, 0.4e-3, -0.3e-3),
    "MS": (1.524e-3, 0.5e-3, 0.0),
    "M5": (0.7e-3, 2.335e-3, 0.0),
    "SL": (1.1e-3, 0.8e-3, 0.0),
}
UNCHANGED = {
    "HS": (
        (114.38147783754081+45.355206187923265j),
        (97.2242561619097-24.038259279599295j),
        (0.005744303969886771-0.01448658340348703j),
        (0.0039061266995230022-0.0009657722268991353j),
        (0.00040094950125712516-9.893206600284827e-05j),
        0.1761322726423072j,
        -1257.852101768781j,
        (2.23074129301122e-05+0j),
        (3.983278429543326e-06+0j),
        (0.00011472660099177977+0j),
        (101.936309903398+25.536525706167836j),
        (86.81725956270677-23.872085521461393j),
        (0.003234238763754414-0.012910384471135147j),
        (0.0030198502487203743-0.0030289942773445554j),
        (0.0003422838422602141-7.914847036421399e-05j),
    ),
    "MS": (
        (0.0001591096947637094+3.815550050255261j),
        (0.04219488619544436+1.9304999172170467j),
        (0.00048324505923685965-2.015147825569829e-08j),
        (0.00010610861707210878+2.3661747949644857e-06j),
        (0.00011575295362342671+2.30086396409928e-06j),
        (6.508408023532104e-08+0.012686726189395625j),
        (3.0876740150809305-189.9976199738077j),
        (1.606792642781912e-06-8.242995058232857e-12j),
        (6.016271619259134e-07+9.776461854893726e-09j),
        (2.7062788820416555e-05+5.411979070864485e-07j),
        (0.058686659274833894+3.859159780317097j),
        (0.7453696940706123+2.772588687001264j),
        (0.000488768296072824-7.432752228157304e-06j),
        (0.00010611276156128092+7.828321502323445e-06j),
        (0.00011593492561890195+1.5743615461033026e-06j),
    ),
    "M5": (
        (0.00043974502900841206+5.199130587450315j),
        (0.0011304785357305544+4.230460046739954j),
        (0.0006584775813763767-5.5694358557311565e-08j),
        (5.4526025420664305e-05+3.888107582875032e-08j),
        (0.0005361901220829432+4.62619742452579e-06j),
        (4.173903992699178e-09+0.0008830678855368006j),
        (0.08099433117134122-10.06905117186192j),
        (1.1184185426367315e-07-5.28631116256997e-13j),
        (3.188430176582592e-08+2.564512837743253e-10j),
        (4.4669503587630135e-05+7.258661804079071e-07j),
        (0.14889077435625694+5.307480496396653j),
        (0.6593613969303421+4.842833092650519j),
        (0.0006722002576556665-1.8857236866490004e-05j),
        (5.3823110128657797e-05+1.9184607654230947e-05j),
        (0.000539613495862606-1.471060403559489e-05j),
    ),
    "SL": (
        (2.8931280345173005e-14+1.9744253826334814j),
        (1.3932344682352902e-14+0.9508177533880131j),
        (0.0002500638960103916-3.6641894615603325e-18j),
        (5.7618409218984236e-05-8.442832860738091e-19j),
        (9.21839535420695e-05+0j),
        0.26347901014225505j,
        -2428.114494651195j,
        (3.3370006470061934e-05+0j),
        (7.68894158296358e-06+0j),
        (2.7419041930377745e-05+0j),
        (0.00017387737393509406+1.9746426926262572j),
        (0.3277102838799473+1.3603816726367j),
        (0.00025009141864250193-2.2021826672563977e-08j),
        (5.762475083928614e-05-5.074153611167981e-09j),
        (9.219173050098336e-05-6.222600181524991e-09j),
    ),
}


@pytest.mark.parametrize("name", UNCHANGED)
def test_AA_059a_pec_unchanged(name):
    """V_i of both modes, both kernels and the port kernel on `halfspace` (HS) and `pec` stacks, one
    of them with two pec ends: the values of commit b788748 within the limits of D171 (since
    WP-10d-1 V_i comes from impedances, AA-062a): V_i and G~^A relative, K~^Phi and P~^Phi times the
    cancellation of their formulas. On a pec plane V_i is exactly 0."""
    stack = STACKS[name]
    z, zp, z_g = UNCHANGED_PLACES[name]
    got = []
    for krho in UNCHANGED_K:
        got += [tl.v_i("h", stack, OMEGA, krho, z, zp), tl.v_i("e", stack, OMEGA, krho, z, zp),
                *kernels.spectral_kernels(stack, OMEGA, krho, z, zp),
                ports.voltage_kernel_spectral(stack, OMEGA, krho, z_g, zp, zp)]
        assert tl._v_i_pair(stack, OMEGA, krho, z, zp) == (got[-5], got[-4])
        for end, height in ((stack.bottom, stack.heights[0]), (stack.top, stack.heights[-1])):
            if end == "pec":
                assert tl._v_i_pair(stack, OMEGA, krho, height, zp) == (0j, 0j)
                assert tl.v_i("e", stack, OMEGA, krho, zp, height) == 0j
    size = []
    for k, krho in enumerate(UNCHANGED_K):
        v_h, v_e, g = UNCHANGED[name][5 * k:5 * k + 3]
        size += [abs(v_h), abs(v_e), abs(g), phi_measure(v_h, v_e, OMEGA, krho),
                 port_measure(stack, OMEGA, krho, z_g, zp, zp)]
    ratio = [abs(a - b) / c for a, b, c in zip(got, UNCHANGED[name], size, strict=True)]
    log("test_AA_059a_pec_unchanged", name, worst=max(ratio), tol=REL)
    assert max(ratio) <= REL
