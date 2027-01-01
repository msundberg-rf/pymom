"""Rung 2, WP-10d-1: the layer response from impedances (AA-062a; tlgf.md Sec. 4 steps 3 to 8).

Three oracles (register entry AA-062a):
(i) `test_AA_062a_digits`: V_i, both kernels and the port kernel on random stacks against 40 digits
in mpmath. `Exact` is written from the transmission-line equations (AA-022) with tan, cos and sin
and shares no code with `pymom.tl`. Limits: D171. The C++ is held against the same
stacks and the same oracle in tests/native/test_native_integral.py.
(ii) `test_AA_062a_reflections`: open stacks against the reflection form (tlgf.md Sec. 4a), put
together here from the public functions of AA-059 to AA-069. Limit: D73.
(iii) `test_AA_062a_cover`: two metal heights between two conductors at low frequency, where the
reflection form did not converge, against the Sommerfeld integral of the 40-digit kernel.

The accuracy checks print "R2LOG {json}" (run with -s, or -rP for passed tests).
"""

import cmath
import functools
import json
import math
import random

import mpmath as mp
import pytest
from rung2_samples import E102, E434, LOSSY, MAG, MODES, OMEGA, UNI, VAC, close_s, krho_vi, scale_s

from pymom import greens, kernels, ports, sommerfeld, tl

DIGITS = 40
"""Digits of the oracle (register AA-062a)."""
REL = 3.0e-13
"""Limit of the layer response against 40 digits: V_i and G~^A relative; K~^Phi and P~^Phi times the
cancellation of their formulas (`Exact`).

Decision: D171
"""
LEAST = 1.0e-250
"""Smaller values are not compared.

Decision: D171
"""
TOL_062 = dict(rel=1.0e-12, abs_s=1.0e-12)
"""Tolerance of AA-062 (D73): relative, or in units of S.

Decision: D73
"""
SEED = 20261229
"""Seed of the random stacks (writer's choice)."""
STACKS_PER_PART = 25
"""Stacks per case of `test_AA_062a_digits`; eight cases."""

MM = 1.0e-3
UM = 1.0e-6


def log(test, case, **extra):
    print("R2LOG " + json.dumps({"test": test, "case": case, **extra}, default=str))


def phi_measure(v_h, v_e, omega, krho):
    """The size of K~^Phi for its limit (D171): omega eps_0 (|V^h| + |V^e|)/|k_rho|^2, the value
    times the cancellation of (50)."""
    return omega * tl.EPS_0 * (abs(v_h) + abs(v_e)) / abs(krho)**2


def port_measure(stack, omega, krho, z_g, z_p, zp):
    """The size of P~^Phi for its limit (D171), from `tl.v_i`: omega eps_0 times the sum over the
    pieces of the span of |eps_t/eps_z| (|V^e(top)| + |V^e(bottom)|)/|k_z^e|^2. For the tests that
    compare with printed values; the 40-digit test makes its own (`Exact.port`)."""
    cuts = sorted({z_g, z_p} | {h for h in (*stack.heights[1:-1], zp) if z_g < h < z_p})
    volts = [abs(tl.v_i("e", stack, omega, krho, z, zp)) for z in cuts]
    kz = tl.layer_constants("e", stack, omega, krho)[0]
    size = 0.0
    for lower, bottom, top in zip(cuts, volts, volts[1:]):
        n = stack.layer_of(lower) - 1
        layer = stack.layers[n]
        size += abs(layer.eps_t / layer.eps_z) * (top + bottom) / abs(kz[n])**2
    return omega * tl.EPS_0 * size


# ------------------------------------------------------------------- the 40-digit oracle


def _mp(x):
    x = complex(x)
    return mp.mpc(x.real, x.imag)


class Exact:
    """The layer response of one (stack, omega, k_rho) with DIGITS digits, from the double inputs.

    A line of impedance Z with the load Z_L at x = 0 has, at the distance x, the voltage
    proportional to Z_L cos(k x) + j Z sin(k x) and the impedance
    Z (Z_L + j Z tan(k x))/(Z + j Z_L tan(k x)). A half-space has the impedance Z and the voltage
    e^{-j k x}. Works inside `mp.workdps(DIGITS)`.
    """

    def __init__(self, stack, omega, krho):
        self.stack, self.omega, self.krho = stack, mp.mpf(omega), _mp(krho)
        self.eps_0, self.mu_0 = mp.mpf(tl.EPS_0), mp.mpf(tl.MU_0)
        self.heights = [None if math.isinf(h) else mp.mpf(h) for h in stack.heights]
        self.lines = {}

    @functools.cached_property
    def z_s(self):
        """The surface impedance of the ground (AS-072a)."""
        metal = self.stack.ground
        sigma, t = mp.mpf(metal.sigma), mp.mpf(metal.t)
        delta = mp.sqrt(2 / (self.omega * self.mu_0 * sigma))
        return mp.mpf(metal.roughness) * (1 + 1j) / (sigma * delta) * mp.coth((1 + 1j) * t / delta)

    def line(self, mode):
        """(k_z, Z, load below, load above) per layer, bottom first."""
        if mode in self.lines:
            return self.lines[mode]
        k, zc = [], []
        for layer in self.stack.layers:
            eps_t, mu_t = _mp(layer.eps_t), _mp(layer.mu_t)
            nu = eps_t / _mp(layer.eps_z) if mode == "e" else mu_t / _mp(layer.mu_z)
            root = mp.sqrt(self.omega**2 * self.mu_0 * self.eps_0 * mu_t * eps_t
                           - nu * self.krho**2)
            if root.imag > 0:
                root = -root
            k.append(root)
            zc.append(root / (self.omega * self.eps_0 * eps_t) if mode == "e"
                      else self.omega * self.mu_0 * mu_t / root)
        ends = {"pec": lambda: mp.mpf(0), "metal": lambda: self.z_s, "halfspace": lambda: None}
        count = len(k)
        self.lines[mode] = k, zc, [ends[self.stack.bottom]()], [ends[self.stack.top]()]
        for n in range(count - 1):
            self.lines[mode][2].append(self.seen(mode, n, "below", self.heights[n + 1]))
        for n in range(count - 1, 0, -1):
            self.lines[mode][3].insert(0, None)
            self.lines[mode][3][0] = self.seen(mode, n, "above", self.heights[n], first=True)
        return self.lines[mode]

    def seen(self, mode, n, side, z, first=False):
        """The impedance seen at the height z of layer n (0-based) downwards or upwards. first: the
        load of this layer is the second of the list (the list is being filled from the top)."""
        k, zc, below, above = self.lines[mode]
        load = below[n] if side == "below" else above[1 if first else n]
        if load is None:
            return zc[n]
        x = z - self.heights[n] if side == "below" else self.heights[n + 1] - z
        slope = 1j * mp.tan(k[n] * x)
        return zc[n] * (load + zc[n] * slope) / (zc[n] + load * slope)

    def drop(self, mode, n, z, start):
        """V(z)/V(start) in layer n for z <= start, the source above."""
        k, zc, below, _ = self.line(mode)
        if below[n] is None:
            return mp.exp(-1j * k[n] * (start - z))
        at = [below[n] * mp.cos(k[n] * x) + 1j * zc[n] * mp.sin(k[n] * x)
              for x in (z - self.heights[n], start - self.heights[n])]
        return at[0] / at[1]

    def v(self, mode, z, zp):
        """V_i(z|z') of the mode."""
        z, zp = min(z, zp), max(z, zp)
        m, n = self.stack.layer_of(z) - 1, self.stack.layer_of(zp) - 1
        self.line(mode)
        z, start = mp.mpf(z), mp.mpf(zp)
        down, up = (self.seen(mode, n, side, start) for side in ("below", "above"))
        if down == 0 or up == 0:
            return mp.mpc(0)
        value = down * up / (down + up)
        while n > m:
            value *= self.drop(mode, n, self.heights[n], start)
            start = self.heights[n]
            n -= 1
        return value * self.drop(mode, m, z, start)

    def kernels(self, z, zp):
        """(V^h, V^e, G~^A, K~^Phi, the measure of K~^Phi of D171)."""
        v_h, v_e = self.v("h", z, zp), self.v("e", z, zp)
        factor = self.omega * self.eps_0
        return (v_h, v_e, v_h / (1j * self.omega * self.mu_0),
                -1j * factor * (v_h - v_e) / self.krho**2,
                factor * (abs(v_h) + abs(v_e)) / abs(self.krho)**2)

    def port(self, z_g, z_p, zp):
        """(P~^Phi, the measure of P~^Phi of D171) of the span z_g ... z_p."""
        cuts = sorted({z_g, z_p} | {h for h in (*self.stack.heights[1:-1], zp) if z_g < h < z_p})
        volts = [self.v("e", z, zp) for z in cuts]
        k = self.line("e")[0]
        total, size = mp.mpc(0), mp.mpf(0)
        for lower, bottom, top in zip(cuts, volts, volts[1:]):
            n = self.stack.layer_of(lower) - 1
            layer = self.stack.layers[n]
            ratio = _mp(layer.eps_t) / _mp(layer.eps_z)
            total += ratio * (top - bottom) / k[n]**2
            size += abs(ratio) * (abs(top) + abs(bottom)) / abs(k[n])**2
        factor = self.omega * self.eps_0
        return -1j * factor * total, factor * size


# ------------------------------------------------------------------- the random stacks


def _random_layer(rng):
    """Isotropic (3 of 4) or uniaxial, magnetic in one of three, with or without a small loss."""
    def medium(top):
        loss = rng.choice((0.0, 0.001, 0.02))
        return rng.uniform(1.0, top) * (1.0 - 1j * loss)

    eps, mu = medium(12.0), medium(3.0) if rng.random() < 0.34 else 1.0
    eps_z, mu_z = eps, mu
    if rng.random() < 0.25:
        eps_z = medium(12.0)
        mu_z = medium(3.0) if mu != 1.0 else 1.0
    return tl.Layer(eps, eps_z, mu, mu_z)


def random_case(rng, finite):
    """(stack, omega, k_rho of 5 points on the path and 5 on the tail, the heights tried) with
    `finite` layers of 10 um to 3 mm between random ends; an open end is one more layer."""
    bottom = rng.choice(("halfspace", "pec", "metal"))
    top = rng.choice(("halfspace", "pec"))
    layers = [_random_layer(rng) for _ in range(finite + (bottom, top).count("halfspace"))]
    z = [rng.uniform(-1.0, 1.0) * MM]
    for _ in range(finite):
        z.append(z[-1] + math.exp(rng.uniform(math.log(10.0 * UM), math.log(3.0 * MM))))
    ground = None
    if bottom == "metal":
        ground = tl.Ground(math.exp(rng.uniform(math.log(1.0e4), math.log(6.0e7))),
                           rng.uniform(1.0, 40.0) * UM, rng.uniform(1.0, 2.0))
    stack = tl.Stack(layers, z[bottom != "halfspace":len(z) - (top == "pec")], bottom, top,
                     z_bottom=None if bottom == "halfspace" else z[0],
                     z_top=z[-1] if top == "pec" else None, ground=ground)
    omega = 2.0 * math.pi * math.exp(rng.uniform(math.log(1.0e5), math.log(4.0e10)))
    k0, n_max = sommerfeld._scales(stack, omega)
    a = sommerfeld._default_a(k0, n_max)
    krho = []
    for _ in range(5):
        t = rng.uniform(0.02, 0.98) * math.pi
        krho.append(complex(a * math.sin(t / 2.0)**2, k0 * math.sin(t)))
    krho += [a * math.exp(rng.uniform(0.0, math.log(1.0e4))) for _ in range(5)]
    heights = list(z)
    heights += [lo + rng.random() * (hi - lo) for lo, hi in zip(z, z[1:])]
    if bottom == "halfspace":
        heights.append(z[0] - rng.uniform(0.0, 2.0) * MM)
    if top == "halfspace":
        heights.append(z[-1] + rng.uniform(0.0, 2.0) * MM)
    return stack, omega, krho, heights


def digit_cases(part):
    """The stacks of one part with, per k_rho, two heights and the span of a filament with its
    source height: (stack, omega, [(k_rho, z, z', z_g, z_p, source)])."""
    rng = random.Random(SEED + part)
    for number in range(STACKS_PER_PART):
        stack, omega, krho, heights = random_case(rng, 1 + (part + number) % 8)
        points = []
        for one in krho:
            z, zp = rng.choice(heights), rng.choice(heights)
            z_g, z_p = sorted(rng.sample(heights, 2))
            source = z_p if rng.random() < 0.5 else rng.choice(heights)
            points.append((one, z, zp, z_g, z_p, source))
        yield stack, omega, points


@functools.lru_cache(maxsize=None)
def digit_references(part):
    """The cases of `digit_cases` with their 40-digit values, each a (value, measure) pair of
    doubles: V^h, V^e, G~^A, K~^Phi, P~^Phi."""
    out = []
    with mp.workdps(DIGITS):
        for stack, omega, points in digit_cases(part):
            for krho, z, zp, z_g, z_p, source in points:
                exact = Exact(stack, omega, krho)
                v_h, v_e, g, k, k_size = exact.kernels(z, zp)
                p, p_size = exact.port(z_g, z_p, source)
                values = [(complex(one), float(size)) for one, size in (
                    (v_h, abs(v_h)), (v_e, abs(v_e)), (g, abs(g)), (k, k_size), (p, p_size))]
                out.append((stack, omega, (krho, z, zp, z_g, z_p, source), values))
    return out


def of_limit(got, value, size):
    """|got - value| in units of `size`; 0 for a value below LEAST (D171)."""
    if size < LEAST:
        return 0.0
    return abs(got - value) / size


# ------------------------------------------------------------------- AA-062a


@pytest.mark.parametrize("part", range(8))
def test_AA_062a_digits(part):
    """V_i of both modes, G~^A, K~^Phi and P~^Phi on 25 of the 200 random stacks (1 to 8 finite
    layers of 10 um to 3 mm; bottom open, `pec` or metal, top open or `pec`; isotropic, uniaxial and
    magnetic media; 0.1 MHz to 40 GHz; 5 k_rho on the path, 5 on the tail up to 1e4 of its start)
    against 40 digits: D171."""
    worst = dict.fromkeys(("V^h", "V^e", "G", "K", "P"), 0.0)
    compared = 0
    for stack, omega, (krho, z, zp, z_g, z_p, source), values in digit_references(part):
        got = (tl.v_i("h", stack, omega, krho, z, zp), tl.v_i("e", stack, omega, krho, z, zp),
               kernels.g_a_vv_spectral(stack, omega, krho, z, zp),
               kernels.k_phi_spectral(stack, omega, krho, z, zp),
               ports.voltage_kernel_spectral(stack, omega, krho, z_g, z_p, source))
        for name, one, (value, size) in zip(worst, got, values):
            worst[name] = max(worst[name], of_limit(one, value, size))
            compared += size >= LEAST
    log("test_AA_062a_digits", f"part {part}", tol=REL, compared=compared, **worst)
    assert compared > 0.6 * 5 * 10 * STACKS_PER_PART
    assert max(worst.values()) <= REL


OPEN = {
    "two media": tl.Stack([E102, VAC], [0.0]),
    "slab": tl.Stack([VAC, LOSSY, E102], [0.0, 1.0 * MM]),
    "five layers": tl.Stack([E102, UNI, MAG, LOSSY, VAC],
                            [0.635 * MM, 0.835 * MM, 1.335 * MM, 2.335 * MM]),
    "six layers": tl.Stack([VAC, E434, MAG, E102, UNI, VAC],
                           [0.0, 0.3 * MM, 0.4 * MM, 1.4 * MM, 1.5 * MM]),
}
"""Stacks with two open ends: the reflection form has no small differences there."""


def reflected(mode, stack, krho, z, zp):
    """V_i(z|z') by the reflection form (tlgf.md Sec. 4a) from the public functions of `pymom.tl`,
    with the k_z and Z of every layer: (V_i, S of D73)."""
    kz, zc, t = tl.layer_constants(mode, stack, OMEGA, krho)
    left = tl.gamma_left(zc, t, stack.bottom)
    right = tl.gamma_right(zc, t, stack.top)
    size = scale_s(zc, stack.layer_of(z), stack.layer_of(zp))
    z, zp = min(z, zp), max(z, zp)
    m, n = stack.layer_of(z), stack.layer_of(zp)

    def in_source_layer(height):
        i = n - 1
        return tl.v_i_same_layer(kz[i], zc[i], left[i], right[i], t[i], height, zp,
                                 stack.heights[i], stack.heights[i + 1])

    if m == n:
        return in_source_layer(z), size
    return tl.transfer_below(in_source_layer(stack.heights[n - 1]), m, n, z, kz, left, t,
                             stack), size


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", OPEN)
def test_AA_062a_reflections(name, mode):
    """V_i on open stacks against the reflection form put together from AA-059 to AA-069: every
    pair of the interfaces, two heights inside every layer and one in each half-space, so also with
    all layers between the two; the k_rho of D72; D73."""
    stack = OPEN[name]
    inner = stack.heights[1:-1]
    heights = [inner[0] - 0.7 * MM, *inner, inner[-1] + 0.4 * MM]
    for lo, hi in zip(inner, inner[1:]):
        heights += [lo + 0.2 * (hi - lo), lo + 0.7 * (hi - lo)]
    bad, between = [], 0
    for krho in krho_vi(stack, mode):
        for z in heights:
            for zp in heights:
                want, size = reflected(mode, stack, krho, z, zp)
                if not close_s(tl.v_i(mode, stack, OMEGA, krho, z, zp), want, size, **TOL_062):
                    bad.append((krho, z, zp, want))
                between = max(between, abs(stack.layer_of(z) - stack.layer_of(zp)) - 1)
    assert not bad, bad[:5]
    assert between == stack.n_layers - 2


FREQUENCIES = (0.01e6, 0.1e6, 1.0e6, 3.0e6, 10.0e6, 1000.0e6)
COVER = (5.0 * MM, 20.0 * MM)


@pytest.mark.parametrize("cover", COVER)
@pytest.mark.parametrize("f", FREQUENCIES)
def test_AA_062a_cover(f, cover):
    """Two metal heights, 0.762 and 1.27 mm, on a substrate with a `pec` ground, the `pec` cover 5
    and 20 mm above them: `greens.k_phi` converges from 0.01 MHz to 1 GHz (the reflection form did
    not at 1 MHz and below) and agrees with the Sommerfeld integral of the 40-digit K~^Phi within
    the sum of the two E_S."""
    lower, upper = 0.762 * MM, 1.27 * MM
    stack = tl.Stack([LOSSY, tl.Layer(2.2, 2.2, 1.0, 1.0), VAC], [lower, upper], "pec", "pec",
                     z_bottom=0.0, z_top=upper + cover)
    omega = 2.0 * math.pi * f

    def exact(krho):
        with mp.workdps(DIGITS):
            return complex(Exact(stack, omega, krho).kernels(lower, upper)[3])

    for rho in (0.0, 3.0 * MM):
        got = greens.k_phi(stack, omega, rho, lower, upper)
        ref = sommerfeld.s0(exact, stack, omega, rho, upper - lower, retry=True)
        ratio = abs(got.value - ref.value) / (got.error + ref.error)
        log("test_AA_062a_cover", f"{f:g} Hz, {cover}, {rho}", ratio=ratio, value=got.value,
            error=got.error)
        assert cmath.isfinite(got.value) and got.error <= 1.0e-9 * abs(got.value)
        assert ratio <= 1.0
