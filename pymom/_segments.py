"""Averages of the layer functions over vertical segments, in closed form (WP-13a, rung 7).

spec/algorithms/vertical-kernels.md Sec. 6, 7; derivation docs/derivations/vertical-averages.md.
The average of f over a segment (z_a, z_b) inside one layer, with the weight w, is int_0^1 u^w f du,
u = (z - z_a)/(z_b - z_a); a level is a segment of length 0. In the layer of a segment, with x =
j k_z (z_b - z_a) and Z its impedance, Z_L the impedance seen downwards at z_a and Z_U upwards at
z_b, a wave from below has the voltage D = Z_L ch + Z sh and the current D^ = Z_L sh + Z ch
(argument x u), one from above U = Z_U ch + Z sh and U^ = Z_U sh + Z ch (argument x (1 - u)).

First part: the integrals of these functions (Sec. 6.1). Every one carries the factor e^{-x}, so
nothing grows. Second part: the averages of V_i, I_v and W = V_v less the 1 V of the source, of one
mode, given as `pymom.tl._Line`.

Private module: no register ID. It serves `pymom.kernels.k_phi_average`, `c_phi_average` and
`g_a_zz_average`; the arguments are checked there.
"""

import cmath
import functools
import math
from fractions import Fraction
from typing import NamedTuple

from pymom import tl

SERIES_BELOW = 2.0
"""The integrals are summed as power series for |x| < SERIES_BELOW, x = j k_z l, else formed from
exponentials (vertical-kernels.md Sec. 6.1).

Decision: D175
"""

SERIES_STOP = 1.0e-17
"""A power series ends where |x^n/n!| is at most SERIES_STOP times the modulus of the sum (and
n > 4). "At most": at x = 0 the sums with an odd number of sh are 0.

Decision: D175
"""

_SERIES_LAST = 40
"""A power series that has not ended with this n is an error (WP-13a Sec. 4a): a guard, not an
accuracy setting; for |x| < 2 the series ends before n = 30."""

_CH, _SH = 0, 1  # e(ch), e(sh) of Sec. 6.1: the parity of the powers in the series


# ---------------------------------------------------------------- the integrals, Sec. 6.1


def _series(x, coefficient):
    """e^{-x} sum_n x^n/n! coefficient(n). Serves the three averages of `pymom.kernels`."""
    total, term = 0j, 1.0 + 0j
    for n in range(_SERIES_LAST + 1):
        if n > 0:
            term *= x / n
        total += term * coefficient(n)
        if n > 4 and abs(term) <= SERIES_STOP * abs(total):
            return total * cmath.exp(-x)
    raise RuntimeError(f"the power series of an average has not ended at n = {_SERIES_LAST}, "
                       f"x = {x!r}")


@functools.lru_cache(maxsize=None)
def _q_coefficient(a, b, p, q, n):
    """sum_{i+j=n} C(n, i) B(i+p+q+2, j+1)/(i+p+1), i = e(a), j = e(b) mod 2; B: beta function.
    Serves the three averages."""
    return float(sum((Fraction(math.comb(n, i) * math.factorial(i + p + q + 1)
                               * math.factorial(n - i), math.factorial(n + p + q + 2) * (i + p + 1))
                      for i in range(a, n + 1, 2) if (n - i) % 2 == b), Fraction(0)))


@functools.lru_cache(maxsize=None)
def _p_coefficient(a, b, p, n):
    """sum_{i+j=n} C(n, i) B(i+p+1, j+1), i = e(a), j = e(b) mod 2. Serves the three averages."""
    return float(sum((Fraction(math.comb(n, i) * math.factorial(i + p) * math.factorial(n - i),
                               math.factorial(n + p + 1))
                      for i in range(a, n + 1, 2) if (n - i) % 2 == b), Fraction(0)))


def _moment(j, c, start, end):
    """M_j(c, p) = e^p int_0^1 t^j e^{-c t} dt, with start = e^p and end = e^{p-c}; c = 0 allowed.
    Serves the three averages."""
    if c == 0:
        return start / (j + 1)
    value = (start - end) / c
    for i in range(1, j + 1):
        value = (i * value - end) / c
    return value


def _falls(x):
    """{-1: e^{-2x}, 1: 1}: e^{-x + sigma x} for the two signs sigma, and e^{-x}.
    Serves the three averages."""
    return {-1: cmath.exp(-2.0 * x), 1: 1.0 + 0j}, cmath.exp(-x)


def _sign(function, sigma):
    """The weight of e^{sigma y} in 2 ch y (1) and in 2 sh y (sigma). Serves the three averages."""
    return sigma if function == _SH else 1


def _s(a, w, x):
    """S_a^w = e^{-x} int_0^1 u^w a(x u) du, a = _CH or _SH, w = 0, 1 or 2.
    Serves the three averages."""
    if abs(x) < SERIES_BELOW:
        return _series(x, lambda k: 1.0 / (k + w + 1) if k % 2 == a else 0.0)
    fall, half = _falls(x)
    return 0.5 * sum(_sign(a, sigma) * _moment(w, -sigma * x, half, fall[sigma])
                     for sigma in (1, -1))


def _r(a, w, x):
    """R_a^w = e^{-x} int_0^1 u^w a(x (1 - u)) du, w = 0 or 1. Not S_a^0 - S_a^1 for w = 1: that
    loses digits like |x|. Serves the three averages."""
    if w == 0:
        return _s(a, 0, x)
    if abs(x) < SERIES_BELOW:
        return _series(x, lambda k: 1.0 / ((k + 1) * (k + 2)) if k % 2 == a else 0.0)
    fall, half = _falls(x)
    return 0.5 * sum(_sign(a, sigma) * _moment(1, sigma * x, fall[sigma], half)
                     for sigma in (1, -1))


def _p(a, b, p, x):
    """P_ab^p = e^{-x} int_0^1 t^p a(x t) b(x (1 - t)) dt. Serves the three averages."""
    if abs(x) < SERIES_BELOW:
        return _series(x, lambda n: _p_coefficient(a, b, p, n))
    fall, _ = _falls(x)
    total = 0j
    for sigma in (1, -1):
        for tau in (1, -1):
            total += (_sign(a, sigma) * _sign(b, tau)
                      * _moment(p, (tau - sigma) * x, fall[tau], fall[sigma]))
    return 0.25 * total


def _q(a, b, p, q, x):
    """Q_ab^{p,q} = e^{-x} int int_{0<t<t'<1} t^p t'^q a(x t) b(x (1 - t')) dt dt'.
    Serves the three averages."""
    if abs(x) < SERIES_BELOW:
        return _series(x, lambda n: _q_coefficient(a, b, p, q, n))
    fall, half = _falls(x)
    total = 0j
    for sigma in (1, -1):
        alpha = -sigma * x
        for tau in (1, -1):
            # the inner integral over t: its value at t = 0, then its values at t = t'
            part = (math.factorial(p) / alpha ** (p + 1)
                    * _moment(q, tau * x, fall[tau], half))
            for j in range(p + 1):
                part -= (math.factorial(p) / (math.factorial(j) * alpha ** (p - j + 1))
                         * _moment(q + j, (tau - sigma) * x, fall[tau], fall[sigma]))
            total += _sign(a, sigma) * _sign(b, tau) * part
    return 0.25 * total


# ---------------------------------------------------------------- the averages, Sec. 7


class Place(NamedTuple):
    """A segment, or a level with z_a == z_b, in the layer n (1-based)."""

    n: int
    z_a: float
    z_b: float


class _Segment(NamedTuple):
    """The notation of Sec. 6 for one mode in one `Place`. down, down_hat: the factors (of ch, of
    sh) of the voltage D and of the current D^ of a wave from below; up, up_hat: of U, U^."""

    x: complex
    zc: complex
    z_l: complex
    z_u: complex
    s: complex  # 1 - e^{-2x}

    @property
    def down(self):
        return self.z_l, self.zc

    @property
    def down_hat(self):
        return self.zc, self.z_l

    @property
    def up(self):
        return self.z_u, self.zc

    @property
    def up_hat(self):
        return self.zc, self.z_u

    @property
    def norm(self):
        """N = (Z_L + Z_U) C + (Z_L Z_U/Z + Z) S, C = (2 - s)/2, S = s/2."""
        return ((self.z_l + self.z_u) * (2.0 - self.s) / 2.0
                + (self.z_l * self.z_u / self.zc + self.zc) * self.s / 2.0)

    def voltage_at_end(self, load):
        """Z_L C + Z S: e^{-x} times the voltage of a wave at the end of the segment away from its
        load, `load` being z_l or z_u."""
        return (load * (2.0 - self.s) + self.zc * self.s) / 2.0

    def current_at_end(self, load):
        """Z_L S + Z C: the same of the current."""
        return (load * self.s + self.zc * (2.0 - self.s)) / 2.0


def _segment(line, place):
    """The `_Segment` of `place` on `line`: the impedances at its two ends, not at those of its
    layer. Serves the three averages."""
    kz, zc = line.kz[place.n - 1], line.zc[place.n - 1]
    length = place.z_b - place.z_a
    return _Segment(1j * kz * length, zc, tl._seen_down(line, place.n, place.z_a),
                    tl._seen_up(line, place.n, place.z_b), tl._one_minus_exp(kz, length))


def _from_below(factors, w, x):
    """<D>^w or <D^>^w, factors `down` or `down_hat`. Serves the three averages."""
    return factors[_CH] * _s(_CH, w, x) + factors[_SH] * _s(_SH, w, x)


def _from_above(factors, w, x):
    """<U>^w or <U^>^w, factors `up` or `up_hat`. Serves the three averages."""
    return factors[_CH] * _r(_CH, w, x) + factors[_SH] * _r(_SH, w, x)


def _both(first, second, integral):
    """DU, D^U^ or DU^ of Sec. 6: first the factors of the wave from below, second of the one from
    above, integral(a, b) = Q_ab or P_ab. Serves the three averages."""
    return sum(first[a] * second[b] * integral(a, b) for a in (_CH, _SH) for b in (_CH, _SH))


def _is_below(field, source):
    """True for a field place below the source place (they do not overlap).
    Serves the three averages."""
    return field.z_b <= source.z_a


def _way(line, field, source):
    """The pieces (`pymom.tl._pieces`) from the end of the source segment that faces the field to
    the end of the field segment that faces the source. Serves the three averages."""
    if _is_below(field, source):
        return tl._pieces(line, source.n, source.z_a, field.n, field.z_b)
    return tl._pieces(line, source.n, source.z_b, field.n, field.z_a)


def _mean_voltage(line, field, source, value):
    """The average, weight 0, of the voltage over the field segment, which is `value` at the end of
    the source segment. Serves `k_phi_average`,
    `c_phi_average`."""
    for piece in _way(line, field, source):
        value *= tl._carried(*piece)
    seg = _segment(line, field)
    if _is_below(field, source):
        return value * _from_below(seg.down, 0, seg.x) / seg.voltage_at_end(seg.z_l)
    return value * _from_above(seg.up, 0, seg.x) / seg.voltage_at_end(seg.z_u)


def mean_v_i(line, field, source):
    """<V_i> over two `Place`, weights 0, in ohm. Serves `pymom.kernels.k_phi_average`."""
    seg = _segment(line, source)
    if field == source:
        return 2.0 * _both(seg.down, seg.up, lambda a, b: _q(a, b, 0, 0, seg.x)) / seg.norm
    if _is_below(field, source):
        value = seg.z_l * _from_above(seg.up, 0, seg.x) / seg.norm
    else:
        value = seg.z_u * _from_below(seg.down, 0, seg.x) / seg.norm
    return _mean_voltage(line, field, source, value)


def mean_i_v(line, field, source, w, v):
    """<I_v> over two `Place`, weight w at the field and v at the source, in S. Serves
    `pymom.kernels.g_a_zz_average`."""
    seg = _segment(line, source)
    if field == source:
        total = (_both(seg.down_hat, seg.up_hat, lambda a, b: _q(a, b, w, v, seg.x))
                 + _both(seg.down_hat, seg.up_hat, lambda a, b: _q(a, b, v, w, seg.x)))
        return total / (seg.zc**2 * seg.norm)
    below = _is_below(field, source)
    wave = (_from_above(seg.up_hat, v, seg.x) if below else _from_below(seg.down_hat, v, seg.x))
    value = wave / (seg.zc * seg.norm)
    for piece in _way(line, field, source):
        value *= tl._carried_current(*piece)
    seg = _segment(line, field)
    if below:
        return value * _from_below(seg.down_hat, w, seg.x) / seg.current_at_end(seg.z_l)
    return value * _from_above(seg.up_hat, w, seg.x) / seg.current_at_end(seg.z_u)


def mean_w(line, field, source, v):
    """<W> over two `Place`, weight 0 at the field and v at the source: V_v less the 1 V of the
    source above it, V_v itself below, no unit. The 1 V is never subtracted: above the source what
    the voltage lacks of it is carried. Serves `pymom.kernels.c_phi_average`."""
    seg = _segment(line, source)
    x, zc = seg.x, seg.zc
    if field == source:
        below = _both(seg.down, seg.up_hat, lambda a, b: _q(a, b, 0, v, x))
        above = (x * _both(seg.down, seg.up, lambda a, b: _q(a, b, v + 1, 0, x))
                 + _both(seg.down, seg.up_hat, lambda a, b: _p(a, b, v + 1, x))) / (v + 1)
        return -(below + above) / (zc * seg.norm)
    if _is_below(field, source):
        value = -seg.z_l * _from_above(seg.up_hat, v, x) / (zc * seg.norm)
        return _mean_voltage(line, field, source, value)
    volts = 1.0 / (v + 1)  # of the whole source segment
    missing = (volts * (x * seg.z_u * _from_below(seg.down, v + 1, x)
                        + zc * seg.voltage_at_end(seg.z_l)) / (zc * seg.norm))
    for piece in _way(line, field, source):
        missing = tl._missing_carried(missing, volts, *piece)
    seg = _segment(line, field)
    x = seg.x
    lost = x * volts * (seg.z_u * _s(_SH, 1, x) + seg.zc * _s(_CH, 1, x))
    return -(missing * _from_above(seg.up, 0, x) + lost) / seg.voltage_at_end(seg.z_u)
