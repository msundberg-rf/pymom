"""The reference of rung 7 (register AA-062b) and the random stacks it is used on (WP-13a Sec. 6).

`Exact` solves the transmission-line equations (22) and (23) of MM1997 for one (stack, omega, k_rho)
with DIGITS digits: in every layer, cut at the ends of the source, the voltage is

    V = A e^{-gamma (z - lo)} + B e^{-gamma (hi - z)} + a polynomial,      gamma = j k_z,

and I follows from dV/dz. The polynomial is the particular solution of a source spread over its
segment with the density t^v/l, t = (z - z_a)/l (V_i, I_i: a shunt current; V_v, I_v: a series
voltage); a source at a level is a jump at that height. The amplitudes A, B are the solution of the
linear system of the conditions at every height and at the ends, the averages over a segment are the
exact moments of these functions.

Nothing here is taken from spec/algorithms/vertical-kernels.md Sec. 6, 7, and of `pymom` only the
stack and the constants eps_0, mu_0 are used. Not a test module (no test_ prefix).
"""

import functools
import math

import mpmath as mp

from pymom import tl

DIGITS = 60
"""Digits of the reference (register AA-062b)."""
LEAST = 1.0e-250
"""Smaller values are not compared.

Decision: D171
"""


def to_mp(x):
    """The double as an mpmath number."""
    x = complex(x)
    return mp.mpc(x.real, x.imag)


def _solved(rows, count):
    """The solution of the linear system whose rows are ({column: coefficient}, right side): Gauss
    elimination in the order of the columns, each time with the largest coefficient of the column.
    A condition holds the amplitudes next to one height only, so few rows hold a column."""
    rows = [(dict(row), right) for row, right in rows]
    done = []
    for column in range(count):
        holding = [one for one in rows if column in one[0]]
        pivot = max(holding, key=lambda one: abs(one[0][column]))
        rows = [one for one in rows if column not in one[0]]
        for row, right in holding:
            if row is pivot[0]:
                continue
            factor = row.pop(column) / pivot[0][column]
            for other, value in pivot[0].items():
                if other != column:
                    row[other] = row[other] - factor * value if other in row else -factor * value
            rows.append((row, right - factor * pivot[1]))
        done.append(pivot)
    out = [None] * count
    for column in reversed(range(count)):
        row, right = done[column]
        for other, value in row.items():
            if other != column:
                right = right - value * out[other]
        out[column] = right / row[column]
    return out


class Piece:
    """One layer, or a part of one: gamma, Z, the ends (None: open) and the solution in it."""

    def __init__(self, gamma, zc, lo, hi):
        self.gamma, self.zc, self.lo, self.hi = gamma, zc, lo, hi
        self.column_a = self.column_b = None
        self.a = self.b = mp.mpc(0)
        self.v_p = self.i_p = (mp.mpc(0), mp.mpc(0))  # c_0 + c_1 t

    @functools.cached_property
    def fall(self):
        """e^{-gamma l} over the whole piece."""
        return mp.exp(-self.gamma * (self.hi - self.lo))

    def spread(self, kind, weight):
        """The particular solution for the density t^weight/l."""
        length = self.hi - self.lo
        density = (0, 1 / length) if weight else (1 / length, 0)
        slope = 1 / length**2 if weight else mp.mpf(0)
        if kind == "i":  # V'' - gamma^2 V = -gamma Z density
            self.v_p = tuple(self.zc / self.gamma * one for one in density)
            self.i_p = (-slope / self.gamma**2, mp.mpc(0))
        else:  # I'' - gamma^2 I = -gamma/Z density
            self.i_p = tuple(one / (self.gamma * self.zc) for one in density)
            self.v_p = (-slope / self.gamma**2, mp.mpc(0))

    def end(self, upper):
        """({column: coefficient of V}, V of the particular solution, the same of I) at an end."""
        if upper:
            up, down, t = (None if self.column_a is None else self.fall), mp.mpf(1), 1
        else:
            up, down, t = mp.mpf(1), (None if self.column_b is None else self.fall), 0
        volts, amps = {}, {}
        if self.column_a is not None:
            volts[self.column_a], amps[self.column_a] = up, up / self.zc
        if self.column_b is not None:
            volts[self.column_b], amps[self.column_b] = down, -down / self.zc
        return (volts, self.v_p[0] + t * self.v_p[1]), (amps, self.i_p[0] + t * self.i_p[1])

    def mean(self, z_a, z_b, weight):
        """(int_0^1 u^weight V du, the same of I), u = (z - z_a)/(z_b - z_a); at a
        height, z_a = z_b, the values there."""
        length = z_b - z_a
        up = self.a * mp.exp(-self.gamma * (z_a - self.lo)) if self.lo is not None else mp.mpc(0)
        down = self.b * mp.exp(-self.gamma * (self.hi - z_b)) if self.hi is not None else mp.mpc(0)
        if length != 0:
            # int e^{-c u} du, int u e^{-c u} du; the wave from above has 1 - u in place of u
            c = self.gamma * length
            fall = mp.exp(-c)
            plain, first = (1 - fall) / c, (1 - fall * (1 + c)) / c**2
            up *= first if weight else plain
            down *= plain - first if weight else plain
        volt, amp = up + down, (up - down) / self.zc
        if self.v_p != (0, 0) or self.i_p != (0, 0):  # the source segment: t = u there, or an end
            if length == 0:
                t = (z_a - self.lo) / (self.hi - self.lo)
                volt += self.v_p[0] + self.v_p[1] * t
                amp += self.i_p[0] + self.i_p[1] * t
            else:
                assert (z_a, z_b) == (self.lo, self.hi)
                w = weight
                volt += self.v_p[0] / (w + 1) + self.v_p[1] / (w + 2)
                amp += self.i_p[0] / (w + 1) + self.i_p[1] / (w + 2)
        return volt, amp


class Field:
    """Voltage and current of one source. planes: {height of a `pec` plane: 1 for the bottom, 0 for
    the top}; the voltage there is the one of the conductor, 0, not the sum of two waves."""

    def __init__(self, pieces, jump_at, jump, planes):
        self.pieces, self.jump_at, self.jump, self.planes = pieces, jump_at, jump, planes

    def mean(self, segment, weight=0):
        """(V, I) averaged over (z_a, z_b) with u^weight."""
        z_a, z_b = (mp.mpf(z) for z in segment)
        for piece in self.pieces:
            if (piece.lo is None or piece.lo <= z_a) and (piece.hi is None or z_b <= piece.hi):
                return piece.mean(z_a, z_b, weight)
        raise AssertionError(f"{segment} is not in one piece")

    def at(self, z, above=True):
        """(V, I) just above or just below the height z."""
        z = mp.mpf(z)
        jump = self.jump if z == self.jump_at else (mp.mpf(0), mp.mpf(0))
        if above and self.planes.get(z) == 0:  # the far side of a source on the top plane
            return mp.mpc(0), self.at(z, above=False)[1] + jump[1]
        for piece in reversed(self.pieces) if above else self.pieces:
            if (piece.lo is None or piece.lo <= z) and (piece.hi is None or z <= piece.hi):
                volt, amp = piece.mean(z, z, 0)
                if z in self.planes:
                    volt = mp.mpc(jump[0]) if self.planes[z] else -mp.mpc(jump[0])
                return volt, amp
        raise AssertionError(f"{z} is not in the stack")


class Exact:
    """The solutions of one (stack, omega, k_rho), from the double inputs. Works inside
    `mp.workdps(DIGITS)`. A source or a field is a pair (z_a, z_b) or one float, a level."""

    def __init__(self, stack, omega, krho):
        self.stack, self.omega, self.krho = stack, mp.mpf(omega), to_mp(krho)
        self.eps_0, self.mu_0 = mp.mpf(tl.EPS_0), mp.mpf(tl.MU_0)
        self.heights = [None if math.isinf(h) else mp.mpf(h) for h in stack.heights]
        self.fields = {}

    @functools.cached_property
    def z_s(self):
        """The surface impedance of the metal of the ground (AS-072a)."""
        metal = self.stack.ground
        sigma, t = mp.mpf(metal.sigma), mp.mpf(metal.t)
        delta = mp.sqrt(2 / (self.omega * self.mu_0 * sigma))
        return mp.mpf(metal.roughness) * (1 + 1j) / (sigma * delta) * mp.coth((1 + 1j) * t / delta)

    @functools.lru_cache(maxsize=None)  # noqa: B019 (a test object of short life)
    def media(self, mode):
        """[(gamma, Z)] per layer, bottom first (AA-017, AA-018)."""
        out = []
        for layer in self.stack.layers:
            eps_t, mu_t = to_mp(layer.eps_t), to_mp(layer.mu_t)
            nu = eps_t / to_mp(layer.eps_z) if mode == "e" else mu_t / to_mp(layer.mu_z)
            k_z = mp.sqrt(self.omega**2 * self.mu_0 * self.eps_0 * mu_t * eps_t - nu * self.krho**2)
            if k_z.imag > 0:
                k_z = -k_z
            out.append((1j * k_z, k_z / (self.omega * self.eps_0 * eps_t) if mode == "e"
                        else self.omega * self.mu_0 * mu_t / k_z))
        return out

    def field(self, mode, kind, source, weight=0):
        """The `Field` of a source of 1 A (kind "i") or 1 V (kind "v"): at a level, or spread over a
        segment with t^weight/l."""
        key = mode, kind, source, weight
        if key not in self.fields:
            self.fields[key] = self._field(*key)
        return self.fields[key]

    def _field(self, mode, kind, source, weight):
        level = not isinstance(source, tuple)
        ends = [mp.mpf(z) for z in ((source,) if level else source)]
        pieces = []
        for (gamma, zc), lo, hi in zip(self.media(mode), self.heights, self.heights[1:]):
            inside = [z for z in ends if (lo is None or lo < z) and (hi is None or z < hi)]
            cuts = [lo, *inside, hi]
            pieces += [Piece(gamma, zc, a, b) for a, b in zip(cuts, cuts[1:])]
        columns = 0
        for piece in pieces:  # in an open piece no wave comes from outside
            if piece.lo is not None:
                piece.column_a, columns = columns, columns + 1
            if piece.hi is not None:
                piece.column_b, columns = columns, columns + 1
            if not level and (piece.lo, piece.hi) == tuple(ends):
                piece.spread(kind, weight)
        step = (mp.mpf(0), mp.mpf(1)) if kind == "i" else (mp.mpf(1), mp.mpf(0))

        def jump(z):
            """(V above less V below, the same of I) at the height z."""
            return step if level and z == ends[0] else (mp.mpf(0), mp.mpf(0))

        rows = []
        first, last = pieces[0], pieces[-1]
        if first.lo is not None:  # V + Z_s I = 0 just below z_1 (Z_s = 0: a perfect conductor)
            z_s = self.z_s if self.stack.bottom == "metal" else mp.mpf(0)
            (volts, v_0), (amps, i_0) = first.end(upper=False)
            d_v, d_i = jump(first.lo)
            rows.append(({c: volts[c] + z_s * amps[c] for c in volts},
                         d_v + z_s * d_i - v_0 - z_s * i_0))
        for below, above in zip(pieces, pieces[1:]):
            for one, two, step_here in zip(below.end(upper=True), above.end(upper=False),
                                           jump(below.hi)):
                row = {c: -value for c, value in one[0].items()} | two[0]
                rows.append((row, step_here + one[1] - two[1]))
        if last.hi is not None:  # V = 0 just above z_{N+1}
            volts, v_0 = last.end(upper=True)[0]
            rows.append((volts, -jump(last.hi)[0] - v_0))
        amplitudes = _solved(rows, columns)
        for piece in pieces:
            piece.a = mp.mpc(0) if piece.column_a is None else amplitudes[piece.column_a]
            piece.b = mp.mpc(0) if piece.column_b is None else amplitudes[piece.column_b]
        planes = {z: at_bottom for z, end, at_bottom in (
            (self.heights[0], self.stack.bottom, 1), (self.heights[-1], self.stack.top, 0))
            if end == "pec"}
        return Field(pieces, ends[0] if level else None, step, planes)

    # ------------------------------------------------------------- what the tests compare with

    def point(self, name, mode, z, zp):
        """V_i, I_i, V_v or I_v (name "V_i", ...) at z, the source at z'; at z = z' just above."""
        return self.field(mode, name[2], zp).at(z)["VI".index(name[0])]

    def over(self, mode, kind, field, source, field_weight, source_weight):
        """(V, I) of the source (kind "i" or "v") averaged over the field place; at a level the
        values just above it."""
        solution = self.field(mode, kind, source, source_weight)
        if isinstance(field, tuple):
            return solution.mean(field, field_weight)
        return solution.at(field)

    def w(self, mode, field, source, weight=0):
        """The average of V_v less the step of 1 V above the source."""
        value = self.over(mode, "v", field, source, 0, weight)[0]
        if field == source:
            # int_0^1 t^v (1 - t) dt; at a level the value just above holds the whole step
            return value - (mp.mpf(1) / ((weight + 1) * (weight + 2)) if isinstance(field, tuple)
                            else 1)
        low = field[0] if isinstance(field, tuple) else field
        high = source[1] if isinstance(source, tuple) else source
        return value - mp.mpf(1) / (weight + 1) if low >= high else value

    def k_phi(self, field, source):
        """(K~^Phi (50) averaged, its size of D175)."""
        v_h, v_e = (self.over(mode, "i", field, source, 0, 0)[0] for mode in "he")
        factor = self.omega * self.eps_0
        return (-1j * factor * (v_h - v_e) / self.krho**2,
                factor * (abs(v_h) + abs(v_e)) / abs(self.krho)**2)

    def c_phi(self, field, source, weight=0):
        """(C~^Phi (51) averaged, its size of D175)."""
        w_h, w_e = (self.w(mode, field, source, weight) for mode in "he")
        mu_t = to_mp(self._layer(source).mu_t)
        factor = self.omega**2 * self.mu_0 * self.eps_0
        return (factor * mu_t * (w_h - w_e) / self.krho**2,
                factor * abs(mu_t) * (abs(w_h) + abs(w_e)) / abs(self.krho)**2)

    def g_a_zz(self, field, source, field_weight=0, source_weight=0):
        """(G~^A_zz (43) averaged, its modulus)."""
        amps = self.over("e", "v", field, source, field_weight, source_weight)[1]
        value = (to_mp(self._layer(field).mu_t) / to_mp(self._layer(source).eps_z) * amps
                 / (1j * self.omega * self.eps_0))
        return value, abs(value)

    def _layer(self, place):
        """The `Layer` of a level (the upper one on an interface, D4, D65) or of a segment."""
        low = place[0] if isinstance(place, tuple) else place
        return self.stack.layers[self.stack.layer_of(low) - 1]


# ------------------------------------------------------------------- the random stacks


def _random_layer(rng):
    """Half uniaxial with eps_t and eps_z independent; 40 % magnetic; loss tangents 0 to 0.1."""
    def medium(top):
        return rng.uniform(1.0, top) * (1.0 - 1j * rng.choice((0.0, rng.uniform(0.0, 0.1))))

    uniaxial, magnetic = rng.random() < 0.5, rng.random() < 0.4
    eps, mu = medium(12.0), medium(3.0) if magnetic else 1.0
    return tl.Layer(eps, medium(12.0) if uniaxial else eps,
                    mu, medium(3.0) if magnetic and uniaxial else mu)


def random_case(rng, finite):
    """(stack, omega, [k_rho]: 8 on the path and 8 on the tail, cuts) with `finite` layers of 1 um
    to 3 mm between random ends; an open end is one more layer. cuts: the heights of the stack, up
    to two more in every layer and two in an open end, sorted: the ends of the segments."""
    bottom = rng.choice(("halfspace", "pec", "metal"))
    top = rng.choice(("halfspace", "pec"))
    layers = [_random_layer(rng) for _ in range(finite + (bottom, top).count("halfspace"))]
    z = [rng.uniform(-1.0, 1.0) * 1.0e-3]
    for _ in range(finite):
        z.append(z[-1] + math.exp(rng.uniform(math.log(1.0e-6), math.log(3.0e-3))))
    ground = None
    if bottom == "metal":
        ground = tl.Ground(math.exp(rng.uniform(math.log(1.0e4), math.log(6.0e7))),
                           rng.uniform(1.0, 40.0) * 1.0e-6, rng.uniform(1.0, 2.0))
    stack = tl.Stack(layers, z[bottom != "halfspace":len(z) - (top == "pec")], bottom, top,
                     z_bottom=None if bottom == "halfspace" else z[0],
                     z_top=z[-1] if top == "pec" else None, ground=ground)
    cuts = list(z)
    for lo, hi in zip(z, z[1:]):
        cuts += [lo + rng.uniform(0.05, 0.95) * (hi - lo) for _ in range(rng.randrange(3))]
    if bottom == "halfspace":
        cuts += [z[0] - rng.uniform(0.0, 1.0) * 1.0e-3 for _ in range(2)]
    if top == "halfspace":
        cuts += [z[-1] + rng.uniform(0.0, 1.0) * 1.0e-3 for _ in range(2)]
    cuts = sorted(set(cuts))

    omega = 2.0 * math.pi * math.exp(rng.uniform(math.log(1.0e5), math.log(4.0e10)))
    k_0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    k_max = k_0 * max(math.sqrt(max(abs(one.eps_t), abs(one.eps_z))
                                * max(abs(one.mu_t), abs(one.mu_z))) for one in layers)
    krho = [complex(math.exp(rng.uniform(math.log(1.0e-3), math.log(0.9))) * 1.2 * k_max,
                    rng.choice((0.3, 1.0)) * k_0) for _ in range(8)]
    start, stop = 1.2 * k_max, min(1.0e4 * k_max, 70.0 / (cuts[-1] - cuts[0]))
    if stop > start:
        krho += [math.exp(rng.uniform(math.log(start), math.log(stop))) for _ in range(8)]
    return stack, omega, krho, cuts


def random_places(rng, stack, cuts):
    """(field, source): a segment with itself, two segments, a level and a segment either way, or
    two levels. The segments lie between neighbouring cuts; a level is one of the cuts or any height."""
    segments = list(zip(cuts, cuts[1:]))

    def level():
        if rng.random() < 0.6:
            return rng.choice(cuts)
        lo, hi = rng.choice(segments)
        return lo + rng.random() * (hi - lo)

    kind = rng.random()
    if kind < 0.25:
        one = rng.choice(segments)
        return one, one
    if kind < 0.55 and len(segments) > 1:
        return tuple(rng.sample(segments, 2))
    if kind < 0.9:
        segment = rng.choice(segments)
        while True:
            height = level() if rng.random() < 0.6 else rng.choice(segment)
            if not segment[0] < height < segment[1]:
                break
            if len(segments) == 1:
                height = segment[0]
                break
        return (height, segment) if rng.random() < 0.6 else (segment, height)
    one = level()
    return one, one if rng.random() < 0.3 else level()
