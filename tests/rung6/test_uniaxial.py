"""Rungs 5 to 7, WP-08t: strips and walls on layers whose eps and mu differ along and across
(D182; docs/derivations/uniaxial-layers.md).

Main oracle, the exact pair (Sec. 1 there): a layer of thickness h with eps_t, eps_z, mu_t, mu_z
and one of thickness a h with eps_t/a, a eps_z, mu_t/a, a mu_z are the same line for both modes,
at every k_rho and frequency, each layer with its own a. So a stack of isotropic layers gives the
exact answer for a stack of uniaxial ones (`Pair`). It has nu^e = nu^h in every layer; tests with
nu^e != nu^h have other oracles: the spectral kernel, the driver itself, a static limit.
Tolerances: WP-08t Sec. 6. Every accuracy test prints "R6LOG {json}" with its largest error (run
with -s, or -rP).
"""

import cmath
import json
import math

import numpy as np
import pytest

from pymom import (_native, circuit, deembed, greens, kernels, mom, ports, sommerfeld, sweep,
                   tables, tl)
from pymom.segment_tables import segment_table
from pymom.vias import ViaMesh, via_kernels, via_matrix

MM = 1.0e-3
GHZ = 1.0e9
OMEGA = 2.0 * math.pi * 5.0 * GHZ
AIR = tl.Layer(1.0, 1.0, 1.0, 1.0)
LARGE_K = 1.0e6
"""rad/m, where the kernels are compared with C_s/k_rho (AD-146a, AD-147a)."""


def log(test, **values):
    print("R6LOG " + json.dumps({"test": test, **values}, default=str))


def material(eps, mu=1.0):
    return tl.Layer(eps, eps, mu, mu)


class Pair:
    """An isotropic stack and the same with layer n stretched by factors[n]: `isotropic`,
    `uniaxial`; `height(z)` is the height in `uniaxial` that corresponds to z in `isotropic`."""

    def __init__(self, isotropic, factors):
        self.isotropic, self.factors = isotropic, factors
        assert len(factors) == len(isotropic.layers)
        old = isotropic.heights
        start = 0 if math.isfinite(old[0]) else 1
        new = [-math.inf] * start + [old[start]]
        for n in range(start, len(factors)):
            new.append(new[-1] + factors[n] * (old[n + 1] - old[n]))
        self.heights = new
        layers = [tl.Layer(one.eps_t / a, a * one.eps_z, one.mu_t / a, a * one.mu_z)
                  for one, a in zip(isotropic.layers, factors)]
        ends = {}
        if isotropic.bottom != "halfspace":
            ends["z_bottom"] = new[0]
        if isotropic.top != "halfspace":
            ends["z_top"] = new[-1]
        self.uniaxial = tl.Stack(layers, new[1:-1], isotropic.bottom, isotropic.top,
                                 ground=isotropic.ground, **ends)

    def height(self, z):
        old = self.isotropic.heights
        if z in old:
            return self.heights[old.index(z)]
        n = self.isotropic.layer_of(z) - 1
        if math.isfinite(old[n]):
            return self.heights[n] + self.factors[n] * (z - old[n])
        return self.heights[n + 1] - self.factors[n] * (old[n + 1] - z)


BOARD = tl.Stack([material(4.34 - 0.09j), material(10.2 - 0.02j, 1.3 - 0.01j),
                  material(3.0 - 0.01j), AIR],
                 [0.3 * MM, 0.762 * MM, 1.2 * MM], "pec", z_bottom=0.0)
"""Three materials under air, one magnetic."""
OPEN = tl.Stack([material(2.2 - 0.002j), material(6.0 - 0.05j, 1.5), AIR], [0.0, 0.5 * MM])
"""Open at both ends."""
PAIRS = {"three layers": Pair(BOARD, (1.7, 0.5, 3.0, 1.0)),
         "every layer": Pair(BOARD, (0.6, 2.3, 0.8, 1.4)),
         "open": Pair(OPEN, (0.7, 3.0, 1.0))}
"""Factors a from 0.5 to 3; in "every layer" and "open" half-spaces are stretched too."""

MIXED = tl.Stack([tl.Layer(4.5 - 0.09j, 3.1 - 0.05j, 1.0, 1.0),
                  tl.Layer(3.0 - 0.01j, 7.0, 1.3, 1.0),
                  tl.Layer(2.5, 2.9 - 0.03j, 1.2 - 0.02j, 1.6), AIR],
                 [0.3 * MM, 0.762 * MM, 1.2 * MM], "pec", z_bottom=0.0)
"""nu^e != nu^h in every layer of the board, lossy, two layers magnetic."""


# ------------------------------------------------------------------- the static parts


def static_check(test, static, spectral):
    """2 pi rho K_s against k_rho times the spectral kernel at LARGE_K on `MIXED`, inside each layer
    and on each interface (1e-6); and against the isotropic partner on the three pairs."""
    largest = 0.0
    for z in (0.15 * MM, 0.3 * MM, 0.5 * MM, 0.762 * MM, 1.0 * MM, 1.2 * MM, 1.5 * MM):
        c_s = 2.0 * math.pi * MM * static(MIXED, MM, z)
        exact = LARGE_K * spectral(MIXED, OMEGA, LARGE_K, z, z)
        largest = max(largest, abs(c_s - exact) / abs(exact))
    assert largest <= 1.0e-6
    for pair in PAIRS.values():
        for z in (*pair.isotropic.heights, 0.17 * MM, 0.4 * MM, 2.0 * MM):
            if math.isfinite(z):
                expected = static(pair.isotropic, MM, z)
                found = static(pair.uniaxial, MM, pair.height(z))
                assert abs(found - expected) <= 1.0e-14 * abs(expected)
    log(test, largest=largest, limit=1.0e-6)


def test_AD_146a_static():
    """G^A_xx,s with sqrt(mu_t) sqrt(mu_z): the limit of the spectral kernel, and the pair."""
    static_check("AD_146a_static", greens.static_part_a, kernels.g_a_vv_spectral)


def test_AD_147a_static():
    """K^Phi_s with sqrt(eps_t) sqrt(eps_z): the limit of the spectral kernel, and the pair."""
    static_check("AD_147a_static", greens.static_part_phi, kernels.k_phi_spectral)


# ------------------------------------------------------------------- the point kernels


def pair_check(test, name, full, regular):
    """A kernel and its regular part on the two stacks of a pair: levels inside layers, on
    interfaces, on one side and across one and two interfaces, in both orders; 1e-11."""
    pair = PAIRS[name]
    levels = {"open": (-0.4 * MM, 0.0, 0.2 * MM, 0.9 * MM)}.get(
        name, (0.1 * MM, 0.3 * MM, 0.6 * MM, 1.2 * MM, 1.7 * MM))
    largest = 0.0
    for m, z in enumerate(levels):
        for rho in (0.0, 0.1 * MM, 3.0 * MM):
            cases = [(regular, (z,))]
            if rho > 0.0:
                cases.append((full, (z, z)))
            cases += [(full, (z, other)) for other in levels[m + 1:]]
            cases += [(full, (levels[-1], z))] if m == 0 else []
            for function, places in cases:
                expected = function(pair.isotropic, OMEGA, rho, *places).value
                found = function(pair.uniaxial, OMEGA, rho, *map(pair.height, places)).value
                largest = max(largest, abs(found - expected) / abs(expected))
    log(test, pair=name, largest=largest, limit=1.0e-11)
    assert largest <= 1.0e-11


@pytest.mark.parametrize("name", PAIRS)
def test_AA_052_uniaxial_pair(name):
    """G^A_xx of a uniaxial stack = that of its isotropic partner."""
    pair_check("AA_052_uniaxial_pair", name, greens.g_a_xx, greens.regular_g_a_xx)


@pytest.mark.parametrize("name", PAIRS)
def test_AA_056_uniaxial_pair(name):
    """K^Phi of a uniaxial stack = that of its isotropic partner."""
    pair_check("AA_056_uniaxial_pair", name, greens.k_phi, greens.regular_k_phi)


@pytest.mark.parametrize("ratio", [0.3, 3.0])
@pytest.mark.parametrize("uniaxial", ["eps", "mu"])
def test_AA_056_uniaxial_decay(uniaxial, ratio):
    """Layers with eps_t/eps_z = 0.3 and 3 and mu = 1, or mu_t/mu_z = 0.3 and 3 and eps the same
    along and across, so that the modes decay differently: zeta is
    the sum over the layers of thickness times the smaller of the two decays (by hand here), over
    no, one and two interfaces. Oracle: the driver with half of that zeta, which is safe in any
    case; 1e-9."""
    root = math.sqrt(ratio)
    one = tl.Layer(4.0 * root, 4.0 / root, 1.0, 1.0)
    two = tl.Layer(3.0 / root, 3.0 * root, 1.0, 1.0)  # the other way round
    if uniaxial == "mu":
        one = tl.Layer(4.0, 4.0, 1.5 * root, 1.5 / root)
        two = tl.Layer(3.0, 3.0, 1.2 / root, 1.2 * root)
    stack = tl.Stack([one, two, one, AIR], [0.4 * MM, 1.0 * MM, 1.5 * MM], "pec", z_bottom=0.0)
    slow_one, slow_two = min(root, 1.0), min(1.0 / root, 1.0)
    cases = ((0.1 * MM, 0.35 * MM, 0.25 * MM * slow_one),
             (0.45 * MM, 0.9 * MM, 0.45 * MM * slow_two),
             (0.2 * MM, 0.9 * MM, 0.2 * MM * slow_one + 0.5 * MM * slow_two),
             (0.2 * MM, 1.7 * MM, (0.2 + 0.5) * MM * slow_one + 0.6 * MM * slow_two + 0.2 * MM))
    largest = 0.0
    for z, other, expected in cases:
        zeta = greens._distance(stack, z, other)
        assert zeta == pytest.approx(expected, rel=1.0e-14)
        for function, spectral in ((greens.k_phi, kernels.k_phi_spectral),
                                   (greens.g_a_xx, kernels.g_a_vv_spectral)):
            for rho in (0.0, 0.05 * MM, 2.0 * MM):
                oracle = sommerfeld.s0(lambda krho: spectral(stack, OMEGA, krho, z, other), stack,
                                       OMEGA, rho, zeta / 2.0, retry=True).value
                for places in ((z, other), (other, z)):
                    found = function(stack, OMEGA, rho, *places).value
                    largest = max(largest, abs(found - oracle) / abs(oracle))
    log("AA_056_uniaxial_decay", uniaxial=uniaxial, ratio=ratio, largest=largest, limit=1.0e-9)
    assert largest <= 1.0e-9


def test_AA_052_uniaxial_refused():
    """A layer in which nothing decays (Re sqrt(eps_t/eps_z) or Re sqrt(mu_t/mu_z) not > 0) is
    refused by name; an isotropic layer of the same negative eps is not refused for it; an open
    lossy half-space with a complex ratio is refused by the path, a covered one accepted. The start
    pieces refuse a scale that is not > 0 (review of WP-08t: their loop would never end)."""
    for scale in (0.0, -1.0e-3, math.nan):
        with pytest.raises(ValueError, match="scale of the start pieces must be > 0"):
            tables._start_pieces(MM, scale, math.inf, 1.0)
    for n, layer in ((1, tl.Layer(-4.0, 2.0, 1.0, 1.0)), (2, tl.Layer(4.0, 4.0, 1.0, -1.5)),
                     (2, tl.Layer(4.0, -4.0, 1.0, 1.0))):
        layers = [material(3.0), material(3.0), AIR]
        layers[n - 1] = layer
        stack = tl.Stack(layers, [0.3 * MM, 0.8 * MM], "pec", z_bottom=0.0)
        for function, arguments in (
                (greens.g_a_xx, (OMEGA, MM, 0.1 * MM, 0.2 * MM)),
                (greens.k_phi, (OMEGA, MM, 0.1 * MM, 0.2 * MM)),
                (greens.regular_g_a_xx, (OMEGA, MM, 0.1 * MM)),
                (greens.regular_k_phi, (OMEGA, MM, 0.1 * MM)),
                (greens.static_part_a, (MM, 0.1 * MM)), (greens.static_part_phi, (MM, 0.1 * MM))):
            with pytest.raises(ValueError, match=f"^layer {n} .*nothing decays"):
                function(stack, *arguments)
        with pytest.raises(ValueError, match=f"^layer {n} .*nothing decays"):
            tables.kernel_table("k_phi", stack, OMEGA, 0.8 * MM, 0.8 * MM, MM)
        for kind, field, source in (
                ("k_phi", (0.0, 0.3 * MM), (0.0, 0.3 * MM)), ("k_phi", 0.8 * MM, (0.0, 0.3 * MM)),
                ("g_a_zz", (0.0, 0.3 * MM), (0.3 * MM, 0.8 * MM)),
                ("c_phi", (0.3 * MM, 0.8 * MM), (0.0, 0.3 * MM))):
            with pytest.raises(ValueError, match=f"^layer {n} .*nothing decays"):
                segment_table(kind, stack, OMEGA, field, source, MM)
    greens._check_stack(tl.Stack([material(-2.0), AIR], [0.0]))
    lossy = tl.Layer(4.0 - 0.4j, 3.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="branch precondition"):
        greens.k_phi(tl.Stack([lossy, AIR], [0.0]), OMEGA, MM, 0.0, 0.1 * MM)
    greens.k_phi(tl.Stack([lossy, AIR], [MM], "pec", z_bottom=0.0), OMEGA, MM, MM, 1.1 * MM)


# ------------------------------------------------------------------- distances and index


def test_AD_126_isotropic_distance():
    """Isotropic layers: `_distance` is |z - z'| bit for bit and the static value the material
    itself, so that no number of such a board moves; in a uniaxial stack the two orders agree."""
    rng = np.random.default_rng(8)
    levels = [*(rng.uniform(0.0, 3.0, 40) * MM).tolist(), *BOARD.heights[:-1]]
    for z in levels:
        for other in levels:
            assert greens._distance(BOARD, z, other) == abs(z - other)
            assert greens._distance(MIXED, z, other) == greens._distance(MIXED, other, z)
    for layer in BOARD.layers:
        assert greens._stretch(layer) == 1.0
        assert greens._static_medium(layer.eps_t, layer.eps_z) == layer.eps_t
        assert greens._static_medium(layer.mu_t, layer.mu_z) == layer.mu_t
    index = max(cmath.sqrt(layer.eps_t * layer.mu_t).real for layer in BOARD.layers)
    assert greens._index(BOARD) == greens._index(BOARD.layers) == index


def test_AK_005e_index():
    """The index of the wavelength rules is the largest of Re sqrt(eps_t mu_t), Re sqrt(eps_z mu_t),
    Re sqrt(eps_t mu_z), by hand for each of them and for a layer whose eps_z mu_z is larger and
    does not count: n_g and with it the length of a feed line,
    lambda_s of a table over all layers, lambda_g of a level over the layers that touch it."""
    k_0 = OMEGA * math.sqrt(tl.MU_0 * tl.EPS_0)
    feed = deembed.FeedLine(ports.FilamentPort(0.0, 0.0, 0.5 * MM, 0.0), "+x", 0.5 * MM, 1,
                            0.1 * MM)
    for layer, index in ((tl.Layer(9.0, 4.0, 1.0, 1.0), 3.0), (tl.Layer(4.0, 9.0, 1.0, 1.0), 3.0),
                         (tl.Layer(4.0, 2.0, 1.0, 2.25), 3.0), (tl.Layer(4.0, 9.0, 4.0, 1.0), 6.0),
                         (tl.Layer(4.0, 1.0, 4.0, 9.0), 6.0),
                         (tl.Layer(4.0, 9.0, 1.0, 2.0), 3.0)):
        stack = tl.Stack([layer, material(2.0), material(16.0), AIR], [0.5 * MM, MM, 1.5 * MM],
                         "pec", z_bottom=0.0)
        whole = max(index, 4.0)
        assert greens._index(stack) == deembed._n_g(stack) == whole
        assert greens._index([layer]) == index
        assert tables._wavelength(stack, OMEGA) == 2.0 * math.pi / (k_0 * whole)
        for z in (0.2 * MM, 0.5 * MM):
            assert mom._guided_wavelength(stack, OMEGA, z) == 2.0 * math.pi / (k_0 * index)
        f_max = 18.0 * GHZ
        thin = tl.Stack([layer, AIR], [0.5 * MM], "pec", z_bottom=0.0)
        exact = deembed.C_0 / (f_max * index) / (5 * 0.1 * MM)
        assert abs(exact - round(exact)) > 0.01
        assert deembed.feed_length(feed, thin, f_max, k_l=1.0) == max(math.floor(exact), 5)


# ------------------------------------------------------------------- the tables


@pytest.mark.parametrize("engine", ["python", "native"])
def test_AD_145a_uniaxial(monkeypatch, engine):
    """Tables of K^Phi, G^A_xx and of a port on one level and between two, on a pair of stacks:
    values 1e-9, scale 1e-12; the scale set by an interface and, for two levels in one layer, by
    their distance. The C++ gets the zeta of Python (`==`) and gives up at no distance."""
    pair = PAIRS["three layers"]
    given = []
    real = _native.driver_values

    def driver_values(stack, omega, kernel, rho, **options):
        given.append((kernel, options["zeta"]))
        return real(stack, omega, kernel, rho, **options)

    monkeypatch.setattr(_native, "driver_values", driver_values)
    low, high, one_layer = 0.3 * MM, 1.0 * MM, (0.5 * MM, 0.58 * MM)
    rho = np.geomspace(0.01, 4.0, 40) * MM
    options = {"engine": engine, "tau_tab": 1.0e-4}
    largest = 0.0

    def both(make, places):
        """The table on each stack, checked against each other; zeta of the C++ against `zeta`."""
        nonlocal largest
        found = {}
        for stack, height in ((pair.isotropic, lambda z: z), (pair.uniaxial, pair.height)):
            given.clear()
            one, two = map(height, places[-2:])
            found[stack] = table = make(stack, *map(height, places))
            assert (table.engine, table.engine_reason) == (engine, "")
            zeta = 0.0 if one == two else greens._distance(stack, one, two)
            assert {value for _, value in given} == ({zeta} if engine == "native" else set())
        exact, table = found[pair.isotropic], found[pair.uniaxial]
        assert table.scale == pytest.approx(exact.scale, rel=1.0e-12)
        expected = exact.value_array(rho)
        largest = max(largest, float(np.max(np.abs(table.value_array(rho) - expected)
                                            / np.abs(expected))))
        return found

    for places in ((low, low), (high, high), (low, high), (high, low), one_layer):
        for kind in ("g_a_xx", "k_phi"):
            found = both(lambda stack, *zs: tables.kernel_table(kind, stack, OMEGA, *zs, 4.0 * MM,
                                                                **options), places)
            if places == one_layer:
                assert found[pair.isotropic].scale == abs(places[0] - places[1])
        if places == (low, low):
            both(lambda stack, z_g, _, z: ports.voltage_kernel_table(
                stack, OMEGA, z_g, z, z, 4.0 * MM, k_table=found[stack], engine=engine),
                 (0.0, low, low))
    # ports from the plane to a level, seen from above, and one between two levels, seen from below
    for places in ((0.0, low, high), (0.0, *one_layer)):
        both(lambda stack, z_g, z_p, z: ports.voltage_kernel_table(
            stack, OMEGA, z_g, z_p, z, 4.0 * MM, **options), places)
    both(lambda stack, z_p, z_g, z: ports.voltage_kernel_table(
        stack, OMEGA, z_g, z_p, z, 4.0 * MM, **options), (high, 0.762 * MM, low))
    log("AD_145a_uniaxial", engine=engine, largest=largest, limit=1.0e-9)
    assert largest <= 1.0e-9


GAPS = {"0.04-25-0.25": (5.0, 0.2, 2.0), "25-0.04-4": (0.2, 5.0, 0.5)}
"""The factors a of the three layers, by eps_t/eps_z = 1/a^2."""


@pytest.mark.parametrize("frequency", [1.0e6, 1.0e10], ids=["1MHz", "10GHz"])
@pytest.mark.parametrize("name", GAPS)
def test_AD_145d_uniaxial_pair(name, frequency):
    """K^Phi and G^A_zz of vertical segments across a gap, the field below and above the source: the
    mean K^Phi, l l' G^A_zz and l' C^Phi (l of the field, l' of the source) are those of the
    isotropic partner, 1e-9; the scale 1e-12. The distances end below the shortest wavelength of
    both stacks, which is not the same in the two: the pieces of the tables are."""
    pair = Pair(BOARD, (*GAPS[name], 1.0))
    omega = 2.0 * math.pi * frequency
    below, above, level = (0.05 * MM, 0.2 * MM), (0.85 * MM, 1.1 * MM), 1.2 * MM
    rho = np.array([0.0, 0.03, 0.4, 1.0]) * MM
    largest = 0.0
    for kind, field, source, w, v in (
            ("k_phi", below, above, 0, 0), ("k_phi", above, below, 0, 0),
            ("k_phi", level, below, 0, 0), ("k_phi", below, level, 0, 0),
            ("g_a_zz", below, above, 0, 1), ("g_a_zz", above, below, 1, 0),
            *([("c_phi", above, below, 0, 1)] if frequency > GHZ else [])):  # slow at 1 MHz
        found = []
        for stack, height in ((pair.isotropic, lambda z: z), (pair.uniaxial, pair.height)):
            places = [tuple(map(height, one)) if isinstance(one, tuple) else height(one)
                      for one in (field, source)]
            table = segment_table(kind, stack, omega, *places, MM, field_weight=w,
                                  source_weight=v, tau_tab=1.0e-4)
            lengths = [one[1] - one[0] if isinstance(one, tuple) else 1.0 for one in places]
            factor = {"k_phi": 1.0, "g_a_zz": lengths[0] * lengths[1], "c_phi": lengths[1]}[kind]
            found.append((table.scale, factor * table.value(rho)))
        (scale, exact), (stretched, values) = found
        assert stretched == pytest.approx(scale, rel=1.0e-12)
        largest = max(largest, float(np.max(np.abs(values - exact) / np.abs(exact))))
    log("AD_145d_uniaxial_pair", gaps=name, frequency=frequency, largest=largest, limit=1.0e-9)
    assert largest <= 1.0e-9


# ------------------------------------------------------------------- the matrix


GROUND = tl.Ground(sigma=5.8e7, t=18.0e-6)


def two_levels(low, high):
    """A strip of 4 x 2 cells of 0.5 mm on each of two levels, the upper one 0.25 mm further."""
    return mom.Mesh([(0.5 * i * MM + shift, 0.5 * j * MM, 0.5 * (i + 1) * MM + shift,
                      0.5 * (j + 1) * MM, z) for z, shift in ((low, 0.0), (high, 0.25 * MM))
                     for j in range(2) for i in range(4)])


@pytest.mark.parametrize("engine", ["python", "native"])
def test_AD_126_uniaxial_pair(engine):
    """C of strips on two levels over a ground plane with loss: that of the isotropic partner, 1e-8
    of the largest entry; `max_cell_d` 1e-12 (the distance to the next interface, stretched)."""
    board = tl.Stack([material(4.34 - 0.09j), material(10.2 - 0.02j), AIR], [0.3 * MM, 0.762 * MM],
                     "metal", z_bottom=0.0, ground=GROUND)
    pair = Pair(board, (0.5, 2.2, 1.0))
    found = []
    for stack, height in ((pair.isotropic, lambda z: z), (pair.uniaxial, pair.height)):
        mesh = two_levels(height(0.3 * MM), height(0.762 * MM))
        made = mom.mesh_kernels(mesh, stack, OMEGA, engine=engine)
        result = mom.z_matrix(mesh, made, stack, OMEGA, engine=engine)
        assert result.engine == engine
        found.append(result)
    exact, result = found
    error = float(np.max(np.abs(result.matrix - exact.matrix)) / np.max(np.abs(exact.matrix)))
    log("AD_126_uniaxial_pair", engine=engine, error=error, limit=1.0e-8)
    assert error <= 1.0e-8
    assert exact.max_cell_d > 0.0
    assert result.max_cell_d == pytest.approx(exact.max_cell_d, rel=1.0e-12)


def test_AD_126_uniaxial_static():
    """A strip on one layer with eps_t != eps_z and mu = 1 at 1 MHz, where the charge is all of C:
    the matrix of the isotropic board sqrt(eps_t) sqrt(eps_z) of the thickness
    h sqrt(eps_t/eps_z); 1e-5."""
    eps_t, eps_z, h = 5.0, 3.2, 0.8 * MM
    thickness = h * math.sqrt(eps_t / eps_z)
    omega = 2.0 * math.pi * 1.0e6
    matrices = []
    for layer, height in ((tl.Layer(eps_t, eps_z, 1.0, 1.0), h),
                          (material(math.sqrt(eps_t) * math.sqrt(eps_z)), thickness)):
        stack = tl.Stack([layer, AIR], [height], "pec", z_bottom=0.0)
        mesh = mom.Mesh([(0.5 * i * MM, 0.5 * j * MM, 0.5 * (i + 1) * MM, 0.5 * (j + 1) * MM,
                          height) for j in range(2) for i in range(4)])
        made = mom.mesh_kernels(mesh, stack, omega)
        matrices.append(mom.z_matrix(mesh, made, stack, omega).matrix)
    error = float(np.max(np.abs(matrices[0] - matrices[1])) / np.max(np.abs(matrices[1])))
    log("AD_126_uniaxial_static", error=error, limit=1.0e-5)
    assert error <= 1.0e-5


def test_AD_126b_uniaxial_pair():
    """C of a strip of three cells with a wall from the ground plane to it, through one layer: that
    of the isotropic partner, 1e-8 of the largest entry."""
    pair = Pair(tl.Stack([material(4.34 - 0.09j), AIR], [0.5 * MM], "pec", z_bottom=0.0),
                (1.6, 1.0))
    matrices = []
    for stack, z in ((pair.isotropic, 0.5 * MM), (pair.uniaxial, pair.height(0.5 * MM))):
        cells = [(0.5 * i * MM, 0.0, 0.5 * (i + 1) * MM, 0.5 * MM, z) for i in range(3)]
        via_mesh = ViaMesh(mom.Mesh(cells), stack, [(0.0, 0.0, 0.0, 0.5 * MM, 0.0, z)])
        made = via_kernels(via_mesh, OMEGA, tau_tab=1.0e-4)
        matrices.append(via_matrix(via_mesh, made, OMEGA).matrix)
    error = float(np.max(np.abs(matrices[0] - matrices[1])) / np.max(np.abs(matrices[0])))
    log("AD_126b_uniaxial_pair", unknowns=len(matrices[0]), error=error, limit=1.0e-8)
    assert len(matrices[0]) > 2 and error <= 1.0e-8


# ------------------------------------------------------------------- mesh to S


def test_AK_005e_uniaxial_pair():
    """Two coupled lines from the outline to S at the drawn ends over a band: calibration, sweep and
    de-embedding on the two stacks of a pair, the length of the feed lines given; 1e-8."""
    pair = Pair(tl.Stack([material(4.34 - 0.02j), material(3.0 - 0.01j), AIR],
                         [0.2 * MM, 0.5 * MM], "pec", z_bottom=0.0), (1.4, 0.7, 1.0))
    freqs = tuple(np.linspace(2.0, 6.0, 9) * GHZ)
    found = []
    for stack, z in ((pair.isotropic, 0.5 * MM), (pair.uniaxial, pair.height(0.5 * MM))):
        lines = [(np.array([(0.0, y), (6.0, y), (6.0, y + 1.0), (0.0, y + 1.0)]) * MM, z)
                 for y in (0.0, 1.5)]
        ends = [circuit.LineEnd(x * MM, y * MM, z, 0.0, length=2.0 * MM)
                for y in (0.5, 2.0) for x in (0.0, 6.0)]
        made = circuit.mesh_circuit([([tuple(p) for p in corners.tolist()], level)
                                     for corners, level in lines], ends, stack, freqs[-1],
                                    1.0 * MM, 1, k_l=1.0)
        kinds = {deembed.feed_kind(feed, stack, freqs[-1], k_l=1.0): feed for feed in made.feeds}
        calibrations = [deembed.calibrate_band(feed, stack, freqs, k_l=1.0)
                        for feed in kinds.values()]
        swept = sweep.frequency_sweep(made.mesh, made.ports, stack, freqs)
        found.append(deembed.deembed(swept.z, freqs, made.mesh, made.ports, made.feeds,
                                     calibrations, stack, k_l=1.0).s_d)
    error = float(np.max(np.abs(found[1] - found[0])))
    log("AK_005e_uniaxial_pair", error=error, limit=1.0e-8, largest_s=np.max(np.abs(found[0])))
    assert error <= 1.0e-8
