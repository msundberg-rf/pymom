"""Rung 6, WP-06b, WP-08g: kernel tables in the lateral distance, piecewise Chebyshev (AD-145a),
and the repeated integrals of rho K from their series (AD-145c).

Oracles and tolerances: WP-08g Sec. 6.1, 6.2 and the
register entry AD-145a. "Pointwise bound" at a point: max(tau_tab |K|, c_N N) + 2 E_S with the
N, E_S of the direct driver value at that point (D52; no factor 1.03 for these tables, D132).
k0 = omega sqrt(mu0 eps0) with `tl.MU_0`, `tl.EPS_0` in every closed-form oracle.

Independence (WP-08g Sec. 6.1): the direct values come from the same kernel functions and driver
as the samples; they test interpolation, estimate and chop. The independent check is the
homogeneous closed form (`_interpolation` on T1, T2 and T6). The node, coefficient, acceptance,
chop and report tests replay the rules of mom-assembly.md Sec. 5.5 steps 4-8 from the driver
results recorded during the build (every table of CASES is built through recording wrappers of
the four kernel functions of `greens`); the synthetic cases go through the private builder
`tables._chebyshev` with a fake direct function.

Cases (Sec. 6.2): T1-T6 (1 GHz, tau_tab 1e-4, rho_max 10 mm), SP (the K^Phi table of
`test_ports.cheap_k`: 2.5 GHz, the 0.8 mm level, rho_max 2.2 mm, tau_tab 1e-4) and THIN (10 um on
`pec`, 60 mm, 1 GHz, tau_tab 1e-6: floor pieces; it builds in about 1.3 s, so it runs in
`make check`). With PYMOM_SLOW_TAIL_REFS=1 only (`make slow-refs`): the benchmark stack at
rho_max 79.2 mm, tau_tab 1e-6, 2.5 GHz (both kinds) and L3 in both orders. Every check prints
"R6LOG {json}" lines (run with -s).

WP-08h: the port table is built by the same private helpers (D134); its tests are in
tests/rung6/test_ports.py, which reuses the replay helpers of this module. `_floor_rule` (WP-08h
Sec. 6.2 m) pins the floor-node rule of step 8 on a synthetic kernel.

WP-08i: `_lookup_one_pass` (Sec. 6.2) checks the array look-up with one Clenshaw pass per call.

WP-08n: `_value_parts` checks the look-up of the matrix fill, two real arrays with the piece given
or looked up, and `_piece_of`; not independent (the same pieces and recurrence as `value`).

WP-08j-1: `test_AD_145c_repeated` checks `repeated_integrals` against its definition by
quadrature on the table's own look-up (an identity; mom-assembly.md Sec. 5.5 step 9),
`test_AD_145c_closed` against closed forms on hand-made tables (independent).
"""

import cmath
import collections
import dataclasses
import functools
import json
import math
import os
import random
import time
import types

import mpmath
import numpy as np
import pytest

from pymom import greens, mom, ports, sommerfeld, tables, tl

ORACLE_DPS = 30
"""Working precision of the closed-form oracles, digits (as tests/rung6/test_regular.py)."""
SEED = 6145
"""Seed of the random points (WP-06b Sec. 6: seed fixed; a writer's choice)."""
REL_ROUND = 1.0e-13
"""Coefficients against the test's own DCT-I and the interpolant at its nodes, relative to the
largest |h_j| of the piece; Clenshaw against the plain sum, relative to sum |c_k|; stored
estimate and tolerance against the replayed ones, relative (AD-145a oracle; WP-08g Sec. 6.2 d,
e: rounding only, no bit identity, D53)."""
ARRAY_REL = 1.0e-13
"""Tolerance of the array look-ups against the scalar ones: 1e-13 of the largest |h_j| over the
table's samples, `regular` of one level compared as rho |difference| (D95 as amended with
WP-08g).

Decision: D95
"""
REL_REPEATED = 1.0e-12
"""Tolerance of the repeated integrals Hat H_n of a table against their definition, relative to
the largest |h| of the table, h = rho K (AD-145c).

Decision: D137 (iii)
"""
POINTS = 30
"""Uniform random points per case of `_interpolation` (plus 3 per piece; writer's choice)."""

MM = 1.0e-3
UM = 1.0e-6
OMEGA1 = 2.0 * math.pi * 1.0e9
OMEGA25 = 2.0 * math.pi * 2.5e9
OMEGA10 = 2.0 * math.pi * 10.0e9

SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"
slow = pytest.mark.skipif(not SLOW_REFS, reason="tables at tau_tab = 1e-6 on the benchmark "
                          "stack and L3: run only with PYMOM_SLOW_TAIL_REFS=1 (Q166, Q173; "
                          "make slow-refs)")


def k0_of(omega):
    return omega * math.sqrt(tl.MU_0 * tl.EPS_0)


def log(test, case, **extra):
    rec = {"test": test, "case": case}
    rec.update(extra)
    print("R6LOG " + json.dumps(rec, default=str))


def ratio(num, den):
    if den == 0:
        return 0.0 if num == 0 else math.inf
    return num / den


# =========================================================================== stacks


def layer(eps, mu=1.0):
    return tl.Layer(eps, eps, mu, mu)


@functools.lru_cache(maxsize=None)
def make_stack(spec):
    """A `tl.Stack` from a hashable spec (layers ((eps, mu), ...), interfaces, bottom,
    z_bottom, top, z_top), as tests/rung6/test_regular.py."""
    layers, interfaces, bottom, z_bottom, top, z_top = spec
    return tl.Stack([layer(e, m) for e, m in layers], interfaces, bottom, top,
                    z_bottom=z_bottom, z_top=z_top)


H_EPS = 4.34
H = (((H_EPS, 1.0),), (), "halfspace", None, "halfspace", None)
"""Homogeneous eps_r = 4.34 (WP-06b Sec. 6)."""
EPS_SP = 4.34 * (1 - 0.02j)
SP = (((EPS_SP, 1.0), (1.0, 1.0)), (0.0,), "pec", -0.8 * MM, "halfspace", None)
"""0.8 mm of 4.34 (1 - 0.02j) on `pec` under air, interface at 0 (WP-06a Sec. 6)."""
Z_SPC = 0.8 * MM
SPC = (((EPS_SP, 1.0), (1.0, 1.0)), (Z_SPC,), "pec", 0.0, "halfspace", None)
"""SP with the `pec` plane at 0 and the level at 0.8 mm (`test_mom.SP`; `test_ports.cheap_k`)."""
L3 = (((10.0, 1.0), (3.66 * (1 - 0.02j), 1.0), (1.0, 1.0)), (-0.508 * MM, 0.0), "halfspace",
      None, "halfspace", None)
"""Three layers of WP-06a Sec. 6."""
THIN = (((EPS_SP, 1.0), (1.0, 1.0)), (0.0,), "pec", -10.0 * UM, "halfspace", None)
"""10 um of 4.34 (1 - 0.02j) on `pec` under air (the floor case, WP-08g Sec. 6.2)."""
E100 = (((100.0, 1.0), (1.0, 1.0)), (0.8 * MM,), "pec", 0.0, "halfspace", None)
"""A slab of eps_r = 100, 0.8 mm, on `pec`; the level on its top (Sec. 6.2 b: m > 1)."""
DL = (((100.0, 1.0), (4.34, 1.0), (1.0, 1.0)), (0.4 * MM, 0.8 * MM), "pec", 0.0, "halfspace",
      None)
"""0.4 mm of eps_r = 100 on `pec` under 0.4 mm of 4.34, air above; the level at 0.8 mm: the
densest layer touches no level (Sec. 6.2 b)."""

DIRECT = {(True, "g_a_xx"): "regular_g_a_xx", (True, "k_phi"): "regular_k_phi",
          (False, "g_a_xx"): "g_a_xx", (False, "k_phi"): "k_phi"}
KERNEL_NAMES = ("regular_g_a_xx", "regular_k_phi", "g_a_xx", "k_phi")


def direct(table, spec, omega, rho):
    """The direct driver value at rho through the same `greens` function as the samples: F
    (z_m = z_n) or the full kernel (z_m != z_n)."""
    fn = getattr(greens, DIRECT[(table.same_level, table.kind)])
    if table.same_level:
        return fn(make_stack(spec), omega, rho, table.z_m)
    return fn(make_stack(spec), omega, rho, table.z_m, table.z_n)


def full_of(table, res, rho):
    """K = K_s + F of a direct value (K_s = C_s/(2 pi rho); 0 for z_m != z_n)."""
    if table.same_level:
        return table.c_s / (2.0 * math.pi * rho) + res.value
    return res.value


def bound(table, k_abs, res):
    """The pointwise bound max(tau_tab |K|, c_N N) + 2 E_S, N and E_S of `res` (D52)."""
    return max(table.tau_tab * k_abs, table.c_n * res.scale) + 2.0 * res.error


# ==================================================== the rules, recomputed by the test


def level_distance(stack, z):
    """d of a level (D97): the distance to the nearest interface or `pec` plane other than one
    at z; inf if none."""
    finite = [abs(h - z) for h in stack.heights if math.isfinite(h) and h != z]
    return min(finite) if finite else math.inf


def scale_of(stack, z_m, z_n):
    """s = min(d(z_m), d(z_n)), and |z_m - z_n| for two levels (Sec. 4.1 step 1)."""
    s = min(level_distance(stack, z_m), level_distance(stack, z_n))
    return min(s, abs(z_m - z_n)) if z_m != z_n else s


def wavelength_of(stack, omega):
    """lambda_s = 2 pi/(k_0 max over all layers Re sqrt(eps_t mu_t)) (D131 (ii))."""
    index = max(cmath.sqrt(ly.eps_t * ly.mu_t).real for ly in stack.layers)
    return 2.0 * math.pi / (k0_of(omega) * index) if index > 0.0 else math.inf


def start_pieces(rho_max, s, lam, c_lambda):
    """Sec. 4.1 step 2: ends 0, s, 2s, ... < rho_max, rho_max; each span cut into
    max(1, ceil(len/(c_lambda lambda_s))) equal parts. Returns (spans, pieces)."""
    if s >= rho_max:
        ends = [0.0, rho_max]
    else:
        ends = [0.0] + [s * 2.0 ** k for k in range(64) if s * 2.0 ** k < rho_max] + [rho_max]
    spans = list(zip(ends[:-1], ends[1:]))
    pieces = []
    for a, b in spans:
        m = max(1, math.ceil((b - a) / (c_lambda * lam)))
        cuts = [a] + [a + (b - a) * i / m for i in range(1, m)] + [b]
        pieces += list(zip(cuts[:-1], cuts[1:]))
    return spans, pieces


def lobatto(a, b, n):
    """Sec. 4.1 step 3: rho_j = a + (b - a) (cos(pi j/n) + 1)/2, rho_0 = b, rho_n = a."""
    return [b if j == 0 else a if j == n else
            a + (b - a) * (math.cos(math.pi * j / n) + 1.0) / 2.0 for j in range(n + 1)]


def dct_steps(h):
    """Sec. 4.1 step 6 in its order (j = 0 ... n sequential, (j k) mod 2n): the coefficients
    the replays use."""
    n = len(h) - 1
    out = []
    for k in range(n + 1):
        total = 0j
        for j in range(n + 1):
            w = 0.5 if j == 0 or j == n else 1.0
            total += w * h[j] * math.cos(math.pi * ((j * k) % (2 * n)) / n)
        c_k = (2.0 / n) * total
        out.append(c_k / 2.0 if k in (0, n) else c_k)
    return out


def dct_numpy(h):
    """The test's own DCT-I (a NumPy product with the angles reduced mod 2n): the coefficients
    of the interpolant through the Lobatto points, c_0 and c_n halved."""
    h = np.asarray(h, dtype=complex)
    n = len(h) - 1
    j = np.arange(n + 1)
    w = np.ones(n + 1)
    w[0] = w[-1] = 0.5
    cos = np.cos(np.pi * (np.outer(j, j) % (2 * n)) / n)
    c = (2.0 / n) * (cos @ (w * h))
    c[0] /= 2.0
    c[-1] /= 2.0
    return c


def chebyshev_sum(coefficients, x):
    """sum_k c_k cos(k arccos x), the plain sum."""
    theta = math.acos(max(-1.0, min(1.0, x)))
    return sum(c * math.cos(k * theta) for k, c in enumerate(coefficients))


def tail_sum(coefficients, m):
    """sum_{i=m..n} |c_i|, summed from i = n down (Sec. 4.1 step 8)."""
    total = 0.0
    for i in range(len(coefficients) - 1, m - 1, -1):
        total += abs(coefficients[i])
    return total


def kept_count(coefficients, est, budget):
    """Sec. 4.1 step 8: m from n + 1 down while m > 1 and est + tail(m - 1) <= budget."""
    m = len(coefficients)
    while m > 1 and est + tail_sum(coefficients, m - 1) <= budget:
        m -= 1
    return m


Sample = collections.namedtuple("Sample", "h t t_prime ratio error")


def sample_of(table, res, rho):
    """Sec. 4.1 step 5 for a recorded driver result at rho: h, t, t', the floor ratio (None if
    not a floor sample) and E."""
    c = table.c_s / (2.0 * math.pi)
    if table.same_level and rho == 0.0:
        return Sample(c, table.tau_tab * abs(c), table.tau_tab * abs(c), None, res.error)
    if table.same_level:
        k_abs = abs(table.c_s / (2.0 * math.pi * rho) + res.value)
        h = c + rho * res.value
    else:
        k_abs = abs(res.value)
        h = res.value
    relative = table.tau_tab * k_abs
    floor = table.c_n * res.scale
    t = max(relative, floor) + 2.0 * res.error
    t_prime = relative + 2.0 * res.error
    if table.same_level:
        t, t_prime = rho * t, rho * t_prime
    floor_ratio = (floor / k_abs if k_abs > 0.0 else math.inf) if floor > relative else None
    return Sample(h, t, t_prime, floor_ratio, res.error)


def halved(pieces):
    """The halved pieces rebuilt by the test from the accepted ones in their order: two
    neighbours of equal depth d > 0 are the halves of one piece of depth d - 1. Returns
    (parents, starts): parents a dict (a, b) of every accepted or halved piece of depth > 0 ->
    its parent (a, b), and the start pieces (depth 0) in order."""
    parents = {}
    open_pieces = []
    for p in pieces:
        open_pieces.append((p[0], p[1], p[4]))
        while (len(open_pieces) >= 2 and open_pieces[-1][2] > 0
               and open_pieces[-1][2] == open_pieces[-2][2]):
            ra, rb, d = open_pieces.pop()
            la, lb, _ = open_pieces.pop()
            assert lb == ra == la + (rb - la) * 0.5, "not halved at the midpoint"
            parents[(la, lb)] = parents[(ra, rb)] = (la, rb)
            open_pieces.append((la, rb, d - 1))
    assert all(d == 0 for _, _, d in open_pieces)
    return parents, [(a, b) for a, b, _ in open_pieces]


def ancestors(parents, a, b):
    """The (a, b) of every ancestor of the piece (a, b), the parent first."""
    out = []
    while (a, b) in parents:
        a, b = parents[(a, b)]
        out.append((a, b))
    return out


# ============================================================ the cases (Sec. 6.2)

CASES = {
    "T1": ("g_a_xx", H, OMEGA1, 0.0, 0.0, 10.0 * MM, {"tau_tab": 1.0e-4}),
    "T2": ("k_phi", H, OMEGA1, 0.0, 0.0, 10.0 * MM, {"tau_tab": 1.0e-4}),
    "T3": ("k_phi", SP, OMEGA1, 0.0, 0.0, 10.0 * MM, {"tau_tab": 1.0e-4}),
    "T4": ("g_a_xx", SP, OMEGA1, 0.0, -0.4 * MM, 10.0 * MM, {"tau_tab": 1.0e-4}),
    "T5": ("g_a_xx", SP, OMEGA1, -0.4 * MM, 0.0, 10.0 * MM, {"tau_tab": 1.0e-4}),
    "T6": ("k_phi", H, OMEGA1, 0.0, -0.3 * MM, 10.0 * MM, {"tau_tab": 1.0e-4}),
    "SP": ("k_phi", SPC, OMEGA25, Z_SPC, Z_SPC, 2.2 * MM, {"tau_tab": 1.0e-4}),
    "SP-halved": ("k_phi", SPC, OMEGA25, Z_SPC, Z_SPC, 2.2 * MM,
                  {"tau_tab": 1.0e-4, "n_start": 2, "n_max": 4, "max_split": 8}),
    "THIN": ("k_phi", THIN, OMEGA1, 0.0, 0.0, 60.0 * MM, {"tau_tab": 1.0e-6}),
    "SP79-g": ("g_a_xx", SP, OMEGA25, 0.0, 0.0, 79.2 * MM, {"tau_tab": 1.0e-6}),
    "SP79-k": ("k_phi", SP, OMEGA25, 0.0, 0.0, 79.2 * MM, {"tau_tab": 1.0e-6}),
}
FAST = ("T1", "T2", "T3", "T4", "T5", "T6", "SP")
"""The cases of Sec. 6.2 a without THIN (`_interpolation` runs REPLAYED in `make check`)."""
SLOW_CASES = ("SP79-g", "SP79-k")
"""The benchmark stack at tau_tab = 1e-6 (make slow-refs)."""
REPLAYED = FAST + ("THIN",)
"""The cases whose pieces are replayed (Sec. 6.2 c-g)."""
CLOSED = ("T1", "T2", "T6")
"""The homogeneous cases with a closed form (independent check)."""

Case = collections.namedtuple("Case", "name table calls spec omega")


def report(table):
    return {"pieces": len(table.pieces), "calls": table.driver_calls,
            "degrees": [p[3] for p in table.pieces], "kept": [len(p[2]) for p in table.pieces],
            "split": table.max_split_reached, "floor": table.floor_pieces,
            "max_floor_ratio": table.max_floor_ratio, "depth_limit": table.depth_limit_pieces,
            "accuracy": table.accuracy, "max_node_error": table.max_node_error,
            "scale": table.scale, "wavelength": table.wavelength}


def record(calls, mp):
    """Wrap the four kernel functions of `greens` so that each call appends (rho, result)."""
    for name in KERNEL_NAMES:
        original = getattr(greens, name)

        def wrapper(*args, _original=original, **kwargs):
            res = _original(*args, **kwargs)
            calls.append((args[2], res))
            return res

        mp.setattr(greens, name, functools.wraps(original)(wrapper))


@functools.lru_cache(maxsize=None)
def case(name):
    """The table of CASES[name], built once per worker with engine "python" (WP-10d-1) through
    recording wrappers: a `Case` with the recorded (rho, driver result) calls in call order."""
    kind, spec, omega, z_m, z_n, rho_max, kw = CASES[name]
    calls = []
    t0 = time.process_time()
    w0 = time.perf_counter()
    with pytest.MonkeyPatch.context() as mp:
        record(calls, mp)
        table = tables.kernel_table(kind, make_stack(spec), omega, z_m, z_n, rho_max,
                                    engine="python", **kw)
    log("build", name, cpu=time.process_time() - t0, wall=time.perf_counter() - w0,
        **report(table))
    return Case(name, table, tuple(calls), spec, omega)


def samples_of(c, nodes):
    """The step-5 samples of a case at nodes, from its recorded driver results."""
    by_rho = dict(c.calls)
    return [sample_of(c.table, by_rho[rho], rho) for rho in nodes]


def piece_points(table, rng, per_piece):
    """per_piece random points inside each piece, none a sampled rho."""
    sampled = set(table.rhos)
    pts = []
    for rho_a, rho_b, *_ in table.pieces:
        for _ in range(per_piece):
            rho = rho_a + rng.uniform(0.05, 0.95) * (rho_b - rho_a)
            assert rho not in sampled
            pts.append(rho)
    return pts


def closed_form(kind, eps, omega, rho, dz):
    """G^A_xx: mu_r e^{-jkr}/(4 pi r), K^Phi: e^{-jkr}/(4 pi eps_r r), r = sqrt(rho^2 + dz^2)
    (AB-055 limit), mu_r = 1, k = k0 sqrt(eps_r); mpmath at ORACLE_DPS."""
    with mpmath.workdps(ORACLE_DPS):
        k = mpmath.mpf(k0_of(omega)) * mpmath.sqrt(mpmath.mpmathify(eps))
        if k.imag > 0:
            k = -k
        r = mpmath.sqrt(mpmath.mpf(rho) ** 2 + mpmath.mpf(dz) ** 2)
        base = 1 if kind == "g_a_xx" else 1 / mpmath.mpmathify(eps)
        return complex(base * mpmath.exp(-1j * k * r) / (4 * mpmath.pi * r))


# ========================================================== a: interpolation


@pytest.mark.parametrize("name", list(REPLAYED)
                         + [pytest.param(n, marks=slow) for n in SLOW_CASES])
def test_AD_145a_interpolation(name):
    """Sec. 6.2 a: T1-T6, SP and THIN (the 10 um layer on pec of the AD-145a oracle; review
    finding 2) in `make check`, SP79 in make slow-refs. `regular` and `value` at POINTS random points in (0, rho_max] (seed fixed)
    and 3 per piece inside it (not nodes) against the direct driver value within the pointwise
    bound of Sec. 6.1 (D52, no 1.03). T1, T2, T6 also against the homogeneous closed form
    within tau_tab |K| + the driver's own bound c_N N + 2 E_S (N, E_S of the direct value).
    Logs the largest error / bound (expected <= 0.5, probe1)."""
    c = case(name)
    t = c.table
    rng = random.Random(f"{SEED}-interp-{name}")
    pts = [t.rho_max * (1.0 - rng.random()) for _ in range(POINTS)]
    pts += piece_points(t, rng, 3)
    worst = 0.0
    worst_closed = 0.0
    for rho in pts:
        res = direct(t, c.spec, c.omega, rho)
        k_ref = full_of(t, res, rho)
        tol = bound(t, abs(k_ref), res)
        err_r = abs(t.regular(rho) - res.value)
        err_v = abs(t.value(rho) - k_ref)
        worst = max(worst, ratio(err_r, tol), ratio(err_v, tol))
        assert err_r <= tol, (name, rho, err_r, tol)
        assert err_v <= tol, (name, rho, err_v, tol)
        if name in CLOSED:
            kind = CASES[name][0]
            ref = closed_form(kind, H_EPS, c.omega, rho, t.z_m - t.z_n)
            err_c = abs(t.value(rho) - ref)
            tol_c = t.tau_tab * abs(ref) + t.c_n * res.scale + 2.0 * res.error
            worst_closed = max(worst_closed, ratio(err_c, tol_c))
            assert err_c <= tol_c, (name, rho, err_c, tol_c)
    log("interpolation_summary", name, points=len(pts), worst_err_bound=worst,
        worst_closed=worst_closed if name in CLOSED else None, **report(t))


# ============================================================== b: start pieces


def stored_starts(table):
    """The start pieces of a table, rebuilt from its pieces (`halved`)."""
    return halved(table.pieces)[1]


def check_starts(name, table, stack, omega, rho_max, c_lambda=tables.C_LAMBDA):
    """scale, wavelength and the start pieces of a table against the test's own recomputation
    (`==`); the span ends 0, s 2^k, rho_max exact. Returns (spans, start pieces)."""
    s = scale_of(stack, table.z_m, table.z_n)
    lam = wavelength_of(stack, omega)
    assert table.scale == s, (name, table.scale, s)
    assert table.wavelength == lam, (name, table.wavelength, lam)
    spans, pieces = start_pieces(rho_max, s, lam, c_lambda)
    got = stored_starts(table)
    assert got == pieces, (name, got, pieces)
    ends = {a for a, _ in got} | {b for _, b in got}
    assert got[0][0] == 0.0 and got[-1][1] == rho_max
    if s < rho_max:
        k = 0
        while s * 2.0 ** k < rho_max:
            assert s * 2.0 ** k in ends, (name, k)
            k += 1
    log("pieces", name, scale=s, wavelength=lam, spans=len(spans), starts=len(got),
        pieces=len(table.pieces))
    return spans, got


def fake_regular(stack, omega, rho, z, **kwargs):
    """A synthetic same-level regular part F = 1 + rho (C_s = 1, E = 0, N = 1): h = c + rho F
    is a quadratic, so every start piece is accepted at n_start (no halving)."""
    return types.SimpleNamespace(value=complex(1.0 + rho), error=0.0, scale=1.0, c_s=1.0 + 0j)


def test_AD_145a_pieces(monkeypatch):
    """Sec. 6.2 b: s and lambda_s recomputed by hand (D97; the all-layers index) `==` the
    fields; the start pieces recomputed by step 2 `==` those rebuilt from `pieces`; T1, T2 one
    start piece [0, rho_max] (s = inf); SP at rho_max = 0.5 mm (finite s >= rho_max: one span);
    E100 at 10 GHz (lambda_s about 3 mm): every start piece <= c_lambda lambda_s, a span cut in
    m > 1 parts, and with c_lambda = 0.5 the recomputed start pieces equal the stored ones; DL:
    lambda_s from the eps_r = 100 layer that touches no level (D131 (ii)), smaller than D100's
    wavelength of the touching layers. E100 and DL with a synthetic F (`fake_regular`, the
    start pieces do not depend on the kernel values)."""
    for name in FAST:
        kind, spec, omega, _, _, rho_max, _ = CASES[name]
        check_starts(name, case(name).table, make_stack(spec), omega, rho_max)
    for name in ("T1", "T2"):
        t = case(name).table
        assert t.scale == math.inf and stored_starts(t) == [(0.0, t.rho_max)]
    small = tables.kernel_table("k_phi", make_stack(SPC), OMEGA25, Z_SPC, Z_SPC, 0.5 * MM,
                                tau_tab=1.0e-4)
    assert 0.5 * MM <= small.scale < math.inf
    spans, got = check_starts("SP 0.5 mm", small, make_stack(SPC), OMEGA25, 0.5 * MM)
    assert spans == [(0.0, 0.5 * MM)] and got == [(0.0, 0.5 * MM)]

    monkeypatch.setattr(greens, "regular_k_phi", fake_regular)
    e100 = make_stack(E100)
    for c_lambda in (tables.C_LAMBDA, 0.5):
        t = tables.kernel_table("k_phi", e100, OMEGA10, 0.8 * MM, 0.8 * MM, 10.0 * MM,
                                c_lambda=c_lambda, engine="python")
        spans, got = check_starts(f"E100 c_lambda={c_lambda}", t, e100, OMEGA10, 10.0 * MM,
                                  c_lambda)
        assert t.wavelength == pytest.approx(3.0e-3, rel=1e-3)
        assert all(b - a <= c_lambda * t.wavelength for a, b in got)
        assert len(got) > len(spans)
        assert t.c_lambda == c_lambda
        assert t.settings == {"engine": "python",
                              **({} if c_lambda == tables.C_LAMBDA else {"c_lambda": c_lambda})}
    dl = make_stack(DL)
    t = tables.kernel_table("k_phi", dl, OMEGA10, 0.8 * MM, 0.8 * MM, 10.0 * MM, engine="python")
    check_starts("DL", t, dl, OMEGA10, 10.0 * MM)
    assert t.wavelength == 2.0 * math.pi / (k0_of(OMEGA10) * 10.0)
    touching = 2.0 * math.pi / (k0_of(OMEGA10) * math.sqrt(4.34))
    assert mom._guided_wavelength(dl, OMEGA10, 0.8 * MM) == pytest.approx(touching, rel=1e-12)
    assert t.wavelength < touching
    assert t.scale == pytest.approx(0.4 * MM, rel=1e-12)


# ===================================================================== c: nodes


def test_AD_145a_nodes():
    """Sec. 6.2 c: for each piece of the replayed cases, the sampled rho inside it (from `rhos`)
    are its Lobatto points of degree n (recomputed by step 3, `==`), which contain those of the
    degrees below it, plus the samples of its ancestors on their n_max grids that fall inside
    it; ends exact; `driver_calls == len(rhos) == nodes` and the recorded kernel-function calls
    are `rhos`, each rho once. Nested grids: for n and 2n on five random intervals node j of n
    is node 2j of 2n (`==`; n = 8, 16, 32, 64), and `tables._lobatto` equals step 3."""
    rng = random.Random(f"{SEED}-nodes")
    for _ in range(5):
        a = rng.uniform(0.0, 0.05)
        b = a + rng.uniform(1e-6, 0.05)
        for n in (8, 16, 32, 64):
            coarse, fine = tables._lobatto(a, b, n), tables._lobatto(a, b, 2 * n)
            assert coarse == lobatto(a, b, n) and fine == lobatto(a, b, 2 * n)
            assert coarse[0] == b and coarse[-1] == a
            assert all(coarse[j] == fine[2 * j] for j in range(n + 1)), (a, b, n)
    for name in REPLAYED:
        c = case(name)
        t = c.table
        recorded = [rho for rho, _ in c.calls]
        assert len(recorded) == len(set(recorded)), (name, "a rho evaluated twice")
        assert t.driver_calls == len(recorded) == len(t.rhos) == t.nodes, name
        assert set(recorded) == set(t.rhos) and t.rhos == tuple(sorted(t.rhos)), name
        parents, _ = halved(t.pieces)
        for rho_a, rho_b, _, n, depth, _, _ in t.pieces:
            inside = {rho for rho in t.rhos if rho_a <= rho <= rho_b}
            own = lobatto(rho_a, rho_b, n)
            assert tables._lobatto(rho_a, rho_b, n) == own
            k = t.n_start
            while k < n:
                assert set(lobatto(rho_a, rho_b, k)) <= set(own), (name, rho_a, k)
                k *= 2
            above = set()
            for pa, pb in ancestors(parents, rho_a, rho_b):
                above |= {rho for rho in lobatto(pa, pb, t.n_max) if rho_a <= rho <= rho_b}
            assert len(ancestors(parents, rho_a, rho_b)) == depth
            assert inside == set(own) | above, (name, rho_a, rho_b)
        log("nodes", name, calls=t.driver_calls, pieces=len(t.pieces),
            split=t.max_split_reached)


# ============================================================== d: coefficients


def test_AD_145a_coefficients():
    """Sec. 6.2 d: the coefficients of each stored piece recomputed by the test's own DCT-I
    (`dct_numpy`) from the recorded driver values at its nodes: stored c_0 ... c_{m-1} within
    REL_ROUND max |h_j| (not `==`, D53); the test's interpolant reproduces h_j at every node
    (cos(k pi j/n)) within REL_ROUND max |h_j|. Clenshaw: `tables._evaluate` at 20 points of
    each piece against sum c_k cos(k arccos x) within REL_ROUND sum |c_k|; `regular` and `value`
    are that look-up ((p - C_s/(2 pi))/rho for one level, `==`)."""
    rng = random.Random(f"{SEED}-coefficients")
    for name in REPLAYED:
        c = case(name)
        t = c.table
        worst_c = worst_h = worst_cl = 0.0
        for rho_a, rho_b, coefficients, n, *_ in t.pieces:
            h = [s.h for s in samples_of(c, lobatto(rho_a, rho_b, n))]
            h_max = max(abs(v) for v in h)
            mine = dct_numpy(h)
            for k, ck in enumerate(coefficients):
                worst_c = max(worst_c, abs(ck - mine[k]) / h_max)
                assert abs(ck - mine[k]) <= REL_ROUND * h_max, (name, rho_a, k)
            for j in range(n + 1):
                value = sum(mine[k] * math.cos(math.pi * ((j * k) % (2 * n)) / n)
                            for k in range(n + 1))
                worst_h = max(worst_h, abs(value - h[j]) / h_max)
                assert abs(value - h[j]) <= REL_ROUND * h_max, (name, rho_a, j)
            size = sum(abs(ck) for ck in coefficients)
            for _ in range(20):
                rho = rho_a + rng.uniform(0.05, 0.95) * (rho_b - rho_a)
                x = (2.0 * rho - rho_a - rho_b) / (rho_b - rho_a)
                p = tables._evaluate(t.pieces, t.starts, rho)
                worst_cl = max(worst_cl, abs(p - chebyshev_sum(coefficients, x)) / size)
                assert abs(p - chebyshev_sum(coefficients, x)) <= REL_ROUND * size
                if t.same_level:
                    assert t.regular(rho) == (p - t.c_s / (2.0 * math.pi)) / rho
                else:
                    assert t.regular(rho) == p == t.value(rho)
        log("coefficients", name, worst_coefficient=worst_c, worst_node=worst_h,
            worst_clenshaw=worst_cl)


# ======================================================== e: the acceptance rule


def replay(name, pieces, sample, n_start, n_max, limit=False):
    """The acceptance and halving rules of Sec. 4.1 step 7 replayed on stored pieces with the
    samples of `sample(rho)` (step 5): at its n the estimate (the last ESTIMATE_TAIL |c_k| of
    the unchopped coefficients) <= the piece tolerance min t_j, unless `limit` allows a piece
    at the limit (then counted); at n/2 (n > n_start) the nested sub-grid fails; a piece of
    depth d > 0 had a parent that fails at n_max; stored estimate (est + the dropped tail) and
    tolerance equal the replayed ones within REL_ROUND. Returns (pieces at the limit, the
    largest est/tol of a passing piece)."""
    parents, _ = halved(pieces)
    at_limit = 0
    worst = 0.0
    for rho_a, rho_b, coefficients, n, depth, estimate, tolerance in pieces:
        samples = [sample(rho) for rho in lobatto(rho_a, rho_b, n)]
        full = dct_steps([s.h for s in samples])
        est = max(abs(ck) for ck in full[-tables.ESTIMATE_TAIL:])
        tol = min(s.t for s in samples)
        if est <= tol:
            worst = max(worst, est / tol)
        else:
            assert limit and n == n_max, (name, rho_a, est, tol)
            at_limit += 1
        if n > n_start:
            sub = samples[::2]
            sub_c = dct_steps([s.h for s in sub])
            assert max(abs(ck) for ck in sub_c[-tables.ESTIMATE_TAIL:]) > min(
                s.t for s in sub), (name, rho_a, n)
        if depth > 0:
            pa, pb = parents[(rho_a, rho_b)]
            psamples = [sample(rho) for rho in lobatto(pa, pb, n_max)]
            pc = dct_steps([s.h for s in psamples])
            assert max(abs(ck) for ck in pc[-tables.ESTIMATE_TAIL:]) > min(
                s.t for s in psamples), (name, pa, pb)
        replayed = est + tail_sum(full, len(coefficients))
        assert abs(estimate - replayed) <= REL_ROUND * replayed, (name, rho_a)
        assert abs(tolerance - tol) <= REL_ROUND * tol, (name, rho_a)
    return at_limit, worst


def fake_direct(h, scale=lambda rho: 1.0):
    """A direct function for `tables._chebyshev` (two levels: the sample is the value) with
    E = 0 and N = scale(rho), kept in a cache; returns (direct, cache)."""
    cache = {}

    def fn(rho):
        if rho not in cache:
            cache[rho] = types.SimpleNamespace(value=complex(h(rho)), error=0.0,
                                               scale=scale(rho))
        return cache[rho]

    return fn, cache


def fake_sample(h, scale=lambda rho: 1.0, tau=tables.TAU_TAB, c_n=tables.C_N):
    """Step 5 for the fake two-level kernel (E = 0)."""
    def fn(rho):
        value = complex(h(rho))
        relative = tau * abs(value)
        floor = c_n * scale(rho)
        ratio_ = (floor / abs(value) if abs(value) > 0 else math.inf) if floor > relative else None
        return Sample(value, max(relative, floor), relative, ratio_, 0.0)
    return fn


KINK_L = 1.0e-3
"""Span of the synthetic kinked kernel, m."""
KINK_RHO = 0.37e-3
"""The kink of the synthetic kernel, not a dyadic point of [0, KINK_L]."""


def kink(rho):
    """The synthetic non-smooth kernel 1 + 10^3 |rho - KINK_RHO| (rho in m)."""
    return 1.0 + 1.0e3 * abs(rho - KINK_RHO)


def build_fake(h, max_split=tables.MAX_SPLIT, scale=lambda rho: 1.0):
    """`tables._chebyshev` on the span [0, KINK_L] with the fake direct function of h, default
    tau_tab, c_n, n_start, n_max. Returns (run, cache)."""
    fn, cache = fake_direct(h, scale)
    run = tables._chebyshev(fn, cache, [(0.0, KINK_L)], False, 0.0, tables.TAU_TAB, tables.C_N,
                            tables.N_START, tables.N_MAX, max_split)
    return run, cache


def test_AD_145a_acceptance_rule():
    """Sec. 6.2 e: the acceptance rule replayed on every stored piece of the replayed cases
    from the recorded driver values (`replay`; no piece at the limit, Sec. 12). Synthetic,
    through the private builder with a fake direct function: the kinked h = 1 + 10^3
    |rho - KINK_RHO| is split and the whole rule replayed on its pieces (each parent fails at
    n_max and is halved at its midpoint, both halves start at n_start, the depths are counted,
    max_split_reached > 0, the samples are exactly those of the rule); a polynomial of degree 5
    is accepted at n = n_start in one piece and chopped to <= 6 coefficients."""
    for name in REPLAYED:
        c = case(name)
        t = c.table
        by_rho = dict(c.calls)
        at_limit, worst = replay(name, t.pieces, lambda rho: sample_of(t, by_rho[rho], rho),
                                 t.n_start, t.n_max)
        assert at_limit == 0 == t.depth_limit_pieces, name
        log("acceptance_rule", name, worst_est_tol=worst, split=t.max_split_reached)

    run, cache = build_fake(kink)
    assert run.max_split_reached > 0 and run.depth_limit_pieces == 0
    at_limit, worst = replay("kink", run.pieces, fake_sample(kink), tables.N_START,
                             tables.N_MAX)
    assert at_limit == 0
    assert set(cache) == set(tables._sampled_rhos(run.pieces, tables.N_MAX))
    assert any(p[4] > 0 and p[3] == tables.N_START for p in run.pieces)
    for rho_a, rho_b, _, _, depth, _, _ in run.pieces:
        assert rho_b - rho_a == pytest.approx(KINK_L / 2.0 ** depth, rel=1e-12)
    assert run.max_split_reached == max(p[4] for p in run.pieces)
    containing = [p for p in run.pieces if p[0] < KINK_RHO < p[1]]
    assert len(containing) == 1 and containing[0][4] == run.max_split_reached
    log("acceptance_rule", "kink", pieces=len(run.pieces), split=run.max_split_reached,
        calls=len(cache), worst_est_tol=worst)

    def poly(rho):
        u = rho / KINK_L
        return 1.0 + u + 2.0 * u ** 3 + u ** 5

    run, cache = build_fake(poly)
    assert len(run.pieces) == 1
    (_, _, coefficients, n, depth, _, _), = run.pieces
    assert n == tables.N_START and depth == 0 and len(coefficients) <= 6
    assert len(cache) == tables.N_START + 1
    log("acceptance_rule", "degree 5", kept=len(coefficients))


# ====================================================================== f: chop


def check_chop(name, table, samples_for):
    """Sec. 4.1 step 8 on each piece (Sec. 6.2 f as worded in draft 3, WP-08g-1): the kept
    count m is the step-8 result with the budget CHOP_FACTOR min t'_j: when a coefficient is
    dropped (m < n + 1), est + the dropped tail <= the budget, and the next shorter series
    would exceed it (m = 1 or est + tail(m - 1) > budget); a piece whose estimate alone exceeds
    the budget keeps all n + 1 coefficients; m equals the count recomputed here. Returns, per
    floor piece, (kept with t', kept with the floor-including t)."""
    out = []
    for rho_a, rho_b, coefficients, n, *_ in table.pieces:
        samples = samples_for(lobatto(rho_a, rho_b, n))
        full = dct_steps([s.h for s in samples])
        est = max(abs(ck) for ck in full[-tables.ESTIMATE_TAIL:])
        budget = tables.CHOP_FACTOR * min(s.t_prime for s in samples)
        m = len(coefficients)
        if m < n + 1:
            assert est + tail_sum(full, m) <= budget, (name, rho_a, m)
        assert m == 1 or not est + tail_sum(full, m - 1) <= budget, (name, rho_a, m)
        if est > budget:
            assert m == n + 1, (name, rho_a, m)
        assert m == kept_count(full, est, budget)
        assert all(abs(coefficients[k] - full[k]) <= REL_ROUND * max(abs(s.h) for s in samples)
                   for k in range(m))
        if any(s.ratio is not None for s in samples):
            with_t = kept_count(full, est, tables.CHOP_FACTOR * min(s.t for s in samples))
            out.append((m, with_t))
    return out


def test_AD_145a_chop():
    """Sec. 6.2 f (draft 3, WP-08g-1): for each piece of the replayed cases the rule of step 8
    (`check_chop`): when a coefficient is dropped, est + sum of the dropped |c_k| <=
    CHOP_FACTOR min t'_j, and the next shorter series would exceed that budget (or one
    coefficient is left); a piece whose estimate alone exceeds the budget keeps all its
    coefficients; the kept count equals the one the test recomputes. On THIN at least one
    floor piece keeps more coefficients with the tau-only budget t' than it would with t_j
    (both computed here)."""
    for name in REPLAYED:
        c = case(name)
        floor = check_chop(name, c.table, lambda nodes, c=c: samples_of(c, nodes))
        log("chop", name, kept=[len(p[2]) for p in c.table.pieces],
            degrees=[p[3] for p in c.table.pieces], floor_kept=floor)
        if name == "THIN":
            assert floor and any(m_prime > m_t for m_prime, m_t in floor), floor


# ==================================================================== g: report


def test_AD_145a_report():
    """Sec. 6.2 g: `driver_calls` = the recorded kernel-function calls; `max_node_error` = the
    largest E over the nodes of the accepted pieces (and rho = 0 for one level);
    `max_split_reached`, `floor_pieces`, `max_floor_ratio`, `depth_limit_pieces` recomputed from
    the pieces and the recorded results; `accuracy` == max(tau_tab, the largest floor ratio of
    a floor piece). SP-halved (SPC, 2.5 GHz, n_start 2, n_max 4, max_split 8; review finding
    1): a table with halved pieces and nonzero E where a parent's sample has the largest E;
    `max_node_error` == the largest E over the nodes of the accepted pieces (and rho = 0),
    recomputed from the recorded driver results, and < the largest E over every sampled rho
    (asserted, so the case tells the two apart). THIN: floor pieces > 0, accuracy > tau_tab,
    and the error at POINTS random points <= accuracy |K| + 2 E_S (a loose check; test a does
    the work)."""
    for name in REPLAYED:
        c = case(name)
        t = c.table
        assert t.driver_calls == len(c.calls)
        nodes = set()
        floor_pieces = 0
        largest = 0.0
        for rho_a, rho_b, _, n, *_ in t.pieces:
            own = lobatto(rho_a, rho_b, n)
            nodes |= set(own)
            ratios = [s.ratio for s in samples_of(c, own) if s.ratio is not None]
            if ratios:
                floor_pieces += 1
                largest = max(largest, max(ratios))
        if t.same_level:
            nodes.add(0.0)
        by_rho = dict(c.calls)
        assert t.max_node_error == max(by_rho[rho].error for rho in nodes), name
        assert t.max_split_reached == max(p[4] for p in t.pieces)
        assert t.depth_limit_pieces == 0
        assert t.floor_pieces == floor_pieces, name
        assert t.max_floor_ratio == largest / t.tau_tab, name
        assert t.accuracy == max(t.tau_tab, largest), name
        if t.same_level:
            assert t.c_s == by_rho[0.0].c_s and t.f_zero == by_rho[0.0].value
        log("report", name, **report(t))
    c = case("SP-halved")
    t = c.table
    assert t.driver_calls == len(c.calls) and t.max_split_reached > 0
    nodes = {0.0} if t.same_level else set()
    for rho_a, rho_b, _, n, *_ in t.pieces:
        nodes |= set(lobatto(rho_a, rho_b, n))
    by_rho = dict(c.calls)
    accepted = max(by_rho[rho].error for rho in nodes)
    every = max(res.error for _, res in c.calls)
    assert 0.0 < accepted < every, (accepted, every)
    assert t.max_node_error == accepted, (t.max_node_error, accepted, every)
    log("report_halved", "SP-halved", stored=t.max_node_error, accepted=accepted,
        every_sampled=every, **report(t))
    c = case("THIN")
    t = c.table
    assert t.floor_pieces > 0 and t.accuracy > t.tau_tab
    rng = random.Random(f"{SEED}-thin")
    worst = 0.0
    for _ in range(POINTS):
        rho = t.rho_max * (1.0 - rng.random())
        res = direct(t, c.spec, c.omega, rho)
        k_ref = full_of(t, res, rho)
        err = abs(t.value(rho) - k_ref)
        tol = t.accuracy * abs(k_ref) + 2.0 * res.error
        worst = max(worst, ratio(err, tol))
        assert err <= tol, (rho, err, tol)
    log("report_floor", "THIN", worst_err_bound=worst, accuracy=t.accuracy)


# =============================================================== h: depth limit


def test_AD_145a_depth_limit():
    """Sec. 6.2 h: SP at tau_tab 1e-8 with n_start = n_max = 8, max_split = 0: pieces at the
    limit, accuracy inf; the port table on it inherits those settings and has pieces at its
    own limit, accuracy inf (WP-08h Sec. 6.2 l; D134: no k_table term). The kinked synthetic h with max_split = 1 and a large N on
    [0, KINK_L/2): pieces at the limit at depth 1, max_split_reached == 1, a piece at the limit
    with floor samples, not counted in `floor_pieces` (step 9)."""
    k0 = tables.kernel_table("k_phi", make_stack(SPC), OMEGA25, Z_SPC, Z_SPC, 2.2 * MM,
                             tau_tab=1.0e-8, n_start=8, n_max=8, max_split=0)
    assert k0.depth_limit_pieces > 0 and k0.accuracy == math.inf
    assert k0.settings == {"tau_tab": 1.0e-8, "n_max": 8, "max_split": 0}
    p = ports.voltage_kernel_table(make_stack(SPC), OMEGA25, 0.0, Z_SPC, Z_SPC, 2.2 * MM,
                                   k_table=k0)
    assert p.depth_limit_pieces > 0 and p.accuracy == math.inf
    log("depth_limit", "SP", port_depth_limit=p.depth_limit_pieces, **report(k0))

    def scale(rho):
        return 1.0e6 if rho < 0.5 * KINK_L else 1.0

    run, _ = build_fake(kink, max_split=1, scale=scale)
    sample = fake_sample(kink, scale)
    at_limit, _ = replay("kink max_split 1", run.pieces, sample, tables.N_START, tables.N_MAX,
                         limit=True)
    assert at_limit == run.depth_limit_pieces > 0
    assert run.max_split_reached == 1 and run.accuracy == math.inf
    limited = [p for p in run.pieces if p[0] < KINK_RHO < p[1]]
    assert len(limited) == 1 and limited[0][4] == 1
    a, b, _, n, _, _, _ = limited[0]
    assert any(sample(rho).ratio is not None for rho in lobatto(a, b, n))
    assert run.floor_pieces == 0 and run.max_floor_ratio == 0.0
    log("depth_limit", "kink", pieces=len(run.pieces), at_limit=at_limit)


def unit_phase(rho):
    """A synthetic two-level kernel of modulus 1 at every rho, e^{j rho/KINK_L}."""
    return cmath.exp(1j * rho / KINK_L)


def test_AD_145a_floor_rule():
    """WP-08h Sec. 6.2 m (mom-assembly.md Sec. 5.5 step 8; D93, D132): a floor node is
    c_N N_j > tau_tab |K_j|, with no error term, also when the driver error E is comparable to
    tau_tab |K|. `tables._chebyshev` on two start pieces of [0, KINK_L] with a synthetic
    two-level direct function: |K| = 1 at every node (`unit_phase`), E = tau_tab and N with
    c_N N = 1.5 tau_tab (so tau_tab |K| < c_N N <= tau_tab |K| + 2 E): every accepted piece is
    a floor piece, max_floor_ratio == 1.5 and accuracy == 1.5 tau_tab (to rounding); with
    c_N N = 0.5 tau_tab: no floor piece, accuracy == tau_tab."""
    tau = tables.TAU_TAB
    c_n = tables.C_N
    spans = [(0.0, 0.5 * KINK_L), (0.5 * KINK_L, KINK_L)]
    for factor, floor in ((1.5, True), (0.5, False)):
        cache = {}
        scale = factor * tau / c_n

        def fn(rho, cache=cache, scale=scale):
            if rho not in cache:
                cache[rho] = types.SimpleNamespace(value=complex(unit_phase(rho)), error=tau,
                                                   scale=scale)
            return cache[rho]

        run = tables._chebyshev(fn, cache, spans, False, 0.0, tau, c_n, tables.N_START,
                                tables.N_MAX, tables.MAX_SPLIT)
        assert run.depth_limit_pieces == 0 and len(run.pieces) >= 2
        assert all(abs(abs(fn(rho).value) - 1.0) <= 1e-15 for rho in cache)
        if floor:
            assert run.floor_pieces == len(run.pieces) > 0
            assert run.max_floor_ratio == pytest.approx(1.5, rel=1e-12)
            assert run.accuracy == pytest.approx(1.5 * tau, rel=1e-12)
        else:
            assert run.floor_pieces == 0 and run.max_floor_ratio == 0.0
            assert run.accuracy == tau
        log("floor_rule", f"c_N N = {factor} tau_tab", pieces=len(run.pieces),
            floor=run.floor_pieces, max_floor_ratio=run.max_floor_ratio, accuracy=run.accuracy)


# ============================================================ i: settings, guards


def fake_two(stack, omega, rho, z, zp, **kwargs):
    """A synthetic two-level kernel 1 + rho (E = 0, N = 1): every start piece passes at
    n_start."""
    return types.SimpleNamespace(value=complex(1.0 + rho), error=0.0, scale=1.0)


NON_DEFAULT = {"tau_tab": 1.0e-5, "c_n": 2.0e-11, "n_start": 4, "n_max": 32, "max_split": 3,
               "c_lambda": 0.5}


def test_AD_145a_settings(monkeypatch):
    """Sec. 6.2 i, D50: the settings given with their default values are not recorded; each
    non-default one (tau_tab, c_n, n_start, n_max, max_split, c_lambda; a driver keyword c_h)
    is recorded and is the field of the table; `_kernel_tables` and `mesh_kernels` pass them
    through (AD-145b), each table equal to `kernel_table` alone."""
    stack = make_stack(H)
    real = tables.kernel_table("k_phi", stack, OMEGA1, 0.0, 0.0, 10.0 * MM, tau_tab=1.0e-2,
                               c_h=2.0 * sommerfeld.C_H)
    assert real.settings == {"tau_tab": 1.0e-2, "c_h": 2.0 * sommerfeld.C_H}
    assert case("T1").table.settings == {"tau_tab": 1.0e-4, "engine": "python"}
    opts = {"tau_tab": 1.0e-3, "c_n": 2.0e-11, "n_start": 4, "n_max": 16, "max_split": 5,
            "c_lambda": 2.0}
    g, k = tables._kernel_tables(stack, OMEGA1, 0.0, 0.0, 10.0 * MM, **opts)
    for table in (g, k):
        assert table.settings == opts
        assert table == tables.kernel_table(table.kind, stack, OMEGA1, 0.0, 0.0, 10.0 * MM,
                                            **opts)
    mesh = mom.Mesh([(0.0, 0.0, 0.5 * MM, 0.5 * MM, 0.0), (0.5 * MM, 0.0, 1.0 * MM, 0.5 * MM,
                                                           0.0)])
    built = mom.mesh_kernels(mesh, stack, OMEGA1, **opts)
    assert [key[0] for key in built] == ["g_a_xx", "k_phi"]
    for table in built.values():
        assert table.settings == opts
        assert table == tables.kernel_table(table.kind, stack, OMEGA1, 0.0, 0.0, table.rho_max,
                                            **opts)

    monkeypatch.setattr(greens, "g_a_xx", fake_two)
    defaults = {"tau_tab": tables.TAU_TAB, "c_n": tables.C_N, "n_start": tables.N_START,
                "n_max": tables.N_MAX, "max_split": tables.MAX_SPLIT,
                "c_lambda": tables.C_LAMBDA}
    t = tables.kernel_table("g_a_xx", stack, OMEGA1, 0.0, -0.3 * MM, 10.0 * MM, engine="python",
                            **defaults)
    assert t.settings == {"engine": "python"}
    assert {key: getattr(t, key) for key in defaults} == defaults
    for key, val in NON_DEFAULT.items():
        kw = {key: val}
        if key == "n_start":
            kw["n_max"] = 64
        t = tables.kernel_table("g_a_xx", stack, OMEGA1, 0.0, -0.3 * MM, 10.0 * MM,
                                engine="python", **kw)
        assert t.settings == {key: val, "engine": "python"}, (key, t.settings)
        assert getattr(t, key) == val


KERNELS_COUNTED = KERNEL_NAMES + ("_regular_pair", "_space_pair")


@pytest.fixture
def counted(monkeypatch):
    """Every kernel function of `greens` the tables may call, wrapped with a counter."""
    count = {"n": 0}
    for name in KERNELS_COUNTED:
        original = getattr(greens, name)

        def wrapper(*args, _original=original, **kwargs):
            count["n"] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(greens, name, functools.wraps(original)(wrapper))
    return count


UNIAXIAL = tl.Stack([tl.Layer(-4.0, 2.0, 1.0, 1.0)], [], "halfspace", "halfspace")
"""A uniaxial layer in which nothing decays, Re sqrt(eps_t/eps_z) = 0 (WP-08t)."""
GOOD = ("k_phi", H, OMEGA1, 0.0, 0.0, 10.0 * MM)
BAD_CALLS = [
    ("kind", {"kind": "g_a_yy"}),
    ("kind-none", {"kind": None}),
    ("stack-not", {"stack": "air"}),
    ("uniaxial", {"stack": UNIAXIAL}),
    ("omega-0", {"omega": 0.0}),
    ("omega-neg", {"omega": -1.0}),
    ("omega-nan", {"omega": math.nan}),
    ("omega-inf", {"omega": math.inf}),
    ("omega-complex", {"omega": 1.0 + 0j}),
    ("z_m-nan", {"z_m": math.nan}),
    ("z_m-inf", {"z_m": math.inf}),
    ("z_n-nan", {"z_n": math.nan}),
    ("z_n-str", {"z_n": "0"}),
    ("z_m-below-pec", {"stack": SP, "z_m": -1.0 * MM}),
    ("z_n-below-pec", {"stack": SP, "z_n": -1.0 * MM}),
    ("rho_max-0", {"rho_max": 0.0}),
    ("rho_max-neg", {"rho_max": -1.0}),
    ("rho_max-inf", {"rho_max": math.inf}),
    ("rho_max-nan", {"rho_max": math.nan}),
    ("tau_tab-0", {"tau_tab": 0.0}),
    ("tau_tab-neg", {"tau_tab": -1e-6}),
    ("tau_tab-nan", {"tau_tab": math.nan}),
    ("tau_tab-inf", {"tau_tab": math.inf}),
    ("c_n-neg", {"c_n": -1e-11}),
    ("c_n-nan", {"c_n": math.nan}),
    ("c_n-inf", {"c_n": math.inf}),
    ("n_start-1", {"n_start": 1}),
    ("n_start-0", {"n_start": 0}),
    ("n_start-float", {"n_start": 8.0}),
    ("n_start-bool", {"n_start": True}),
    ("n_start-none", {"n_start": None}),
    ("n_max-below-n_start", {"n_max": 4}),
    ("n_max-not-power", {"n_max": 48}),
    ("n_max-not-multiple", {"n_start": 3, "n_max": 64}),
    ("n_max-above-limit", {"n_max": 2048}),
    ("n_max-float", {"n_max": 64.0}),
    ("max_split-neg", {"max_split": -1}),
    ("max_split-21", {"max_split": 21}),
    ("max_split-float", {"max_split": 2.0}),
    ("max_split-bool", {"max_split": True}),
    ("c_lambda-0", {"c_lambda": 0.0}),
    ("c_lambda-neg", {"c_lambda": -1.0}),
    ("c_lambda-nan", {"c_lambda": math.nan}),
    ("c_lambda-inf", {"c_lambda": math.inf}),
    ("c_lambda-complex", {"c_lambda": 1.0 + 0j}),
    ("start-pieces", {"c_lambda": 1.0e-7}),
    ("max_depth", {"max_depth": 16}),
    ("initial_intervals", {"initial_intervals": 8}),
    ("driver-unknown", {"tau": 1e-9}),
    ("c_retry-same-level", {"c_retry": 1.0e5}),
    ("retry", {"z_n": -0.3 * MM, "retry": False}),
    ("c_s", {"c_s": 0.1}),
]
POSITIONAL = ("kind", "stack", "omega", "z_m", "z_n", "rho_max")


@pytest.mark.parametrize("case_name,change", BAD_CALLS, ids=[c for c, _ in BAD_CALLS])
def test_AD_145a_guards(case_name, change, counted):
    """Sec. 4.2 guards (Sec. 6.2 i): ValueError before any driver call (counted with wrapped
    kernels), through `kernel_table` and `_kernel_tables`; the old keywords max_depth and
    initial_intervals are unknown driver keywords; more than MAX_START_PIECES start pieces
    (H at 1 GHz, lambda_s = 144 mm, c_lambda = 1e-7: 694 445 pieces) raises."""
    args = dict(zip(POSITIONAL, GOOD))
    kw = {}
    for key, val in change.items():
        if key in POSITIONAL:
            args[key] = val
        else:
            kw[key] = val
    if isinstance(args["stack"], tuple):
        args["stack"] = make_stack(args["stack"])
    with pytest.raises(ValueError):
        tables.kernel_table(*(args[k] for k in POSITIONAL), **kw)
    if args["kind"] in tables.KINDS:
        with pytest.raises(ValueError):
            tables._kernel_tables(*(args[k] for k in POSITIONAL[1:]), **kw)
    assert counted["n"] == 0, case_name


def test_AD_145a_guards_limits(counted):
    """max_split = MAX_SPLIT_LIMIT and n_max = N_MAX_LIMIT are admitted (no ValueError of the
    guard; the run is stopped by a raising kernel at its first call), 21 and 2048 are not;
    exactly MAX_START_PIECES start pieces are admitted, one more is not (D131 (vi))."""
    assert (tables.MAX_SPLIT_LIMIT, tables.N_MAX_LIMIT, tables.MAX_START_PIECES) == (
        20, 1024, 100000)

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    stack = make_stack(H)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(greens, "regular_k_phi", stop)
        for kw in ({"max_split": 20}, {"n_max": 1024}, {"n_start": 1024, "n_max": 1024}):
            with pytest.raises(Stop):
                tables.kernel_table(GOOD[0], stack, *GOOD[2:], engine="python", **kw)
    for kw in ({"max_split": 21}, {"n_max": 2048}):
        with pytest.raises(ValueError):
            tables.kernel_table(GOOD[0], stack, *GOOD[2:], **kw)
    assert len(tables._start_pieces(1.0e5, math.inf, 1.0, 1.0)) == 100000
    with pytest.raises(ValueError, match="c_lambda"):
        tables._start_pieces(1.0e5, math.inf, 1.0 - 2.0 ** -30, 1.0)


def test_AD_145a_guards_evaluation():
    """regular/value: rho nan, negative, > rho_max raise; value(0) with z_m = z_n raises,
    regular(0) does not; value(0) with z_m != z_n does not; value = K_s + regular for one
    level, value = regular for two levels."""
    one, two = case("T2").table, case("T6").table
    for t in (one, two):
        for bad in (math.nan, -1e-9, math.inf, t.rho_max * (1 + 1e-12), "1", 1j):
            with pytest.raises(ValueError):
                t.regular(bad)
            with pytest.raises(ValueError):
                t.value(bad)
        t.regular(t.rho_max)
        t.value(t.rho_max)
    with pytest.raises(ValueError):
        one.value(0.0)
    with pytest.raises(ValueError):
        one.value_array(np.array([0.0, 1.0e-3]))
    rho = 3.3 * MM
    assert one.value(rho) == one.c_s / (2.0 * math.pi * rho) + one.regular(rho)
    assert two.value(rho) == two.regular(rho)
    assert two.value(0.0) == two.regular(0.0)
    assert two.c_s == 0.0 and not two.same_level and two.f_zero is None


# =============================================================== j: rho = 0


def test_AD_145a_rho_zero():
    """Sec. 6.2 j: one level (T1, T2, T3, SP, THIN): `regular(0.0) == f_zero ==` the driver result
    at 0 (`==`, also the recorded one), C_s from it, `value(0.0)` raises; `regular` at
    1e-9 rho_max within the pointwise bound of the direct value (continuity at 0). Two levels
    (T4, T5, T6): `value(0.0)` against the direct value at 0 within the pointwise bound."""
    for name in ("T1", "T2", "T3", "SP", "THIN"):
        c = case(name)
        t = c.table
        res0 = direct(t, c.spec, c.omega, 0.0)
        assert t.regular(0.0) == t.f_zero == res0.value == dict(c.calls)[0.0].value, name
        assert t.c_s == res0.c_s
        with pytest.raises(ValueError):
            t.value(0.0)
        rho = 1.0e-9 * t.rho_max
        res = direct(t, c.spec, c.omega, rho)
        err = abs(t.regular(rho) - res.value)
        tol = bound(t, abs(full_of(t, res, rho)), res)
        log("rho_zero", name, rho=rho, err=err, tol=tol)
        assert err <= tol, (name, err, tol)
    for name in ("T4", "T5", "T6"):
        c = case(name)
        t = c.table
        res0 = direct(t, c.spec, c.omega, 0.0)
        err = abs(t.value(0.0) - res0.value)
        tol = bound(t, abs(res0.value), res0)
        log("rho_zero", name, err=err, tol=tol)
        assert t.f_zero is None and err <= tol, (name, err, tol)


# =================================================================== k: arrays


@pytest.mark.parametrize("name", REPLAYED)
def test_AD_145a_array(name):
    """Sec. 6.2 k: `regular_array`, `value_array` against `regular`, `value` at 200 points (the
    piece ends, rho = 0 for `regular_array` of one level, rho_max, the rest random) within
    ARRAY_REL times the largest |h_j| of the table's samples (D95 as amended); one level:
    compared as rho |difference|, `==` f_zero at rho = 0; no bit identity required (D53)."""
    c = case(name)
    t = c.table
    rng = random.Random(f"{SEED}-array-{name}")
    ends = sorted({p[0] for p in t.pieces} | {t.rho_max})
    rho = ends + [t.rho_max * rng.random() for _ in range(200 - len(ends))]
    h_max = max(abs(s.h) for s in samples_of(c, t.rhos))
    tol = ARRAY_REL * h_max
    reg = t.regular_array(np.array(rho))
    positive = [r for r in rho if r > 0.0]
    val = t.value_array(np.array(positive))
    assert reg.shape == (len(rho),) and val.shape == (len(positive),)
    worst = 0.0
    for k, r in enumerate(rho):
        if t.same_level and r == 0.0:
            assert complex(reg[k]) == t.f_zero
            continue
        weight = r if t.same_level else 1.0
        err = weight * abs(complex(reg[k]) - t.regular(r))
        worst = max(worst, err / h_max)
        assert err <= tol, (name, r, err, tol)
    for k, r in enumerate(positive):
        weight = r if t.same_level else 1.0
        err = weight * abs(complex(val[k]) - t.value(r))
        worst = max(worst, err / h_max)
        assert err <= tol, (name, r, err, tol)
    if not t.same_level:
        assert np.allclose(t.value_array(np.array([0.0])), t.value(0.0), rtol=1e-13, atol=0)
    log("array", name, worst_rel_hmax=worst, tol=ARRAY_REL, h_max=h_max)


@pytest.mark.parametrize("name", ["T3", "T4"])
def test_AD_145a_lookup_one_pass(name, monkeypatch):
    """WP-08i Sec. 6.2 (D95; mom-assembly.md Sec. 5.5 step 7): one level (T3) and two levels
    (T4), pieces with different numbers of kept coefficients: one array with both ends of every
    piece, points inside every piece and rho = 0, in mixed order, against the scalar look-ups
    within ARRAY_REL times the largest |h_j| of the table's samples (one level: compared as
    rho |difference|, `==` f_zero at rho = 0; no bit identity, D53); `_clenshaw` runs once per
    array call. Guard: at every inner piece start the two pieces that meet there give values
    further apart than the tolerance, so a piece taken on the wrong side is seen."""
    c = case(name)
    t = c.table
    assert len({len(piece[2]) for piece in t.pieces}) > 1
    rng = random.Random(f"{SEED}-one-pass-{name}")
    rho = [0.0] + [end for piece in t.pieces for end in piece[:2]]
    rho += piece_points(t, rng, 5)
    rng.shuffle(rho)
    h_max = max(abs(s.h) for s in samples_of(c, t.rhos))
    tol = ARRAY_REL * h_max
    steps = [abs(tables._clenshaw(left[2], 1.0) - tables._clenshaw(right[2], -1.0))
             for left, right in zip(t.pieces, t.pieces[1:])]
    assert steps and min(steps) > tol
    calls = []
    clenshaw = tables._clenshaw

    def counting(coefficients, x):
        calls.append(np.shape(x))
        return clenshaw(coefficients, x)

    points = {"regular": rho, "value": [r for r in rho if r > 0.0 or not t.same_level]}
    arrays = {}
    with monkeypatch.context() as mp:
        mp.setattr(tables, "_clenshaw", counting)
        for form, pts in points.items():
            calls.clear()
            arrays[form] = getattr(t, f"{form}_array")(np.array(pts))
            assert len(calls) == 1, (form, calls)
    worst = 0.0
    for form, pts in points.items():
        assert arrays[form].shape == (len(pts),)
        for got, r in zip(arrays[form], pts):
            if t.same_level and r == 0.0:
                assert complex(got) == t.f_zero
                continue
            weight = r if t.same_level else 1.0
            err = weight * abs(complex(got) - getattr(t, form)(r))
            worst = max(worst, err / h_max)
            assert err <= tol, (name, form, r, err, tol)
    log("lookup_one_pass", name, worst_rel_hmax=worst, tol=ARRAY_REL, steps=steps,
        h_max=h_max, kept=[len(piece[2]) for piece in t.pieces])


@pytest.mark.parametrize("name", ["T3", "T4"])
def test_AD_145a_value_parts(name):
    """WP-08n Sec. 4.1 (D150, D95; mom-assembly.md Sec. 5.5 step 7): `_value_parts`, the kernel as
    two real arrays, for one level (T3) and two levels (T4). In every piece, its ends included, on
    an array of three axes: against the scalar `value` within ARRAY_REL times the largest |h_j| of
    the table's samples (one level: compared as rho |difference|); with the piece given `==` with
    the piece looked up, and `==` the same points in one array over all pieces. `_piece_of`: the
    piece for distances inside it, from its start on; none across an end, on the end of a piece (it
    belongs to the next one) and beyond rho_max; rho_max in the last piece. The errors of
    `value_array`, with its messages."""
    c = case(name)
    t = c.table
    count = len(t.pieces)
    assert count > 1 and len({len(piece[2]) for piece in t.pieces}) > 1
    rng = random.Random(f"{SEED}-value-parts-{name}")
    h_max = max(abs(s.h) for s in samples_of(c, t.rhos))
    worst = 0.0
    points, parts = [], []
    for i, (a, b, *_) in enumerate(t.pieces):
        first = 1.0e-9 * b if t.same_level and a == 0.0 else a
        last = b if i == count - 1 else math.nextafter(b, 0.0)
        inside = [a + (b - a) * rng.uniform(0.01, 0.99) for _ in range(10)]
        rho = np.array([first, last, *inside]).reshape(2, 3, 2)
        real, imag = t._value_parts(rho, i)
        assert real.shape == imag.shape == rho.shape and real.dtype == imag.dtype == float
        looked_up = t._value_parts(rho, None)
        assert np.array_equal(real, looked_up[0]) and np.array_equal(imag, looked_up[1]), i
        for r, re, im in zip(rho.flat, real.flat, imag.flat):
            err = (r if t.same_level else 1.0) * abs(complex(re, im) - t.value(float(r)))
            worst = max(worst, err / h_max)
            assert err <= ARRAY_REL * h_max, (name, i, r, err)
        points.append(rho.ravel())
        parts.append((real.ravel(), imag.ravel()))
        inner = a + 0.25 * (b - a), a + 0.75 * (b - a)
        beyond = b + 0.5 * (t.pieces[i + 1][1] - b) if i < count - 1 else 1.001 * b
        lo = np.array([inner[0], a, a, inner[0], inner[0]])
        hi = np.array([inner[1], inner[0], last, b, beyond])
        on_end = i if i == count - 1 else -1
        assert t._piece_of(lo, hi).tolist() == [i, i, i, on_end, -1], (name, i)
    assert t._piece_of(np.array([0.0]), np.array([t.rho_max])).tolist() == [-1]
    together = t._value_parts(np.concatenate(points), None)
    for part in range(2):
        assert np.array_equal(together[part], np.concatenate([one[part] for one in parts]))
    for bad in (math.nan, math.inf, -1.0e-6, 1.001 * t.rho_max, *([0.0] if t.same_level else [])):
        rho = np.array([0.5 * t.rho_max, bad])
        with pytest.raises(ValueError) as wanted:
            t.value_array(rho)
        for piece in (None, 0):
            with pytest.raises(ValueError) as found:
                t._value_parts(rho.reshape(2, 1), piece)
            assert str(found.value) == str(wanted.value)
    log("value_parts", name, worst_rel_hmax=worst, tol=ARRAY_REL, h_max=h_max, pieces=count)


# =================================================== the repeated integrals (AD-145c)


GL_REPEATED = 40
"""Gauss-Legendre points per piece of `repeated_reference`: exact for the polynomials of a piece
(degree <= n_max + 1 + 4 = 69)."""


def repeated_reference(t, rho):
    """Hat H_n(rho), n = 2 ... 5, from the definition rho^-n int_0^rho h(s) (rho - s)^(n-1)/(n-1)!
    ds by Gauss-Legendre on the pieces of the table's own look-up, h(s) = s `value_array`(s), s > 0
    (a polynomial on each piece: exact); rho = 0: h(0)/n! with h(0) the first piece's series at x
    = -1 for one level and 0 for two (mom-assembly.md Sec. 5.5 step 9). Returns (the four values,
    the largest |h| seen)."""
    if rho == 0.0:
        at_zero = (sum(c if k % 2 == 0 else -c for k, c in enumerate(t.pieces[0][2]))
                   if t.same_level else 0.0)
        return [at_zero / math.factorial(n) for n in range(2, 6)], abs(at_zero)
    x, w = np.polynomial.legendre.leggauss(GL_REPEATED)
    total = [0j] * 4
    h_max = 0.0
    for rho_a, rho_b, *_ in t.pieces:
        if rho_a >= rho:
            break
        width = min(rho_b, rho) - rho_a
        s = rho_a + width * (x + 1.0) / 2.0
        h = s * t.value_array(s)
        h_max = max(h_max, float(np.max(np.abs(h))))
        for n in range(2, 6):
            total[n - 2] += np.sum(width * w / 2.0 / rho * h * (1.0 - s / rho) ** (n - 1)
                                   ) / math.factorial(n - 1)
    return total, h_max


def check_repeated(test, name, t):
    """`repeated_integrals` of the table t against `repeated_reference` at 0, at 1e-3, 0.3 and
    0.9 of the first piece, at every piece border and the floats next to it on both sides, inside
    every piece and at rho_max, within REL_REPEATED of the largest |h| (AD-145c, AA-028a)."""
    rho_1 = t.pieces[0][1]
    rho = [0.0, 1.0e-3 * rho_1, 0.3 * rho_1, 0.9 * rho_1]
    for rho_a, rho_b, *_ in t.pieces:
        rho.append(rho_a + 0.37 * (rho_b - rho_a))
        rho.append(math.nextafter(rho_b, 0.0))
        rho.append(rho_b)
        if rho_b < t.rho_max:
            rho.append(math.nextafter(rho_b, math.inf))
    assert rho[-1] == t.rho_max
    got = t.repeated_integrals(np.array(rho))
    assert got.shape == (4, len(rho)) and got.dtype == complex
    refs = [repeated_reference(t, r) for r in rho]
    h_max = max(ref[1] for ref in refs)
    errors = [max(abs(complex(got[n, k]) - refs[k][0][n]) for n in range(4)) / h_max
              for k in range(len(rho))]
    log(test, name, worst=max(errors), at=rho[errors.index(max(errors))], tol=REL_REPEATED,
        h_max=h_max, pieces=len(t.pieces), points=len(rho))
    for r, err in zip(rho, errors):
        assert err <= REL_REPEATED, (name, r, err)


@pytest.mark.parametrize("name", ["T1", "T3", "SP", "SP-halved", "T4", "T5", "T6", "THIN"])
def test_AD_145c_repeated(name):
    """AD-145c: Hat H_2 ... Hat H_5 of one-level tables (T1: one piece; T3, SP; SP-halved: halved
    pieces), of two-level tables (T4, T5, T6; there h = rho K, not K) and of a 10 um layer on `pec`
    (THIN, 14 pieces) against the definition by quadrature on the table's look-up; at rho = 0 the
    limit h(0)/n!, h(0) the first piece's series at x = -1 (for one level not C_s/(2 pi))."""
    check_repeated("AD_145c_repeated", name, case(name).table)


def test_AD_145c_closed():
    """AD-145c: hand-made tables of three pieces with h = rho K in closed form (independent): one
    level h = 1 (Hat H_n = 1/n!) and h = rho (rho/(n + 1)!); two levels K = 1 (h = rho) and
    K = rho (h = rho^2: 2 rho^2/(n + 2)!). The linear series are longer on the last piece than on
    the others (the filling with zeros). Within REL_REPEATED of the largest |h|."""
    ends = (0.0, 0.3, 1.1, 2.0)

    def table(same_level, series):
        pieces = tuple((a, b, tuple(complex(c) for c in series(a, b)), 8, 0, 0.0, 1.0)
                       for a, b in zip(ends[:-1], ends[1:]))
        return dataclasses.replace(case("T3").table, same_level=same_level, pieces=pieces,
                                   starts=ends[:-1], rho_max=ends[-1])

    def constant(a, b):
        return (1.0,)

    def linear(a, b):
        return ((a + b) / 2.0, (b - a) / 2.0) if b < 1.5 else ((a + b) / 2.0, (b - a) / 2.0, 0.0)

    rho = np.array([0.0, 1.0e-4, 0.2, math.nextafter(0.3, 0.0), 0.3, 0.7, 1.1, 1.6, 2.0])
    f = math.factorial
    cases = {
        "one-1": (True, constant, lambda n: rho ** 0 / f(n), 1.0),
        "one-rho": (True, linear, lambda n: rho / f(n + 1), 2.0),
        "two-1": (False, constant, lambda n: rho / f(n + 1), 2.0),
        "two-rho": (False, linear, lambda n: 2.0 * rho**2 / f(n + 2), 4.0),
    }
    for name, (same_level, series, want, h_max) in cases.items():
        got = table(same_level, series).repeated_integrals(rho)
        errors = [float(np.max(np.abs(got[n - 2] - want(n)))) / h_max for n in range(2, 6)]
        log("AD_145c_closed", name, worst=max(errors), tol=REL_REPEATED)
        assert max(errors) <= REL_REPEATED, (name, errors)


def test_AD_145c_inputs():
    """`repeated_integrals` refuses what `regular_array` refuses (AD-145c; WP-08j-1 Sec. 4.1, 4a):
    not a 1-D array of real numbers, a nan, inf, negative value or one above rho_max; rho = 0 is
    accepted on every level and an empty array gives shape (4, 0)."""
    for name in ("T3", "T4"):
        t = case(name).table
        for bad in (0.1 * MM, [[0.1 * MM]], [1.0 * MM + 0j], ["a"], [math.nan], [math.inf],
                    [-1.0e-9], [0.0, math.nextafter(t.rho_max, math.inf)]):
            with pytest.raises(ValueError):
                t.repeated_integrals(np.array(bad))
        assert np.all(np.isfinite(t.repeated_integrals(np.array([0.0, t.rho_max]))))
        assert t.repeated_integrals(np.array([], dtype=float)).shape == (4, 0)


# ================================================================ l: symmetry


def check_symmetry(test, name, tab_mn, tab_nm, spec, omega, pts):
    """tab_mn.value against tab_nm.value: (acc_1 + acc_2) |K| with K the direct value of
    tab_mn."""
    worst = 0.0
    for rho in pts:
        res = direct(tab_mn, spec, omega, rho)
        diff = abs(tab_mn.value(rho) - tab_nm.value(rho))
        tol = (tab_mn.accuracy + tab_nm.accuracy) * abs(res.value)
        worst = max(worst, ratio(diff, tol))
        assert diff <= tol, (name, rho, diff, tol)
    log(test, name, worst_err_bound=worst, mn=report(tab_mn), nm=report(tab_nm))
    return worst


def test_AD_145a_symmetry():
    """T4 (0 | -0.4 mm) against T5 (-0.4 mm | 0) at 30 random points (mom-assembly.md Sec. 7
    "Symmetry" (i)): within (acc_4 + acc_5) |K|; the difference is expected to be 0 (one code
    path by reciprocity; probe1: the two orders identical), logged."""
    t4, t5 = case("T4").table, case("T5").table
    rng = random.Random(f"{SEED}-symmetry")
    pts = [t4.rho_max * (1.0 - rng.random()) for _ in range(30)]
    check_symmetry("symmetry", "T4-T5", t4, t5, SP, OMEGA1, pts)
    log("symmetry_summary", "T4-T5", same_pieces=t4.pieces == t5.pieces,
        max_diff=max(abs(t4.value(r) - t5.value(r)) for r in pts))


@slow
def test_AD_145a_symmetry_l3():
    """Sec. 6.2 l: L3 (0 | -0.508 mm) in both orders, K^Phi, tau_tab = 1e-6, rho_max = 20 mm:
    within (acc_1 + acc_2) |K| at 30 random points."""
    z_n = -0.508 * MM
    t_mn = tables.kernel_table("k_phi", make_stack(L3), OMEGA1, 0.0, z_n, 20.0 * MM,
                               tau_tab=1.0e-6)
    t_nm = tables.kernel_table("k_phi", make_stack(L3), OMEGA1, z_n, 0.0, 20.0 * MM,
                               tau_tab=1.0e-6)
    rng = random.Random(f"{SEED}-symmetry-l3")
    pts = [20.0 * MM * (1.0 - rng.random()) for _ in range(30)]
    check_symmetry("symmetry_l3", "L3", t_mn, t_nm, L3, OMEGA1, pts)
