"""Rung 6, WP-06e: the L-patch benchmark of M1989 (AD-p198) at 75 and 300 cells, mesh
refinement on a free-space strip, and the rung 6 repetition of the tail re-check D16
(AD-126, AA-052, AA-056; tests only).

Oracles and tolerances: WP-06e Sec. 6; `mom-assembly.md`
Sec. 7; ladder rung 6; D16, D44, D86, D101. k0 = omega sqrt(mu0 eps0) with `tl.MU_0`,
`tl.EPS_0` in every closed-form oracle (`mom_refs.k0_of`).

Benchmark (Sec. 4): L-patch a = b = 56 mm, c = d = 28 mm (the quadrant x, y >= 28 mm
removed), square cells of 5.6 mm (75 cells) or 2.8 mm (300 cells), on the benchmark stack
`test_mom.SP` (4.34 (1 - 0.02j), 0.8 mm on `pec`, air) at the level 0.8 mm. Tables by
`mom.mesh_kernels` at the defaults (tau_tab = 1e-6), C by `mom.z_matrix`, singular values by
`numpy.linalg.svd`. Locator (Q192 (ii)): the smallest singular value on the grid, its minimum
by a parabola through the three lowest grid points; for the third resonance the two smallest
singular values are followed from grid point to grid point by the overlap of their right
singular vectors (the larger overlap continues a mode), one parabola per mode.
|det C|^(1/N) (from `slogdet`) is logged at each point and its minimum reported, never
asserted. The lambda_g/10 report of D100 on the 75-cell grid above 2.5696 GHz is expected
and logged (Sec. 4).

Grid points run in parallel processes (Sec. 4, Q192): one `ProcessPoolExecutor` per test,
start method `spawn`, BLAS threads 1 in the workers' environment, max_workers = the number of
points (at most `os.cpu_count()`); each worker builds its own tables. The locator runs in the
test process.

Flags: the 75-cell tests, the strip test and the D16 tests run only with
PYMOM_SLOW_TAIL_REFS=1 (`make slow-refs`); the 300-cell tests only with
PYMOM_BENCHMARK_300=1 (`make benchmark-300`, `pytest -n 0`). `test_AD_126_locator` (a
synthetic self-test of the locator, no table) runs always. Every check prints
"R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import concurrent.futures
import contextlib
import functools
import math
import multiprocessing
import os
import pathlib
import sys
import time

import mom_refs as R
import numpy as np
import pytest
import test_mom as M

_RUNG5 = str(pathlib.Path(__file__).resolve().parent.parent / "rung5")
if _RUNG5 not in sys.path:
    sys.path.insert(0, _RUNG5)

import tail_refs  # noqa: E402  (tests/rung4, on the path by tests/conftest.py)
import test_greens as G  # noqa: E402  (rung 5: HALVED_T of D16 and `ratio`, imported)

from pymom import greens, kernels, mom  # noqa: E402

BENCH_TOL = 0.02
"""Benchmark tolerance against M1989 (ladder rung 6): |f / f_M1989 - 1| <= BENCH_TOL.

Decision: D44
"""
REGRESSION_REL = 1.0e-3
"""Regression of the resonances against pymom's own values of WP-06d Sec. 10, relative
(Q192 (iv)).

Decision: D101
"""
RATIO_LOW = 1.5
"""Strip refinement: the ratio of successive differences must be >= RATIO_LOW (Q192 (v)).

Decision: D101
"""
RATIO_HIGH = 3.0
"""Strip refinement: the ratio of successive differences must be <= RATIO_HIGH (Q192 (v)).

Decision: D101
"""

MM = M.MM
MHZ = 1.0e6
GHZ = 1.0e9
SP, Z_SP, VAC = M.SP, M.Z_SP, M.VAC
log = M.log

SLOW_REFS = os.environ.get("PYMOM_SLOW_TAIL_REFS") == "1"
BENCH_300 = os.environ.get("PYMOM_BENCHMARK_300") == "1"
slow = pytest.mark.skipif(not SLOW_REFS, reason="L-patch 75 cells, strip, D16 re-check: tens "
                          "of minutes; run only with PYMOM_SLOW_TAIL_REFS=1 (make slow-refs)")
bench300 = pytest.mark.skipif(not BENCH_300, reason="L-patch 300 cells, about 11 h of CPU: run "
                              "only with PYMOM_BENCHMARK_300=1 (make benchmark-300)")


def _grid(lo_mhz, hi_mhz, step_mhz=5):
    """Frequencies lo ... hi (inclusive) in integer MHz steps, in Hz."""
    return tuple(f * MHZ for f in range(lo_mhz, hi_mhz + 1, step_mhz))


GRIDS_75 = {1: _grid(995, 1020), 2: _grid(1535, 1560), 3: _grid(2555, 2600)}
"""Frequency grids of the 75-cell tests, 5 MHz steps (WP-06e Sec. 6; Q192 (ii)).

Decision: D44
"""
GRIDS_300 = {1: _grid(1000, 1020), 2: _grid(1535, 1550), 3: _grid(2545, 2565)}
"""Frequency grids of the 300-cell tests, those of WP-06d Sec. 10 (WP-06e Sec. 6).

Decision: D44
"""
M1989 = {1: 0.998 * GHZ, 2: 1.555 * GHZ, 3: 2.536 * GHZ}
"""M1989 resonances (AD-p198; mom-assembly.md Sec. 7)."""
REGRESSION_75 = {1: (1.00722 * GHZ,), 2: (1.54686 * GHZ,), 3: (2.574 * GHZ, 2.580 * GHZ)}
"""pymom's 75-cell resonances of WP-06d Sec. 10 (the two modes of the third, ascending)."""
REGRESSION_300 = {1: (1.01089 * GHZ,), 2: (1.54295 * GHZ,),
                  3: (2.55107 * GHZ, 2.55751 * GHZ)}
"""pymom's 300-cell resonances of WP-06d Sec. 10 (the two modes of the third, ascending)."""

STRIP_LENGTH = 150.0 * MM
STRIP_WIDTH = 2.0 * MM
STRIP_CELLS = (10, 20, 40)
STRIP_GRID = _grid(920, 940)
"""Strip test: five points around 0.93 GHz, 5 MHz steps (WP-06e Sec. 6: "a 5-point grid and
parabola around 0.93 GHz"; spans the WP-06d Sec. 10 minima 930.22 ... 935.16 MHz).

Decision: D101
"""
STRIP_PROTOTYPE = {10: 935.16 * MHZ, 20: 931.85 * MHZ, 40: 930.22 * MHZ}
"""WP-06d Sec. 10 strip values (golden-section search to 0.1 MHz): logged, not asserted."""

D16_FREQS = (1.0 * GHZ, 2.5 * GHZ)
"""D16 re-check frequencies (WP-06e Sec. 6)."""
_SPECTRAL = {"g_a_xx": kernels.g_a_vv_spectral, "k_phi": kernels.k_phi_spectral}
_REGULAR = {"g_a_xx": "regular_g_a_xx", "k_phi": "regular_k_phi"}

_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


# =========================================================================== geometry


def lpatch_mesh(cells_per_side):
    """The L-patch (a = b = 56 mm, the quadrant x, y >= 28 mm removed) of square cells, n =
    cells_per_side cells along a side (10: 75 cells of 5.6 mm; 20: 300 cells of 2.8 mm), at
    the level Z_SP. Each coordinate is i * (56 mm / n), so neighbouring cells share their
    side exactly."""
    n = cells_per_side
    side = 56.0 * MM / n
    half = n // 2
    cells = [(ix * side, iy * side, (ix + 1) * side, (iy + 1) * side, Z_SP)
             for iy in range(n) for ix in range(n) if not (ix >= half and iy >= half)]
    return mom.Mesh(cells)


def strip_mesh(n):
    """The strip 150 x 2 mm, one cell wide, n cells along x, at z = 0 in VAC."""
    dx = STRIP_LENGTH / n
    return mom.Mesh([(i * dx, 0.0, (i + 1) * dx, STRIP_WIDTH, 0.0) for i in range(n)])


# ==================================================================== worker processes


def _spectrum(matrix):
    """The singular values (ascending, the four smallest), the right singular vectors of the
    two smallest, and |det C|^(1/N) from `slogdet`."""
    _, s, vh = np.linalg.svd(matrix)
    n = matrix.shape[0]
    _, logabsdet = np.linalg.slogdet(matrix)
    return {"sigma": [float(x) for x in s[::-1][:4]],
            "v": [vh[-1].conj().copy(), vh[-2].conj().copy()],
            "det_root": math.exp(logabsdet / n), "cond2": float(s[0] / s[-1]), "n": n}


def lpatch_point(cells_per_side, freq):
    """One grid point of the L-patch (run in a worker process): tables, C, its spectrum."""
    omega = 2.0 * math.pi * freq
    mesh = lpatch_mesh(cells_per_side)
    t0 = time.perf_counter()
    tabs = mom.mesh_kernels(mesh, SP, omega)
    t1 = time.perf_counter()
    res = mom.z_matrix(mesh, tabs, SP, omega, engine="python")
    t2 = time.perf_counter()
    out = _spectrum(res.matrix)
    out.update(freq=freq, tables_s=t1 - t0, fill_s=t2 - t1, near=res.near_pairs,
               far=res.far_pairs, reported=list(res.reported),
               nodes={key[0]: tab.nodes for key, tab in tabs.items()},
               accuracy={key[0]: tab.accuracy for key, tab in tabs.items()})
    return out


def strip_point(n, freq):
    """One grid point of the strip (run in a worker process): C with the closed-form kernel
    objects of `mom_refs` (vacuum), its spectrum."""
    omega = 2.0 * math.pi * freq
    mesh = strip_mesh(n)
    t0 = time.perf_counter()
    res = mom.z_matrix(mesh, M.vac_kernels(R.k0_of(omega)), VAC, omega, engine="python")
    out = _spectrum(res.matrix)
    out.update(freq=freq, n_cells=n, fill_s=time.perf_counter() - t0,
               reported=list(res.reported))
    return out


@contextlib.contextmanager
def _one_blas_thread():
    """BLAS threads 1 in the environment the spawned workers inherit; restored afterwards."""
    old = {k: os.environ.get(k) for k in _BLAS_VARS}
    for k in _BLAS_VARS:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_points(function, jobs):
    """function(*job) for every job, one process per job (at most os.cpu_count() at once),
    start method `spawn`, BLAS threads 1; the results in the order of `jobs`."""
    workers = min(len(jobs), os.cpu_count() or 1)
    with _one_blas_thread():
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(function, *job) for job in jobs]
            return [f.result() for f in futures]


# ============================================================================ locator


def parabola_min(xs, ys):
    """The minimum of the parabola through the three lowest points (x, y) (Q192 (ii)).
    Returns (x_min, y_min, info): info names the three points, whether they are adjacent on
    the grid and whether one is an end of the grid."""
    order = sorted(range(len(xs)), key=lambda k: ys[k])[:3]
    idx = sorted(order)
    (x0, x1, x2), (y0, y1, y2) = [xs[k] for k in idx], [ys[k] for k in idx]
    d01 = (y1 - y0) / (x1 - x0)
    d12 = (y2 - y1) / (x2 - x1)
    curv = (d12 - d01) / (x2 - x0)  # Newton form: y = y0 + d01 (x - x0) + curv (x - x0)(x - x1)
    x_min = (x0 + x1) / 2.0 - d01 / (2.0 * curv)
    y_min = y0 + d01 * (x_min - x0) + curv * (x_min - x0) * (x_min - x1)
    info = {"points": idx, "adjacent": idx[2] - idx[0] == 2,
            "edge": idx[0] == 0 or idx[2] == len(xs) - 1, "curvature": curv}
    return x_min, y_min, info


def track_modes(points):
    """The two smallest singular values followed from grid point to grid point (points in
    ascending frequency): at each step a mode continues with the candidate whose right
    singular vector has the larger overlap |v_prev^H v| with the mode's previous vector, the
    other mode with the other candidate. Returns (sigma of mode 0, sigma of mode 1, the
    overlaps (|<a, cand 0>|, |<a, cand 1>|) of mode 0 at each step)."""
    first = points[0]
    sig = [[first["sigma"][0]], [first["sigma"][1]]]
    vec = [first["v"][0], first["v"][1]]
    overlaps = []
    for p in points[1:]:
        o0 = abs(np.vdot(vec[0], p["v"][0]))
        o1 = abs(np.vdot(vec[0], p["v"][1]))
        overlaps.append((float(o0), float(o1)))
        pick = 0 if o0 >= o1 else 1
        sig[0].append(p["sigma"][pick])
        sig[1].append(p["sigma"][1 - pick])
        vec = [p["v"][pick], p["v"][1 - pick]]
    return sig[0], sig[1], overlaps


# ================================================================== locator self-test


def test_AD_126_locator():
    """Self-test of the locator (no table, no flag): the parabola recovers the vertex of a
    synthetic parabola sampled on a 5 MHz grid (exact to rounding, also off-centre), and the
    tracking follows two crossing synthetic modes whose singular vectors stay fixed."""
    xs = list(_grid(2555, 2600))
    for f0 in (2571.3 * MHZ, 2557.0 * MHZ):
        ys = [1e-3 + 4e-18 * (x - f0) ** 2 for x in xs]
        x_min, y_min, info = parabola_min(xs, ys)
        assert info["adjacent"], info
        assert abs(x_min - f0) <= 1e-9 * f0, (x_min, f0)
        assert abs(y_min - 1e-3) <= 1e-12, y_min
    # two modes, minima at 2.570 and 2.580 GHz, crossing; vectors e_0 and e_1 (phase rotated)
    rng = np.random.default_rng(20261203)
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6)))
    pts = []
    for k, x in enumerate(xs):
        sa = 1e-3 + 4e-18 * (x - 2570 * MHZ) ** 2
        sb = 1.2e-3 + 4e-18 * (x - 2580 * MHZ) ** 2
        va, vb = q[:, 0] * np.exp(0.3j * k), q[:, 1] * np.exp(-0.2j * k)
        pairs = sorted([(sa, va), (sb, vb)], key=lambda t: t[0])
        pts.append({"sigma": [pairs[0][0], pairs[1][0]], "v": [pairs[0][1], pairs[1][1]]})
    s0, s1, overlaps = track_modes(pts)
    assert all(max(o) > 0.999 and min(o) < 1e-12 for o in overlaps), overlaps
    got = sorted(parabola_min(xs, s)[0] for s in (s0, s1))
    assert abs(got[0] - 2570 * MHZ) <= 1e-3 and abs(got[1] - 2580 * MHZ) <= 1e-3, got
    # the envelope alone gives one minimum only: the lower mode
    env = [p["sigma"][0] for p in pts]
    assert abs(parabola_min(xs, env)[0] - 2570 * MHZ) <= 1e-3


# ================================================================== L-patch benchmark


def lpatch_check(test, cells_per_side, grids, regression, resonance):
    """One resonance of the L-patch: the grid points in parallel, then the locator; asserts
    D44 against M1989 (resonance 3: either mode) and the regression at REGRESSION_REL."""
    grid = grids[resonance]
    t0 = time.perf_counter()
    points = run_points(lpatch_point, [(cells_per_side, f) for f in grid])
    wall = time.perf_counter() - t0
    cells = len(lpatch_mesh(cells_per_side).cells)
    case = f"{cells} cells, resonance {resonance}"
    for p in points:
        log(test, case, f_ghz=p["freq"] / GHZ, sigma=p["sigma"], det_root=p["det_root"],
            cond2=p["cond2"], n=p["n"], tables_s=p["tables_s"], fill_s=p["fill_s"],
            near=p["near"], far=p["far"], nodes=p["nodes"], accuracy=p["accuracy"],
            reported=p["reported"])
    freqs = [p["freq"] for p in points]
    det = [p["det_root"] for p in points]
    k_det = min(range(len(det)), key=lambda k: det[k])
    det_min = parabola_min(freqs, det)
    env = parabola_min(freqs, [p["sigma"][0] for p in points])
    found = {"envelope": env[0]}
    if resonance == 3:
        s0, s1, overlaps = track_modes(points)
        m0, m1 = parabola_min(freqs, s0), parabola_min(freqs, s1)
        modes = sorted([m0, m1], key=lambda m: m[0])
        found["mode_low"], found["mode_high"] = modes[0][0], modes[1][0]
        log(test, case, overlaps=overlaps, mode_low_info=modes[0][2],
            mode_high_info=modes[1][2])
        checked = (modes[0][0], modes[1][0])
    else:
        checked = (env[0],)
    dev_m = {k: v / M1989[resonance] - 1.0 for k, v in found.items()}
    dev_reg = [f / r - 1.0 for f, r in zip(checked, regression[resonance])]
    extra = {}
    if cells_per_side == 20:
        extra["shift_from_75_regression"] = [f / r - 1.0 for f, r in
                                             zip(checked, REGRESSION_75[resonance])]
    log(test, case, found_ghz={k: v / GHZ for k, v in found.items()}, envelope_info=env[2],
        dev_m1989=dev_m, dev_regression=dev_reg, det_root_grid_min_ghz=freqs[k_det] / GHZ,
        det_root_parabola_min_ghz=det_min[0] / GHZ, det_root_info=det_min[2], wall_s=wall,
        **extra)
    assert all(math.isfinite(v) for v in found.values()), (case, found)
    best = min(abs(f / M1989[resonance] - 1.0) for f in checked)
    assert best <= BENCH_TOL, (case, [f / GHZ for f in checked], best)
    assert all(abs(d) <= REGRESSION_REL for d in dev_reg), (case, dev_reg)


@slow
@pytest.mark.parametrize("resonance", (1, 2, 3))
def test_AD_126_lpatch_75(resonance):
    """M1989 L-patch, 75 cells (WP-06e Sec. 6): resonances 1, 2 from the envelope, both modes
    of 3; 2 % against M1989 (D44, either mode of the third, Q192) and the WP-06d Sec. 10
    numbers at rel 1e-3 (Q192 (iv)). The lambda_g/10 report above 2.5696 GHz is logged."""
    lpatch_check("test_AD_126_lpatch_75", 10, GRIDS_75, REGRESSION_75, resonance)


@bench300
@pytest.mark.parametrize("resonance", (1, 2, 3))
def test_AD_126_lpatch_300(resonance):
    """As `test_AD_126_lpatch_75` with 300 cells (grids of WP-06d Sec. 10); the shift from
    the 75-cell values is logged, not asserted."""
    lpatch_check("test_AD_126_lpatch_300", 20, GRIDS_300, REGRESSION_300, resonance)


# ================================================================ strip convergence


@slow
def test_AD_126_strip_convergence():
    """Free-space strip 150 x 2 mm, n = 10, 20, 40 cells (VAC, `mom_refs.ClosedFormKernel`):
    the minimum of the smallest singular value by STRIP_GRID and a parabola; the differences
    of successive n shrink and their ratio lies in [1.5, 3] (D101). Richardson limit logged."""
    t0 = time.perf_counter()
    jobs = [(n, f) for n in STRIP_CELLS for f in STRIP_GRID]
    points = run_points(strip_point, jobs)
    wall = time.perf_counter() - t0
    found = {}
    for n in STRIP_CELLS:
        pts = [p for p in points if p["n_cells"] == n]
        freqs = [p["freq"] for p in pts]
        sig = [p["sigma"][0] for p in pts]
        x_min, y_min, info = parabola_min(freqs, sig)
        found[n] = x_min
        log("test_AD_126_strip_convergence", f"n={n}", sigma=sig, f_mhz=x_min / MHZ,
            sigma_min=y_min, info=info, prototype_mhz=STRIP_PROTOTYPE[n] / MHZ,
            fill_s=[p["fill_s"] for p in pts], reported=pts[0]["reported"])
    d1 = found[10] - found[20]
    d2 = found[20] - found[40]
    ratio = d1 / d2
    order = math.log2(ratio) if ratio > 0 else math.nan
    limit = found[40] - d2 / (ratio - 1.0)
    log("test_AD_126_strip_convergence", "summary", d1_mhz=d1 / MHZ, d2_mhz=d2 / MHZ,
        ratio=ratio, order=order, richardson_mhz=limit / MHZ, wall_s=wall)
    assert abs(d2) < abs(d1), (d1, d2)
    assert RATIO_LOW <= ratio <= RATIO_HIGH, ratio


# ===================================================== D16 re-check with the fill's rho


@functools.lru_cache(maxsize=None)
def fill_tables(freq):
    """The tables of the 75-cell benchmark at freq (`mom.mesh_kernels`, defaults), and for
    each kind (the smallest rho > 0 among the table nodes, rho_max). The nodes are the rho the
    table sampled (`rhos`, since WP-08g)."""
    omega = 2.0 * math.pi * freq
    t0 = time.perf_counter()
    tabs = mom.mesh_kernels(lpatch_mesh(10), SP, omega)
    out = {}
    for (kind, _, _), tab in tabs.items():
        nodes = tab.rhos
        out[kind] = (min(r for r in nodes if r > 0.0), tab.rho_max)
    log("build", f"benchmark tables {freq / GHZ:g} GHz", wall_s=time.perf_counter() - t0,
        rho=out)
    return out


@functools.lru_cache(maxsize=None)
def fill_call(kind, freq, rho):
    """The s0 call a benchmark table makes at rho: regular part, zeta = 0 with C_s."""
    omega = 2.0 * math.pi * freq
    return getattr(greens, _REGULAR[kind])(SP, omega, rho, Z_SP)


def _f_regular(kind, omega, c_s):
    """The integrand factor the s0 call integrates: f~ - C_s/k_rho (driver step 2a)."""
    spec = _SPECTRAL[kind]
    return lambda krho: spec(SP, omega, krho, Z_SP, Z_SP) - c_s / krho


def _k_s(omega):
    """k_s = k0 n_max (driver step 2; isotropic layers: n_max^2 = max Re(eps mu))."""
    return R.k0_of(omega) * math.sqrt(max((lay.eps_t * lay.mu_t).real for lay in SP.layers))


def _d16_cases(freq, kind):
    small, rho_max = fill_tables(freq)[kind]
    return (("smallest", small), ("rho_max", rho_max))


def _record(test, case, res, rho, omega, **extra):
    log(test, case, k0rho=R.k0_of(omega) * rho, rho=rho, K=res.tail.last_index,
        mode=res.tail.mode, retried=res.retried, stagnated=res.path.stagnated,
        kappa=res.kappa, E_S=res.error, E_t=res.tail.error, **extra)


def fill_halved_check(test, kind, freq):
    """Sec. 8.3 (i) on the fill's calls, as rung 5 `halved_check`: every tail piece against
    32-point panels with c_z = 2, each halved; summed difference <= HALVED_T T (D16)."""
    omega = 2.0 * math.pi * freq
    k_s = _k_s(omega)
    for label, rho in _d16_cases(freq, kind):
        res = fill_call(kind, freq, rho)
        f = _f_regular(kind, omega, res.c_s)
        t = res.tail
        assert t.mode != "direct" and rho > 0.0, (t.mode, rho)  # zeta = 0, rho > 0
        bp = t.break_points
        ivals = [(res.a, bp[0])] + list(zip(bp[:-1], bp[1:]))
        parts = [t.bridge] + [s - p for s, p in
                              zip(t.partial_sums, (t.bridge,) + t.partial_sums[:-1])]
        diff = 0.0
        for (lo, hi), part in zip(ivals, parts):
            diff += abs(part - tail_refs.halved_panel_integral(f, rho, lo, hi, k_s, 0.0))
        _record(test, f"{kind}-{freq / GHZ:g}GHz-{label}", res, rho, omega,
                diff_t=G.ratio(diff, t.scale), err_tol=G.ratio(diff, G.HALVED_T * t.scale))
        assert diff <= G.HALVED_T * t.scale, (kind, freq, label, diff / t.scale)


def fill_reference_check(test, kind, freq):
    """Sec. 8.3 (ii) on the fill's calls, as rung 5 `tail_reference_check` for zeta = 0
    (D86): the tail of f~ - C_s/k_rho against `tail_refs.zeta0_reference`. With C = C_s
    (spectral-kernels.md Sec. 6.2, `greens._static_constant`) the reference's rest
    integral of (f~ - C/xi) J_0 xi is that tail; its closed part C/k_rho belongs to K_s, which
    the regular part leaves out, so the reference is called on f~ - C_s/k_rho with C = 0.
    True error <= E_t."""
    omega = 2.0 * math.pi * freq
    for label, rho in _d16_cases(freq, kind):
        res = fill_call(kind, freq, rho)
        f = _f_regular(kind, omega, res.c_s)
        ref = tail_refs.zeta0_reference(f, 0.0, rho, res.a)
        err = abs(res.tail.integral - ref)
        _record(test, f"{kind}-{freq / GHZ:g}GHz-{label}", res, rho, omega, err=err,
                err_tol=G.ratio(err, res.tail.error), err_t=G.ratio(err, res.tail.scale))
        assert err <= res.tail.error, (kind, freq, label, err, res.tail.error)


_FREQ_IDS = [f"{f / GHZ:g}GHz" for f in D16_FREQS]


@slow
@pytest.mark.parametrize("freq", D16_FREQS, ids=_FREQ_IDS)
def test_AA_052_fill_tail_halved(freq):
    """G^A_xx regular part at the smallest table node rho > 0 and at rho_max of the 75-cell
    benchmark tables: halved-panel check of driver Sec. 8.3 (i), <= 1e-10 T (D16)."""
    fill_halved_check("test_AA_052_fill_tail_halved", "g_a_xx", freq)


@slow
@pytest.mark.parametrize("freq", D16_FREQS, ids=_FREQ_IDS)
def test_AA_056_fill_tail_halved(freq):
    """As `test_AA_052_fill_tail_halved` for K^Phi."""
    fill_halved_check("test_AA_056_fill_tail_halved", "k_phi", freq)


@slow
@pytest.mark.parametrize("freq", D16_FREQS, ids=_FREQ_IDS)
def test_AA_052_fill_tail_reference(freq):
    """G^A_xx regular part, the same calls, against the zeta = 0 reference of driver Sec. 8.3
    (ii) (D86): true error <= E_t."""
    fill_reference_check("test_AA_052_fill_tail_reference", "g_a_xx", freq)


@slow
@pytest.mark.parametrize("freq", D16_FREQS, ids=_FREQ_IDS)
def test_AA_056_fill_tail_reference(freq):
    """As `test_AA_052_fill_tail_reference` for K^Phi."""
    fill_reference_check("test_AA_056_fill_tail_reference", "k_phi", freq)
