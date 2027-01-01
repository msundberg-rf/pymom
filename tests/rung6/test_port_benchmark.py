"""Rung 6, WP-07b-bench: the L-patch port impedances of `port-excitation.md` Sec. 6 (75 cells,
probes A, B, C), their mirror symmetry, the resonances seen from the ports against the WP-06e
locator, the amplification of Sec. 4.4, and the 75 -> 300-cell refinement at a fixed feed area
as a report (AD-153; tests only).

Oracles and tolerances: WP-07b Sec. 5. Values from
`port-excitation.md` Sec. 6 ("reproduced by the review with independent code: every number
above to the digits given"); the tolerance of a printed value is half a unit of its last
printed digit. Mirror symmetry at REL_153 (the rounding tolerance of AD-153, Q211). Resonances
against `test_benchmark.REGRESSION_75` at `test_benchmark.REGRESSION_REL` (D101).

Case (Sec. 4): the L-patch of `test_benchmark.lpatch_mesh` (10 cells per side: 75 cells of
5.6 mm; 20: 300 cells of 2.8 mm) on the benchmark stack `test_mom.SP` at the level Z_SP,
probes A (8.4, 47.6) mm, B (47.6, 8.4) mm, C (2.8, 2.8) mm, `FilamentPort(x, y, Z_SP, 0.0,
s=feed_side)` (port order A, B, C). Default settings throughout: `mom.mesh_kernels`,
`mom.z_matrix`, `ports.port_kernels`, `ports.port_impedance`.

The 75-cell points (100 MHz and the `GRIDS_75` of WP-06e, 23 frequencies) are computed once
per pytest session by `test_benchmark.run_points` (one process per frequency) and shared by
T1-T5 through a pickle in the session's base temporary directory, guarded by a file lock so
that under `pytest -n auto` only one xdist worker computes them.

Flags: T1-T5 run only with PYMOM_SLOW_TAIL_REFS=1 (`make slow-refs`); T6 only with
PYMOM_BENCHMARK_300=1 (`make benchmark-300`). Every test prints its numbers as
"R6LOG {json}" (run with -s, or -rP for passed tests), whether it passes or not.
"""

import fcntl
import math
import pickle
import time

import numpy as np
import pytest
import test_benchmark as B
import test_mom as M
from test_port_impedance import REL_153

from pymom import mom, ports

MM = M.MM
MHZ = B.MHZ
GHZ = B.GHZ
SP, Z_SP = M.SP, M.Z_SP
log = M.log
slow, bench300 = B.slow, B.bench300

PROBES = {"A": (8.4 * MM, 47.6 * MM), "B": (47.6 * MM, 8.4 * MM), "C": (2.8 * MM, 2.8 * MM)}
"""Probe positions of `port-excitation.md` Sec. 6 (cell centres of the 75-cell mesh); the
port index follows this order: A = 0, B = 1, C = 2."""
IA, IB, IC = 0, 1, 2

LOW_FREQ = 100 * MHZ
"""T1 frequency (Sec. 6: 100 MHz)."""
TOL_LOW = 0.0005
"""T1 tolerance, Ohm: half a unit of the last printed digit of 0.264 - 13.706j and +0.672j
(WP-07b-bench Sec. 5)."""
Z_AB_LOW = 0.264 - 13.706j
"""Z_AB at 100 MHz, Ohm (Sec. 6)."""
Z_AA_MINUS_AB_LOW = 0.672
"""Im (Z_AA - Z_AB) at 100 MHz, Ohm (Sec. 6: +0.672j)."""

TOL_VALUES = 0.05
"""T2 tolerance, Ohm: half a unit of the last printed digit (WP-07b-bench Sec. 5)."""
VALUES = ((1010, "AA", 124.8), (1550, "CC", 183.6), (2570, "CC", 50.7), (2570, "AA", 29.2))
"""T2: (frequency in MHz, port pair, Re Z in Ohm) of Sec. 6; 2.57-2.58 GHz read as 2.570 GHz
(WP-07b-bench Sec. 5 and 10)."""

PEAK_PORTS = {1: ("AA",), 2: ("CC",), 3: ("AA", "CC")}
"""T4: the port pairs whose Re Z maximum is checked against REGRESSION_75, per resonance."""
PEAK_LOGGED = {1: ("CC",), 2: ("AA",), 3: ()}
"""T4: further port pairs whose Re Z maximum is logged only (C at resonance 1: review F10;
A at resonance 2: Sec. 6 "Re Z_AA 33 Ohm there")."""
C_MODE1_BOUND = 1.0
"""T4: Re Z_CC at resonance 1 is expected <= 1 Ohm (review F10); logged, not asserted."""

T6_FREQS = (100 * MHZ, 500 * MHZ, 1200 * MHZ, 2200 * MHZ)
"""T6 frequencies (WP-07b-bench Sec. 5; Sec. 4.4 of port-excitation.md)."""
FEED_SIDE_300 = 5.6 * MM
"""T6: s of the 300-cell ports, the feed area of one 75-cell cell (2 x 2 cells, D61)."""
REFINE_STATEMENT = 0.15
"""T6: Sec. 4.4 "changes Z_AA by <= 0.15 Ohm off resonance", Ohm; logged next to |dZ_AA|, not
asserted (Q213)."""

_PAIRS = {"AA": (IA, IA), "BB": (IB, IB), "CC": (IC, IC), "AB": (IA, IB), "AC": (IA, IC),
          "BC": (IB, IC)}


# ==================================================================== worker processes


def lpatch_port_point(cells_per_side, freq, feed_side):
    """One frequency of the L-patch with the probes A, B, C (run in a worker process): tables,
    C, port tables and Z at the default settings. Returns Z, the amplification and asymmetry
    of `port_impedance`, and the times."""
    omega = 2.0 * math.pi * freq
    mesh = B.lpatch_mesh(cells_per_side)
    port_list = [ports.FilamentPort(x, y, Z_SP, 0.0, s=feed_side) for x, y in PROBES.values()]
    t0 = time.perf_counter()
    kernels = mom.mesh_kernels(mesh, SP, omega)
    t1 = time.perf_counter()
    matrix = mom.z_matrix(mesh, kernels, SP, omega, engine="python")
    t2 = time.perf_counter()
    port_tables = ports.port_kernels(mesh, port_list, kernels, SP, omega)
    t3 = time.perf_counter()
    res = ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, SP, omega,
                               engine="python")
    t4 = time.perf_counter()
    return {"freq": freq, "cells_per_side": cells_per_side, "n_cells": len(mesh.cells),
            "feed_side": feed_side, "z": np.array(res.z), "z_dir_jj": list(res.z_dir_jj),
            "amplification": list(res.amplification), "asymmetry": float(res.asymmetry),
            "feed_area": list(res.feed_area), "reported": list(res.reported),
            "times": {"tables": t1 - t0, "fill": t2 - t1, "port_tables": t3 - t2,
                      "z": t4 - t3}}


def _mhz(freq):
    """Integer MHz key of a grid frequency."""
    return int(round(freq / MHZ))


def _compute_75():
    """The 23 frequencies of T1-T5 (75 cells, s None) in parallel; dict MHz -> point, and the
    wall time."""
    freqs = sorted({LOW_FREQ, *(f for grid in B.GRIDS_75.values() for f in grid)})
    t0 = time.perf_counter()
    points = B.run_points(lpatch_port_point, [(10, f, None) for f in freqs])
    wall = time.perf_counter() - t0
    return {"points": {_mhz(p["freq"]): p for p in points}, "wall_s": wall}


@pytest.fixture(scope="session")
def lpatch_75(tmp_path_factory, worker_id):
    """The 75-cell points, computed once per pytest session (shared by the xdist workers
    through a pickle in the common base temporary directory, under a file lock)."""
    root = tmp_path_factory.getbasetemp()
    if worker_id != "master":
        root = root.parent
    path = root / "wp07b_bench_75.pkl"
    with open(root / "wp07b_bench_75.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if path.exists():
                with open(path, "rb") as fh:
                    return pickle.load(fh)
            data = _compute_75()
            with open(path, "wb") as fh:
                pickle.dump(data, fh)
            log("WP-07b-bench", "75-cell points computed", n_points=len(data["points"]),
                wall_s=data["wall_s"])
            return data
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _z(point, pair):
    """Z of a port pair ("AA", "AB", ...) at a point."""
    j, k = _PAIRS[pair]
    return complex(point["z"][j, k])


def _grid_points(data, resonance):
    """The points of GRIDS_75[resonance], ascending frequency."""
    return [data["points"][_mhz(f)] for f in B.GRIDS_75[resonance]]


def _t4_points(data):
    """Every point of T4 (the three GRIDS_75), ascending frequency."""
    return [p for r in (1, 2, 3) for p in _grid_points(data, r)]


def peak(freqs, values):
    """The maximum of the parabola through the largest grid value and its two neighbours (at
    an end of the grid: the three end points), by `test_benchmark.parabola_min` on -values.
    Returns (x_max, y_max, info)."""
    n = len(values)
    k = max(range(n), key=lambda i: values[i])
    lo = min(max(k - 1, 0), n - 3)
    x, y, info = B.parabola_min(freqs[lo:lo + 3], [-v for v in values[lo:lo + 3]])
    info = dict(info, grid_max_index=k, grid_max_at_end=k in (0, n - 1))
    return x, -y, info


# =================================================================================== T1


@slow
def test_AD_153_lpatch_low_frequency(lpatch_75):
    """T1, 75 cells, s None, 100 MHz: Z_AB = 0.264 - 13.706j Ohm (Re and Im each within
    0.0005 Ohm); Z_AA - Z_AB = +0.672j Ohm (Im within 0.0005 Ohm, |Re| <= 0.0005 Ohm)."""
    p = lpatch_75["points"][_mhz(LOW_FREQ)]
    z_ab = _z(p, "AB")
    diff = _z(p, "AA") - z_ab
    err = {"re_ab": abs(z_ab.real - Z_AB_LOW.real), "im_ab": abs(z_ab.imag - Z_AB_LOW.imag),
           "im_diff": abs(diff.imag - Z_AA_MINUS_AB_LOW), "re_diff": abs(diff.real)}
    log("test_AD_153_lpatch_low_frequency", "75 cells, 100 MHz", z_ab=z_ab, z_aa_minus_ab=diff,
        ref_ab=Z_AB_LOW, ref_diff_im=Z_AA_MINUS_AB_LOW, err=err, tol=TOL_LOW,
        times=p["times"])
    assert all(e <= TOL_LOW for e in err.values()), (z_ab, diff, err)


# =================================================================================== T2


@slow
def test_AD_153_lpatch_values(lpatch_75):
    """T2, 75 cells, s None: Re Z_AA = 124.8 Ohm at 1.010 GHz, Re Z_CC = 183.6 Ohm at
    1.550 GHz, Re Z_CC = 50.7 Ohm and Re Z_AA = 29.2 Ohm at 2.570 GHz, each within 0.05 Ohm."""
    errs = []
    for mhz, pair, ref in VALUES:
        z = _z(lpatch_75["points"][mhz], pair)
        err = abs(z.real - ref)
        errs.append(err)
        log("test_AD_153_lpatch_values", f"75 cells, {mhz} MHz, Z_{pair}", z=z, ref_re=ref,
            err=err, tol=TOL_VALUES)
    assert all(e <= TOL_VALUES for e in errs), list(zip(VALUES, errs))


# =================================================================================== T3


@slow
def test_AD_153_lpatch_mirror(lpatch_75):
    """T3, every point of T4: A and B are mirror images about the diagonal of the symmetric L
    (review F10): |Z_AA - Z_BB| <= 1e-9 |Z_AA| and |Z_AC - Z_BC| <= 1e-9 |Z_AC|."""
    worst = {"aa_bb": 0.0, "ac_bc": 0.0}
    bad = []
    for p in _t4_points(lpatch_75):
        r_aa = abs(_z(p, "AA") - _z(p, "BB")) / abs(_z(p, "AA"))
        r_ac = abs(_z(p, "AC") - _z(p, "BC")) / abs(_z(p, "AC"))
        worst["aa_bb"] = max(worst["aa_bb"], r_aa)
        worst["ac_bc"] = max(worst["ac_bc"], r_ac)
        log("test_AD_153_lpatch_mirror", f"75 cells, {p['freq'] / GHZ:.3f} GHz", rel_aa_bb=r_aa,
            rel_ac_bc=r_ac, asymmetry=p["asymmetry"], tol=REL_153)
        if not (r_aa <= REL_153 and r_ac <= REL_153):
            bad.append((p["freq"], r_aa, r_ac))
    log("test_AD_153_lpatch_mirror", "summary", worst=worst, tol=REL_153,
        max_asymmetry=max(p["asymmetry"] for p in _t4_points(lpatch_75)))
    assert not bad, bad


# =================================================================================== T4


@slow
def test_AD_153_lpatch_resonances(lpatch_75):
    """T4, 75 cells, s None, GRIDS_75: the maximum of Re Z (parabola through the largest grid
    value and its neighbours) of Z_AA (resonance 1), Z_CC (2), Z_AA and Z_CC (3) against
    REGRESSION_75 within rel REGRESSION_REL (resonance 3: the nearer of its two modes). Peak
    values logged as regression numbers; Re Z_CC at resonance 1 (<= 1 Ohm) logged."""
    devs = []
    for resonance in (1, 2, 3):
        pts = _grid_points(lpatch_75, resonance)
        freqs = [p["freq"] for p in pts]
        for pair in PEAK_PORTS[resonance] + PEAK_LOGGED[resonance]:
            re_z = [_z(p, pair).real for p in pts]
            x, y, info = peak(freqs, re_z)
            ref = min(B.REGRESSION_75[resonance], key=lambda r: abs(x - r))
            dev = x / ref - 1.0
            asserted = pair in PEAK_PORTS[resonance]
            log("test_AD_153_lpatch_resonances", f"75 cells, resonance {resonance}, Z_{pair}",
                re_z=re_z, f_ghz=[f / GHZ for f in freqs], peak_ghz=x / GHZ, re_z_peak=y,
                info=info, locator_ghz=ref / GHZ, rel_dev=dev, tol=B.REGRESSION_REL,
                asserted=asserted)
            if asserted:
                devs.append((resonance, pair, x / GHZ, dev))
        if resonance == 1:
            re_cc = [_z(p, "CC").real for p in pts]
            log("test_AD_153_lpatch_resonances", "75 cells, resonance 1, probe C (review F10)",
                max_re_z_cc=max(re_cc), bound=C_MODE1_BOUND,
                within=max(re_cc) <= C_MODE1_BOUND)
    log("test_AD_153_lpatch_resonances", "summary", devs=devs, tol=B.REGRESSION_REL,
        wall_s_of_all_75_points=lpatch_75["wall_s"],
        point_seconds={m: sum(p["times"].values()) for m, p in lpatch_75["points"].items()})
    assert all(abs(d[3]) <= B.REGRESSION_REL for d in devs), devs


# =================================================================================== T5


@slow
def test_AD_153_lpatch_amplification(lpatch_75):
    """T5, the points of T4: the reported |Z_dir,jj| / |Z_jj| per port and point (Sec. 4.4
    "Cancellation"), logged, not asserted."""
    largest = (0.0, None, None)
    for p in _t4_points(lpatch_75):
        amp = dict(zip(PROBES, p["amplification"]))
        log("test_AD_153_lpatch_amplification", f"75 cells, {p['freq'] / GHZ:.3f} GHz",
            amplification=amp, z_dir_jj=dict(zip(PROBES, p["z_dir_jj"])))
        for name, a in amp.items():
            if a > largest[0]:
                largest = (a, name, p["freq"] / GHZ)
    low = lpatch_75["points"][_mhz(LOW_FREQ)]
    log("test_AD_153_lpatch_amplification", "summary", largest_over_t4=largest,
        amplification_100mhz=dict(zip(PROBES, low["amplification"])))


# =================================================================================== T6


@bench300
def test_AD_153_lpatch_refinement():
    """T6 (Q213: report only): 75 cells with the feed area of one cell (s None) against 300
    cells with s = 5.6 mm (the same feed area, 2 x 2 cells, D61) at 0.1, 0.5, 1.2, 2.2 GHz;
    dZ_AA logged next to Sec. 4.4's "<= 0.15 Ohm off resonance"; nothing asserted."""
    jobs = [(10, f, None) for f in T6_FREQS] + [(20, f, FEED_SIDE_300) for f in T6_FREQS]
    t0 = time.perf_counter()
    points = B.run_points(lpatch_port_point, jobs)
    wall = time.perf_counter() - t0
    n = len(T6_FREQS)
    for p75, p300 in zip(points[:n], points[n:]):
        dz = {pair: _z(p300, pair) - _z(p75, pair) for pair in ("AA", "AB", "CC")}
        log("test_AD_153_lpatch_refinement", f"{p75['freq'] / GHZ:.1f} GHz",
            z_aa_75=_z(p75, "AA"), z_aa_300=_z(p300, "AA"), dz=dz, abs_dz_aa=abs(dz["AA"]),
            statement=REFINE_STATEMENT, within=abs(dz["AA"]) <= REFINE_STATEMENT,
            feed_area_75=p75["feed_area"], feed_area_300=p300["feed_area"],
            times_75=p75["times"], times_300=p300["times"])
    log("test_AD_153_lpatch_refinement", "summary", wall_s=wall)
