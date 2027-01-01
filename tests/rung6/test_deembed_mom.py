"""Rung 6, WP-07e-1b: T3, the SOC calibration of one kind of feed line with MoM (AK-005e), and
WP-08b-2: the calibration over a band against the direct one (AK-005h, `test_AK_005h_direct`).

Oracle and tolerance of T3: WP-07e-1b Sec. 6.2 `test_AK_005e_mom`;
port-excitation.md Sec. 4.6 Tests T3 and D110 (tau_T3 = 0.02 on |d - 1| at f_s, Re d > 0).
One test function for T3, so the calibration (the standard at f_s and the standard and two check
lines at 5 GHz, about 30 s on one worker) is computed once (N12). The case: a 1.6 mm strip,
one cell across, 0.8 mm cells, L = 3 cells (k_l = 1.5, L_min = 2.4 mm), on the stack SP of
test_mom.py, tau_tab 1e-4 as test_port_impedance.py (Q211 (b)).

Every value is printed as "R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import math
import time

import numpy as np
import test_mom as M
from test_port_impedance import TAU_REDUCED

from pymom import deembed as D
from pymom import mom, ports
from pymom.deembed import FeedLine
from pymom.ports import FilamentPort

TAU_T3 = 0.02
"""T3 tolerance on |d - 1| at the scale-check frequency f_s.

Decision: D110
"""

log = M.log


def test_AK_005e_mom(monkeypatch):
    """T3 on the MoM standard at f_s (beta_g L = 0.1): Re d > 0 and |d - 1| <= TAU_T3; the
    lengths, f_s, one point at 5 GHz with both check lines available, Re Z_c > 0,
    1 < Re eps_eff < 4.34, beta ell_1 from line 1, no half-wave report, the settings."""
    stamps = []
    real_mesh_kernels = mom.mesh_kernels

    def timed(*args, **kwargs):
        stamps.append(time.perf_counter())
        return real_mesh_kernels(*args, **kwargs)

    monkeypatch.setattr(mom, "mesh_kernels", timed)
    feed = FeedLine(FilamentPort(0.0, 0.0, 0.8e-3, 0.0), "+x", 1.6e-3, 1, 0.8e-3, length_cells=3)
    t0 = time.perf_counter()
    cal = D.calibrate(feed, M.SP, [5e9], k_l=1.5, table_options={"tau_tab": TAU_REDUCED})
    t_end = time.perf_counter()
    kind = D.feed_kind(feed, M.SP, 5e9, k_l=1.5)
    d = cal.scale_box.d
    point = cal.points[0]
    line_1, line_2 = point.line_1, point.line_2
    check = point.self_check
    log("test_AK_005e_mom", "T3, SP, W = 1.6 mm, L = 3 x 0.8 mm",
        f_s=cal.f_s, d=d, abs_d_minus_1=abs(d - 1), tol=TAU_T3,
        eps_eff_1=line_1.eps_eff, eps_eff_2=line_2.eps_eff, z_c_1=line_1.z_c, z_c_2=line_2.z_c,
        delta_gamma=check.delta_gamma, delta_z=check.delta_z, shift=check.shift,
        beta_ell_1=check.beta_ell_1, im_gamma_ell_2_over_pi=line_2.gamma.imag * cal.ell_2
        / math.pi, asymmetry_z=point.box.asymmetry_z, asymmetry_i=point.box.asymmetry_i,
        scale_asymmetry_z=cal.scale_box.asymmetry_z, scale_asymmetry_i=cal.scale_box.asymmetry_i,
        check_condition=[point.check_1.condition, point.check_2.condition],
        check_asymmetry=[point.check_1.asymmetry, point.check_2.asymmetry],
        feed_cells=cal.feed_cells, time_f_s=stamps[1] - t0, time_5ghz=t_end - stamps[1],
        time_total=t_end - t0, reported=point.reported, scale_reported=cal.scale_reported)
    assert d.real > 0
    assert abs(d - 1) <= TAU_T3
    assert cal.length == 3 * 0.8e-3
    assert cal.ell_2 == 2 * (3 * 0.8e-3)
    assert cal.f_s == D.scale_frequency(kind, M.SP)
    assert len(cal.points) == 1 and point.freq == 5e9
    assert line_1.available and line_2.available
    for line in (line_1, line_2):
        assert line.z_c.real > 0
        assert 1 < line.eps_eff.real < 4.34
    assert check.beta_ell_1 == line_1.gamma.imag * cal.ell_1
    assert point.half_wave == ()
    assert cal.settings == {"k_l": 1.5, "table_options": {"tau_tab": 1e-4}}


REL_BAND = 1.0e-6
"""Tolerance of the interpolated box, relative to the largest modulus of each entry over the
nodes, and of S_D (absolute), against the direct calibration.

Decision: D147
"""


def test_AK_005h_direct():
    """AK-005h on a real feed line (WP-08b-2 Sec. 6): SP, W = 1.6 mm, one cell across, cells 0.8 mm,
    default k_l (L = 10 cells), 21 frequencies on 2 to 4 GHz, f_max 4 GHz. The box at three
    output frequencies between the nodes, and S_D of a strip with 12 cells between the reference
    planes, against `calibrate` at those three frequencies."""
    cell = 0.8e-3
    options = {"tau_tab": TAU_REDUCED}
    n_line, n_strip = 10, 12
    x_2 = (2 * n_line + n_strip - 1) * cell
    feeds = [FeedLine(FilamentPort(0.0, 0.0, 0.8e-3, 0.0), "+x", 1.6e-3, 1, cell),
             FeedLine(FilamentPort(x_2, 0.0, 0.8e-3, 0.0), "-x", 1.6e-3, 1, cell)]
    freqs = [2e9 + 1e8 * k for k in range(21)]
    t0 = time.perf_counter()
    band = D.calibrate_band(feeds[0], M.SP, freqs, f_max=4e9, table_options=options)
    t_band = time.perf_counter() - t0
    assert band.points.kind.length_cells == n_line
    nodes = [point.freq for point in band.points.points]
    assert band.direct is False and len(nodes) == 9
    assert nodes[0] == freqs[0] and nodes[-1] == freqs[-1]
    assert 0.0 < band.change <= D.CAL_CHANGE
    assert band.points.f_s == D.scale_frequency(band.points.kind, M.SP)

    tried = [freqs[2], freqs[8], freqs[18]]  # 2.2, 2.8, 3.8 GHz
    assert not set(tried) & set(nodes)
    direct = D.calibrate(feeds[0], M.SP, tried, f_max=4e9, table_options=options,
                         scale_check=False)
    worst = {}
    for name in ("a", "b", "c", "d"):
        largest = max(abs(getattr(point.box, name)) for point in band.points.points)
        worst[name] = max(abs(getattr(band.box(point.freq), name) - getattr(point.box, name))
                          for point in direct.points) / largest

    first = D.feed_line_cells(feeds[0], n_line)
    second = D.feed_line_cells(feeds[1], n_line)
    middle = [(first.plane + k * cell, -0.8e-3, first.plane + (k + 1) * cell, 0.8e-3, 0.8e-3)
              for k in range(n_strip)]
    middle[-1] = (*middle[-1][:2], second.plane, *middle[-1][3:])
    mesh = mom.Mesh(first.cells + tuple(middle) + second.cells)
    port_list = [feed.port for feed in feeds]
    z_m = []
    for f in tried:
        omega = 2 * math.pi * f
        kernels = mom.mesh_kernels(mesh, M.SP, omega, **options)
        port_tables = ports.port_kernels(mesh, port_list, kernels, M.SP, omega)
        matrix = mom.z_matrix(mesh, kernels, M.SP, omega)
        z_m.append(ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, M.SP,
                                        omega).z)
    s_d = [D.deembed(z_m, tried, mesh, port_list, feeds, [cal], M.SP, f_max=4e9,
                     table_options=options) for cal in (band, direct)]
    error_s = float(np.max(np.abs(s_d[0].s_d - s_d[1].s_d)))
    log("test_AK_005h_direct", "SP, W = 1.6 mm, 2 to 4 GHz", nodes=len(nodes),
        change=band.change, box_error=worst, s_error=error_s, tol=REL_BAND,
        s_21=[complex(s[1, 0]) for s in s_d[1].s_d], reported=s_d[0].reported,
        time_band=t_band, time_total=time.perf_counter() - t0)
    assert s_d[0].reported == ()
    assert max(worst.values()) <= REL_BAND
    assert error_s <= REL_BAND
