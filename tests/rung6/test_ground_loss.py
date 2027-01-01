"""Rung 6, WP-12b: ports, fills, sweeps and calibrations on a ground plane with loss (AA-061a).

Oracles and tolerances: WP-12b Sec. 6 and the register entries (D160): the port kernel against the
closed form of one layer in mpmath; the loss and the reactance of the plane under a line against
NIST2001 (76), read on the page image (p. 70); the sweep against single fills. The transmission
lines themselves: tests/rung2/test_tl_ground.py, whose `own_v` and `own_ground` serve here too.

Every accuracy check prints "R6LOG {json}" (run with -s, or -rP for passed tests).
"""

import dataclasses
import math

import mpmath as mp
import numpy as np
import pytest
import test_metal as M
from test_tl_ground import COPPER, E355, GHZ, GROUNDS, MM, POOR, VAC, on_ground, own_v

from pymom import circuit, deembed, greens, mom, ports, sommerfeld, sweep, tables, tl
from pymom.circuit import LineEnd
from pymom.tl import Ground, Stack

REL_PORT = 1.0e-11
"""Tolerance of the port kernel against its closed form, relative.

Decision: D160
"""
REL_SWEEP = 1.0e-12
"""Tolerance of the sweep against single fills, relative.

Decision: D160
"""
TOL_LINE = 0.08
"""Tolerance of the line loss by the ground against NIST2001 (76).

Decision: D160
"""
TOL_REACTANCE = 0.04
"""Tolerance of the line reactance by the ground against its resistance.

Decision: D160
"""
H_SUB = M.H_SUB
OMEGA = M.OMEGA


def board(ground=COPPER, h=H_SUB):
    """One layer of 3.55 without loss, h thick, under air: on the metal plane, for None on `pec`."""
    if ground is None:
        return Stack([E355, VAC], [h], "pec", z_bottom=0.0)
    return on_ground([E355, VAC], [0.0, h], ground)


# =========================================================================== the port kernel


@pytest.mark.parametrize("ground", GROUNDS)
@pytest.mark.parametrize("f", [GHZ, 20.0 * GHZ])
def test_AA_028_ground(f, ground):
    """P~^Phi of a span from the metal plane up, V_i^e on the plane included, against
    -j omega eps_0 [V_i^e(z_p|z') - V_i^e(0|z')]/k_z^2 in mpmath (one layer, isotropic): 1e-11 of
    |P~^Phi|. The strip at the top of the span; a source above it. Without the voltage on the plane
    the poor metal misses by more than 1e-6."""
    h = 0.762 * MM
    stack = board(GROUNDS[ground], h)
    omega = 2.0 * math.pi * f
    k_0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    worst, least = 0.0, math.inf
    with mp.workdps(40):
        for krho in (0.0, 0.5 * k_0, 1.5 * k_0, 8.0 * k_0, 1000.0, (1.2 + 0.4j) * k_0):
            k_z2 = (2 * mp.pi * mp.mpf(f)) ** 2 * tl.MU_0 * mp.mpf(tl.EPS_0) * 3.55
            k_z2 -= mp.mpmathify(krho) ** 2
            for z_p, zp in ((h, h), (0.4 * MM, h), (0.4 * MM, 0.4 * MM)):
                factor = -2j * mp.pi * mp.mpf(f) * tl.EPS_0 / k_z2
                top, foot = (own_v("e", 3.55, h, GROUNDS[ground], f, krho, z, zp)[0]
                             for z in (z_p, 0.0))
                ref = factor * (top - foot)
                got = ports.voltage_kernel_spectral(stack, omega, krho, 0.0, z_p, zp)
                worst = max(worst, float(abs(got - ref) / abs(ref)))
                least = min(least, float(abs(factor * foot / ref)))
    M.log("test_AA_028_ground", f"{f / GHZ:g} GHz, {ground}", worst=worst, foot=least,
          tol=REL_PORT)
    assert worst <= REL_PORT
    assert least > (1.0e-6 if ground == "poor" else 1.0e3 * REL_PORT)


# =========================================================================== refusals


def refuse(call, text):
    with pytest.raises(ValueError, match=text):
        call()


def test_AA_061a_refused_levels(monkeypatch):
    """Refused, naming the plane, before any integral: cells on the metal plane, z_p or the level of
    a port table on it, static and regular parts and same-level tables there; the foot of a port
    above the plane in `port_impedance`, a sweep and a calibration. A table with one height on the
    plane is allowed. On `pec` as before: the static part is 0, a cell is refused. A `Ground` given
    as the metal of the strips is refused too."""
    metal, pec = board(), board(None)
    flat = mom.Mesh(M.grid_cells([0, 1, 2], [0, 1], z=0.0))
    port = ports.FilamentPort(0.5 * MM, 0.5 * MM, 0.0, -MM)
    for part in (greens.static_part_a, greens.static_part_phi):
        refuse(lambda part=part: part(metal, MM, 0.0), "z = 0.0 lies on the bottom metal plane")
        assert part(pec, MM, 0.0) == 0.0 and part(metal, MM, 0.4 * MM) != 0.0
    for part in (greens.regular_g_a_xx, greens.regular_k_phi):
        refuse(lambda part=part: part(metal, OMEGA, MM, 0.0),
               "z = 0.0 lies on the bottom metal plane")
    for kind in tables.KINDS:
        refuse(lambda kind=kind: tables.kernel_table(kind, metal, OMEGA, 0.0, 0.0, MM),
               "z = 0.0 lies on the bottom metal plane")
        assert tables.kernel_table(kind, metal, OMEGA, 0.0, H_SUB, MM, tau_tab=1e-2).rho_max == MM

    def called(*args, **kwargs):
        raise AssertionError("a kernel is integrated")

    monkeypatch.setattr(sommerfeld, "s0", called)
    for stack, plane in ((metal, "metal"), (pec, "pec")):
        level = f"level z = 0.0 lies on a {plane} plane"
        refuse(lambda s=stack: mom.mesh_kernels(flat, s, OMEGA), level)
        refuse(lambda s=stack: mom.z_matrix(flat, {}, s, OMEGA), level)
        refuse(lambda s=stack: ports.voltage_kernel_table(s, OMEGA, 0.0, H_SUB, 0.0, MM),
               f"z_level = 0.0 lies on a {plane} plane")
        refuse(lambda s=stack: ports.port_kernels(flat, [port], {}, s, OMEGA),
               f"below the bottom {plane} plane")

    mesh, on_plane = M.two_port()
    above = [dataclasses.replace(one, z_g=0.1 * MM) for one in on_plane]
    text = "is not on the bottom pec plane or bottom metal plane of the stack"
    refuse(lambda: ports.port_impedance(mesh, above, None, None, None, metal, OMEGA), text)
    feed = deembed.FeedLine(ports.FilamentPort(0.0, 0.0, H_SUB, 0.1 * MM), "+x", 1.6 * MM, 2,
                            0.8 * MM)
    refuse(lambda: deembed.calibrate(feed, metal, [GHZ]), text)
    for method in ("smart", "all"):
        refuse(lambda m=method: sweep.frequency_sweep(mesh, above, metal, [GHZ], method=m), text)
        refuse(lambda m=method: sweep.frequency_sweep(flat, on_plane, metal, [GHZ], method=m),
               "level z = 0.0 lies on a metal plane")
        refuse(lambda m=method: sweep.frequency_sweep(mesh, on_plane, metal, [GHZ], method=m,
                                                      z_s=COPPER),
               r"^z_s must .*pymom\.metal\.Metal .*got Ground")
    refuse(lambda: deembed.calibrate(dataclasses.replace(feed, port=on_plane[0]), metal, [GHZ],
                                     z_s=COPPER), r"^z_s must .*pymom\.metal\.Metal .*got Ground")


# =========================================================================== the loss of a line


def nist_76(w, h, r_s):
    """2 Z_0 alpha of NIST2001 (76), Ohm/m: the resistance per metre of the ground under a strip of
    width w at height h with uniform current; R_s, the surface resistance of the plane."""
    ratio = w / (2.0 * h)
    return 2.0 * r_s / (math.pi * w) * (math.atan(ratio) - h / w * math.log(1.0 + ratio**2))


@pytest.mark.parametrize("w, h, by_hand", [(1.6, 0.762, 2.342), (0.4, 0.762, 2.667),
                                           (0.2, 0.1, 18.04)])
def test_AA_061a_line(w, h, by_hand):
    """The change of gamma Z_c of a line by the ground, 18 um copper at 2.45 GHz, two cells across
    as the mesher cuts them, strip and dielectric without loss: its real part against NIST2001 (76)
    times 2 Z_0, 8 %; its imaginary part against the real one, 4 % (Z_s of thick metal has equal
    parts). Two calibrations, with the metal and with `pec`; the longer check line, or the shorter
    one where that has no Z_c."""
    f = 2.45 * GHZ
    points = []
    for stack in (board(COPPER, h * MM), board(None, h * MM)):
        feed = M.drawn_line(w, 2, 0.8, stack)
        (point,) = deembed.calibrate(feed, stack, [f], f_max=3.0 * GHZ, scale_check=False).points
        points.append(point)
    name = "line_2" if all(point.line_2 is not None and point.line_2.z_c is not None
                           for point in points) else "line_1"
    lossy, ideal = (getattr(point, name) for point in points)
    change = lossy.gamma * lossy.z_c - ideal.gamma * ideal.z_c
    ref = nist_76(w * MM, h * MM, tl.ground_impedance(COPPER, 2.0 * math.pi * f).real)
    assert abs(ref / by_hand - 1.0) < 1.0e-3
    M.log("test_AA_061a_line", f"{w} mm on {h} mm, {name}", change=change, ref=ref,
          error=change.real / ref - 1.0, tol=TOL_LINE, reactance=change.imag / change.real - 1.0,
          tol_reactance=TOL_REACTANCE)
    assert abs(change.real / ref - 1.0) <= TOL_LINE
    assert abs(change.imag / change.real - 1.0) <= TOL_REACTANCE


# =========================================================================== sweep, de-embedding


def solve(mesh, port_list, stack, omega):
    """Z of the ports by one fill, the strips without loss."""
    kernels = mom.mesh_kernels(mesh, stack, omega)
    port_tables = ports.port_kernels(mesh, port_list, kernels, stack, omega)
    matrix = mom.z_matrix(mesh, kernels, stack, omega)
    return ports.port_impedance(mesh, port_list, matrix, kernels, port_tables, stack, omega).z


def test_AA_061a_sweep():
    """`frequency_sweep` "all" at 0.5 and 20 GHz on the poor plane against single fills, each on a
    stack of its own: 1e-12. The loss is in it: on `pec` Z is more than 1e-3 away at both ends."""
    mesh, port_list = M.two_port()
    freqs = [0.5 * GHZ, 20.0 * GHZ]
    result = sweep.frequency_sweep(mesh, port_list, board(POOR), freqs, method="all")
    worst, change = 0.0, []
    for k in (1, 0):
        omega = 2.0 * math.pi * freqs[k]
        z = solve(mesh, port_list, board(POOR), omega)
        worst = max(worst, float(np.max(np.abs(result.z[k] - z)) / np.max(np.abs(z))))
        change.append(float(np.max(np.abs(ports.s_matrix(solve(mesh, port_list, board(None), omega),
                                                         50.0) - result.s[k]))))
    M.log("test_AA_061a_sweep", "0.5, 20 GHz", worst=worst, change=change, tol=REL_SWEEP)
    assert worst <= REL_SWEEP and min(change) > 1.0e-3


def test_AA_061a_deembed():
    """An open stub with its calibration, on two stacks with equal grounds: `deembed` runs, and the
    plane takes power. A calibration on another ground (conductivity, thickness, roughness) or on
    `pec`, or a circuit on `pec` with a calibration on metal, is refused as another stack."""
    corners = [(x * MM, y * MM) for x, y in ((0, 0), (4, 0), (4, 1.6), (0, 1.6))]
    end = LineEnd(0.0, 0.8 * MM, H_SUB, 0.0)
    freqs, options = [5.0 * GHZ], {"table_options": {"tau_tab": 1.0e-4}}
    stack = board(POOR)
    meshed = circuit.mesh_circuit([(corners, H_SUB)], (end,), stack, freqs[-1], 1.6 * MM, 0)
    swept = sweep.frequency_sweep(meshed.mesh, meshed.ports, stack, freqs, method="all", **options)
    twin = board(Ground(POOR.sigma, POOR.t, POOR.roughness))
    assert twin.ground is not stack.ground
    cal = deembed.calibrate(meshed.feeds[0], twin, freqs, scale_check=False, **options)

    def run(calibration, of_circuit):
        return deembed.deembed(swept.z, freqs, meshed.mesh, meshed.ports, meshed.feeds,
                               [calibration], of_circuit, **options)

    assert 0.5 < abs(run(cal, stack).s_d[0, 0, 0]) < 1.0 - 1.0e-4
    for other in (Ground(2.0 * POOR.sigma, POOR.t, POOR.roughness),
                  Ground(POOR.sigma, 2.0 * POOR.t, POOR.roughness), Ground(POOR.sigma, POOR.t),
                  COPPER, None):
        refuse(lambda o=other: run(dataclasses.replace(cal, stack=board(o)), stack),
               "^port 0: a calibration .* another stack")
        refuse(lambda o=other: run(cal, board(o)), "^port 0: a calibration .* another stack")


def test_AA_061a_passive():
    """A short line at 2.45 GHz, strip and dielectric without loss: |S11|^2 + |S21|^2 is below 1 and
    falls with the conductivity of the ground; the highest is that on `pec`."""
    mesh, port_list = M.two_port()
    powers = []
    for ground in (None, *(Ground(sigma, 18.0e-6) for sigma in (5.8e7, 5.8e6, 5.8e5, 5.8e4))):
        s = ports.s_matrix(solve(mesh, port_list, board(ground), OMEGA), 50.0)
        powers.append(float(abs(s[0, 0]) ** 2 + abs(s[1, 0]) ** 2))
    M.log("test_AA_061a_passive", "pec, 5.8e7 to 5.8e4 S/m", powers=powers)
    assert powers[1] < 1.0
    assert all(high > low for high, low in zip(powers, powers[1:])) and powers[-1] > 0.0
