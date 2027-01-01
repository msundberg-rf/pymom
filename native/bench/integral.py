"""Times of the driver values in C++ (WP-10d-1 Sec. 6): one V_i pair in Python; the kernel and port
tables of the hairpin of native/bench/fill.py at one frequency; its sweep (21 frequencies, 2 to
3 GHz) and the calibration of its feed line at the same frequencies, with the tables of Python and
with those of the C++. The matrices are filled and solved in C++ both times. Not part of any test.

    OMP_NUM_THREADS=1 uv run python native/bench/integral.py [--threads 1 14] [--repeats 3]
        [--meshes 543 5886] [--only pair tables sweep calibration]
"""

import argparse
import contextlib
import math
import os
import time

import numpy as np
from fill import H, OMEGA, RECTS, power_source, stack

from pymom import _native, deembed, mom, ports, sweep, tl
from pymom.circuit import LineEnd, mesh_circuit

GHZ = 1.0e9
MESHES = {543: (0.8, 1, 3.0 * GHZ), 5886: (0.4, 3, 3.8 * GHZ)}
"""N -> (cell length in mm, edge steps, f_max of the mesh)."""
FREQUENCIES = tuple(np.linspace(2.0 * GHZ, 3.0 * GHZ, 21).tolist())
PARTS = ("pair", "tables", "sweep", "calibration")


def circuit(h, k, f_max):
    """The hairpin with its two feed lines: `mesh_circuit`'s result."""
    metal = []
    for x, y, width, height in RECTS:
        x0, y0, x1, y1 = x * 1e-3, y * 1e-3, (x + width) * 1e-3, (y + height) * 1e-3
        metal.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], H))
    ends = [LineEnd(x, 7e-3, H, 0.0, width=1.6e-3) for x in (0.0, 26.8e-3)]
    return mesh_circuit(metal, ends, stack(), f_max, h * 1e-3, k)


@contextlib.contextmanager
def python_tables():
    """With engine "auto" the tables are made by Python, the matrices still by the C++."""
    original = _native.why_no_values
    _native.why_no_values = lambda stack: "Python tables asked for by the benchmark"
    try:
        yield
    finally:
        _native.why_no_values = original


def best_of(repeats, call):
    """(the shortest time, the last result) of `repeats` calls."""
    best, result = math.inf, None
    for _ in range(repeats):
        start = time.perf_counter()
        result = call()
        best = min(best, time.perf_counter() - start)
    return best, result


def pair():
    """One call of `tl._v_i_pair` in Python: the hairpin's stack, and two heights under a cover."""
    cover = tl.Stack([stack().layers[0], tl.Layer(2.2, 2.2, 1, 1), tl.Layer(1, 1, 1, 1)],
                     [H, 1.27e-3], bottom="pec", top="pec", z_bottom=0.0, z_top=21.27e-3)
    krho = [(50.0 + 0.4 * n) * (1 + 0.3j) for n in range(500)]
    for name, layers, z, zp in (("hairpin", stack(), H, H), ("cover", cover, H, 1.27e-3)):
        def call():
            for one in krho:
                tl._v_i_pair(layers, OMEGA, one, z, zp)
        seconds, _ = best_of(20, call)
        print(f"V_i pair in Python, {name}: {seconds / len(krho) * 1e6:.1f} us", flush=True)


def both_ways(what, repeats, call, compare):
    """Times of `call()` with the tables of Python and of the C++, and compare(old, new)."""
    with python_tables():
        old_seconds, old = best_of(1, call)
    seconds, new = best_of(repeats, call)
    print(f"  {what}: tables of Python {old_seconds:.2f} s, of the C++ {seconds:.2f} s; "
          f"{compare(old, new)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 14])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--meshes", type=int, nargs="+", default=list(MESHES), choices=MESHES)
    parser.add_argument("--only", nargs="+", default=PARTS, choices=PARTS)
    arguments = parser.parse_args()
    print(f"power source: {power_source()}; load {os.getloadavg()[0]:.2f}; "
          f"{os.cpu_count()} logical processors")
    if "pair" in arguments.only:
        pair()
    for unknowns in arguments.meshes:
        meshed = circuit(*MESHES[unknowns])
        for threads in arguments.threads:
            os.cpu_count = lambda count=threads: count  # what the fill and the tables ask for
            print(f"hairpin, N {len(meshed.mesh.rooftops)}, {threads} threads:")

            def tables():
                kernels = mom.mesh_kernels(meshed.mesh, stack(), OMEGA)
                return list(kernels.values()) + list(ports.port_kernels(
                    meshed.mesh, meshed.ports, kernels, stack(), OMEGA).values())

            def swept():
                return sweep.frequency_sweep(meshed.mesh, meshed.ports, stack(), FREQUENCIES)

            def calibrated():
                return deembed.calibrate(meshed.feeds[0], stack(), FREQUENCIES)

            if "tables" in arguments.only:
                both_ways("tables of one frequency", arguments.repeats, tables,
                          lambda old, new: f"pieces the same: "
                          f"{[t.starts for t in old] == [t.starts for t in new]}")
            if "sweep" in arguments.only:
                both_ways("sweep", arguments.repeats, swept, lambda old, new:
                          f"S differs by {np.max(np.abs(old.s - new.s)):.1e}, "
                          f"{len(new.fills)} fills, {new.engine}")
            if "calibration" in arguments.only:
                both_ways("calibration", arguments.repeats, calibrated, lambda old, new:
                          f"error boxes differ by {box_difference(old, new):.1e}, {new.engine}")


def box_difference(old, new):
    """The largest relative difference of the entries of the error boxes."""
    return max(abs(getattr(one.box, name) - getattr(other.box, name)) / abs(getattr(one.box, name))
               for one, other in zip(old.points, new.points) for name in "abcd")


if __name__ == "__main__":
    main()
