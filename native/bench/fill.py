"""Times of the matrix fill in C++ (WP-10a Sec. 6): the hairpin of tests/native at (0.8, 2, 1),
(0.4, 3, 1) and (0.16, 3, 1) on 1, 8 and 14 threads: the time per far cell pair (the blocks), per
class of close pairs (collected and computed), and the whole fill. Not part of any test. Targets on
the computer of the project, on the charger and quiet: N 5886 1.2 s on one thread, 0.17 s on 14;
the time per pair the same over the three sizes within 20 %. "Per far pair" is the time of the
blocks over the number of far pairs: it includes the close pairs' values being put into the blocks.

    OMP_NUM_THREADS=1 uv run python native/bench/fill.py [--threads 1 8 14] [--repeats 3]
"""

import argparse
import math
import os
import pathlib
import time

import numpy as np
import pymom_native

from pymom import _native, mom, tl
from pymom.circuit import LineEnd, mesh_circuit

H = 0.762e-3
OMEGA = 2.0 * math.pi * 2.45e9
RECTS = ((4, 4, 5.6, 1.6), (4, 5.6, 1.6, 16.4), (8, 5.6, 1.6, 16.4), (10.6, 20.4, 5.6, 1.6),
         (10.6, 4, 1.6, 16.4), (14.6, 4, 1.6, 16.4), (17.2, 4, 5.6, 1.6), (17.2, 5.6, 1.6, 16.4),
         (21.2, 5.6, 1.6, 16.4), (0, 6.2, 4, 1.6), (22.8, 6.2, 4, 1.6))
MESHES = ((0.8, 2), (0.4, 3), (0.16, 3))
"""(cell length in mm, edge steps) of the hairpin on one level."""


def stack():
    eps = 3.66 * (1 - 0.0037j)
    return tl.Stack([tl.Layer(eps, eps, 1, 1), tl.Layer(1, 1, 1, 1)], [H], bottom="pec",
                    top="halfspace", z_bottom=0.0)


def hairpin(h, k):
    metal = []
    for x, y, width, height in RECTS:
        x0, y0, x1, y1 = x * 1e-3, y * 1e-3, (x + width) * 1e-3, (y + height) * 1e-3
        metal.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], H))
    ports = [LineEnd(0.0, 7e-3, H, 0.0, width=1.6e-3),
             LineEnd(26.8e-3, 7e-3, H, 0.0, width=1.6e-3)]
    return mesh_circuit(metal, ports, stack(), 3.8e9, h * 1e-3, k).mesh


def far_pairs_of(mesh):
    """The cells that carry an unknown, and the pairs of them that the far rule takes: all pairs
    but the close ones (closed rectangles that touch, levels nearer than the larger diameter)."""
    used = sorted({cell for roof in mesh.rooftops for cell in roof[:2]})
    c = np.array([mesh.cells[n] for n in used])
    diameter = np.hypot(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
    close = 0
    for p in range(len(c)):
        q = c[p:]
        touch = ((np.maximum(c[p, 0], q[:, 0]) <= np.minimum(c[p, 2], q[:, 2]) + 1e-9)
                 & (np.maximum(c[p, 1], q[:, 1]) <= np.minimum(c[p, 3], q[:, 3]) + 1e-9))
        close += np.count_nonzero(touch & (np.abs(q[:, 4] - c[p, 4])
                                           < np.maximum(diameter[p], diameter[p:])))
    return len(c), len(c) * (len(c) + 1) // 2 - close


def power_source():
    """"charger", "battery" or "unknown", from /sys/class/power_supply."""
    for supply in sorted(pathlib.Path("/sys/class/power_supply").glob("AC*/online")):
        return "charger" if supply.read_text().strip() == "1" else "battery"
    return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8, 14])
    parser.add_argument("--repeats", type=int, default=3)
    arguments = parser.parse_args()
    print(f"power source: {power_source()}; load {os.getloadavg()[0]:.2f}; "
          f"{os.cpu_count()} logical processors")

    reports = []
    fill = pymom_native.fill

    def timed(*args):
        start = time.perf_counter()
        handle, report = fill(*args)
        reports.append(dict(report, seconds_fill=time.perf_counter() - start))
        return handle, report

    pymom_native.fill = timed
    for h, k in MESHES:
        mesh = hairpin(h, k)
        start = time.perf_counter()
        kernels = mom.mesh_kernels(mesh, stack(), OMEGA, tau_tab=1e-5)
        tables_seconds = time.perf_counter() - start
        cells, far = far_pairs_of(mesh)
        print(f"hairpin({h}, {k}, 1): N {len(mesh.rooftops)}, {cells} cells, {far} far pairs, "
              f"tables {tables_seconds:.2f} s")
        prepared = _native.Prepared()
        for threads in arguments.threads:
            best, best_total = None, math.inf
            for _ in range(arguments.repeats):
                reports.clear()
                start = time.perf_counter()
                _native.native_matrix(mesh, kernels, stack(), OMEGA, threads=threads,
                                      prepared=prepared)
                best_total = min(best_total, time.perf_counter() - start)
                if best is None or reports[0]["seconds_fill"] < best["seconds_fill"]:
                    best = reports[0]
            print(f"  {threads:2d} threads: fill {best['seconds_fill']:.3f} s (close "
                  f"{best['seconds_close']:.3f}, clear {best['seconds_clear']:.3f}, blocks "
                  f"{best['seconds_blocks']:.3f}); {best['seconds_blocks'] / far * 1e9:.1f} ns "
                  f"per far pair, {best['seconds_close'] / best['classes'] * 1e6:.1f} us per "
                  f"class, collecting included ({best['classes']} classes); native_matrix "
                  f"{best_total:.3f} s",
                  flush=True)


if __name__ == "__main__":
    main()
