"""Times of the compressed solve in C++ (WP-10b Sec. 6): the hairpin of tests/native with two ports
on one level, at 2.45 GHz: loop unknowns (Python), factorisation, corrections, the whole
`native_solve`, the number of corrections and the memory of the factors. Not part of any test.
Targets on the computer of the project, on the charger and quiet, 14 threads: 1.3 times the study
with the earlier limit of the blocks (4.1 s at N 25 688, 16.5 s at N 45 498).

The excitation B, Z_dir is that of `pymom.ports`; the matrix it asks for is a placeholder of
zeros that takes no memory (only its shape is read).

    OMP_NUM_THREADS=1 uv run python native/bench/solve.py [--meshes 0.4,3 ...] [--threads 12]
"""

import argparse
import math
import os
import pathlib
import time

import numpy as np
import pymom_native

from pymom import _native, mom, ports, tl
from pymom.circuit import LineEnd, mesh_circuit

H = 0.762e-3
OMEGA = 2.0 * math.pi * 2.45e9
RECTS = ((4, 4, 5.6, 1.6), (4, 5.6, 1.6, 16.4), (8, 5.6, 1.6, 16.4), (10.6, 20.4, 5.6, 1.6),
         (10.6, 4, 1.6, 16.4), (14.6, 4, 1.6, 16.4), (17.2, 4, 5.6, 1.6), (17.2, 5.6, 1.6, 16.4),
         (21.2, 5.6, 1.6, 16.4), (0, 6.2, 4, 1.6), (22.8, 6.2, 4, 1.6))


def stack():
    eps = 3.66 * (1 - 0.0037j)
    return tl.Stack([tl.Layer(eps, eps, 1, 1), tl.Layer(1, 1, 1, 1)], [H], bottom="pec",
                    top="halfspace", z_bottom=0.0)


def hairpin(h, k):
    metal = []
    for x, y, width, height in RECTS:
        x0, y0, x1, y1 = x * 1e-3, y * 1e-3, (x + width) * 1e-3, (y + height) * 1e-3
        metal.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], H))
    ends = [LineEnd(0.0, 7e-3, H, 0.0, width=1.6e-3),
            LineEnd(26.8e-3, 7e-3, H, 0.0, width=1.6e-3)]
    return mesh_circuit(metal, ends, stack(), 3.8e9, h * 1e-3, k)


def power_source():
    """"charger", "battery" or "unknown", from /sys/class/power_supply."""
    for supply in sorted(pathlib.Path("/sys/class/power_supply").glob("AC*/online")):
        return "charger" if supply.read_text().strip() == "1" else "battery"
    return "unknown"


def timed(holder, name, function):
    """`function` that adds its time to holder[name]."""
    def call(*args, **kwargs):
        start = time.perf_counter()
        out = function(*args, **kwargs)
        holder[name] = holder.get(name, 0.0) + time.perf_counter() - start
        return out
    return call


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--meshes", nargs="+", default=["0.4,3", "0.16,3", "0.12,3"],
                        help="cell length in mm and edge steps of each hairpin")
    parser.add_argument("--threads", type=int, default=12)
    arguments = parser.parse_args()
    print(f"power source: {power_source()}; load {os.getloadavg()[0]:.2f}; "
          f"{os.cpu_count()} logical processors; {arguments.threads} threads")

    times = {}
    pymom_native.factorise = timed(times, "factorise", pymom_native.factorise)
    pymom_native.refine = timed(times, "refine", pymom_native.refine)
    mom._loop_unknowns = timed(times, "loops", mom._loop_unknowns)
    for text in arguments.meshes:
        h, k = text.split(",")
        built = hairpin(float(h), int(k))
        mesh = built.mesh
        unknowns = len(mesh.rooftops)
        kernels = mom.mesh_kernels(mesh, stack(), OMEGA, tau_tab=1e-5)
        port_tables = ports.port_kernels(mesh, built.ports, kernels, stack(), OMEGA)
        start = time.perf_counter()
        handle = _native.native_matrix(mesh, kernels, stack(), OMEGA,
                                       threads=arguments.threads).handle
        fill_seconds = time.perf_counter() - start
        placeholder = mom.MatrixResult(
            matrix=np.broadcast_to(np.zeros(1, dtype=complex), (unknowns, unknowns)),
            near_pairs=0, far_pairs=0, max_cell_d=0.0, reported=(), settings={})
        excitation = ports._port_excitation(mesh, built.ports, placeholder, kernels, port_tables,
                                            stack(), OMEGA)
        times.clear()
        start = time.perf_counter()
        result = _native.native_solve(handle, mesh, excitation.b, excitation.z_dir, omega=OMEGA,
                                      threads=arguments.threads)
        total = time.perf_counter() - start
        print(f"hairpin({h}, {k}, 1): N {unknowns}, block {result.factors.get('block')}, "
              f"fill {fill_seconds:.2f} s; solve {total:.2f} s = loop unknowns "
              f"{times['loops']:.2f} + factorise {times['factorise']:.2f} + corrections "
              f"{times.get('refine', 0.0):.2f} + rest; {result.corrections} corrections, change "
              f"{', '.join(f'{c:.1e}' for c in result.change)}; residual {result.residual:.1e}; "
              f"factors {result.factor_bytes / 1e9:.3f} GB, {result.factors.get('numbers', 0)} "
              f"numbers, {result.factors.get('full_blocks')} of {result.factors.get('blocks')} "
              f"blocks full; matrix {handle.bytes / 1e9:.1f} GB; fallback {result.fallback}",
              flush=True)


if __name__ == "__main__":
    main()
