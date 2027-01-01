# pymom

pymom calculates how flat metal patterns on a layered circuit board behave at radio and microwave frequencies.
You give it the board layers, the metal outlines and the ports, and get S-parameters over a frequency band.

It is a "2.5D" method-of-moments simulator: only the metal is divided into cells, while the layers, which extend without limit
sideways, are handled exactly in the formulas. It is meant for microstrip filters, couplers, patch antennas and similar circuits.

**Status: work in progress.** The solver works and is tested, but the interface can still change.

## Written by an AI

**Claude, an AI model by Anthropic, wrote nearly everything here:** the specifications, the derivations, the code, the tests and the texts,
this page included. Claude also did the reviews, in separate sessions. The author set the goals, supplied sources and decided between the
options, mostly as Claude recommended.

How it was made and checked:

- **From published sources.** The method follows scientific papers and books, listed in [docs/references.md](docs/references.md). Equations
  taken from them were recorded with their number and page, and the code names the equations it follows. Where the sources did not give
  what was needed, Claude derived it; for those parts there is no published formula to compare with, only the tests and reviews.
- **Tested piece by piece.** About 6000 automatic tests compare the parts with exact formulas, published values, calculations with many
  more digits and an independent program. Deliberate errors were put into parts of the code to see whether the tests notice them.
- **Compared with published theses.** We downloaded six theses that describe real circuits, calculated nine of their circuits from the
  printed dimensions, and compared the results with the simulations in the theses and, for eight circuits, with the measurements. A tenth
  circuit comes from a web page. Claude read the dimensions and curves and had to choose a few that were missing. Where the results
  do not agree, [docs/comparisons.md](docs/comparisons.md) says so.
- **Reviewed by separate AI sessions.** They found errors that the first session had missed, and these were corrected. This is not a human
  review: the same kind of model may overlook the same mistake twice.

**No person has checked the formulas or the code line by line.** What speaks for the results is these tests and comparisons.
Check a result in another way before you rely on it. More in [docs/ai-usage.md](docs/ai-usage.md).

## What it can do

- Any number of dielectric layers, with losses, over a ground plane.
- Metal patterns with sides parallel to x and y. pymom makes the mesh, with narrow cells at the metal edges, and can refine it until S settles.
- Loss in the strips and in the ground plane.
- Ports at line ends. pymom adds the feed lines and removes their effect again, so S refers to the ends that you drew.
- Frequency sweeps from few full calculations, with an estimate of the error made by this short cut.
- Touchstone files, and a page for the web browser that shows S and the currents.

## What it cannot do yet

- Vias in whole circuits (in work).
- Slots or other openings in the ground plane.
- Slanted or curved metal edges.
- The effect of the metal thickness on frequency. It matters for lines of a few tenths of a millimetre.
- Antenna patterns and gain.

## Install

pymom needs Python 3.12 and [uv](https://docs.astral.sh/uv/). In a copy of the repository:

```
uv sync --extra viewer
```

This also builds the C++ part, which makes it much faster. It needs a C++ compiler and an x86-64 processor with AVX2.
Without them use `uv sync --no-dev --extra viewer`: everything then runs in Python, slowly. Developed on Linux.

**Do not use `pip install pymom`**: that is another program with the same name.

## A first example

A 50 Ω line, 12 mm long, with an open stub of 15 mm, on 0.8 mm board material. The stub stops signals at the frequency
where it is a quarter of a wavelength long.

```python
import numpy as np
from pymom.circuit import LineEnd
from pymom.metal import Metal
from pymom.refine import refine_circuit
from pymom.tl import Layer, Stack

mm = 1e-3
height = 0.8 * mm
eps = 4.34 * (1 - 0.017j)                       # board material with loss tangent 0.017

# Layers from the bottom: board material on a ground plane, air above.
stack = Stack([Layer(eps, eps, 1, 1), Layer(1, 1, 1, 1)], [height],
              bottom="pec", top="halfspace", z_bottom=0.0)

# The metal: corners (x, y) in mm. A line 1.5 mm wide with a stub in the middle.
corners = [(-6, 0), (6, 0), (6, 1.5), (0.75, 1.5), (0.75, 16.5), (-0.75, 16.5), (-0.75, 1.5), (-6, 1.5)]
outlines = [([(x * mm, y * mm) for x, y in corners], height)]

# A port at the middle of each line end, between the ground plane and the metal.
ends = [LineEnd(-6 * mm, 0.75 * mm, z_p=height, z_g=0.0),
        LineEnd(6 * mm, 0.75 * mm, z_p=height, z_g=0.0)]

freqs = np.linspace(2.0e9, 3.5e9, 16)
copper = Metal(5.8e7, 35e-6)                    # conductivity in S/m, thickness in m
result = refine_circuit(outlines, ends, stack, freqs, z_s=copper, tol=0.05)

print(f"stopped by: {result.stopped}, estimated error of S: {result.error:.3f}")
for f, s in zip(freqs, result.s):
    print(f"{f / 1e9:.1f} GHz   S11 {20 * np.log10(abs(s[0, 0])):6.1f} dB   S21 {20 * np.log10(abs(s[1, 0])):6.1f} dB")
```

Part of the output:

```
stopped by: tol, estimated error of S: 0.035
2.0 GHz   S11   -2.9 dB   S21   -3.5 dB
2.4 GHz   S11   -0.9 dB   S21   -8.7 dB
2.6 GHz   S11   -0.4 dB   S21  -15.9 dB
2.7 GHz   S11   -0.3 dB   S21  -25.6 dB
2.8 GHz   S11   -0.3 dB   S21  -22.6 dB
3.0 GHz   S11   -0.7 dB   S21  -10.8 dB
3.5 GHz   S11   -3.1 dB   S21   -3.5 dB
```

The run took 26 seconds with the C++ part, on a laptop with 28 threads.

## How accurate is it?

Ten published circuits, from theses and a web page, were calculated from their printed dimensions. In most of them centre and edge
frequencies agree with other simulators to about 1 %; the largest differences are 3.8 and 2.4 % at one band edge of two filters.
Against measurements the difference is 0.2 to 6 %. **Table, likely causes and limits: [docs/comparisons.md](docs/comparisons.md).**

- The mesh is often the largest error. `refine_circuit` gives an estimate of it, not a bound.
- The parts are tested one by one against exact formulas, published values, calculations with many more digits and the independent
  program [empymod](https://empymod.emsig.xyz). Run the tests with `make check`; this takes some minutes.

## Folders

| Folder | Content |
|---|---|
| `pymom/` | the solver |
| `native/` | its C++ part |
| `pymomview/` | results files, Touchstone and the browser page |
| `tests/` | tests, most of them named after the equation they check |
| `docs/` | comparisons, references, use of AI |
| `spec/` | two documents that the tests read |

Functions name the equations they implement, for example `Implements: AD-125a`. [docs/references.md](docs/references.md) says which paper
the letters stand for. The specification and the decisions that some comments refer to (`spec/...`, D127, WP-08a) are not published yet.

## Taking part

Reports of errors are welcome as issues, and so are measured boards with known dimensions to compare with.

## License and citation

GPL-3.0-or-later, see `LICENSE`. There is no paper to cite yet; please cite the repository and the version you used.
