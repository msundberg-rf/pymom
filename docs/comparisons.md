# pymom compared with published circuits

Calculated 2026-12-25 to 2026-12-30; circuits 8 to 10 on 2027-01-01.

**Made by an AI:** Claude read the dimensions and curves from the sources, ran pymom and wrote this page. No person has checked it
against the sources yet (`docs/ai-usage.md`).

Ten flat circuits were calculated from the dimensions printed in theses and on one web page. The references are other
simulators and, for eight of them, measurements. All are microstrip on one board layer over a whole ground plane, without vias.

**In short** (circuits 1 to 7; for 8 to 10 see their own section)

- Centre and edge frequencies agree with the other simulators to 0.1 to 1 % in five circuits. The exceptions are the lower edge of
  the interdigital filter (3.8 %) and the cutoff of the low-pass filter (2.4 %).
- Against measurements, centres, band edges and dips differ by 0.2 to 6 %; the other simulators miss the same measurements by 0.2 to 4 %.
- Bandwidths differ more: circuit 2 is 13 % and circuit 5 about 19 % wider than in Momentum (see the mesh of the reference below).
- The two exceptions have likely causes: the mesh of the reference, and the thickness of the metal, which pymom leaves out.

## Results

Frequencies in GHz. "Change" is the largest change of any S-parameter in the last refinement of the mesh: a measure of what the mesh
still costs. N is the number of unknowns.

| Circuit | Quantity | pymom | Other simulator | Measured | N | Change |
|---|---|---|---|---|---|---|
| 1 Hairpin filter, 3 resonators [1] | centre | 2.451 | 2.447 (circuitRF, openEMS) | not built | 5886 | 0.029 |
| | 3 dB width | 0.173 | 0.168 and 0.171 | | | |
| 2 Two open loops [2] | centre | 3.546 | 3.530 (Momentum) | 3.598 | 2924 | 0.045 |
| | 3 dB width | 0.302 | 0.268 | 0.330 | | |
| | zeros | 3.141, 4.072 | 3.126, 4.052 | plot only | | |
| 3 Branch-line coupler [3] | dip of S11 | 0.8905 | 0.891 (Momentum) | 0.874 | 4134 | 0.009 |
| | dip of S41 | 0.8902 | 0.891 | 0.870 | | |
| 4 Interdigital filter [4] | 3 dB edges | 1.980, 2.872 | 2.059, 2.861 (Momentum) | 2.069, 2.878 | 15 731 | see below |
| 5 Bandstop filter, no losses [3] | 3 dB edges | 0.9085, 0.9371 | 0.909, 0.933 (Momentum) | not usable | 6983 | 0.068 |
| 5 Bandstop filter, losses [3] | 3 dB edges | 0.9037, 0.9398 | 0.902, 0.934 | not usable | 6983 | 0.034 |
| 6 Patch antenna, inset 0.3 mm [5] | dip of S11 | 5.481 | 5.488 and 5.536 (Momentum, two runs) | about 5.50 | 5285 | 0.017 |
| 7 Low-pass filter [6] | 3 dB cutoff | 1.689 | 1.73 (HFSS) | 1.802 | 12 973 | 0.010 |
| | zeros | 3.296, 4.073 | 3.19, about 4.13 | about 3.0, 3.9 | | |

## Three circuits measured around 1990

D. M. Sheen's thesis [7] compares his own simulator (finite differences in time, FD-TD) with measurements. Board: ε 2.2, 0.794 mm thick
(antenna: 2.55, 1.59 mm). pymom was run without losses, because the thesis gives none. Measured values and those of FD-TD are read from the
plots, to about 0.05 GHz in circuit 8 and 9; "about" marks a broad or doubtful minimum. Frequencies in GHz.

| Circuit | Quantity | pymom | FD-TD | Measured | N | Change |
|---|---|---|---|---|---|---|
| 8 Low-pass filter, 0.5 to 20 GHz | dips of S11 | 5.00, 10.96, 15.49 | 5.0, 11.0, 15.7 | 4.95, 10.8, about 15.8 | 7492 | 0.010 |
| | dips of S21 | 6.98, 8.24 | shoulder at 7.5, 8.1 | 7.0, about 8.0 | | |
| 9 Branch-line coupler, 0.5 to 10 GHz | dip of S11, S21 | 6.35, 6.33 | 6.3 to 6.4 | about 6.25 | 5562 | 0.006 |
| 10 Patch antenna on a line | resonance (X = 0) | 2.261 | 2.285 | about 2.275 | 4006 | 0.006 |

- **Frequencies** differ from the measurements by 0.3 to 3 %. The low-pass filter has two dips of S21 close together, at 7.0 and 8.0 GHz:
  pymom shows both, as measured; FD-TD shows only the second.
- **Above 16 GHz** circuit 8 does not agree: S21 falls to -30 dB at 19.6 GHz in the measurement, to -10 dB at 19.1 GHz in pymom and to -7 dB in
  FD-TD. The thesis says that analyser and connectors were only rated to 18 GHz. Whether that explains it is not known.
- **Not settled completely:** circuit 8 ended at a stated error of 0.012 (wanted 0.01), at the limit set for the unknowns.
- **Antenna:** the measurement (by Deshpande and Bailey, as plotted by Sheen) has seven frequencies, none at the peak; equal resistance at
  2.25 and 2.30 GHz puts the resonance near 2.275. The result was moved from the port to the edge of the patch with the effective
  permittivity 2.14 of the thesis; a feed line of 30 in place of 20 mm moves the resonance by 0.5 MHz and the peak of R from 401 to 376 Ω.
- Left out from the same thesis: a directional coupler (slanted edges, lengths missing) and a filter in a waveguide (needs side walls).

## What explains the differences

- **Mesh of the reference (2, 4, 5).** With one cell across each narrow line and no narrow edge cells, pymom comes much closer to Momentum:
  lower edge of circuit 4 2.045 (Momentum 2.059), stopband of circuit 5 23.9 MHz wide (24; refined 28.6), pass band of circuit 2 257 to 273 MHz
  (268). Circuit 3 is the only one whose thesis says that Momentum's edge mesh was on, and there the refined result agrees.
  A strong hint, not a proof: the theses do not show their meshes.
- **Metal thickness (7).** 35 um copper beside lines of 0.10 to 0.35 mm. Strips widened by 0.054 mm by hand give 1.722 GHz. The zeros are
  not explained by it. pymom has no model of the thickness yet.
- **Built boards.** In circuit 7 the measurement lies a further 4 % above HFSS, in circuit 3 2 % below both simulations. Etching, milling and
  the tolerance of the board material are not known.

## Limits of this comparison

- Curves without printed numbers were read from the figures, to about 1 MHz per pixel at best.
- Missing dimensions were settled by Claude: the board thickness of circuit 4 is not in its thesis, and 1.27 mm was chosen because it fits
  better than 0.635 mm. In circuit 2 text and drawing disagree on one opening; the text was followed. **These two are therefore weaker tests.**
- Circuits 2 and 5 had not fully settled: S still changed by 0.03 to 0.07 in the last refinement, at steep edges.
- The depth of the dip of circuit 6 does not agree (-14 dB; Momentum -25 dB, measured below -35 dB). A gap of 0.2 mm gives -20 dB at 5.489 GHz;
  the thesis names both gaps. Depth is sensitive: -14 and -25 dB are |S11| = 0.20 and 0.06.
- The ground plane is infinite in pymom; circuit 1 was calculated without metal loss.
- The measured curves of circuit 5 were left out: the thesis itself blames the milling for them.

## Sources

1. IndieRF, "Free planar EM simulators compared", https://www.indierf.com/notes/free-planar-em-simulators-compared (read 2026-12-25)
2. M. Farhat, PhD thesis, London Metropolitan University, 2010, ch. 4, https://repository.londonmet.ac.uk/8303/1/851186.pdf
3. F. Andrés García, bachelor thesis, Universitat Autònoma de Barcelona, 2025, https://ddd.uab.cat/pub/tfg/2025/318666/TFG_Ferran_Andres_Garcia.pdf
4. P. Vélez Rasero, final-year project, Universitat Autònoma de Barcelona, 2007, https://ddd.uab.cat/pub/trerecpro/2007/hdl_2072_5333/PFCVelez.pdf
5. L. A. Hu, master thesis, Linköping University, 2026, ch. 6, https://liu.diva-portal.org/smash/get/diva2:2087391/FULLTEXT01.pdf
6. J. P. Sánchez Ripoll, master thesis, University of Gävle, 2012, https://hig.diva-portal.org/smash/get/diva2:539311/FULLTEXT01.pdf
7. D. M. Sheen, PhD thesis, Massachusetts Institute of Technology, 1991, sec. 3.4, 3.5 and 4.3, https://dspace.mit.edu/handle/1721.1/13880
