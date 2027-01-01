# Results file format `pymom-results-1`

Status: draft 2, 2026-12-09 (draft 2: triage of the conformance reviews: settings key `reported`, writer refusals of the de-embedding, port numbering D113. Draft 1: design session; Q290 (a) with the user's condition "the format
must be documented clearly, from this we can easily change format later"). Target:
`spec/formats/results-file.md`. Presentation only (Q253, Q260, Q262): no physics, no register
entry, no accuracy setting. Every value in the file is a value pymom returned; this document
says where it is stored and in what form, not how it is computed.

This file is the **one definition** of the format. Code (`pymomview/results.py`) and work
packages point here; a package that changes the format changes this file first (Sec. 6).

## 1. Container

One NumPy `.npz` file (`numpy.savez`, uncompressed, no pickled objects: it must load with
`allow_pickle=False`). Written at exactly the path given (no suffix added). The suffix `.npz`
is a convention, not checked.

The file holds named arrays (Sec. 2) and one of them, `meta`, is a 0-d string array holding a
JSON object (Sec. 3). Sizes used below:

| symbol | meaning |
|---|---|
| F | number of frequencies, ≥ 1 |
| M | number of ports |
| N | number of rooftops (basis functions) of the mesh |
| P | number of cells of the mesh |

Units are SI (spec/conventions.md Sec. 2): m, Hz, Ohm, A. Ports are numbered by their
0-based index (conventions.md Sec. 9, D113); 1-based numbers are presentation only. Complex arrays are `complex128`,
real arrays `float64`, index arrays `int64`.

## 2. Arrays

### 2.1 Required (every file)

| key | dtype, shape | unit | content | source |
|---|---|---|---|---|
| `cells` | float, (P, 5) | m | per cell (x0, y0, x1, y1, z); row index = cell index; x0 … y1 on the mesh grid (k / G, G of Sec. 3.3) | `pymom.mom.Mesh.cells` |
| `rooftops` | int, (N, 3) | – | per rooftop (plus, minus, axis): cell indices of S⁺, S⁻; axis 0 = x, 1 = y; row order = basis index | `Mesh.rooftops` (AD-123a, D42) |
| `freqs` | float, (F,) | Hz | the frequencies, in the order computed | caller |
| `z` | complex, (F, M, M) | Ohm | port impedance matrix Z, not symmetrised | `PortImpedance.z` |
| `s` | complex, (F, M, M) | – | S for `z0` at every port | `pymom.ports.s_matrix(z, z0)` (D60) |
| `x` | complex, (F, N, M) | A | X = C⁻¹B, column m: the rooftop coefficients with port m driven by its unit filament current | `PortImpedance.x` |
| `z0` | float, () | Ohm | the reference impedance of `s` (real, > 0, one for all ports) | caller |
| `ports` | float, (M, 4) | m | per port (x, y, z_g, z_p) of the filament; row p is port index p (D113) | `pymom.ports.FilamentPort` objects (AD-150) or rows (x, y, z_g, z_p), as given to the writer |
| `meta` | str, () | – | a JSON object, Sec. 3 | `write_results` |

Not stored: the stack, the port feed size `s` and probe radius `r_0`, the matrices B, C, Z_dir.
A reader rebuilds the mesh from `cells` on the grid of Sec. 3.3 and refuses the file if the
rooftops it builds differ from `rooftops` (the rooftop order is part of the meaning of `x`).

### 2.2 Optional group "de-embedding" (WP-07e-1v)

Present exactly when the run was de-embedded (port-excitation.md Sec. 4.6). Both arrays or
neither, and present exactly when `meta` holds the key `"deembedding"` (Sec. 3.2).

| key | dtype, shape | unit | content | source |
|---|---|---|---|---|
| `z_d` | complex, (F, M, M) | Ohm | Z_D between the reference planes | `Deembedding.z_d` |
| `s_d` | complex, (F, M, M) | – | S_D = s_matrix(Z_D, z0), same `z0` as `s` | `Deembedding.s_d` (D60) |

A port without feed line has its filament as reference: its rows and columns of Z_D refer to
the filament (port-excitation.md Sec. 4.6 a.5).

## 3. `meta` (JSON object)

Written with `json.dumps(..., sort_keys=True)`. JSON forms used throughout:

- **complex number**: a list `[re, im]` of two numbers (Q291 (a)); exception: inside
  `settings` objects (Sec. 3.1, `settings` keys of Sec. 3.2) complex values are their Python
  `repr` string (the form WP-V1 stores; changing it would change the format, Sec. 6);
- **None**: `null`; **tuple**: list; **NumPy scalar**: plain number;
- **settings objects**: as `_json_safe` gives them: keys as strings (a non-string key by its
  `repr`), values as above, any other object by its `repr` string.

### 3.1 Required keys

| key | JSON type | content |
|---|---|---|
| `format` | string | exactly `"pymom-results-1"`; a reader refuses any other value |
| `settings` | list of F objects | per frequency, the settings the caller gave (normally `PortImpedance.settings`: the non-default settings, D50). One key is defined: `"reported"` (optional), a list of strings, the reports of that frequency's solve the caller wants shown (e.g. the `reported` of `z_matrix` and `PortImpedance`: λ_g/10, D55, D61, D62); reports about one port in the D113 form `port <p>: …`. Readers show it in full; they search no other key or string for reports |
| `pymom_version` | string or null | the installed pymom version |
| `git_commit` | string or null | the commit of the pymom repository, if available |
| `date` | string | UTC time of writing, ISO 8601, seconds |

### 3.2 Optional key `deembedding` (with the arrays of Sec. 2.2)

An object, the record of the de-embedding (port-excitation.md Sec. 4.6 "Results file"). Lengths
in m, frequencies in Hz. Keys:

| key | JSON type | content | source |
|---|---|---|---|
| `z0` | number | equal to the array `z0` | `Deembedding.z0` |
| `condition` | list of F numbers | cond(A − Z_M C) per frequency (reported, D24) | `Deembedding.condition` |
| `asymmetry` | list of F numbers | \|Z_D − Z_Dᵀ\|/\|Z_D\| per frequency (reported, D24) | `Deembedding.asymmetry` |
| `kinds` | list of *kind* objects | the distinct feed-line kinds, in order of the first port that uses each | `Deembedding.kinds` |
| `ports` | list of M entries | per port: `null` (no feed line) or a *port* object | `.planes`, `.coupling`, `.d_c` |
| `reported` | list of strings | the N6 reports | `Deembedding.reported` |
| `settings` | settings object | the non-default de-embedding settings (D50) | `Deembedding.settings` |
| `calibrations` | list of *calibration* objects | every calibration given, in the order given | `Calibration` |

*kind* object (`FeedKind`): `width`, `cell_length`, `z_p`, `z_g` (numbers), `cells_across`,
`length_cells` (integers), `s`, `r_0` (number or null); `across` (list of `cells_across` + 1
numbers, m from the port point) only when the kind has offsets (`across` not None, WP-09b-2; they can be equal), else absent:
files written before stay valid.

*port* object: `kind` (index into `kinds`), `axis` (`"x"` or `"y"`), `plane`, `end` (the
coordinates on `axis` of the reference plane and the line end), `cells` (list of indices into
the array `cells`, in `FeedLineCells.cells` order: along-index outer from the line end to the
plane, across-index inner ascending), `coupling` (list of cell indices, sorted; the D109
report; empty list when none), `d_c` (number).

*calibration* object (`Calibration`): `kind` (index into `kinds`), `length`, `n_g`, `f_max`,
`ell_1`, `ell_2` (numbers), `f_s` (number or null), `scale_box` (*box* or null),
`scale_error` (complex or null), `scale_reported` (list of strings), `feed_cells` (integer),
`settings` (settings object), `points` (list of *point* objects, ascending `freq`).

*point* object (`CalibrationPoint`): `freq`, `box` (*box*), `line_1`, `line_2` (*line*),
`self_check` (*self-check*), `half_wave`, `reported` (lists of strings; D108).

*box* object (`ErrorBox`): `a`, `b`, `c`, `d` (complex; b in Ohm, c in S), `asymmetry_z`,
`asymmetry_i` (number or null).

*line* object (`LineParameters`): `available` (boolean), `gamma` (complex, 1/m), `z_c`
(complex, Ohm), `eps_eff` (complex), `gain` (boolean); the last four `null` when not available.

*self-check* object (`SelfCheck`): `delta_gamma`, `delta_z`, `beta_ell_1` (number or null),
`shift` (complex, m, or null).

Not stored: `CalibrationPoint.z_std`, `check_1`, `check_2`, `settings`; `Calibration.stack`.

### 3.3 Optional key `grid` (WP-09a-1)

An integer: the grid of the mesh in steps per metre (conventions Sec. 2, D114). Written exactly
when the mesh's grid is not 10^9. A file without the key means **10^9 steps per metre**; this
number belongs to version 1 of the format, not to pymom's default (`pymom.mom.GRID`), so a
later change of that default does not change the meaning of a file. A reader rebuilds the mesh
with it (Sec. 2.1). An optional group of one key (Sec. 6).

## 4. Reader rules (`read_results`)

A reader refuses (ValueError naming the reason) a file that:

1. lacks any required array (Sec. 2.1), or has an array not listed in Sec. 2 (Q295 (a));
2. has a `meta` that is not a JSON object, a `format` other than `"pymom-results-1"`, lacks a
   required key of Sec. 3.1, or has a top-level key not listed in Sec. 3 (Q295 (a));
3. has rooftops that differ from those `pymom.mom.Mesh` builds from `cells`;
4. has only part of an optional group, or a `deembedding` that is not a JSON object (Sec. 2.2: `z_d` without `s_d`, the arrays without the
   record, or the record without the arrays);
5. has a `grid` (Sec. 3.3) that is not a JSON integer 1 … 2^53 (the refusal of
   `pymom.mom.Mesh`; `8.0`, `true` and `"8"` are not integers).

Keys inside the de-embedding record and inside settings objects are not checked by the reader
(the writer is the only producer; the record's tests check it field by field).

## 5. Writer rules (`write_results`)

Shapes and types as in Sec. 2 and 3 are checked before anything is written; a refused call
leaves no file. The meta returned by the writer equals the meta a reader gets back (round trip
through `json`). Arrays round-trip exactly; settings come back in their JSON form (Sec. 3), not
as the Python objects given.

With a de-embedding the writer also refuses (ValueError naming the cause):

1. a de-embedding whose port count differs from the run's M: `planes`, `kinds`, `coupling`,
   `d_c` of length M, `z_d` and `s_d` of shape (F, M, M);
2. a port whose `planes[p]`, `kinds[p]`, `coupling[p]` and `d_c[p]` are not all set or all None;
3. `calibrations` that is a str, bytes, dict or set, or not iterable, or whose items are not
   `Calibration` (any other iterable is taken as a list, in its order); a non-empty
   `calibrations` without a de-embedding;
4. two points of one kind at the same frequency among the given calibrations;
5. a calibration point whose `box` is not an `ErrorBox`, whose `line_1` or `line_2` is not a
   `LineParameters`, or whose `self_check` is not a `SelfCheck`;
6. the refusals listed in WP-07e-1v Sec. 4.1 (frequencies, z0, kinds without points, cell
   indices).

## 6. Changing the format

- **Version stays `pymom-results-1`** when an **optional group** is added: new arrays and/or
  new top-level `meta` keys that are present together or not at all, so that every file valid
  before stays valid and means the same. The group gets a subsection in Sec. 2 and 3 naming
  the package that added it. Readers older than the group refuse files that carry it
  (rule 1, 2 of Sec. 4): no old reader silently shows part of a file.
- **Version becomes `pymom-results-2`** (and so on) for every other change: a required key
  added, removed or renamed; a shape, dtype, unit, sign, order or meaning changed (also the
  JSON form of a value, e.g. complex in `settings`); a value moved between arrays and `meta`.
  The new version gets its own document (`results-file-2.md`); this one stays as the
  definition of version 1. Whether readers keep accepting version 1 is decided with the
  change.
- Order of work: this document first (design session, accepted into `spec/`), then the work
  package that implements it, which names this document in "Read before starting".
- **Keys inside `settings` objects** are not checked by the reader (Sec. 4). Defining one (as
  `"reported"`, 2026-12-09) keeps the version: every file stays valid. Older files keep their
  reports under other keys, which the viewer no longer shows.

## 7. History

| date | change | package |
|---|---|---|
| 2026-12-08 | version 1: Sec. 2.1, 3.1 | WP-V1 (Q259 (a)) |
| 2026-12-09 | optional group "de-embedding": Sec. 2.2, 3.2; reader rules of Sec. 4 written down, unknown keys refused (Q295) | WP-07e-1v (Q290, Q291) |
| 2026-12-09 | adopted from the WP-V1 conformance review (were not in WP-V1): `format` key and its refusal, UTC `date`, stored-rooftops refusal, settings JSON forms, `ports` as objects or rows, the returned meta; new: settings key `reported` (U3), writer refusals Sec. 5 items 1–5, record must be a JSON object, port numbering D113 | triage 2026-12-09; WP-07e-1v fix round 1, WP-V1-07d-fix |
| 2026-12-15 | optional key `grid` (Sec. 3.3: absent = 10^9 steps per metre), `cells` on the mesh grid (Sec. 2.1), reader rule 5 | WP-09a-1 (Q302 (a); review WP-09a finding 6) |
