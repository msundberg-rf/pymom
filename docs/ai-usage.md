# AI usage in pymom

Status: draft 2, covers 2026-11-12 to 2026-12-25; comparison with published circuits added 2027-01-01. Sources: git log, session records of Claude Code, review ledger, diary.
Purpose: to tell users openly how pymom was made and how far it can be trusted. Update it when a model, a kind of use or a check changes.
"The author" is the human author of pymom.

## 1. Summary

pymom has been developed with Claude (Anthropic), used through Claude Code, since the first day. Claude wrote the specifications,
the derivations, the code, the tests and the documentation, and reviewed them in separate sessions. The author set the
requirements and the scope, supplied sources, and decided between the options that Claude proposed, in most cases as
Claude recommended. The results are checked against closed forms, published values, an outside program and independent
high-precision calculations (Sec. 4). The author's own verification of the material is recorded in Sec. 5 and has **not started**.

## 2. Tools and models

| tool | model | period | used for |
|---|---|---|---|
| Claude Code | Claude Fable 5.2 | 2026-11-12 to 11-16 | first design: conventions, ladder, algorithm specs, port spec, first code (WP-01) |
| Claude Code | Claude Opus 5.5 | 2026-11-12 to 12-22 | most of the project: specs, derivations, work packages, code, tests, reviews |
| Claude Code | Claude Opus 5.6 | from 2026-12-22 | the same uses: matrix fill, border rule, frequency sweep, mesher, diary |
| Claude Code | Claude Sonnet 5.5 | 2026-11-12 to 12-22 | code of the detour path (WP-04a), some fixes, indexing of sources, smaller tasks |
| Claude Code | Claude Haiku 5.5 | 2026-11-24 to 12-13 | four short helper tasks; content not looked up |

- Periods are the first and last day in the session records.
- Every commit except merges names a Claude model as co-author. The git author is always the author's account, also where
  Claude wrote the content, so the author field does not show who wrote a line.
- Other AI tools: none found in the records. The author has to confirm this.

## 3. What the AI did, and what the human did

"Human" lists only what the records show.

| part | AI | human (the author) |
|---|---|---|
| requirements and scope | worked them out in detail | set them: multilayer boards, accuracy control for the end user, triangles must stay possible, microstrip first, no slots for now, no DCIM |
| sources | searched the literature, transcribed equations with number and page | supplied and approved papers |
| choice of methods | proposed options with a recommendation | decided; mostly as recommended (see the diary) |
| own ideas | - | among others: matrices at a few frequencies and interpolation, mirror symmetry, rotated microstrip as a benchmark |
| equations, derivations, specs | wrote them | moved accepted files into `spec/`; no check of the mathematics on record |
| code | wrote it | no line-by-line review on record |
| tests | wrote them; tolerances proposed | decided the tolerances that came up as questions |
| reviews | separate sessions, some of them without seeing the first derivation | decided on open findings |
| documentation, diary | wrote them | set format and content |
| paper text | none yet | none yet |

## 4. How the output was checked

| check | what it shows | what it does not show |
|---|---|---|
| closed forms and limits (homogeneous medium, image in a metal plane, Sommerfeld identity) | kernels and integration right where an exact answer exists | general boards |
| identities (reciprocity, symmetry, splitting a layer, differential equation) | the code is consistent | a wrong factor that keeps the identity |
| high-precision references (mpmath) | the integration, also at low loss | an error in the formula that both share |
| empymod, an outside program | fields with strong loss: worst error 2.3e-6 | the normal low-loss case, where empymod is not accurate enough; a metal ground |
| L-shaped patch of M1989, published | three resonances within 2 % | port values, S-parameters, other boards |
| ten published circuits, eight of them measured (`docs/comparisons.md`); dimensions and curves read, calculated and judged by Claude | frequencies within about 1 % of other simulators in most circuits | the larger differences, up to 3.8 %, are explained only in part; missing dimensions were chosen by Claude |
| two check lines in the calibration | the de-embedding is consistent | agreement with an outside value |
| mesh refinement | convergence | an error common to all meshes, since pymom is its own reference |
| old code beside new | a faster method gives the same answer | whether the old answer was right |
| deliberate errors put into the code | whether the tests notice them | errors nobody thought of |
| review by a separate AI session | errors that the first session missed; several were found | it is not a human review, and the models may share blind spots |

Reviews are listed in a ledger among the working notes, which are not published. Some rows there are still marked "?", not audited.

## 5. What a human has verified personally

Filled in **only by the author**. A row means: read, understood and checked by a person, and how.
Suggested order: the verification ladder, from rung 1 upwards.

| part | what was done | by | date |
|---|---|---|---|

## 6. Known gaps

- Section 5 is empty.
- No de-embedded line has been compared with an outside value. The test against Hammerstad's formulas was asked for on 2026-12-08.
- The low-loss case has no outside program as a check, only closed forms and high-precision references.
- The "?" rows in the review ledger.
