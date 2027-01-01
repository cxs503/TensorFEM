# CASE — GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE, round-3 reopen (m21648 see-through)

Anchor `GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE`. Repository TensorFEM. The owner
closed the original PR on 2026-11-05; the round-2 reopen pass landed as mission
m21648 (PR **#1061**, merge commit `c0077293`). This note is the round-3
"管到底" pass: an independent see-through of the four m21648 deliverables as
they stand on `main`, with the one item the round-2 pass had to leave open —
the registered slow-lane gate had never been executed — now closed **with
first-hand evidence**. Every number below is injected from
`docs/grillage_round3_reopen/round3_reproducibility.json` (produced by
`scripts/verify_grillage_round2_repro_round3.py` on cluster job `cj18269`,
protocol pre-declared in the driver header); none is typed by hand.

## 1. The four m21648 deliverables are on `main`

| file | verified present | landed in |
| --- | --- | --- |
| `docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round2-reopen.md` | yes (117 lines) | `c0077293` (#1061) |
| `docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round2.md` | yes (222 lines) | `c0077293` (#1061) |
| `tests/slow_lane_manifest.txt` (+1 line) | yes (line 78 registers the slow test) | `c0077293` (#1061) |
| `tests/test_grillage_plastic_doc_artifact_gate.py` | yes (230 lines, 5 fast + 1 slow test) | `c0077293` (#1061) |

## 2. Pre-declared protocol (fixed before the run)

1. Fast lane: `tests/test_grillage_plastic_doc_artifact_gate.py -m "not slow"`
   must pass. Result: **5 passed, 1 deselected, 1 warning in 0.21s** (0.54 s).
2. Slow lane: `test_round2_report_numbers_reproduce_from_current_code` is run
   exactly as landed, once, no re-run on failure. Result: **FAILED**
   (rc 1, 58.3 s) — first execution of
   this gate since it was registered; the round-2 pass submitted it twice and
   both jobs stayed queued.
3. Diagnosis (both variants run regardless, to separate root causes):
   * `as_main` — one fresh `run_grillage_plastic_verification` call, module as
     checked out;
   * `plate_mid` — one fresh call with `MemberSection` patched to default
     `web_origin="plate_mid"` (the convention the round-2 report was published
     with, before the round-7 junction fix moved the default to
     `plate_bottom`).
   Pass bands fixed in advance: printed cells have 3 decimals in MPa, so
   agreement means `|fresh_Pa/1e6 − printed| ≤ 1.1e-3`; gate-table cells
   (native units) agree at relative deviation ≤ 1e-5 (the landed test's own
   band). Stopping rule: single run per variant.

## 3. First-hand result: the slow-lane gate is RED on `main`, for two independent reasons

The landed test fails at its first case-study assertion — the report prints
**MPa** while the module emits **Pa** (`assert 2.165 == 2165000 ± 1e-3` shape),
which is a defect of the m21648 test itself: it was registered without ever
having been executed. Behind that first failure sits a second, deeper defect:
since the round-7 junction fix (m21686) `MemberSection` defaults to
`web_origin="plate_bottom"`, so the module no longer reproduces the
`plate_mid` convention the round-2 report was written with.

Diagnostic `as_main` (module as checked out, cells converted Pa→MPa):
**14 of 49 compared cells fall outside the band**; the
plate-field column is untouched (it does not depend on the member convention)
but every member-grillage cell drifts:

| cell | printed | fresh (converted) | rel. dev | within 1.1e-3 band? |
| --- | --- | --- | --- | --- |
| `case_panel_MPa` | 2.165 | 2.16484 | 0.008 % | yes |
| `case_grillage_MPa` | 6.938 | 7.19536 | 3.709 % | **NO** |
| `case_ultimate_MPa` | 2.165 | 2.16484 | 0.008 % | yes |
| `case_margin` | 0.541 | 0.541209 | 0.039 % | yes |
| `longitudinal_stiffener_p_ult_MPa` | 118.26 | 124.725 | 5.467 % | **NO** |
| `longitudinal_stiffener_first_hinge_MPa` | 64.373 | 67.8962 | 5.473 % | **NO** |
| `transverse_frame_p_ult_MPa` | 6.938 | 7.19536 | 3.709 % | **NO** |
| `transverse_frame_first_hinge_MPa` | 6.938 | 7.19536 | 3.709 % | **NO** |

Worst relative drift 5.47 % (`longitudinal_stiffener_first_hinge_MPa`) — far above the 3 %
acceptance line, so this is not a rounding artefact.

Diagnostic `plate_mid` (convention pinned back to the report's convention):
**all 49 cells and all 21 gate rows fall inside
their pre-declared bands** — worst cell deviation 5.27e-04
(`sens2_ultimate_MPa`), worst gate relative deviation 3.03e-06
(`V5b_elastic_midspan_deflection`). With the convention pinned, the current code
reproduces the round-2 report to printing precision; the module's own 33 gates
stay green in both variants (`n_failed = 0`), confirming
they are convention-invariant (solver and closed form share the section).

## 4. Error judgement of the gated quantities

| quantity | worst evidence | < 3 % ? |
| --- | --- | --- |
| round-2 report vs current code, `plate_mid` convention (49 cells + 21 gate rows) | worst cell 5.27e-04 abs, worst gate 3.03e-06 rel | yes |
| round-2 report vs current code, as-checked-out (`plate_bottom`) member cells | 5.47 % (`longitudinal_stiffener_first_hinge_MPa`) | **NO** |
| module's own 33 gates (both conventions) | `n_failed = 0` | yes |

The second row is the honest finding of this pass: **as checked out today, the
module no longer reproduces the published member-grillage numbers**; the
published governing values (plate-field column, ultimate state, margin) are
unaffected because the plate field governs and does not depend on the member
convention.

## 5. Disposition and overlap declaration

The two defects have a known fix, already implemented and first-hand verified
here (the `plate_mid` variant is exactly the fix's semantics): the unit
conversion and the `web_origin="plate_mid"` pin, plus a committed-evidence
sync test, exist on the **active branch `agent/m37809`** ("reopen #1264 round
2 — close the round2-reopen open items", not yet merged at the time of this
pass). Per the small-step discipline this pass therefore **does not touch**
`tests/test_grillage_plastic_doc_artifact_gate.py`,
`src/tensorfem/grillage_plastic_verification.py`, `docs/grillage_plastic_collapse/`
or the round-2 documents — all of them are hot files of that open branch —
and records the overlap here instead. This pass adds only: this document, the
pre-declared driver `scripts/verify_grillage_round2_repro_round3.py`, and the
zero-hand-typed evidence JSON. If `agent/m37809` is abandoned, its diff should
be re-landed from §3's evidence rather than re-derived.

## 6. Reproduction

```
PYTHONPATH=src python3 scripts/verify_grillage_round2_repro_round3.py \
    --out docs/grillage_round3_reopen/round3_reproducibility.json
PYTHONPATH=src python3 -m pytest tests/test_grillage_plastic_doc_artifact_gate.py -q -m "not slow"
PYTHONPATH=src python3 -m pytest tests/test_grillage_plastic_collapse.py -q
```

Job `cj18269` (4 cores, 3.6 min wall) produced the JSON on node m22 from this
worktree staged at commit `652c2bb8` (= `main` head at submission); the
job-side `git rev-parse` is empty because the stage is a tarball, so the
commit is recorded in the JSON's `environment.commit_note`.
