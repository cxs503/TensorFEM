# CASE — GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE, round-1 reopen (PR #1266)

Anchor `GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE`. Repository TensorFEM. Owner closed
PR **#1266** on 2026-11-05; this note is the round-1 reopen accounting ("管到底",
first pass): what of #1266 is already in `main`, what drifted since, and what this
pass fixed. Every number in §3 was produced by the commands in §5 on this worktree
(`agent/m37854`), not typed by hand.

## 1. Status of the #1266 deliverable in `main`

The mission names the matured deliverables of m21686. All of them are on `main`
(verified with `git show --stat 47ece5a0` and `git log main -- <path>`):

| file | landed in |
| --- | --- |
| `benchmarks/grillage_section_junction.py` (+685) | `47ece5a0` (m21686), merged as #1063 |
| `docs/AUDIT-GAP-PP-5-GRILLAGE-ULTIMATE-independent-review.md` (+3/−1) | `47ece5a0` (#1063) |
| `docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round3.md` (+3/−3) | `47ece5a0` (#1063) |
| `docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round6.md` (+2) | `47ece5a0` (#1063) |
| `docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round7.md` (+133) | `47ece5a0` (#1063) |
| `docs/assets/grillage_section_junction/fig1_junction.png` | `47ece5a0` (#1063) |
| `docs/assets/grillage_section_junction/fig2_property_change.png` | `47ece5a0` (#1063) |
| `docs/assets/grillage_section_junction/fig3_ultimate_shift.png` | `47ece5a0` (#1063) |
| `tests/test_grillage_section_junction.py` (+167) | `47ece5a0` (#1063), extended by `2aaefab3` |

So the *content* of #1266 reached `main` through PR #1063; nothing of the named
file set was missing. What *had* drifted since the merge is the reproducibility
contract of the round-7 report itself — see §2.

## 2. What this pass changed (minimal, one feature point)

**Defect: re-running the registered benchmark silently deleted a published
record.** `stage_report()` rewrites
`docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round7.md` on every run, but the
**round-8 closure note** (plate re-set 25→26 mm, plate utilizations back under
0.9, regression lock re-tightened; landed with #1086/m21967) had been hand-patched
into the checked-in document *after* generation. A fresh `... junction.py all`
therefore produced a document without the note — the generator and the tree had
drifted apart, and nothing failed when it happened.

1. **The note now lives in the generator.** Item 7 of §5 in
   `benchmarks/grillage_section_junction.py` carries the round-8 closure sentence,
   so regeneration is byte-identical with the checked-in document again.
2. **The invariant is now a test.**
   `tests/test_grillage_section_junction.py::test_round7_report_regenerates_byte_identical_from_checked_in_evidence`
   rebuilds the report from the *checked-in* evidence
   (`docs/grillage_section_junction/differential.json`) via `build_report` and
   requires byte equality with the checked-in round-7 document. Fast lane
   (no solver call, ~0.1 s). Any future hand-edit to the document or stale
   evidence now reddens the suite instead of passing silently.
3. **Evidence refreshed first-hand.** `docs/grillage_section_junction/pytest.txt`
   and the `checks` block of `differential.json` now carry this pass's own runs
   (§3); the test-count line moved 26→32 because `2aaefab3` added junction tests
   after the m21686 evidence was written.

## 3. Verification actually run (this worktree, 2027-01-01)

```
PYTHONPATH=src python -m pytest tests/test_grillage_ice_ultimate.py tests/test_grillage_section_junction.py -q
# 32 passed in 98.56s

PYTHONPATH=src python -m pytest tests/test_grillage_plastic_collapse.py -q
# 10 passed in 81.53s

PYTHONPATH=src python benchmarks/grillage_section_junction.py gates-ice
# {"n_ice_gates": 40, "n_ice_failed": 0}

PYTHONPATH=src python benchmarks/grillage_section_junction.py gates-plastic
# {"n_plastic_gates": 33, "n_plastic_failed": 0}

PYTHONPATH=src python benchmarks/grillage_section_junction.py report
# regenerates differential.json + round7.md; git diff shows only the refreshed
# pytest_summary line — the round-8 note survives regeneration
```

Deliverable-level accuracy (recomputed from the regenerated
`differential.json`, unchanged by this pass): corrected section properties vs the
two non-homologous references agree to ≤9.8e-3 % (R1 thin-slice, worst of
A/centroid/I/Z_p over the six sections) and ≤2.3e-14 % (R2 `tee_section`) — far
inside the 3 % line; the T12 hand-algebra chain stays at ≤4.0e-5 % (§3.4). The
correction itself moves member-governed p_ult by up to +32.66 %, which is the
published result, not an error.

## 4. Not done here (honest boundary)

* The full-suite run (`pytest`) is CI's job; this pass ran the grillage family
  touched by the change plus the new sync test (all green) and left the rest of
  the tree untouched.
* `artifacts/grillage_section_junction/` stage caches are merge-gate filtered by
  design; the tracked evidence mirror is `docs/grillage_section_junction/`.
* The open items listed in round-7 §5.5 (residual stress, web tripping details,
  code comparison, model tests) remain open — this pass changes none of that.
* **Pre-existing `tests/test_slow_lane.py` failures on `main`, untouched here**
  (verified identical on a clean checkout of `main`): the registry entries
  `tests/test_pinched_cylinder.py::test_case_pool_pinched_cylinder_16x16_within_five_percent`
  and `...::test_pinched_cylinder_global_nonlinear_step_below_three_percent` no
  longer name live tests — m21719 (#1065, 2026-11-15) renamed them
  (`..._within_forty_percent`, `..._nonlinear_step`) without re-syncing
  `tests/slow_lane_manifest.txt`, so `test_registry_entries_are_canonical_and_sorted`
  and `test_every_registry_entry_names_a_live_test_function` fail. Fixing that
  registry is a separate one-file change and deliberately kept out of this PR to
  respect the single-feature-point discipline.

## 5. Reproduce

```
git checkout <this branch>
PYTHONPATH=src python -m pytest tests/test_grillage_section_junction.py -q
PYTHONPATH=src python benchmarks/grillage_section_junction.py all
git diff --exit-code docs/   # regeneration must be byte-identical
```

## 6. Round 2 re-delivery (m37878, 2027-01-01)

The round-1 PR (branch `agent/m37854`, commit `d460cf94`) was closed unmerged, so
reopen round 2 re-delivers the identical feature point on top of `main`
(`a1350754`, which is exactly the round-1 base — the change applies verbatim).
§1–§5 above are the round-1 record, kept as written; this section is round 2's
own accounting, produced on worktree `agent/m37878`.

Corrections/additions found first-hand on round 2:

* **The round-1 pytest count was off by one.** Round 1 wrote "32 passed", but the
  tree it committed collects 33 tests in
  `tests/test_grillage_ice_ultimate.py` + `tests/test_grillage_section_junction.py`
  (23 + 10; the tenth junction test is the new sync test itself). Round 2's
  first-hand run gives **33 passed**, and that is what
  `docs/grillage_section_junction/pytest.txt` and the `checks` block of
  `differential.json` now carry.
* Evidence paths in `differential.json` now point at this pass's own worktree
  (`/root/tp-agent/work/m37878/...`), regenerated by `... junction.py report`,
  not copied from round 1.

Round-2 verification actually run (this worktree, 2027-01-01):

```
PYTHONPATH=src python -m pytest tests/test_grillage_ice_ultimate.py tests/test_grillage_section_junction.py -q
# 33 passed in 86.52s
PYTHONPATH=src python -m pytest tests/test_grillage_plastic_collapse.py -q
# 10 passed in 73.23s
PYTHONPATH=src python benchmarks/grillage_section_junction.py gates-ice
# {"n_ice_gates": 40, "n_ice_failed": 0}
PYTHONPATH=src python benchmarks/grillage_section_junction.py gates-plastic
# {"n_plastic_gates": 33, "n_plastic_failed": 0}
PYTHONPATH=src python benchmarks/grillage_section_junction.py report
# git diff vs the round-1 state: only the pytest_summary line and the three
# figure paths move; the round-8 closure note survives regeneration
```

The pre-existing `tests/test_slow_lane.py` registry failures described in §4
remain pre-existing on `main` and remain deliberately out of scope here.
