# m36809 — implicit IBM/Aitken convergence follow-up: experiment plan

## Decision and alternatives

The m21294 deliverables are already present on `main` through PR #1034, while the
reopened task points at closed PR #1241.  A duplicate re-add would therefore be an
empty change.  The follow-up decision is whether to harden and re-synchronise the
existing measurement chain.

Alternatives considered:

1. **No change** — correct if the current evidence, tests, and report are already
   mutually consistent.
2. **Regenerate evidence only** — repairs stale numbers but leaves the fallback
   branch selection embedded and weakly tested.
3. **Harden fallback selection, regenerate evidence, and synchronise reports** —
   selected because the checked-in evidence predates the damped-LS fallback fix,
   and the existing fallback test never forces the fallback branch.

## Hypothesis

The current `evidence.json` was produced before the period fallback fix.  A fresh
run with the current code will change `B_c32_L288` from
`mass_ratio_source = zero_crossing` to `damped_ls_fallback`, reducing its
coupled-frequency error from 15.01% to approximately 11.4%, while leaving the
other configurations unchanged up to deterministic solver repetition.

## Metrics and unit of analysis

- Unit of analysis: one benchmark configuration, plus one repository test run.
- Primary metrics: `mass_ratio_source`, `period_primary`, `f_ratio_error`, and
  the count of passing tests.
- Consistency metrics: every number in the generated Markdown/report must be
  injectable from `evidence.json`; no hand-transcribed result tables.
- Scope metric: at most 10 changed files and no changes under `src/`.

## Baseline and control

- Baseline: the existing `benchmarks/xval_implicit_ibm_aitken_convergence_artifacts/evidence.json`
  generated 2026-11-15, including `B_c32_L288 = 15.01%` with zero crossings.
- Control: all non-`B_c32_L288` configurations in the fresh run.
- Code control: the pure `select_primary_period` helper is exercised for every
  fallback branch without relying on a particular LBM trajectory.

## Predeclared thresholds and stopping rule

- Targeted suite: all 13 tests in `tests/test_ibm_aitken_convergence.py` pass.
- Full suite: run all collected tests; any failure is reported honestly and is not
  hidden by changing assertions.
- Benchmark: `B_c32_L288` must use `damped_ls_fallback` and have
  `f_ratio_error < 0.15`; the 3% gate remains a report item, not a tuning target.
- Reproducibility: fresh evidence must contain `workers` and `period_primary`, and
  the report must state the actual worker mode.
- Stop after one full 13-configuration benchmark run and one full-suite run; do
  not tune thresholds or select a favourable run.

## Variables, confounders, and controls

- Changed variable: period-estimator selection and evidence/report synchronisation.
- Controlled variables: geometry, lattice viscosity, amplitude, marker density,
  solver code, and acceptance tolerances.
- Confounders: worker count changes wall time but not per-case results; cases are
  sorted before analysis; numerical repetition is deterministic for this CPU
  path, so one run is a reproducibility check rather than a statistical sample.
- Measurement error: period estimates are compared through the recorded
  `period_primary`, estimator source, and estimator spread.

## Repetition rationale

The solver and analysis are deterministic.  One complete 13-case run is therefore
sufficient to test reproducibility of the artifact chain; it does not estimate
physical uncertainty.  The full test suite supplies the software regression
check across the repository.

## Environment and provenance

Record Python, NumPy, pytest, platform, command, worker count, and wall time in the
final verification note.  Raw results remain in `evidence.json`; figures are
rendered from those same cases.

## Analysis plan

Compare baseline and fresh JSON fields programmatically.  Rebuild Markdown and the
report payload from the fresh JSON, then check that the reported `B_c32_L288`
source/error and the global 3% verdict match the JSON exactly.

## Safety and resource limits

No production service or solver core is modified.  The benchmark is submitted to
the compute queue with 8 cores; the full test suite is submitted with 32 cores.
No threshold is relaxed to obtain a pass.

## Interpretation limits

This follow-up verifies the measurement and reporting chain.  It does not prove
physical model validity, does not resolve the viscous boundary layer, and does not
turn a 3% failure into a pass.  The existing periodic-box and extrapolation
limitations remain in force.

## Execution record and results

### Environment

- Local targeted run: Python 3.11.6, NumPy 2.4.6, pytest 9.2.0, Linux loongarch64.
- Cluster collection: Python 3.12.11; 9,417 tests collected.
- Benchmark: `cj17854`, 8 workers, wall 1831.9 s, generated
  `2026-12-30T15:11:34Z`; 13 configurations.
- Quick smoke: 4 configurations, 2 workers; all completed.

### Baseline-to-fresh comparison

The predeclared hypothesis was **partially falsified**.  `B_c32_L288` did switch
from `zero_crossing` to `damped_ls_fallback`, but the fresh period is 663.50 and
the error is 9.57%, not the predicted 677 / 11.4%.  The reason is visible in the
current protocol: `B` cases with `c >= 32` and all `D` cases use 3600 steps,
whereas the old artifact used 1800 steps.  Four configurations change relative
to the baseline; nine are numerically unchanged.

| case | old source | old ratio | old error | new source | new ratio | new error |
|---|---|---:|---:|---|---:|---:|
| `B_c32_L288` | `zero_crossing` | 2.0255 | 15.01% | `damped_ls_fallback` | 1.5943 | 9.57% |
| `B_c48_L432` | `multiharmonic_ls` | 1.3396 | 5.82% | `zero_crossing` | 1.3178 | 5.47% |
| `D_c32_L432` | `multiharmonic_ls` | 1.3832 | 6.49% | `damped_ls_fallback` | 1.2748 | 4.79% |
| `D_c48_L576` | `zero_crossing` | 1.3296 | 5.66% | `damped_ls_fallback` | 1.1933 | 3.44% |

### Decision metrics

- Targeted suite: **13 passed** in 20.34 s (post-rebase run on current `main`).
- Measured 15% gate: **13/13 pass**.
- Measured 3% gate: **0/13 pass**; the finest error is 3.44% at `D_c48_L576`.
- Extrapolated joint-fit limit: **5.84%**, still above 3%.
- Blind prediction: `D_c32_L432` 13.80%, `D_c48_L576` 18.00%; the latter fails
  the 15% blind gate.
- No threshold or assertion was relaxed after seeing the results.

### Deviations and failed attempts

- The first cluster benchmark used `python`, which is absent on the node
  (`rc=127`); it was resubmitted with `python3`.
- The first parallel full-suite command used `pytest -n`, but the cluster lacks
  `pytest-xdist`; the final full suite is file-sharded instead.
- The cluster lacks the locally installed `tensorlbm` and `pytest-timeout`;
  temporary copies were staged for the test job and are not part of the change.
- A local single-case probe hit the 120 s tool limit and was killed; no result
  from that attempt was used.
- The initial single-`B_c32` hypothesis did not account for the 3600-step
  protocol already on current `main`; the full 13-case rerun exposed this and
  is the authoritative artifact.

### Full-suite status — honest FAIL

The repository has 701 test files.  They were balanced into eight file shards by
source size.  Four shards completed on x86_64 nodes:

| shard | job | node | failed | passed | skipped | errors | wall |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | `cj17872` | `m22` | 20 | 1216 | 1 | 0 | 1209.66 s |
| 4 | `cj17876` | `a100` | 11 | 1126 | 0 | 3 | 891.95 s |
| 5 | `cj17877` | `a100` | 18 | 1154 | 10 | 0 | 942.16 s |
| 6 | `cj17878` | `a100` | 33 | 1189 | 3 | 6 | 585.12 s |
| 7 | `cj17879` | `a100` | stopped | — | — | — | 37.5 min |

No failure in the completed shards is in `tests/test_ibm_aitken_convergence.py`.
The failures are outside the changed paths.  A local serial reproduction also
failed `tests/test_board_audit_m15555_sphere.py::test_audit_generator_check_is_clean`;
both that test and `scripts/audit_m15555_sphere_board.py` are byte-identical to
`main`, so this is a pre-existing repository failure rather than a regression
from this change.

Shards 1–3 could not be completed: repeated assignments to the loongarch64 node
`n330` ended in native segmentation faults in PyTorch/elasticity tests.  An
architecture guard (`uname -m == x86_64`) was added, but the scheduler continued
to assign those retries to `n330`, where they exited with code 42 before running
tests.  No result from those attempts is counted as a pass.

**Full-suite verdict: FAIL / incomplete.**  The targeted suite passes (13/13),
but the repository-wide suite does not.  This limitation is not hidden or
repaired by changing unrelated tests.

### Published report

Mission report `40390` was published for `mission_id=36809` with six embedded
figures and a 220,159-byte payload (below the 250 KB report-gate limit).
