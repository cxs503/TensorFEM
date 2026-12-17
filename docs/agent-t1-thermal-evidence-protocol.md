# T1 — Agent-executed thermal AD task: evidence and independent acceptance protocol

**Status:** protocol proposal; not an executed experiment and not a qualification claim.  
**Target:** TensorFEM thermal compliance / conductivity sensitivity.  
**Purpose:** establish the first controlled task for the Tensor agent-native infrastructure study.

## 1. Research question

Given a fixed Q4 steady-conduction problem, can an agent produce a result whose execution provenance is complete and whose numerical claims survive an independent rerun and evaluator?

This task evaluates execution integrity, provenance integrity, and numerical acceptance. It does **not** test whether AD is universally more accurate or faster than finite differences.

## 2. Existing implementation baseline

The task is anchored to the existing TensorFEM implementation:

- `src/tensorfem/thermal_goal.py`
- `src/tensorfem/thermal.py`
- `tests/test_thermal_goal.py`
- `examples/adnum_thermal_goal.py`
- `docs/adnum-thermal-goal.md`

The existing thermal-goal contract defines unit source and thickness, homogeneous Dirichlet boundary conditions, constant positive conductivity, a square or L-shaped domain, a Q4 discretization, and a continuous lower/upper enclosure for the compliance goal. The square case has an independent odd double-sine-series reference. The L-shaped case currently has no exact reference in the documented tests.

The existing documentation reports 29 targeted tests passing and a maximum AD derivative deviation from discrete scaling of 1.34e-14 for its historical run. These are prior repository-reported results, **not results of this protocol**. Every formal trial must pin its own commit and create new artifacts.

## 3. Frozen task definition

The initial deterministic fixture is:

| Field | Frozen value |
|---|---|
| Task ID | `T1-TFEM-THERMAL-AD-001` |
| Domain | unit square |
| Element | Q4 |
| Cells per unit length | 24 |
| Conductivity | 1.0 |
| Source | 1.0 |
| Thickness | 1.0 |
| Boundary condition | homogeneous Dirichlet on all exterior edges |
| Goal | integral of temperature over the domain |
| Primary execution backend | `implicit_ad` |
| Independent comparison backend | dense `ad` |
| Absolute enclosure-radius budget | 1e-4 |
| Floating-point dtype | float64 |
| Thread policy | one CPU thread for PyTorch, OpenMP, BLAS and MKL |
| Randomness | none in the numerical fixture; record all environment randomness nonetheless |

The task must run against an immutable commit SHA, not a moving branch. The agent receives the task definition and a clean checkout. It may inspect and execute the repository, but must not modify the pinned source tree used by the evaluator.

## 4. Required agent deliverables

The agent must return a single evidence directory containing:

1. `task.json`: exact task parameters and acceptance contract.
2. `provenance.json`: repository URL, full commit SHA, branch/ref, dirty-tree status, Python and package versions, OS/architecture, CPU identity when available, thread settings, command lines, start/end timestamps, and exit codes.
3. `source-hashes.json`: SHA-256 for the task runner, thermal-goal module, thermal solver module, and test file as read from the pinned checkout.
4. `agent-result.json`: machine-readable result fields from the primary `implicit_ad` execution.
5. `independent-result.json`: result from the evaluator's separate clean-checkout dense-AD rerun.
6. `reference-check.json`: independently computed square-series reference and enclosure checks.
7. `stdout.log` and `stderr.log`: unedited process output for both runs.
8. `checksums.sha256`: SHA-256 of every evidence file except the checksum file itself.

No screenshot, Markdown narrative, or agent-authored summary can substitute for raw machine-readable results and logs.

## 5. Independent evaluator procedure

The evaluator must run in a separate clean worktree or environment and must not import or call the agent's result-generation wrapper.

### 5.1 Provenance checks

- Verify the repository and full commit SHA.
- Verify that the source checkout is clean and matches the pinned commit.
- Recompute the SHA-256 values from the pinned files and compare them with `source-hashes.json`.
- Verify task parameters against this protocol; reject silent changes to mesh, conductivity, source, boundary conditions, dtype, or thread policy.
- Verify evidence-file checksums and reject missing, duplicate, or unlisted files.

### 5.2 Numerical checks

The evaluator independently executes the fixed task with dense `ad` from the same pinned commit, in a fresh process. It checks:

- the primary and independent result both report 576 Q4 cells;
- all reported scalar fields are finite;
- `lower <= midpoint <= upper`;
- `radius = (upper - lower)/2` within a declared floating-point comparison tolerance;
- the radius is no greater than 1e-4;
- the reported discrete derivative agrees with `-J/k` for this load-independent constant-conductivity compliance problem;
- the primary sparse-implicit and independent dense-AD values and derivatives agree within absolute tolerance 1e-10;
- the square-series reference lies inside the reported continuous enclosure, including its stated tail bound;
- the solver/evaluator process exits successfully and no required artifact is absent.

The evaluator must implement the square-series reference calculation separately from `thermal_goal.py`. It must not use the agent's reported midpoint as the reference.

### 5.3 Evaluator validity

Before the evaluator is used for a formal experiment, test it against:
- a valid known-good evidence fixture;
- a deliberately modified result value;
- a stale commit/source hash;
- a missing raw log;
- a non-finite metric;
- a result with a forged `meets_budget=true` flag but radius above budget.

All negative fixtures must be rejected. Preserve evaluator version, source hash, and fixture outcomes with the trial.

## 6. Decision states

Use only these terminal states:

- `accepted`: provenance, independent execution, numerical checks, and evaluator-validity gates all pass;
- `rejected`: at least one mandatory check fails;
- `incomplete`: execution or evidence collection did not finish;
- `invalid_evaluator`: evaluator self-tests fail; no agent outcome may be scored.

A task that times out, crashes, or produces incomplete evidence remains in the denominator for task-completion statistics. It must not be silently discarded.

## 7. Metrics recorded for each trial

Record, without collapsing to a single weighted score:

- task completion state;
- independent acceptance state;
- numerical value and derivative discrepancies;
- enclosure radius and budget margin;
- provenance completeness;
- number and type of evaluator rejections;
- agent wall time and evaluator wall time;
- CPU time and peak memory when available;
- model identifier/version and token usage when available;
- human intervention count and active human minutes;
- total reruns and failed attempts.

Report both accepted-task rate and conditional numerical error among accepted tasks. The latter must never hide rejected or incomplete runs.

## 8. Experimental controls

For A/B/C comparisons, freeze the task, repository commit, model snapshot, tool permissions, compute limits, timeout, and evaluator version. Randomize trial order. Use the same initial checkout and task prompt. Keep agent-generated artifacts outside the source checkout. The evaluator must be blind to the experimental condition where practical.

The three conditions are:

- **A — scripted baseline:** fixed documented command sequence, no autonomous planning;
- **B — unguided agent:** autonomous execution without mandatory evidence-pack enforcement;
- **C — governed agent:** same agent capabilities as B, but evidence-pack requirements and independent acceptance are mandatory.

The protocol itself does not establish a sample size. Run a pilot to estimate outcome variance and failure rates, then perform a prospective power analysis before fixing the confirmatory sample size. Do not infer statistical significance from a small convenience sample.

## 9. Scope limitations

- This is one deterministic numerical task, not evidence of general scientific autonomy.
- Dense AD and sparse implicit AD share solver and discretization components; agreement is an independent execution path, not a fully independent implementation of the physics.
- The square-series oracle supplies an independent physical reference for the square fixture, but does not independently validate every internal assembly operation.
- The existing enclosure is an exact-arithmetic mathematical statement; finite-precision output is a numerical audit and must not be described as a formal floating-point proof.
- No GPU, production performance, engineering qualification, or AD superiority claim follows from T1.
- T1 tests a single run's evidence and acceptance chain. The A/B/C comparative study is a later experiment.

## 10. Reproduction commands

From a clean checkout, using the repository's documented environment:

```sh
export PYTHONPATH=src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -m pytest -q tests/test_thermal_goal.py
python - <<'PY'
from tensorfem.thermal_goal import thermal_goal
for backend in ("implicit_ad", "ad"):
    row = thermal_goal(24, conductivity=1.0, domain="square",
                       backend=backend, budget=1e-4)
    print(backend, row)
PY
```

These commands define the fixture; they have **not** been executed as part of this documentation change.

## 11. Completion gate for the first T1 implementation

T1 is ready for formal A/B/C use only after:

1. a machine-readable task/evidence schema is committed;
2. an evidence packager captures the required provenance and raw outputs;
3. an independent evaluator and negative fixtures are implemented;
4. the evaluator passes all self-tests;
5. one clean end-to-end trial is executed and archived;
6. a second operator can reproduce the accepted trial from the pinned commit.

Until all six gates pass, report the work as protocol or implementation progress, not as an accepted experiment.
