# m36858 — report payload budget experiment plan

## Decision

The reopened mission's eight deliverables are already present on current `main`
through PR #1034 and the m36809 follow-up PR #1584.  The remaining reproducible
defect in the deliverable chain is that the checked-in report payload is 416,869
bytes, above the platform's 250 KB report gate.  Decide whether the six embedded
figures can be encoded below that gate without dropping a figure or changing any
numerical result.

## Alternatives

1. **Lossless PNG optimisation only** — composite RGBA on white and optimise the
   PNG stream.  Control for the report serialization; no colour reduction.
2. **256-colour PNG quantisation** — additionally quantise each composited RGB
   image to a 256-colour palette.  This is lossy, so image fidelity is an explicit
   outcome.
3. **Drop figures** — rejected before measurement because the report contract
   requires the six result figures.

## Hypothesis and predeclared thresholds

- Hypothesis: alternative 2 reduces the serialized payload below **250,000 bytes**
  while preserving all **6/6** figures and all Markdown/numerical content.
- Image fidelity gate: peak signal-to-noise ratio **>= 40 dB** for every figure
  relative to the original embedded PNG.
- Software gate: the targeted `tests/test_ibm_aitken_convergence.py` suite passes
  with no relaxed assertions.
- Stopping rule: if any figure falls below 40 dB or the payload remains at or
  above 250,000 bytes, report honest FAIL and do not claim the report gate is
  repaired.

## Metrics and unit of analysis

- Primary: UTF-8 bytes of `json.dumps(payload)` with the same serialization used
  by the publisher.
- Secondary: number of embedded figures; per-figure PSNR in dB; targeted pytest
  pass/fail count.
- Unit of analysis: one complete six-figure report payload.  This is a
  deterministic encoding comparison, not a statistical sample.

## Baseline and control

- Baseline: current `report_ibm_aitken_convergence.json`, 416,869 bytes, 6 figures.
- Control: Markdown, evidence-derived tables, captions, figure names, and figure
  dimensions remain unchanged.  Only PNG pixel encoding may change.
- Confounders: JSON whitespace and base64 expansion are held constant by using
  the same `json.dumps` call before and after the image transformation.

## Repetition rationale

One deterministic transformation is sufficient because no random optimisation
or solver run is involved.  The targeted test suite is repeated after the change
as a software regression check.

## Environment

Record Python, Pillow, NumPy, pytest, platform, command, and raw before/after
payload sizes in the execution record.  No solver core or production service is
modified.

## Analysis

Compare payload sizes programmatically.  Decode each original and quantised PNG,
composite alpha on white, and compute PSNR from the decoded RGB arrays.  Rebuild
the report JSON from the existing embedded figures so the absent gitignored PNG
sources do not silently remove figures.  Run the targeted suite.

## Safety and resource limits

The change is limited to the report generator, its checked-in payload, its test,
and this note.  No acceptance tolerance is relaxed.  The operation is local and
short; no cluster compute is required for the encoding experiment.

## Interpretation limits

Passing the 250 KB gate establishes publishability of this report payload only.
It does not validate the underlying added-mass physics, does not turn the 3%
accuracy result into a pass, and does not remove the existing periodic-box and
extrapolation limitations.

## Execution record

### Environment

- Python 3.11.6, Pillow 12.1.0, NumPy 2.4.6, Linux loongarch64.
- Serialization: `json.dumps(payload).encode()`.
- Machine-readable raw comparison: `docs/m36858/report_payload_metrics.json`.
- Eight-file delivery audit: `docs/m36858/deliverable_audit.json`.

### Measured result

| metric | baseline | after | gate | result |
|---|---:|---:|---:|---|
| report payload | 416,869 bytes | 160,338 bytes | <250,000 bytes | PASS |
| embedded figures | 6 | 6 | 6 | PASS |
| Markdown SHA-256 | `5d99602c…7667d3786d` | `5d99602c…7667d3786d` | unchanged | PASS |
| minimum figure PSNR | — | 51.34 dB | >=40 dB | PASS |

The resolution figure is lossless after quantisation (PSNR reported as `null`
with `lossless: true` in the JSON); every other figure exceeds 51 dB.  No figure
was dropped or resized, and no numerical or Markdown content changed.

### Software checks

- `python -m pytest -q tests/test_ibm_aitken_convergence.py` — **15 passed**.
- `python -m pytest -q tests/test_ibm_aitken_convergence.py tests/test_tracked_secrets.py` — **17 passed**.
- `python -m pytest --collect-only -q` — **9,433 tests collected**, no collection error.
- `python -m ruff check post_ibm_aitken_convergence_report.py tests/test_ibm_aitken_convergence.py` — **passed**.
- Repository-wide sharded suite `cj17911` was stopped after 54.6 min without a
  terminal result; a bounded rerun was submitted as `cj17924` with per-shard
  logs and a 25 min per-shard cap.

### Decision and limits

The 250 KB report-gate defect is repaired for the checked-in payload.  This is a
report-encoding result only: the underlying 3% accuracy gate remains unmet, the
blind prediction limitation remains, and no physical-model validity claim is
made.

### Repository-wide suite — honest FAIL / incomplete

`cj17924` ran 702 test files in eight size-balanced shards on 8 cores with a
1500 s cap per shard.  The job ended with rc=1 after 1500.13 s.

| shard | rc | passed | failed | skipped | errors | status |
|---|---:|---:|---:|---:|---:|---|
| 0 | 2 | 0 | 0 | 0 | 1 | collection error (`timeout` marker/plugin unavailable) |
| 1 | -9 | — | — | — | — | killed by signal 9 after 1008.87 s |
| 2 | 1 | 1165 | 27 | 0 | 4 | test failures outside changed paths |
| 3 | 2 | 0 | 0 | 0 | 2 | collection errors |
| 4 | 2 | 0 | 0 | 0 | 1 | collection error (optional fluid/rigid fixture) |
| 5 | 1 | 1128 | 26 | 11 | 0 | test failures outside changed paths |
| 6 | 2 | 0 | 0 | 0 | 1 | collection error (optional passive/rigid fixture) |
| 7 | 124 | — | — | — | — | timed out at 1500 s |

Completed shards report **2,293 passed, 53 failed, 11 skipped, 9 errors**; two
shards are incomplete, so these are not repository-wide totals.  No failure
summary mentions `tests/test_ibm_aitken_convergence.py`.  The collection errors
are environment/baseline issues (missing `pytest-timeout` and optional sibling
fixtures), and the completed failures are outside the changed paths.  The full
suite therefore **does not pass** and is not claimed as passing; see
`docs/m36858/full_suite_status.json` for the machine-readable record.

### Published mission report

Mission report **40460** was published for `mission_id=36858` with six embedded
figures.  The submitted payload was 151,355 bytes; the platform readback verified
the Markdown, figures, and mission id.
