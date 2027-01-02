# CASE-FEM-XVAL-IBM-AITKEN-INTERFACE-CERTIFICATE — round-1 reopen closure note (m38127)

Anchor: `XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION` · repo TensorFEM · mission m38127
(重开·TensorFEM#1277·管到底第1轮)

Companion to `CASE-FEM-XVAL-IBM-AITKEN-INTERFACE-CERTIFICATE.md` (the certificate itself).
This note records that the m21867 deliverables are in `main`, that they still pass on the
current `main`, and — the point of a 管到底 round — that the certificate is **drift-resistant**
against the module changes that landed *after* the certificate was merged.

## 1 Provenance

| event | commit | date (UTC+8) |
|---|---|---|
| original PR #1277 ruled closed by owner | — | 2026-11-05 |
| m21867 deliverables merged via **#1080** | `75b882d9` | 2026-11-15 21:05 |
| module drift #1 (opt-in `velocity_mode` / `coupling_scale` / `residual_traces`) via **#1088** (m21980) | `8c74fad4` | 2026-11-15 23:05 |
| module drift #2 (m22049 matured deliverables) | `69b202fd` | 2026-11-16 00:10 |
| current `main` HEAD at closure | `9ffe6ac2` | 2027-01-02 03:45 |

The seven m21867 deliverable files are all present in `main` (merged by `75b882d9`):

* `benchmarks/xval_aitken_interface_certificate.py`
* `benchmarks/xval_aitken_interface_certificate_artifacts/{evidence.json,figures.json,summary.md}`
* `docs/CASE-FEM-XVAL-IBM-AITKEN-INTERFACE-CERTIFICATE.md`
* `src/tensorfem/ibm_aitken_implicit.py` (the +92/−4 certificate change)
* `tests/test_aitken_interface_certificate.py`

## 2 The drift that had to be checked

Between the certificate merge (`75b882d9`) and this closure, the *only* deliverable file that
moved was `src/tensorfem/ibm_aitken_implicit.py` (+77/−4, commits `8c74fad4`, `69b202fd`).
The change added three **opt-in** features to `ImplicitIBMFSI`, all defaulting to the legacy
behaviour:

* `velocity_mode="predictor"|"iterate"` (default `predictor` = the frozen Newmark predictor
  velocity the certificate was written against; `iterate` evaluates the interface force at the
  Newmark-consistent sub-iterate velocity, which is what makes the interface gain `mu > 1` and
  Aitken relaxation consequential — see `docs/xval_implicit_ibm_aitken_v14.md`);
* `coupling_scale` (default `1.0` = the shipped lattice-force-as-force coupling; `1/dt` restores
  the dt-independent inertial coupling);
* `residual_traces` + `marker_velocity()` (diagnostics only).

Because every new knob defaults to the legacy value, the certificate's archived records are
expected to stay bit-identical. That expectation is what this round measures, not assumes.

## 3 Verification on current `main` (HEAD `9ffe6ac2`)

All commands run in the `agent/m38127` worktree at `main` HEAD; no deliverable file was edited.

1. **Certificate tests** — `python -m pytest tests/test_aitken_interface_certificate.py -q`
   → **13 passed** (4.8 s).
2. **Benchmark re-run** — `python benchmarks/xval_aitken_interface_certificate.py`
   → **7/7 checks passed** (94 s, 1 core). The regenerated `evidence.json` is
   **numerically identical** to the archived one: a field-by-field diff ignoring
   `generated_at_utc` / `wall_seconds` is empty. The only byte changes are the two timestamp
   fields (`evidence.json`) and the `generated …` line (`summary.md`); `figures.json` is
   unchanged.
3. **Related IBM/Aitken tests** (the functional neighbourhood of the drifted module) — all green:

   | test file | result |
   |---|---|
   | `test_aitken_interface_certificate.py` | 13 passed |
   | `test_ibm_aitken_implicit.py` + `test_aitken_multimode.py` | 47 passed (batch) |
   | `test_aitken_rate_law.py` + `test_aitken_spectral_law.py` + `test_aitken_strong_attribution.py` | 55 passed (batch) |
   | `test_aitken_strong_coupling.py` + `test_aitken_relaxation_validation.py` | 21 passed (batch) |
   | `test_aitken_velocity_mode_gain.py` | 8 passed |
   | `test_xval_ibm_aitken_v4.py` | 8 passed |
   | `test_implicit_ibm_aitken_coupled_fsi.py` | 8 passed (staged in two <2-min local batches: 5 + 3; the file exceeds the 2-min single-run gate) |

## 4 Conclusion

The m21867 interface certificate is **still valid on current `main`**: the module drift that
landed after its merge is opt-in and default-preserving, and the re-run reproduces the archived
numbers exactly (7/7 checks, zero numerical delta). The original PR #1277 was closed by the
owner on 2026-11-05, but its deliverables reached `main` via #1080 and remain correct. This
round re-certifies them against the drifted module and closes the mission; the only working-tree
changes are the re-run artifact timestamps and this note.

## 5 Hot-file declaration (delivery discipline)

This PR modifies **no core module**. The drifted file `src/tensorfem/ibm_aitken_implicit.py`
was *read* for the drift check but **not edited**; the only modified files are the benchmark
artifacts (`evidence.json`, `summary.md` — re-run timestamps, numerically unchanged) and the
new files (4 certificate figures, this note, the report script). No overlap with other open PRs.

## 6 Reproduction

```
git log --oneline 75b882d9..HEAD -- src/tensorfem/ibm_aitken_implicit.py   # the drift
python -m pytest tests/test_aitken_interface_certificate.py -q             # 13 passed
python benchmarks/xval_aitken_interface_certificate.py                     # 7/7 checks, ~95 s
```
