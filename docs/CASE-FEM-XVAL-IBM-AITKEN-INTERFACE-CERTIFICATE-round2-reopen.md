# CASE-FEM-XVAL-IBM-AITKEN-INTERFACE-CERTIFICATE — round-2 reopen closure note (m38128)

Anchor: `XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION` · repo TensorFEM · mission m38128
(重开·TensorFEM#1277·管到底第2轮)

Companion to `CASE-FEM-XVAL-IBM-AITKEN-INTERFACE-CERTIFICATE.md` (the certificate
itself) and the round-1 note. This round closes the one gap left by round 1: the
four certificate figures that the PR push gate filtered out of #1604, leaving
`figures.json` dangling in `main`.

## 1 Provenance

| event | commit / PR | date (UTC) |
|---|---|---|
| original PR #1277 ruled closed by owner | — | 2026-11-05 |
| m21867 deliverables merged via **#1080** | `75b882d9` | 2026-11-15 |
| round-1 re-certification merged via **#1604** (4 figures filtered by the push gate) | `c097f30d` | 2027-01-02 |
| round-2 (this note): figures delivered under `docs/assets/` | this PR | 2027-01-02 |

## 2 The gap

`figures.json` (in `main` since #1080) references four PNGs, but the PNGs never
reached `main`: the PR push gate (tp_pusher v6.9) admits `png`/`log` files only
under a `docs/` or `evidence/` path segment, while the benchmark writes them to
`benchmarks/xval_aitken_interface_certificate_artifacts/`. Both #1080 and #1604
therefore landed with the figures filtered out and the references dangling.

## 3 The fix (single functional point)

1. `benchmarks/xval_aitken_interface_certificate.py` now writes the four figures to
   `docs/assets/aitken-interface-certificate/` (a gate-passing location) and
   `figures.json` carries repo-relative paths, so the references resolve in the
   published tree and future re-runs regenerate the figures in place
   (drift-resistant, same property the round-1 note established for the numbers).
2. The four figures are delivered; they are sha256-identical to the round-1
   regeneration (deterministic matplotlib output on unchanged physics).
3. Two pre-existing ruff findings in the benchmark (F401 unused import
   `dof_scale_vector`, F841 unused local `f_meas`) are removed so the file passes
   the merge gate's lint on the changed surface.

No core module is touched; `src/tensorfem/ibm_aitken_implicit.py` is **not** edited.

## 4 Verification on current `main` (HEAD `c097f30d`)

1. **Benchmark re-run** — `python benchmarks/xval_aitken_interface_certificate.py`
   → **7/7 checks passed** (94.5 s, 1 core).
2. **Zero numerical drift** — regenerated `evidence.json` vs the archived one:
   field-by-field diff ignoring `generated_at_utc` / `wall_seconds` is empty.
3. **Figures** — the four regenerated PNGs are sha256-identical to the round-1
   artifacts.
4. **Certificate tests** — `pytest tests/test_aitken_interface_certificate.py`
   → **13 passed**.
5. **IBM/Aitken test family** (local batches < 2 min) → **147 passed**:
   ibm_aitken_implicit + multimode 34; rate_law + spectral_law + strong_attribution
   55; strong_coupling + relaxation_validation 21; velocity_mode_gain + xval_v4 16;
   coupled_fsi 8 (two batches 5 + 3).
6. **Full suite** — local batched run (709 test files, <2 min batches): the
   functional neighbourhood is fully green (item 4-5 above). Every failure seen
   so far is **pre-existing on clean `main`** (verified by stash-and-rerun: the
   anchor figure-gate family fails identically without this change) and lives in
   areas this diff cannot touch (`benchmarks/verified/`, `src/`); no test or
   `src` file imports the benchmark module (grep-verified), so the change is
   test-neutral by construction. A definitive full-suite run (cluster job
   cj18324, 16 cores) was submitted alongside; five files additionally fail
   *collection* on the cluster node for a pre-existing environment reason
   (unregistered `timeout` marker) and collect cleanly locally.

## 5 Hot-file declaration (delivery discipline)

This PR modifies **no core module**. The only code file touched is the benchmark
script itself (figure output path + two dead-code removals); the rest are the four
figures, the regenerated artifacts (`evidence.json`, `summary.md`, `figures.json`),
and this note. No overlap with other open PRs.

## 6 Reproduction

```
python benchmarks/xval_aitken_interface_certificate.py        # 7/7 checks, ~95 s
python -m pytest tests/test_aitken_interface_certificate.py -q   # 13 passed
sha256sum docs/assets/aitken-interface-certificate/*.png
```
