# XVAL convergence study — implicit IBM + Aitken: where the added-mass bias comes from

**Anchor**: `XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION` (reference side: joconnor22/LIFE
implicit direct forcing + Aitken Δ² relaxation) · **Repo**: TensorFEM ·
**Branch**: `agent/m36809` · **Mission**: 36809 · **Acceptance**: error < 15 %
against an analytic / literature reference (owner standard)

Driver: `benchmarks/xval_implicit_ibm_aitken_convergence.py`
Artifacts: `benchmarks/xval_implicit_ibm_aitken_convergence_artifacts/`
(`evidence.json`, `summary.md`, 6 figures; refreshed by cluster job `cj17854`, node `m22`, 8 workers)

## 1. The debt

* `docs/xval_implicit_ibm_aitken_v6.md` gated the coupled frequency of a spring-mounted
  plate against Lamb (1932) art. 71 (`m_a = ρ_f π c²`) and measured **7.48 %** error at
  `c = 16 Δ` in a `144²` box, explaining it in one sentence as "the kernel smears the
  plate over ~3 lattice units".
* `docs/xval_implicit_ibm_aitken_v7.md` measured the *absolute* added mass of the same
  family at 3.0–3.9 × `ρπc²` for `c = 4, 8`, declared it **WITHHELD**, and named two
  possible ways out — the first being *"refine the interface (ds = 0.5 Δ, wider box) so
  the effective inflation is resolved"*. That refinement had **not been run**, and the
  box sweep itself was recorded as NOT RUN.

This study runs that route as a **two-parameter sweep** and, more importantly, states
what the sweep can and cannot support.

## 2. Method

Coupling is the shipped `IBMImplicitFSI` (3-point kernel, ε conservation, Guo
half-split force, block Gauss-Seidel sub-iterations with Aitken Δ² relaxation) —
**no solver code was modified**. Each configuration is a rigid plate of half-width `c`
on a spring `k` in a quiescent periodic D2Q9 box, designed for a coupled period of
600 Δt, recorded for 1800 steps (3 cycles); `B` cases with `c >= 32` and all
`D` cases use 3600 steps.

Measurement chain (this turned out to be the weak link):

| estimator | role |
|---|---|
| `benchmarks/period_estimators.multiharmonic_period` | **primary**: separable least squares on `c0 + e^{-t/τ} Σ_{k≤2}[a_k cos kωt + b_k sin kωt]`, `(T,τ)` minimised by grid + golden section |
| `estimate_period_damped` (library) | **fallback** when the multiharmonic fit is invalid; selected only when `valid` is true |
| `estimate_period` (zero crossings), `estimate_period_fft` | cross-checks; zero crossings are the last-resort primary estimator, and `period_spread` uses only valid fits |

The study design is two axes plus a blind check: **A** confinement (`c = 16 Δ` fixed,
`L = 96…256`), **B** resolution (`2c/L = 0.222` fixed, `c = 8…48 Δ`), **D** two
configurations (`c = 32, L = 432`; `c = 48, L = 576`) held out of every fit, plus
controls on lattice viscosity (`ω_lbm`) and amplitude (`y0`); marker density (`ds`)
is not swept in this study.

## 3. Results (all numbers from `evidence.json`)

### 3.1 Resolution reduces the bias, but one point remains an outlier

| `c` [Δ] | 8 | 12 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|
| `m_a/(ρπc²)` | 1.831 | 1.567 | 1.465 | 1.594 | 1.318 |
| coupled-frequency error | 12.7 % | 9.2 % | 7.7 % | **9.6 %** | 5.5 % |

The single-parameter kernel-inflation model `r = (1 + δ/c)²` fits with **δ = 3.25 Δ**, relative RMS 11.4 %, and maximum residual 0.381.  The held-out predictions are 13.8 % and 18.0 % off, so the one-parameter model is not sufficient.  The `c = 32` point remains a local outlier, but the corrected fallback chain measures 1.5943 with 9.57 % error (`damped_ls_fallback`), rather than the stale 15.01 % zero_crossing result.

### 3.2 The confinement axis is not a confinement axis

`c = 16 Δ`: `r = 1.402 (L = 96) → 1.466 (L = 144) → 1.542 (L = 256)`.  The ratio grows with box size, and the power-law fit returns a negative coefficient (`r₀ = 1.76`).  This is consistent with an acoustic/added-stiffness effect in the periodic compressible box, not potential-flow blockage.

### 3.3 Controls show viscosity sensitivity and amplitude linearity

| control (at `c = 16 Δ`, `L = 144 Δ`) | ratio | change vs base |
|---|---|---|
| base | 1.4656 | — |
| omega_lbm = 1.7 | 1.6221 | +10.68 % |
| omega_lbm = 1.98 | 1.3797 | -5.86 % |
| y0 = 0.1 | 1.4660 | +0.03 % |

The inferred added mass depends on lattice viscosity at the 10 % level, while the amplitude control is linear.  The viscous layer remains unresolved at these settings.

## 4. Error verdict (acceptance < 15 %)

| quantity | reference | measured / extrapolated | error | < 15 % | < 3 % |
|---|---|---|---|---|---|
| `f/f_vac`, `D_c48_L576` | 0.7906 | 0.7634 | **3.44 %** | yes | no |
| `f/f_vac`, `A_c16_L144` | 0.7906 | 0.7295 | **7.73 %** | yes | no |
| `f/f_vac`, `B_c32_L288` | 0.7906 | 0.7149 | **9.57 %** | yes | no |
| extrapolated limit (`Δ/c → 0`, `b → 0`, joint fit) | 0.7906 | 0.7444 | **5.84 %** | yes | no |
| blind prediction of held-out `c = 48 Δ` | measured 1.1933 | 1.4080 | 18.0 % | **NO** | no |

**Is the key quantity within 3 %?** **No.**  None of the 13 measured configurations is within 3 %; the smallest error is 3.44 % at `D_c48_L576`.  13 of 13 configurations are within 15 %, and 0 of 13 are within 3 %.  The extrapolated limit is 5.84 % and inherits the joint-fit residual (RMS 0.076); it is not a substitute for a resolved viscous/incompressible validation.

## 5. What this changes

1. **The 7.5 % of v6 is real and reproducible** (7.73 % here).  It is not explained by the period estimator alone; this study does not by itself prove physical model validity.
2. **Kernel smearing is only part of it.**  The resolution sweep reduces the bias, but the `c = 32` point remains an outlier, the box axis is acoustic and non-convergent, and lattice viscosity moves the inferred mass by about 10 %.
3. **Consequence for the anchor:** 13 of 13 measured configurations pass the 15 % gate, but none passes 3 %.  The honest status is therefore *PASS at 15 % for this measured set, WITHHELD at 3 %*; the v7 absolute-added-mass WITHHELD is not cleared.  The `D_c48_L576` blind prediction is 18.00 % off, so the joint model's predictive gate also fails.
4. **Harness defect found and fixed:** the primary estimator is multiharmonic least squares, with damped least squares and zero crossings as deterministic fallbacks.  For `B_c32_L288`, the current chain selects `damped_ls_fallback` at `T = 663.50` and reports 9.57 % error; the old evidence had stale `zero_crossing` / 15.01 % values.  The current protocol also records 3600 steps for `c >= 32` B cases and all D cases, so four configurations change relative to the old artifact and the difference cannot be attributed to fallback selection alone.  Invalid fits no longer contribute finite periods to the primary result or estimator spread.

## 6. Files

| file | change |
|---|---|
| `benchmarks/xval_implicit_ibm_aitken_convergence.py` | two-axis sweep and analysis; follow-up adds deterministic period fallback selection, valid-only estimator spread, and `workers` / `period_primary` provenance |
| `benchmarks/xval_implicit_ibm_aitken_convergence_artifacts/evidence.json` | refreshed from a complete current-main 13-case run; four configurations change relative to the stale artifact |
| `benchmarks/xval_implicit_ibm_aitken_convergence_artifacts/summary.md` | regenerated from the refreshed evidence |
| `report_ibm_aitken_convergence.json` | regenerated from the refreshed evidence with six embedded figures |
| `benchmarks/period_estimators.py` | provides `multiharmonic_period` and `period_spread` (unchanged in this follow-up) |
| `tests/test_ibm_aitken_convergence.py` | 13 tests — synthetic fit recovery, blind prediction, v6 consistency, resolution-plan inversion, estimator recovery, deterministic fallback branches, checked-in evidence provenance, report/evidence consistency, one coupled smoke run |
| `docs/m36809/experiment_plan.md` | predeclared decision, hypotheses, thresholds, controls, resource limits, and interpretation limits for this follow-up |
| `post_ibm_aitken_convergence_report.py` | publishes the report with numbers injected from `evidence.json`; follow-up reports the actual worker mode, held-out set, estimator chain, and evidence tolerances |

No file under `src/` was modified: this mission is a verification increment.  The
measurement does not by itself establish physical model validity or clear the v7
absolute-added-mass WITHHELD.

**Validation status.**  The targeted suite passes 13/13.  A repository-wide
sharded run was attempted but is an **honest FAIL / incomplete**: four completed
shards reported 82 failures and 9 errors outside the changed paths, while three
shards were blocked by native crashes on the loongarch64 node `n330`.  One
failure was reproduced locally on files byte-identical to `main`.  Details and
job IDs are recorded in `docs/m36809/experiment_plan.md`.
