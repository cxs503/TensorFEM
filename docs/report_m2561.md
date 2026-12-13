# TensorFEM Hetényi Free-End Reference Figures — Backfill Report (mission 2561)

> **Meta note.** This is a backfill (补报) report for mission 2561.  The original
> mission scanned TensorFEM and found that `docs/hetanyi-free-end-reference.md`
> (the Hetényi free-end reference write-up, committed in earlier missions
> m2179/m2386/SI-C) referenced **three figures** that were not present in the
> tree.  The mission generated those three figures plus the machine-readable
> `summary.json`; the mission itself was delivered but its paper-level report
> was missing, so this report is written now.  Every number below is injected
> programmatically from `docs/assets/hetanyi_free_end/summary.json` (the
> zero-hand-copy source produced by `scripts/hetanyi_free_end_report.py`);
> nothing is hand-copied or invented.

## 1. Case Introduction

**Physical background.** The reference solution closes documented gap **F3** of
`docs/hetanyi-reference-audit.md`: `finite_beam_series` silently returned the
simply-supported solution for `boundary='free'` and now fails closed, leaving
"free-end finite beam on a Winkler foundation (Hetényi end-conditioning
forces)" as an open gap.  Every free- or clamped-ended beam-on-elastic-
foundation result in TensorFEM was previously judged FE-vs-FE, which is not a
verification.  The exact oracle solves `EI w'''' + k_b w = q` with two boundary
conditions at each end (`free`: `w''=w'''=0`, `simply supported`: `w=w''=0`,
`clamped`: `w=w'=0`, `guided`: `w'=w'''=0`).

**Geometry / parameters (ship structure).** Double-bottom longitudinal girder
idealised as a plate strip on a Winkler foundation, central 1 MN patch load:

| Quantity | Symbol | Value | Unit |
|----------|--------|-------|------|
| Young's modulus | E | 2.06e+11 | Pa |
| Poisson ratio | nu | 0.3 | - |
| Plate thickness | t | 14.0 | mm |
| Foundation modulus | k | 2e+07 | N/m^3 |
| Strip width | B | 0.7 | m |
| Central load | P | 1000000 | N |
| Flexural rigidity | EI | 3.623e+04 | N m^2 |
| Foundation stiffness | k_b | 1.4e+07 | N/m^2 |
| Characteristic length | 1/lam | 0.318981 | m |
| Beam length | L | 0.637962 | m |
| Dimensionless length | lam*L | 2.0000 | - |

## 2. How It Was Done

**Method.** The ODE is written in the dimensionless state
`z(xi) = [w, w'/lam, w''/lam^2, w'''/lam^3]`, `xi = lam x`; the homogeneous
problem is the constant-coefficient system `dz/dxi = [[0,1,0,0],[0,0,1,0],
[0,0,0,1],[-4,0,0,0]] z`, whose exponential is elementary in
`u1..u4 = cosh*cos, cosh*sin, sinh*cos, sinh*sin` — i.e. the Hetényi
end-conditioning coefficient table in matrix form.  Because `exp(A xi)`
contains `exp(+lam x)`, single-ended propagation is exponentially
ill-conditioned once `lam L` exceeds a few units (the first implementation lost
~1e6 in relative accuracy at `lam L = 20`); the shipped solver therefore uses
**multiple shooting** (no propagation longer than `max_span_xi/lam`, default 1),
making the condition number independent of `lam L`.

**Toolchain / flow.** `scripts/hetanyi_free_end_report.py` (run with
`PYTHONPATH=src`, torch float64 + matplotlib): (1) solve the exact BVP for all
four end conditions and the infinite-beam Green's function; (2) run four
independent oracle checks — Fourier-sine series vs BVP, infinite-beam limit at
`lam L = 60`, global-equilibrium invariant, rigid-beam limit; (3) run
Euler–Bernoulli FE convergence (consistent Winkler matrix, 4→64 elements)
against the exact oracle at `w(L/2)`; (4) write `summary.json` and render the
three figures.  Regression coverage: `tests/test_hetenyi_free_end_reference.py`
— **18 passed** on this tree.

## 3. Calculation Results

Maximum deflection / maximum absolute moment by end condition
(`lam L = 2.0`, central 1 MN load):

| ends | `w_max` [m] | `max abs M` [N m] |
|---|---|---|
| free | 1.319538e-01 | 7.345486e+04 |
| clamped | 3.322385e-02 | 7.345486e+04 |
| simply_supported | 9.093365e-02 | 1.081087e+05 |
| guided | 1.215518e-01 | 5.186570e+04 |
| infinite beam (asymptote) | 1.119637e-01 | -- |

Independent oracle checks:

* Simply-supported BVP vs pre-existing Fourier-sine series (n_terms=800):
  max relative difference **5.27e-10**.
* `lam L = 60`, evaluated between `10/lam` and `50/lam` — every end condition
  must reproduce the infinite-beam Green's function:

| end condition | max relative difference vs infinite beam |
|---|---|
| free | 9.298e-10 |
| clamped | 3.477e-09 |
| simply_supported | 5.481e-10 |
| guided | 5.482e-10 |

* Global-equilibrium invariant `integral k_b w dx + V(0) - V(L) = P`
  (`V = -EI w'''`), 8001-point trapezoidal quadrature:

| ends | foundation share of `P` | identity residual |
|---|---|---|
| free | 0.999999997 | 3.05e-09 |
| clamped | 0.147551048 | 1.11e-16 |
| simply_supported | 0.501662963 | 6.16e-09 |
| guided | 1.000000000 | 0.00e+00 |

* Rigid-beam limit (`lam L = 0.02`, `w -> P/(k_b L)`): max relative deviation
  **3.00e-09**.

FE convergence (Euler–Bernoulli FE with consistent Winkler matrix vs exact
oracle at `w(L/2)`):

| elements | free-free rel. error | clamped-clamped rel. error |
|---|---|---|
| 4 | 3.012e-04 | 3.693e-05 |
| 8 | 1.878e-05 | 2.359e-06 |
| 16 | 1.173e-06 | 1.481e-07 |
| 32 | 7.334e-08 | 9.274e-09 |
| 64 | 4.739e-09 | 6.053e-10 |

## 4. Result Figures

Three figures were generated and are embedded below (also committed under
`docs/assets/hetanyi_free_end/`):

* **Figure 1 — deflection end conditions**: `w(x)` for free-free,
  clamped-clamped, simply-supported and infinite-beam cases (mm vs
  `x/(1/lam)`), `lam L = 2.0`, central 1 MN load.
* **Figure 2 — internal actions, free-free beam**: bending moment `M(x)` and
  shear `V(x)` for the free-free case.
* **Figure 3 — FE convergence**: log-log relative error in `w(L/2)` vs number
  of beam elements (4→64) for free-free and clamped-clamped, showing clean
  ~O(h^4)-type convergence to the exact oracle.

## 5. Notes / Pitfalls / Limitations

* **Pitfall (why multiple shooting).** Single-ended propagation of `exp(A xi)`
  is exponentially ill-conditioned; the first implementation lost ~1e6 in
  relative accuracy at `lam L = 20`.  Multiple shooting keeps the condition
  number ~17.7 for this case vs ~1e17 single-ended.
* **Limitations.** Linear Winkler foundation only (no tensionless contact, no
  subgrade shear); Euler–Bernoulli kinematics only (no shear deformation or
  axial coupling); point loads must lie strictly inside the span (concentrated
  moments / moving loads not implemented); distributed loads are piecewise
  constant.  This closes the *reference* gap — it does **not** qualify any ship
  structural capability: the plate-strip reduction ignores two-way plate
  action, and the foundation modulus is an input assumption, not a validated
  soil/structural model.
* **Backfill scope.** This report documents the figure-generation deliverable of
  mission 2561; it does not modify any business code (the reference solver and
  its tests were already shipped in earlier missions).

## 6. Error Determination

| quantity | baseline | relative error | < 3 % ? |
|---|---|---|---|
| simply supported `w(x)` | Fourier-sine series (independent, n=800) | 5.27e-10 | yes |
| far-field `w(x)`, 4 end conditions | infinite-beam Green's function | max 3.48e-09 | yes |
| global equilibrium | exact ODE invariant | max 6.16e-09 | yes |
| rigid limit | `P/(k_b L)` | 3.00e-09 | yes |
| FE free-free `w(L/2)`, 64 elements | exact BVP | 4.74e-09 | yes |
| FE clamped-clamped `w(L/2)`, 64 elements | exact BVP | 6.05e-10 | yes |

**Explicit answer:** every key quantity is **< 3 %** — in fact all oracle checks
are at the ~1e-9 level and the worst FE error over all meshes is
**3.01e-04** (also < 3 %).  No baseline is missing: each row has an
independent analytical/expansion/invariant reference, and all numbers are
programmatically sourced from `summary.json`.
