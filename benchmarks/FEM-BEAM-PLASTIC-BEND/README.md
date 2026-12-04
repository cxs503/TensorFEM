# FEM-BEAM-PLASTIC-BEND

Elasto-plastic rectangular beam bending: first-yield & fully-plastic moment vs
closed form (Johnson 1971).  Benchmark round 1, mission 29913.

## What is verified

| quantity | closed form (Johnson 1971) | FE (Q4 plane-stress) | rel. error |
|---|---|---|---|
| `M_y` first-yield moment | `sigma_y b h^2 / 6` = 166666.7 N m | ~167129 N m | 0.28 % |
| `M_p` fully-plastic (limit) moment | `sigma_y b h^2 / 4` = 250000.0 N m | ~248380 N m (at `kappa = 10 kappa_y`) | 0.65 % |
| shape factor `M_p / M_y` | 1.5 | ~1.486 | 0.92 % |

Tolerance: `rel_tol = 0.02` on `M_p` → **PASS** (all three quantities < 2 %).

## Model

* Q4 plane-stress (membrane) beam, `tensorfem.j2_plane_stress` module.
* `b = 0.10` m (out-of-plane width), `h = 0.20` m (height), `L = 0.50` m (length).
* Clamped at `x = 0`; end section at `x = L` driven by a prescribed rotation
  `theta` about the z-axis (`u_x = -theta (y - h/2)`), i.e. **rotation control**
  into full plasticity (`kappa` up to `10 kappa_y`).
* J2 von Mises, elastic-perfectly-plastic (`H = 0`), associative flow, 2x2 Gauss Q4.
* Moment measured from the Gauss-integrated axial stress
  `M = (1/L) int sigma_xx (y - h/2) dV` (internal moment, uniform in pure bending),
  cross-checked against the fixed-end reaction.

## Why plane stress (not the spec's "plane-strain strip")

The closed forms are the **uniaxial** beam results (Johnson 1971).  A plane-strain
strip (`eps_z = 0`) has a `2/sqrt(3)` higher limit moment
`M_p^ps = (2/sqrt(3)) sigma_y b h^2 / 4 = 288675` N m — a classical plane-strain
effect — so it would *not* match the spec's closed form.  The plane-stress Q4
(`sigma_zz = 0`, free lateral contraction) is the correct uniaxial "beam" model;
a 3D HEX8 with free lateral contraction is equivalent.  This is a model
interpretation note, not a reference-value error (the reference values are
verified 4-way independently).

## Run

```bash
PYTHONPATH=$PWD/src python3 benchmarks/FEM-BEAM-PLASTIC-BEND/run.py \
    --out artifacts/FEM-BEAM-PLASTIC-BEND          # full (~7 min, incl. convergence)
PYTHONPATH=$PWD/src python3 benchmarks/FEM-BEAM-PLASTIC-BEND/run.py \
    --quick --out artifacts/FEM-BEAM-PLASTIC-BEND  # smoke (~30 s)
```

Artifacts (committed as evidence):

* `artifacts/FEM-BEAM-PLASTIC-BEND/report.json` — every number (JSON is the single
  source of truth; nothing hand-copied),
* `artifacts/FEM-BEAM-PLASTIC-BEND/fig1_moment_curvature.png` — `M/kappa` curve vs
  the closed form `M/M_p = 1 - (1/3)(kappa_y/kappa)^2`,
* `artifacts/FEM-BEAM-PLASTIC-BEND/fig2_stress_section.png` — axial stress through
  the section at `kappa/kappa_y = 1, 3, 10`,
* `benchmarks/FEM-BEAM-PLASTIC-BEND/verdict.json` — PASS/FAIL verdict.
