# Stiffened plate vs orthotropic-plate approximation (mission 28457, W55)

Target: `tensorfem.stiffened_panel_vibration` (smearing + FSDT Navier anchor +
Q4 Mindlin orthotropic eigen-solve). Evidence file:
`papers/data/w42-2026-11-22/vibration/stiffened_plate.json` (regenerate with
`OMP_NUM_THREADS=4 python scripts/w55_stiffened_plate_orthotropic.py`).
Report: posted to the platform report line (mission 28457, W55).

## Experiment

Three ship stiffened panels (SS1, steel E=200 GPa, nu=0.3, rho=7850): the
flat-bar grid is smeared into an equivalent orthotropic rigidity
(`smeared_panel_rigidity`, Timoshenko algebra) and solved as a Q4 Mindlin
orthotropic eigenproblem on three aspect-matched mesh levels. The reference is
the **closed-form first-order-shear (Mindlin) Navier** eigenvalue of the same
smeared rigidity (`fsdt_navier_angular_frequency`) -- an independent
closed-form anchor, not the solver's own output.

| case | a x b x h [m] | f1 FE fine [Hz] | f1 Navier [Hz] | C1 diff (gate 5%) | C2 mesh sens (gate 3%) | GCI_fine |
|---|---|---:|---:|---:|---:|---:|
| deck_grillage | 3.2 x 2.4 x 12 | 106.4754 | 106.0075 | 0.441% | 0.249% | 0.265% |
| side_shell_longitudinals | 4.0 x 2.0 x 10 | 25.3513 | 25.2521 | 0.393% | 0.221% | 0.235% |
| bottom_panel_anisotropic | 3.0 x 2.0 x 14 | 142.9129 | 141.9732 | 0.662% | 0.292% | 0.427% |

All three cases PASS both gates; the fundamental (1,1) is inside the smearing
validity window in every case (half wavelength `min(a,b)` > 2 x spacing).
Pipeline sanity: unstiffened isotropic plate through the same machinery gives
FE vs FSDT Navier 0.421%.

## Scope (do not over-read)

* FE-vs-closed-form of the *same* smeared rigidity is a **discretisation**
  verification; it does not bound the smearing error itself (no experimental
  or full 3-D reference for these panels exists in this repository).
* Higher modes flagged by `smearing_wavelength_warning` (half wavelength
  below 2 x spacing) are reported but the smeared model must not be used for
  them.
* Stiffener torsion excluded from `dt` by default (unqualified convention);
  effective plating breadth not recomputed; SS1 only.

Provenance: commit `07d436c4ed7d`, python 3.11.6,
numpy 2.4.6, torch 2.7.1, elapsed 17.45 s.
