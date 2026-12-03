# Mesh and pressure-step sensitivity of the original DH36 plate unloading path

Use the restrained 2 × 1 × 0.020 m DH36 plate at −20 °C, a central 0.5 × 0.5 m pressure patch, 1 GPa hardening and nine layers with two Gauss points per layer. Hold the original shell shear formulation fixed. Above 1.923788169 MPa, the coarse ladder uses four additional pressure targets and the fine ladder bisects each increment. Both target 3 MPa and then request three unloading targets to zero. Each audit verifies the original same-mesh accepted loading prefix and compares first yield with the independent elastic surface-stress root. A reported permanent set requires convergence at the zero-pressure target.

| Mesh | Ladder | Yield minus elastic reference (Pa) | Peak centre displacement (mm) | Last actual pressure (Pa) | Permanent set (mm) |
|---|---|---:|---:|---:|---:|
| 24x12 | coarse | +0.46735 | 27.22208 | 32.424927 | — |
| 24x12 | fine | +0.46735 | 27.21936 | 34.868717 | — |
| 32x16 | coarse | +0.65188 | 27.19591 | 65.445900 | — |
| 32x16 | fine | +0.65188 | 27.19356 | 66.578388 | — |

A dash records an unresolved zero-pressure equilibrium. The displacement under a remaining load is available in the raw history. Neither a 3 MPa peak nor a partial unloading path establishes a limit load. [Per-path errors and endpoints](assets/gap_pp3_von_karman/plate-original-shear-mesh-endpoints.json) · [Relative-shear follow-up](DH36-3MPA-ZERO-EQUILIBRIUM.md)

From the archive revision run

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/check_patch_plate_unload_endpoint.py docs/assets/gap_pp3_von_karman/plate-3mpa-24x12-coarse.json docs/assets/gap_pp3_von_karman/unload-24x12-3.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 24x12
python scripts/check_patch_plate_unload_endpoint.py docs/assets/gap_pp3_von_karman/plate-3mpa-24x12-fine.json docs/assets/gap_pp3_von_karman/unload-24x12-3.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 24x12
python scripts/check_patch_plate_unload_endpoint.py docs/assets/gap_pp3_von_karman/plate-3mpa-32x16-coarse.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-32x16.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 32x16
python scripts/check_patch_plate_unload_endpoint.py docs/assets/gap_pp3_von_karman/plate-3mpa-32x16-fine.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-32x16.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 32x16
```

To regenerate either physical trajectory use the original shear implementation in a separate checkout at `58797cd92087af1e30354d9869353c4357a38017`. Substitute the mesh and the applicable ladder. Run

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/gap_pp3_3grid_study.py --grids 32x16 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/original-coarse.json
```

The fine additional targets in Pa are 2086894.0845, 2250000, 2375000, 2500000, 2625000, 2750000, 2875000 and 3000000. Audit the new output with the corresponding command above, replacing its first input with the new file.
