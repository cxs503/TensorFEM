# Mesh sensitivity of DH36 springback from a 3 MPa patch load

Extend the [two-grid benchmark](DH36-3MPA-SPRINGBACK-MESH.md) to 48 × 24, keeping global nodal differences before rotation and the same coarse and fine pressure ladders. Hold the 2 × 1 × 0.020 m plate, central 0.5 × 0.5 m patch, −20 °C DH36 yield stress 374.2 MPa, 1 GPa hardening, restrained in-plane motion and 9 layers with two Gauss points per layer fixed. Use identical pressure targets, step bisection and three unloading targets on all three grids. Verify the mesh's earlier loading prefix, independently computed first-yield root and actual last pressure. A dash denotes a path without a zero-pressure equilibrium.

| Mesh | Ladder | First yield minus elastic root (Pa) | Peak deflection (mm) | End pressure (Pa) | Permanent set (mm) |
|---|---|---:|---:|---:|---:|
| 24x12 | coarse | +0.46735 | 27.222078 | 0 | 9.881092 |
| 24x12 | fine | +0.46735 | 27.219358 | 0 | 9.874506 |
| 32x16 | coarse | +0.65188 | 27.195906 | 0 | 9.929942 |
| 32x16 | fine | +0.65188 | 27.193564 | 0 | 9.923737 |
| 48x24 | coarse | +0.71436 | 27.178420 | 82.0756 | — |
| 48x24 | fine | +0.71436 | 27.176144 | 80.3471 | — |

These are three-mesh and two-ladder comparisons at the prescribed 3 MPa peak. The residual deflection reference is numerical. These calculations quantify sensitivity within this discretized model. Physical limit load and experimental springback accuracy require an independent measurement.

[dh36-relative-gradients-48x24-coarse](assets/gap_pp3_von_karman/dh36-relative-gradients-48x24-coarse.json) · [dh36-relative-gradients-48x24-fine](assets/gap_pp3_von_karman/dh36-relative-gradients-48x24-fine.json) · [dh36-3mpa-three-grids](assets/gap_pp3_von_karman/dh36-3mpa-three-grids.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/gap_pp3_3grid_study.py --grids 24x12 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/plate-24x12-coarse.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-24x12-coarse.json docs/assets/gap_pp3_von_karman/unload-24x12-3.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 24x12
python scripts/gap_pp3_3grid_study.py --grids 24x12 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000 --out /tmp/plate-24x12-fine.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-24x12-fine.json docs/assets/gap_pp3_von_karman/unload-24x12-3.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 24x12
python scripts/gap_pp3_3grid_study.py --grids 32x16 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/plate-32x16-coarse.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-32x16-coarse.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-32x16.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 32x16
python scripts/gap_pp3_3grid_study.py --grids 32x16 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000 --out /tmp/plate-32x16-fine.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-32x16-fine.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-32x16.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 32x16
python scripts/gap_pp3_3grid_study.py --grids 48x24 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/plate-48x24-coarse.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-48x24-coarse.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-48x24.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 48x24
python scripts/gap_pp3_3grid_study.py --grids 48x24 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000 --out /tmp/plate-48x24-fine.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-48x24-fine.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-48x24.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 48x24
```
