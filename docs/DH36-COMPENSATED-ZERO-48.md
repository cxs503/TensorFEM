# Zero-pressure DH36 springback on the 48 × 24 mesh

Use the same 2 × 1 × 0.020 m DH36 patch plate, 3 MPa peak, nine layers with two Gauss points per layer, restrained perimeter and both loading ladders as the [three-grid study](DH36-3MPA-THREE-GRIDS.md). Enable [compensated displacement](SHELL4-COMPENSATED-DISPLACEMENT.md) only at the final zero-pressure target. Reproduce the complete loading prefix and first two unloading targets of each ordinary run. The normal driver reaches all three unloading targets. A separate replay of the zero trial from each pre-zero committed state reassembles the returned displacement pair, confirms the free residual is at most 1e-8 and recovers the same centre displacement. The independent elastic first-yield root checks loading; there is no experimental reference for permanent set in this case.

| Ladder | Ordinary last pressure (Pa) | Peak deflection (mm) | Compensated permanent set at zero (mm) | First yield minus elastic root (Pa) |
|---|---:|---:|---:|---:|
| coarse | 82.07560 | 27.178420 | 9.967374 | +0.71436 |
| fine | 80.34706 | 27.176144 | 9.961264 | +0.71436 |

[dh36-compensated-48x24-coarse](assets/gap_pp3_von_karman/dh36-compensated-48x24-coarse.json) · [dh36-compensated-48x24-fine](assets/gap_pp3_von_karman/dh36-compensated-48x24-fine.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/gap_pp3_3grid_study.py --grids 48x24 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --compensated-zero-load --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/dh36-coarse.json
python -c 'import json; read=lambda p:json.load(open(p))["meshes"]["48x24"]["load_history"]; assert read("/tmp/dh36-coarse.json")==read("docs/assets/gap_pp3_von_karman/dh36-compensated-48x24-coarse.json")'
python scripts/gap_pp3_3grid_study.py --grids 48x24 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --compensated-zero-load --additional-load-pa 2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000 --out /tmp/dh36-fine.json
python -c 'import json; read=lambda p:json.load(open(p))["meshes"]["48x24"]["load_history"]; assert read("/tmp/dh36-fine.json")==read("docs/assets/gap_pp3_von_karman/dh36-compensated-48x24-fine.json")'
```
