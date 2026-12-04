# DH36 springback at 64 × 32 elements

Repeat the [48 × 24 zero-pressure test](DH36-COMPENSATED-ZERO-48.md) with 64 × 32 elements. Retain the 2 × 1 × 0.020 m plate, centred 0.5 × 0.5 m patch, 3 MPa maximum, nine layers with two Gauss points per layer and the two loading ladders. Enable compensated displacement only at the final zero-pressure target. Verify the shared loading history before the ladders diverge, the first yield against the independent same-mesh elastic root, and the actual zero-pressure endpoint. Permanent set has no experimental reference in this study.

| Ladder | Yield minus elastic root (Pa) | Peak (mm) | Zero-load set (mm) | 48 × 24 set (mm) | Mesh change (mm) |
|---|---:|---:|---:|---:|---:|
| coarse | +0.14114 | 27.171760 | 9.979019 | 9.967374 | +0.011645 |
| fine | +0.14114 | 27.169443 | 9.972837 | 9.961264 | +0.011573 |

[dh36-compensated-64x32-coarse](assets/gap_pp3_von_karman/dh36-compensated-64x32-coarse.json) · [dh36-compensated-64x32-fine](assets/gap_pp3_von_karman/dh36-compensated-64x32-fine.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/gap_pp3_3grid_study.py --grids 64x32 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --compensated-zero-load --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/dh36-64-coarse.json
python -c 'import json; h=lambda p:json.load(open(p))["meshes"]["64x32"]["load_history"]; assert h("/tmp/dh36-64-coarse.json")==h("docs/assets/gap_pp3_von_karman/dh36-compensated-64x32-coarse.json")'
python scripts/gap_pp3_3grid_study.py --grids 64x32 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --compensated-zero-load --additional-load-pa 2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000 --out /tmp/dh36-64-fine.json
python -c 'import json; h=lambda p:json.load(open(p))["meshes"]["64x32"]["load_history"]; assert h("/tmp/dh36-64-fine.json")==h("docs/assets/gap_pp3_von_karman/dh36-compensated-64x32-fine.json")'
```
