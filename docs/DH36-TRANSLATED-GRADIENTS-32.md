# DH36 unloading after forming displacements relative to one element node

Use the [32 × 16 reference plate, material and pressure ladders](DH36-3MPA-ZERO-EQUILIBRIUM.md). The plate is 2 × 1 × 0.020 m, at −20 °C, with a 0.5 × 0.5 m central patch and a 3 MPa peak. Hold shell quadrature, yield model, step bisection, Newton tolerances and unloading targets fixed. Repeat both paths with global nodal differences formed before the transformation into the shell frame. Check the entire previously verified loading prefix for that mesh, first yield against the same-mesh elastic root, and the forces actually reached at the three unloading targets. Record permanent deflection only at zero applied pressure. A dash denotes an incomplete unload.

| Ladder | Previous endpoint (Pa) | New endpoint (Pa) | Unload targets | Peak deflection (mm) | Permanent deflection (mm) | Yield minus root (Pa) |
|---|---:|---:|---:|---:|---:|---:|
| coarse | 35.9118 | 0 | 3/3 | 27.195906 | 9.9299419 | +0.65188 |
| fine | 36.00121 | 0 | 3/3 | 27.193564 | 9.9237375 | +0.65188 |

[Per-path comparison](assets/gap_pp3_von_karman/dh36-relative-gradients-32x16-endpoints.json) · [Independent shell translation test](benchmarks/shell4-rigid-translation/README.md)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/gap_pp3_3grid_study.py --grids 32x16 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/plate-coarse.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-coarse.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-32x16.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 32x16
python scripts/gap_pp3_3grid_study.py --grids 32x16 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000 --out /tmp/plate-fine.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/plate-fine.json docs/assets/gap_pp3_von_karman/plate-gauss-refined-32x16.json docs/assets/gap_pp3_von_karman/elastic_surface_yield.json --mesh 32x16
```
