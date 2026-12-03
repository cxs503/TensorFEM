# Zero-pressure equilibrium of the DH36 patch plate after 3 MPa

Use the [original restrained plate, material, quadrature and pressure ladder](DH36-3MPA-PARTIAL-UNLOAD.md). Under a rigid normal translation the transverse displacement gradient is zero. Compute the one-point shear strain using the local displacements relative to the first node, then multiply by the constitutive coefficient and transpose strain matrix. This preserves the elastic tangent. The skew-element regression checks rigid translation and compares the tangent with the automatic derivative.

Two runs from rest produced identical physical outputs. Elapsed times are omitted. On the 24 × 12 mesh the audit checks all 16 archived loading states, the three prescribed unloading targets and the independent elastic first-yield pressure. First yield differs by 0.467345 Pa. At 3 MPa the central deflection is 27.22207790 mm. At zero applied pressure the centre retains **9.88109174 mm**. The Newton free-residual tolerance remains 1e-8 at zero load. This is a single-grid residual displacement. The independent elastic root checks first yield only.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/gap_pp3_3grid_study.py --grids 24x12 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2250000 2500000 2750000 3000000 --out /tmp/dh36-relative.json
python scripts/check_patch_plate_unload_endpoint.py /tmp/dh36-relative.json "$d/plate-3mpa-24x12-coarse.json" "$d/elastic_surface_yield.json" --mesh 24x12 --check-against "$d/plate-3mpa-24x12-relative-shear-endpoint.json"
```

[Load history](assets/gap_pp3_von_karman/plate-3mpa-24x12-relative-shear.json) · [Endpoint and independent first-yield check](assets/gap_pp3_von_karman/plate-3mpa-24x12-relative-shear-endpoint.json)

## Halving pressure increments at fixed mesh

Hold the plate, material, mesh, shear formulation, equilibrium tolerance and three unloading targets fixed. Split each of the four additional pressure intervals after 1.923788169 MPa at its midpoint. Both paths reach zero. The central permanent deflection changes from 9.88109174 to 9.87450635 mm (fine minus coarse -0.00658539 mm). The largest difference at a shared loading target is 0.00272025 mm. This measures pressure-increment sensitivity on one mesh.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/gap_pp3_3grid_study.py --grids 24x12 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa 2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000 --out /tmp/dh36-fine.json
python scripts/compare_patch_plate_continuation.py "$d/plate-3mpa-24x12-relative-shear.json" /tmp/dh36-fine.json "$d" > /tmp/dh36-step-comparison.json
cmp /tmp/dh36-step-comparison.json "$d/plate-3mpa-24x12-relative-pressure-increments.json"
```

[Fine pressure history](assets/gap_pp3_von_karman/plate-3mpa-24x12-relative-fine.json) · [Comparison](assets/gap_pp3_von_karman/plate-3mpa-24x12-relative-pressure-increments.json)

## Refining from 24 × 12 to 32 × 16

Keep the 3 MPa loading endpoint, patch dimensions, three unloading targets and both pressure ladders fixed. Compare each new loading prefix with its archived 32 × 16 baseline and the independent elastic surface-stress root. A permanent deflection requires equilibrium at exactly zero applied pressure.

| Ladder | Last pressure (Pa) | Peak deflection (mm) | 32 × 16 permanent set (mm) | Change from 24 × 12 (mm) | Yield minus elastic root (Pa) |
|---|---:|---:|---:|---:|---:|
| coarse | 35.9117985 | 27.19590601 | withheld | withheld | +0.651883 |
| fine | 36.0012054 | 27.19356390 | withheld | withheld | +0.651883 |

Use the two 24 × 12 load commands above with `--grids 32x16` and distinct output paths. Audit either reproduced path against the matching endpoint, for example

```bash
d=docs/assets/gap_pp3_von_karman
python scripts/check_patch_plate_unload_endpoint.py /tmp/dh36-relative-32x16-coarse.json "$d/plate-gauss-refined-32x16.json" "$d/elastic_surface_yield.json" --mesh 32x16 --check-against "$d/plate-3mpa-32x16-relative-coarse-endpoint.json"
```

[Coarse loading and unloading](assets/gap_pp3_von_karman/plate-3mpa-32x16-relative-coarse.json) · [Fine loading and unloading](assets/gap_pp3_von_karman/plate-3mpa-32x16-relative-fine.json)
