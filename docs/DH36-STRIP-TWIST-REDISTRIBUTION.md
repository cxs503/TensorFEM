# Redistributing strip and twisting moments over central subpatches

Use a simply supported 20 mm DH36 plate with restrained corners and yield stress 374.2 MPa. Retain the [principal-direction refinement and previously verified static fields](DH36-REFINED-PRINCIPAL-DIRECTIONS.md). On each of three smaller centered rectangles add an x-strip field minus a twisting field and a y-strip field minus the same unit twisting field. Each individual unit field equilibrates the very same pressure on that rectangle. Their difference therefore has zero external load, with freely signed amplitude in Pa. For a patch of dimensions (u,v), the three rectangles have dimensions (u/2,v), (u,v/2) and (u/2,v/2). Pass a list of rectangle dimensions in metres as redistribution_patches to static_patch_moment_basis.

Split the Bernstein partition and the independent Gauss integrals at all subpatch edges. Check principal moments against the continuous yield certificate and test the externally applied pressure with four independent virtual displacements. The independent kinematic ridge bound and uniformly loaded square analytic control are unchanged. The new fields were optimized twice from scratch.

| Plate / patch (m) | Previous lower (MPa) | Best lower (MPa) | Independent upper (MPa) | Remaining interval |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.545758 | 1.585513 | 2.048945 | 22.618% |
| 2 × 1 / 2 × 1 | 0.523880 | 0.523880 | 0.529146 | 0.995% |
| 1 × 1 / 1 × 1 | 0.898080 | 0.898080 | 0.898080 | 0.000% |
| 2 × 1 / 1 × 0.25 | 1.686489 | 1.698001 | 1.902763 | 10.761% |

[Region dimensions, signed coefficients and verification residuals](assets/gap_pp3_von_karman/dh36-strip-twist-redistribution.json) · [Ridge bounds](DH36-RIDGE-FITTED-MESH.md)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-refined-principal-directions.json --include-plate-scale --refine-directions --redistribute --check-against docs/assets/gap_pp3_von_karman/dh36-strip-twist-redistribution.json
```
