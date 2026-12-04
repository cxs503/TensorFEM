# Refining principal directions in a static plate limit calculation

Use the [same plate-scale moment fields](DH36-PLATE-SCALE-POTENTIALS.md) for the 20 mm simply supported DH36 plate with restrained corners, yield stress 374.2 MPa and central uniform pressure patch. Start with 48 directional projections per Bernstein coefficient tensor. After each linear solve determine the direction of largest absolute principal moment for each tensor. Append its signed directional constraint when the yield ratio exceeds 1.000001 and repeat. Compute the final exact spectral norm of every control tensor and rescale the fitted field. The final scaling supplies a continuous yield certificate.

The direction tolerance controls the angular optimization of this moment basis. Compare capacity separately with the independent kinematic ridge bound. Check four virtual displacements and yield at independently evaluated quadrature points, and retain any tighter previously certified field. Uniform loading of the square gives the exact control of 0.898080 MPa.

| Plate / patch (m) | Refinements | Yield ratio before scaling | Previous best lower (MPa) | Best lower (MPa) | Independent upper (MPa) | Remaining interval (%) |
|---|---:|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 6 | 1.000000906 | 1.544270 | 1.545758 | 2.048945 | 24.5583 |
| 2 × 1 / 2 × 1 | 1 | 1.000000296 | 0.523880 | 0.523880 | 0.529146 | 0.9952 |
| 1 × 1 / 1 × 1 | 5 | 1.000000300 | 0.898080 | 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 6 | 1.000000995 | 1.684239 | 1.686489 | 1.902763 | 11.3663 |

[Coefficients and equilibrium checks](assets/gap_pp3_von_karman/dh36-refined-principal-directions.json) · [Independent kinematic bounds](DH36-RIDGE-FITTED-MESH.md)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-plate-scale-potentials.json --include-plate-scale --refine-directions --check-against docs/assets/gap_pp3_von_karman/dh36-refined-principal-directions.json
```
