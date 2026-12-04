# Exact principal moments on each piece of the Airy field

Use the same simply supported 20 mm DH36 plate, material and 80 Airy fields per geometry as in the [conservative envelope](DH36-AIRY-PATCH-FIELD.md). For each region test the one-sided moment tensor at its four corners with `exact_principal=True`. Core boundaries may have different diagonal moments on the two sides. Keep the quadrant symmetry of the absolute principal moments.

To see why corners suffice, denote the nonnegative magnitudes of the two same-sign diagonal moments by X and Y, the signed twist by S, and a candidate spectral bound by L. The conditions are X ≤ L, Y ≤ L and (L−X)(L−Y)−S² ≥ 0. Inside both cores the determinant is bilinear in x² and y². Inside the x core alone, X vanishes, Y is affine in y and S is x times an affine function of y on each patch segment. The determinant is affine in x² and concave in y, so its minimum is again attained at a corner. Exchanging axes covers the other single-core case. Outside both cores the diagonals vanish and the twist is bilinear. The diagonal conditions in every region also attain their extrema at endpoints. Consequently a uniform L that bounds the four tensors bounds the entire region.

Independent eigensolves on grids approaching both sides of each knot recover the normalized maximum of one to within 2 × 10⁻⁹. Four virtual deflections independently check equilibrium. This identifies the exact yield constraint for each chosen field; the collapse load still lies between the certified static and kinematic bounds.

| Plate (m) | Patch (m) | Previous lower (MPa) | Airy field (MPa) | Best lower (MPa) | Ridge upper (MPa) | Relative interval (%) |
|---|---|---:|---:|---:|---:|---:|
| 2 × 1 | 0.5 × 0.5 | 1.330489 | 1.343052 | 1.343052 | 2.048945 | 34.452 |
| 2 × 1 | 2 × 1 | 0.523880 | 0.171063 | 0.523880 | 0.529146 | 0.995 |
| 1 × 1 | 1 × 1 | 0.898080 | 0.342126 | 0.898080 | 0.898080 | 0.000 |
| 2 × 1 | 1 × 0.25 | 1.277269 | 1.306298 | 1.306298 | 1.902763 | 31.347 |

[Selected fields, work residuals and yield checks](assets/gap_pp3_von_karman/dh36-airy-exact-principal.json) · [Previous static fields](DH36-COMBINED-STATIC-BOUND.md) · [Independent upper bounds](DH36-RIDGE-FITTED-MESH.md)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_airy_patch_field.py docs/assets/gap_pp3_von_karman/dh36-combined-static-bound.json --exact-principal --check-against docs/assets/gap_pp3_von_karman/dh36-airy-exact-principal.json
```
