# Optimizing mechanisms on meshes fitted to the yield lines

Use a simply supported 20 mm plate with DH36 yield stress 374.2 MPa and Johansen bending resistance. Take the central ridge length from the [analytical mechanism](DH36-RIDGE-PATCH-BOUND.md). Start with six triangles sharing that ridge, or four when it reduces to a point. Each refinement joins the edge midpoints and the centroid to divide each facet into six. All original mechanisms remain admissible, while the new interior nodes may move independently. The hinge constraints are assembled into a sparse matrix.

Use `ridge_mechanism_upper_bound(a,b,mp,patch,ridge_end_distance,levels=2)` in `scripts.plate_mechanism_lp_bound`. Compare the optimized pressure to the closed-form hinge work and independently integrate the patch work on every facet by vertical slices. The uniformly loaded square also has the exact limit 24mₚ/a².

| Plate (m) | Patch (m) | Analytical ridge (MPa) | Base (MPa) | First refinement (MPa) | Second refinement (MPa) |
|---|---|---:|---:|---:|---:|
| 2 × 1 | 0.5 × 0.5 | 2.048945 | 2.048945 | 2.048945 | 2.048945 |
| 2 × 1 | 2 × 1 | 0.529146 | 0.529146 | 0.529146 | 0.529146 |
| 1 × 1 | 1 × 1 | 0.898080 | 0.898080 | 0.898080 | 0.898080 |
| 2 × 1 | 1 × 0.25 | 1.902763 | 1.902763 | 1.902763 | 1.902763 |

For these four configurations the extra degrees of freedom recover the ridge to six decimal places in MPa. For the central square patch the verified 1.197440–2.048945 MPa static-to-kinematic interval therefore remains open. [Static reference](DH36-COMBINED-STATIC-BOUND.md) · [Computed pressures and work](assets/gap_pp3_von_karman/dh36-ridge-fitted-mesh.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_ridge_fitted_mesh.py docs/assets/gap_pp3_von_karman/dh36-ridge-patch-bounds.json --check-against docs/assets/gap_pp3_von_karman/dh36-ridge-fitted-mesh.json
```
