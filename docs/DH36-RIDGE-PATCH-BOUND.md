# Upper bounds for centred pressure patches using a finite central ridge

Simply support all edges of a 20 mm rectangular plate with yield stress 374.2 MPa. For positive plate dimensions a, b, denote the ridge end distance by d. The ridge is parallel to a, with length a−2d. The unit-deflection field is min(1−2|y|/b,(a/2−|x|)/d). Generalized hinge work is the hinge moment times (4a/b+2b/d). The external work per unit pressure is the deflection volume under the centred patch. Integrate its horizontal level sets and independently check by integrating deflection along vertical strips. Verify internal work a second way from the four diagonal lengths, their gradient jumps, and the central hinge. Selecting d=a/2 recovers the archived point mechanism. A bounded scalar search chooses d for each geometry and checks the endpoint.

Use `yield_line_patch_upper_bound(a,b,t,yield_stress,patch,ridge_end_distance=d)`. Johansen hinge strength is σᵧt²/4; the plane-stress Mises cylindrical hinge multiplies this by 2/√3. The fully loaded square recovers 24mₚ/a² for Johansen and the fully loaded rectangle agrees with the separate uniform-load roof solution. These are small-deflection rigid-perfectly-plastic bending bounds. The hardening and membrane forces of the restrained 3 MPa plate require separate FE evidence.

| Plate (m) | Patch (m) | Criterion | Ridge length (m) | Point bound (MPa) | Ridge bound (MPa) |
|---|---|---|---:|---:|---:|
| 2.00 × 1.00 | 0.50 × 0.50 | johansen | 0.08687 | 2.052754 | 2.048945 |
| 2.00 × 1.00 | 0.50 × 0.50 | von_mises | 0.08687 | 2.370316 | 2.365918 |
| 2.00 × 1.00 | 2.00 × 1.00 | johansen | 0.69722 | 0.561300 | 0.529146 |
| 2.00 × 1.00 | 2.00 × 1.00 | von_mises | 0.69722 | 0.648133 | 0.611006 |
| 1.00 × 1.00 | 1.00 × 1.00 | johansen | 0.00000 | 0.898080 | 0.898080 |
| 1.00 × 1.00 | 1.00 × 1.00 | von_mises | 0.00000 | 1.037013 | 1.037013 |
| 2.00 × 1.00 | 1.00 × 0.25 | johansen | 0.54614 | 2.052754 | 1.902763 |
| 2.00 × 1.00 | 1.00 × 0.25 | von_mises | 0.54614 | 2.370316 | 2.197121 |

[Virtual work records and uniform-load controls](assets/gap_pp3_von_karman/dh36-ridge-patch-bounds.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_ridge_patch.py --check-against docs/assets/gap_pp3_von_karman/dh36-ridge-patch-bounds.json
```
