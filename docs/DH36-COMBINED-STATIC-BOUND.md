# Equilibrated strip and twist moments on a simply supported plate

Combine the [strip and pure twist fields](DH36-STATIC-TWIST-BOUND.md) before testing Johansen yield. Each strip carries a fraction of its individual capacity, with zero end moment and a parabolic moment inside the loaded interval. Outside its transverse strip its moment vanishes. A mixed derivative of the twisting field supplies the remainder of the patch pressure. Summing the three pressures gives the static lower bound. Use `combined_patch_lower_bound(a,b,t,yield_stress,patch)` to recover all three components.

For unit plastic moment, write A and B for the two nonnegative diagonal moment magnitudes, S for twist. Require A≤1, B≤1 and (1−A)(1−B)≥S². In the loaded quadrant the determinant is bilinear in x² and y², hence its minimum is attained at a corner. Outside the patch the diagonal magnitudes decrease while the twist magnitude stays bounded by its value at the clipped coordinates. At fixed strip fractions the maximum allowable twisting amplitude follows from the corner determinant. Maximization over the strip fractions uses boundary stationary points and endpoints. In coordinates equal to the remaining diagonal margins at the patch corner the variable part of the objective is homogeneous of degree one; an interior stationary optimum also reaches an edge along a scaling ray. The verification recomputes principal moments and four independent virtual works per geometry.

| Plate (m) | Patch (m) | x strip (MPa) | y strip (MPa) | Twist (MPa) | Ridge upper (MPa) | Remaining relative gap (%) |
|---|---|---:|---:|---:|---:|---:|
| 2.00 × 1.00 | 0.50 × 0.50 | 0.000000 | 0.000000 | 1.197440 | 2.048945 | 41.558 |
| 2.00 × 1.00 | 2.00 × 1.00 | 0.074840 | 0.299360 | 0.149680 | 0.529146 | 0.995 |
| 1.00 × 1.00 | 1.00 × 1.00 | 0.299360 | 0.299360 | 0.299360 | 0.898080 | 0.000 |
| 2.00 × 1.00 | 1.00 × 0.25 | 0.000000 | 0.349253 | 0.898080 | 1.902763 | 34.446 |

For the uniformly loaded square the sum equals the exact 24mₚ/a² kinematic pressure. For the central 0.5 × 0.5 m patch the optimizing field is pure twist, leaving the localized collapse load unresolved. The acceptance concerns the rigid-perfectly-plastic small-deflection problem.

[Equilibrium and principal-moment checks](assets/gap_pp3_von_karman/dh36-combined-static-bound.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_combined_static_bound.py docs/assets/gap_pp3_von_karman/dh36-twist-lower-bound.json --check-against docs/assets/gap_pp3_von_karman/dh36-combined-static-bound.json
```
