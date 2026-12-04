# Static twisting-moment lower bound for centred patches

Use the [simply supported DH36 plate and ridge kinematic bounds](DH36-RIDGE-PATCH-BOUND.md). For a u × v patch at the origin take f(x)=clip(x,−u/2,u/2), g(y)=clip(y,−v/2,v/2). Set Mxx=Myy=0 and Mxy=p f(x)g(y)/2. The equilibrium load is 2∂²Mxy/∂x∂y, exactly p inside the patch and zero outside. Both normal edge moments vanish; edges and corners restrain vertical deflection and may exert support reactions. Peak |Mxy| is puv/8. Principal moments are ±Mxy, so the Johansen limit is mₚ; for the Mises invariant the pure twisting limit is mₚ/√3. These give distinct certified static pressures for their respective rigid-plastic bending models.

Use `patch_twist_lower_bound(a,b,t,yield_stress,patch)` or `plastic_bound_bracket(..., include_static_twist=True)`. The latter uses the larger of two admissible Johansen lower bounds and retains the previously implemented upper mechanisms. The table below instead pairs that lower bound with the separately measured finite-ridge upper bound. Integrate the mixed derivative over cells on a nonaligned 17 × 13 control grid and compare with exact patch overlap. Independently integrate internal virtual work for three smooth zero-edge test modes and compare with analytical applied patch work.

| Plate (m) | Patch (m) | Strip lower (MPa) | Twist lower (MPa) | Ridge upper (MPa) | Maximum relative gap to ridge (%) |
|---|---|---:|---:|---:|---:|
| 2.00 × 1.00 | 0.50 × 0.50 | 0.570210 | 1.197440 | 2.048945 | 41.56 |
| 2.00 × 1.00 | 2.00 × 1.00 | 0.374200 | 0.149680 | 0.529146 | 29.28 |
| 1.00 × 1.00 | 1.00 × 1.00 | 0.598720 | 0.299360 | 0.898080 | 33.33 |
| 2.00 × 1.00 | 1.00 × 0.25 | 0.784038 | 1.197440 | 1.902763 | 37.07 |

The bracket refers to the small-deflection Johansen problem. A wide bracket leaves the true collapse pressure unresolved; the shell with hardening and membrane action needs its own loading path.

[Local balance, virtual work and both yield criteria](assets/gap_pp3_von_karman/dh36-twist-lower-bound.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_twist_lower_bound.py docs/assets/gap_pp3_von_karman/dh36-ridge-patch-bounds.json --check-against docs/assets/gap_pp3_von_karman/dh36-twist-lower-bound.json
```
