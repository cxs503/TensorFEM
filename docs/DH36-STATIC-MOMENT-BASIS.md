# Static plate limit with superposed strip, twist and Airy moment fields

Use the simply supported 20 mm DH36 plate with yield stress 374.2 MPa and corners held down. Acceptable Johansen principal moments lie between ±σᵧt²/4. Add the two independent strip fields, one twisting field and nine self-equilibrated rotated Hessians from the [single-potential study](DH36-AIRY-EXACT-PRINCIPAL.md). Core half-widths for each axis are 0.4, 0.7 and 1.0 times the corresponding patch half-width. The three nonnegative strip and twist pressures sum to the applied pressure. Each signed potential amplitude has units of N. Call `static_patch_moment_basis(a,b,thickness,yield_stress,patch)` from `tensorfem.plate_patch_moment_basis` to recover all amplitudes and the certified pressure.

Partition the first quadrant at every core and patch interface. On each rectangle the moment entries have degree at most two in each coordinate. Express them in the degree-(2,2) Bernstein basis using values at the endpoints and midpoint in each direction. The actual tensor is a convex combination of the nine coefficient tensors. A linear program fits the amplitudes using projections on 48 directions. Compute the exact spectral norm of every resulting coefficient tensor, then scale all amplitudes by the ratio of plastic capacity to their maximum norm. This last step enforces the continuous yield constraint between sampled directions and throughout every rectangle. Opposite quadrants give the same principal magnitudes by reflection. The basis is restricted, so this certifies a lower bound.

Independently evaluate actual principal moments and integrate four equilibrated cosine virtual works with Gauss quadrature partitioned at every join. Relative intervals are (upper−lower)/upper. The previous certified fields give the tighter bounds on the two uniform-load controls.

| Plate (m) | Patch (m) | Previous lower (MPa) | Combined basis (MPa) | Best lower (MPa) | Ridge upper (MPa) | Relative interval (%) |
|---|---|---:|---:|---:|---:|---:|
| 2 × 1 | 0.5 × 0.5 | 1.343052 | 1.538787 | 1.538787 | 2.048945 | 24.899 |
| 2 × 1 | 2 × 1 | 0.523880 | 0.508877 | 0.523880 | 0.529146 | 0.995 |
| 1 × 1 | 1 × 1 | 0.898080 | 0.873057 | 0.898080 | 0.898080 | 0.000 |
| 2 × 1 | 1 × 0.25 | 1.306298 | 1.670332 | 1.670332 | 1.902763 | 12.215 |

[Selected fields, work residuals and yield checks](assets/gap_pp3_von_karman/dh36-static-moment-basis.json) · [Previous static fields](DH36-COMBINED-STATIC-BOUND.md) · [Independent upper bounds](DH36-RIDGE-FITTED-MESH.md)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-airy-exact-principal.json --check-against docs/assets/gap_pp3_von_karman/dh36-static-moment-basis.json
```
