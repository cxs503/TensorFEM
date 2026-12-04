# Static redistribution of patch moments using an Airy potential

Use the simply supported 20 mm DH36 Johansen plate (yield stress 374.2 MPa). For half-spans A and B and patch half-widths U and V, begin with Mxy = p clip(x,−U,U) clip(y,−V,V)/2. To this moment tensor add the rotated Hessian of Φ = p c f(x) g(y), i.e. add Φ,yy to Mxx, Φ,xx to Myy and −Φ,xy to Mxy. Its double divergence vanishes distributionally even across the joins. The normal moment on the x supports vanishes because f is zero there, and similarly for g on the y supports.

Take f(x) = A−|x| beyond its core s and A−s/2−x²/(2s) inside, with the same prescription for g. For each rectangular region separated by core and patch boundaries, bound the diagonal magnitudes by their largest one-sided values. Twist is bilinear there, so its absolute maximum occurs at a corner. The spectral radius of the resulting nonnegative symmetric envelope bounds both absolute principal moments everywhere. Dividing the plastic moment by the peak envelope for unit pressure gives a certified static pressure. The selected fields come from 80 candidate triples per geometry. This finite search and conservative envelope need not attain the best field. Call `airy_patch_lower_bound(a,b,t,yield_stress,patch,core,coefficient)` with core half-widths in metres and coefficient in square metres.

Check equilibrium independently by integrating the internal and applied virtual work of four simply supported cosine deflections on every piece. Check principal moments using symmetric eigensolves at quadrature points. Retain the strongest certified lower bound from the previous fields and the new family. The upper bound follows independently from the finite-ridge mechanism.

| Plate (m) | Patch (m) | Previous lower (MPa) | Airy field (MPa) | Best lower (MPa) | Ridge upper (MPa) | Relative interval (%) |
|---|---|---:|---:|---:|---:|---:|
| 2 × 1 | 0.5 × 0.5 | 1.197440 | 1.330489 | 1.330489 | 2.048945 | 35.065 |
| 2 × 1 | 2 × 1 | 0.523880 | 0.171063 | 0.523880 | 0.529146 | 0.995 |
| 1 × 1 | 1 × 1 | 0.898080 | 0.342126 | 0.898080 | 0.898080 | 0.000 |
| 2 × 1 | 1 × 0.25 | 1.247333 | 1.277269 | 1.277269 | 1.902763 | 32.873 |

[Selected fields, work residuals and yield checks](assets/gap_pp3_von_karman/dh36-airy-patch-field.json) · [Previous static fields](DH36-COMBINED-STATIC-BOUND.md) · [Independent upper bounds](DH36-RIDGE-FITTED-MESH.md)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_airy_patch_field.py docs/assets/gap_pp3_von_karman/dh36-combined-static-bound.json --check-against docs/assets/gap_pp3_von_karman/dh36-airy-patch-field.json
```
