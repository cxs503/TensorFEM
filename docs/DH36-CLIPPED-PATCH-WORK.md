# Exact external work on partially loaded plate facets

Simply support all four edges of a rectangular 20 mm DH36 plate, with ideal Johansen bending strength mₚ = 374.2 MPa × (0.020 m)²/4. Centre the rectangular load and set deflection to zero at the supports. The linear program minimizes hinge dissipation at unit integrated patch deflection. Clip each triangle against the load footprint while interpolating its three basis functions, then integrate the linear functions over a polygon fan. Equal shares of the clipped area recover its total but can misrepresent the first moments.

The independent reference integrates vertical slices using two Gauss points per smooth interval. On each interval the slice integral of the affine deflection is at most quadratic. Refit the facet planes independently and sum hinge length times the gradient jump and plastic moment. Compare that work divided by the slice integral to the optimized pressure. The fully loaded square also has the exact pressure 24mₚ/a².

| Plate (m) | Patch (m) | Grid | Equal-share work error on corrected mechanism (%) | Verified mechanism pressure (MPa) |
|---|---|---|---:|---:|
| 1 × 1 | 1 × 1 | 8 × 8 | -0.0000 | 0.898080 |
| 2 × 1 | 0.5 × 0.5 | 8 × 4 | 0.0000 | 2.394880 |
| 2 × 1 | 0.5 × 0.5 | 6 × 4 | 2.7778 | 2.195307 |
| 2 × 1 | 0.65 × 0.35 | 8 × 6 | -1.9550 | 2.129492 |

On the 6 × 4 grid the 0.5 m square patch previously gave 2.135974 MPa, compared with 2.195307 MPa after correction. For the 0.65 × 0.35 m patch the pressure changes from 2.171953 to 2.129492 MPa. Each corrected discrete pressure bounds collapse from above. The independent finite-ridge bound for the 0.5 m square patch remains tighter at 2.048945 MPa. [Ridge mechanism](DH36-RIDGE-PATCH-BOUND.md) · [Numerical records](assets/gap_pp3_von_karman/dh36-clipped-patch-work.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_clipped_patch_work.py --check-against docs/assets/gap_pp3_von_karman/dh36-clipped-patch-work.json
```
