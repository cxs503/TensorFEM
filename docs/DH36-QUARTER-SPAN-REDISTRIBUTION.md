# Quarter-span moment fields outside the applied patch

Use the [support-region static certificate](DH36-SUPPORT-REGION-REDISTRIBUTION.md) for the 20 mm DH36 simply supported plate with restrained corners and 374.2 MPa yield strength. Between load extent u and panel span a, add u+(a−u)/4 and u+3(a−u)/4. Pair each with the original or full span in the transverse direction. Apply the construction in both directions and retain the previous mixed strip-minus-twist regions. The applied pressure still acts only on the prescribed central rectangle.

Certify every candidate by the maximum principal moment of the piecewise Bernstein coefficients, allowing twelve directional fits. Compare the strongest new feasible pressure and the previous bound, retaining the larger as lower bound. Independently check the continuous fields by quadrature, four virtual work integrals, and the external kinematic upper pressure. Record the newly fitted pressure separately in field.pressure_Pa so the effect of the additional widths can be assessed even when the previous bound wins.

| Plate / patch (m) | Previous lower (MPa) | Best lower (MPa) | Independent upper (MPa) | Remaining interval |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.926288 | 1.954186 | 2.048945 | 4.625% |
| 2 × 1 / 2 × 1 | 0.523880 | 0.523880 | 0.529146 | 0.995% |
| 1 × 1 / 1 × 1 | 0.898080 | 0.898080 | 0.898080 | 0.000% |
| 2 × 1 / 1 × 0.25 | 1.860720 | 1.872766 | 1.902763 | 1.576% |

[Full static fields and equilibrium checks](assets/gap_pp3_von_karman/dh36-quarter-span-redistribution.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-support-region-redistribution.json --include-plate-scale --refine-directions --quarter-spans --check-against docs/assets/gap_pp3_von_karman/dh36-quarter-span-redistribution.json
```
