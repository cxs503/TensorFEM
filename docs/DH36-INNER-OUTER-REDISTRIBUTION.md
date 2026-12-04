# Combining load-interior and exterior plate redistribution fields

Use the same 20 mm DH36 plate, 374.2 MPa yield stress, simple supports with restrained corners, and the [previous six-direction fits](DH36-SIX-DIRECTION-INITIAL-FIT.md). Keep all support-region and exterior quarter-span fields. For a load patch (u,v), add rectangles of width u/4 or 3u/4 at heights v/2 and v. Add the corresponding height fractions v/4 and 3v/4 at widths u/2 and u. Their strip-minus-twist fields add zero external load. Compare the certified pressure with the previous best on the identical physical load patch.

Fit at most twelve linear programs starting with six axes, then rescale each candidate by its exact Bernstein principal-moment envelope. Verify virtual work at four independent displacements and compare with the original independent kinematic upper bound. The fitted field is recorded even when the stronger result comes from a previous trial.

| Plate / patch (m) | Previous lower (MPa) | Best lower (MPa) | Independent upper (MPa) | Remaining interval |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.954186 | 1.954186 | 2.048945 | 4.625% |
| 2 × 1 / 2 × 1 | 0.523880 | 0.523880 | 0.529146 | 0.995% |
| 1 × 1 / 1 × 1 | 0.898080 | 0.898080 | 0.898080 | 0.000% |
| 2 × 1 / 1 × 0.25 | 1.872766 | 1.875785 | 1.902763 | 1.418% |

[Independent replay, coefficients and residuals](assets/gap_pp3_von_karman/dh36-inner-outer-redistribution.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-six-direction-redistribution.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --check-against docs/assets/gap_pp3_von_karman/dh36-inner-outer-redistribution.json
```
