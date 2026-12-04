# Redistributing moments between the pressure patch and the supports

Use the [previous three-subpatch certificate](DH36-STRIP-TWIST-REDISTRIBUTION.md) on the simply supported 20 mm DH36 plate (yield stress 374.2 MPa, restrained corners). Keep the applied pressure fixed on the original central rectangle. For each plate side length a and corresponding patch length u, take region lengths u/2, u, (a+u)/2 and a. Cross the two sets of lengths and remove duplicates and the original load patch. Each remaining rectangle supplies two zero-load strip-minus-twist modes. This allows the balancing moments to extend through the unloaded ligament all the way to a support.

Split both Bernstein rectangles and independent 16-point Gauss quadrature at every region edge. Check the yield certificate against principal moments and verify the total load by four virtual work integrals. Compare the best certified lower pressure to the independent kinematic upper pressure. The uniform square admits the analytic check 24 times the plastic moment divided by the squared side length. Keep the strongest field certified by exact spectral rescaling in up to twelve angular fits. Record the fit selected and the number of direction refinements. All pressures and residuals were computed twice.

| Plate / patch (m) | Previous lower (MPa) | Best lower (MPa) | Independent upper (MPa) | Remaining interval |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.585513 | 1.926288 | 2.048945 | 5.986% |
| 2 × 1 / 2 × 1 | 0.523880 | 0.523880 | 0.529146 | 0.995% |
| 1 × 1 / 1 × 1 | 0.898080 | 0.898080 | 0.898080 | 0.000% |
| 2 × 1 / 1 × 0.25 | 1.698001 | 1.860720 | 1.902763 | 2.210% |

[Region sizes, force amplitudes and residuals](assets/gap_pp3_von_karman/dh36-support-region-redistribution.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-strip-twist-redistribution.json --include-plate-scale --refine-directions --support-regions --check-against docs/assets/gap_pp3_von_karman/dh36-support-region-redistribution.json
```
