# Fitting plate moments with fewer initial yield directions

Use the [quarter-span DH36 plate fields](DH36-QUARTER-SPAN-REDISTRIBUTION.md) and a maximum of twelve linear programs for each load patch. Pass initial_directions=6 to static_patch_moment_basis to place six equally spaced axes over a half-turn. Each axis contributes two yield inequalities for each Bernstein control tensor. After each fit, compute its exact principal moments and rescale the entire field by the worst spectral radius. Add violated principal axes to the next fit and retain the strongest certified field. Use the original 48-axis result as a separate comparator. The initial constraint counts are structural measurements, independent of machine speed.

Check the square analytic pressure and the other three independent kinematic upper bounds, integrate four virtual displacements on the piecewise moment field, and evaluate principal moments independently at Gauss points. Recompute the four fitted cases twice. Separate the initial-seed comparison from the strongest previously verified lower pressure.

| Plate / patch (m) | Initial inequalities (48 → 6) | Field from 48 seeds (MPa) | Field from 6 seeds (MPa) | Best retained lower bound (MPa) |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 55296 → 6912 | 1.954186 | 1.952736 | 1.954186 |
| 2 × 1 / 2 × 1 | 13824 → 1728 | 0.513269 | 0.513269 | 0.523880 |
| 1 × 1 / 1 × 1 | 13824 → 1728 | 0.881198 | 0.881198 | 0.898080 |
| 2 × 1 / 1 × 0.25 | 55296 → 6912 | 1.872766 | 1.872766 | 1.872766 |

[Coefficients, selected fit, inequalities and equilibrium residuals](assets/gap_pp3_von_karman/dh36-six-direction-redistribution.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-quarter-span-redistribution.json --include-plate-scale --refine-directions --quarter-spans --initial-directions 6 --check-against docs/assets/gap_pp3_von_karman/dh36-six-direction-redistribution.json
```
