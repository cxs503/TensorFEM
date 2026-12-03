# Loading a shell beyond its initial plastic moment

Use the 2 × 1 × 0.020 m simply supported plate with four midpoint layers, an 8 × 4 mesh and a centred 0.5 m square pressure patch. The elastic modulus is 206 GPa, Poisson ratio 0.3 and initial yield stress 374.2 MPa. Set isotropic hardening to 1 GPa and repeat at 10 GPa for sensitivity. Use small-displacement kinematics to exercise section admissibility; the artificial large deflections do not qualify structural capacity. Prescribe 0.5, 1, 2, 3, 4 and 6 times the reference yield deflection with a three-subdivision budget. Repeat the 1 GPa calculation with an additional displacement ratio of 5 in the last increment. Both Newton solvers use a relative residual tolerance of 1e-10.

For each recorded pressure, solve the plate again using pressure control from a virgin initial history. Independently integrate the layer stresses using NumPy. At each in-plane Gauss point compute the quadratic equivalent moment and the bound from the sum of (initial yield stress + hardening × accumulated plastic strain) × |layer height| × layer thickness. Taking the ratio at each point before the maximum keeps the moment and its local strength paired. The initial reference moment is 37420 N·m/m. A ratio above one relative to this initial moment can be admissible after hardening.

| H (GPa) | Added ratio 5 (0/1) | Old last ratio | Corrected last ratio | Final pressure (MPa) | Final peak moment / initial moment | Largest local utilization on path | Max centre difference from force control (m) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 4 | 6 | 1.8042112 | 1.0179172 | 0.99965282 | 0.0023247971 |
| 10 | 0 | 3.25 | 6 | 1.9535089 | 1.1680251 | 0.99972602 | 8.7073404e-13 |
| 1 | 1 | 4 | 6 | 1.8038444 | 1.0179289 | 0.9994494 | 0.018766567 |

At 1 GPa the maximum pressure-control displacement difference is 2.3248 mm with the original ladder and 18.7666 mm after adding the intermediate step. Both controls satisfy their equilibrium criteria. The local bound tests admissibility; agreement of the two paths is separately measured and depends on the loading increments.

Two single-thread CPU repeats produced identical corrected records. The independently driven pressure path uses the same element and material law. The records include every pressure, moment, local bound and displacement error.

[Prior cutoff](hardened-section-before.json) · [Corrected paths](hardened-section.json)

```sh
python -m pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src
python -m pytest -q tests/test_gap_pp3_plate_displacement_control.py tests/test_layered_shell4_plasticity.py
python scripts/verify_displacement_section_hardening.py --check-against docs/benchmarks/displacement-unload-history/hardened-section.json
```
