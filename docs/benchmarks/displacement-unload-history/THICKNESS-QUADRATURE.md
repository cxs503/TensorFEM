# Through-thickness quadrature and independent DH36 control paths

The [hardened section case](HARDENED-SECTION.md) found up to 18.77 mm difference between force and displacement control despite admissible stresses. Use the same 8 × 4 four-layer plate, 2 × 1 × 0.020 m with a centred 0.5 m square patch, E = 206 GPa, Poisson ratio 0.3, yield stress 374.2 MPa and H = 1 GPa. Compare three integration rules in small-displacement kinematics. Each scheme uses its own elastic probe to scale the prescribed deflections. The independent pressure-controlled solver starts virgin and receives only the accepted pressure sequence. Use the same relative Newton tolerance of 1e-10 in both controls.

The default corrected midpoint scheme adds the within-layer bending term using the current midpoint material tangent. Plain midpoint (`exact_thickness=False`) omits this term. With `gauss_thickness=True`, integrate stresses and tangents at two Gauss points per layer, each with independent plastic history. Evaluate surface stress, local hardening capacity and section moments on these same fibers, on loading and for the recorded stresses on unloading. Independent NumPy integration of the pressure-controlled layer stresses gives the moment reference. The normalized difference is relative to the initial plastic moment. Compare the basic ladder 0.5, 1, 2, 3, 4, 6 with one also containing ratio 5.

| Rule | Added ratio 5 (0/1) | End centre (mm) | End pressure (MPa) | Maximum centre difference (m) | Maximum normalized moment difference |
|---|---:|---:|---:|---:|---:|
| corrected_midpoint | 0 | 88.776269 | 1.804211 | 0.0023248 | 0.000738193 |
| corrected_midpoint | 1 | 88.776269 | 1.803844 | 0.0187666 | 0.0878958 |
| midpoint | 0 | 94.679072 | 1.777157 | 2.32388e-12 | 1.45048e-11 |
| midpoint | 1 | 94.679072 | 1.777438 | 2.32388e-12 | 1.45048e-11 |
| gauss | 0 | 88.776269 | 1.747009 | 2.27318e-12 | 1.77542e-11 |
| gauss | 1 | 88.776269 | 1.747342 | 2.27318e-12 | 1.77542e-11 |

The largest displacement discrepancy between the two controls with Gauss integration is 2.273e-12 m. For this model and loading sequence the large mismatch is specific to the corrected midpoint rule. Spatial convergence and physical collapse capacity require separate evidence. Two full CPU runs reproduced every reported value.

[Pressure paths and local bounds](thickness-control-comparison.json)

```sh
python -m pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
python -m pytest -q tests/test_gap_pp3_plate_displacement_control.py tests/test_layered_shell4_plasticity.py tests/test_layered_shell_reverse_bending.py
python scripts/compare_displacement_thickness_rules.py --check-against docs/benchmarks/displacement-unload-history/thickness-control-comparison.json
```
