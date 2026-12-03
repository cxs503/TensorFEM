# Equilibrating a displacement-controlled plate at zero applied pressure

The [displacement-controlled bracket](README.md) stops at a pressure within 0.2% of the peak. Set `zero_load_residual_tolerance=1e-7` in `run_patch_plastic_displacement_path` to use the bracket displacement as a Newton starting guess and solve the free equilibrium equations at exactly zero external load. Start this last solve from the last accepted positive-load material history, including when the bracket estimate lies at negative pressure. Record the actual unscaled free residual norm, which combines nodal forces and moments in the assembly's SI units. Failure to meet the specified tolerance withholds the permanent set. Omitting the option retains the bracket criterion.

Use the same 8 × 4, four-layer 2 × 1 × 0.020 m DH36 plate, restrained in plane at −20 °C with 374.2 MPa yield stress, 206 GPa modulus, Poisson ratio 0.3 and 1 GPa isotropic hardening. Apply load over the centred 0.5 m square. Independently reach the same loaded state, then reduce pressure to zero in four and eight equal decrements. The two control paths use the same shell model. An elastic plate has zero analytical permanent deflection. Two full CPU repeats give identical result files.

| Deflection ratio | Bracket pressure (Pa) | Bracket set (mm) | Equilibrated pressure (Pa) | Equilibrated set (mm) | Free residual norm | Difference vs 8-step zero-load path (m) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 695.82 | 0.014449 | 0 | 0.000000 | 6.004e-11 | 5.97e-18 |
| 3.0 | 11615.29 | 30.170060 | 0 | 30.125711 | 1.147e-08 | -4.16e-17 |
| 6.0 | -16115.78 | 81.179569 | 0 | 81.189482 | 8.076e-08 | 1.25e-16 |

All three free residual norms are below the specified tolerance. Agreement with the independently stepped force-control path checks the numerical release of these discretized models. The absolute residual tolerance must be chosen for the assembly units and scales.

[Complete records](zero-load-equilibrium.json) · [Bracket records](plate.json)

```sh
python -m pip install -e .
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_gap_pp3_plate_displacement_control.py
python scripts/verify_displacement_unload_history.py --zero-load-residual-tolerance 1e-7 --check-against docs/benchmarks/displacement-unload-history/zero-load-equilibrium.json
```
