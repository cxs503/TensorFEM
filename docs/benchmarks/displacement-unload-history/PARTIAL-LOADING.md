# Springback from the last accepted displacement substep

Load a restrained 2 × 1 × 0.020 m plate through a centred 0.5 m square patch. Use 8 × 4 Shell4 elements, four material layers, small-displacement kinematics, E = 206 GPa, Poisson ratio 0.3, DH36 yield stress 374.2 MPa and 1 GPa isotropic hardening. Target 0.5 and 3 times the elastic yield deflection, allow three subdivisions and stop accepting points beyond 1.1 times the elastic deflection at the same pressure.

The guard accepts the first half of the large increment, giving a plastic state at ratio 1.75. Subsequent subdivisions exhaust the budget. Independently prescribe the accepted prefix (0.5, 1.75) without attempting the final target. Compare every nodal degree of freedom, every plastic strain tensor and accumulated strain at every integration point. Unload both paths to zero using 16 bracket iterations and a free residual tolerance of 1e-7. Before the correction, the stored displacement and internal state could revert to the previous outer target while the path listed the accepted subdivision. The accepted prefix checks the numerical continuation of the same discrete model.

| Implementation | Centre state minus accepted record (mm) | Max accumulated strain difference | Max plastic strain component difference | Guard path permanent set (mm) | Prefix permanent set (mm) |
|---|---:|---:|---:|---:|---:|
| Before | -18.495056 | 0.00030567468 | 0.00029347738 | 1.8600844e-15 | 0.59910925 |
| Corrected | 0 | 0 | 0 | 0.59910925 | 0.59910925 |

[Prior result](partial-loading-before.json) · [Corrected result](partial-loading.json). Two independent single-thread CPU reruns reproduced the corrected file byte for byte.

```sh
python -m pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src
python -m pytest -q tests/test_gap_pp3_plate_displacement_control.py
python scripts/verify_displacement_partial_loading.py --check-against docs/benchmarks/displacement-unload-history/partial-loading.json
```
