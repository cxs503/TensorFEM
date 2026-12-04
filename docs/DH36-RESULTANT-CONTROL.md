# Load control of a continuous equibiaxial DH36 plate section

Prescribe the membrane force per unit width (N/m) and bending moment per unit width (N) measured by [independent 64-strip integration](DH36-CONTINUOUS-YIELD-FRONTS.md). Compare the recovered strain and curvature with the five originating strain-controlled states. From each prefix, add a zero-load endpoint and compare with the [independently checked free membrane and bending equilibria](DH36-COMBINED-FREE-RELEASE.md). Each Newton iteration reuses the previous accepted plastic history. The tangent integrates the elastic or plastic modulus on each interval between yield fronts and couples membrane strain to curvature. Screen each trial update by the normalized resultant residual.

```python
from tensorfem.equibiaxial_section import equibiaxial_resultant_path

path = equibiaxial_resultant_path([(1.5e6, 20000.), (0., 0.)], young=206e9,
    poisson=.3, thickness=.020, yield_stress=374.2e6, hardening=1e9)
print(path[-1].midplane_strain, path[-1].curvature, path[-1].resultants)
```

The material has positive isotropic hardening. For perfect plasticity an unattainable target can exhaust the sectional stiffness; unsuccessful trials raise an error. Provide intermediate targets when the loading path must resolve a change of direction.

| Step | Prescribed force (N/m) | Prescribed moment (N) | Recovered strain (µε) | Recovered curvature (1/m) | Free strain error | Free curvature error (1/m) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | +3984400.0482 | +20528.00036 | +890.0874 | +0.1525864 | -1.924e-18 | -3.747e-16 |
| 2 | -3009031.2895 | +23098.50046 | -572.1990 | +0.2288796 | -9.758e-19 | -5.967e-16 |
| 3 | +551955.5193 | -33662.01673 | +190.7330 | -0.1780175 | -4.245e-16 | +9.047e-13 |
| 4 | -6228695.4674 | -4294.75094 | -1017.2427 | -0.0381466 | +1.324e-17 | +9.596e-13 |
| 5 | +506904.5326 | +3189.24906 | +127.1553 | +0.0000000 | +1.298e-17 | +9.596e-13 |

[Loaded and released states with force and moment residuals](assets/gap_pp3_von_karman/dh36-resultant-control.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_equibiaxial_section.py
python scripts/verify_dh36_resultant_control.py docs/assets/gap_pp3_von_karman/dh36-continuous-yield-fronts.json docs/assets/gap_pp3_von_karman/dh36-combined-free-release.json --check-against docs/assets/gap_pp3_von_karman/dh36-resultant-control.json
```
