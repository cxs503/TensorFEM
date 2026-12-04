# Continuous-thickness J2 resultants under equibiaxial extension and bending

Use the same 20 mm DH36 section and [independent cyclic bending data](DH36-REVERSE-YIELD-ONSET.md). Start from a homogeneous virgin state and prescribe equal principal midplane strains and curvatures, varying proportionally within each increment. At each through-thickness interval the trial stress and isotropic yield strength are affine in height. Split at their tensile and compressive crossings. The scalar return mapping retains piecewise-affine stress and history; integrate stress and its first moment exactly on each interval. Report one force per unit width and one bending moment per unit width for each prescribed state. This section model assumes equal biaxial plane stress throughout loading.

```python
from tensorfem.equibiaxial_section import equibiaxial_section_path

response = equibiaxial_section_path([(0., 0.216), (0., -0.075)], young=206e9,
    poisson=0.3, thickness=0.020, yield_stress=374.2e6, hardening=1e9)
print(response[-1].membrane_force, response[-1].bending_moment)
```

Compare five successive combined extension/bending steps with independently sampled fibres and adaptive quadrature in 32 and 64 fixed strips. Errors below use the 64-strip reference. The archive retains the reference changes on refinement. Four separate pure-bending reversals reproduce the independently integrated free curvatures within 5.621e-16 m⁻¹.

| Midplane strain | Curvature (1/m) | Membrane (N/m) | Moment (N) | Force error (N/m) | Moment error (N) |
|---:|---:|---:|---:|---:|---:|
| 8.900874e-04 | +0.1525864 | +3984400.04822 | +20528.00036 | +0.000e+00 | +3.638e-12 |
| -5.721990e-04 | +0.2288796 | -3009031.28951 | +23098.50046 | +4.657e-10 | +0.000e+00 |
| 1.907330e-04 | -0.1780175 | +551955.51933 | -33662.01673 | -1.803e-07 | -4.584e-09 |
| -1.017243e-03 | -0.0381466 | -6228695.46738 | -4294.75094 | +7.143e-07 | -3.352e-09 |
| 1.271553e-04 | +0.0000000 | +506904.53262 | +3189.24906 | -4.505e-08 | +4.557e-10 |

[Loads, independent resultants and quadrature controls](assets/gap_pp3_von_karman/dh36-continuous-yield-fronts.json)

```bash
python -m pip install -e .
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_equibiaxial_section.py tests/test_layered_shell_reverse_bending.py tests/test_layered_shell4_plasticity.py
python scripts/verify_equibiaxial_section_fronts.py docs/assets/gap_pp3_von_karman/dh36-reverse-bending.json --check-against docs/assets/gap_pp3_von_karman/dh36-continuous-yield-fronts.json
```
