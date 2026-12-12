# ADNUM C03 — paired finite-strain TET4 study

Parent: [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base 57ced36824054aa2a2538df59296793e80da10c4. Traditional FE, not model training.

## Formulation
Compressible NH energy W = mu/2 (F:F-3) - mu ln J + lambda/2 (ln J)^2. P = mu F + (lambda ln J - mu) F^-T. For H=F^-T, A_iJkL = mu delta_ik delta_JL + lambda H_iJ H_kL + (mu-lambda ln J) H_iL H_kJ. Analytic backend uses no AD; ad_batch differentiates the identical P locally via vmap(jacrev). Both new backends use the same batched force and global assembly. Legacy AD remains the default. No change to Newton stopping or loading policy.

## Reproduction and evidence
Run `python -m pytest -q tests/test_adnum_c03.py` and `python examples/adnum_c03.py --slabs 1 2 4 --stretch 1.2 1.5`. Original measurements are in [adnum_c03_cpu_evidence.json](adnum_c03_cpu_evidence.json) (original conversation JSON was parsed and serialized without changing data values). Python 3.13.5, torch 2.10.0+cpu, x86_64, single thread FP64. Previous isolated source replay with exact patched files and selected original driver/gradient excerpts: 8 targeted tests passed, 90 timed complete solves, plus material and assembly measurements. Not full checkout CI. The benchmark uses an affine uniaxial-strain solution: independent nominal stress formula and displacement, not a general 3D convergence study.

| Tets | Stretch | Backend | Median solve ms | Newton corrections | Retries |
|---:|---:|---|---:|---:|---:|
| 6 | 1.2 | legacy | 707.608 | 18 | 0 |
| 6 | 1.2 | analytic | 36.885 | 18 | 0 |
| 6 | 1.2 | ad_batch | 80.165 | 18 | 0 |
| 6 | 1.5 | legacy | 765.939 | 21 | 0 |
| 6 | 1.5 | analytic | 41.732 | 21 | 0 |
| 6 | 1.5 | ad_batch | 87.267 | 21 | 0 |
| 12 | 1.2 | legacy | 1351.222 | 18 | 0 |
| 12 | 1.2 | analytic | 38.212 | 18 | 0 |
| 12 | 1.2 | ad_batch | 82.661 | 18 | 0 |
| 12 | 1.5 | legacy | 1538.294 | 21 | 0 |
| 12 | 1.5 | analytic | 42.669 | 21 | 0 |
| 12 | 1.5 | ad_batch | 90.057 | 21 | 0 |
| 24 | 1.2 | legacy | 2678.065 | 18 | 0 |
| 24 | 1.2 | analytic | 41.732 | 18 | 0 |
| 24 | 1.2 | ad_batch | 88.869 | 18 | 0 |
| 24 | 1.5 | legacy | 3009.131 | 21 | 0 |
| 24 | 1.5 | analytic | 44.913 | 21 | 0 |
| 24 | 1.5 | ad_batch | 95.685 | 21 | 0 |

Maximum material tangent relative difference 8.2471e-16, maximum relative displacement error 2.9357e-16, stress error 9.9429e-16. The batched AD improvement over legacy combines assembly and differentiation optimizations; the matched analytic/ad_batch comparison measures derivative strategy in otherwise matched assembly. At stretch 1.5, 24 TET4s, legacy 3009.131 ms, analytic 44.913 ms, batched AD 95.685 ms. Do not infer generic 3x performance qualification, physical experimental validation, or GPU speedup. Missing non-affine mesh convergence, warmed peak RSS, broader near-incompressibility and GPU/MPI testing. Retain normal CI and original acceptance gates.
