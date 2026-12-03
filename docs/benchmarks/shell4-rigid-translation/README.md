# Rigid translation of a deformed inclined layered Q4 shell

A constant global displacement has zero gradient. Adding it to all four nodes must preserve membrane and bending stress, translational force, nodal moment and the consistent tangent. Rotate nodal displacement differences into the facet frame before evaluating strains. Keep nodal rotations for the shear contribution.

The skew, inclined element uses a 0.02 m thickness, three layers, two thickness Gauss points per layer, E = 200 GPa, Poisson ratio 0.3, yield stress 355 MPa and hardening modulus 1 GPa. The script supplies all four corner coordinates and float64 nodal inputs. Use dyadic displacement amplitudes 2⁻¹⁹ and 2⁻¹², with both linear and von Kármán strain. Translate by (1, −1/2, 1/4) times each of 1, 1024 and 1048576 m. The input differences are exactly representable. Translation invariance is the independent reference. The larger offsets expose cancellation when absolute nodal displacements are rotated before subtracting.

| Largest absolute change over 12 cases | Previous implementation | Relative global displacements |
|---|---:|---:|
| Nodal force (N) | 0.3239807 | 0 |
| Nodal moment (N m) | 0.009461355 | 0 |
| Stress (Pa) | 37.65555 | 0 |
| Relative tangent norm | 2.243966e-08 | 0 |

The cases include virgin elastic and plastically strained material points. The final values apply to these inputs. A plate's zero-load equilibrium requires a separate structural run. [Previous results](before.json) · [Current results](translated-element.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/benchmarks/shell4-rigid-translation
python scripts/verify_shell4_rigid_translation.py --check-against "$d/translated-element.json"
python -m pytest -q tests/test_layered_shell4_plasticity.py tests/test_layered_shell4_membrane_work.py
```

For the historical run, execute the same verification script with `PYTHONPATH` pointing to the `src` directory of solver revision `76d8f6eec2016cb74b7c84d6faebdb47ccd07ca1` and compare with `before.json`.
