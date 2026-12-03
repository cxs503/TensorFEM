# Sparse augmented Newton equations for displacement-controlled DH36 springback

Set `sparse_tangent=True` to assemble the shell tangent in coalesced COO format. Map the free degrees of freedom to their equation numbers, append the negative reference pressure load as the last column and a unit entry for the prescribed centre deflection as the last row. Factor the complete nonsymmetric matrix with CPU SuperLU. The same sparse setting applies to the elastic probe, each loading and unloading increment and the optional zero-pressure correction. The algebraic control test includes a singular structural block whose augmented system has a unique solution.

Use a 2 × 1 × 0.020 m simply supported shell with in-plane restraints and a centred 0.5 m square pressure footprint. E = 206 GPa, Poisson ratio 0.3, yield stress 374.2 MPa, hardening 1 GPa. Use von Kármán kinematics and two Gauss points in each of four layers. Prescribe 0.5, 1, 2 and 3 times the elastic reference yield deflection, then unload to 0 Pa with a free residual tolerance of 1e-7. Compare every accepted pressure, centre displacement and peak equivalent plastic strain against a separate dense factorization. Repeat both paths from virgin states. The matrix columns count the values and indices stored for the initial augmented tangent. They exclude sparse LU fill, allocator overhead and element assembly workspace.

| Mesh | Augmented equations | Nonzeros | COO bytes | Dense bytes | Max pressure difference (Pa) | Max centre difference (m) | Sparse permanent set (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8×4 | 154 | 2336 | 56064 | 189728 | 3.0028e-06 | 1.9741e-15 | 30.667376 |
| 16×8 | 622 | 10675 | 256200 | 3095072 | 2.3912e-06 | 1.1102e-15 | 33.799671 |

[8×4 paths](sparse-displacement-8x4.json) · [16×8 paths](sparse-displacement-16x8.json)

```sh
python -m pip install -e . scipy
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_gap_pp3_plate_displacement_control.py tests/test_layered_shell4_plasticity.py
python scripts/verify_sparse_displacement_path.py --nx 8 --check-against docs/benchmarks/displacement-unload-history/sparse-displacement-8x4.json
python scripts/verify_sparse_displacement_path.py --nx 16 --check-against docs/benchmarks/displacement-unload-history/sparse-displacement-16x8.json
```
