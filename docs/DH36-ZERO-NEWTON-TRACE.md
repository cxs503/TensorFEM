# Newton residuals on the first zero-load trial of the DH36 plate

Use the [three-grid 3 MPa patch case](DH36-3MPA-THREE-GRIDS.md). After reaching 3 MPa and then the first two requested unloading targets, trace the first trial at exactly zero external pressure. At each actual assembly record the Euclidean norm of the free residual, its six nodal components and the central deflection. Check that the component norms recover the assembled norm. The translational components are forces and the rotational components are moments; the reported norm uses the existing numerical scaling of the solver. The accepted pressure and permanent set after any later bisection are recorded separately in the mesh benchmark. The strict zero-load threshold is 1e-8.

| Mesh | Ladder | Iterations | Minimum norm | Last norm | Last transverse-force norm |
|---|---|---:|---:|---:|---:|
| 24x12 | coarse | 7 | 9.09013e-09 | 9.09013e-09 | 9.06054e-09 |
| 48x24 | coarse | 25 | 1.54644e-08 | 1.55160e-08 | 1.54769e-08 |
| 48x24 | fine | 25 | 1.61152e-08 | 1.69652e-08 | 1.69321e-08 |

[dh36-first-zero-24x12-coarse](assets/gap_pp3_von_karman/dh36-first-zero-24x12-coarse.json) · [dh36-first-zero-48x24-coarse](assets/gap_pp3_von_karman/dh36-first-zero-48x24-coarse.json) · [dh36-first-zero-48x24-fine](assets/gap_pp3_von_karman/dh36-first-zero-48x24-fine.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_zero_newton.py --mesh 24x12 --ladder coarse --check-against "$d/dh36-first-zero-24x12-coarse.json"
python scripts/verify_dh36_zero_newton.py --mesh 48x24 --ladder coarse --check-against "$d/dh36-first-zero-48x24-coarse.json"
python scripts/verify_dh36_zero_newton.py --mesh 48x24 --ladder fine --check-against "$d/dh36-first-zero-48x24-fine.json"
```
