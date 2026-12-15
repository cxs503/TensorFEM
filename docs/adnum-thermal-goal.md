# Thermal compliance at a target absolute tolerance

The optional module `tensorfem.thermal_goal` exercises the existing Q4 steady conduction solver. Core solver defaults, sparse gradient restrictions and data models are unchanged. This is an adaptation of the curl idea in [A20](https://github.com/cxs503/TensorPapers/tree/77ae82ff3bd55df70a035d15566c90e10c908f03/papers/adnum-classical-numerics/evidence/R13) to square Q4 elements. It does not import the paper code.

## Contract

Use unit source and thickness, homogeneous Dirichlet data on every exterior edge, and constant scalar conductivity k > 0. The domain is a unit square or a two-by-two square with its lower right quadrant removed. The goal J is the integral of temperature. In exact arithmetic, testing the weak equation with the exact solution and completing the square gives

    lower = 2 integral(u_h) - k integral(|grad u_h|^2) <= J
    J <= upper = integral(|q|^2) / k   whenever div q = -1.

For the upper bound, integration by parts gives J = integral(q dot grad u). Apply Cauchy-Schwarz and k integral(|grad u|^2) = J. Use q = -(x,y)/2 + curl(psi), with a continuous biquadratic stream function. The normal trace is continuous across shared edges by equality of tangential derivatives. Only the constant mode is pinned. Three-point tensor Gauss integration is exact for the resulting polynomial squares on this affine grid. Minimization tightens the upper bound. It need not span all feasible fluxes. Stationarity is diagnostic. Floating-point roundoff is not enclosed.

The raw discrete value and its derivative are reported separately. The budget applies to the midpoint of [lower,upper]. For this constant-k load-independent problem J(k) = J(1)/k, so the derivative bounds are [-upper/k,-lower/k]. Do not differentiate an arbitrary inequality to infer derivative bounds. Dense AD traces the actual solve. Sparse implicit AD holds the solved state fixed and computes the contraction of the derivative of the assembled conductivity matrix with the primal and adjoint (identical here). The analytical control integrates the discrete gradient energy directly. The FD path solves three times including the central state.

## Reproduction

With CPU PyTorch, NumPy, pytest and SciPy available, run from the repository root with a fresh output path.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_thermal_goal.py
python examples/adnum_thermal_goal.py thermal.jsonl
```

There are 46 method/grid groups, one excluded warmup per group and five randomized measured repeats. For the dense methods stop at 24 cells per unit to bound memory. For the L domain continue both sparse methods to 64. Timing includes meshes, native assembly, solve, sensitivity, flux recovery and audit. A parallel compiler workload shared this CPU host. Do not generalize these timings to a deployment.

## First CPU evidence

On TensorFEM base 3770e8373447a8c2e82ea29076d27d5ea5fe5693, CPU torch 2.15.0+cpu, FP64, one thread, Python 3.12.16, SciPy 1.17.0, the targeted module had 29 passing tests. The square has an independent odd double sine series reference with a bounded tail. There is no exact L-domain reference in these tests. The L-domain result is a numerical enclosure audit only.

| Domain | Cells per unit | Q4 cells | Radius | Budget 1e-4 |
| --- | ---: | ---: | ---: | --- |
| Square | 16 | 256 | 1.02158e-4 | reject |
| Square | 24 | 576 | 4.54452e-5 | accept |
| L | 48 | 6912 | 1.11317e-4 | reject |
| L | 64 | 12288 | 7.09658e-5 | accept |

Maximum absolute deviation of the AD derivatives from discrete scaling was 1.34e-14. At L/64 the median times were 1453.46 ms for sparse analytic and 1576.96 ms for sparse implicit AD. This case supports accuracy with a sparse sensitivity path, without an AD speed benefit. CPU checks used exact solver file snapshots and omitted unrelated package initialization. No GPU or production qualification is implied.
