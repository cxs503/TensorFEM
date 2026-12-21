# Flow linear solves and CPU/CUDA verification

The mixed velocity–pressure Jacobian is indefinite. Advection generally makes
it nonsymmetric. A forward Newton step solves with the free Jacobian, while a
backward pass solves with its transpose. Both use the same backend and double
precision. The implicit adjoint differentiates the converged residual, so the
factorization, line search and Krylov basis stay outside the autograd graph.

## Choosing a backend

| `backend` | Device | Linear method | Main cost or limit |
| --- | --- | --- | --- |
| `torch` | CPU or CUDA | Dense PyTorch linear solve | The free matrix alone uses 8 bytes times the square of the number of free unknowns. |
| `scipy` | CPU | Sparse CSC direct solve using SuperLU | Factorization fill can be substantial, especially in 3D. Requires the optional flow extra. |
| `gmres` | CPU or CUDA | PyTorch sparse CSR, preconditioned restarted GMRES | Convergence depends on the geometry, Reynolds number and constraints. |

`auto` uses dense PyTorch through 1,800 free unknowns. Above that size
it selects the sparse direct solver on CPU when SciPy is available and GMRES
otherwise. For reproducible comparisons choose an explicit backend and inspect
`flow.backend`. An unsuccessful solve raises an exception. No numerical
operand is moved to another device to recover from failure.

The assembly accepts duplicate COO contributions at shared nodes. GMRES
coalesces them, then scales both sides of the matrix. For the block structure

$$
A = \begin{pmatrix} K & G \\ -G^T & 0 \end{pmatrix}
$$

the velocity scale uses the row norms of $K$ as a diagonal matrix $D$. The
pressure scale uses the diagonal of $G^T D^{-1}G$. This avoids division by
the zero pressure diagonal. On the scaled system, the left preconditioner
uses two velocity Richardson updates, a pressure correction and two more
velocity updates. The velocity and pressure masks are inferred from the
nonzero and zero diagonal entries of this Taylor–Hood discretization.

The initial restart width is 96 or the system size, whichever is smaller.
A cycle that reduces the residual by a factor below 100 triggers a wider
restart, up to 512 directions. Growth beyond the initial width also respects
a 256 MiB basis budget. The limit is 18 cycles. The convergence test uses the
original matrix and a relative 2-norm tolerance of $10^{-10}$. All backends
independently check the returned solution against the original right-hand side
to $10^{-9}$. These checks measure algebraic error. They cannot establish
nonlinear uniqueness, mesh convergence, or the stability of a physical flow.

The CUDA path requires double-precision kernels for the selected operations.
GMRES additionally needs sparse CSR matrix-vector products and least-squares
solves. Host scalar checks and small dense least-squares problems can dominate
on small meshes. A faster device solve is an empirical question for a given
problem size and GPU.

## Run the comparison

Install the package in the active environment. The optional CPU direct
backend is available with `python -m pip install -e '.[flow]'`.
From the repository root, run the checks and time a CPU reference.

~~~sh
python -m pytest -q tests/test_flow_linear.py
python benchmarks/flow_acceleration.py --ny 8 --cpu-backend scipy
~~~

On a CUDA machine, run matched-backend comparisons or compare a GPU iterative
solve with a CPU sparse direct reference. The last comparison changes both
the algorithm and the hardware.

~~~sh
python benchmarks/flow_acceleration.py --ny 8 --backend torch --device cuda
python benchmarks/flow_acceleration.py --ny 8 --backend gmres --device cuda
python benchmarks/flow_acceleration.py --ny 8 --backend gmres --cpu-backend scipy --device cuda
~~~

The benchmark solves an open channel of unit height and length $L$ using
$2n_y$ by $n_y$ Q2/Q1 elements. It prescribes the inlet profile and stationary
walls, leaving the outlet natural. For peak speed $U$ and kinematic viscosity
$\nu$, the exact fields and pressure-drop derivatives are

$$
u_x=4Uy(1-y), \quad u_y=0, \quad p=8\nu U(L-x),
\qquad \nabla_{(U,\nu,L)} \Delta p=8(\nu L, UL, \nu U).
$$

At $(U,\nu,L)=(1,0.1,2)$ the drop is 1.6 and its gradient is
$(1.6,16,0.8)$. The three derivatives exercise boundary values, viscosity
and geometry. The exact solution is representable in these finite-element
spaces. Increasing the mesh size tests computational scaling and derivative
consistency. For discretization error, use a separate refinement study.

Every trial checks velocity, pressure and the three derivatives against
the analytic solution with maximum absolute tolerance $10^{-7}$. A CUDA
run also checks the complete fields and gradient against CPU. If CUDA is
requested and unavailable, the command exits with an error. A CPU-only run
omits speedup. Failed accuracy checks prevent a timing report.

The JSON output includes the versions, thread count, raw samples, medians
and peak bytes allocated by PyTorch on the accelerator. The default uses
one warm-up and three measured repetitions. Adjust `--warmup` and
`--repeat` for longer measurements. Forward wall time includes mesh and
boundary construction, Newton iterations and pressure-drop evaluation.
Backward wall time covers one reverse pass. Timings synchronize CUDA at
the boundaries and exclude result copying and accuracy checks. Reported
speedups divide each CPU median by the corresponding CUDA median.

## CPU reference measurements

This sample used one CPU thread on a Xeon Platinum 8573C, PyTorch 2.16.0+cpu
and SciPy 1.17.0, with one warm-up and three measured runs per case.
Times are independent medians in milliseconds. DOFs include prescribed
components. The last column is the largest absolute pressure-drop gradient
error over all three runs. The host had no CUDA device, so GPU performance
and GPU parity remain unmeasured here.

| Elements | DOFs | Backend | Forward | Backward | Total | Max gradient error |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 8 × 4 | 351 | torch | 14.8 | 3.4 | 17.7 | 3.91e-14 |
| 8 × 4 | 351 | scipy | 18.6 | 4.0 | 23.3 | 1.95e-14 |
| 8 × 4 | 351 | gmres | 37.5 | 10.5 | 48.0 | 9.56e-13 |
| 16 × 8 | 1,275 | torch | 98.3 | 29.6 | 127.9 | 5.75e-12 |
| 16 × 8 | 1,275 | scipy | 39.1 | 8.6 | 47.7 | 5.75e-12 |
| 16 × 8 | 1,275 | gmres | 130.9 | 53.2 | 184.1 | 2.42e-10 |
