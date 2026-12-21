# Body-fitted incompressible flow in TensorFEM

`tensorfem.flow` solves unit-density Newtonian flow on conforming curved
quadrilaterals and hexahedra. It is an experimental subpackage. It also
couples a two-dimensional channel to a flexible beam in the same installation.
All examples use double precision.

## A first shape derivative

From a checkout, install with `python -m pip install -e ".[flow]"`. The
optional SciPy dependency supplies sparse CPU factorization. Small solves
and the device-native iterative solver use PyTorch alone.

```python
import torch
from tensorfem.flow import solve_cylinder

t = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
mesh, flow = solve_cylinder(n=2, log_radius=t, backend="torch")
cd, cl, pressure_drop = mesh.loads(flow)
(slope,) = torch.autograd.grad(cd, t)
print(cd.item(), slope.item(), flow.residual)
```

Here the radius is $0.05\exp(t)$ m. The coefficient uses a constant reference
diameter. The slope is with respect to $t$ at the supplied geometry, including
the motion of interior nodes. Use the coarse example to check the installation.
Consult the [grid study](flow-cylinder.md) before using any resulting loads.

## Define a problem

`solve(coordinates, cells, velocity_bc, viscosity, **options)` requires one
connected, conforming Taylor–Hood mesh. The caller supplies boundary tags and a
well-posed problem. Use a consistent unit system. With metres and seconds the
pressure variable is pressure divided by density, in m²/s².

| Input | Convention |
|---|---|
| coordinates | Float64 array of shape (N, d) with d equal to 2 or 3. All vector fields have the same dtype, shape and device. |
| cells | Long tensor with one row of 9 or 27 global node IDs per element. The reference grid uses −1, 0, 1 in each direction. Vary local x fastest, then y, then z. The vertices support Q1 pressure. |
| velocity_bc | A finite value prescribes that component. NaN makes it free. Unconstrained boundary components have homogeneous natural traction in the weak form below. |
| viscosity, body_force | Positive scalar kinematic viscosity and optional nodal acceleration. |
| previous, dt, mesh_velocity | Supply both previous nodal velocity and positive time increment for backward Euler. Use the same material mesh labels across steps. The optional nodal mesh speed defaults to zero. |
| pressure_node, pressure_value | For a closed problem prescribe one reference value at a global vertex ID. A free normal outlet already sets pressure. |
| initial | Optional warm-start velocity. It does not enter the physical residual. |
| nquad, chunk_size | Gauss points per axis from 3 through 8, and elements per assembly batch. Defaults are 3 and 512. |
| tol, max_iter | Absolute free residual tolerance and maximum Newton updates. Defaults are 1e−10 and 25. Scale the problem appropriately. |

The returned `FlowResult` gives nodal `velocity`, corner `pressure`, sorted
global `pressure_nodes`, `reaction`, the flattened `state`, Newton update
count `iterations`, maximum absolute free `residual`, and the selected `backend`.
The state stores all x velocities, then y, optional z, then pressure. The
momentum residual on a constrained wall is the force on the fluid. Sum its
negative on body DOFs to get the force on the body. In 2D this is per unit
span. Keep wall endpoints and support forces consistent when selecting nodes.

## Discrete equations and derivatives

Let $u,p$ denote current velocity and pressure, $w$ grid velocity and $f$
body acceleration. The two weak residuals tested with $v,q$ are

$$
R_m=(v,(u-u_{old})/\Delta t + [(u-w)\cdot\nabla]u - f)
 + \nu(\nabla v,\nabla u) - (\nabla\cdot v,p),\qquad
R_c=(q,\nabla\cdot u).
$$

The steady problem omits the time difference. The natural boundary condition
is $(\nu\nabla u-pI)n=0$. Reaction forces follow this full-gradient convention.
The transient ALE form differences values at fixed reference nodes. The generic
solver does not generate or remesh a moving grid. The panel supplies its own
extension and checks channel height. The element kernel checks the Jacobian at
quadrature points. For arbitrary curved meshes the caller must establish
validity between those points and check for overlaps.

Newton uses the consistent tangent and a residual-decreasing line search.
If $s$ denotes free unknowns and $R_f$ their equations, the first derivative
of a scalar objective $J$ follows from

$$
R_{f,s}^T\lambda=J_s^T,\qquad
dJ/d\theta=J_\theta-\lambda^T R_{f,\theta}.
$$

The objective may include constrained reactions. The adjoint retains their
direct derivatives, prescribed velocities, the pressure reference and the
full geometry dependence of the element integrals. It assumes fixed
connectivity, fixed boundary masks and a locally unique root. Higher
derivatives and differentiation through remeshing or changes of solution
branch are unsupported. Time histories retain their graph unless detached.
Use `torch.no_grad()` for long forward trajectories. A very small nonlinear
residual does not bound spatial error, time error or gradient bias.

The solver rejects inconsistent element shapes, invalid sampled determinants,
an inappropriate pressure gauge, insufficient velocity unknowns, failed
linear solves and nonlinear nonconvergence. These checks do not certify
inf-sup stability or uniqueness on arbitrary user meshes.

## Verification and execution

| Question | Reproducible study |
|---|---|
| Do integrated loads converge, and does the wake shed? | [DFG channel, steady and BDF2, including VTU field export](flow-cylinder.md) |
| Can parameters change both geometry and incidence? | [Full-domain NACA 00xx sections and lift/drag sensitivities](flow-airfoil.md) |
| Does the three-dimensional discretization resolve pressure and advection? | [Circular pipe, manufactured flow and moving mesh](flow-spatial.md) |
| Does structural motion feed back on the flow? | [Two-way panel dynamics, mass, work, energy and static equilibrium](flow-fsi.md) |
| What does differentiation cost? | [Dense, sparse and CUDA timing protocol](flow-acceleration.md) |

```sh
python -m pip install -e ".[dev]"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_flow_*.py
python benchmarks/flow_cuda_gate.py --require-speedup > cuda-results.json
```

The last command needs an NVIDIA GPU and a CUDA-enabled PyTorch build.
It requires all six device parity checks, runs matched dense and sparse
comparisons, and records synchronized forward and backward timings and
peak allocated device memory. The optional speed test requires a median
end-to-end gain over sparse CPU LU on the specified channel. If only the
performance test fails, the JSON remains available for analysis. No speedup
is inferred from CPU runs or the mere presence of device code.

These verification examples do not qualify turbulent flows, large-deformation
solid dynamics, general three-dimensional fluid–structure interaction or
the separate ice prototype. The package uses no external solver service and
makes no change to the top-level stable API or the published benchmark counts.
