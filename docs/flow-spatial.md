# Fitted meshes and three-dimensional flow verification

The Q2/Q1 solver uses a 27-node hexahedron for the coordinates and velocity
and the eight shared corners for pressure. The verification cases below test
different terms of the incompressible equations at unit density. All lengths,
times, velocities and kinematic viscosities use consistent nondimensional units.

## Reproduce the checks

From the repository root with the package installed, run

```sh
python benchmarks/flow_spatial.py
python benchmarks/flow_spatial.py --full
python -m pytest -q tests/test_flow_spatial.py
```

The benchmark writes one JSON record per resolution. Each includes the mesh
or time-step count, backend, residual and errors. The default runs the first
two levels. The tables below give rounded results from the full CPU run with
float64, one thread, PyTorch dense solves and SciPy sparse solves selected by
`auto`. The full run benefits from installing SciPy. On a CUDA host, use
`--device cuda` for the small cases. The test suite conditionally checks the
pipe pressure, velocity and gradient against CPU results on that host.
No CUDA timing follows from these CPU measurements.

## Geometry and boundary data

```python
import torch
from tensorfem.flow.spatial import box_mesh, pipe_mesh
from tensorfem.flow.solver import solve

box = box_mesh((2, 4, 3), lengths=(1.0, 2.0, 1.5))
left = box.lower[:, 0]
top = box.upper[:, 1]

radius = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
mesh = pipe_mesh(2, 2, radius=radius, length=2.0)
x = mesh.coordinates
inflow = torch.zeros_like(x)
inflow[:, 2] = 1 - (x[:, :2] / radius).square().sum(dim=1)
bc = torch.where(mesh.inlet[:, None], inflow, torch.nan)
bc = torch.where(mesh.wall[:, None], 0.0, bc)
result = solve(x, mesh.cells, bc, 0.2, nquad=4, tol=1e-12)
p, ids = result.pressure, result.pressure_nodes
drop = p[mesh.inlet[ids]].mean() - p[mesh.outlet[ids]].mean()
(d_drop_d_radius,) = torch.autograd.grad(drop, radius)
```

`box_mesh` starts at the origin. Specify cell counts along two or three axes.
The default length is one per axis. Node IDs vary fastest in x, with two
intervals per cell. `lower` and `upper` select faces by coordinate axis, and
`boundary` selects their union. `pipe_mesh(n, axial)` extrudes a square core
and four surrounding sectors in the positive z direction. Sectors share all
seam nodes. A quadratic arc interpolates three circular wall points on each
exterior edge. The surface between the nodes approximates the exact cylinder.

Both mesh generators accept `device=` and infer the device from tensor-valued
dimensions when present. Coordinates carry gradients with respect to length
parameters. Cell counts and boundary masks are fixed during differentiation.
The wall mask includes inlet and outlet rims. Free velocity components
use NaN in the boundary data.

## Pressure drop and its radius derivative

For steady developed flow at unit peak speed, radius $R=0.9$, length $L=2$
and viscosity $\nu=0.2$, the exact pipe solution is

$$
u_z=1-(x^2+y^2)/R^2,\qquad u_x=u_y=0,\qquad
p=4\nu(L-z)/R^2 .
$$

The radial Laplacian of the profile is $-4/R^2$. The inlet velocity and
no-slip wall are prescribed, leaving the exit open with natural traction.
No pressure is pinned. The zero axial derivative at the exit gives zero
exact exit pressure. The diagnostic subtracts the arithmetic means of the
two end pressures at the Q1 vertices. Both exact end pressures are uniform.
At fixed peak speed, $\Delta p=4\nu L/R^2$ and
$\partial_R\Delta p=-8\nu L/R^3$. The mesh uses $5 n^3$ cells and four
Gauss points per axis.

| Cells | Max nodal velocity error | Relative drop error | Relative derivative error |
| ---: | ---: | ---: | ---: |
| 5 | 6.97e-3 | 1.97e-2 | 1.78e-2 |
| 40 | 1.47e-3 | 1.14e-3 | 1.04e-3 |
| 135 | 4.31e-4 | 2.30e-4 | 2.06e-4 |
| 320 | 1.64e-4 | 7.35e-5 | 6.54e-5 |

The tests also compare the implicit derivative on the five-cell mesh with
a centered radius difference of step $10^{-5}$. That check measures the
derivative of the discrete solution. The analytic comparison above measures
how it approaches the physical derivative with refinement.

## Coupled convection and pressure

On the unit cube prescribe the following field on all faces and set
$p(0,0,0)=0$.

$$
u=0.2\begin{pmatrix}
\sin(\pi z)+\cos(\pi y)\\
\sin(\pi x)+\cos(\pi z)\\
\sin(\pi y)+\cos(\pi x)
\end{pmatrix},\qquad
p=(0.12-|u|^2)/2,\qquad f=0.2\pi^2u .
$$

This velocity has zero divergence and satisfies $\nabla\times u=\pi u$.
Convection equals $\nabla(|u|^2/2)$ and cancels the pressure gradient.
The forcing balances diffusion for $\nu=0.2$. The solver interpolates the
specified force from nodal samples using Q2. The residual uses three Gauss
points per axis, while the error integrates the squared differences from
the analytic fields at four points per axis. The velocity norm includes all
three components. Pressure uses the same gauge for both fields.

| Cells | Velocity $L^2$ error | Pressure $L^2$ error |
| ---: | ---: | ---: |
| 8 | 7.52e-3 | 5.84e-3 |
| 27 | 2.26e-3 | 2.25e-3 |
| 64 | 9.57e-4 | 1.20e-3 |
| 216 | 2.85e-4 | 5.19e-4 |

## Backward Euler and prescribed mesh motion

On eight cube cells use $\nu=0.1$, $p=0$ and
$u=e^{-t}A(x-(1/2,1/2,1/2)^T)$ with

$$
A=\begin{pmatrix}
0 & 0.2 & 0.1\\
-0.1 & 0 & 0.1\\
0.3 & -0.2 & 0
\end{pmatrix},\qquad f=-u+e^{-t}Au .
$$

The spatial field is exactly representable. Start with the exact velocity,
prescribe exact boundary values at each new time, and advance the computed
interior velocity to $t=0.5$. The maximum absolute nodal errors at the final
time show approximately first-order temporal convergence.

| Steps | Velocity | Pressure |
| ---: | ---: | ---: |
| 2 | 1.24e-3 | 1.02e-2 |
| 4 | 6.59e-4 | 4.85e-3 |
| 8 | 3.40e-4 | 2.37e-3 |
| 16 | 1.73e-4 | 1.17e-3 |

A separate ALE test moves the interior of the unit cube from $X$ to
$x=X+64\delta\,d\prod_j X_j(1-X_j)$ with
$d=(0.3,-0.45,0.7)^T$, $\delta=0.08$. It supplies $(x-X)/\Delta t$
as mesh velocity. Both a constant flow and a spatially affine velocity linear
in time must survive a step of 0.1 to within $10^{-10}$. For the affine
case, the derivative of the center node's axial velocity with respect to
$\delta$ must equal $(Ad)_z=0.18$. This exercises the cancellation between
mesh transport and the history term. These smooth checks leave high-Reynolds
stability and turbulence modeling outside their scope.

