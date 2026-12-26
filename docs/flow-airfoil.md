# Differentiable loads on a symmetric NACA section

Use this example to test how a small thickness or incidence change affects the
**steady**, two-dimensional incompressible solution. The full mesh allows
nonzero lift. No symmetry constraint is imposed in the wake.

```python
import math
import torch
from tensorfem.flow.airfoil import solve_airfoil

design = torch.tensor([0.12, math.radians(3)], dtype=torch.float64, requires_grad=True)
result = solve_airfoil(400, design[0], design[1], resolution=1, backend="torch")
(drag_gradient,) = torch.autograd.grad(result.cd, design)
print(result.cd.item(), result.cl.item(), drag_gradient)
print(result.flow.residual, result.flux_error.item())
```

The first derivative is per unit thickness fraction and the second is per
radian. Multiply by 0.01 for the linearized response to a one-percentage-point
increase in thickness and by π/180 for a one-degree increase in incidence.
Reynolds number can also be a differentiable scalar. All solves use float64.

## Geometry and force convention

The chord, density and free-stream speed equal one. For chord coordinate
$x$ from zero to one, the two surfaces before rotation are

$$
y=\pm 5t (0.2969\sqrt{x}-0.126x-0.3516x^2+0.2843x^3-0.1036x^4).
$$

Here $t$ is the nominal thickness fraction. The final coefficient closes
the trailing edge. Both surfaces share their leading and trailing nodes.
Positive incidence rotates the section clockwise about the quarter chord,
in a fixed stream along $+x$. The mesh rotation fades to zero away from the
body. For `resolution=m`, the two graded blocks contain $120m^2$ biquadratic
elements in total. Their nodes match across the upstream and wake seams.
`naca00xx_mesh` exposes the mesh and boundary tags separately. The indices in
`mesh.wall` start at the nose and run clockwise without duplicating endpoints.

The code checks the minimum Bernstein coefficient of each element's
bicubic Jacobian determinant. A positive minimum is a sufficient local
orientation check throughout the cell in exact arithmetic. Failure to certify
this bound raises an exception. Refine or reduce the incidence if this occurs.
A positive bound alone says little about boundary-layer resolution.

With `extent=L`, the box extends from $-L$ to $1+2L$ in $x$ and from
$-L$ to $L$ in $y$. The inlet has velocity $(1,0)$. The top and bottom
have zero normal velocity and free tangential slip. The section is stationary
with no slip. The outlet condition $(\nu\nabla u-pI)n=0$ fixes the
pressure reference through the weak form. Leave all pressure nodes free.

The body force is the negative sum of the two momentum residual components
on the section, each constrained node counted once. Thus
$(C_D,C_L)=-2\sum_{i\in\mathrm{wall}}R_i$ in the fixed stream axes.
The factor two divides by the unit-chord dynamic-pressure force per span.
Positive lift points along $+y$. The signed flux error is the integrated
outlet flow minus the inlet flow $2L$. This checks global balance only.

## Checks to run

Run from a checkout with the package and SciPy installed. CPU `auto` chooses
a dense Torch solve for small systems and a sparse SciPy solve for larger
ones when SciPy is present. To use dense CUDA on a small mesh, add
`--device cuda --backend torch --levels 1`. Dense memory grows quadratically
with the number of free unknowns. Check convergence before using GMRES on
graded meshes. The linear solver can reject a step on the residual test.

```sh
python benchmarks/flow_airfoil.py --re 400 --degrees 3 --levels 1 2 3 4 --check
python benchmarks/flow_airfoil.py --re 1000 --degrees 0 --extent 4 --levels 2 3 4
python benchmarks/flow_airfoil.py --re 1000 --degrees 0 --extent 8 --levels 2 3 4
```

- `--check` re-solves the coarsest case with central perturbations of
  $10^{-5}$ in thickness and angle. The four load derivatives must agree
  with the adjoints. It also reverses the angle to check even drag and odd
  lift. These checks test the discrete equations and sign conventions.
- Compare the reported successive changes in both loads and derivatives
  under refinement. Repeat at a larger extent to assess confinement and
  the outlet location. Increasing extent at fixed resolution also changes
  the outer-cell spacing, so repeat the refinement at each extent.
- As an external scale check, [Kurtulus (2015), Fig. 7 and accompanying
  text](https://doi.org/10.1260/1756-8293.7.3.301) gives approximately
  $C_D=0.12$ for NACA 0012 at zero incidence and $Re=1000$. The rounded
  value, finite box and trailing-edge convention limit the precision of
  this comparison. The automated test uses a broad tolerance.
- The JSON includes the actual linear backend per level. Timings cover
  mesh construction and all forward continuation stages, then two reverse
  passes. CUDA measurements synchronize around each timing interval. Use
  repeated runs and equivalent solver settings for performance comparisons.

By default Newton starts at $4/Re$ viscosity, proceeds to $2/Re$, then
solves at $1/Re$. Set `continuation=()` to solve directly. The previous
velocities initialize each stage. The implicit gradient uses the converged
terminal equations and presumes a smooth solution branch at fixed mesh
topology. Convergence of Newton at higher Reynolds numbers does not establish
dynamic stability or agreement with a time-averaged separated flow.

## Externally supplied symmetric sections

The experimental `tensorfem.flow.airfoil` module also accepts a callable on
unit chord abscissae, through `symmetric_airfoil_mesh` and
`solve_symmetric_airfoil`. The input to the callable is a 1-D float64 tensor
on the requested device. Return a matching tensor of positive half-heights
with both endpoints zero (absolute tolerance 1e-12). Both endpoint heights and
their tangents are pinned to zero. The grid checks quadratic Bernstein
ordinates for positive interior separation and containment within the rigid
rotation tube (half-height 0.16). This is conservative and can reject
legitimate, poorly sampled shapes. The Jacobian check still applies.

```python
import torch
from tensorfem.flow.airfoil import solve_symmetric_airfoil

p = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
def section(x):
    return 0.14 * x.sqrt() * (1 - x) * torch.exp(p * (2 * x - 1))

flow = solve_symmetric_airfoil(40, section, resolution=2, backend="scipy", continuation=())
print(flow.cd.item(), torch.autograd.grad(flow.cd, p)[0].item())
```

The existing NACA mesh and load calls use the same implementation with a
built-in callback. See the [sampled section benchmark](../benchmarks/ngo05/README.md)
for CSV inputs, optional tangent columns and mesh sensitivity.
