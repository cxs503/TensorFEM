# Fitted cylinder channel

The stationary case checks the force, pressure drop and shape derivative.
The time-dependent case tests whether the same spatial discretization resolves
the frequency **and** amplitude of vortex shedding. The distinction matters on
the coarsest grid, which captures the frequency much better than the lift.

## Physical setup

The [DFG 2D-1 stationary](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html)
and [DFG 2D-2 periodic](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html)
cases use the full $2.2 \times 0.41$ m channel. The cylinder has radius
$R_0=0.05$ m and centre $(0.2,0.2)$ m. The slight difference between the
top and bottom gaps is physical. Both walls and the cylinder impose no slip.
For unit density and kinematic viscosity $\nu=0.001$ m²/s, the inlet profile
$u_x=6U y(0.41-y)/0.41^2$, $u_y=0$ has mean $U$. The two values
$U=0.2$ and $1.0$ m/s give $Re=20$ and $100$ based on $D=2R_0$.
The natural outlet $(\nu\nabla u-pI)n=0$ fixes the pressure level.

`cylinder_channel(n)` joins a graded annular mesh to a rectangular mesh with
downstream stretching. The even integer `n` counts elements per quadrant.
There are $14n^2$ biquadratic elements, continuous Q1 pressures and no
symmetry constraint. The mesh builder checks positive Bernstein bounds on
the element Jacobian determinants. Boundary nodes lie on the circle, with a
quadratic geometric approximation between nodes.

`mesh.loads(state)` returns $C_D,C_L,\Delta p$. Each force per unit depth
equals the negative sum of the corresponding constrained momentum residuals
on the cylinder. Positive drag points downstream and positive lift upward.
The force scale is $\frac12 U^2 D$. Pressure drop is the upstream minus
downstream pressure at the endpoints of the horizontal diameter. The flux
diagnostic integrates the outlet Q2 velocity and subtracts $0.41U$.

## Stationary refinement and differentiation

Run in a checkout with TensorFEM and SciPy installed. These commands print JSON.
Use unique paths for optional output files.

```sh
python benchmarks/flow_cylinder.py --n 2 4 8 16 --snapshot steady.vtu
python benchmarks/flow_cylinder.py --n 4 8 --log-radius .02 --fd-step 1e-5
```

An example CPU run with float64 and `backend="auto"` gave the following
results. The reference row comes from TU Dortmund's stationary case.

| n | Cells | $C_D$ | $C_L$ | $\Delta p$ (Pa) | $\partial C_D/\partial t$ |
|---:|---:|---:|---:|---:|---:|
| 2 | 56 | 5.502729 | 0.023253 | 0.126633 | 6.298435 |
| 4 | 224 | 5.609660 | 0.010449 | 0.121544 | 6.502900 |
| 8 | 896 | 5.580436 | 0.010640 | 0.118381 | 6.452599 |
| 16 | 3,584 | 5.579550 | 0.010624 | 0.117740 | 6.450287 |
| DFG 2D-1 | | 5.579535 | 0.010619 | 0.117520 | — |

Here $t=\log(R/R_0)$ is a **shape variable**. The inlet, viscosity, channel
and force reference diameter stay fixed as $R=R_0 e^t$ changes. The physical
Reynolds number based on the actual diameter then changes. The optional
two-component `offset` translates the cylinder in metres. Both probes follow
the body. The fixed mesh topology and boundary masks make small perturbations
differentiable.

```python
import torch
from tensorfem.flow import solve_cylinder

t = torch.tensor(.02, dtype=torch.float64, requires_grad=True)
mesh, state = solve_cylinder(8, log_radius=t, backend="scipy")
cd, cl, dp = mesh.loads(state)
(dcd_dt,) = torch.autograd.grad(cd, t)
print(cd.item(), dcd_dt.item())
```

At $t=0.02$, `n=8` gave 6.7213486363 by the implicit adjoint and
6.7213486320 by re-solving at $t\pm10^{-5}$. Agreement checks the derivative
of the discrete problem. The nominal refinement sequence separately checks
sensitivity to grid spacing. The DFG benchmark supplies no shape-derivative
target.

## Periodic case

```sh
python benchmarks/flow_cylinder.py --n 4 --dt .01 --history coarse.csv
python benchmarks/flow_cylinder.py --n 6 --dt .01 --history medium.csv
python benchmarks/flow_cylinder.py --n 8 --dt .01 --end 10 --after 6 --history short.csv --snapshot wake.vtu
```

The solver starts from rest, takes one backward Euler step, then advances
with fully implicit BDF2 at a constant time step. In `cylinder_step`, passing
`previous` and `older` is equivalent to a backward Euler residual with history
$(4u^k-u^{k-1})/3$ and effective step $2\Delta t/3$. The Python function
preserves both histories for autograd. The long command-line runs disable
gradient recording to limit memory. The tests differentiate through three
steps, including both histories, and compare with perturbed inflow solves.

For each complete cycle between sampled lift minima the benchmark measures
the period $T$, $St=D/(UT)$ and the extrema of each load. Amplitude means
maximum minus minimum. Midrange is their arithmetic mean. The table uses
the last complete cycle for load extrema and the total duration of all
complete cycles for `St_multicycle`. TU Dortmund's comparison row uses
Q2/discontinuous P1, Crank–Nicolson, level 6 and $\Delta t=0.005$ s.
The computed rows use Q2/Q1 and $\Delta t=0.01$ s.

| n | Window (s) | Cycles | $C_D$ min / max | $C_L$ min / max | $St$ |
|---:|---:|---:|---:|---:|---:|
| 4 | 6–10 | 11 | 3.1240 / 3.1336 | −0.4254 / 0.3922 | 0.29650 |
| 6 | 6–10 | 11 | 3.1411 / 3.1852 | −0.8904 / 0.8556 | 0.28947 |
| 8 | 6–10 | 11 | 3.1600 / 3.2213 | −0.9977 / 0.9650 | 0.29491 |
| 4 | 25–30 | 14 | 3.1240 / 3.1336 | −0.4264 / 0.3929 | 0.29598 |
| 6 | 25–30 | 14 | 3.1409 / 3.1852 | −0.8906 / 0.8567 | 0.28926 |
| DFG 2D-2 | 25–30 | 1 | 3.1569 / 3.2200 | −1.0206 / 0.9859 | 0.30188 |

The 6–10 s rows use the same early window on all three meshes. To reproduce
these rows, set `--end 10 --after 6` on each run. The shorter run at `n=8`
ends before the reference window.
Use the full 25–30 s measurement window, refine space and time separately,
and inspect the reported variation in period and amplitude before drawing a
convergence conclusion. Minima are sampled without interpolation. The
`reference_window` field only checks the time interval. Even a small
nonlinear residual and global flux imbalance can coincide with a substantial
error in the lift amplitude.

## Inspecting the fields

Open the optional `.vtu` in ParaView. Each
[biquadratic quadrilateral](https://vtk.org/doc/nightly/html/classvtkBiQuadraticQuad.html)
retains its nine nodes. `velocity` is the computed point vector, with a
zero third component. `pressure` is the Q1 field evaluated at all Q2 nodes.
`vorticity_z_center` is the physical derivative
$\partial_x u_y-\partial_y u_x$ at each mapped cell centre, stored as cell
data. The snapshot uses the last requested mesh or last time step. The CSV
retains every transient step, including startup.
