# A compliant channel with two-way fluid–structure interaction

The upper wall of a two-dimensional channel carries a clamped elastic panel over
the middle half of its length. Each accepted time step solves the unsteady
incompressible Navier–Stokes equations on the deformed mesh and the dynamics of
a finite-element beam. Wall velocity changes the fluid solution. The resulting
fluid reactions drive the beam during that same step.

## Run and differentiate

Install TensorFEM with PyTorch and run the following in Python.

~~~python
import torch
from tensorfem.flow.fsi import Panel, advance_panel

ei = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
panel = Panel(nx=8, ny=2, rigidity=ei, device="cpu")
state = panel.rest()
for speed in (0.05, 0.10):
    step = advance_panel(panel, state, dt=0.1, mean_speed=speed, tolerance=1e-11)
    state = step.state
midpoint = state.displacement[panel.nx // 2]
(d_midpoint_d_ei,) = torch.autograd.grad(midpoint, ei)
print(midpoint.item(), d_midpoint_d_ei.item(), step.force_residual)
~~~

Use a fresh panel for an independent derivative evaluation. A state stores
displacement, velocity and acceleration of the beam plus velocity on the fluid
mesh. The beam entries alternate vertical displacement and slope at each node.
The end pairs stay zero. Advance using the complete returned state. On failure,
the original state remains available for a retry with different iteration
controls or a smaller time step. Use torch.no_grad() for forward-only evaluation
when inputs carry gradients.

The fluid backend is selectable through the backend argument of advance_panel.
For a small CUDA run use device="cuda" and backend="torch". The tests include
conditional CPU/CUDA parity for displacement and its derivative.

## Discrete model and signs

The default channel has length 4, height 1, unit fluid density and kinematic
viscosity 0.025. The panel has bending rigidity 0.2 and mass per length 3
per unit span. Its upper side sees zero ambient pressure. The inlet prescribes
$u_x = 6 U \eta(1-\eta)$, $u_y=0$, with $\eta=y/H$ and $U$ the specified new
mean speed. Rigid walls are stationary. The downstream natural boundary
$(\nu \nabla u - p I)n=0$ sets the pressure reference. Reactions follow the
same velocity-gradient weak form as the fluid solve.

1. The beam uses the consistent mass and bending matrices from
   tensorfem.modal.uniform_beam_matrices. The fluid uses an nx by ny Q2/Q1 grid
   with nx a positive multiple of four. The beam has nx/2 cubic Hermite
   elements. The matrix $T$ evaluates the beam at the flexible Q2 wall nodes.
   A midpoint row has weights $(1/2,h/8,1/2,-h/8)$ for element length $h$.
2. Each displacement trial $q$ moves the interface by $Tq$. Interior grid
   columns stretch linearly from the fixed bottom. Positive quadratic
   Bernstein coefficients of the fluid depth certify positive cell heights
   between nodes. An uncertified trial aborts the step.
3. The fluid uses backward Euler on this moving grid with relative advection
   $u-w$. The mesh velocity is $w=(x^{n+1}-x^n)/\Delta t$. No slip prescribes
   $u=w$ on the panel. Thus the imposed vertical velocity is
   $T(q^{n+1}-q^n)/\Delta t$, equal to the transferred average of the two
   endpoint beam velocities under average-acceleration Newmark.
4. Let $r$ be the vertical nodal weak momentum residual on the interface.
   This is the force on the fluid. The beam load $f=-T^\top r$ includes
   support entries, with no second multiplication by boundary weights.
   For any virtual displacement $\delta q$, the paired work satisfies
   $f^\top\delta q+r^\top T\delta q=0$.
5. With $q_* = q^n + \Delta t v^n + \Delta t^2 a^n/4$, the beam acceleration
   is $a=4(q-q_*)/\Delta t^2$. The free-DOF imbalance is
   $F=f-Ma-Kq$. The displacement correction solves
   $(K+4M/\Delta t^2)\delta q=F$ on the free DOFs. Aitken relaxation starts
   at 0.5 by default and subsequent factors are bounded to [0.05, 1].
   Each iteration reuses the same accepted history.

Both residuals must meet tolerance. With $S$ diagonal and alternating entries
$1,h$, the motion residual is $\|S\delta q\|_\infty/H$. The force residual is
$\|S^{-1}F\|_\infty/\max(1,\|S^{-1}f\|_\infty)$ on the free DOFs. The unit
floor gives an absolute tolerance for small loads in the chosen units.
A failed fluid solve or exhausted coupling iterations raises an error.

For differentiable inputs, the code forms the dense interface Jacobian at the
accepted root using one fluid adjoint per free beam DOF. The first derivative
follows $dq=-F_q^{-1} F_p\,dp$, including all history dependencies. This also
works at rest where the initial predictor already solves the equations.
The method assumes a nonsingular coupled Jacobian and supports first derivatives
on a fixed mesh topology. Cost grows with panel resolution and retained history.

## Reproduce the checks

~~~bash
OMP_NUM_THREADS=1 python benchmarks/flow_fsi.py --refine --csv panel.csv
python -m pytest -q tests/test_flow_fsi.py
~~~

The benchmark starts from rest and applies $U(t)=0.1\sin^2(\pi t)$ on
$0\leq t\leq1$. It emits JSON summaries and optionally a CSV with every step.
Without --refine it runs the 8 by 2 grid with 20 steps. The refined cases
compare complete midpoint displacement histories by RMS difference at common
output times. A float64 CPU run gave the following values.

| Comparison | Adjacent refinements | RMS differences |
|---|---|---|
| Time on an 8 by 2 grid | 10, 20, 40, 80 steps | 1.969e-4, 9.518e-5, 4.744e-5 |
| Space at 40 steps | 4 by 1, 8 by 2, 12 by 3, 16 by 4 | 1.858e-3, 2.670e-4, 7.754e-5 |

All seven cases converged within 12 interface iterations per step. The maximum
absolute inlet minus outlet flux minus rate of volume change was below 3e-16.
The interface work defect was below 9e-17. The beam energy defect
$E^{n+1}-E^n-(f^n+f^{n+1})^\top(q^{n+1}-q^n)/2$ was below 2e-12, with
$E=(v^\top Mv+q^\top Kq)/2$ and old load recovered from beam equilibrium.
These diagnostics check volume balance, work transfer and structural time
integration separately. The fluid discretization can dissipate energy.

The tests recover the analytic rigid-channel pressure profile and verify a
change in outlet velocity, pressure and wall load when the panel moves.
They compare displacement and pressure derivatives against centered differences
for inlet speed, rigidity, viscosity, line mass and time step, including an
independent speed check at zero flow.

### Independent hydrostatic equilibrium

The test test_deformed_hydrostatic_equilibrium_converges prescribes zero inlet
velocity and a uniform horizontal fluid body acceleration $b=-0.1$. The exact
fluid solution $u=0$, $p=b(x-4)$ has zero pressure at the outlet. On the curved
wall the vertical pressure force per unit span is $p n_y\,ds=p\,dx$. For local
coordinate $\xi=x-1$ on a clamped panel of length $\ell=2$, the exact solution
of $EI\,y^{(4)}=b(\xi-3)$ is

$$
y(\xi)=\xi^2(\ell-\xi)^2(A+B\xi),\qquad
B=\frac{b}{120 EI},\qquad A=\frac{-3b}{24 EI}+2\ell B.
$$

The test initializes displacement and slope with this quintic, sets velocities
and acceleration to zero, and advances five coupled steps of size 0.1.
The exact midpoint displacement stays at $1/24$. Since the discrete wall uses
a Q2 trace of a cubic Hermite approximation, drift is expected on coarse grids.
The table reports maximum absolute errors over the respective nodes at $t=0.5$.

| Fluid grid | Displacement | Slope | Velocity component | Pressure |
|---|---|---|---|---|
| 4 by 1 | 1.529e-5 | 1.633e-3 | 5.599e-4 | 5.111e-4 |
| 8 by 2 | 7.976e-6 | 1.067e-4 | 4.848e-5 | 2.078e-5 |
| 16 by 4 | 5.210e-7 | 4.495e-6 | 3.299e-6 | 4.156e-6 |

## Scope

This example targets small transverse deflections in laminar flow. It has no
axial beam motion, large-strain solid, contact or remeshing. Light panels may
exhibit added-mass instability. The refinement study changes fluid and beam
resolution together and demonstrates numerical consistency. Independent
dynamic or experimental validation remains necessary for predictive use.
