"""Two-way ALE flow and a clamped Euler--Bernoulli panel of unit span.

The fluid has unit density. The panel has transverse displacement and rotation
degrees of freedom. Its top side sees zero ambient pressure. See docs/flow-fsi.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..modal import uniform_beam_matrices
from .solver import FlowResult, solve


@dataclass(frozen=True)
class PanelState:
    """Complete history at an accepted time, with beam DOFs [y0,theta0,y1,...]."""

    displacement: Tensor
    velocity: Tensor
    acceleration: Tensor
    fluid_velocity: Tensor


@dataclass(frozen=True)
class PanelStep:
    """One converged time step. Vertical force and moment include support DOFs."""

    state: PanelState
    flow: FlowResult
    load: Tensor
    mesh_velocity: Tensor
    iterations: int
    motion_residual: float
    force_residual: float
    mass_defect: Tensor
    work_defect: Tensor
    energy_defect: Tensor
    energy: Tensor


def _positive(x: float | Tensor, name: str, ref: Tensor) -> Tensor:
    value = torch.as_tensor(x, dtype=ref.dtype, device=ref.device)
    if value.ndim or not torch.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive scalar")
    return value


class Panel:
    """Channel with a flexible middle half of its upper wall.

    Physical units are consistent per unit span. Structural length is length/2.
    The grid has nx by ny fluid elements and nx/2 beam elements. Build a fresh
    panel for each independent autograd evaluation of its material parameters.
    """

    def __init__(
        self,
        nx: int = 8,
        ny: int = 2,
        *,
        length: float = 4.0,
        height: float = 1.0,
        rigidity: float | Tensor = 0.2,
        mass_per_length: float | Tensor = 3.0,
        viscosity: float | Tensor = 0.025,
        device: str | torch.device | None = None,
    ):
        if type(nx) is not int or nx < 4 or nx % 4 or type(ny) is not int or ny < 1:
            raise ValueError("nx must be a positive multiple of four and ny a positive integer")
        if not all(math.isfinite(v) and v > 0 for v in (length, height)):
            raise ValueError("length and height must be finite and positive")
        self.height = height
        self.h = length / nx
        self.nx = nx
        self.ny = ny
        x = torch.linspace(0, length, 2 * nx + 1, device=device, dtype=torch.float64)
        y = torch.linspace(0, height, 2 * ny + 1, device=device, dtype=torch.float64)
        Y, X = torch.meshgrid(y, x, indexing="ij")
        self.reference = torch.stack((X.flatten(), Y.flatten()), -1)
        idx = torch.arange(X.numel(), device=x.device).reshape_as(X)
        self.cells = idx.unfold(0, 3, 2).unfold(1, 3, 2).reshape(-1, 9)
        self.inlet, self.outlet = idx[:, 0], idx[:, -1]
        self.top, self.bottom = idx[-1], idx[0]
        self.interface = self.top[nx // 2 : 3 * nx // 2 + 1]
        self.parabola = 6 * (y / height) * (1 - y / height)
        self.weights = _simpson(y, height)
        self.top_weights = _simpson(x, length)
        self.viscosity = _positive(viscosity, "viscosity", x)
        k, m = uniform_beam_matrices(length / 2, nx // 2, 1.0, 1.0)
        self.stiffness = k.to(x) * _positive(rigidity, "rigidity", x)
        self.mass = m.to(x) * _positive(mass_per_length, "mass_per_length", x)
        # At the middle node the Hermite slope weights are +le/8 and -le/8.
        n = nx // 2
        transfer = x.new_zeros((2 * n + 1, 2 * n + 2))
        transfer[::2, ::2] = torch.eye(n + 1, dtype=x.dtype, device=x.device)
        i = torch.arange(n, device=x.device)[:, None]
        transfer[2 * i + 1, 2 * i + torch.arange(4, device=x.device)] = x.new_tensor(
            [0.5, self.h / 8, 0.5, -self.h / 8]
        )
        self.transfer = transfer
        self.scale = x.new_tensor([1.0, self.h]).repeat(n + 1)

    def rest(self) -> PanelState:
        """Create a quiescent state compatible with a zero inlet at time zero."""
        q = self.reference.new_zeros(self.mass.shape[0])
        return PanelState(q, q.clone(), q.clone(), torch.zeros_like(self.reference))

    def coordinates(self, displacement: Tensor) -> Tensor:
        """Extend a Hermite-sampled displacement vertically across the Q2 grid."""
        if displacement.shape != self.scale.shape:
            raise ValueError("invalid beam displacement shape")
        wall = self.transfer @ displacement
        depth = self.height + torch.nn.functional.pad(wall, (self.nx // 2, self.nx // 2))
        # Positive Bernstein control points imply positive depth all along each
        # Q2 edge, including between nodal and integration points.
        mid = 2 * depth[1::2] - 0.5 * (depth[:-2:2] + depth[2::2])
        if not ((depth > 0).all() and (mid > 0).all() and torch.isfinite(depth).all()):
            raise ValueError("ALE mesh lost its positive-depth certificate")
        x, y = self.reference.unbind(1)
        return torch.stack((x, y * depth.repeat(2 * self.ny + 1) / self.height), 1)

    def energy(self, state: PanelState) -> Tensor:
        q, v = state.displacement, state.velocity
        return 0.5 * (q @ self.stiffness @ q + v @ self.mass @ v)


def _simpson(nodes: Tensor, length: float) -> Tensor:
    weights = torch.full_like(nodes, 2.0)
    weights[1::2] = 4.0
    weights[0] = weights[-1] = 1.0
    return weights * (length / (3 * (nodes.numel() - 1)))


def _validate(panel: Panel, state: PanelState) -> None:
    for a in (state.displacement, state.velocity, state.acceleration, state.fluid_velocity):
        if a.device != panel.reference.device or a.dtype != panel.reference.dtype:
            raise ValueError("state and panel must share device and dtype")
        if not torch.isfinite(a).all():
            raise ValueError("nonfinite panel state")
    for q in (state.displacement, state.velocity, state.acceleration):
        if q.shape != panel.scale.shape or q[:2].any() or q[-2:].any():
            raise ValueError("invalid beam state or nonzero clamp DOFs")
    if state.fluid_velocity.shape != panel.reference.shape:
        raise ValueError("incompatible fluid velocity history")


def advance_panel(
    panel: Panel,
    state: PanelState,
    dt: float | Tensor,
    mean_speed: float | Tensor,
    *,
    body_force: Tensor | None = None,
    backend: str = "auto",
    tolerance: float = 1.0e-9,
    max_iterations: int = 60,
    relaxation: float = 0.5,
) -> PanelStep:
    """Advance from a fixed history at the given new inlet mean speed.

    The iterate is the complete structural displacement at the new time.
    The fluid sees its secant velocity, equal to the mean of the two endpoint
    velocities under average-acceleration Newmark. Both interface residuals
    must converge. Failure raises without advancing either history. First
    derivatives use the coupled interface residual at the accepted solution.
    Optional body_force is an (N, 2) array of fluid acceleration values held
    at the same ALE node IDs throughout each step.
    """
    dt = _positive(dt, "dt", panel.reference)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if type(max_iterations) is not int or max_iterations < 1 or not 0 < relaxation <= 1:
        raise ValueError("invalid panel iteration controls")
    _validate(panel, state)
    speed = torch.as_tensor(mean_speed, dtype=panel.reference.dtype, device=panel.reference.device)
    if speed.ndim or not torch.isfinite(speed):
        raise ValueError("mean_speed must be a finite scalar")
    q0, v0, a0 = state.displacement, state.velocity, state.acceleration
    M, K = panel.mass, panel.stiffness
    free = slice(2, -2)
    x0 = panel.coordinates(q0)
    pred = q0 + dt * v0 + dt * dt * 0.25 * a0

    def evaluate(q):
        x = panel.coordinates(q)
        mesh_v = (x - x0) / dt
        bc = torch.full_like(x, torch.nan)
        bc[panel.inlet] = torch.stack((speed * panel.parabola, torch.zeros_like(panel.parabola)), 1)
        bc[panel.bottom] = 0.0
        bc[panel.top] = mesh_v[panel.top]
        flow = solve(
            x,
            panel.cells,
            bc,
            panel.viscosity,
            body_force=body_force,
            previous=state.fluid_velocity,
            dt=dt,
            mesh_velocity=mesh_v,
            backend=backend,
        )
        wall = flow.reaction[panel.interface, 1]
        load = -panel.transfer.T @ wall
        a = 4 * (q - pred) / dt**2
        imbalance = (load - M @ a - K @ q)[free]
        return mesh_v, flow, load, a, imbalance

    @torch.no_grad()
    def converge():
        q = pred.detach()
        effective = K[free, free] + (4 / dt**2) * M[free, free]
        old_r = None
        omega = q.new_tensor(relaxation)
        for iteration in range(1, max_iterations + 1):
            trial = evaluate(q)
            _, _, load, _, imbalance = trial
            delta = torch.linalg.solve(effective, imbalance)
            # Convert slopes to length, and moments to force, before mixing DOFs.
            scale = panel.scale[free]
            r = scale * delta
            motion = float(r.detach().abs().max()) / panel.height
            force = float((imbalance.detach() / scale).abs().max()) / max(
                1.0, float((load[free].detach() / scale).abs().max())
            )
            if not math.isfinite(motion + force):
                raise RuntimeError("nonfinite panel residual")
            if motion <= tolerance and force <= tolerance:
                return q, trial, iteration, motion, force
            if old_r is not None:
                dr = r - old_r
                denom = dr @ dr
                if denom > torch.finfo(r.dtype).tiny:
                    omega = (-omega * (old_r @ dr) / denom).clamp(0.05, 1.0)
            q = q + torch.nn.functional.pad(omega * delta, (2, 2))
            old_r = r
        raise RuntimeError(
            f"panel coupling failed after {max_iterations} iterations "
            f"(motion={motion:.3e}, force={force:.3e})"
        )

    q, trial, iteration, motion, force = converge()
    inputs = (M, K, speed, panel.viscosity, dt, q0, v0, a0, state.fluid_velocity, body_force)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs):
        # At F(q, p) = 0 the interface tangent is dq = -F_q^{-1} F_p dp.
        # Build the small dense F_q with fluid adjoints, even when the initial
        # predictor happened to be exact. The zero-valued correction attaches
        # this derivative without changing the accepted iterate.
        probe = q.detach().requires_grad_(True)
        residual = evaluate(probe)[-1]
        tangent = torch.stack(
            [torch.autograd.grad(fi, probe, retain_graph=True)[0][free] for fi in residual]
        )
        correction = torch.linalg.solve(tangent, residual.detach() - residual)
        q = q + torch.nn.functional.pad(correction, (2, 2))
        trial = evaluate(q)
    mesh_v, flow, load, a, _ = trial
    wall = flow.reaction[panel.interface, 1]
    v = v0 + dt * 0.5 * (a0 + a)
    new = PanelState(q, v, a, flow.velocity)
    energy = panel.energy(new)
    dq = q - q0
    f0 = M @ a0 + K @ q0
    # All diagnostics use the actual accepted fluid velocity / reactions.
    work_defect = load @ dq + dt * (wall @ flow.velocity[panel.interface, 1])
    mass_defect = panel.weights @ (flow.velocity[panel.inlet, 0] - flow.velocity[panel.outlet, 0])
    mass_defect = mass_defect - panel.top_weights @ mesh_v[panel.top, 1]
    return PanelStep(
        new,
        flow,
        load,
        mesh_v,
        iteration,
        motion,
        force,
        mass_defect,
        work_defect,
        energy - panel.energy(state) - 0.5 * ((f0 + load) @ dq),
        energy,
    )
