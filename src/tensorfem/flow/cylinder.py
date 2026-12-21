"""Fitted DFG cylinder channel with differentiable shape and inlet data.

SI units and unit density. Log radius changes the physical obstacle while the
force reference diameter stays 0.1 m. See docs/flow-cylinder.md for conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ._geometry import _jacobian_bound, _scalar

if TYPE_CHECKING:
    from .solver import FlowResult


@dataclass(frozen=True)
class CylinderChannel:
    """Full channel, including the asymmetric gap above the cylinder.

    The wall lists the obstacle nodes counterclockwise. The inlet and
    outlet include both corners. Probes lie on the horizontal diameter.
    """

    coordinates: Tensor
    cells: Tensor
    velocity_bc: Tensor
    initial: Tensor
    wall: Tensor
    probes: Tensor
    inlet: Tensor
    outlet: Tensor
    mean_speed: Tensor
    minimum_jacobian_bound: float

    def loads(self, result: FlowResult) -> tuple[Tensor, Tensor, Tensor]:
        """Return (drag coefficient, lift coefficient, pressure drop in Pa)."""
        force = -result.reaction.index_select(0, self.wall).sum(dim=0)
        cd, cl = (force / (0.05 * self.mean_speed.square())).unbind()
        where = torch.searchsorted(result.pressure_nodes, self.probes)
        if (where >= len(result.pressure_nodes)).any() or not torch.equal(
            result.pressure_nodes[where], self.probes
        ):
            raise ValueError("Cylinder pressure probes missing from solution")
        front, back = result.pressure[where].unbind()
        return cd, cl, front - back

    def discharge(self, velocity: Tensor) -> Tensor:
        """Outlet volume flow per unit depth, integrated on the straight Q2 edge."""
        nodes = self.outlet.unfold(0, 3, 2)
        y = self.coordinates[nodes, 1]
        a, b, c = velocity[nodes, 0].unbind(dim=-1)
        return ((a + 4 * b + c) * (y[:, 2] - y[:, 0])).sum() / 6


def _quadrilaterals(ids: Tensor) -> Tensor:
    return ids.unfold(0, 3, 2).unfold(1, 3, 2).reshape(-1, 9)


def cylinder_channel(
    n: int = 4,
    *,
    log_radius: Tensor | float = 0.0,
    mean_speed: Tensor | float = 0.2,
    offset: Tensor | None = None,
    device: torch.device | str | None = None,
) -> CylinderChannel:
    """Build a conforming O-grid and stretched downstream channel in float64.

    n is the even number of Q2 elements per quadrant. Shape variables
    are log(R/0.05) and a two-component translation in metres. Connectivity,
    probe IDs and boundary tags are independent of both variables.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 2 or n % 2:
        raise ValueError("n must be even and >= 2")
    if device is None:
        device = next(
            (q.device for q in (log_radius, mean_speed, offset) if isinstance(q, Tensor)), None
        )
    opts = dict(dtype=torch.float64, device=device)
    radius = 0.05 * _scalar(log_radius, device, "log_radius").exp()
    speed = _scalar(mean_speed, device, "mean_speed")
    shift = torch.zeros(2, **opts) if offset is None else torch.as_tensor(offset, device=device)
    if shift.shape != (2,) or shift.is_complex() or shift.dtype == torch.bool:
        raise ValueError("Expected a real two-vector offset")
    shift = shift.to(dtype=torch.float64)
    if speed <= 0:
        raise ValueError("Positive finite inlet mean speed required")
    if not (radius > 0 and radius + shift.abs().amax() < 0.1):
        raise ValueError("The obstacle must fit inside the O-grid box")

    # All block joints are integer index ranges. Compact the outer grid after
    # excluding nodes strictly interior to [0.1,0.3]^2.
    def across(last):
        return torch.cat(
            (
                torch.linspace(0, 0.1, n + 1, **opts)[:-1],
                torch.linspace(0.1, 0.3, 2 * n + 1, **opts)[:-1],
                last,
            )
        )

    u = torch.linspace(0, 1, 8 * n + 1, **opts)
    x = across(0.3 + 1.9 * u * (0.2 + 0.8 * u))
    y = across(torch.linspace(0.3, 0.41, n + 1, **opts))
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    mask = torch.ones_like(xx, dtype=torch.bool)
    mask[n + 1 : 3 * n, n + 1 : 3 * n] = False
    outer = torch.stack((xx[mask], yy[mask]), dim=1)
    ids = mask.flatten().long().cumsum(dim=0).reshape_as(mask) - 1
    ids = torch.where(mask, ids, -1)
    cells = _quadrilaterals(ids)
    cells = cells[cells[:, 4] >= 0]

    # Map each radial line from an equiangular point on the circle to a
    # matching Q2 edge node of the square. Keep one shared row at the seam.
    right = ids[n : 3 * n, 3 * n]
    top = ids[3 * n, n + 1 : 3 * n + 1].flip(0)
    left = ids[n + 1 : 3 * n + 1, n].flip(0)
    bottom = ids[n, n : 3 * n]
    perimeter = torch.cat((right, top, left, bottom))
    angle = (torch.arange(8 * n, **opts) / n - 1) * (torch.pi / 4)
    normal = torch.stack((angle.cos(), angle.sin()), dim=1)
    circle = 0.2 + shift + radius * normal
    # Linear-plus-quadratic radial grading. The outermost row belongs
    # to the existing channel grid and is not duplicated.
    s = torch.arange(2 * n, **opts) / (2 * n)
    weight = (s * (0.6 + 0.4 * s))[None, :, None]
    ring = torch.lerp(circle[:, None, :], outer[perimeter, None, :], weight)
    coordinates = torch.cat((outer, ring.reshape(-1, 2)))
    rid = torch.arange(len(outer), len(coordinates), device=device).reshape(8 * n, -1)
    indices = torch.cat((rid, perimeter[:, None]), dim=1)
    inner_cells = _quadrilaterals(torch.cat((indices, indices[:1])))
    cells = torch.cat((cells, inner_cells))
    wall = rid[:, 0].contiguous()
    probes = torch.stack((wall[5 * n], wall[n]))

    inlet = ids[:, 0].contiguous()
    outlet = ids[:, -1].contiguous()
    yy = coordinates[:, 1]
    shape = 6 * speed * yy * (0.41 - yy) / 0.41**2
    profile = torch.stack((shape, torch.zeros_like(shape)), dim=1)
    initial = profile.index_fill(0, wall, 0.0)
    fixed = torch.cat((inlet, ids[0], ids[-1], wall))
    fixed_mask = torch.zeros_like(shape, dtype=torch.bool).index_fill(0, fixed, True)
    bc = torch.where(fixed_mask[:, None], initial, torch.full_like(initial, float("nan")))
    jacobian = _jacobian_bound(coordinates, cells)
    return CylinderChannel(
        coordinates, cells, bc, initial, wall, probes, inlet, outlet, speed, jacobian
    )


def solve_cylinder(
    n: int = 4,
    *,
    log_radius: Tensor | float = 0.0,
    mean_speed: Tensor | float = 0.2,
    viscosity: Tensor | float = 0.001,
    offset: Tensor | None = None,
    device=None,
    **solver_options,
) -> tuple[CylinderChannel, FlowResult]:
    """Solve a steady channel. The nominal case is DFG 2D-1 at Re=20."""
    from .solver import solve

    mesh = cylinder_channel(
        n, log_radius=log_radius, mean_speed=mean_speed, offset=offset, device=device
    )
    solver_options.setdefault("initial", mesh.initial)
    result = solve(mesh.coordinates, mesh.cells, mesh.velocity_bc, viscosity, **solver_options)
    return mesh, result


def cylinder_step(
    mesh: CylinderChannel,
    previous: Tensor,
    dt: float | Tensor,
    *,
    older: Tensor | None = None,
    viscosity: Tensor | float = 0.001,
    **solver_options,
) -> FlowResult:
    """Advance a fixed grid with fully implicit convection and constant step.

    Use backward Euler once. Thereafter pass the preceding two velocities
    as previous and older for BDF2. The history is not detached.
    """
    from .solver import solve

    if older is not None and (
        older.shape != previous.shape
        or older.dtype != previous.dtype
        or older.device != previous.device
    ):
        raise ValueError("Both velocity histories must use the same shape, dtype and device")
    history = previous if older is None else (4 * previous - older) / 3
    tau = dt if older is None else dt * (2 / 3)
    solver_options.setdefault("initial", previous)
    return solve(
        mesh.coordinates,
        mesh.cells,
        mesh.velocity_bc,
        viscosity,
        previous=history,
        dt=tau,
        **solver_options,
    )
