"""Full-domain, body-fitted symmetric airfoil meshes and steady section loads.

The chord and far-field speed are one. Positive incidence rotates the section
clockwise about its quarter chord. The coordinates and force normalisation
use the same inertial frame at every incidence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import torch

from ._geometry import _jacobian_bound, _scalar
from .solver import FlowResult, solve


@dataclass(frozen=True)
class AirfoilMesh:
    """Nine-node quads, global tags and a Jacobian bound.

    The wall visits both faces clockwise starting at the nose, with no
    repeated node. The outlet runs from the bottom to the top of the box.
    """

    coordinates: torch.Tensor
    cells: torch.Tensor
    wall: torch.Tensor
    inlet: torch.Tensor
    outlet: torch.Tensor
    slip: torch.Tensor
    minimum_jacobian_bound: float

    def velocity_bc(self) -> torch.Tensor:
        """No slip on the section, uniform inlet and impermeable slip walls."""
        values = torch.full_like(self.coordinates, torch.nan)
        values[self.inlet, 0] = 1.0
        values[self.inlet, 1] = 0.0
        values[self.slip, 1] = 0.0
        values[self.wall] = 0.0
        return values


@dataclass(frozen=True)
class AirfoilResult:
    """Unit-span coefficients in wind axes and signed outlet-minus-inlet flux."""

    mesh: AirfoilMesh
    flow: FlowResult
    cd: torch.Tensor
    cl: torch.Tensor
    flux_error: torch.Tensor


def naca00xx_mesh(
    thickness=0.12, angle=0.0, *, resolution: int = 2, extent: float = 2.0, device=None
) -> AirfoilMesh:
    """Create a graded full C-grid around a symmetric closed trailing edge.

    Thickness is a chord fraction. Angle is in radians. Both accept differentiable
    scalar tensors. The fixed box is [-extent,1+2*extent] x [-extent,extent].
    Its top and bottom, inlet and outlet are unchanged under section rotation.
    """
    if device is None:
        device = next((v.device for v in (thickness, angle) if isinstance(v, torch.Tensor)), None)
    return symmetric_airfoil_mesh(
        _naca_profile(thickness, device), angle, resolution=resolution, extent=extent, device=device
    )


def _naca_profile(thickness, device):
    h = _scalar(thickness, device, "thickness")
    if not 0 < float(h.detach()) <= 0.30:
        raise ValueError("thickness must be in (0,0.30]")

    def profile(x):
        shape = 0.2969 * x.sqrt() + x * (-0.126 + x * (-0.3516 + x * (0.2843 - 0.1036 * x)))
        return 5 * h * shape

    return profile


def symmetric_airfoil_mesh(
    half_thickness: Callable[[torch.Tensor], torch.Tensor],
    angle=0.0,
    *,
    resolution: int = 2,
    extent: float = 2.0,
    device=None,
) -> AirfoilMesh:
    """Fit a symmetric closed unit section using the existing C-grid.

    The callback receives the 1D float64 chord stations, including both
    endpoints. Return matching half-height values on the same device.
    Closures may contain differentiable parameters. The quadratic wall
    interpolant is checked independently of the callback between stations.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
        raise ValueError("resolution must be a positive integer")
    if not isfinite(extent) or extent < 1.25:
        raise ValueError("extent must be finite and at least 1.25 chords")
    alpha = _scalar(angle, device, "angle")
    if abs(float(alpha.detach())) >= torch.pi / 2:
        raise ValueError("incidence must lie strictly between -pi/2 and pi/2")

    # A tube around the chord is rotated rigidly. Grade the angle back to
    # zero at all far boundaries. Mirrored points are joined only on the
    # upstream seam, trailing edge and wake, before applying the rotation.
    def axis(k, rate=0.0):
        s = torch.linspace(0.0, 1.0, 2 * k * resolution + 1, dtype=alpha.dtype, device=alpha.device)
        if rate == 0.0:
            return s
        a = alpha.new_tensor(rate)
        return torch.expm1(a * s) / torch.expm1(a)

    nose = 0.22
    q = torch.cat((nose * axis(2)[:-1], 1 - (1 - nose) * axis(6, 2.7).flip(0)))
    x = q.square()
    y = half_thickness(x.clone())
    if (
        not isinstance(y, torch.Tensor)
        or y.shape != x.shape
        or y.dtype != x.dtype
        or y.device != x.device
        or not torch.isfinite(y).all()
    ):
        raise ValueError("half_thickness must return a matching finite float64 tensor")
    if y[[0, -1]].abs().max() > 1e-12:
        raise ValueError("half_thickness must vanish at both endpoints")
    # Pin both seam heights algebraically to zero, including their tangents.
    section = torch.nn.functional.pad(y[1:-1], (1, 1))
    # The middle quadratic Bernstein ordinate bounds the wall together with
    # the two end nodes. Keep both surfaces separated and inside the rigid
    # rotation tube, even when an interpolant overshoots between stations.
    left, mid, right = section.unfold(0, 3, 2).unbind(1)
    control = 2 * mid - (left + right) / 2
    if (y[1:-1] <= 0).any() or (control <= 0).any():
        raise ValueError("cannot certify positive interior half_thickness")
    if (section > 0.16).any() or (control > 0.16).any():
        raise ValueError("section must fit inside the rigid rotation tube")
    side = torch.clamp((q - nose) / (1 - nose), min=0)
    roof = torch.clamp(q / nose, max=1)
    wake = 1 + 2 * extent * axis(4, 4.2)[1:]
    nwall = q.numel()
    inner = 0.28

    def cap(r):
        return (1 + r) * side - r, r * roof

    def block(x, y):
        rows = x.shape[0]
        return torch.stack(
            (
                torch.cat((x, wake.expand(rows, -1)), 1),
                torch.cat((y, y[:, -1:].expand(-1, wake.numel())), 1),
            ),
            dim=2,
        )

    xt, yt = cap(inner)
    blend = axis(3, 2.75)[:-1, None]
    near = block(x + (xt - x) * blend, section + (yt - section) * blend)
    outer = block(*cap(inner + (extent - inner) * axis(2, 1.85)[:, None]))
    upper = torch.cat((near, outer), 0)
    nr, nc, _ = upper.shape
    top = torch.arange(nr * nc, device=alpha.device).reshape(nr, nc)
    # The lower chart has the opposite transverse orientation.
    seam = (top[:, 0:1] == 0) & (top >= nwall - 1)
    shared = seam | (top % nc == 0)
    bottom = torch.where(
        shared, top, top.numel() - 1 + (~shared).flatten().long().cumsum(0).view_as(top)
    )
    lower = upper[~shared] * alpha.new_tensor([1.0, -1.0])
    coords = torch.cat((upper.reshape(-1, 2), lower), 0)
    xi, yi = coords.unbind(1)
    r2 = yi**2 + (xi - xi.clamp(0, 1)) ** 2
    z = ((r2 - 0.16**2) / (1.0 - 0.16**2)).clamp(0, 1)
    theta = alpha * (1 - z * z * (3.0 - 2 * z))
    co, si = theta.cos(), theta.sin()
    xc = xi - 0.25
    coords = torch.stack((0.25 + xc * co + yi * si, yi * co - xc * si), dim=1)

    def quads(ind):
        return ind.unfold(0, 3, 2).unfold(1, 3, 2).reshape(-1, 9)

    cells = torch.cat((quads(top), quads(bottom.flip(0))), 0)
    wall = torch.cat((top[0, :nwall], bottom[0, 1 : nwall - 1].flip(0)), 0)
    inlet_mask = (xi + extent).abs() < 1e-12 * extent
    slip_mask = (yi.abs() - extent).abs() < 1e-12 * extent
    inlet = torch.where(inlet_mask)[0]
    slip = torch.where(slip_mask)[0]
    outlet = torch.cat((bottom[1:, -1].flip(0), top[:, -1]), 0)
    if inlet.numel() != 8 * resolution + 1 or slip.numel() != 2 * (20 * resolution + 1):
        raise ValueError("Unexpected far-field topology")
    return AirfoilMesh(coords, cells, wall, inlet, outlet, slip, _jacobian_bound(coords, cells))


def _outlet_flux(mesh, velocity):
    # On a straight graded Q2 edge dy/ds is linear. Integrate the product
    # with the quadratic velocity exactly by the three-node Simpson formula.
    edge = mesh.outlet.unfold(0, 3, 2)
    y = mesh.coordinates[edge, 1]
    slope = y.new_tensor([[-1.5, -0.5, 0.5], [2.0, 0.0, -2.0], [-0.5, 0.5, 1.5]])
    return ((y @ slope) * velocity[edge, 0] * y.new_tensor([1.0, 4.0, 1.0])).sum() / 3.0


def solve_airfoil(
    reynolds,
    thickness=0.12,
    angle=0.0,
    *,
    resolution: int = 2,
    extent: float = 2.0,
    device=None,
    backend: str = "auto",
    nquad: int = 4,
    continuation: tuple[float, ...] = (4.0, 2.0),
    tol: float = 1e-10,
    max_iter: int = 25,
) -> AirfoilResult:
    """Solve for a steady full-domain section with a natural downstream exit.

    Positive incidence is clockwise rotation of the airfoil in a stream along
    +x. Positive lift is +y. The optional descending viscosity factors must
    exceed one. They initialise Newton. Only the terminal equations enter the
    shape derivative. A converged solution need not be dynamically stable.
    """
    if device is None:
        device = next(
            (v.device for v in (thickness, angle, reynolds) if isinstance(v, torch.Tensor)), None
        )
    return solve_symmetric_airfoil(
        reynolds,
        _naca_profile(thickness, device),
        angle,
        resolution=resolution,
        extent=extent,
        device=device,
        backend=backend,
        nquad=nquad,
        continuation=continuation,
        tol=tol,
        max_iter=max_iter,
    )


def solve_symmetric_airfoil(
    reynolds,
    half_thickness: Callable[[torch.Tensor], torch.Tensor],
    angle=0.0,
    *,
    resolution: int = 2,
    extent: float = 2.0,
    device=None,
    backend: str = "auto",
    nquad: int = 4,
    continuation: tuple[float, ...] = (4.0, 2.0),
    tol: float = 1e-10,
    max_iter: int = 25,
) -> AirfoilResult:
    """Use a supplied half-height function with the same flow and load conventions.

    See symmetric_airfoil_mesh for the geometry contract and solve_airfoil for
    the steady-flow assumptions. Pass device explicitly for GPU-only closures.
    """
    if device is None:
        device = next((v.device for v in (angle, reynolds) if isinstance(v, torch.Tensor)), None)
    Re = _scalar(reynolds, device, "reynolds")
    if float(Re.detach()) <= 0:
        raise ValueError("reynolds must be positive")
    factors = tuple(continuation) + (1.0,)
    if any(not isfinite(a) or a <= b for a, b in zip(factors, factors[1:])):
        raise ValueError("continuation factors must descend strictly to one")
    mesh = symmetric_airfoil_mesh(
        half_thickness, angle, resolution=resolution, extent=extent, device=Re.device
    )
    bc = mesh.velocity_bc()
    initial = torch.zeros_like(bc)
    initial[:, 0] = 1.0
    initial[mesh.wall] = 0.0
    kwargs = dict(nquad=nquad, backend=backend, tol=tol, max_iter=max_iter)
    with torch.no_grad():
        for factor in factors[:-1]:
            stage = solve(mesh.coordinates, mesh.cells, bc, factor / Re, initial=initial, **kwargs)
            initial = stage.velocity.detach()
    result = solve(mesh.coordinates, mesh.cells, bc, 1.0 / Re, initial=initial, **kwargs)
    # Unit density, speed and chord. Each seam reaction occurs exactly once.
    cd, cl = (-2 * result.reaction[mesh.wall].sum(0)).unbind()
    return AirfoilResult(mesh, result, cd, cl, _outlet_flux(mesh, result.velocity) - 2 * extent)
