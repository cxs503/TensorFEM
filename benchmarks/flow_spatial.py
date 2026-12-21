"""Verify 3D Q2/Q1 flow against analytic steady and transient fields."""

import argparse
import json
from math import exp, pi

import torch

from tensorfem.flow.elements import _rule
from tensorfem.flow.solver import solve
from tensorfem.flow.spatial import box_mesh, pipe_mesh


def developed_pipe(n, radius, backend="auto"):
    """Unit peak speed, pressure from a natural exit, no volume forcing."""
    mesh = pipe_mesh(n, n, radius=radius, length=2.0)
    x = mesh.coordinates
    exact = torch.zeros_like(x)
    exact[:, 2] = 1 - (x[:, :2] / radius).square().sum(1)
    bc = torch.where(mesh.inlet[:, None], exact, torch.nan)
    bc = torch.where(mesh.wall[:, None], 0.0, bc)
    result = solve(x, mesh.cells, bc, 0.2, nquad=4, tol=1e-12, chunk_size=64, backend=backend)
    p, nodes = result.pressure, result.pressure_nodes
    # Exact end pressures are constant. Use the arithmetic mean at Q1 vertices.
    drop = p[mesh.inlet[nodes]].mean() - p[mesh.outlet[nodes]].mean()
    return result, drop, (result.velocity - exact).abs().max()


def pipe_errors(n, device, backend="auto"):
    radius = torch.tensor(0.9, device=device, dtype=torch.float64, requires_grad=True)
    result, drop, velocity_error = developed_pipe(n, radius, backend)
    (derivative,) = torch.autograd.grad(drop, radius)
    # Analytic drop = 4 * viscosity * length / radius^2
    r = radius.detach()
    return dict(
        n=n,
        cells=5 * n**3,
        backend=result.backend,
        residual=result.residual,
        velocity_max=float(velocity_error.detach()),
        drop_relative=abs(float(drop.detach() * r**2 / 1.6) - 1),
        derivative_relative=abs(float(derivative * r**3 / (-3.2)) - 1),
    )


def beltrami(x):
    u = 0.2 * ((pi * x.roll(1, -1)).sin() + (pi * x.roll(-1, -1)).cos())
    p = 0.5 * (0.12 - u.square().sum(-1))
    return u, p


def advection_errors(n, device, backend="auto"):
    """Nonzero convection balanced by the pressure gradient on a unit cube."""
    mesh = box_mesh((n,) * 3, device=device)
    x, cells = mesh.coordinates, mesh.cells
    u, _ = beltrami(x)
    nu = 0.2
    result = solve(
        x,
        cells,
        torch.where(mesh.boundary[:, None], u, torch.nan),
        nu,
        pressure_node=0,
        body_force=nu * pi**2 * u,
        tol=1e-12,
        chunk_size=64,
        backend=backend,
    )
    # Use higher-order quadrature for the error than for the residual.
    weights, phi, _, psi = _rule(3, 4, x.device, x.dtype)
    weights = weights / (2 * n) ** 3
    exact_u, exact_p = beltrami(phi @ x[cells])
    corners = cells[:, [0, 2, 6, 8, 18, 20, 24, 26]]
    ids = torch.searchsorted(result.pressure_nodes, corners.contiguous())
    du = phi @ result.velocity[cells] - exact_u
    dp = (psi @ result.pressure[ids].unsqueeze(-1)).squeeze(-1) - exact_p
    return dict(
        n=n,
        cells=n**3,
        backend=result.backend,
        residual=result.residual,
        velocity_l2=float((weights * du.square().sum(-1)).sum().sqrt()),
        pressure_l2=float((weights * dp.square()).sum().sqrt()),
    )


def transient_errors(steps, device, backend="auto"):
    """Spatially affine, divergence-free velocity with nonlinear time dependence."""
    mesh = box_mesh((2, 2, 2), device=device)
    x = mesh.coordinates
    a = x.new_tensor([[0.0, 0.2, 0.1], [-0.1, 0.0, 0.1], [0.3, -0.2, 0.0]])
    start = (x - 0.5) @ a.T
    u = start
    dt = 0.5 / steps
    worst = 0.0
    for k in range(1, steps + 1):
        amp = exp(-k * dt)
        exact = amp * start
        result = solve(
            x,
            mesh.cells,
            torch.where(mesh.boundary[:, None], exact, torch.nan),
            0.1,
            body_force=-exact + amp * (exact @ a.T),
            pressure_node=0,
            previous=u,
            dt=dt,
            tol=1e-12,
            backend=backend,
        )
        u = result.velocity
        worst = max(worst, result.residual)
    return dict(
        steps=steps,
        dt=dt,
        backend=result.backend,
        max_residual=worst,
        velocity_max=float((u - exact).abs().max()),
        pressure_max=float(result.pressure.abs().max()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default="auto", choices=("auto", "torch", "scipy", "gmres"))
    parser.add_argument("--full", action="store_true", help="add the two finer levels per case")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    levels = 4 if args.full else 2
    cases = [
        ("pipe", pipe_errors, (1, 2, 3, 4)),
        ("advection", advection_errors, (2, 3, 4, 6)),
        ("transient", transient_errors, (2, 4, 8, 16)),
    ]
    for name, measure, sizes in cases:
        for size in sizes[:levels]:
            record = measure(size, args.device, args.backend)
            print(
                json.dumps({"case": name, "device": args.device, **record}, allow_nan=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
