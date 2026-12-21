"""Integration checks for implicit gradients at a nonzero, moving-domain state."""

import pytest
import torch

from tensorfem.flow import box_mesh, solve


def objective(a, backend, chunk=2):
    # Each input moves one independent parameter. Check direct contributions
    # from reactions and prescribed velocity as well as the free-state VJP.
    mesh = box_mesh((2, 2), (1.7, 1.0))
    x, y = mesh.coordinates.T
    xy = torch.stack((x + a[0] * y**2, y + 0.1 * a[0] * x), dim=1)
    fixed = mesh.lower[:, 0] | mesh.lower[:, 1] | mesh.upper[:, 1]
    inflow = torch.stack((4 * a[1] * y * (1 - y), torch.zeros_like(y)), dim=1)
    bc = torch.where(fixed[:, None], inflow, torch.full_like(inflow, torch.nan))
    step = solve(
        xy,
        mesh.cells,
        bc,
        a[2],
        previous=a[3] * xy,
        dt=a[4],
        mesh_velocity=a[5] * xy.flip(1),
        body_force=a[6] * torch.cos(xy),
        chunk_size=chunk,
        backend=backend,
        tol=1e-12,
    )
    return (
        step.pressure[0]
        - 0.7 * step.pressure[-1]
        + step.velocity.square().sum() / 5
        + step.reaction[mesh.lower[:, 0], 0].sum()
        + step.reaction.square().sum()
    )


@pytest.mark.parametrize("backend", ["torch", "scipy", "gmres"])
def test_all_vjps(backend):
    if backend == "scipy":
        pytest.importorskip("scipy")
    a = torch.tensor(
        [0.04, 0.3, 0.14, 0.12, 0.08, 0.03, 0.5], dtype=torch.float64, requires_grad=True
    )
    loss = objective(a, backend)
    (grad,) = torch.autograd.grad(loss, a)
    with torch.no_grad():
        torch.testing.assert_close(loss, objective(a, "torch", 10), atol=1e-9, rtol=1e-9)
        assert grad.abs().min() > 1e-5
        for actual, delta in zip(grad, torch.eye(len(a), dtype=a.dtype) * 1e-6):
            fd = (objective(a + delta, "torch") - objective(a - delta, "torch")) / 2e-6
            torch.testing.assert_close(actual, fd, atol=2e-7, rtol=2e-7)


def test_closed_flow_gauge_and_net_flux():
    m = box_mesh((2, 2))
    x = m.coordinates
    bc = torch.full_like(x, torch.nan)
    bc[m.boundary] = 0.0
    with pytest.raises(ValueError, match="pressure_node"):
        solve(x, m.cells, bc, 0.1)
    p = x.new_tensor(2.0, requires_grad=True)
    cells = m.cells.clone()
    result = solve(x, cells, bc, 0.1, pressure_node=0, pressure_value=p)
    cells.zero_()  # the discrete adjoint must use the original topology
    torch.testing.assert_close(result.pressure, p.expand_as(result.pressure))
    # A unit reference shift increases every pressure by exactly one.
    torch.testing.assert_close(torch.autograd.grad(result.pressure.mean(), p)[0], p.new_ones(()))
    bc[m.lower[:, 0], 0] = 0.1
    with pytest.raises(RuntimeError, match="incompatible continuity"):
        solve(x, m.cells, bc, 0.1, pressure_node=0)


def test_invalid_data_and_failed_root_are_rejected():
    m = box_mesh((2, 2))
    x, c = m.coordinates, m.cells
    bc = torch.full_like(x, torch.nan)
    bc[m.boundary] = 0.0
    for kwargs in [
        {"previous": x},
        {"dt": 0.1},
        {"previous": x, "dt": 0},
        {"pressure_node": 1},
        {"pressure_value": 1.0},
        {"tol": 0},
        {"mesh_velocity": x.float()},
        {"chunk_size": 0},
        {"backend": "unknown"},
        {"initial": x * torch.nan},
    ]:
        with pytest.raises(ValueError):
            solve(x, c, bc, 0.1, **kwargs)
    for coords, cells, nu in [
        (x, c, 0.0),
        (x, c.int(), 0.1),
        (x.float(), c, 0.1),
        (x, c[:1], 0.1),
        (x, c + 1, 0.1),
    ]:
        with pytest.raises(ValueError):
            solve(coords, cells, bc, nu)
    bc[m.upper[:, 0] & ~m.upper[:, 1] & ~m.lower[:, 1]] = torch.nan
    with pytest.raises(RuntimeError, match="Newton failed"):
        solve(x, c, bc, 0.1, max_iter=1, body_force=x.flip(1), tol=1e-14)


def test_reject_singular_and_overconstrained_rest_states():
    m = box_mesh((2, 2))
    x, c = m.coordinates, m.cells
    bc = torch.full_like(x, torch.nan)
    with pytest.raises(ValueError, match="velocity component"):
        solve(x, c, bc, 0.1)
    bc[m.lower.any(1) | m.upper[:, 1]] = 0
    with pytest.raises(ValueError, match="natural outlet"):
        solve(x, c, bc, 0.1, pressure_node=0)
    m = box_mesh((1, 1))
    bc = torch.full_like(m.coordinates, torch.nan)
    bc[m.boundary] = 0
    with pytest.raises(ValueError, match="too few"):
        solve(m.coordinates, m.cells, bc, 0.1, pressure_node=0)


def test_zero_residual_cannot_mask_nonfinite_tangent():
    m = box_mesh((2, 2))
    x = m.coordinates
    bc = torch.full_like(x, torch.nan)
    bc[m.lower.any(1) | m.upper[:, 1]] = 0.0
    with pytest.raises(RuntimeError, match="nonfinite"):
        solve(x, m.cells, bc, 1e308)
