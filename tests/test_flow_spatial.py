"""Structured Q2 geometry, 3D pressure, shape derivatives and ALE transport."""

from math import pi

import pytest
import torch

from benchmarks.flow_spatial import (
    advection_errors,
    developed_pipe,
    pipe_errors,
    transient_errors,
)
from tensorfem.flow.elements import _rule
from tensorfem.flow.solver import solve
from tensorfem.flow.spatial import box_mesh, pipe_mesh


def test_box_orientation_masks_and_gradients():
    width = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    mesh = box_mesh((2, 1), (width, 0.3))
    assert mesh.cells.tolist() == [
        [0, 1, 2, 5, 6, 7, 10, 11, 12],
        [2, 3, 4, 7, 8, 9, 12, 13, 14],
    ]
    assert mesh.lower[:, 1].nonzero().flatten().tolist() == list(range(5))
    assert mesh.upper[:, 0].nonzero().flatten().tolist() == [4, 9, 14]
    assert (~mesh.boundary).nonzero().flatten().tolist() == [6, 7, 8]
    grad = torch.autograd.grad(mesh.coordinates[8, 0], width)[0]
    assert float(grad) == 0.75

    mesh = box_mesh((2, 1, 3), torch.tensor([2.0, 1.0, 3.0]))
    assert mesh.coordinates.shape == (105, 3)
    assert mesh.cells.shape == (6, 27)
    assert mesh.cells[0, [0, 2, 6, 18, 26]].tolist() == [0, 2, 10, 30, 42]
    assert (~mesh.boundary).sum() == 15


def test_invalid_mesh_requests():
    for counts in [(0, 2), (1,), (2, 2, 2, 2), (True, 1), (2.5, 3)]:
        with pytest.raises(ValueError):
            box_mesh(counts)
    for lengths in [(), (1,), (1, 0), (1, float("inf")), torch.ones(1, 2)]:
        with pytest.raises(ValueError):
            box_mesh((2, 2), lengths)
    for args in [dict(radius=-1), dict(length=float("nan")), dict(radius=torch.ones(2))]:
        with pytest.raises(ValueError):
            pipe_mesh(2, 2, **args)
    with pytest.raises(ValueError):
        pipe_mesh(0, 1)


def test_curved_disk_seams_volume_and_orientation():
    r = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
    mesh = pipe_mesh(2, 3, radius=r, length=1.5)
    x = mesh.coordinates
    assert mesh.cells.shape == (60, 27)
    assert torch.unique(mesh.cells).numel() == x.shape[0]
    assert x.unique(dim=0).shape == x.shape
    assert mesh.wall.sum() == 16 * 7
    assert (mesh.wall & mesh.inlet).sum() == 16
    assert (x[mesh.inlet, 2] == 0).all()
    assert (x[mesh.outlet, 2] == 1.5).all()
    wall_radius = x[mesh.wall, :2].norm(dim=-1)
    torch.testing.assert_close(wall_radius, r.expand_as(wall_radius))
    weights, _, deriv, _ = _rule(3, 4, x.device, x.dtype)
    det = torch.linalg.det(deriv @ x[mesh.cells][:, None])
    assert (det > 0).all()
    volume = (det * weights).sum()
    assert float(volume.detach()) == pytest.approx(pi * 0.9**2 * 1.5, rel=1e-3)
    grad = torch.autograd.grad(volume, r)[0]
    torch.testing.assert_close(grad, 2 * volume / r)


def test_pipe_pressure_and_implicit_radius_derivative():
    radius = torch.tensor(0.9, dtype=torch.float64, requires_grad=True)
    _, drop, _ = developed_pipe(1, radius)
    grad = torch.autograd.grad(drop, radius)[0]
    step = 1e-5
    plus = developed_pipe(1, radius.detach() + step)[1]
    minus = developed_pipe(1, radius.detach() - step)[1]
    torch.testing.assert_close(grad, (plus - minus) / (2 * step), atol=1e-9, rtol=2e-7)

    fine = pipe_errors(2, "cpu")
    assert fine["velocity_max"] < 0.002
    assert fine["drop_relative"] < 0.002
    assert fine["derivative_relative"] < 0.002
    assert fine["drop_relative"] < 0.1 * (drop * radius**2 / 1.6 - 1).abs()
    assert fine["derivative_relative"] < 0.1 * (grad * radius**3 / (-3.2) - 1).abs()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_pipe_gradient_and_solution_agree_with_cpu():
    reference = pipe_errors(1, "cpu")
    actual = pipe_errors(1, "cuda")
    for key in ("velocity_max", "drop_relative", "derivative_relative"):
        assert actual[key] == pytest.approx(reference[key], abs=1e-9)


def test_3d_advection_pressure_and_time_refinement():
    coarse, fine = (advection_errors(n, "cpu") for n in (2, 3))
    assert fine["velocity_l2"] < 0.003
    assert fine["velocity_l2"] < 0.35 * coarse["velocity_l2"]
    assert fine["pressure_l2"] < 0.003
    assert fine["pressure_l2"] < 0.5 * coarse["pressure_l2"]
    coarse, fine = (transient_errors(n, "cpu") for n in (2, 4))
    assert fine["velocity_max"] < 0.001
    assert 0.4 < fine["velocity_max"] / coarse["velocity_max"] < 0.6
    assert 0.4 < fine["pressure_max"] / coarse["pressure_max"] < 0.6


@pytest.mark.parametrize("affine", [False, True])
def test_3d_ale_absolute_velocity_and_mesh_sensitivity(affine):
    """Free stream and a linear velocity on a moving quadratic map."""
    mesh = box_mesh((2, 2, 2))
    x, dt = mesh.coordinates, 0.1
    delta = x.new_tensor(0.08, requires_grad=True)
    direction = x.new_tensor([0.3, -0.45, 0.7])
    y = x + delta * 64 * (x * (1 - x)).prod(1, keepdim=True) * direction
    a = x.new_tensor([[0.0, 0.2, 0.1], [-0.1, 0.0, 0.1], [0.3, -0.2, 0.0]]) * affine
    c = x.new_tensor([0.1, -0.2, 0.05]) * affine
    offset = x.new_tensor([0.035, -0.1, 0.2])
    exact = (y - 0.5) @ a.T + offset + dt * c
    result = solve(
        y,
        mesh.cells,
        torch.where(mesh.boundary[:, None], exact, torch.nan),
        0.1,
        body_force=c + exact @ a.T,
        pressure_node=0,
        previous=(x - 0.5) @ a.T + offset,
        dt=dt,
        mesh_velocity=(y - x) / dt,
        initial=torch.zeros_like(x),
        nquad=4,
        tol=1e-13,
    )
    assert result.iterations > 0
    assert (result.velocity - exact).abs().max() < 1e-10
    assert result.pressure.abs().max() < 1e-10
    center = len(x) // 2
    partial = torch.autograd.grad(result.velocity[center, 2], delta)[0]
    torch.testing.assert_close(partial, direction @ a[2], rtol=0.0, atol=1e-9)
