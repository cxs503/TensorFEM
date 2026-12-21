"""Flow linear backends, duplicate assembly, adjoint and CUDA parity."""

import pytest
import torch

from tensorfem.flow.linear import linear_solve
from tensorfem.flow.solver import solve
from tensorfem.flow.spatial import box_mesh


def _saddle():
    # Advection contributes a nonsymmetric velocity block.
    a = torch.tensor(
        [[2, -0.5, 0, 1], [-1, 2, -0.2, 0], [0, 0.5, 3, 2], [-1, 0, -2, 0]],
        dtype=torch.float64,
    )
    i, j = torch.cartesian_prod(torch.arange(4), torch.arange(4)).T
    index = torch.stack((i, j)).repeat(1, 2)
    values = torch.cat((0.75 * a.flatten(), 0.25 * a.flatten()))
    return a, index, values


@pytest.mark.parametrize("backend", ["torch", "scipy", "gmres"])
@pytest.mark.parametrize("transpose", [False, True])
def test_duplicate_saddle_solve(backend, transpose):
    if backend == "scipy":
        pytest.importorskip("scipy")
    a, index, values = _saddle()
    expected = a.new_tensor([0.75, 2, -3.5, 0.5])
    rhs = (a.T if transpose else a) @ expected
    x = linear_solve(index, values, rhs, backend=backend, transpose=transpose)
    torch.testing.assert_close(x, expected, atol=1e-12, rtol=1e-12)
    zero = torch.zeros_like(rhs)
    torch.testing.assert_close(linear_solve(index, values, zero, backend=backend), zero)


@pytest.mark.parametrize("magnitude", [1.0e-200, 1.0e200])
def test_gmres_residual_scaling(magnitude):
    index = torch.arange(2).expand(2, -1)
    rhs = torch.full((2,), magnitude, dtype=torch.float64)
    x = linear_solve(index, torch.ones_like(rhs), rhs, backend="gmres")
    torch.testing.assert_close(x, rhs, atol=0, rtol=1e-12)


def test_inconsistent_rhs_rejected():
    # Identical equations with opposite forcing have no common solution.
    index = torch.cartesian_prod(torch.arange(2), torch.arange(2)).T
    rhs = torch.tensor([1.0, -1.0], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="residual"):
        linear_solve(index, rhs.new_ones(4), rhs, backend="gmres")


def test_invalid_coo():
    a, index, values = _saddle()
    with pytest.raises(ValueError, match="Unknown"):
        linear_solve(index, values, a[0], backend="invalid")
    with pytest.raises(ValueError, match="index"):
        linear_solve(index - 1, values, a[0], backend="torch")
    with pytest.raises(TypeError, match="float64"):
        linear_solve(index, values.float(), a[0], backend="gmres")
    with pytest.raises(ValueError, match="Nonfinite"):
        linear_solve(index, values * torch.nan, a[0], backend="gmres")
    with pytest.raises(ValueError, match="COO"):
        linear_solve(index, values[:-1], a[0], backend="torch")
    with pytest.raises(RuntimeError, match="free row"):
        linear_solve(index, values * 0, a[0], backend="gmres")


def _channel(device, backend):
    params = torch.tensor([1.0, 0.1, 2.0], dtype=torch.float64, device=device, requires_grad=True)
    speed, viscosity, length = params.unbind()
    mesh = box_mesh((4, 2), (length, 1.0), device=device)
    x, y = mesh.coordinates.T
    profile = torch.stack((4 * speed * y * (1 - y), torch.zeros_like(y)), dim=1)
    fixed = mesh.lower.any(1) | mesh.upper[:, 1]
    bc = torch.where(fixed[:, None], profile, torch.full_like(profile, torch.nan))
    flow = solve(mesh.coordinates, mesh.cells, bc, viscosity, backend=backend, tol=1e-11)
    assert flow.backend == backend
    torch.testing.assert_close(flow.velocity, profile, atol=1e-9, rtol=0)
    expected_p = 8 * speed * viscosity * (length - x[flow.pressure_nodes])
    torch.testing.assert_close(flow.pressure, expected_p, atol=1e-9, rtol=0)
    (grad,) = torch.autograd.grad(flow.pressure[0] - flow.pressure[-1], params)
    torch.testing.assert_close(grad, params.new_tensor([1.6, 16.0, 0.8]), atol=1e-8, rtol=0)
    assert flow.state.device == grad.device == params.device
    return flow.state.detach().cpu(), grad.cpu()


@pytest.mark.parametrize("backend", ["torch", "scipy", "gmres"])
def test_channel_state_and_adjoint(backend):
    if backend == "scipy":
        pytest.importorskip("scipy")
    _channel("cpu", backend)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for cross-device parity")
@pytest.mark.parametrize("backend", ["torch", "gmres"])
def test_cuda_state_and_adjoint(backend):
    cpu = _channel("cpu", backend)
    gpu = _channel("cuda", backend)
    torch.testing.assert_close(cpu, gpu, atol=1e-8, rtol=0)
    a, index, values = _saddle()
    with pytest.raises(ValueError, match="CPU"):
        linear_solve(index.cuda(), values.cuda(), a[0].cuda(), backend="scipy")
