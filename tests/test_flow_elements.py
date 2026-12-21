"""Analytic and independent derivative checks for the mixed flow elements."""

import pytest
import torch

from tensorfem.flow.elements import local_system


def _box(dim, n=3):
    axis = torch.linspace(-1, 1, n, dtype=torch.float64)
    grid = torch.cartesian_prod(*([axis] * dim)).flip(1)
    transform = grid.new_tensor([[0.8, 0.1, 0.1], [0.3, 1.1, 0.1], [-0.2, 0.3, 1.4]])[:dim, :dim]
    # Two different cells, rotated/skewed and translated, with different volumes.
    x = torch.stack((grid @ transform, 0.5 * grid @ transform + 2.0))
    return x, torch.linalg.det(transform) * grid.new_tensor([2.0**dim, 1.0])


@pytest.mark.parametrize("dim", [2, 3])
def test_affine_moving_grid_exact_momentum_and_divergence(dim):
    """Linear spatial fields are exact even under a prescribed ALE velocity."""
    x, volume = _box(dim)
    corners, _ = _box(dim, 2)
    gradient = x.new_tensor([[1.0, 0.4, -0.5], [0.1, 0.2, 0.5], [0.3, -0.9, 0.2]])[:dim, :dim]
    dt = 0.1
    motion = 0.4 * x - 0.1
    u = x @ gradient
    old = (x - dt * motion) @ gradient
    # At fixed spatial position this field is steady. The time derivative at
    # fixed mesh node cancels the correction to the advection velocity.
    p = corners[..., 0]
    force = u @ gradient
    force[..., 0] += 1.0
    moving, _ = local_system(x, u, p, 0.12, force=force, previous=old, dt=dt, mesh_velocity=motion)
    steady, _ = local_system(x, u, p, 0.12, force=force, nquad=4)
    torch.testing.assert_close(moving, steady, atol=5e-14, rtol=1e-13)
    # Only interior velocity tests vanish because boundary traction is nonzero.
    rows = moving[:, : dim * 3**dim].reshape(2, dim, 3**dim)
    assert rows[:, :, 3**dim // 2].abs().max() < 5e-14
    div = volume * gradient.trace() / 2**dim
    torch.testing.assert_close(moving[:, -(2**dim) :], div[:, None].expand(-1, 2**dim))


@pytest.mark.parametrize("dim", [2, 3])
def test_quadratic_pressure_driven_patch(dim):
    """Unit viscosity, u_x=1-y², pressure gradient −2 e_x."""
    x, _ = _box(dim)
    corners, _ = _box(dim, 2)
    u = torch.zeros_like(x)
    u[..., 0] = 1 - x[..., 1].square()
    p = -2 * corners[..., 0]
    r, _ = local_system(x, u, p, 1.0)
    rows = r[:, : dim * 3**dim].reshape(2, dim, 3**dim)
    assert rows[:, :, 3**dim // 2].abs().max() < 1e-13
    assert r[:, -(2**dim) :].abs().max() < 1e-13


@pytest.mark.parametrize("dim", [2, 3])
def test_exact_newton_jacobian_and_input_derivatives(dim):
    """Autograd differentiates the residual independently of the Newton tangent."""
    gen = torch.Generator().manual_seed(77 + dim)
    x, _ = _box(dim)
    x[:, 3**dim // 2, 0] += 0.029
    state = torch.randn((2, dim * 3**dim + 2**dim), generator=gen, dtype=x.dtype)
    force, previous, mesh = torch.randn((3, *x.shape), generator=gen, dtype=x.dtype)
    args = tuple(
        z.requires_grad_()
        for z in (x, state, force, previous, mesh, x.new_tensor(0.013), x.new_tensor(0.7))
    )

    def system(x, state, force, previous, mesh, nu, dt, jacobian=False):
        split = dim * 3**dim
        u = state[:, :split].reshape(2, dim, -1).transpose(1, 2)
        return local_system(
            x,
            u,
            state[:, split:],
            nu,
            previous=previous,
            dt=dt,
            force=force,
            mesh_velocity=mesh,
            jacobian=jacobian,
        )

    residual, newton = system(*args, jacobian=True)
    plain, tangent = system(*args)
    assert tangent is None
    torch.testing.assert_close(residual, plain)
    # All columns in each local Jacobian via batched differentiation of summed outputs.
    exact = torch.autograd.functional.jacobian(
        lambda z: system(x, z, *args[2:])[0].sum(0), state, vectorize=True
    )
    torch.testing.assert_close(newton, exact.transpose(0, 1), rtol=1e-12, atol=1e-13)
    assert torch.autograd.gradcheck(lambda *a: system(*a)[0], args, fast_mode=True)


@pytest.mark.parametrize("dim", [2, 3])
def test_reject_nonphysical_geometry_and_incomplete_time_step(dim):
    x, _ = _box(dim)
    p = x.new_zeros((2, 2**dim))
    for factor in (-1.0, 0.0, float("nan")):
        broken = x.clone()
        broken[1, :, 0] *= factor
        with pytest.raises(ValueError, match="Jacobian determinant in batch cell 1"):
            local_system(broken, x, p, 0.1)
    with pytest.raises(ValueError, match="previous"):
        local_system(x, x, p, 0.1, dt=0.01)
    with pytest.raises(ValueError, match="Gauss"):
        local_system(x, x, p, 0.1, nquad=2)
