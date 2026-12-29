import math

import pytest
import torch

from tensorfem.neo_hookean_domain import neo_hookean_rank_one_margin
from tensorfem.neo_hookean_tangent import neo_hookean_material_tangent


@pytest.mark.parametrize("nu", [-0.4, -0.2, 0.0, 0.3, 0.45])
def test_batched_witness(nu):
    d = torch.float64
    rotation = torch.tensor([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]], dtype=d)
    compression = torch.diag(torch.tensor([0.05, 1, 1], dtype=d))
    f = torch.stack([torch.eye(3, dtype=d), compression,
                     torch.diag(torch.tensor([10., 1, 1], dtype=d)),
                     torch.tensor([[1., 3, 0], [0, 1, 0], [0, 0, 1]], dtype=d),
                     torch.diag(torch.tensor([0.05, 20, 1], dtype=d)),
                     rotation @ compression,
                     rotation @ torch.diag(torch.tensor([0.1, 4, 2], dtype=d)) @ rotation.T,
                     3 * torch.eye(3, dtype=d)])
    margin, a, n = neo_hookean_rank_one_margin(f, 1000., nu)
    perturbation = a[..., :, None] * n[..., None, :]
    for backend in ("analytic", "ad_batch"):
        tangent = neo_hookean_material_tangent(f, 1000., nu, backend=backend)
        q = torch.einsum("bij,bijkl,bkl->b", perturbation, tangent, perturbation)
        torch.testing.assert_close(margin, q, rtol=1e-10, atol=1e-8)
    torch.testing.assert_close(a.norm(dim=-1), torch.ones(8, dtype=d))
    torch.testing.assert_close(n.norm(dim=-1), torch.ones(8, dtype=d))
    torch.testing.assert_close(margin[1], margin[5])
    assert margin[0] > 0
    if nu == -0.2:
        assert margin[1] < 0
    if nu == 0.45:
        assert margin[2] < 0 and margin[7] < 0
    # Independent energy derivative along the returned direction, via AD of det.
    t = torch.zeros(8, dtype=d, requires_grad=True)
    z = f + t[:, None, None] * perturbation
    mu = 1000. / (2 * (1 + nu))
    lam = 1000. * nu / ((1 + nu) * (1 - 2 * nu))
    logj = torch.linalg.det(z).log()
    energy = mu / 2 * (z.square().sum((-2, -1)) - 3) - mu * logj + lam / 2 * logj.square()
    grad, = torch.autograd.grad(energy.sum(), t, create_graph=True)
    curvature, = torch.autograd.grad(grad.sum(), t)
    torch.testing.assert_close(margin, curvature, rtol=1e-10, atol=1e-8)


@pytest.mark.parametrize("f", [torch.zeros(3, 3), torch.diag(torch.tensor([-1., 1, 1])),
                                torch.full((3, 3), float("nan")), torch.eye(2)])
def test_invalid_deformation(f):
    with pytest.raises(ValueError):
        neo_hookean_rank_one_margin(f, 1000., 0.3)


@pytest.mark.parametrize("young,nu", [(math.inf, 0.3), (0., 0.3), (1., 0.5), (1., -1.)])
def test_invalid_material(young, nu):
    with pytest.raises(ValueError):
        neo_hookean_rank_one_margin(torch.eye(3), young, nu)


def test_float32_and_single_point():
    f = torch.eye(3, dtype=torch.float32, requires_grad=True)
    m, a, n = neo_hookean_rank_one_margin(f, 1000., 0.3)
    assert m.shape == () and a.shape == n.shape == (3,)
    assert m.dtype == torch.float32 and not m.requires_grad
    torch.testing.assert_close(m, torch.tensor(1000. / 2.6))
