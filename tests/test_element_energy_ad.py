import pytest
import torch
from torch.func import jacrev, vmap

from tensorfem.element_energy_ad import element_energy_response


def quartic(q, k):
    d = q[1] - q[0]
    return k * (d.square() / 2 + d.pow(4) / 4)


@pytest.mark.parametrize("mode", ["reverse", "forward"])
@pytest.mark.parametrize("chunk_size", [None, 1, 3])
def test_exact_material_tangent(mode, chunk_size):
    q = torch.linspace(-1, 2, 10, dtype=torch.float64).reshape(5, 2)
    k = torch.arange(1, 6, dtype=q.dtype)
    energy, force, stiffness = element_energy_response(
        quartic, q, k, mode=mode, chunk_size=chunk_size
    )
    d = q[:, 1] - q[:, 0]
    s = k * (d + d**3)
    expected = k * (1 + 3 * d**2)
    torch.testing.assert_close(energy, k * (d**2 / 2 + d**4 / 4))
    torch.testing.assert_close(force, torch.stack((-s, s), dim=1))
    torch.testing.assert_close(stiffness, expected[:, None, None] * q.new_tensor([[1, -1], [-1, 1]]))
    torch.testing.assert_close(force.sum(1), torch.zeros_like(s))


def test_force_only_and_independent_elements():
    q = torch.randn(4, 2, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    k = torch.ones(4, dtype=q.dtype)
    e, f, h = element_energy_response(quartic, q, k, tangent=False)
    assert h is None
    e2, f2, _ = element_energy_response(quartic, q, k)
    torch.testing.assert_close(e, e2)
    torch.testing.assert_close(f, f2)
    q2 = q.clone()
    q2[0, 0] += 0.25
    e3, f3, _ = element_energy_response(quartic, q2, k)
    torch.testing.assert_close(e[1:], e3[1:])
    torch.testing.assert_close(f[1:], f3[1:])


def test_coupled_energy_hessian_and_directional_difference():
    def energy(q, k):
        return (k * q.square()).sum() / 2 + torch.sin(q.sum()) + (q[0]*q[1])**2

    q = torch.randn(6, 3, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    k = torch.ones_like(q)
    direction = torch.cos(q)
    for mode in ("reverse", "forward"):
        _, f, h = element_energy_response(energy, q, k, mode=mode)
        torch.testing.assert_close(f, vmap(jacrev(energy))(q, k), atol=1e-12, rtol=1e-12)
        _, fp, _ = element_energy_response(energy, q+1e-5*direction, k, tangent=False)
        _, fm, _ = element_energy_response(energy, q-1e-5*direction, k, tangent=False)
        torch.testing.assert_close((h@direction[..., None]).squeeze(-1), (fp-fm)/2e-5,
                                   atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(h, h.transpose(1, 2), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("kwargs", [{"mode": "unknown"}, {"chunk_size": 0}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        element_energy_response(quartic, torch.ones(2, 2), torch.ones(2), **kwargs)


def test_invalid_batch():
    with pytest.raises(ValueError):
        element_energy_response(quartic, torch.ones(2, 2), torch.ones(3))
