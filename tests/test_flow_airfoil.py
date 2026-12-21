"""Planar mixed-flow checks for a complete lifting section."""

import math
from collections import Counter

import pytest
import torch

from tensorfem.flow.airfoil import naca00xx_mesh, solve_airfoil


def test_closed_grid_no_internal_boundaries_or_split_wake():
    # Every edge except those on the foil and external box must have two
    # neighbours sharing the midside node, including along the rotated wake.
    m = naca00xx_mesh(angle=0.08, resolution=2)
    assert m.minimum_jacobian_bound > 0
    assert m.coordinates.shape[0] == torch.unique(m.cells).numel()
    edge_map = Counter()
    for q in m.cells.tolist():
        for i, j, k in ((0, 1, 2), (2, 5, 8), (8, 7, 6), (6, 3, 0)):
            edge_map[(min(q[i], q[k]), q[j], max(q[i], q[k]))] += 1
    assert set(edge_map.values()) == {1, 2}
    rim = {node for edge, c in edge_map.items() if c == 1 for node in edge}
    assert rim == set(torch.cat((m.wall, m.inlet, m.outlet, m.slip)).tolist())
    assert len(m.wall) == len(set(m.wall.tolist()))
    vertex_count = torch.unique(m.cells[:, [0, 2, 6, 8]]).numel()
    assert vertex_count - len(edge_map) + len(m.cells) == 0
    # Quadratic chart on the section. Integrate x dy by two-point Gauss
    # quadrature. Compare with the exact area of the closed profile.
    contour = torch.cat((m.wall, m.wall[:1]))
    boundary = m.coordinates[contour.unfold(0, 3, 2)]
    area = 0.0
    for q in (-1 / math.sqrt(3.0), 1 / math.sqrt(3.0)):
        shape = boundary.new_tensor([0.5 * q * (q - 1.0), 1.0 - q * q, 0.5 * q * (q + 1.0)])
        grad = boundary.new_tensor([q - 0.5, -2 * q, q + 0.5])
        area -= (boundary[:, :, 0] @ shape) @ (boundary[:, :, 1] @ grad)
    exact = 1.2 * (0.2969 * 2 / 3 - 0.126 / 2 - 0.3516 / 3 + 0.2843 / 4 - 0.1036 / 5)
    assert abs(float(area) / exact - 1) < 0.001


def test_mesh_rejects_bad_design():
    for kw in (
        dict(thickness=0.0),
        dict(thickness=complex(0.1, 0.2)),
        dict(angle=float("nan")),
        dict(resolution=0),
        dict(extent=0.5),
    ):
        with pytest.raises(ValueError):
            naca00xx_mesh(**kw)
    with pytest.raises(ValueError, match="Jacobian"):
        naca00xx_mesh(angle=1.1, resolution=1)
    with pytest.raises(ValueError, match="continuation"):
        solve_airfoil(200.0, continuation=(2.0, 4.0))


def test_incidence_reflection_and_mass():
    angle = math.radians(3)
    args = dict(reynolds=180.0, resolution=1, backend="torch", continuation=())
    positive = solve_airfoil(angle=angle, **args)
    negative = solve_airfoil(angle=-angle, **args)
    assert float(positive.cd) > 0 and float(positive.cl) > 0
    torch.testing.assert_close(positive.cd, negative.cd, rtol=2.0e-8, atol=5e-11)
    torch.testing.assert_close(positive.cl, -negative.cl, rtol=2.0e-8, atol=5e-11)
    for result in (positive, negative):
        assert abs(float(result.flux_error)) < 2.0e-9
        assert result.flow.residual < 1e-10
        assert torch.isfinite(result.flow.pressure).all()
        assert float(result.flow.velocity[result.mesh.wall].abs().max()) < 1.0e-13


def test_adjoint_at_nonbaseline_shape_and_angle():
    # The scalar objective deliberately contains both Cartesian reactions.
    params = torch.tensor([0.137, 0.036, 180.0], dtype=torch.float64, requires_grad=True)

    def objective(v):
        sol = solve_airfoil(v[2], v[0], v[1], resolution=1, continuation=(), tol=1e-12)
        return sol.cd + 0.3 * sol.cl

    (ad,) = torch.autograd.grad(objective(params), params)
    x = params.detach()
    assert torch.isfinite(ad).all()
    for i, h in enumerate([1.0e-5, 1.0e-5, 0.01]):
        delta = torch.zeros_like(x)
        delta[i] = h
        fd = (objective(x + delta) - objective(x - delta)) / (2 * h)
        torch.testing.assert_close(ad[i], fd, rtol=3.0e-6, atol=5.0e-10)


def test_zero_angle_drag_scale_and_reflection_parity():
    pytest.importorskip("scipy")
    # The finite box and closed trailing edge can shift the value. This
    # guards only the force scale reported by Kurtulus (2015), Fig. 7.
    alpha = torch.zeros((), dtype=torch.float64, requires_grad=True)
    s = solve_airfoil(1000, angle=alpha, resolution=2, extent=4.0, backend="scipy")
    assert abs(s.cd.item() - 0.12) < 0.012
    assert abs(s.cl.item()) < 1.0e-9
    (dcd,) = torch.autograd.grad(s.cd, alpha)
    assert abs(dcd.item()) < 1.0e-8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_section_cuda_dense_loads_and_adjoint():
    def run(device):
        x = torch.tensor([0.115, 0.04], dtype=torch.float64, device=device, requires_grad=True)
        s = solve_airfoil(180, x[0], x[1], resolution=1, backend="torch", continuation=())
        (grad,) = torch.autograd.grad(s.cd + 0.3 * s.cl, x)
        assert s.flow.state.device == x.device == grad.device
        return torch.cat((torch.stack((s.cd, s.cl)).detach(), grad)).cpu()

    torch.testing.assert_close(run("cuda"), run("cpu"), rtol=1e-7, atol=1e-9)
