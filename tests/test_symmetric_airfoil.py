"""CPU checks for externally supplied closed sections and their drag derivatives."""

import pytest
import torch

from benchmarks.symmetric_airfoil import measure, read_profile
from tensorfem.flow.airfoil import (
    naca00xx_mesh,
    solve_symmetric_airfoil,
    symmetric_airfoil_mesh,
)


def test_profile_agrees_with_analytic_grid():
    def section(x):
        return 0.6 * (0.2969 * x.sqrt() - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)

    expected = naca00xx_mesh(0.12, angle=0.04, resolution=2)
    actual = symmetric_airfoil_mesh(section, angle=0.04, resolution=2)
    torch.testing.assert_close(actual.cells, expected.cells)
    torch.testing.assert_close(actual.wall, expected.wall)
    torch.testing.assert_close(actual.coordinates, expected.coordinates, rtol=0, atol=1e-14)


def test_invalid_heights_rejected_before_solving():
    for section in (
        lambda x: x[1:],
        lambda x: torch.full_like(x, torch.nan),
        lambda x: x,
        lambda x: x * (x - 1.0),
        lambda x: x * (1.0 - x),
        lambda x: x.float(),
    ):
        with pytest.raises(ValueError):
            symmetric_airfoil_mesh(section)

    def hollow(x):
        y = 0.12 * x.sqrt() * (1 - x)
        y[3] = 1e-9
        return y

    with pytest.raises(ValueError, match="positive interior"):
        symmetric_airfoil_mesh(hollow)


def test_shape_parameter_adjoint_vs_independent_solves():
    pytest.importorskip("scipy")

    def drag(p):
        return solve_symmetric_airfoil(
            40,
            lambda x: 0.14 * x.sqrt() * (1 - x) * torch.exp(p * (2 * x - 1)),
            backend="scipy",
            resolution=1,
            continuation=(),
            tol=1e-12,
        ).cd

    p = torch.tensor(0.1, requires_grad=True, dtype=torch.float64)
    (adjoint,) = torch.autograd.grad(drag(p), p)
    h = 1e-5
    fd = (drag(p.detach() + h) - drag(p.detach() - h)) / (2 * h)
    assert adjoint.abs() > 1e-5
    torch.testing.assert_close(adjoint, fd, rtol=1e-6, atol=1e-9)


def test_external_csv_tangent_and_mesh_diagnostics():
    pytest.importorskip("scipy")
    data = b"x,y,dy\n0,0,0\n0.01,0.013,-0.01\n0.3,0.05,-0.02\n0.7,0.03,0.01\n1,0,0\n"
    row = measure(data, [1], tangents=["dy"], check=True)["runs"][0]
    assert row["max_abs_gradient_gap"] < 1e-8
    assert abs(row["drag_derivatives"]["dy"]) > 1e-5
    assert 0.5 < row["cd"] < 1.0
    assert abs(row["cl"]) < 1e-9
    assert row["jacobian_lower_bound"] > 0
    assert row["wall_area"] > 0


@pytest.mark.parametrize(
    "raw",
    [
        b"x,y\n0,0\n0.5,0.03\n0.5,0.04\n1,0\n",
        b"x,y\n0,0\n0.5,nan\n1,0\n",
        b"x,y\n0,0\n0.5,0.03\n1,0.01\n",
        b"x,y\n0,0\n0.5,-0.03\n1,0\n",
        b"y,x\n0,0\n0.03,0.5\n0,1\n",
    ],
)
def test_invalid_samples_rejected(raw):
    with pytest.raises(ValueError):
        read_profile(raw)
