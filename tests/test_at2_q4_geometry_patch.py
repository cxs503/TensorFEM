"""AT2 physical-coordinate patch tests on non-axis-aligned Q4 meshes."""
import numpy as np
import pytest
import torch

from tensorfem.phase_field_fracture import PhaseFieldProblem


@pytest.mark.parametrize("points", [
    [[0,0],[2,0],[2,1],[0,1]],
    [[0,0],[2,0],[2.5,1],[.5,1]],
    [[0,0],[2,0],[2.6,1.1],[-.2,.8]],
    [[0,0],[0,2],[-1,2],[-1,0]],
])
def test_at2_q4_affine_physical_fields(points):
    nodes = np.array(points, dtype=np.float64)
    problem = PhaseFieldProblem(nodes, np.array([[0,1,2,3]]),
                                E=1000., nu=.3, Gc=.5, l=.1)
    coords = torch.tensor(nodes, dtype=torch.float64)
    patch = torch.einsum("ki,mgkj->mgij", coords, problem._dndx)
    torch.testing.assert_close(patch, torch.eye(2,dtype=torch.float64).expand_as(patch),
                               atol=1e-12, rtol=0.)
    u = nodes @ np.array([[.02,-.01],[.03,.04]]).T
    strain = problem.strain(u.ravel())
    expected = torch.tensor([.02,.04,.02], dtype=torch.float64).expand_as(strain)
    torch.testing.assert_close(strain, expected, atol=1e-12, rtol=0.)
    d = .2 + nodes @ np.array([.1,.03])
    grad = problem.damage_gradient(d)
    expected_grad = torch.tensor([.1,.03],dtype=torch.float64).expand_as(grad)
    torch.testing.assert_close(grad, expected_grad, atol=1e-12, rtol=0.)
