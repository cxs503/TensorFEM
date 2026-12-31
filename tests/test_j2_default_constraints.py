"""Direct solve_step must honor the problem's fixed DOFs by default."""
import pytest
import torch

from tensorfem.j2_plane_stress import (
    J2PlaneStressMaterial, MembraneState, make_problem, solve_step,
)


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_default_constraints_uniaxial_patch(n, sigma):
    nodes = torch.tensor([(i/n,j/n) for j in range(n+1) for i in range(n+1)], dtype=torch.float64)
    elements = [[j*(n+1)+i,j*(n+1)+i+1,(j+1)*(n+1)+i+1,(j+1)*(n+1)+i] for j in range(n) for i in range(n)]
    left = torch.where(nodes[:,0] == 0)[0]
    right = torch.where(nodes[:,0] == 1)[0]
    fixed = torch.cat((2*left, torch.tensor([1])))
    mat = J2PlaneStressMaterial(1000., .3, 2., 100.)
    p = make_problem(nodes, elements, 1., mat, fixed)
    state = MembraneState.virgin(p.n_gauss)
    u0 = torch.zeros(p.n_dofs, dtype=torch.float64)
    force = torch.zeros_like(u0)
    force[2*right] = sigma/n
    force[2*right[[0,-1]]] *= .5
    alpha = max(0., (sigma-2.)/100.)
    expected = torch.stack(((sigma/1000.+alpha)*nodes[:,0], (-.3*sigma/1000.-alpha/2)*nodes[:,1]), dim=1).flatten()
    u, response, ok = solve_step(p, state, u0, fext=force)
    ue, re, oke = solve_step(p, state, u0, prescribed=fixed, values=u0[fixed], fext=force)
    assert ok and oke
    torch.testing.assert_close(u, expected, atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(u, ue, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(response.state.alpha, torch.full_like(state.alpha, alpha), atol=1e-9, rtol=1e-8)
    assert response.residual_norm <= 1e-11
    assert torch.count_nonzero(state.alpha) == 0
