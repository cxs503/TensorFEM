"""Analytic uniform-tension patch for nonzero Dirichlet elimination."""
import pytest
import torch
from tensorfem.j2_plane_stress import J2PlaneStressMaterial, make_problem, elastic_solve


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("nu", [.3, .49])
@pytest.mark.parametrize("mode", ["displacement", "force"])
def test_q4_uniform_tension(n, nu, mode):
    E, eps = 210000., .001
    nodes = torch.tensor([(i/n, j/n) for j in range(n+1) for i in range(n+1)], dtype=torch.float64)
    elements = [[k, k+1, k+n+2, k+n+1] for j in range(n) for i in range(n) for k in [j*(n+1)+i]]
    left = torch.arange(0, (n+1)**2, n+1)
    right = left+n
    fixed = torch.cat((2*left, torch.tensor([1])))
    idx = torch.cat((fixed, 2*right))
    values = torch.cat((torch.zeros(fixed.numel(), dtype=nodes.dtype), torch.full((n+1,), eps, dtype=nodes.dtype)))
    problem = make_problem(nodes, elements, 1., J2PlaneStressMaterial(E, nu, 300.), fixed)
    want = torch.stack((eps*nodes[:,0], -nu*eps*nodes[:,1]), dim=1).reshape(-1)
    sigma = torch.tensor([E*eps, 0., 0.], dtype=nodes.dtype)
    load = torch.zeros_like(want)
    constrained = idx if mode == "displacement" else fixed
    if mode == "displacement":
        got = elastic_solve(problem, prescribed=idx, values=values)
    else:
        load[2*right] = E*eps/n
        load[2*right[[0,-1]]] *= .5
        got = elastic_solve(problem, fext=load)
    free = torch.ones_like(want, dtype=torch.bool)
    free[constrained] = False
    assert float(torch.linalg.vector_norm(got["u"]-want)/torch.linalg.vector_norm(want)) < 1e-10
    assert float((got["stress"]-sigma).abs().max()/(E*eps)) < 1e-10
    assert float((got["fint"]-load)[free].abs().max()/(E*eps)) < 1e-10
    assert abs(float(got["fint"][2*right].sum())-E*eps)/(E*eps) < 1e-10
