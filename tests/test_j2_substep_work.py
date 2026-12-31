"""Real Q4 load-control checks for plastic work across successful bisections."""
import pytest
import torch
from tensorfem.j2_plane_stress import J2PlaneStressMaterial, MembraneState, make_problem, _advance


def case(backend, budget, sigma, depth=5):
    nodes = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
    fixed = torch.tensor([0, 4, 1])
    p = make_problem(nodes, [[0, 1, 3, 2]], 1., J2PlaneStressMaterial(1000., .3, 2., 100.), fixed)
    state = MembraneState.virgin(p.n_gauss)
    before = state.clone()
    u = torch.zeros(p.n_dofs, dtype=torch.float64)
    f = torch.zeros_like(u)
    f[[2, 6]] = sigma / 2
    v, r, ok, count = _advance(p, state, u, fixed, u[fixed], torch.zeros_like(f), f,
                              1e-11, budget, max_depth=depth, derivative_backend=backend)
    assert torch.equal(u, torch.zeros_like(u))
    for key in ('alpha', 'plastic_strain', 'eps_zz'):
        assert torch.equal(getattr(state, key), getattr(before, key))
    return p, v, r, ok, count


@pytest.mark.parametrize('backend,budget,sigma', [('analytic', 4, 3.), ('analytic', 5, 3.), ('ad', 40, 3.), ('analytic', 4, -3.)])
def test_successful_increment_work(backend, budget, sigma):
    p, v, r, ok, count = case(backend, budget, sigma)
    assert ok
    if budget == 4:
        assert count > 1  # splitting occurred; count is not the leaf count
    a = (abs(sigma) - 2.) / 100.
    expected = 2. * a + 50. * a * a
    work = float((r.dWp * p.kinematics.weight).sum())
    print(dict(backend=backend, budget=budget, sigma=sigma, count=count, work=work,
               expected=expected, residual=r.residual_norm, ux=float(v[2])))
    assert abs(work - expected) < 1e-9
    torch.testing.assert_close(r.state.alpha, torch.full_like(r.state.alpha, a), atol=1e-9, rtol=1e-8)
    assert abs(float(v[2]) - (sigma / 1000. + (a if sigma > 0 else -a))) < 1e-9
    assert r.residual_norm <= 1e-11


@pytest.mark.parametrize('backend', ['analytic', 'ad'])
def test_failed_increment_keeps_input_state(backend):
    _, _, r, ok, _ = case(backend, 0, 3., depth=0)
    assert not ok and not r.converged
    assert r.residual_norm > 1e-11
