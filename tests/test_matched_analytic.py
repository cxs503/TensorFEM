import numpy as np
import pytest
import torch

from tensorfem.beam_large_deflection import solve_corotational_beam
from tensorfem.finite_strain_elasticity import (
    assemble_finite_tet4, solve_finite_elastic_path,
)
from examples.adnum_matched_cases import affine_tet_case, beam_checks, oracle, tet_checks


def test_beam_independent_tangent_and_fd_sweep():
    got = beam_checks()
    assert max(got[k] for k in ('energy', 'force', 'tangent')) < 1e-12
    assert min(v for _, v in got['fd']) < 1e-6


@pytest.mark.parametrize('load', [.25, 1.])
def test_beam_analytic_is_no_ad_and_matches_elastica(load, monkeypatch):
    kw = dict(n_elements=8, ea=1e4, ei=1., tip_force=load, load_steps=6)
    ad = solve_corotational_beam(**kw, derivative_backend='reverse')
    def forbidden(*args, **kwargs):
        raise AssertionError('analytic path called AD')
    monkeypatch.setattr(torch.func, 'jacrev', forbidden)
    monkeypatch.setattr(torch.autograd.functional, 'jacobian', forbidden)
    with torch.no_grad():
        an = solve_corotational_beam(**kw, derivative_backend='analytic')
    assert an.converged and ad.converged
    np.testing.assert_allclose(an.displacement, ad.displacement, rtol=1e-9, atol=1e-9)
    assert abs(an.tip_y-oracle(load))/abs(oracle(load)) < .02


@pytest.mark.parametrize('name', ['tension', 'shear', 'compression_shear'])
def test_tet_analytic_tangent_and_independent_traction(name):
    model, load, exact, _ = affine_tet_case(1, name)
    check = tet_checks(model, exact, load)
    assert max(check[k] for k in ('force', 'tangent', 'surface_traction')) < 1e-12
    assert min(v for _,v in check['fd']) < 1e-6


@pytest.mark.parametrize('name', ['tension', 'shear'])
def test_tet_solver_no_ad_and_manufactured_solution(name, monkeypatch):
    model, load, exact, J = affine_tet_case(1, name)
    ad = solve_finite_elastic_path(model, load, [1.], derivative_backend='ad')[0]
    def forbidden(*args, **kwargs):
        raise AssertionError('analytic path called AD')
    monkeypatch.setattr(torch.autograd.functional, 'jacobian', forbidden)
    with torch.no_grad():
        an = solve_finite_elastic_path(model, load, [1.], derivative_backend='analytic')[0]
    assert an.load_factor == ad.load_factor == 1.
    torch.testing.assert_close(an.displacement, ad.displacement, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(an.displacement, exact, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(an.jacobian, torch.full_like(an.jacobian,J), atol=1e-8, rtol=1e-8)


def test_tet_invalid_backend_fails_closed():
    model, load, exact, _ = affine_tet_case(1,'tension')
    with pytest.raises(ValueError):
        assemble_finite_tet4(model,exact,derivative_backend='typo')
    with pytest.raises(ValueError):
        solve_finite_elastic_path(model,load,[1.],derivative_backend='typo')
