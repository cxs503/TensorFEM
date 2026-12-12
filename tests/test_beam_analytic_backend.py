import numpy as np
from tensorfem.beam_large_deflection import (
    analytic_element_response, _batch_element_derivatives, solve_corotational_beam,
)


def test_analytic_element_matches_ad_and_fd():
    rng = np.random.default_rng(42)
    q = rng.normal(0, .05, (32, 6))
    nodes = np.tile([0., 0., 1., 0.], (32, 1))
    lengths = np.ones(32)
    f, k = analytic_element_response(nodes, q, 1e4, 1., lengths)
    g, h = _batch_element_derivatives(nodes, q, 1e4, 1., lengths,
                                     derivative_backend="reverse")
    np.testing.assert_allclose(f, g, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(k, h, rtol=1e-11, atol=1e-10)
    v = rng.normal(size=q.shape)
    fp = analytic_element_response(nodes, q+1e-6*v, 1e4, 1., lengths)[0]
    fm = analytic_element_response(nodes, q-1e-6*v, 1e4, 1., lengths)[0]
    np.testing.assert_allclose((fp-fm)/2e-6, np.einsum("nij,nj->ni", k, v),
                               rtol=1e-7, atol=1e-5)


def test_analytic_solver_matches_ad():
    kw = dict(n_elements=8, ea=1e4, tip_force=1., load_steps=6)
    a = solve_corotational_beam(**kw, derivative_backend="analytic")
    b = solve_corotational_beam(**kw, derivative_backend="reverse")
    assert a.converged and b.converged
    np.testing.assert_allclose(a.displacement, b.displacement, atol=1e-9, rtol=1e-9)
    assert abs(a.tip_y-.3017207738)/.3017207738 < .02
