import pytest
import torch

from tensorfem.layered_shell4_plasticity import LayeredShell4Model, LayeredShell4State, element_response


@pytest.mark.parametrize("angle", [0., 0.7])
def test_inclined_plane_generates_membrane_stress_and_consistent_virtual_work(angle):
    # A skew planform exercises the physical shape-gradient transformation.
    nodes = torch.tensor([[0., 0., 0.], [2., 0., 0.], [2.5, 1., 0.], [.5, 1., 0.]],
                         dtype=torch.float64)
    theta = nodes.new_tensor(angle)
    rotation = torch.eye(3, dtype=nodes.dtype)
    rotation[1:, 1:] = torch.stack((torch.stack((theta.cos(), -theta.sin())),
                                    torch.stack((theta.sin(), theta.cos()))))
    model = LayeredShell4Model(nodes=nodes @ rotation.T, elements=torch.tensor([[0, 1, 2, 3]]),
                               young=210e9, poisson=.3, thickness=.02, yield_stress=355e6,
                               hardening=1e9, layers=3, exact_thickness=True)
    state = LayeredShell4State.virgin(model).points[0]
    q = nodes.new_zeros(24)
    sx, sy = .03, -.02
    q[2::6] = nodes[:, 0] * sx + nodes[:, 1] * sy
    q[3::6], q[4::6] = sy, -sx
    q = (q.reshape(-1, 3) @ rotation.T).reshape(-1)
    force, tangent, stress, _ = element_response(model, 0, q, state, geometric=True)
    ex, ey = .5*sx*sx, .5*sy*sy
    c = model.young / (1-model.poisson**2)
    expected = nodes.new_tensor([c*(ex+.3*ey), c*(ey+.3*ex), model.young*sx*sy/2.6])
    torch.testing.assert_close(stress, expected.expand_as(stress))
    # Membrane strain is quadratic along the imposed direction; directional
    # virtual work is twice stress:strain times the plate volume.
    expected_work = 2 * (expected @ nodes.new_tensor([ex, ey, sx*sy])) * 2 * .02
    assert float(force @ q) == pytest.approx(float(expected_work), rel=1e-10)
    direction = torch.linspace(-.3, .5, 24, dtype=nodes.dtype)
    delta = 1.e-7 * direction
    def residual(u):
        return element_response(model, 0, u, state, compute_tangent=False, geometric=True)[0]
    approx = (residual(q+delta)-residual(q-delta)) / 2.e-7
    torch.testing.assert_close(tangent @ direction, approx, rtol=1e-7, atol=0.02)


@pytest.mark.parametrize("gauss_thickness", [False, True])
def test_plastic_membrane_tangent_matches_a_perturbed_residual(gauss_thickness):
    nodes = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                         dtype=torch.float64)
    model = LayeredShell4Model(nodes=nodes, elements=torch.tensor([[0, 1, 2, 3]]),
                               young=210e9, poisson=.3, thickness=.02, yield_stress=355e6,
                               hardening=2e9, layers=3, gauss_thickness=gauss_thickness)
    state = LayeredShell4State.virgin(model).points[0]
    q = nodes.new_zeros(24)
    q[2::6] = .1 * nodes[:, 0] - .04 * nodes[:, 1]
    q[3::6], q[4::6] = -.04, -.1
    q[4::6] += .05 * nodes[:, 0]
    _, tangent, _, updated = element_response(model, 0, q, state, geometric=True)
    assert min(point.alpha.item() for gauss in updated for point in gauss) > 0.
    direction = torch.linspace(-.3, .5, 24, dtype=nodes.dtype)
    delta = direction * 1e-7
    left = element_response(model, 0, q-delta, state, compute_tangent=False, geometric=True)[0]
    right = element_response(model, 0, q+delta, state, compute_tangent=False, geometric=True)[0]
    torch.testing.assert_close(tangent @ direction, (right-left)/2e-7, rtol=3e-6, atol=0.1)
