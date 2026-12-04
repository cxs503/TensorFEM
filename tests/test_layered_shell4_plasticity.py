import pytest
import torch

from tensorfem.layered_shell4_plasticity import (
    LayeredShell4Model, LayeredShell4State, assemble_layered_shell4,
    _elastic_shear_drilling, plane_stress_j2_update, solve_layered_shell4_increment,
    solve_layered_shell4_path,
)

D = torch.float64


def one_element(*, layers=5, residual=None, hardening=1200., exact=False):
    nodes = torch.tensor([[0.,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.]], dtype=D)
    return LayeredShell4Model(nodes, torch.tensor([[0,1,2,3]]), 200000., .3,
                              .1, 250., hardening, layers, residual_stress=residual,
                              exact_thickness=exact)


def test_reduced_shear_invariant_to_normal_translation_on_skew_quad():
    xy = torch.tensor([[0., 0.], [1.25, .125], [1., 1.], [-.25, .875]], dtype=D)
    model = one_element()
    local = torch.arange(24, dtype=D) / 1024
    shifted = local.clone()
    shifted[2::6] += 2**20
    force, tangent = _elastic_shear_drilling(xy, local, model)
    translated, _ = _elastic_shear_drilling(xy, shifted, model)
    torch.testing.assert_close(translated, force, rtol=0, atol=0)
    torch.testing.assert_close(force, tangent @ local)
    jacobian = torch.autograd.functional.jacobian(
        lambda u: _elastic_shear_drilling(xy, u, model)[0], shifted)
    torch.testing.assert_close(jacobian, tangent)


def test_tilted_element_translation_preserves_all_force_and_stress_components():
    from scripts.verify_shell4_rigid_translation import measure

    rows = measure()
    assert any(row["max_equivalent_plastic_strain"] > 0. for row in rows)
    for row in rows:
        assert row["force_abs_N"] == row["moment_abs_Nm"] == row["stress_abs_Pa"] == 0.
        assert row["tangent_relative"] == 0.


def test_plane_stress_material_point_matches_uniaxial_j2_oracle_and_tangent():
    model = one_element()
    state = LayeredShell4State.virgin(model).points[0][0][0]
    target = 310.
    alpha = (target-model.yield_stress)/model.hardening
    strain = torch.tensor([target/model.young+alpha,
                           -model.poisson*target/model.young-alpha/2, 0.], dtype=D)
    stress, tangent, trial = plane_stress_j2_update(strain, model, state)
    assert torch.allclose(stress, torch.tensor([target, 0., 0.], dtype=D), rtol=3e-9, atol=2e-7)
    assert float(trial.alpha) == pytest.approx(alpha, rel=2e-9)
    direction = torch.tensor([.7, -.2, .3], dtype=D)
    h = 2e-7
    plus = plane_stress_j2_update(strain+h*direction, model, state)[0]
    minus = plane_stress_j2_update(strain-h*direction, model, state)[0]
    numerical = (plus-minus)/(2*h)
    assert torch.allclose(tangent@direction, numerical, rtol=2e-4, atol=2e-2)
    assert torch.allclose(tangent, tangent.T, rtol=2e-5, atol=.1)


def test_analytical_elastic_plane_stress_tangent_matches_force_difference():
    model = one_element()
    state = LayeredShell4State.virgin(model).points[0][0][0]
    strain = torch.tensor([2e-4, -1e-4, 3e-5], dtype=D)
    stress, tangent, trial = plane_stress_j2_update(strain, model, state)
    direction = torch.tensor([.7, -.2, .3], dtype=D)
    h = 2e-7
    plus = plane_stress_j2_update(
        strain+h*direction, model, state, tangent=False)[0]
    minus = plane_stress_j2_update(
        strain-h*direction, model, state, tangent=False)[0]
    numerical = (plus-minus)/(2*h)
    assert torch.allclose(tangent@direction, numerical, rtol=2e-10, atol=2e-9)
    assert torch.equal(trial.plastic_strain, state.plastic_strain)
    assert torch.equal(trial.alpha, state.alpha)


def test_pure_membrane_and_pure_bending_reach_independent_layers():
    model = one_element(layers=5)
    state = LayeredShell4State.virgin(model)
    membrane = torch.zeros(model.n_dofs, dtype=D)
    membrane[6] = membrane[12] = .002
    _, _, stress_m, trial_m = assemble_layered_shell4(model, membrane, state)
    assert torch.allclose(stress_m[0,0,:,0], stress_m[0,0,0,0].expand(5), atol=1e-8)
    assert all(float(point.alpha) > 0 for point in trial_m.points[0][0])

    bending = torch.zeros_like(membrane)
    # theta_x = ry = kappa*x gives constant kappa_x.
    bending[6+4] = bending[12+4] = .05
    _, _, stress_b, trial_b = assemble_layered_shell4(model, bending, state)
    sx = stress_b[0,0,:,0]
    assert torch.allclose(sx, -sx.flip(0), rtol=1e-9, atol=1e-8)
    assert abs(float(sx[2])) < 1e-10
    assert float(trial_b.points[0][0][0].alpha) > 0
    assert float(trial_b.points[0][0][2].alpha) == 0


def test_residual_stress_is_a_real_self_equilibrated_initial_material_field():
    residual = torch.zeros((1,4,3,3), dtype=D)
    residual[:,:,:,0] = torch.tensor([80., -160., 80.], dtype=D)
    model = one_element(layers=3, residual=residual)
    state = LayeredShell4State.virgin(model)
    internal, _, stress, _ = assemble_layered_shell4(model, torch.zeros(model.n_dofs, dtype=D), state)
    assert torch.allclose(stress[...,0], residual[...,0], rtol=2e-10, atol=2e-8)
    assert float(torch.linalg.vector_norm(internal)) < 2e-8


def two_element_model(layers=3):
    nodes = torch.tensor([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],
                          [0.,1.,0.],[1.,1.,0.],[2.,1.,0.]], dtype=D)
    elements = torch.tensor([[0,1,4,3],[1,2,5,4]])
    return LayeredShell4Model(nodes, elements, 200000., .3, .1, 250., 1500., layers)


def membrane_constraints(model):
    fixed = []
    for node, xyz in enumerate(model.nodes):
        fixed.extend((6*node+2, 6*node+3, 6*node+4, 6*node+5))
        if float(xyz[0]) == 0.:
            fixed.extend((6*node, 6*node+1))
    return torch.tensor(sorted(set(fixed)))


def test_multi_element_loading_unloading_global_balance_and_history_commit():
    model = two_element_model()
    fixed = membrane_constraints(model)
    force = torch.zeros(model.n_dofs, dtype=D)
    force[6*2] = force[6*5] = 18.
    path = solve_layered_shell4_path(model, force, fixed, [.5, 1., .25, 0.], tolerance=2e-8)
    for step in path:
        free = torch.tensor([i for i in range(model.n_dofs) if i not in set(fixed.tolist())])
        assert float(torch.linalg.vector_norm(step.reaction[free])) < 2e-6
    assert float(path[1].alpha.max()) > 0
    assert torch.allclose(path[-1].alpha, path[1].alpha, atol=1e-11)
    assert float(path[-1].displacement[12]) > 0  # permanent extension after unloading


def test_rejected_increment_cannot_mutate_committed_history():
    model = two_element_model(); state = LayeredShell4State.virgin(model)
    before = tuple(p.plastic_strain.clone() for e in state.points for q in e for p in q)
    with pytest.raises(RuntimeError):
        solve_layered_shell4_increment(model, torch.ones(model.n_dofs, dtype=D), 1.,
                                       membrane_constraints(model), state,
                                       torch.zeros(model.n_dofs, dtype=D), max_iterations=0)
    after = tuple(p.plastic_strain for e in state.points for q in e for p in q)
    assert all(torch.equal(a,b) for a,b in zip(before,after))


def test_layer_count_convergence_for_elastic_bending_resultant():
    values = []
    for layers in (2,4,8,16):
        model = one_element(layers=layers)
        u = torch.zeros(model.n_dofs, dtype=D); u[10] = u[16] = .002
        internal = assemble_layered_shell4(model, u, LayeredShell4State.virgin(model))[0]
        values.append(float(internal[10]+internal[16]))
    exact = values[-1]/(1-1/(4*16**2))
    errors = [abs(v-exact) for v in values]
    assert errors[1] < errors[0] and errors[2] < errors[1]
    assert abs(values[-1]-exact)/abs(exact) < .001


def test_exact_thickness_bending_is_independent_of_the_layer_count():
    """``exact_thickness`` integrates Int z^2 dz = z_c^2 dz + dz^3/12 analytically.

    The mid-point rule alone is short by 1/n^2 of the bending stiffness, so the
    elastic bending resultant of the same section drifts with the layer count.
    With the correction the resultants (and the tangents) of 1, 2, 3, 5 and 9
    layers must be identical to round-off.
    """
    forces, tangents = [], []
    for layers in (1, 2, 3, 5, 9):
        model = one_element(layers=layers, exact=True)
        u = torch.zeros(model.n_dofs, dtype=D); u[10] = u[16] = .002
        internal, tangent, _, _ = assemble_layered_shell4(
            model, u, LayeredShell4State.virgin(model))
        forces.append(internal)
        tangents.append(tangent)
    for force, tangent in zip(forces[1:], tangents[1:]):
        assert torch.allclose(force, forces[0], rtol=1e-10, atol=1e-10)
        assert torch.allclose(tangent, tangents[0], rtol=1e-9, atol=1e-9)
    # the correction itself is the missing energy fraction 1/n^2 of the section:
    # its size must shrink by exactly 1/n^2 between layer counts.
    deltas = {}
    for layers in (3, 9):
        model_exact = one_element(layers=layers, exact=True)
        model_mid = one_element(layers=layers)
        u = torch.zeros(model_exact.n_dofs, dtype=D); u[10] = u[16] = .002
        f_exact = assemble_layered_shell4(model_exact, u, LayeredShell4State.virgin(model_exact))[0]
        f_mid = assemble_layered_shell4(model_mid, u, LayeredShell4State.virgin(model_mid))[0]
        deltas[layers] = float((f_exact - f_mid).abs().sum())
    assert deltas[3] > 0.0
    assert deltas[3] / deltas[9] == pytest.approx(9.0, rel=0.05)   # (1/3^2)/(1/9^2) = 9


def test_gauss_thickness_committed_plastic_bending_replays_same_reaction():
    from dataclasses import replace

    model = replace(one_element(layers=4), gauss_thickness=True)
    u = model.nodes.new_zeros((4, 6))
    u[:, 4] = .08 * model.nodes[:, 0]
    u[:, 3] = -.08 * model.nodes[:, 1]
    state = LayeredShell4State.virgin(model)
    force, _, _, state = assemble_layered_shell4(model, u.flatten(), state)
    assert any(float(point.alpha) > 0 for point in state.points[0][0])
    replay, _, _, _ = assemble_layered_shell4(model, u.flatten(), state)
    torch.testing.assert_close(replay, force, atol=1e-9, rtol=1e-11)


def test_sparse_tangent_matches_dense_assembly_and_plastic_unloading():
    pytest.importorskip("scipy.sparse.linalg")
    model = two_element_model()
    fixed = membrane_constraints(model)
    force = torch.zeros(model.n_dofs, dtype=D)
    force[12] = force[30] = 18.
    state = LayeredShell4State.virgin(model)
    displacement = torch.linspace(-.001, .002, model.n_dofs, dtype=D)
    dense = assemble_layered_shell4(model, displacement, state, geometric=True)
    sparse = assemble_layered_shell4(model, displacement, state, geometric=True, sparse_tangent=True)
    assert sparse[1].layout == torch.sparse_coo
    torch.testing.assert_close(sparse[1].to_dense(), dense[1])
    torch.testing.assert_close(sparse[0], dense[0])
    loads = [.5, 1., .25, 0.]
    dense_path = solve_layered_shell4_path(model, force, fixed, loads, tolerance=2e-8)
    sparse_path = solve_layered_shell4_path(model, force, fixed, loads, tolerance=2e-8, sparse_tangent=True)
    assert sparse_path[1].alpha.max() > 0
    for actual, expected in zip(sparse_path, dense_path):
        for name in ("displacement", "reaction", "stress", "alpha"):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name), atol=1.e-8, rtol=1.e-10)


def test_plane_stress_elastic_reload_preserves_hardening_and_stress_only_result():
    model = one_element()
    initial = LayeredShell4State.virgin(model).points[0][0][0]
    alpha = .015
    peak = model.yield_stress + model.hardening * alpha
    load = torch.tensor([peak/model.young + alpha, -model.poisson*peak/model.young - alpha/2, 0.], dtype=D)
    _, _, plastic = plane_stress_j2_update(load, model, initial)
    drop = torch.tensor([100./model.young, -100.*model.poisson/model.young, 0.], dtype=D)
    stress, material, trial = plane_stress_j2_update(load-drop, model, plastic)
    bare, no_tangent, other = plane_stress_j2_update(load-drop, model, plastic, tangent=False)
    torch.testing.assert_close(stress, torch.tensor([peak-100., 0., 0.], dtype=D), atol=1e-7, rtol=1e-9)
    torch.testing.assert_close(material @ drop, torch.tensor([100., 0., 0.], dtype=D))
    torch.testing.assert_close(bare, stress)
    assert no_tangent is None and trial is plastic and other is plastic


def test_elastic_unload_after_yield_satisfies_plane_stress_in_one_trial(monkeypatch):
    from unittest.mock import Mock

    import tensorfem.layered_shell4_plasticity as shell

    model = one_element()
    virgin = LayeredShell4State.virgin(model).points[0][0][0]
    peak = torch.tensor([.003, .001, .002], dtype=D)
    initial_stress = torch.tensor([20., -10., 5.], dtype=D)
    before, _, loaded = plane_stress_j2_update(peak, model, virgin, initial_stress)
    assert loaded.alpha > 0 and loaded.plastic_strain[2, 2].abs() > 0
    update = Mock(wraps=shell.update_j2)
    monkeypatch.setattr(shell, "update_j2", update)
    delta = torch.tensor([-.0002, -.00005, -.0001], dtype=D)
    after, stiffness, released = plane_stress_j2_update(peak + delta, model, loaded, initial_stress)
    assert update.call_count == 1
    torch.testing.assert_close(after, before + stiffness @ delta)
    torch.testing.assert_close(released.plastic_strain, loaded.plastic_strain)
    torch.testing.assert_close(released.alpha, loaded.alpha)


@pytest.mark.parametrize("geometric", [False, True])
def test_virgin_gauss_resultants_reproduce_every_fiber_and_tangent(monkeypatch, geometric):
    from dataclasses import replace
    import tensorfem.layered_shell4_plasticity as shell

    model = replace(one_element(layers=3), gauss_thickness=True)
    state = LayeredShell4State.virgin(model)
    u = torch.linspace(-2e-5, 3e-5, model.n_dofs, dtype=D)
    fast = shell.element_response(model, 0, u, state.points[0], geometric=geometric)
    monkeypatch.setattr(shell, "_virgin_gauss_resultants", lambda *_: None)
    full = shell.element_response(model, 0, u, state.points[0], geometric=geometric)
    for calculated, expected in zip(fast[:3], full[:3]):
        torch.testing.assert_close(calculated, expected, rtol=1e-12, atol=1e-10)
    for actual_gp, expected_gp in zip(fast[3], full[3]):
        for actual_state, expected_state in zip(actual_gp, expected_gp):
            torch.testing.assert_close(actual_state.quadrature_stress, expected_state.quadrature_stress)
            assert all(float(v.alpha) == 0. for v in actual_state.quadrature_points)


def test_virgin_gauss_resultants_defer_to_individual_plastic_fiber_history():
    from dataclasses import replace
    import tensorfem.layered_shell4_plasticity as shell

    model = replace(one_element(layers=1), gauss_thickness=True)
    mid = LayeredShell4State.virgin(model).points[0][0][0]
    changed = shell.J2State(mid.plastic_strain, mid.alpha.new_tensor(.001))
    point = shell._LayerState(mid.plastic_strain, mid.alpha, (mid, changed), torch.zeros((2,3),dtype=D))
    assert shell._virgin_gauss_resultants(
        model, torch.zeros(6, dtype=D), (point,), [0.], model.thickness) is None


@pytest.mark.parametrize("sparse", [False, True])
def test_newton_low_part_recovers_sub_ulp_transverse_displacement(sparse):
    model = one_element()
    state = LayeredShell4State.virgin(model)
    high = model.nodes.new_zeros(24)
    high[2::6] = 2.**30
    low = torch.zeros_like(high)
    dof = 8
    fixed = torch.arange(24)[torch.arange(24) != dof]
    # Only one free transverse DOF. Its centre-point Mindlin shear stiffness
    # on the unit square is kGt*(1/4 + 1/4).
    stiffness = .5*model.shear_correction*model.young/(2*(1+model.poisson))*model.thickness
    desired = 2.**-30
    load = torch.zeros_like(high)
    load[dof] = stiffness*desired
    solved = solve_layered_shell4_increment(model,load,1.,fixed,state,high,
                                            tolerance=1e-14,sparse_tangent=sparse,displacement_correction=low)
    torch.testing.assert_close(solved.displacement, high, rtol=0., atol=0.)
    assert solved.displacement_correction[dof].item() == pytest.approx(desired, rel=1e-13, abs=0.)
    assert not torch.count_nonzero(low)
    force, *_ = assemble_layered_shell4(model,solved.displacement,state,
                                        displacement_correction=solved.displacement_correction)
    assert abs((force-load)[dof].item()) <= 1e-14
