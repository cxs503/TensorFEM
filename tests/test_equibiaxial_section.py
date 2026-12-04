import pytest

from tensorfem.equibiaxial_section import equibiaxial_section_path


MATERIAL = dict(young=100., poisson=0., thickness=2., yield_stress=1., hardening=0.)


def test_pure_bending_yield_front_and_elastic_release():
    peak = .02
    core = .5
    moment = 2*(100*peak*core**3/3 + (1-core**2)/2)
    residual = peak-moment/(100*2**3/12)
    peak_state, free = equibiaxial_section_path([(0,peak), (0,residual)], **MATERIAL)
    assert peak_state.bending_moment == pytest.approx(moment)
    assert peak_state.membrane_force == pytest.approx(0)
    assert free.bending_moment == pytest.approx(0, abs=1.e-13)


def test_asymmetric_membrane_and_bending_move_yield_front():
    # sigma(z)=1+z on [-1,0], then 1 on [0,1], since epsilon=.01+.01*z.
    result, = equibiaxial_section_path([(.01,.01)], **MATERIAL)
    assert result.membrane_force == pytest.approx(1.5)
    assert result.bending_moment == pytest.approx(1/3)


def test_uniform_membrane_reversal_and_repeated_endpoint():
    states = equibiaxial_section_path([(.03,0),(-.02,0),(-.02,0)], **MATERIAL)
    assert [r.membrane_force for r in states] == pytest.approx([2,-2,-2])
    assert [r.bending_moment for r in states] == pytest.approx([0,0,0])


def test_force_control_recovers_a_mixed_cyclic_strain_history():
    from tensorfem.equibiaxial_section import equibiaxial_resultant_path
    material = dict(MATERIAL, hardening=3.)
    points = [(0.006,0.022),(-.012,.031),(.016,-.025),(.01,.01)]
    loads = equibiaxial_section_path(points, **material)
    result = equibiaxial_resultant_path([(v.membrane_force, v.bending_moment) for v in loads], **material)
    for state, imposed in zip(result,points,strict=True):
        assert (state.midplane_strain,state.curvature) == pytest.approx(imposed, abs=1.e-11)


def test_unattainable_perfectly_plastic_membrane_target():
    from tensorfem.equibiaxial_section import equibiaxial_resultant_path
    with pytest.raises(ValueError, match="stiffness|residual-reducing"):
        equibiaxial_resultant_path([(3., 0.)], **MATERIAL)
