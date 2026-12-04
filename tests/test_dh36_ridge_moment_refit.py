import pytest

from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval, refit_equilibrated_coefficients, refit_ridge_moment_field


def test_balanced_ridge_refit_on_uniform_square():
    # m_p = 1 N, exact Johansen pressure = 24 Pa. The initial 8 Pa
    # one-way strip already saturates its supported centreline moment.
    seed = dict(pressure_Pa=8., twist_pressure_Pa=0., x_strip_pressure_Pa=8.,
                y_strip_pressure_Pa=0., core_halfwidths_m=[[.5,.5]], airy_amplitudes_N=[0.])
    args = (1., 1., .1, 400., (1.,1.))
    field = refit_ridge_moment_field(*args, seed, .5)
    assert 8. < field["pressure_Pa"] <= 24.+1e-8
    assert field["pressure_Pa"] == pytest.approx(sum(field[k] for k in (
        "twist_pressure_Pa", "x_strip_pressure_Pa", "y_strip_pressure_Pa")))
    assert fixed_field_pressure_interval(*args, field)["fixed_field_lower_Pa"] == pytest.approx(
        field["pressure_Pa"], rel=.01)
    with pytest.raises(ValueError, match="ridge"):
        refit_ridge_moment_field(*args, seed, .6)

def test_joint_update_certifies_square_field_in_all_principal_directions():
    seed = dict(pressure_Pa=8., twist_pressure_Pa=0., x_strip_pressure_Pa=8.,
                y_strip_pressure_Pa=0., core_halfwidths_m=[[.5,.5]], airy_amplitudes_N=[0.])
    args = (1.,1.,.1,400.,(1.,1.))
    candidate = refit_equilibrated_coefficients(*args, seed, iterations=8)
    certificate = fixed_field_pressure_interval(*args, candidate)
    assert 8. < candidate["pressure_Pa"] <= 24.+1e-8
    assert candidate["pressure_Pa"] <= certificate["fixed_field_upper_Pa"]+1e-7
    with pytest.raises(ValueError, match="coefficient"):
        refit_equilibrated_coefficients(*args, seed, coefficient_step=0.)


def test_joint_fit_appends_each_crossed_core_once():
    args = (1., 1., .1, 400., (1., 1.))
    seed = dict(pressure_Pa=8., twist_pressure_Pa=0., x_strip_pressure_Pa=8.,
                y_strip_pressure_Pa=0., core_halfwidths_m=[[.5, .5]], airy_amplitudes_N=[0.])
    candidate = refit_equilibrated_coefficients(
        *args, seed, iterations=3, additional_core_halfwidths=[(.25, .5), (.5, .5), (.25, .5)])
    assert candidate["core_halfwidths_m"] == [(.5, .5), (.25, .5)]
    assert len(candidate["normal_redistribution_N"]) == 2
    assert 8. <= fixed_field_pressure_interval(*args, candidate)["fixed_field_lower_Pa"] <= 24.000001
    with pytest.raises(ValueError, match="fit the plate"):
        refit_equilibrated_coefficients(*args, seed, additional_core_halfwidths=[(.6, .25)])


def test_affine_moment_transfer_preserves_legacy_strip_and_twist_fields():
    from tensorfem.plate_patch_moment_basis import transfer_equilibrium_field

    seed = dict(pressure_Pa=8.,twist_pressure_Pa=1.,x_strip_pressure_Pa=5.,y_strip_pressure_Pa=2.,
                core_halfwidths_m=[[.25,.5]],airy_amplitudes_N=[.5])
    field=transfer_equilibrium_field(seed,2.,3.,swap_axes=True)
    assert field["core_halfwidths_m"] == [(1.,.75)]
    assert field["airy_amplitudes_N"] == [3.]
    assert (field["x_strip_pressure_Pa"],field["y_strip_pressure_Pa"]) == (2.,5.)
    assert "normal_redistribution_N" not in field
    with pytest.raises(ValueError,match="scales"):
        transfer_equilibrium_field(seed,0.,3.)
