import pytest

from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval, refit_ridge_moment_field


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
