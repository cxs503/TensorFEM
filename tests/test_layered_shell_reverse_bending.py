import pytest

from scripts.verify_layered_shell_reverse_bending import fiber_response, study
from scripts.verify_layered_shell_springback import reference


def test_fiber_hardens_at_reversal_and_unloads_elastically():
    # M = 100, Y = 1, H = 0: the uniaxial equivalent strain scale is 2 ep.
    assert fiber_response([.03], 100., 1., 0.) == pytest.approx((1., .04))
    assert fiber_response([.03, -.02], 100., 1., 0.) == pytest.approx((-1., .10))
    assert fiber_response([.03, -.02, -.015], 100., 1., 0.) == pytest.approx((-.5, .10))
    stress, alpha = fiber_response([.03, -.02], 100., 1., 5.)
    assert stress == pytest.approx(-(1.+5.*alpha))
    assert alpha > fiber_response([.03], 100., 1., 5.)[1]


def test_cyclic_section_matches_closed_form_forward_moment_and_zero_moment_release():
    data = study((9,))
    params = data["parameters_SI"]
    forward, _ = reference(**params, peak=data["imposed_curvature_per_m"][0])
    assert data["reference"]["peak_moment_N"] == pytest.approx(forward, rel=1e-10)
    row, = data["layers"]
    assert row["residual_curvature_per_m"] < 0.
    assert abs(row["release_moment_N"]) < 1e-6
    assert abs(row["relative_errors"]["residual_curvature_per_m"]) < .02
    for errors in row["fiber_errors"].values():
        assert errors["max_equivalent_plastic_strain_error"] < 1e-12
        assert errors["max_stress_error_Pa"] < .1
