import math

import numpy as np
import pytest

from scripts.verify_shell_cross_loading import planar_return, study


def test_independent_planar_return_matches_closed_form_pure_shear():
    young, nu, strength, hardening = 1.e6, .25, 1000., 2500.
    shear = young/(2*(1+nu))
    elastic = young/(1-nu**2)*np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])
    strain = np.array([0., 0., .01])
    stress, plastic, alpha = planar_return(strain, np.zeros(3), 0., elastic, young,
                                          strength, hardening)
    expected = (math.sqrt(3)*shear*strain[2]-strength)/(3*shear+hardening)
    assert alpha == pytest.approx(expected)
    np.testing.assert_allclose(plastic, [0, 0, math.sqrt(3)*expected], atol=1e-14)
    assert stress[2] == pytest.approx((strength+hardening*expected)/math.sqrt(3))


def test_shell_cross_loading_matches_independent_planar_path_and_tangents():
    steps = study()["steps"]
    assert len(steps) == 6
    assert max(row["max_stress_difference_Pa"] for row in steps) < .01
    assert max(row["max_engineering_plastic_strain_difference"] for row in steps) < 1e-12
    assert max(abs(row["calculated_alpha"]-row["reference_alpha"]) for row in steps) < 1e-12
    assert max(max(row["tangent_relative_frobenius_error"].values()) for row in steps) < 1e-7
    assert all(b["reference_alpha"] > a["reference_alpha"] for a, b in zip(steps, steps[1:]))
