import pytest

from scripts.verify_shell_twist_release import study


def test_engineering_twist_normalization_and_plastic_release():
    data = study((16,))
    row, = data["layers"]
    assert row["elastic_stiffness_N_m"] == pytest.approx(data["reference"]["elastic_stiffness_N_m"], rel=1e-12)
    assert abs(row["peak_moment_relative_error"]) < .002
    assert abs(row["residual_twist_relative_error"]) < .005
    assert abs(row["release_moment_N"]) < 1e-6
    assert row["maximum_alpha_change_on_release"] < 1e-12
