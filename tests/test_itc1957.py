"""Unit tests for ITTC-1957 friction resistance and form-factor utilities.

Tests cover:
- ITTC-1957 friction line formula accuracy
- Reynolds number computation
- Form-factor inversion consistency
- Total resistance coefficient linearity
- Full calculator output structure and physical sanity
- Input validation (ValueError on bad inputs)
"""
import math
import pytest
import torch

from tensorfem.itc1957 import (
    itc1957_friction_coefficient,
    itc1957_reynolds_number,
    form_factor_from_ct_cf,
    total_resistance_coefficient,
    itc1957_resistance,
)


class TestITTC1957FrictionCoefficient:
    """Test the ITTC-1957 friction line formula."""

    def test_exact_reference_re_1e7(self):
        """At Re=1e7, log10(Re)=7, so C_F = 0.075 / (7-2)^2 = 0.003."""
        Re = 1e7
        expected = 0.075 / (7.0 - 2.0) ** 2
        actual = itc1957_friction_coefficient(Re)
        assert abs(actual - expected) < 1e-12, f"C_F mismatch: {actual} vs {expected}"

    def test_monotonic_decreasing(self):
        """C_F must decrease monotonically with Re."""
        res = [itc1957_friction_coefficient(Re) for Re in [1e4, 1e5, 1e6, 1e7, 1e8]]
        assert all(res[i] > res[i + 1] for i in range(len(res) - 1))

    def test_invalid_re(self):
        """Must raise ValueError for Re <= 1 or non-finite."""
        for bad_re in [0.0, -1.0, float("inf"), float("nan"), 1.0]:
            with pytest.raises(ValueError):
                itc1957_friction_coefficient(bad_re)


class TestITTC1957ReynoldsNumber:
    """Test Reynolds number computation."""

    def test_basic_arithmetic(self):
        """Re = V * L / nu."""
        L, V, nu = 100.0, 10.0, 1.0e-6
        expected = 1e9
        actual = itc1957_reynolds_number(L, V, nu)
        assert abs(actual - expected) < 1e-6

    def test_default_nu(self):
        """Default nu=1.188e-6 should work."""
        Re = itc1957_reynolds_number(100.0, 10.0)
        expected = 100.0 * 10.0 / 1.188e-6
        assert abs(Re - expected) < 1e-6

    def test_invalid_inputs(self):
        """Must raise ValueError for non-positive L, V, or nu."""
        for args in [(0, 10, 1e-6), (-1, 10, 1e-6), (10, 0, 1e-6), (10, 10, 0)]:
            with pytest.raises(ValueError):
                itc1957_reynolds_number(*args)


class TestFormFactorFromCtCf:
    """Test form-factor inversion."""

    def test_inversion_consistency(self):
        """If C_T = (1+k)*C_F, then form_factor_from_ct_cf(C_T, C_F) == 1+k."""
        ff = 1.2
        Cf = 0.003
        Ct = ff * Cf
        recovered_ff = form_factor_from_ct_cf(Ct, Cf)
        assert abs(recovered_ff - ff) < 1e-12

    def test_invalid_cf(self):
        """Must raise ValueError for Cf <= 0."""
        with pytest.raises(ValueError):
            form_factor_from_ct_cf(0.004, 0.0)
        with pytest.raises(ValueError):
            form_factor_from_ct_cf(0.004, -0.001)


class TestTotalResistanceCoefficient:
    """Test total resistance coefficient formula."""

    def test_linearity(self):
        """C_T = (1+k)*C_F + C_A."""
        Cf, ff, ca = 0.003, 1.2, 0.0004
        expected = ff * Cf + ca
        actual = total_resistance_coefficient(Cf, ff, ca)
        assert abs(actual - expected) < 1e-12

    def test_default_ca(self):
        """Default ca=0.0004 should be applied."""
        Cf, ff = 0.003, 1.2
        expected = ff * Cf + 0.0004
        actual = total_resistance_coefficient(Cf, ff)
        assert abs(actual - expected) < 1e-12

    def test_invalid_cf(self):
        """Must raise ValueError for Cf <= 0."""
        with pytest.raises(ValueError):
            total_resistance_coefficient(0.0, 1.2)


class TestITTC1957Resistance:
    """Test the full resistance calculator."""

    def test_output_structure(self):
        """Must return dict with expected keys."""
        result = itc1957_resistance(
            L=100.0, B=15.0, T=6.0, Cb=0.7, V=10.0, form_factor=1.2
        )
        expected_keys = {"Re", "C_F", "form_factor", "C_T", "R_F", "R_T",
                         "wetted_surface_approx", "displacement"}
        assert expected_keys.issubset(result.keys())

    def test_no_form_factor_mode(self):
        """When form_factor is None, C_T and R_T should be absent."""
        result = itc1957_resistance(
            L=100.0, B=15.0, T=6.0, Cb=0.7, V=10.0, form_factor=None
        )
        assert "C_T" not in result
        assert "R_T" not in result
        assert "R_F" in result

    def test_physical_sanity(self):
        """C_F should be positive and < 0.01 for typical ship Re, C_T > C_F, R_T > 0."""
        result = itc1957_resistance(
            L=100.0, B=15.0, T=6.0, Cb=0.7, V=10.0, form_factor=1.2
        )
        # Re ~ 8.4e8 -> Cf ~ 0.00156
        assert 0.001 < result["C_F"] < 0.005
        assert result["C_T"] > result["C_F"]
        assert result["R_T"] > 0.0
        assert result["displacement"] > 0.0

    def test_invalid_cb(self):
        """Cb must be in (0, 1]."""
        with pytest.raises(ValueError):
            itc1957_resistance(100, 15, 6, 1.5, 10, form_factor=1.2)
        with pytest.raises(ValueError):
            itc1957_resistance(100, 15, 6, 0.0, 10, form_factor=1.2)

    def test_invalid_form_factor(self):
        """form_factor must be > 1."""
        with pytest.raises(ValueError):
            itc1957_resistance(100, 15, 6, 0.7, 10, form_factor=0.9)

    def test_consistency_with_individual_functions(self):
        """Full calculator should match individual function outputs."""
        L, V = 100.0, 10.0
        Re_expected = itc1957_reynolds_number(L, V)
        Cf_expected = itc1957_friction_coefficient(Re_expected)
        ff = 1.2
        Ct_expected = total_resistance_coefficient(Cf_expected, ff)

        result = itc1957_resistance(
            L=100.0, B=15.0, T=6.0, Cb=0.7, V=10.0, form_factor=ff
        )
        assert abs(result["Re"] - Re_expected) < 1e-6
        assert abs(result["C_F"] - Cf_expected) < 1e-12
        assert abs(result["C_T"] - Ct_expected) < 1e-12
