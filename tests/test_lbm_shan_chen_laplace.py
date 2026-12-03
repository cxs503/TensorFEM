"""Tests for Laplace pressure calibration (XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION).

Uses cached results from docs/assets/lbm_shan_chen_laplace/results.json
to avoid re-running expensive simulations in every test.
"""
import json
import pytest
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets" / "lbm_shan_chen_laplace"
RESULTS_FILE = ASSETS / "results.json"


def load_results():
    """Load calibration results from file."""
    with open(RESULTS_FILE) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def calibration_data():
    """Load calibration data from results file."""
    return load_results()


@pytest.fixture(scope="module")
def calibration_results(calibration_data):
    """Return list of result dicts."""
    return calibration_data["results"]


class TestLaplacePressureCalibration:
    """Tests for the Young-Laplace law calibration."""

    def test_delta_p_positive(self, calibration_results):
        """Delta P should be positive (inside pressure > outside pressure)."""
        for r in calibration_results:
            assert r["delta_P"] > 0, f"R={r['radius']}: delta_P should be positive"

    def test_delta_p_decreases_with_radius(self, calibration_results):
        """Delta P should decrease as radius increases (ΔP = σ/R)."""
        dP_values = [r["delta_P"] for r in calibration_results]
        for i in range(len(dP_values) - 1):
            assert dP_values[i] > dP_values[i + 1], \
                f"Delta P should decrease: R={calibration_results[i]['radius']} ({dP_values[i]:.6f}) > R={calibration_results[i+1]['radius']} ({dP_values[i+1]:.6f})"

    def test_laplace_error_below_threshold(self, calibration_results):
        """Per-point Laplace error should be < 15%."""
        for r in calibration_results:
            assert r["laplace_error_pct"] < 15.0, \
                f"R={r['radius']}: error {r['laplace_error_pct']:.2f}% >= 15%"

    def test_r_squared_above_threshold(self, calibration_data):
        """R² should be >= 0.95."""
        r_squared = calibration_data["r_squared"]
        assert r_squared >= 0.95, f"R² = {r_squared:.4f} < 0.95"

    def test_surface_tension_positive(self, calibration_data):
        """Surface tension should be positive."""
        sigma = calibration_data["sigma_estimated"]
        assert sigma > 0, f"Surface tension should be positive, got {sigma}"

    def test_spurious_currents_small(self, calibration_results):
        """Spurious currents should be << 1."""
        for r in calibration_results:
            assert r["spurious_current"] < 0.01, \
                f"R={r['radius']}: spurious current {r['spurious_current']:.2e} >= 0.01"

    def test_mass_conservation(self, calibration_results):
        """Mass drift should be negligible."""
        for r in calibration_results:
            assert r["mass_drift"] < 1e-10, \
                f"R={r['radius']}: mass drift {r['mass_drift']:.2e} >= 1e-10"

    def test_interface_radius_reasonable(self, calibration_results):
        """Interface radius should be close to initial radius."""
        for r in calibration_results:
            diff = abs(r["interface_radius"] - r["radius"])
            assert diff < 5.0, \
                f"R={r['radius']}: interface_r={r['interface_radius']:.2f}, diff={diff:.2f} >= 5"

    def test_results_file_exists(self):
        """Results file should exist."""
        assert RESULTS_FILE.exists(), f"Results file not found: {RESULTS_FILE}"

    def test_results_file_valid_json(self):
        """Results file should be valid JSON."""
        data = load_results()
        assert "anchor" in data
        assert "sigma_estimated" in data
        assert "r_squared" in data
        assert "results" in data

    def test_results_file_passes_gates(self):
        """Results file should pass acceptance gates."""
        data = load_results()
        
        assert data["r_squared"] >= 0.95, f"R² = {data['r_squared']:.4f} < 0.95"
        
        for r in data["results"]:
            assert r["laplace_error_pct"] < 15.0, \
                f"R={r['radius']}: error {r['laplace_error_pct']:.2f}% >= 15%"

    def test_figures_exist(self):
        """Figure files should exist."""
        expected_figs = [
            "fig1_laplace_law.png",
            "fig2_radial_profiles.png",
            "fig3_spurious_currents.png",
            "fig4_laplace_errors.png",
        ]
        for fig in expected_figs:
            fig_path = ASSETS / fig
            assert fig_path.exists(), f"Figure not found: {fig_path}"
            assert fig_path.stat().st_size > 0, f"Figure is empty: {fig_path}"

    def test_doc_exists(self):
        """Documentation file should exist."""
        doc_path = ROOT / "docs" / "XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION.md"
        assert doc_path.exists(), f"Doc not found: {doc_path}"
        assert doc_path.stat().st_size > 0, f"Doc is empty: {doc_path}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
