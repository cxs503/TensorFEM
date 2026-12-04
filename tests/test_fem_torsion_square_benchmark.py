"""Regression gate for the FEM-TORSION-SQUARE benchmark (mission m30073).

Locks in the R1 verdict: the TensorFEM 3-D solid path (HEX8/HEX20) reproduces
the Timoshenko & Goodier Sec. 117 closed form for a square prism under pure end
torque to within the 3% gate on the *converged* meshes, while the coarse meshes
(and the spec's "4x4x8" claim) deliberately stay outside the gate as honest
negative controls.

The three reference values are asserted to machine precision against the
repo's own closed-form series (``rectangular_torsion_constant`` /
``max_shear_stress``), so a regression that silently changes the reference
cannot pass.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorfem.torsion_bar import (
    max_shear_stress,
    rectangular_torsion_constant,
    solve_torsion_bar,
)
from tensorfem.torsion_boundary import torsion_boundary_peak

SIDE, LENGTH, YOUNG, POISSON, TORQUE = 1.0, 4.0, 1.0e9, 0.3, 1.0
GATE = 0.03
ROOT = Path(__file__).resolve().parents[1]

# Reference values from the machine-inserted spec (benchmarks/FEM-TORSION-SQUARE/case.json).
REF_J_SQUARE = 0.14057701495617478
REF_TAU_MAX = 4.7861545014968545
REF_J_2TO1 = 0.4573633542401626


def test_reference_values_match_spec_to_machine_precision():
    """The closed-form series must reproduce the three spec reference values."""
    assert rectangular_torsion_constant(SIDE, SIDE) == pytest.approx(REF_J_SQUARE, rel=1e-14)
    assert rectangular_torsion_constant(2.0 * SIDE, SIDE) == pytest.approx(REF_J_2TO1, rel=1e-14)
    peak, _ = max_shear_stress(SIDE, SIDE, torque=TORQUE)
    assert peak == pytest.approx(REF_TAU_MAX, rel=1e-14)


def test_reference_matches_textbook_table():
    """The series must sit within 0.5% of the Timoshenko & Goodier 4-digit table."""
    beta = rectangular_torsion_constant(SIDE, SIDE) / SIDE**4
    assert abs(beta - 0.141) / 0.141 < 0.005          # J = beta a^4, beta = 0.141
    alpha = TORQUE / (REF_TAU_MAX * SIDE**3)
    assert abs(alpha - 0.208) / 0.208 < 0.005         # tau_max = T/(alpha a^3), alpha = 0.208
    beta_2 = rectangular_torsion_constant(2.0 * SIDE, SIDE) / (2.0 * SIDE * SIDE**3)
    assert abs(beta_2 - 0.229) / 0.229 < 0.005        # 2:1 rectangle, beta = 0.229


def test_finest_hex8_within_gate():
    """HEX8 8x8x32: twist rate, J and surface peak all within the 3% gate."""
    r = solve_torsion_bar(element="hex8", segments=8, side=SIDE, length=LENGTH,
                          young=YOUNG, poisson=POISSON, torque=TORQUE)
    assert r.twist_rate_relative_error < GATE
    assert abs(r.measured_torsion_constant - r.exact_torsion_constant) / r.exact_torsion_constant < GATE
    b = torsion_boundary_peak(element="hex8", segments=8, side=SIDE, length=LENGTH,
                              young=YOUNG, poisson=POISSON, torque=TORQUE)
    assert b.error_direct < GATE          # surface-direct (== extrapolated for HEX8)


def test_finest_hex20_within_gate():
    """HEX20 4x4x16: twist rate, J and Barlow-extrapolated peak within the 3% gate."""
    r = solve_torsion_bar(element="hex20", segments=4, side=SIDE, length=LENGTH,
                          young=YOUNG, poisson=POISSON, torque=TORQUE)
    assert r.twist_rate_relative_error < GATE
    assert abs(r.measured_torsion_constant - r.exact_torsion_constant) / r.exact_torsion_constant < GATE
    b = torsion_boundary_peak(element="hex20", segments=4, side=SIDE, length=LENGTH,
                              young=YOUNG, poisson=POISSON, torque=TORQUE)
    assert b.error_extrapolated < GATE     # Barlow extrapolation is the best HEX20 estimator


def test_spec_4x4x8_claim_is_not_within_gate():
    """Negative control: the spec's '4x4x8 HEX8 within 3%' claim is NOT reproduced.

    The code's 4-segment-per-side mesh (4x4x16, 256 elements) gives ~4.96% twist
    error; an explicit 4x4x8 mesh (128 elements) gives the same ~4.97%.  The 3%
    gate is reached only at 6x6x24 for HEX8.  This test pins the honest negative
    so a regression that inflates the coarse-mesh accuracy cannot pass silently.
    """
    r = solve_torsion_bar(element="hex8", segments=4, side=SIDE, length=LENGTH,
                          young=YOUNG, poisson=POISSON, torque=TORQUE)
    assert r.twist_rate_relative_error > GATE   # 4x4x16: 4.96% -- outside the gate


def test_verdict_file_is_pass():
    """The committed verdict.json must be PASS with all six errors <= 3%."""
    verdict = json.loads((ROOT / "benchmarks" / "FEM-TORSION-SQUARE" / "verdict.json").read_text())
    assert verdict["verdict"] == "PASS"
    assert verdict["mission_id"] == "m30073"
    assert all(v <= GATE for v in verdict["rel_error"].values())
