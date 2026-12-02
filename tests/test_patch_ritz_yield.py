"""Independent checks on the spectral reference for the restrained DH36 plate."""

import numpy as np
import pytest

from scripts.verify_patch_ritz_yield import (
    A,
    B,
    T,
    E_MOD,
    NU,
    PATCH,
    RitzPlate,
    basis,
    kinematics,
    surface_peak,
)
from tensorfem.plate_patch_plastic_limit import elastic_patch_plate


def test_small_load_recovers_navier_compliance_and_surface_stress():
    plate = RitzPlate(3, 24)
    q, residual = plate.equilibrium(1.0)
    fields = basis(np.array([A / 2]), np.array([B / 2]), plate.order)
    exact = elastic_patch_plate(A, B, T, E_MOD, NU, PATCH, 1.0, terms=5)
    assert residual < 1.0e-10
    assert float(fields[0][0] @ q[18:]) == pytest.approx(exact["deflection"][0], rel=1.0e-9)
    measured, _ = surface_peak(fields, q, plate.elasticity)
    assert measured == pytest.approx(exact["sigma_eq"][0], rel=2.0e-6)


def test_finite_load_is_stationary_in_membrane_and_bending_directions():
    p = 8.0e5
    plate = RitzPlate(3, 24)
    q, residual = plate.equilibrium(p)
    assert residual < 1.0e-10

    def potential(state):
        strain = kinematics(plate.fields, state)[0]
        curvature = plate.fields[3] @ state[18:]
        energy = (strain @ plate.elasticity * strain).sum(axis=1) * T / 2
        energy += (curvature @ plate.elasticity * curvature).sum(axis=1) * T**3 / 24
        return plate.weights @ energy - p * plate.load @ state

    for axis in (0, 9, 18, 21):
        dq = np.zeros_like(q)
        dq[axis] = 1.0e-8
        derivative = (potential(q + dq) - potential(q - dq)) / (2 * dq[axis])
        assert abs(derivative) < 0.001
