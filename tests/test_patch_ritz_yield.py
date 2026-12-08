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


def test_free_rotation_mindlin_energy_matches_full_variation_and_navier_bound():
    from scripts.verify_patch_ritz_yield import mode_numbers, rotation_basis

    order, quad = 3, 24
    plate = RitzPlate(order, quad, "mindlin")
    nodes = np.polynomial.legendre.leggauss(quad)[0]
    x, y = np.meshgrid((nodes + 1) * A / 2, (nodes + 1) * B / 2, indexing="ij")
    bx, by, curvature = rotation_basis(x.ravel(), y.ravel(), order)
    w = np.linspace(-0.002, 0.003, order**2)
    rotations = plate.rotation_map @ w
    wx, wy = plate.fields[2]
    shear = 5 / 6 * E_MOD / (2 * (1 + NU)) * T

    def energy(theta):
        rx, ry = np.split(theta, 2)
        strain = curvature @ theta
        shear_strain_sq = (wx @ w - bx @ rx) ** 2 + (wy @ w - by @ ry) ** 2
        return plate.weights @ (
            (strain @ plate.elasticity * strain).sum(axis=1) * T**3 / 24
            + 0.5 * shear * shear_strain_sq
        )

    assert 0.5 * w @ plate.bending @ w == pytest.approx(energy(rotations), rel=1e-12)
    directions = np.identity(len(rotations)) * 1e-6
    for perturb in directions:
        assert energy(rotations + perturb) == pytest.approx(energy(rotations - perturb), abs=1e-7)

    # Suppressing tangential edge rotations has the separated Navier solution.
    # Freeing the edge spaces cannot increase the minimum energy for a given w.
    m, n = mode_numbers(order)
    wave_number_sq = (m * np.pi / A) ** 2 + (n * np.pi / B) ** 2
    rigidity = E_MOD * T**3 / (12 * (1 - NU**2))
    hard_stiffness = (
        A * B / 4 * rigidity * wave_number_sq**2 / (1 + rigidity * wave_number_sq / shear)
    )
    assert np.linalg.eigvalsh(np.diag(hard_stiffness) - plate.bending).min() > -1.0e-5
    assert energy(rotations) < 0.5 * hard_stiffness @ w**2

    fields = plate.observation_fields(x.ravel(), y.ravel())
    np.testing.assert_allclose(fields[3] @ w, curvature @ rotations, atol=1e-12)


def test_shell_stress_sampling_uses_two_interior_gauss_points_per_axis():
    from scripts.verify_patch_ritz_yield import gauss_positions

    length, cells = 2.0, 8
    xy = gauss_positions(length, cells).reshape(cells, 2)
    width = length / cells
    centres = width * (np.arange(cells) + 0.5)
    np.testing.assert_allclose(xy.mean(axis=1), centres)
    np.testing.assert_allclose(np.mean((xy - centres[:, None]) ** 2, axis=1), width**2 / 12)
    # Each cell integrates a cubic exactly at its two observation abscissae.
    edges = np.linspace(0, length, cells + 1)
    np.testing.assert_allclose(width * np.mean(xy**3, axis=1), np.diff(edges**4) / 4)


@pytest.mark.parametrize("quad", [20, 21])
@pytest.mark.parametrize("theory", ["kirchhoff", "mindlin"])
def test_folded_quadrature_preserves_nonlinear_equilibrium(quad, theory):
    full = RitzPlate(3, quad, theory)
    folded = RitzPlate(3, quad, theory, fold_quadrature=True)
    assert len(folded.weights) == ((quad + 1) // 2)**2
    assert folded.weights.sum() == pytest.approx(A * B)
    np.testing.assert_allclose(folded.bending, full.bending, rtol=1e-11, atol=1e-6)
    state, _ = full.equilibrium(8.5e5)
    reduced, residual = folded.equilibrium(8.5e5)
    assert residual < 1e-10
    np.testing.assert_allclose(reduced, state, rtol=1e-9, atol=1e-14)
