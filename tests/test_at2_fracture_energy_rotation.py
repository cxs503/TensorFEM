"""Fracture energy of a prescribed AT2 profile on rotated Q4 strips."""
import numpy as np
import pytest

from tensorfem.phase_field_fracture import (
    PhaseFieldProblem, energies, structured_quad_mesh,
)


@pytest.mark.parametrize("half", [10, 20, 40, 80])
@pytest.mark.parametrize("angle", [0, 30, 90])
def test_at2_fracture_energy_rotation_and_refinement(half, angle):
    ell, gc, L = 0.1, 0.5, 0.5
    nodes, elements = structured_quad_mesh(-L, L, 0., 1., 2*half, 1)
    damage = np.exp(-np.abs(nodes[:, 0])/ell)
    x = np.linspace(-L, L, 2*half+1)
    d = np.exp(-np.abs(x)/ell)
    h = L/half
    mass = np.sum(h/3*(d[:-1]**2+d[:-1]*d[1:]+d[1:]**2))
    grad = np.sum((d[1:]-d[:-1])**2/h)
    expected = gc*(mass/(2*ell)+ell*grad/2)
    theta = np.deg2rad(angle)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    problem = PhaseFieldProblem(nodes@rot.T, elements, E=1000., nu=.3,
                                Gc=gc, l=ell)
    result = energies(problem, np.zeros(2*len(nodes)), damage,
                      np.zeros((len(elements),4)))
    assert result["elastic"] == pytest.approx(0., abs=1e-12)
    assert result["fracture"] == pytest.approx(expected, rel=1e-12)
    exact = gc*(-np.expm1(-2*L/ell))
    # Prescribed interpolation energy has O((h/ell)^2) error.
    assert abs(result["fracture"]/exact-1) <= 0.05*(h/ell)**2
