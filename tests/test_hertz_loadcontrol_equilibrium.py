"""Regression guard: the load-controlled Hertz solver must audit its own equilibrium.

The free-dof residual ``(K u)_free + lambda`` is reported as
``metadata["equilibrium_residual_rel"]``.  Before the fix in this commit the
external-force vector was assembled with the wrong sign (``f_ext = -lambda``),
so the audit reported exactly ``2.0`` on a solution whose reaction matches the
prescribed load to 1e-14 -- i.e. the quantity could never pass, and a genuine
equilibrium violation would have been hidden behind the constant offset.
"""
from __future__ import annotations

import numpy as np

from tensorfem.hertz_halfspace_loadcontrol import (
    graded_depth,
    hertz_load_reference,
    solve_axisymmetric_contact_load_control,
    two_zone_axis,
)


def _solve(nr=32, nz=24):
    radius, young, nu = 10.0, 1.0e5, 0.3
    # a/R = 0.05 Hertz load for the rigid-indenter reduction.
    e_star = young / (1.0 - nu**2)
    a = 0.05 * radius
    load = 4.0 * e_star * a**3 / (3.0 * radius)
    ref = hertz_load_reference(load, radius, young, nu)
    a = ref.contact_radius
    r_axis = two_zone_axis(3.0 * a, 24.0 * a, nr, nz)
    z_axis = graded_depth(24.0 * a, 4.0 * a, 12, 8)
    return solve_axisymmetric_contact_load_control(
        load=load, radius=radius, young=young, poisson=nu,
        r_axis=r_axis, z_axis=z_axis,
        load_tol=1e-10, keep_displacement=True,
    )


def test_equilibrium_residual_is_small_not_two():
    pre, state, diag = _solve()
    rel = state.metadata["equilibrium_residual_rel"]
    assert np.isfinite(rel)
    # the historical defect produced 2.0 exactly; anything near it means the
    # sign convention regressed.
    assert rel < 1e-4, rel
    assert abs(rel - 2.0) > 1.0, rel


def test_global_force_balance_matches_prescribed_load():
    """The ALM load-control loop must land on the prescribed normal force.

    Tolerance is loose compared with the anchor certificate (which grades the
    converged fine mesh): this coarse mesh is a fast regression check, and the
    accepted ALM iterate is the least-penetrating one, not necessarily the last.
    """
    pre, state, diag = _solve()
    assert abs(state.reaction / pre.load - 1.0) < 1e-6
    assert abs(float(np.sum(state.multiplier)) / pre.load - 1.0) < 1e-6


def test_load_control_is_independent_of_length_units():
    # Scaling lengths by s with constant E scales load and the nodal penalty
    # multiplier factor by s^2. Both models must find the same delta/R and a/R.
    results = []
    for scale in (1.0, 100.0):
        radius = 10.0 * scale
        young, nu = 1.0e5, 0.3
        target_radius = 0.05 * radius
        load = 4 * young / (1 - nu**2) * target_radius**3 / (3 * radius)
        _, state, diag = solve_axisymmetric_contact_load_control(
            load=load, radius=radius, young=young, poisson=nu,
            nr=24, nz=16, rho_factor=scale**2, max_alm_iterations=320,
        )
        assert diag["load_residual"] < 1e-9
        results.append([state.prescribed_indentation/radius, state.contact_radius_linear/radius])
    np.testing.assert_allclose(results[0], results[1], rtol=1e-9, atol=0)


def test_active_set_completion_enforces_contact_after_short_alm_budget():
    radius, young, nu = 10., 1.e5, .3
    load = 4 * young / (1 - nu**2) * (.05 * radius)**3 / (3 * radius)
    ref, state, diag = solve_axisymmetric_contact_load_control(
        load=load, radius=radius, young=young, poisson=nu, nr=24, nz=16,
        max_alm_iterations=2, polish_contact=True)
    assert not state.metadata["alm_converged"]
    assert state.metadata["contact_converged"]
    assert state.metadata["polish_iterations"] > 0
    assert diag["load_residual"] < 1e-8
    assert np.min(state.surface_gap) >= -1e-10 * ref.indentation
    assert np.min(state.multiplier) >= 0
    assert np.max(np.abs(state.surface_gap * state.multiplier)) < 1e-9 * load * ref.indentation
    assert state.metadata["equilibrium_residual_rel"] < 1e-8


def test_integer_mesh_growth_and_invalid_ratios():
    import numpy as np
    import pytest
    from tensorfem.hertz_halfspace_loadcontrol import graded_depth, two_zone_axis

    for generate, arguments, sign in [
        (two_zone_axis, (1, 4, 2, 3), 1),
        (graded_depth, (4, 1, 2, 3), -1),
    ]:
        for ratio in (1, 2):
            nodes = sign * generate(*arguments, growth=ratio)
            np.testing.assert_array_equal(nodes, sign * generate(*arguments, growth=float(ratio)))
            np.testing.assert_allclose(nodes[[0, 2, -1]], [0, 1, 4])
            widths = np.diff(nodes[2:])
            np.testing.assert_allclose(widths[1:] / widths[:-1], ratio)
        for ratio in (0, -1, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="growth"):
                generate(*arguments, growth=ratio)


def test_row_sum_recovers_uniform_pressure_on_graded_rings():
    from tensorfem.hertz_halfspace_loadcontrol import row_sum_surface_pressure

    radii = np.array([0., .2, .7, 2.])
    force = np.zeros_like(radii)
    points, weights = np.polynomial.legendre.leggauss(2)
    for i, width in enumerate(np.diff(radii)):
        t = (points + 1) / 2
        ring_load = 7 * np.pi * width * weights * (radii[i] + t * width)
        force[i] += ring_load @ (1 - t)
        force[i + 1] += ring_load @ t
    np.testing.assert_allclose(row_sum_surface_pressure(radii, force), 7.)
