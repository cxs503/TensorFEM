"""Tests for the displacement-controlled plate plastic path (anchor GAP-PP-3).

The module under test replaces the *prescribed pressure* of the archived
load-controlled ladder by a prescribed *centre deflection* with the patch
pressure as an unknown of the augmented Newton system.  The tests assert
invariants rather than executing code:

* on the elastic branch the two drivers must agree on the same state
  (displacement control is not a different mechanics, only a different driver);
* a controlled state is never committed outside the layer section capacity;
* a withheld permanent set stays withheld (no fail-open default);
* the zero-pressure state resolved by bisection really is λ ≈ 0;
* the path-bookkeeping properties (turning point, tangent ratio, first yield)
  behave as documented on synthetic paths, with no FE at all.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys

import pytest
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

from tensorfem.layered_shell4_plasticity import (  # noqa: E402
    LayeredShell4State,
    solve_layered_shell4_increment,
)
from tensorfem.plate_patch_plastic_displacement import (  # noqa: E402
    DisplacementPath,
    DisplacementPathPoint,
    run_patch_plastic_displacement_path,
)
from tensorfem.plate_patch_plastic_limit import (  # noqa: E402
    analytic_first_yield_pressure,
    patch_plate_mesh,
    section_moment_capacity,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "outputs" / "gap_pp3_displacement_ladder.json"

# A deliberately cheap case (8 elements, 2 layers) so the suite stays in the
# fast lane; the real ladder is a queue job and is checked by the artifact test.
A = B = 1.0
T = 0.020
E, NU, SY = 210e9, 0.3, 355e6
PATCH = (0.5, 0.5)


def _elastic_only(**kwargs):
    return run_patch_plastic_displacement_path(
        A, B, T, young=E, poisson=NU, yield_stress=SY, hardening=10e6,
        patch=PATCH, nx=4, ny=4, layers=2, deflection_ratios=(0.2, 0.4),
        unload_steps=0, **kwargs)


# ---------------------------------------------------------------------------
# 1. Elastic branch: the two drivers must describe the same mechanics
# ---------------------------------------------------------------------------

class TestElasticBranch:

    def test_elastic_branch_is_linear(self):
        path = _elastic_only()
        slope = path.elastic_slope
        assert slope is not None and slope > 0.0
        for point in path.loading:
            # λ = w / k0 on the elastic branch: the control dof and the pressure
            # are the same physical state, only the driver differs
            assert point.load_factor * slope == pytest.approx(
                point.centre_deflection, rel=2e-3)
            assert point.max_alpha < 1e-12        # nothing yielded yet

    def test_displacement_state_agrees_with_load_control(self):
        """Same state, two drivers: load control at λ must give the same w_c."""
        path = _elastic_only()
        first = path.loading[0]
        model = path.model
        reference = path.info["reference_load"]
        virgin = LayeredShell4State.virgin(model)
        step = solve_layered_shell4_increment(
            model, reference, first.load_factor, path.info["fixed_dofs"], virgin,
            torch.zeros(model.n_dofs, dtype=model.nodes.dtype), tolerance=1e-12,
            max_iterations=10)
        nx, ny = path.info["nx"], path.info["ny"]
        centre = 6 * ((nx // 2) * (ny + 1) + ny // 2) + 2   # centre w dof
        assert float(step.displacement[centre]) == pytest.approx(
            first.centre_deflection, rel=1e-8)

    def test_first_yield_reported_above_elastic_range(self):
        """A path that stays elastic reports no first yield, not a guess."""
        path = _elastic_only()
        assert path.first_yield_factor is None
        analytic = analytic_first_yield_pressure(A, B, T, E, NU, SY, PATCH)
        assert path.loading[-1].load_factor < analytic["pressure"]


# ---------------------------------------------------------------------------
# 2. Plastic branch, admissibility and permanence
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def plastic():
    """One plastic path shared by the branch tests (cheap mesh, 2 layers)."""
    return run_patch_plastic_displacement_path(
        A, B, T, young=E, poisson=NU, yield_stress=SY, hardening=10e6,
        patch=PATCH, nx=4, ny=4, layers=2,
        deflection_ratios=(0.5, 1.0, 2.0, 3.0), unload_steps=14)


class TestPlasticBranch:

    def test_pressure_increases_with_deflection(self, plastic):
        factors = [p.load_factor for p in plastic.loading]
        assert all(b > a for a, b in zip(factors, factors[1:]))

    def test_states_stay_inside_the_section(self, plastic):
        capacity = section_moment_capacity(T, SY, 2)["ratio"]
        assert capacity == pytest.approx(1.0)
        for point in plastic.loading + plastic.unloading:
            assert 0.0 <= point.max_moment_ratio <= capacity * (1.0 + 1e-3)

    def test_plastic_strain_accumulates(self, plastic):
        assert plastic.loading[0].max_alpha < plastic.loading[-1].max_alpha
        assert plastic.loading[-1].max_alpha > 1e-3

    def test_zero_pressure_state_is_resolved(self, plastic):
        assert plastic.permanent_set_valid
        residual = plastic.permanent_deflection
        peak = plastic.peak_deflection
        assert residual is not None and 0.0 < residual < peak
        # the terminating unload point must be at (numerically) zero pressure
        lam_end = plastic.loading[-1].load_factor
        assert abs(plastic.unloading[-1].load_factor) <= 2e-3 * lam_end

    def test_permanent_set_withheld_when_bracket_unresolved(self):
        """One bisection cannot resolve λ = 0: the set must be withheld."""
        path = run_patch_plastic_displacement_path(
            A, B, T, young=E, poisson=NU, yield_stress=SY, hardening=10e6,
            patch=PATCH, nx=4, ny=4, layers=2,
            deflection_ratios=(0.5, 2.0), unload_steps=1)
        assert path.permanent_set_valid is False
        assert path.permanent_deflection is None
        assert path.unload_failure is not None


# ---------------------------------------------------------------------------
# 3. Input contract
# ---------------------------------------------------------------------------

class TestInputContract:

    @pytest.mark.parametrize("kwargs, match", [
        (dict(deflection_ratios=()), "must not be empty"),
        (dict(deflection_ratios=(1.0, 0.5)), "strictly increasing"),
        (dict(deflection_ratios=(0.0, 1.0)), "must be positive"),
        (dict(layers=0), "layers must be >= 1"),
        (dict(nx=3), "even element counts"),
    ])
    def test_rejects_invalid_input(self, kwargs, match):
        base = dict(young=E, poisson=NU, yield_stress=SY, hardening=10e6,
                    patch=PATCH, nx=4, ny=4, layers=2, unload_steps=0)
        base.update(kwargs)
        with pytest.raises(ValueError, match=match):
            run_patch_plastic_displacement_path(A, B, T, **base)

    def test_patch_alignment_is_enforced_by_the_mesher(self):
        with pytest.raises(ValueError):
            patch_plate_mesh(2.0, 1.0, T, 12, 6, young=E, poisson=NU,
                             yield_stress=SY, hardening=10e6, layers=2,
                             patch=(0.5, 0.5))


# ---------------------------------------------------------------------------
# 4. Path bookkeeping (no FE): turning point, plateau, tangent ratio
# ---------------------------------------------------------------------------

def _synthetic(pairs):
    path = DisplacementPath(model=None, info={}, elastic_slope=1.0)
    for index, (w, lam) in enumerate(pairs):
        path.loading.append(DisplacementPathPoint(
            centre_deflection=w, load_factor=lam, max_alpha=0.0,
            max_surface_mises=lam * 1e3, max_moment_ratio=0.5,
            newton_iterations=3))
    return path


class TestPathBookkeeping:

    def test_plateau_is_not_a_turning_point(self):
        path = _synthetic([(1.0, 10.0), (2.0, 18.0), (3.0, 19.5), (4.0, 19.9)])
        assert path.limit_is_turning_point is False
        assert path.peak_factor == 19.9
        assert path.plateau_factor == 19.9

    def test_decreasing_branch_is_a_turning_point(self):
        path = _synthetic([(1.0, 10.0), (2.0, 20.0), (3.0, 18.0), (4.0, 15.0)])
        assert path.limit_is_turning_point is True
        assert path.peak_factor == 20.0
        assert path.plateau_factor == 15.0

    def test_tangent_ratio_uses_the_elastic_slope(self):
        path = _synthetic([(1.0, 10.0), (2.0, 20.0), (3.0, 21.0)])
        # dλ/dw = 1 over k0 = 1/1 -> 1/(1/1) ... normalised by 1/k0
        assert path.tangent_ratio == pytest.approx(1.0)

    def test_first_yield_interpolates_the_stress_crossing(self):
        path = _synthetic([(1.0, 10.0), (2.0, 20.0)])
        path.model = type("M", (), {"yield_stress": 15e3})()
        # surface stress = 1e3 λ, so σ_y = 15e3 is met at λ = 15
        assert path.first_yield_factor == pytest.approx(15.0)


# ---------------------------------------------------------------------------
# 5. Queue artifact (skipped until the ladder has run)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not ARTIFACT.exists(), reason="displacement ladder not run yet")
class TestLadderArtifact:

    @pytest.fixture(scope="class")
    def payload(self):
        with open(ARTIFACT) as handle:
            return json.load(handle)

    def test_every_run_is_inside_the_rigid_plastic_bracket(self, payload):
        refs = payload["references"]
        for run in payload["runs"]:
            assert refs["strip_lower"] <= run["plateau_factor"] <= refs["yield_line_upper"]

    def test_reported_numbers_are_finite(self, payload):
        for run in payload["runs"]:
            for key in ("peak_factor", "plateau_factor", "capacity_ratio"):
                assert math.isfinite(run[key])
            assert run["load_points"] >= 2

    def test_mesh_stability_is_reported_not_assumed(self, payload):
        criteria = payload["criteria"]["mesh_stability"]
        assert isinstance(criteria["met"], bool)
        assert criteria["finest_change"] is not None

    def test_permanent_set_withheld_is_explicit(self, payload):
        for run in payload["runs"]:
            if not run["permanent_set_valid"]:
                assert run["permanent_deflection"] is None

@pytest.mark.parametrize("max_increment", [None, .18])
def test_reverse_or_failed_probe_does_not_change_unloading_history(max_increment):
    from scripts.verify_displacement_unload_spring import measure
    row = measure(max_increment=max_increment)
    assert row["failure"] is None
    assert row["estimated_set_m"] == pytest.approx(row["exact_set_m"], abs=.0002)
    assert row["last_committed_offset_m"] == pytest.approx(row["exact_set_m"])
    assert all(p >= -.02 for p in row["accepted_pressure_pa"])
    deflections = row["accepted_deflections_m"]
    assert all(b < a for a, b in zip(deflections, deflections[1:]))
    if max_increment is None:
        assert row["reverse_yield_probes"] > 0
    else:
        assert row["failed_probes"] > 0


def test_zero_load_equilibrium_releases_elastic_plate():
    path = run_patch_plastic_displacement_path(
        A, B, T, young=E, poisson=NU, yield_stress=SY, hardening=10e6, patch=PATCH,
        nx=4, ny=4, layers=2, deflection_ratios=(.2,.4), unload_steps=16,
        zero_load_residual_tolerance=1e-7)
    assert path.unloading[-1].load_factor == 0.
    assert abs(path.permanent_deflection) < 1e-12
    assert path.as_dict()["zero_load_residual_norm"] <= 1e-7


@pytest.mark.parametrize("value", [0., -1., math.inf, math.nan])
def test_zero_load_residual_tolerance_must_be_positive(value):
    with pytest.raises(ValueError, match="positive and finite"):
        _elastic_only(zero_load_residual_tolerance=value)


def test_zero_load_requires_unload_targets():
    with pytest.raises(ValueError, match="requires unloading"):
        _elastic_only(zero_load_residual_tolerance=1e-7)


def test_zero_load_failure_withholds_the_permanent_set(monkeypatch):
    from tensorfem import plate_patch_plastic_displacement as driver
    original = driver.solve_layered_shell4_increment

    def reject_zero(*args, **kwargs):
        if args[2] == 0.:
            raise RuntimeError("unresolved zero-load residual")
        return original(*args, **kwargs)

    monkeypatch.setattr(driver, "solve_layered_shell4_increment", reject_zero)
    path = run_patch_plastic_displacement_path(
        A, B, T, young=E, poisson=NU, yield_stress=SY, hardening=10e6, patch=PATCH,
        nx=4, ny=4, layers=2, deflection_ratios=(.2,.4), unload_steps=16,
        zero_load_residual_tolerance=1e-7)
    assert path.permanent_deflection is None
    assert path.zero_load_residual_norm is None
    assert 'zero-load equilibrium failed' in path.unload_failure
    assert all(point.load_factor > 0. for point in path.unloading)


def test_guard_after_accepted_bisection_keeps_loaded_state():
    from scripts.verify_displacement_partial_loading import plate

    path = plate((.5, 3.))
    last = path.loading[-1]
    assert len(path.loading) == 2
    assert last.max_alpha > 0
    assert any('small-rotation guard' in note for note in path.notes)
    centre = 6 * (4 * 5 + 2) + 2
    assert float(path.displacement[centre]) == pytest.approx(last.centre_deflection, abs=1e-13)
    assert max(float(layer.alpha) for el in path.state.points for gp in el for layer in gp
               ) == pytest.approx(last.max_alpha, abs=1e-13)


def test_hardened_plate_can_exceed_initial_section_moment():
    from scripts.verify_displacement_section_hardening import load_plate

    path = load_plate(1e9)
    assert not path.notes
    endpoint = path.loading[-1]
    assert endpoint.centre_deflection == pytest.approx(12 * path.loading[0].centre_deflection)
    assert endpoint.max_moment_ratio > 1.01 * path.capacity_ratio
    assert 0 < endpoint.critical_moment_ratio <= endpoint.critical_capacity_ratio * 1.001


def test_gauss_fibers_supply_loaded_and_unloaded_diagnostics():
    path = run_patch_plastic_displacement_path(
        A, B, T, young=E, poisson=NU, yield_stress=SY, hardening=1e9,
        patch=PATCH, nx=4, ny=4, layers=3, gauss_thickness=True,
        deflection_ratios=(.5, 1., 2., 3.), unload_steps=18,
        zero_load_residual_tolerance=1e-7)
    assert path.capacity_ratio == pytest.approx(1 + (2/math.sqrt(3)-1)/9)
    assert path.unloading[-1].load_factor == 0.
    assert path.permanent_deflection > 0
    fibers = [fiber for el in path.state.points for gp in el for layer in gp
              for fiber in layer.quadrature_points]
    assert path.unloading[-1].max_alpha == pytest.approx(max(float(f.alpha) for f in fibers))
    assert path.loading[-1].max_surface_mises > SY


def test_sparse_augmented_tangent_can_cross_a_singular_structural_block():
    from tensorfem.plate_patch_plastic_displacement import _augmented_tangent
    from tensorfem.sparse_direct import factorize_sparse

    stiffness = torch.diag(torch.tensor([0., 11., 2.]))
    free = torch.tensor([0, 2])
    equation = torch.tensor([0, -1, 1])
    load = torch.tensor([3., 7., 0.])
    matrix = _augmented_tangent(stiffness.to_sparse(), free, equation, 0, load)
    expected = torch.tensor([[0., 0., -3.], [0., 2., 0.], [1., 0., 0.]])
    torch.testing.assert_close(matrix.to_dense(), expected)
    rhs = torch.tensor([6., 8., .5])
    torch.testing.assert_close(factorize_sparse(matrix).solve(rhs), torch.tensor([.5, 4., -2.]))


def test_sparse_elastic_path_matches_dense():
    dense = _elastic_only()
    sparse = _elastic_only(sparse_tangent=True)
    assert len(sparse.loading) == len(dense.loading)
    for s, d in zip(sparse.loading, dense.loading):
        assert s.load_factor == pytest.approx(d.load_factor, rel=1e-10)
    torch.testing.assert_close(sparse.displacement, dense.displacement, rtol=1e-10, atol=1e-14)
