"""Tests for the discrete mechanism (yield-line LP) upper bound and for the
acceptance-criterion discrimination gate.

The mechanism LP is used as an *independent* yardstick for the closed-form
plastic bounds of ``tensorfem.plate_patch_plastic_limit``; the tests therefore
pin the two cases whose collapse load is known exactly and pin the hinge
assembly against an independently computed dihedral angle.
"""
import numpy as np
import pytest

from scripts.plate_mechanism_lp_bound import _clip_area, mechanism_upper_bound
from tensorfem.plate_patch_plastic_limit import (
    criterion_discrimination,
    plastic_bound_bracket,
    plastic_moment,
    strip_lower_bound,
)

A, B, T = 2.0, 1.0, 0.020
PATCH = (0.5, 0.5)
SY = 400e6


def _independent_dihedral(result, x_slacks):
    """Dihedral of every hinge from node values only (no LP rows involved)."""
    nodes, tris, grads, w = (result["nodes"], result["tris"],
                             result["grads"], result["w"])
    out = []
    for (p, q), members in result["hinge_list"]:
        normal = np.array([nodes[q][1] - nodes[p][1], -(nodes[q][0] - nodes[p][0])])
        normal /= np.linalg.norm(normal)
        slopes = [float((grads[ti] @ normal) @ np.array([w[n] for n in tris[ti]]))
                  for ti, _opp in members]
        out.append(abs(slopes[0] - slopes[1]))
    return np.array(out), np.array(x_slacks)


@pytest.mark.parametrize("n", [6, 8, 12])
def test_square_plate_recovers_exact_johansen_collapse(n):
    """Uniformly loaded simply supported square plate: p_u = 24 m_p/a^2 exactly."""
    res = mechanism_upper_bound(1.0, 1.0, 1.0, (1.0, 1.0), nx=n, ny=n)
    assert res["pressure"] == pytest.approx(24.0, rel=1e-9)


@pytest.mark.parametrize("nx,ny", [(4, 4), (8, 8), (12, 12)])
def test_square_plate_bound_is_never_below_the_exact_load(nx, ny):
    res = mechanism_upper_bound(1.0, 1.0, 1.0, (1.0, 1.0), nx=nx, ny=ny)
    assert res["pressure"] >= 24.0 - 1e-9


def test_hinge_assembly_matches_independent_dihedral():
    """Guards the ``theta = |s1 - s2|`` sign: summing the two triangles'
    coefficient vectors cancels them on symmetric mechanisms and would report a
    zero-dissipation mechanism (p_u = 0)."""
    res = mechanism_upper_bound(2.0, 1.0, 1.0, (0.5, 0.5), nx=8, ny=4)
    indep, slacks = _independent_dihedral(res, res["slacks"])
    assert np.abs(indep - slacks).max() < 1e-9
    assert indep.max() > 0.0


def test_long_plate_bound_sits_inside_the_closed_form_bracket():
    """4x0.5 uniformly loaded plate: the exact one-way value 8 m_p/b^2 = 32 is
    the a -> inf limit, the strip field gives the lower bound 32.5 here, so a
    valid bound must lie above it (and well below the crude one-way guess)."""
    mp = 1.0
    res = mechanism_upper_bound(4.0, 0.5, mp, (4.0, 0.5), nx=16, ny=4)
    lower = 8 * mp / 0.25 + 8 * mp / 16.0
    assert lower <= res["pressure"] < 1.5 * lower


def test_anchor_geometry_bound_is_admissible_but_not_tighter_than_closed_form():
    """The closed-form pyramid ridge is not a grid edge, so at reachable
    resolutions the LP bound is looser than the closed form: the LP confirms the
    closed-form value as the reported reference instead of replacing it."""
    mp = plastic_moment(T, SY)
    res = mechanism_upper_bound(A, B, mp, PATCH, nx=24, ny=12)
    bracket = plastic_bound_bracket(A, B, T, SY, PATCH, terms=3)
    assert res["pressure"] > bracket["tightest_admissible_upper"] * 1.03
    assert res["pressure"] > strip_lower_bound(A, B, T, SY, PATCH)["pressure"]


def test_patch_overlap_area_is_exact():
    inside = np.array([[0.2, 0.2], [0.4, 0.2], [0.2, 0.4]])
    assert _clip_area(inside, 0.1, 0.5, 0.1, 0.5) == pytest.approx(0.02)
    # half of a unit right triangle cut by the vertical line x = 0.5
    half = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert _clip_area(half, 0.5, 2.0, -1.0, 2.0) == pytest.approx(0.125)
    assert _clip_area(inside, 0.5, 0.6, 0.5, 0.6) == 0.0


# ---------------------------------------------------------------------------
# acceptance-criterion discrimination
# ---------------------------------------------------------------------------

def test_discrimination_flags_a_bracket_too_wide_for_the_tolerance():
    gate = criterion_discrimination(upper=2.194, lower=0.6095, tolerance=0.10)
    assert gate["bracket_width_ratio"] == pytest.approx(2.194 / 0.6095)
    assert gate["required_width_ratio"] == pytest.approx(1.0 / 0.9)
    assert gate["best_possible_relative_error"] == 0.0
    assert gate["worst_possible_relative_error"] == pytest.approx(
        1.0 - 0.6095 / 2.194)
    assert gate["discriminative"] is False
    assert gate["verdict"] == "not_discriminative"
    assert gate["required_tightening_factor"] > 3.0


def test_discrimination_accepts_a_tight_bracket():
    gate = criterion_discrimination(upper=1.04, lower=1.0, tolerance=0.10)
    assert gate["discriminative"] is True
    assert gate["verdict"] == "decidable"
    # already tighter than the 1/(1-tol) gate: no tightening required (<= 1)
    assert gate["required_tightening_factor"] <= 1.0


def test_discrimination_rejects_inverted_or_degenerate_brackets():
    with pytest.raises(ValueError):
        criterion_discrimination(upper=1.0, lower=2.0, tolerance=0.10)
    with pytest.raises(ValueError):
        criterion_discrimination(upper=1.0, lower=1.0, tolerance=0.0)


def test_anchor_bracket_is_not_discriminative_for_the_ledger_criterion():
    """GAP-PP-3 acceptance asks for <10 % against the upper bound; with the
    admissible bracket of the anchor geometry the comparison is unresolved."""
    bracket = plastic_bound_bracket(A, B, T, SY, PATCH, terms=3)
    gate = criterion_discrimination(
        upper=bracket["tightest_admissible_upper"],
        lower=bracket["lower_strip"], tolerance=0.10)
    assert gate["verdict"] == "not_discriminative"
    assert gate["worst_possible_relative_error"] > 0.5
def test_exact_bracket_and_strict_tolerance_endpoint():
    assert criterion_discrimination(1, 1, 0.1)["discriminative"]
    boundary = criterion_discrimination(10, 9, 0.1)
    assert not boundary["discriminative"]
    assert boundary["worst_possible_relative_error"] == 0.1


def test_rectangular_patch_roof_reduces_to_apex_and_tightens_anchor_bound():
    from tensorfem.plate_patch_plastic_limit import yield_line_patch_upper_bound

    original = yield_line_patch_upper_bound(A, B, T, SY, PATCH)
    apex = yield_line_patch_upper_bound(A, B, T, SY, PATCH, ridge_end_distance=A/2)
    assert apex["mechanism_volume"] == pytest.approx(original["mechanism_volume"])
    assert apex["internal_work_per_w0"] == pytest.approx(original["internal_work_per_w0"])
    roof = yield_line_patch_upper_bound(A, B, T, SY, PATCH, ridge_end_distance=.9565)
    assert roof["pressure"] < original["pressure"]


@pytest.mark.parametrize("distance", [0., -1., float("nan"), A/2 + .01])
def test_ridge_must_end_inside_the_plate(distance):
    from tensorfem.plate_patch_plastic_limit import yield_line_patch_upper_bound

    with pytest.raises(ValueError):
        yield_line_patch_upper_bound(A, B, T, SY, PATCH, ridge_end_distance=distance)


def test_static_twist_strengthens_central_patch_lower_bound_and_preserves_uniform_control():
    from tensorfem.plate_patch_plastic_limit import patch_twist_lower_bound
    previous = plastic_bound_bracket(A, B, T, SY, PATCH)
    new = plastic_bound_bracket(A, B, T, SY, PATCH, include_static_twist=True)
    assert new['lower_twist'] == pytest.approx(8*SY*T**2/4/(PATCH[0]*PATCH[1]))
    assert new['tightest_admissible_lower'] == new['lower_twist'] > previous['lower_strip']
    assert new['admissible_bracket_width_ratio'] < previous['admissible_bracket_width_ratio']
    uniform = plastic_bound_bracket(A, B, T, SY,(A,B),include_static_twist=True)
    assert uniform['tightest_admissible_lower'] == uniform['lower_strip']
    mises = patch_twist_lower_bound(A,B,T,SY,PATCH,yield_criterion='von_mises')
    assert mises['pressure'] == pytest.approx(new['lower_twist']/3**.5)


def test_combined_static_field_meets_square_kinematic_limit_and_is_axis_invariant():
    from tensorfem.plate_patch_plastic_limit import combined_patch_lower_bound
    square = combined_patch_lower_bound(1.,1.,T,SY,(1.,1.))
    assert square['pressure'] == pytest.approx(24*square['m_p'])
    mixed = combined_patch_lower_bound(A,B,T,SY,(1.,.25))
    swapped = combined_patch_lower_bound(B,A,T,SY,(.25,1.))
    assert mixed['pressure'] == pytest.approx(swapped['pressure'])
    assert mixed['p_y'] == pytest.approx(swapped['p_x'])
    assert 0 < mixed['y_strip_fraction'] < 1


def test_clipped_affine_work_off_centre():
    from scripts.plate_mechanism_lp_bound import _clip_load_weights

    # Right triangle x>=1/2 occupies area 1/8 with centroid (2/3,1/6).
    triangle = np.array([[0., 0.], [1., 0.], [0., 1.]])
    expected = np.array([1/6, 2/3, 1/6]) / 8
    for order in ([0, 1, 2], [1, 0, 2]):
        weights = _clip_load_weights(triangle[order], .5, 1., 0., 1.)
        np.testing.assert_allclose(weights, expected[order], atol=1e-15)


def test_central_ridge_point_and_segment_meshes():
    from scripts.plate_mechanism_lp_bound import ridge_mechanism_upper_bound

    for d, base_triangles in [(0.5, 4), (.35, 6)]:
        base = ridge_mechanism_upper_bound(1., 1., 1., (.5, .5), d)
        fine = ridge_mechanism_upper_bound(1., 1., 1., (.5, .5), d, levels=1)
        assert len(base['tris']) == base_triangles
        assert len(fine['tris']) == 6 * base_triangles
        assert fine['pressure'] <= base['pressure'] + 1e-10
        assert fine['pressure'] > 0
    with pytest.raises(ValueError):
        ridge_mechanism_upper_bound(1., 1., 1., (1., 1.), .51)


def test_airy_patch_field_yield_scaling_and_transposition():
    from tensorfem.plate_patch_plastic_limit import airy_patch_lower_bound, patch_twist_lower_bound

    args = (2., 1., .02, 374.2e6, (.5, .25))
    zero = airy_patch_lower_bound(*args, (.2, .1), 0.)
    assert zero['pressure'] == pytest.approx(patch_twist_lower_bound(*args)['pressure'])
    original = airy_patch_lower_bound(*args, (.2, .1), .002)['pressure']
    rotated = airy_patch_lower_bound(1., 2., .02, 374.2e6, (.25, .5), (.1, .2), .002)
    assert original == pytest.approx(rotated['pressure'])
    with pytest.raises(ValueError):
        airy_patch_lower_bound(*args, (.2, .2), .002)


def test_joint_principal_moments_preserve_control_and_improve_patch_bound():
    from tensorfem.plate_patch_plastic_limit import airy_patch_lower_bound

    args = (2., 1., .020, 374.2e6, (.5, .5), (.2, 1/6))
    assert airy_patch_lower_bound(*args, 0.) == airy_patch_lower_bound(*args, 0., exact_principal=True)
    corner = airy_patch_lower_bound(*args, .25*.125/8, exact_principal=True)
    envelope = airy_patch_lower_bound(*args, .25*.125/8)
    assert corner['pressure'] == pytest.approx(1343051.891082)
    assert corner['pressure'] > envelope['pressure']


def test_combined_airy_modes_retain_a_static_lower_bound():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    pressure = static_patch_moment_basis(2.,1.,.02,374.2e6,(.5,.5))['pressure_Pa']
    assert 1.53e6 < pressure < 2.049e6
    rotated = static_patch_moment_basis(1.,2.,.02,374.2e6,(.5,.5))['pressure_Pa']
    assert rotated == pytest.approx(pressure,rel=1e-9)
    with pytest.raises(ValueError):
        static_patch_moment_basis(2.,1.,.02,374.2e6,(.5,1.1))
    first = static_patch_moment_basis(2., 1., .02, 374.2e6, (.5, .5),
                                      refine_directions=True, certified_fit_budget=1)
    assert first['selected_fit'] == 0 and first['direction_refinements'] == 0
    assert first['pressure_Pa'] == pytest.approx(pressure)
    with pytest.raises(ValueError, match="budget"):
        static_patch_moment_basis(2., 1., .02, 374.2e6, (.5, .5), certified_fit_budget=0)
    three = static_patch_moment_basis(1., 1., .02, 374.2e6, (1., 1.),
                                      initial_directions=3, refine_directions=True, certified_fit_budget=12)
    assert 0 < three['pressure_Pa'] <= 898080. * (1+1e-12)
    assert three['initial_yield_inequalities'] == 6*three['control_tensors']
    with pytest.raises(ValueError, match="directions"):
        static_patch_moment_basis(1., 1., .02, 374.2e6, (1., 1.), initial_directions=2)


def test_directional_fit_tolerance_is_distinct_from_plate_collapse_interval():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    args = (1., 1., .02, 374.2e6, (1., 1.))
    options = dict(refine_directions=True, certified_fit_budget=12, initial_directions=6)
    result = static_patch_moment_basis(*args, **options, relative_fit_tolerance=.05)
    assert result['fit_tolerance_met'] is True
    assert result['direction_refinements'] < options['certified_fit_budget']-1
    assert result['relative_fit_gap'] == pytest.approx(
        1 - result['pressure_Pa']/result['directional_lp_objective_Pa'], abs=1e-12)
    for invalid in (0., -1., 1., float('nan')):
        with pytest.raises(ValueError, match='tolerance'):
            static_patch_moment_basis(*args, **options, relative_fit_tolerance=invalid)
    with pytest.raises(ValueError, match='budget'):
        static_patch_moment_basis(*args, relative_fit_tolerance=.01)


def test_bisected_moment_controls_match_de_casteljau_at_material_breaks():
    from tensorfem.plate_patch_moment_basis import _moment_controls

    args = (2., 1., .5, .25, [(.2,.1)], [(.5,.5)])
    xs = [0., .2, .25, 1.]
    ys = [0., .1, .125, .25, .5]
    coarse = _moment_controls(*args).reshape(len(xs)-1,len(ys)-1,3,3,3,-1)
    fine = _moment_controls(*args,bisect=True).reshape(2*(len(xs)-1),2*(len(ys)-1),3,3,3,-1)
    left = np.array([[1.,0.,0.],[.5,.5,0.],[.25,.5,.25]])
    right = left[::-1,::-1]
    for i, tx in enumerate((left,right)):
        for j, ty in enumerate((left,right)):
            reference = np.einsum('ak,bl,xyklmn->xyabmn',tx,ty,coarse)
            np.testing.assert_allclose(fine[i::2,j::2],reference,rtol=1e-13,atol=1e-13)


def test_initial_moment_field_recertifies_against_new_strength_and_ignores_claimed_pressure():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    options = dict(refine_directions=True, certified_fit_budget=2, initial_directions=6)
    args = (2., 1., .02, 374.2e6, (.5,.5))
    field = static_patch_moment_basis(*args, **options)
    seed = dict(field, pressure_Pa=1.e30)
    output = static_patch_moment_basis(2., 1., .02, 2*374.2e6, (.5,.5), initial_field=seed, **options)
    assert output['initial_field_pressure_Pa'] == pytest.approx(2*field['pressure_Pa'], rel=1e-12)
    assert output['pressure_Pa'] >= output['initial_field_pressure_Pa']*(1-1e-12)
    assert output['initial_field_cuts'] > 0
    with pytest.raises(ValueError, match='same potential'):
        static_patch_moment_basis(*args, initial_field=dict(seed, core_halfwidths_m=[]), **options)
    with pytest.raises(ValueError, match='amplitudes'):
        static_patch_moment_basis(*args, initial_field=dict(seed, airy_amplitudes_N=[]), **options)
    with pytest.raises(ValueError, match='budget'):
        static_patch_moment_basis(*args, initial_field=seed)

def test_extending_potential_basis_preserves_seed_lower_bound():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    args = (2.,1.,.02,374.2e6,(.5,.25))
    opts = dict(initial_directions=6, refine_directions=True, certified_fit_budget=1)
    original = static_patch_moment_basis(*args, **opts)
    extended = static_patch_moment_basis(*args, **opts, initial_field=original,
                                         additional_core_halfwidths=[(.125,.0625),(.125,.0625)])
    assert len(extended['airy_amplitudes_N']) == len(original['airy_amplitudes_N'])+1
    assert extended['initial_field_pressure_Pa'] >= original['pressure_Pa']*(1.-1e-12)
    assert extended['pressure_Pa'] >= extended['initial_field_pressure_Pa']*(1.-1e-12)
    for size in ((0.,.25),(1.01,.1),(.5,float('nan'))):
        with pytest.raises(ValueError, match='half-widths'):
            static_patch_moment_basis(*args, **opts, additional_core_halfwidths=[size])


def test_patch_fitted_triangles_partition_the_load_and_preserve_ridge():
    from scripts.plate_mechanism_lp_bound import ridge_mechanism_upper_bound

    for patch in ((.5,.5),(1.,.25),(2.,1.)):
        base = ridge_mechanism_upper_bound(2.,1.,1.,patch,.75)
        fit = ridge_mechanism_upper_bound(2.,1.,1.,patch,.75,fit_patch_edges=True)
        assert fit['pressure'] <= base['pressure'] * (1+1e-10)
        loaded = total = 0.
        for tri in fit['tris']:
            pts = fit['nodes'][list(tri)]
            e, f = pts[1:] - pts[0]
            area = (e[0]*f[1]-e[1]*f[0])/2
            assert area > 0.
            total += area
            for axis,span,width in ((0,2.,patch[0]),(1,1.,patch[1])):
                for line in ((span-width)/2,(span+width)/2):
                    assert not pts[:,axis].min() < line < pts[:,axis].max()
            if np.all(abs(pts.mean(axis=0)-[1.,.5]) <= np.asarray(patch)/2):
                loaded += area
        assert total == pytest.approx(2.)
        assert loaded == pytest.approx(patch[0]*patch[1])


def test_signed_patch_field_is_recertified_with_positive_total_pressure():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    args = (2., 1., .02, 374.2e6, (.5,.5))
    options = dict(refine_directions=True, certified_fit_budget=2, initial_directions=6)
    seed = static_patch_moment_basis(*args, **options)
    seed.update(x_strip_pressure_Pa=-100., y_strip_pressure_Pa=100.,
                twist_pressure_Pa=1e5)
    with pytest.raises(ValueError, match="nonnegative pressure components"):
        static_patch_moment_basis(*args, initial_field=seed, **options)
    fit = static_patch_moment_basis(*args, initial_field=seed, signed_load_components=True, **options)
    assert fit['pressure_Pa'] >= fit['initial_field_pressure_Pa']*(1-1e-12)
    assert fit['pressure_Pa'] == pytest.approx(sum(fit[k] for k in (
        'twist_pressure_Pa', 'x_strip_pressure_Pa', 'y_strip_pressure_Pa')))


def test_normal_redistribution_extends_seed_without_losing_its_certificate():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    args = (2.,1.,.02,374.2e6,(.5,.5))
    opts = dict(refine_directions=True, certified_fit_budget=4, initial_directions=6)
    seed = static_patch_moment_basis(*args, **opts)
    fit = static_patch_moment_basis(*args, initial_field=seed, normal_redistribution=True, **opts)
    assert fit['pressure_Pa'] >= seed['pressure_Pa']*(1.-1e-12)
    assert len(fit['normal_redistribution_N']) == len(fit['core_halfwidths_m'])
    replay = static_patch_moment_basis(*args, initial_field=fit, normal_redistribution=True, **opts)
    assert replay['initial_field_pressure_Pa'] == pytest.approx(fit['pressure_Pa'])
    with pytest.raises(ValueError, match='initial normal redistribution'):
        static_patch_moment_basis(*args, initial_field=fit, **opts)


def test_seed_field_accepts_trailing_redistribution_rectangles_only():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    args = (2.,1.,.02,374.2e6,(.5,.5))
    opts = dict(refine_directions=True, certified_fit_budget=2, initial_directions=6,
                normal_redistribution=True)
    original = [(.25,.5)]
    seed = static_patch_moment_basis(*args, redistribution_patches=original, **opts)
    fit = static_patch_moment_basis(*args, redistribution_patches=original+[(1.,.25)],
                                    initial_field=seed, **opts)
    assert fit['initial_field_pressure_Pa'] >= seed['pressure_Pa']*(1-1e-12)
    assert len(fit['strip_minus_twist_Pa']) == 2
    with pytest.raises(ValueError, match='redistribution rectangles'):
        static_patch_moment_basis(*args, redistribution_patches=[(1.,.25)]+original,
                                  initial_field=seed, **opts)



def test_static_field_retries_a_numerical_lp_failure_with_identical_constraints(monkeypatch):
    import scipy.optimize
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    original = scipy.optimize.linprog
    attempts = []

    def simulate_stalled_simplex(objective, *, method, **constraints):
        attempts.append((method, constraints))
        if method == "highs":
            return scipy.optimize.OptimizeResult(success=False, status=4, message="numerical failure")
        assert constraints["A_ub"] is attempts[0][1]["A_ub"]
        assert constraints["b_ub"] is attempts[0][1]["b_ub"]
        assert constraints["bounds"] == attempts[0][1]["bounds"]
        return original(objective, method=method, **constraints)

    monkeypatch.setattr(scipy.optimize, "linprog", simulate_stalled_simplex)
    fit = static_patch_moment_basis(A, B, T, SY, PATCH, initial_directions=6)
    assert [method for method, _ in attempts] == ["highs", "highs-ipm"]
    assert fit["pressure_Pa"] > 0


def test_fixed_field_pressure_matches_simply_supported_strip():
    from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval
    field = dict(core_halfwidths_m=[(.5,.25)], airy_amplitudes_N=[0.],
                 twist_pressure_Pa=0., x_strip_pressure_Pa=100., y_strip_pressure_Pa=0.)
    result = fixed_field_pressure_interval(2., 1., .02, 374.2e6, (2., 1.), field)
    pressure = 8 * (374.2e6 * .02**2 / 4) / 2**2
    assert result["fixed_field_lower_Pa"] == pytest.approx(pressure)
    assert result["fixed_field_upper_Pa"] == pytest.approx(pressure)
    assert result["subdivisions"] == 0


def test_fixed_field_subdivision_tightens_the_recorded_full_plate_field():
    import json
    from pathlib import Path
    from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval
    path = Path(__file__).resolve().parents[1] / "docs/assets/gap_pp3_von_karman/dh36-crossed-patch-extents.json"
    row, = [r for r in json.loads(path.read_bytes()) if r["plate_m"] == r["patch_m"] == [2., 1.]]
    args = (2., 1., .02, 374.2e6, (2., 1.), row["field"])
    parent = fixed_field_pressure_interval(*args, max_subdivisions=0)
    fine = fixed_field_pressure_interval(*args)
    assert parent["fixed_field_lower_Pa"] <= fine["fixed_field_lower_Pa"]
    assert fine["fixed_field_upper_Pa"] <= parent["fixed_field_upper_Pa"] + 1e-6
    assert fine["fixed_field_lower_Pa"] > row["lower_Pa"] + 100.
    assert fine["relative_interval"] <= 1e-8
    assert fine["fixed_field_upper_Pa"] < row["upper_Pa"]


def test_crossed_potential_cores_keep_seed_order_and_rescale():
    from tensorfem.plate_patch_moment_basis import static_patch_moment_basis

    args = (2., 1., .02, 374.2e6, (.5, .5))
    opts = dict(additional_core_halfwidths=[(.08, .13)], signed_load_components=True,
                normal_redistribution=True, certified_fit_budget=2, initial_directions=6,
                refine_directions=True)
    initial = static_patch_moment_basis(*args, **opts)
    updated = static_patch_moment_basis(*args, **opts, cross_core_extents=True, initial_field=initial)
    old = initial["core_halfwidths_m"]
    new = updated["core_halfwidths_m"]
    assert new[:len(old)] == old
    assert len(set(new)) == len(new) == 16
    assert updated["initial_field_pressure_Pa"] == pytest.approx(initial["pressure_Pa"])
    assert updated["pressure_Pa"] >= initial["pressure_Pa"]*(1-1e-12)


@pytest.mark.parametrize("level", [0,1])
def test_rotated_ridge_preserves_upper_bound_and_returns_physical_coordinates(level):
    from scripts.plate_mechanism_lp_bound import ridge_mechanism_upper_bound

    old = ridge_mechanism_upper_bound(2.4,.75,1.,(.6,.375),.7,levels=level,fit_patch_edges=True)
    rotated = ridge_mechanism_upper_bound(.75,2.4,1.,(.375,.6),.7,levels=level,
                                          fit_patch_edges=True,ridge_axis="y")
    assert rotated["pressure"] == pytest.approx(old["pressure"],rel=1e-10)
    np.testing.assert_allclose(rotated["nodes"].max(axis=0),[.75,2.4])
    assert any(np.allclose(point,[.375,.7]) for point in rotated["nodes"])


def test_ridge_end_distance_is_checked_against_selected_axis():
    from scripts.plate_mechanism_lp_bound import ridge_mechanism_upper_bound
    with pytest.raises(ValueError,match="dimensions"):
        ridge_mechanism_upper_bound(2.4,.75,1.,(.6,.375),.7,ridge_axis="y")
    with pytest.raises(ValueError,match="axis"):
        ridge_mechanism_upper_bound(2.4,.75,1.,(.6,.375),.1,ridge_axis="z")
