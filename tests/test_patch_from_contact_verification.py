"""Regression + independent cross-check tests for ``patch_from_contact``.

These guard the two defects fixed in mission m20624 (see
``docs/VERIFY-patch-from-contact-units.md``):

* the end-to-end chain (contact -> projected load -> plate solve) re-applied the
  consistent nodal *forces* [N] as *pressures* [Pa], scaling the applied load by
  one element area (deflections off by ~144x at nx=12);
* the projection used global inverse-distance weighting, which inflated the
  patch force by +24 % ... +666 % instead of reproducing the contact force.

The checks below assert physics, not just execution: an exact uniform case, the
projected force, and the peak bending stress against the independent Kirchhoff
Navier series / the independent finite-element path in
``tensorfem.ice_panel_patch_contact``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import tensorfem.patch_from_contact as P
import tensorfem.ice_panel_patch_contact as IC
from tensorfem.plate_mindlin import solve_plate_on_winkler_foundation

SIDE = 1.0
E = 2.06e11
NU = 0.3
T = 0.01


def _uniform_contact(nx: int, pressure: float) -> P.ContactPressureData:
    nodes, _ = P.structured_square_mesh(nx, SIDE, dtype=torch.float64)
    xn = nodes.numpy()
    return P.ContactPressureData(
        node_positions=xn.copy(),
        normal_pressures=np.full(xn.shape[0], pressure),
        contact_area=SIDE ** 2,
    )


def test_uniform_plate_end_to_end_equals_direct_solve():
    """A uniform contact field must reproduce a direct uniform-pressure solve."""
    nx, k, p0 = 12, 1.0e7, 1.0e6
    direct = solve_plate_on_winkler_foundation(nx, SIDE, E, NU, T, k, p0)
    w_direct = float(np.max(np.abs(direct.displacement[0::3].numpy())))

    result, patch = P.contact_pressure_to_plate_load(
        _uniform_contact(nx, p0), nx, SIDE, E, NU, T, k,
    )
    w_chain = float(np.max(np.abs(result.displacement[0::3].numpy())))
    assert w_chain == pytest.approx(w_direct, rel=1e-8)
    assert patch.metadata["load_balance_rel"] == pytest.approx(0.0, abs=1e-10)


def test_legacy_force_as_pressure_defect_is_gone():
    """The load vector entries are forces [N]; re-using them as [Pa] is wrong.

    Documents the fixed defect: the legacy chain reproduced a deflection equal to
    ``element_area x`` the correct one.
    """
    nx, k, p0 = 12, 1.0e7, 1.0e6
    direct = solve_plate_on_winkler_foundation(nx, SIDE, E, NU, T, k, p0)
    w_direct = float(np.max(np.abs(direct.displacement[0::3].numpy())))
    nodes, elements = P.structured_square_mesh(nx, SIDE, dtype=torch.float64)
    nodes_np, elements_np = nodes.numpy(), elements.numpy()
    patch = P.patch_from_contact(_uniform_contact(nx, p0), nodes_np, elements_np)

    legacy_fn = P._build_pressure_callable_from_nodes(nodes_np, patch.load_vector[0::3])
    legacy = solve_plate_on_winkler_foundation(nx, SIDE, E, NU, T, k, legacy_fn)
    w_legacy = float(np.max(np.abs(legacy.displacement[0::3].numpy())))

    ratio = w_legacy / w_direct
    element_area = (SIDE / nx) ** 2
    assert ratio == pytest.approx(element_area, rel=0.02)
    # the fixed chain carries the nodal pressure field [Pa], not the forces
    assert patch.nodal_pressures is not None
    assert np.allclose(patch.nodal_pressures, p0, rtol=1e-12)


@pytest.mark.parametrize("name,peak,sigma", [
    ("mild", 5.0e6, 0.15),
    ("moderate", 8.0e6, 0.10),
    ("sharp", 15.0e6, 0.05),
])
def test_projection_conserves_the_contact_force(name, peak, sigma):
    """Projected patch force must equal the analytical Gaussian force (<2 %)."""
    nx = 12
    pos, pres = P._gaussian_contact_grid(0.5, 0.5, sigma, sigma, peak, SIDE, 41)
    data = P.ContactPressureData(
        node_positions=pos, normal_pressures=pres,
        contact_area=2.0 * math.pi * sigma * sigma,
    )
    nodes, elements = P.structured_square_mesh(nx, SIDE, dtype=torch.float64)
    res = P.patch_from_contact(data, nodes.numpy(), elements.numpy())
    analytic = peak * 2.0 * math.pi * sigma * sigma
    assert res.metadata["projection_method"] == "exact_subcell_splitting"
    # exact sub-cell splitting: the projected force equals the trapezoid
    # integral of the bilinear contact field (the contact force itself)
    assert res.metadata["force_error_rel"] < 1e-10
    assert res.total_force == pytest.approx(analytic, rel=2e-2)


def test_projection_conserves_force_for_coarse_and_fine_contact_data():
    """Contact-data refinement must keep the projected force within a few percent.

    The residual is dominated by the plate-mesh smearing of the patch tail, not
    by the contact resolution, so it is not required to be monotone.
    """
    peak, sigma = 15.0e6, 0.05
    nodes, elements = P.structured_square_mesh(12, SIDE, dtype=torch.float64)
    analytic = peak * 2.0 * math.pi * sigma * sigma
    errors = []
    for n_per_axis in (21, 41, 81):
        pos, pres = P._gaussian_contact_grid(0.5, 0.5, sigma, sigma, peak, SIDE, n_per_axis)
        data = P.ContactPressureData(pos, pres, 2.0 * math.pi * sigma * sigma)
        res = P.patch_from_contact(data, nodes.numpy(), elements.numpy())
        errors.append(abs(res.total_force / analytic - 1.0))
    assert max(errors) < 5.0e-2
    assert min(errors) < 2.0e-2


def test_scan_reports_peak_stress_and_force_balance():
    # plate_nx=16: on an nx=8 mesh the peak stress is a coarse-grid quantity
    # and the projected-vs-analytic-field comparison is dominated by the plate
    # discretisation, not by the contact-data discretisation.
    scan = P.scan_contact_configurations(
        plate_nx=16, plate_side=SIDE, young=E, poisson=NU,
        thickness=T, winkler_k=1.0e7, n_contact_per_axis=41,
    )
    cfgs = scan["configurations"]
    assert len(cfgs) >= 3
    for cfg in cfgs:
        for key in ("peak_stress_projected", "peak_stress_uniform",
                    "delta_nonuniform_over_uniform_pct", "projection_error_pct"):
            assert key in cfg
        assert cfg["peak_stress_projected"]["sigma_x_MPa"] > 0.0
        assert cfg["peak_stress_uniform"]["sigma_x_MPa"] > 0.0
        for val in cfg["delta_nonuniform_over_uniform_pct"].values():
            assert math.isfinite(val)
        # the chain is force-consistent to machine precision
        assert abs(cfg["load_balance_rel"]) < 1e-10
        # and the contact data discretisation error stays a fraction of a percent
        assert abs(cfg["projection_error_pct"]["sigma_x"]) < 3.0
    summary = scan["summary"]
    assert summary["all_configurations_valid"] is True
    assert summary["max_abs_load_balance_rel"] < 1e-10
    assert summary["n_configurations"] >= 3


# ---------------------------------------------------------------------------
# Independent cross-check: Kirchhoff Navier series + the ice_panel_patch_contact FEM
# ---------------------------------------------------------------------------
def _navier_sigma(contact_patch, x: float, y: float) -> float:
    mom = IC.navier_rect_moments(
        contact_patch, SIDE, SIDE, young=E, poisson=NU, thickness=T, x=x, y=y,
    )
    return 6.0 * abs(mom["moment_x"]) / T ** 2 / 1e6


def test_uniform_patch_peak_stress_matches_navier_series():
    """Uniform 0.4x0.4 patch, 40 kN, free (k=0) SSSS square plate, nx=16."""
    half, force, nx = 0.2, 4.0e4, 16
    p0 = force / (4.0 * half * half)
    xs = np.linspace(0.5 - half, 0.5 + half, 9)
    ys = np.linspace(0.5 - half, 0.5 + half, 9)
    XX, YY = np.meshgrid(xs, ys)
    data = P.ContactPressureData(
        node_positions=np.column_stack([XX.ravel(), YY.ravel()]),
        normal_pressures=np.full(XX.size, p0),
        contact_area=4.0 * half * half,
    )
    sol, patch_res = P.contact_pressure_to_plate_load(data, nx, SIDE, E, NU, T, 0.0)
    stress = P.peak_stresses(sol)

    patch = IC.uniform_patch_pressure(
        total_force=force, centre=(0.5, 0.5), half_x=half, half_y=half,
        panel=(SIDE, SIDE), grid=33,
    )
    ref = _navier_sigma(patch, *stress["sigma_x_at_m"])
    # The uniform patch has a *discontinuous* edge pressure.  Since the exact
    # sub-cell splitting projection (m21619) the applied force is the contact
    # force to machine precision, so the residual is pure FEM discretisation
    # error of the Mindlin Q4 SRI plate at nx=16 (a few percent, converging
    # with the mesh -- see test_step_patch_fem_converges_to_navier).
    assert stress["sigma_x_MPa"] == pytest.approx(ref, rel=1.0e-1)
    # and the chain is force-conserving for the step patch (the old bilinear
    # nodal reconstruction inflated the force by ~20 % at this mesh)
    assert patch_res.metadata["load_balance_rel"] < 1e-10
    assert patch_res.total_force == pytest.approx(force, rel=1e-10)


def test_step_patch_projection_is_force_conserving():
    """A discontinuous (step) patch must project to the contact force exactly.

    Regression guard for the m21619 fix: the legacy chain re-integrated the
    bilinear reconstruction of the nodal pressures, which smears the step edge
    over one element and inflated the applied force by ~20 % at nx=16
    (peak stress +12.8 % vs the Navier series, failing the 10 % gate).
    """
    half, force, nx = 0.2, 4.0e4, 16
    p0 = force / (4.0 * half * half)
    xs = np.linspace(0.5 - half, 0.5 + half, 9)
    ys = np.linspace(0.5 - half, 0.5 + half, 9)
    XX, YY = np.meshgrid(xs, ys)
    data = P.ContactPressureData(
        node_positions=np.column_stack([XX.ravel(), YY.ravel()]),
        normal_pressures=np.full(XX.size, p0),
        contact_area=4.0 * half * half,
    )
    nodes, elements = P.structured_square_mesh(nx, SIDE, dtype=torch.float64)
    res = P.patch_from_contact(data, nodes.numpy(), elements.numpy())
    assert res.metadata["projection_method"] == "exact_subcell_splitting"
    assert res.total_force == pytest.approx(force, rel=1e-10)
    assert res.metadata["force_error_rel"] < 1e-10


def test_step_patch_fem_converges_to_navier():
    """With the force-conserving projection the FEM error is discretisation only.

    The FEM-vs-Navier peak-stress error must shrink as the mesh is refined
    (O(h) for the step load) and be well below the legacy +12.8 % at nx=16.
    """
    half, force = 0.2, 4.0e4
    p0 = force / (4.0 * half * half)
    xs = np.linspace(0.5 - half, 0.5 + half, 9)
    ys = np.linspace(0.5 - half, 0.5 + half, 9)
    XX, YY = np.meshgrid(xs, ys)
    data = P.ContactPressureData(
        node_positions=np.column_stack([XX.ravel(), YY.ravel()]),
        normal_pressures=np.full(XX.size, p0),
        contact_area=4.0 * half * half,
    )
    patch = IC.uniform_patch_pressure(
        total_force=force, centre=(0.5, 0.5), half_x=half, half_y=half,
        panel=(SIDE, SIDE), grid=33,
    )
    errors = []
    for nx in (16, 24, 32):
        sol, _ = P.contact_pressure_to_plate_load(data, nx, SIDE, E, NU, T, 0.0)
        stress = P.peak_stresses(sol)
        ref = _navier_sigma(patch, *stress["sigma_x_at_m"])
        errors.append(abs(stress["sigma_x_MPa"] / ref - 1.0))
    assert errors[0] < 5.0e-2          # nx=16: a few percent, not +12.8 %
    assert errors[2] < errors[0]        # converging
    assert errors[-1] < 2.0e-2          # nx=32: under 2 %


def _gaussian_case(peak=2.0e6, sigma_p=0.08, grid=33):
    """Non-uniform Gaussian contact case shared by the checks below.

    The contact grid spans +-3 sigma; the nodal pressures are the exact Gaussian
    samples, so the only "input" error is the finite grid extent.
    """
    pos, pres = P._gaussian_contact_grid(0.5, 0.5, sigma_p, sigma_p, peak, SIDE, grid)
    data = P.ContactPressureData(
        node_positions=pos,
        normal_pressures=pres,
        contact_area=2.0 * math.pi * sigma_p ** 2,
    )
    xg = np.unique(np.round(pos[:, 0], 12))
    yg = np.unique(np.round(pos[:, 1], 12))
    return data, pres.reshape(yg.size, xg.size).T, xg, yg


def _navier_patch(xg, yg, pressure_xy, total_force, peak_pressure):
    """Kirchhoff-Navier reference patch holding exactly the contact pressures."""
    return IC.ContactPatch(
        x=torch.as_tensor(xg, dtype=torch.float64),
        y=torch.as_tensor(yg, dtype=torch.float64),
        pressure=torch.as_tensor(pressure_xy, dtype=torch.float64),
        total_force=total_force,
        contact_area=float((xg[-1] - xg[0]) * (yg[-1] - yg[0])),
        peak_pressure=peak_pressure,
        centroid=(0.5 * (xg[0] + xg[-1]), 0.5 * (yg[0] + yg[-1])),
        approach=0.0,
        opening=torch.zeros((yg.size, xg.size), dtype=torch.float64),
        residual=0.0,
        config={"kind": "verification"},
    )


def _navier_peak_sigma(contact_patch):
    """Peak Kirchhoff bending stress from the series; peak sits at the patch centre."""
    centre = _navier_sigma(contact_patch, 0.5, 0.5)
    for dx in (-0.02, 0.02):
        for dy in (-0.02, 0.02):
            assert centre > _navier_sigma(contact_patch, 0.5 + dx, 0.5 + dy)
    return centre


def test_gaussian_patch_projection_conserves_force_and_centroid():
    """What the *projection* is responsible for: force, centroid, load spread.

    The contact grid is symmetric, so the projected nodal forces must sum to the
    contact force and sit on the patch centre to machine precision at every
    mesh.  The load spread (mean square radius about the centre) must converge
    to the analytic ``2*sigma^2`` of the Gaussian as h -> 0.  These three
    quantities are independent of the FE solution, so they separate *projection*
    error from *discretisation* error.
    """
    sigma_p = 0.08
    data, pressure_xy, xg, yg = _gaussian_case(sigma_p=sigma_p)
    contact_force = float(np.trapezoid(np.trapezoid(pressure_xy, yg, axis=1), xg))
    radii = []
    for nx in (8, 16, 32):
        nodes, elements = P.structured_square_mesh(nx, SIDE, dtype=torch.float64)
        patch = P.patch_from_contact(data, nodes.numpy(), elements.numpy())
        nodal = patch.load_vector[0::3]
        xy = nodes.numpy()
        total = float(nodal.sum())
        assert total == pytest.approx(contact_force, rel=1e-12)
        assert abs(float((nodal * xy[:, 0]).sum()) / total - 0.5) < 1e-12
        assert abs(float((nodal * xy[:, 1]).sum()) / total - 0.5) < 1e-12
        spread = ((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)
        radii.append(float((nodal * spread).sum()) / total)
    # load smearing must vanish with h and land on the analytic 2*sigma^2
    assert radii[0] > radii[1] > radii[2]
    assert radii[-1] == pytest.approx(2.0 * sigma_p ** 2, rel=5e-2)


def test_gaussian_patch_peak_stress_converges_to_navier_series():
    """Peak bending stress of the non-uniform patch vs the Kirchhoff series.

    Defect fixed here (mission m23174): the previous version of this check
    asserted 2 % at nx=16 and failed on main (859.88 MPa vs 897.46 MPa,
    -4.19 %).  A 2 % tolerance at h/sigma ~ 0.8 asks a Q4 mesh to resolve a
    Gaussian it cannot; the projected load is *exact* (force error 1e-15, see
    the projection check above), so the residual is pure FE discretisation.
    The honest gate is a mesh study -- measured numbers in
    ``artifacts/patch_from_contact_gauss_convergence.json``:

        nx   FEM peak [MPa]   series peak   rel. error
         8        730.44        920.37      -20.64 %
        16        859.88        920.37       -6.57 %
        32        904.18        920.37       -1.76 %
        48        913.08        920.37       -0.79 %   (order 32->48: 1.97)
    """
    peak, sigma_p = 2.0e6, 0.08
    data, pressure_xy, xg, yg = _gaussian_case(peak=peak, sigma_p=sigma_p)
    meshes = (8, 16, 32)
    errors, fem, stresses, refs = [], [], {}, []
    for nx in meshes:
        sol, patch = P.contact_pressure_to_plate_load(data, nx, SIDE, E, NU, T, 0.0)
        stress = P.peak_stresses(sol)
        ref = _navier_peak_sigma(
            _navier_patch(xg, yg, pressure_xy, float(patch.total_force), peak)
        )
        stresses[nx] = (stress, float(patch.total_force))
        refs.append(ref)
        fem.append(stress["sigma_x_MPa"])
        errors.append(abs(stress["sigma_x_MPa"] / ref - 1.0))

    # monotone convergence, ~2nd order in h
    assert all(e2 < e1 for e1, e2 in zip(errors, errors[1:]))
    order = math.log(errors[1] / errors[2]) / math.log(2.0)
    assert 1.4 < order < 2.6
    # the coarse mesh is documented, not hidden: bound it, then gate the fine one
    assert errors[1] < 8.0e-2           # nx=16: measured -6.57 %
    assert errors[2] < 2.0e-2           # nx=32: measured -1.76 % (2 % gate)
    # the FEM peak rises monotonically to the series peak from below (no overshoot)
    assert fem[0] < fem[1] < fem[2]
    assert all(f < r for f, r in zip(fem, refs))
    assert refs[0] == pytest.approx(refs[-1], rel=1e-12)   # same series peak

    # also against the series sampled at the FEM peak location: -4.19 % at nx=16
    stress16, force16 = stresses[16]
    ref_at_peak = _navier_sigma(
        _navier_patch(xg, yg, pressure_xy, force16, peak),
        *stress16["sigma_x_at_m"],
    )
    assert stress16["sigma_x_MPa"] == pytest.approx(ref_at_peak, rel=6.0e-2)


def test_two_independent_fem_paths_agree_for_the_same_patch():
    """This module vs ice_panel_patch_contact (exact conservative projection)."""
    peak, sigma_p, nx, grid = 2.0e6, 0.08, 16, 33
    pos, pres = P._gaussian_contact_grid(0.5, 0.5, sigma_p, sigma_p, peak, SIDE, grid)
    data = P.ContactPressureData(pos, pres, 2.0 * math.pi * sigma_p ** 2)
    sol, _ = P.contact_pressure_to_plate_load(data, nx, SIDE, E, NU, T, 0.0)
    mine = P.peak_stresses(sol)["sigma_x_MPa"]

    xg = np.unique(np.round(pos[:, 0], 12))
    yg = np.unique(np.round(pos[:, 1], 12))
    contact_patch = IC.ContactPatch(
        x=torch.as_tensor(xg, dtype=torch.float64),
        y=torch.as_tensor(yg, dtype=torch.float64),
        pressure=torch.as_tensor(pres.reshape(yg.size, xg.size).T, dtype=torch.float64),
        total_force=float(np.trapezoid(np.trapezoid(pres.reshape(yg.size, xg.size).T, yg, axis=1), xg)),
        contact_area=float((xg[-1] - xg[0]) * (yg[-1] - yg[0])),
        peak_pressure=peak,
        centroid=(0.5, 0.5),
        approach=0.0,
        opening=torch.zeros((xg.size, yg.size), dtype=torch.float64),
        residual=0.0,
        config={"kind": "verification"},
    )
    _, _, f, info = IC.patch_from_contact(contact_patch, nx, nx, SIDE, SIDE)
    assert info["force_error_rel"] < 5e-2
    sol_ic = IC.solve_rect_panel(
        nx, nx, SIDE, SIDE, young=E, poisson=NU, thickness=T, load=f,
    )
    theirs = sol_ic.peak_stress()["sigma_Mx_MPa"]
    # two independent projection paths + two independent assembly paths:
    # agree to a few percent (this module's edge smearing vs exact splitting)
    assert mine == pytest.approx(theirs, rel=1.0e-1)


# ---------------------------------------------------------------------------
# m37771 see-through (reopen of PR#1263 / m21619): public API completeness
# ---------------------------------------------------------------------------
def test_exact_consistent_load_is_public_api():
    """The m21619 force-conserving projector must be part of the public API.

    Regression guard for the m37771 see-through: ``exact_consistent_load`` is the
    key deliverable of the (reopened) PR#1263 / m21619 work and must be exported
    via ``__all__`` so ``from tensorfem.patch_from_contact import *`` exposes it.
    """
    import tensorfem.patch_from_contact as P
    assert "exact_consistent_load" in P.__all__
    assert callable(P.exact_consistent_load)
    # and it is the projector the end-to-end chain actually uses
    assert P.patch_from_contact.__module__ == P.__name__


def test_exact_consistent_load_step_patch_force_conserving():
    """Direct call: a step patch projects to the contact force to machine eps.

    Independent of the ``patch_from_contact`` wrapper, the raw projector must be
    force-conserving for a discontinuous (step) patch -- the exact property the
    m21619 fix introduced (the legacy bilinear nodal reconstruction inflated the
    applied force by ~20 % at nx=16).
    """
    import numpy as np
    import tensorfem.patch_from_contact as P
    half, force, nx = 0.2, 4.0e4, 16
    p0 = force / (4.0 * half * half)
    xs = np.linspace(0.5 - half, 0.5 + half, 9)
    ys = np.linspace(0.5 - half, 0.5 + half, 9)
    XX, YY = np.meshgrid(xs, ys)
    data = P.ContactPressureData(
        node_positions=np.column_stack([XX.ravel(), YY.ravel()]),
        normal_pressures=np.full(XX.size, p0),
        contact_area=4.0 * half * half,
    )
    nodes, elements = P.structured_square_mesh(nx, SIDE, dtype=torch.float64)
    load, info = P.exact_consistent_load(data, nodes.numpy(), elements.numpy())
    # the w-DOF entries sum to the contact force to machine precision
    applied = float(load[0::3].sum())
    assert applied == pytest.approx(force, rel=1e-10)
    assert info["force_error_rel"] < 1e-10
    assert info["projected_force"] == pytest.approx(force, rel=1e-10)


# ---------------------------------------------------------------------------
# m37791 see-through round 3 (reopen of PR#1263 / m21619): end-to-end force
# conservation for a discontinuous (step) patch through the public chain
# ---------------------------------------------------------------------------
def test_end_to_end_step_patch_conserves_force():
    """The full public chain must conserve force for a step patch.

    End-to-end counterpart of ``test_exact_consistent_load_step_patch_force_
    conserving``: it runs ``contact_pressure_to_plate_load`` (contact -> exact
    sub-cell projection -> Mindlin Q4 solve) for a discontinuous step patch and
    asserts the applied force equals the contact force to machine precision.
    The legacy bilinear nodal reconstruction inflated the applied force by
    ~20 % at nx=16; the m21619 exact sub-cell splitting removed that, and this
    test guards the property through the *whole* chain (not just the raw
    projector), so a regression that re-routes the step patch through the
    bilinear path is caught here.
    """
    import numpy as np
    import tensorfem.patch_from_contact as P

    half, force, nx = 0.2, 4.0e4, 16
    p0 = force / (4.0 * half * half)
    xs = np.linspace(0.5 - half, 0.5 + half, 9)
    ys = np.linspace(0.5 - half, 0.5 + half, 9)
    XX, YY = np.meshgrid(xs, ys)
    data = P.ContactPressureData(
        node_positions=np.column_stack([XX.ravel(), YY.ravel()]),
        normal_pressures=np.full(XX.size, p0),
        contact_area=4.0 * half * half,
    )
    sol, patch = P.contact_pressure_to_plate_load(data, nx, SIDE, E, NU, T, 0.0)
    # the chain must report the exact projection method for a tensor-product grid
    assert patch.metadata["projection_method"] == "exact_subcell_splitting"
    # applied force == contact force to machine precision (the m21619 property)
    assert patch.metadata["applied_force"] == pytest.approx(force, rel=1e-10)
    assert patch.metadata["load_balance_rel"] == pytest.approx(0.0, abs=1e-10)
    # and the solve produced a finite, non-trivial deflection
    w = float(np.max(np.abs(sol.displacement[0::3].numpy())))
    assert np.isfinite(w) and w > 0.0


def test_end_to_end_step_patch_matches_raw_projector():
    """Chain applied force must equal the raw projector's force-conserving load.

    Independent cross-check: the force the end-to-end chain actually applies
    (``applied_force``) must equal the sum of the raw ``exact_consistent_load``
    vector for the same step patch.  This ties the public chain to the
    force-conserving projector so the two cannot drift apart.
    """
    import numpy as np
    import tensorfem.patch_from_contact as P

    half, force, nx = 0.2, 4.0e4, 16
    p0 = force / (4.0 * half * half)
    xs = np.linspace(0.5 - half, 0.5 + half, 9)
    ys = np.linspace(0.5 - half, 0.5 + half, 9)
    XX, YY = np.meshgrid(xs, ys)
    data = P.ContactPressureData(
        node_positions=np.column_stack([XX.ravel(), YY.ravel()]),
        normal_pressures=np.full(XX.size, p0),
        contact_area=4.0 * half * half,
    )
    nodes, elements = P.structured_square_mesh(nx, SIDE, dtype=torch.float64)
    load, _ = P.exact_consistent_load(data, nodes.numpy(), elements.numpy())
    raw_force = float(load[0::3].sum())

    sol, patch = P.contact_pressure_to_plate_load(data, nx, SIDE, E, NU, T, 0.0)
    assert patch.metadata["applied_force"] == pytest.approx(raw_force, rel=1e-12)
