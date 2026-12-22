"""Ice-sheet thermal-stress cracking validation surface (C1-C6).

The module :mod:`tensorfem.ice_sheet_thermal_cracking` builds the full chain
``T (del^2 T = 0) -> eps_th = alpha dT -> sigma = D(eps - eps_th) ->
sigma_1 (Rankine) -> sigma_1 >= sigma_t (crack)`` on a plane-stress Q4 ice
sheet.  These tests pin the six machine-verifiable acceptance criteria plus
the harmonic-field control (a free sheet under a harmonic ``T`` carries only
a small, refinement-shrinking spurious stress).

The full ``run_validation`` surface is computed **once** (module-scoped
fixture) and shared by the gate tests; the per-criterion tests use small
``4 x 4`` / ``8 x 8`` meshes so the suite stays fast.
"""
import math

import pytest
import torch

from tensorfem.ice_sheet_thermal_cracking import (
    IceSheetConfig,
    biaxial_restraint_dofs,
    edge_restraint_dofs,
    free_sheet_harmonic_is_stress_free,
    harmonic_temperature_bc,
    linear_temperature_bc,
    restrained_biaxial_stress,
    run_validation,
    solve_ice_sheet_temperature,
    solve_ice_sheet_thermal_stress,
    uniform_temperature_bc,
)
from tensorfem.thermal_analytic import structured_quad_mesh

CFG = IceSheetConfig()
L = 10.0


def _mesh(n: int):
    return structured_quad_mesh(n, n, lx=L, ly=L)


@pytest.fixture(scope="module")
def validation():
    """The full C1-C6 surface on an ``8 x 8`` sheet, computed once."""
    return run_validation(n=8)


# ---------------------------------------------------------------------------
# C1: uniform dT, biaxially restrained -> closed form
# ---------------------------------------------------------------------------


def test_closed_form_biaxial_stress():
    """``sigma = -E alpha dT / (1 - nu)``; cooling -> tension, heating -> compression."""
    s_cool = restrained_biaxial_stress(CFG.E, CFG.alpha, -10.0, CFG.nu)
    s_heat = restrained_biaxial_stress(CFG.E, CFG.alpha, +10.0, CFG.nu)
    assert s_cool > 0.0 and s_heat < 0.0
    assert abs(s_cool) == pytest.approx(abs(restrained_biaxial_stress(
        -CFG.E, CFG.alpha, 10.0, CFG.nu)))


def test_c1_uniform_dT_matches_closed_form(validation):
    """C1: uniform ``dT``, biaxial restraint, ``<= 1 %`` vs ``E alpha dT/(1-nu)``."""
    assert validation["C1"]["rel_error"] <= 0.01
    assert validation["C1"]["pass"]


@pytest.mark.parametrize("dT", [-5.0, -20.0, -30.0])
def test_c1_uniform_dT_any_magnitude(dT):
    """C1 holds for any ``|dT|`` (the closed form is linear in ``dT``)."""
    r = run_validation(n=4, dT=dT)
    assert r["C1"]["rel_error"] <= 0.01


# ---------------------------------------------------------------------------
# C2: discrete thermo-elastic energy identity
# ---------------------------------------------------------------------------


def test_c2_energy_identity(validation):
    """C2: ``U_el = C - 0.5 u^T f_th`` (assembly consistency), ``<= 1 %``."""
    assert validation["C2"]["energy_identity_gap"] <= 0.01
    assert validation["C2"]["pass"]


def test_c2_energy_identity_partial_restraint_is_nontrivial():
    """The C2 case (one edge fixed) actually deforms: ``u`` and ``U_el`` are nonzero."""
    mesh = _mesh(4)
    T = solve_ice_sheet_temperature(mesh, uniform_temperature_bc(mesh, -10.0, CFG), CFG)
    res = solve_ice_sheet_thermal_stress(mesh, T, CFG, edge_restraint_dofs(mesh, "x0"))
    assert float(res["u"].abs().max()) > 0.0
    assert res["strain_energy"] > 0.0


# ---------------------------------------------------------------------------
# C3: crack position vs max-principal-stress position
# ---------------------------------------------------------------------------


def test_c3_crack_position_matches_max_stress(validation):
    """C3: the crack initiates at the max-principal-stress element (``<= 1`` grid)."""
    assert validation["C3"]["grid_distance"] <= 1
    assert validation["C3"]["pass"]


def test_c3_harmonic_peak_is_at_top_centre():
    """The harmonic field peaks at ``(L/2, L)``; the max-stress element is the top row."""
    mesh = _mesh(8)
    T = solve_ice_sheet_temperature(mesh, harmonic_temperature_bc(mesh, -10.0, CFG), CFG)
    res = solve_ice_sheet_thermal_stress(mesh, T, CFG, biaxial_restraint_dofs(mesh))
    # element 59/60 on an 8x8 mesh = row 7 (top), col 3/4 (either side of x = L/2)
    assert res["sigma_1_argmax"] // 8 == 7
    assert res["sigma_1_argmax"] % 8 in (3, 4)


# ---------------------------------------------------------------------------
# C4: dT sweep 5 -> 30 K, sigma scales 6x
# ---------------------------------------------------------------------------


def test_c4_sigma_scales_six_times(validation):
    """C4: ``sigma(30K)/sigma(5K) = 6`` (linearity), ``<= 3 %``."""
    assert validation["C4"]["rel_error_vs_6x"] <= 0.03
    assert validation["C4"]["pass"]


def test_c4_sigma_is_linear_in_dT():
    """The peak ``sigma_1`` is exactly proportional to ``|dT|`` (uniform field)."""
    mesh = _mesh(4)
    sigmas = []
    for d in (-5.0, -10.0, -15.0):
        T = solve_ice_sheet_temperature(mesh, uniform_temperature_bc(mesh, d, CFG), CFG)
        res = solve_ice_sheet_thermal_stress(mesh, T, CFG, biaxial_restraint_dofs(mesh))
        sigmas.append(float(res["sigma_1"].max()))
    assert sigmas[1] / sigmas[0] == pytest.approx(2.0, rel=1e-12)
    assert sigmas[2] / sigmas[0] == pytest.approx(3.0, rel=1e-12)


# ---------------------------------------------------------------------------
# C5: alpha = 0 -> sigma <= 1e-10
# ---------------------------------------------------------------------------


def test_c5_zero_alpha_zero_stress(validation):
    """C5: ``alpha = 0`` leaves ``sigma_1 <= 1e-10`` (round-off control)."""
    assert validation["C5"]["sigma_alpha0_Pa"] <= 1e-10
    assert validation["C5"]["pass"]


# ---------------------------------------------------------------------------
# C6: mesh convergence (coarse -> fine), monotone, <= 5 %
# ---------------------------------------------------------------------------


def test_c6_mesh_convergence(validation):
    """C6: fine/medium ``<= 5 %`` and monotone on the linear-gradient field."""
    assert validation["C6"]["fine_medium_diff"] <= 0.05
    assert validation["C6"]["monotone"]
    assert validation["C6"]["pass"]


def test_c6_convergence_is_toward_continuum(validation):
    """The peak ``sigma_1`` increases monotonically with refinement (no blow-up)."""
    assert validation["C6"]["sigma_coarse_Pa"] < validation["C6"]["sigma_medium_Pa"] < \
        validation["C6"]["sigma_fine_Pa"]


# ---------------------------------------------------------------------------
# harmonic-field control (the "why harmonic is special" insight)
# ---------------------------------------------------------------------------


def test_free_sheet_harmonic_is_stress_free():
    """A *free* sheet under a harmonic ``T`` carries only a small spurious stress.

    ``eps_th = alpha (T - T_ref) I`` is compatible iff ``del^2 T = 0``; the
    residual is the Q4 free-expansion discretisation error, which must be a
    small fraction of the restrained membrane stress and shrink on refinement.
    """
    membrane = abs(restrained_biaxial_stress(CFG.E, CFG.alpha, -10.0, CFG.nu))
    s4 = free_sheet_harmonic_is_stress_free(_mesh(4),
                                            solve_ice_sheet_temperature(
                                                _mesh(4), harmonic_temperature_bc(_mesh(4), -10.0, CFG), CFG),
                                            CFG)
    s8 = free_sheet_harmonic_is_stress_free(_mesh(8),
                                            solve_ice_sheet_temperature(
                                                _mesh(8), harmonic_temperature_bc(_mesh(8), -10.0, CFG), CFG),
                                            CFG)
    assert s4 < 0.05 * membrane
    assert s8 < s4  # refinement shrinks the spurious stress


def test_temperature_field_is_harmonic():
    """The solved ``T`` matches the exact harmonic field (``del^2 T = 0``)."""
    mesh = _mesh(8)
    T = solve_ice_sheet_temperature(mesh, harmonic_temperature_bc(mesh, -10.0, CFG), CFG)
    x = mesh.nodes[:, 0]
    y = mesh.nodes[:, 1]
    Tex = (CFG.T_ref + (-10.0) * torch.sin(math.pi * x / L) * torch.sinh(math.pi * y / L)
           / math.sinh(math.pi))
    # the Q4 FE solution converges to the exact harmonic field (< 1 % on 8x8)
    assert float((T - Tex).abs().max()) < 0.01 * 10.0


# ---------------------------------------------------------------------------
# full-surface gate
# ---------------------------------------------------------------------------


def test_full_validation_surface_passes(validation):
    """All six criteria pass on the ``8 x 8`` sheet (the machine gate)."""
    assert validation["all_pass"]
    for k in ("C1", "C2", "C3", "C4", "C5", "C6"):
        assert validation[k]["pass"], k
