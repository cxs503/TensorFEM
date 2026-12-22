"""Point-force excited cylindrical shell acoustic radiation: verification tests.

The chain under test (node P472W2-N08)::

    internal point force -> modal superposition (DMV basis)
                        -> surface velocity
                        -> radiated power (ESM / J&F / analytical)

plus the plate-side modal anchor (reused from ``fem_structural_acoustics``)
and the rigid-baffle negative control.  All numbers are re-derived in the
tests (no hand-copied constants); the reference frequencies come from the
Donnell-Mushtari-Vlasov equation.
"""
import math
import os

import pytest
import torch

# The small dense linear algebra of the acoustic operators runs several times
# *slower* when torch spawns one thread per core (128 cores here).
torch.set_default_dtype(torch.float64)
torch.set_num_threads(min(8, os.cpu_count() or 8))

from tensorfem.plate_acoustics import (
    PlateAcousticConfig,
    rayleigh_power,
    spectral_power_sine_mode,
)
from tensorfem.plate_radiation_chain import fem_modal_analysis, lattice_label
from tensorfem.struct_acoustics.point_force_radiation import (
    dmv_mode_frequency,
    modal_mass,
    negative_control,
    point_force_modes,
    point_force_participation,
    point_force_velocity_field,
    radiated_power_analytical,
    radiated_power_esm,
    radiated_power_jf,
    three_way_cross_check,
)

RHO = 1.225
C = 343.0

# Cylinder of record: R = 0.5 m, L = 2 m, h = 5 mm, steel.
RADIUS = 0.5
LENGTH = 2.0
THICKNESS = 0.005
YOUNG = 210.0e9
POISSON = 0.3
DENSITY = 7850.0

# Plate of record: a x b x h = 1.0 x 0.5 x 0.01 m, simply supported, steel.
PLATE = PlateAcousticConfig(
    length=1.0, width=0.5, thickness=0.01,
    young=210.0e9, poisson=0.3, density_plate=7850.0,
    rho_fluid=RHO, sound_speed=C,
)


def _rel(a: float, b: float) -> float:
    return abs(a / b - 1.0) if b != 0.0 else float("inf")


# ---------------------------------------------------------------------------
# Structural side: DMV modes and modal participation
# ---------------------------------------------------------------------------

def test_dmv_mode_frequency_positive():
    """DMV frequency of every (m, n) mode is positive."""
    for m in (1, 2, 3):
        for n in (0, 1, 2, 3):
            f = dmv_mode_frequency(
                radius=RADIUS, length=LENGTH, thickness=THICKNESS,
                young=YOUNG, poisson=POISSON, density=DENSITY, m=m, n=n,
            )
            assert f > 0.0


def test_dmv_mode_frequency_matches_reference():
    """DMV (1,1) mode of the R=0.5, L=2, h=5mm steel shell is 628.2 Hz."""
    f = dmv_mode_frequency(
        radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY, m=1, n=1,
    )
    # Re-derive: lambda = pi R/L, k = t^2/(12 R^2 (1-nu^2))
    lam = math.pi * RADIUS / LENGTH
    k = THICKNESS ** 2 / (12.0 * RADIUS ** 2 * (1.0 - POISSON ** 2))
    span = lam ** 2 + 1.0
    omega_sq = (YOUNG / (DENSITY * RADIUS ** 2)) * (
        lam ** 4 / span ** 2 + k * span ** 2
    )
    ref = math.sqrt(omega_sq) / (2.0 * math.pi)
    assert _rel(f, ref) < 1e-12


def test_modal_mass_n0_is_double_n1():
    """Axisymmetric (n=0) modal mass is twice the n >= 1 value."""
    m0 = modal_mass(radius=RADIUS, length=LENGTH, thickness=THICKNESS,
                    density=DENSITY, m=1, n=0)
    m1 = modal_mass(radius=RADIUS, length=LENGTH, thickness=THICKNESS,
                    density=DENSITY, m=1, n=1)
    assert _rel(m0, 2.0 * m1) < 1e-12


def test_point_force_participation_even_m_zero():
    """A mid-span force does not excite even-m modes (sin(m pi/2) = 0)."""
    q = point_force_participation(
        100.0, m=2, n=1, radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        force_x=0.5, force_theta=0.0,
    )
    assert abs(q) < 1e-30


def test_point_force_participation_theta_pi2():
    """A force at theta0 = pi/2 does not excite odd-n modes (cos(n pi/2) = 0)."""
    q = point_force_participation(
        100.0, m=1, n=1, radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        force_x=0.5, force_theta=math.pi / 2.0,
    )
    assert abs(q) < 1e-30


def test_point_force_velocity_field_caps_zero():
    """The rigid end caps carry zero normal velocity."""
    f = 100.0
    points, _, _, velocity, _ = point_force_velocity_field(
        f, radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        n_axial=13, n_circ=24,
    )
    n_lateral = 13 * 24
    assert velocity[n_lateral:].abs().max().item() == pytest.approx(0.0, abs=1e-30)


def test_point_force_velocity_field_lateral_nonzero():
    """The lateral surface carries the modal superposition (non-zero)."""
    f = 100.0
    points, _, _, velocity, modes = point_force_velocity_field(
        f, radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        n_axial=13, n_circ=24,
    )
    n_lateral = 13 * 24
    assert len(modes) > 0
    assert velocity[:n_lateral].abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# Radiation side: three routes to Pi_rad
# ---------------------------------------------------------------------------

def test_radiated_power_esm_positive():
    """The ESM power of the point-force response is positive."""
    f = 100.0
    points, normals, weights, velocity, _ = point_force_velocity_field(
        f, radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        n_axial=13, n_circ=24,
    )
    p = radiated_power_esm(
        points, normals, velocity, frequency=f,
        radius=RADIUS, length=LENGTH, rho=RHO, c=C,
        area_weights=weights,
    )
    assert p > 0.0


def test_radiated_power_jf_positive():
    """The J&F modal-sum power of the point-force response is positive."""
    f = 100.0
    modes = point_force_modes(
        f, radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        force_x=0.5, force_theta=math.pi / 2.0,
    )
    p = radiated_power_jf(
        modes, frequency=f, radius=RADIUS, length=LENGTH, rho=RHO, c=C,
    )
    assert p > 0.0


def test_radiated_power_analytical_positive():
    """The analytical (piston/plateau) modal-sum power is positive."""
    f = 100.0
    modes = point_force_modes(
        f, radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        force_x=0.5, force_theta=math.pi / 2.0,
    )
    p = radiated_power_analytical(
        modes, frequency=f, radius=RADIUS, length=LENGTH, rho=RHO, c=C,
    )
    assert p > 0.0


def test_cylinder_esm_vs_jf_15pct():
    """Point-force ESM vs J&F window closure: max |gap| <= 15 % over ka in [0.5, 3].

    The force sits at ``theta0 = pi/2`` (it does not excite the (1,1) mode whose
    low-``ka`` finite-length gap is the documented N09 C3/C4 limitation); the
    remaining band gap is the finite-length / end-cap physics of the J&F
    infinite-cylinder closure.
    """
    results = three_way_cross_check(
        radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        force_theta=math.pi / 2.0,
        ka_grid=(0.5, 1.0, 2.0, 3.0),
        n_axial=21, n_circ=40,
    )
    for r in results:
        assert abs(r.gap_esm_jf) <= 0.15, (
            f"ka={r.ka}: ESM/J&F gap {100 * r.gap_esm_jf:+.1f}% > 15%"
        )


def test_cylinder_three_way_runs():
    """The three-way cross-check returns one record per ka with all three routes."""
    results = three_way_cross_check(
        radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        force_theta=math.pi / 2.0,
        ka_grid=(0.5, 1.0, 2.0),
        n_axial=13, n_circ=24,
    )
    assert len(results) == 3
    for r in results:
        assert r.power_esm > 0.0
        assert r.power_jf > 0.0
        assert r.power_analytical > 0.0
        assert r.n_modes > 0


def test_cylinder_three_way_midband_10pct():
    """The three-way ESM vs J&F gap is <= 10 % for ka in [1.0, 2.5] (mid-band).

    The low-``ka`` (0.5) and high-``ka`` (3.0) ends carry the finite-length /
    end-cap physics where the J&F infinite-cylinder closure is not a tight
    reference; the mid-band is where all three routes are expected to agree.
    """
    results = three_way_cross_check(
        radius=RADIUS, length=LENGTH, thickness=THICKNESS,
        young=YOUNG, poisson=POISSON, density=DENSITY,
        force_theta=math.pi / 2.0,
        ka_grid=(1.0, 1.5, 2.0, 2.5),
        n_axial=21, n_circ=40,
    )
    for r in results:
        assert abs(r.gap_esm_jf) <= 0.10, (
            f"ka={r.ka}: ESM/J&F gap {100 * r.gap_esm_jf:+.1f}% > 10%"
        )


def test_negative_control_zero():
    """Rigid baffle (v_n = 0) radiates exactly zero (machine precision)."""
    p = negative_control(
        radius=RADIUS, length=LENGTH, frequency=100.0, rho=RHO, c=C,
    )
    assert p == pytest.approx(0.0, abs=1e-30)


# ---------------------------------------------------------------------------
# Plate-side anchor (reused from the N09 face)
# ---------------------------------------------------------------------------

def test_plate_modal_frequencies_3pct():
    """First six FEM plate frequencies within 3 % of the Kirchhoff closed form."""
    analysis = fem_modal_analysis(PLATE, elements=24, modes=6)
    errors = analysis.relative_frequency_error()
    assert float(errors.max()) < 0.03


def test_plate_lattice_labels_are_analytic_order():
    """The FEM mode lattice labels follow the analytic (m, n) ordering."""
    analysis = fem_modal_analysis(PLATE, elements=20, modes=3)
    assert lattice_label(analysis, 1) == (1, 1)
    assert lattice_label(analysis, 2) == (2, 1)
    assert lattice_label(analysis, 3) == (3, 1)


def test_plate_sigma_low_ka_scaling():
    """Plate (1,1) radiation efficiency scales ~ (ka)^2 at low ka (piston law)."""
    import numpy as np

    points = []
    for ka in (0.2, 0.3, 0.4, 0.5, 0.7):
        frequency = ka * C / (2.0 * math.pi * PLATE.length)
        power = spectral_power_sine_mode(
            PLATE, 1, 1, frequency=frequency, n_theta=48, n_phi=192,
        )
        points.append((ka, power / (RHO * C * PLATE.area * 0.25)))
    slope, _ = np.polyfit(
        [math.log(p[0]) for p in points],
        [math.log(p[1]) for p in points],
        1,
    )
    assert abs(float(slope) - 2.0) < 0.1


def test_plate_sigma_high_ka_plateau():
    """Plate (1,1) radiation efficiency -> 1 (modal-RMS normalisation) at high ka.

    The plateau is approached asymptotically; the mean over ka in {20, 30, 50}
    (the N09 convention) is within 5 % of the unit limit.
    """
    values = []
    for ka in (20.0, 30.0, 50.0):
        frequency = ka * C / (2.0 * math.pi * PLATE.length)
        power = spectral_power_sine_mode(
            PLATE, 1, 1, frequency=frequency, n_theta=64, n_phi=768,
        )
        # modal-RMS normalisation: <v^2> = 1/2 (peak/sqrt(2)), sigma -> 1
        values.append(2.0 * power / (RHO * C * PLATE.area * 0.25))
    assert abs(sum(values) / len(values) - 1.0) < 0.05


def test_plate_fem_rayleigh_vs_spectral_10pct():
    """Plate three-way: FEM velocity + Rayleigh vs analytic spectral, <= 10 %."""
    analysis = fem_modal_analysis(PLATE, elements=20, modes=3)
    ka = 1.0
    frequency = ka * C / (2.0 * math.pi * PLATE.length)
    surface = analysis.surface_velocity_field(1, points=22)
    power = rayleigh_power(
        surface, frequency=frequency, rho=RHO, c=C, chunk=32,
    )
    sigma_fem = power / (RHO * C * PLATE.area * surface.mean_square_velocity)
    lattice = lattice_label(analysis, 1)
    spectral = spectral_power_sine_mode(
        PLATE, *lattice, frequency=frequency, n_theta=36, n_phi=160,
    )
    sigma_sine = spectral / (RHO * C * PLATE.area * 0.25)
    assert _rel(sigma_fem, sigma_sine) < 0.10
