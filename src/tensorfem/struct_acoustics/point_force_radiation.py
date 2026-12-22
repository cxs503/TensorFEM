"""Point-force excited cylindrical shell acoustic radiation.

Chain (closes the structural-dynamics side of the structure-acoustic face)::

    internal point force  ->  modal superposition (DMV basis)
                         ->  surface velocity  v_n(x, theta, omega)
                         ->  radiated power    Pi_rad(omega)

The N09 node (``benchmarks/verified/fem_structural_acoustics``) verified the
*radiation* operators (Rayleigh / ESM / J&F window closure) on *prescribed*
modal velocity fields.  This module adds the *excitation* side: a point force
on a simply-supported cylindrical shell, the modal participation it drives,
and the radiated power of the resulting velocity field -- the quantity a
structure-acoustic test article actually presents.

Structural basis
----------------
The shell is a thin circular cylinder (``R``, ``L``, ``h``), steel, with
simply-supported (diaphragm) ends.  Its modes are the Donnell-Mushtari-Vlasov
(DMV) thin-shell modes

    phi_mn(x, theta) = sin(m pi x / L) cos(n theta)          (radial)

with natural frequency ``omega_mn`` from the DMV equation (the analytical
reference of ``tensorfem.cylindrical_shell_modal``).  The FEM shell eigenvalue
problem of the repository's Shell4 element is *not* yet verified (the
``fem_shell_modal`` anchor G3/G4 fail: rotation-only mechanisms pollute the
low spectrum and the lowest physical mode is ~50 % off the Donnell minimum --
see ``docs/reports/fem-structural-acoustics.md`` limitations).  The DMV basis
is therefore the honest structural reference here; the radiation chain below
is what this node verifies.

For a radial point force ``F`` at ``(x0, L/2)``, ``theta0`` the modal
participation is

    q_mn(omega) = F * phi_mn(x0, theta0)
                  / ( M_mn * (omega_mn^2 - omega^2 + 2 i zeta omega omega_mn) )

with ``M_mn`` the modal mass ``rho_h * <phi_mn^2>_S`` and ``zeta`` a small
structural damping.  The surface normal velocity is

    v_n(x, theta, omega) = i omega * sum_mn q_mn(omega) * phi_mn(x, theta).

Radiated power is evaluated through three numerically independent routes:

1. :func:`radiated_power_esm` -- equivalent-source (source-simulation) exterior
   solve of the *combined* velocity field (Koopmann & Fahnline; the constant is
   pinned on the exact pulsating-sphere power in ``fem_cylinder_radiation``).
2. :func:`radiated_power_jf` -- modal sum with the Junger & Feit wavenumber-
   window closure (``finite_cylinder_mode_power``) for each mode.
3. :func:`radiated_power_analytical` -- modal sum with the low-``ka`` piston /
   high-``ka`` plateau radiation-efficiency asymptotes.

The three-way cross-check (:func:`three_way_cross_check`) reports the mutual
gaps in the overlapping band ``ka in [0.5, 3]``; the negative control
(:func:`negative_control`) pins the rigid-baffle ``v_n = 0`` -> ``Pi = 0``
limit to machine precision.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

from ..cylindrical_shell_modal import dmv_angular_frequency
from .cylinder_radiation import (
    cylinder_surface_grid,
    equivalent_source_power,
    finite_cylinder_mode_power,
)

_RHO_AIR = 1.225
_C_AIR = 343.0


def _positive(name: str, value: float) -> float:
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _poisson(value: float) -> float:
    if not (-1.0 < value < 0.5):
        raise ValueError(f"poisson must be in (-1, 0.5), got {value}")
    return float(value)


def _count(name: str, value: int, *, minimum: int = 1) -> int:
    if int(value) < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


# ---------------------------------------------------------------------------
# Structural side: DMV modes and modal participation
# ---------------------------------------------------------------------------

def dmv_mode_frequency(
    *,
    radius: float,
    length: float,
    thickness: float,
    young: float,
    poisson: float,
    density: float,
    m: int,
    n: int,
) -> float:
    """DMV natural frequency (Hz) of the ``(m, n)`` shell mode."""
    return dmv_angular_frequency(
        radius=radius, length=length, thickness=thickness,
        young=young, poisson=poisson, density=density,
        n_axial=m, n_circ=n,
    ) / (2.0 * math.pi)


def modal_mass(
    *,
    radius: float,
    length: float,
    thickness: float,
    density: float,
    m: int,
    n: int,
) -> float:
    """Modal mass ``M_mn = rho_h * <phi_mn^2>_S`` (kg).

    ``<sin^2(m pi x/L)> = 1/2`` over the length and ``<cos^2(n theta)>`` is
    ``1`` for ``n = 0`` (axisymmetric) or ``1/2`` for ``n >= 1``.
    """
    m = _count("m", m)
    n = _count("n", n, minimum=0)
    radius = _positive("radius", radius)
    length = _positive("length", length)
    thickness = _positive("thickness", thickness)
    density = _positive("density", density)
    area = 2.0 * math.pi * radius * length
    return density * thickness * area * 0.5 * (0.5 if n > 0 else 1.0)


def point_force_participation(
    frequency: float,
    *,
    m: int,
    n: int,
    radius: float,
    length: float,
    thickness: float,
    young: float,
    poisson: float,
    density: float,
    force: float = 1.0,
    force_x: float = 0.5,
    force_theta: float = 0.0,
    damping: float = 0.01,
) -> complex:
    """Modal participation ``q_mn`` of a radial point force (complex).

    ``force_x`` is the axial position as a fraction of ``L`` (0.5 = mid-span);
    ``force_theta`` the circumferential angle (rad).  Only modes whose shape
    ``sin(m pi x0/L) cos(n theta0)`` is non-zero at the force point participate.
    """
    m = _count("m", m)
    n = _count("n", n, minimum=0)
    frequency = _positive("frequency", frequency)
    radius = _positive("radius", radius)
    length = _positive("length", length)
    thickness = _positive("thickness", thickness)
    young = _positive("young", young)
    density = _positive("density", density)
    poisson = _poisson(poisson)
    force = float(force)
    damping = float(damping)
    if not (0.0 < force_x < 1.0):
        raise ValueError("force_x must be in (0, 1) as a fraction of L")
    force_theta = float(force_theta)

    omega = 2.0 * math.pi * frequency
    omega_mn = 2.0 * math.pi * dmv_mode_frequency(
        radius=radius, length=length, thickness=thickness,
        young=young, poisson=poisson, density=density, m=m, n=n,
    )
    phi0 = math.sin(m * math.pi * force_x) * math.cos(n * force_theta)
    if abs(phi0) < 1e-12:
        return 0.0j
    M = modal_mass(
        radius=radius, length=length, thickness=thickness,
        density=density, m=m, n=n,
    )
    denom = M * (
        omega_mn ** 2 - omega ** 2 + 2j * damping * omega * omega_mn
    )
    return force * phi0 / denom


def point_force_modes(
    frequency: float,
    *,
    radius: float,
    length: float,
    thickness: float,
    young: float,
    poisson: float,
    density: float,
    force: float = 1.0,
    force_x: float = 0.5,
    force_theta: float = 0.0,
    damping: float = 0.01,
    m_max: int = 5,
    n_max: int = 8,
) -> list[tuple[int, int, float, complex, float]]:
    """All participating ``(m, n, f_mn, q_mn, omega_mn)`` modes of a point force.

    Only modes with ``|phi_mn(force point)| > 1e-12`` are retained (a force at
    mid-span does not excite even-``m`` modes).
    """
    m_max = _count("m_max", m_max)
    n_max = _count("n_max", n_max, minimum=0)
    modes: list[tuple[int, int, float, complex, float]] = []
    for m in range(1, m_max + 1):
        for n in range(0, n_max + 1):
            q = point_force_participation(
                frequency, m=m, n=n,
                radius=radius, length=length, thickness=thickness,
                young=young, poisson=poisson, density=density,
                force=force, force_x=force_x, force_theta=force_theta,
                damping=damping,
            )
            if abs(q) < 1e-30:
                continue
            f_mn = dmv_mode_frequency(
                radius=radius, length=length, thickness=thickness,
                young=young, poisson=poisson, density=density, m=m, n=n,
            )
            modes.append((m, n, f_mn, q, 2.0 * math.pi * f_mn))
    return modes


def point_force_velocity_field(
    frequency: float,
    *,
    radius: float,
    length: float,
    thickness: float,
    young: float,
    poisson: float,
    density: float,
    force: float = 1.0,
    force_x: float = 0.5,
    force_theta: float = 0.0,
    damping: float = 0.01,
    m_max: int = 5,
    n_max: int = 8,
    n_axial: int = 21,
    n_circ: int = 40,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]:
    """Surface normal velocity of the point-force response on a capped cylinder.

    Returns ``(points, normals, weights, velocity, modes)`` where ``velocity``
    is complex (``(N,)``, the lateral surface carries the modal sum, the rigid
    caps carry zero).
    """
    frequency = _positive("frequency", frequency)
    radius = _positive("radius", radius)
    length = _positive("length", length)
    n_axial = _count("n_axial", n_axial, minimum=2)
    n_circ = _count("n_circ", n_circ, minimum=3)
    omega = 2.0 * math.pi * frequency
    modes = point_force_modes(
        frequency, radius=radius, length=length, thickness=thickness,
        young=young, poisson=poisson, density=density,
        force=force, force_x=force_x, force_theta=force_theta,
        damping=damping, m_max=m_max, n_max=n_max,
    )
    points, normals, weights, meta = cylinder_surface_grid(
        radius=radius, length=length, n_axial=n_axial, n_circ=n_circ,
    )
    n_lateral = int(meta[0]) * int(meta[1])
    theta = torch.atan2(points[:n_lateral, 2], points[:n_lateral, 1])
    x = points[:n_lateral, 0]
    velocity = torch.zeros(points.shape[0], dtype=torch.complex128)
    for (m, n, _f, q, _om) in modes:
        phi = torch.sin(m * math.pi * x / length) * torch.cos(n * theta)
        velocity[:n_lateral] += 1j * omega * q * phi
    return points, normals, weights, velocity, modes


# ---------------------------------------------------------------------------
# Radiation side: three routes to Pi_rad
# ---------------------------------------------------------------------------

def radiated_power_esm(
    points: torch.Tensor,
    normals: torch.Tensor,
    velocity: torch.Tensor,
    *,
    frequency: float,
    radius: float,
    length: float,
    rho: float = _RHO_AIR,
    c: float = _C_AIR,
    shrink: float = 0.8,
    regularization: float = 1e-6,
    area_weights: Optional[torch.Tensor] = None,
) -> float:
    """Radiated power (W) of the velocity field by the equivalent-source solve."""
    result = equivalent_source_power(
        points, normals, velocity,
        frequency=frequency, rho=rho, c=c,
        sources=None, shrink=shrink, regularization=regularization,
        area_weights=area_weights,
    )
    return float(result.power)


def radiated_power_jf(
    modes: list,
    *,
    frequency: float,
    radius: float,
    length: float,
    rho: float = _RHO_AIR,
    c: float = _C_AIR,
    samples: int = 2001,
) -> float:
    """Radiated power (W) by the Junger & Feit modal-sum (window closure).

    ``Pi = sum_mn |q_mn|^2 omega^2 Pi_mn`` with ``Pi_mn`` the J&F window-closure
    power of the unit-amplitude mode at the *excitation* frequency.
    """
    omega = 2.0 * math.pi * frequency
    total = 0.0
    for (m, n, _f, q, _om) in modes:
        w = finite_cylinder_mode_power(
            m, n, radius=radius, length=length, frequency=frequency,
            rho=rho, c=c, samples=samples,
        )
        total += w.power * (abs(q) * omega) ** 2
    return float(total)


def _piston_sigma(ka: float, n: int) -> float:
    """Low-``ka`` piston radiation efficiency ``sigma ~ (pi/2) ka`` (n = 0).

    For ``n >= 1`` the circumferential average ``<cos^2(n theta)> = 1/2``
    halves the efficiency relative to the axisymmetric piston.
    """
    return (math.pi / 2.0) * ka * (1.0 if n == 0 else 0.5)


def radiated_power_analytical(
    modes: list,
    *,
    frequency: float,
    radius: float,
    length: float,
    rho: float = _RHO_AIR,
    c: float = _C_AIR,
) -> float:
    """Radiated power (W) by the analytical modal-sum (piston / plateau).

    ``Pi = sum_mn |q_mn|^2 omega^2 rho c A sigma_mn <v^2>_mn`` with ``sigma_mn``
    the low-``ka`` piston law (``ka < 1``) or the high-``ka`` plateau
    (``sigma -> 1``, ``n = 0``; ``1/2``, ``n >= 1``).  This is the *analytical*
    route of the three-way cross-check -- a closed form independent of both the
    ESM and the J&F kernel.
    """
    omega = 2.0 * math.pi * frequency
    k = 2.0 * math.pi * frequency / c
    area = 2.0 * math.pi * radius * length
    total = 0.0
    for (m, n, _f, q, _om) in modes:
        ka = k * radius
        sigma = _piston_sigma(ka, n) if ka < 1.0 else (1.0 if n == 0 else 0.5)
        # <v^2>_mn = (|q| omega)^2 * <sin^2> * <cos^2>
        msq = (abs(q) * omega) ** 2 * 0.5 * (1.0 if n == 0 else 0.5)
        total += rho * c * area * sigma * msq
    return float(total)


# ---------------------------------------------------------------------------
# Three-way cross-check and negative control
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThreeWayResult:
    """One frequency point of the three-way cross-check."""

    ka: float
    frequency_hz: float
    power_esm: float
    power_jf: float
    power_analytical: float
    gap_esm_jf: float
    gap_esm_analytical: float
    gap_jf_analytical: float
    n_modes: int = 0
    label: str = field(default="")


def three_way_cross_check(
    *,
    radius: float,
    length: float,
    thickness: float,
    young: float,
    poisson: float,
    density: float,
    ka_grid: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0),
    force: float = 1.0,
    force_x: float = 0.5,
    force_theta: float = 0.0,
    damping: float = 0.01,
    m_max: int = 5,
    n_max: int = 8,
    n_axial: int = 21,
    n_circ: int = 40,
    rho: float = _RHO_AIR,
    c: float = _C_AIR,
    shrink: float = 0.8,
) -> list[ThreeWayResult]:
    """Three-way ``Pi_rad`` cross-check over the overlapping ``ka`` band."""
    radius = _positive("radius", radius)
    length = _positive("length", length)
    results: list[ThreeWayResult] = []
    for ka in ka_grid:
        frequency = ka * c / (2.0 * math.pi * radius)
        points, normals, weights, velocity, modes = point_force_velocity_field(
            frequency, radius=radius, length=length, thickness=thickness,
            young=young, poisson=poisson, density=density,
            force=force, force_x=force_x, force_theta=force_theta,
            damping=damping, m_max=m_max, n_max=n_max,
            n_axial=n_axial, n_circ=n_circ,
        )
        p_esm = radiated_power_esm(
            points, normals, velocity, frequency=frequency,
            radius=radius, length=length, rho=rho, c=c,
            shrink=shrink, area_weights=weights,
        )
        p_jf = radiated_power_jf(
            modes, frequency=frequency, radius=radius, length=length,
            rho=rho, c=c,
        )
        p_an = radiated_power_analytical(
            modes, frequency=frequency, radius=radius, length=length,
            rho=rho, c=c,
        )
        results.append(ThreeWayResult(
            ka=float(ka), frequency_hz=frequency,
            power_esm=p_esm, power_jf=p_jf, power_analytical=p_an,
            gap_esm_jf=p_esm / p_jf - 1.0 if p_jf > 0 else float("nan"),
            gap_esm_analytical=p_esm / p_an - 1.0 if p_an > 0 else float("nan"),
            gap_jf_analytical=p_jf / p_an - 1.0 if p_an > 0 else float("nan"),
            n_modes=len(modes),
        ))
    return results


def negative_control(
    *,
    radius: float,
    length: float,
    frequency: float,
    rho: float = _RHO_AIR,
    c: float = _C_AIR,
    n_axial: int = 21,
    n_circ: int = 40,
) -> float:
    """Rigid-baffle negative control: ``v_n = 0`` radiates exactly zero (W)."""
    points, normals, weights, _ = cylinder_surface_grid(
        radius=radius, length=length, n_axial=n_axial, n_circ=n_circ,
    )
    velocity = torch.zeros(points.shape[0], dtype=torch.complex128)
    return radiated_power_esm(
        points, normals, velocity, frequency=frequency,
        radius=radius, length=length, rho=rho, c=c,
        area_weights=weights,
    )
