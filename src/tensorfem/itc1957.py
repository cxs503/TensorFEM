"""ITTC-1957 friction resistance line and form-factor conversion utilities.

This module provides a self-contained toolkit for computing the ITTC-1957
friction resistance coefficient, Reynolds number, and the form-factor
conversion between total, friction, and residual resistance coefficients.

It is intended for use as a pre-processing utility in TensorFEM hydrodynamic
or FSI simulations where ship resistance parameters must be derived from
geometric and operational inputs.

Reference
---------
ITTC Recommended Procedures 2017, Section 7.5-02-01-01.2
    ``C_F = 0.075 / (log10(Re) - 2)^2``

Form-factor method (Prohaska / Holtrop-Mennen style)
    ``C_T = (1 + k) C_F + C_A``
    where ``C_A`` is the roughness allowance (default 0.0004).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch

__all__ = [
    "itc1957_friction_coefficient",
    "itc1957_reynolds_number",
    "form_factor_from_ct_cf",
    "total_resistance_coefficient",
    "itc1957_resistance",
]


# ---------------------------------------------------------------------------
# Core formulas
# ---------------------------------------------------------------------------

def itc1957_friction_coefficient(Re: float) -> float:
    """ITTC-1957 friction line coefficient.

    Parameters
    ----------
    Re : float
        Reynolds number based on ship length, must be > 1.

    Returns
    -------
    C_F : float
        Friction resistance coefficient.

    Raises
    ------
    ValueError
        If ``Re <= 1``.
    """
    Re = float(Re)
    if not math.isfinite(Re) or Re <= 1.0:
        raise ValueError("Re must be finite and greater than 1")
    return 0.075 / (math.log10(Re) - 2.0) ** 2


def itc1957_reynolds_number(L: float, V: float, nu: float = 1.188e-6) -> float:
    """Reynolds number based on characteristic length and speed.

    Parameters
    ----------
    L : float
        Characteristic length [m], must be positive.
    V : float
        Speed [m/s], must be positive.
    nu : float
        Kinematic viscosity of water [m^2/s], default 1.188e-6 (15 °C).

    Returns
    -------
    Re : float
        Reynolds number.
    """
    L, V, nu = float(L), float(V), float(nu)
    for name, val in (("L", L), ("V", V), ("nu", nu)):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be positive and finite")
    return V * L / nu


def form_factor_from_ct_cf(ct: float, cf: float) -> float:
    """Form factor ``(1 + k)`` from total and friction coefficients.

    Assumes the simplified decomposition ``C_T = (1 + k) C_F`` (i.e.
    roughness allowance ``C_A`` is neglected for the inversion).

    Parameters
    ----------
    ct : float
        Total resistance coefficient ``C_T``.
    cf : float
        Friction resistance coefficient ``C_F``.

    Returns
    -------
    form_factor : float
        ``(1 + k)`` value.
    """
    ct, cf = float(ct), float(cf)
    if cf <= 0.0:
        raise ValueError("C_F must be positive for form-factor inversion")
    return ct / cf


def total_resistance_coefficient(
    cf: float,
    form_factor: float,
    ca: float = 0.0004,
) -> float:
    """Total resistance coefficient from friction coefficient and form factor.

    ``C_T = (1 + k) * C_F + C_A``

    Parameters
    ----------
    cf : float
        Friction resistance coefficient.
    form_factor : float
        Form factor ``(1 + k)``.
    ca : float
        Roughness allowance, default 0.0004 (ITTC recommendation).

    Returns
    -------
    ct : float
        Total resistance coefficient.
    """
    cf, form_factor, ca = float(cf), float(form_factor), float(ca)
    if cf <= 0.0:
        raise ValueError("C_F must be positive")
    return form_factor * cf + ca


# ---------------------------------------------------------------------------
# Convenience calculator
# ---------------------------------------------------------------------------

def itc1957_resistance(
    L: float,
    B: float,
    T: float,
    Cb: float,
    V: float,
    nu: float = 1.188e-6,
    rho: float = 1025.0,
    form_factor: Optional[float] = None,
    ca: float = 0.0004,
) -> Dict[str, float]:
    """Full ITTC-1957 resistance parameter calculator.

    Computes ``Re``, ``C_F``, and optionally ``C_T`` (if ``form_factor`` is
    provided).  Returns all intermediate and final quantities in a single
    dictionary for easy downstream use.

    Parameters
    ----------
    L, B, T, Cb : float
        Ship length, beam, draft, and block coefficient.
    V : float
        Speed [m/s].
    nu : float
        Kinematic viscosity [m^2/s].
    rho : float
        Water density [kg/m^3].
    form_factor : float or None
        If provided, ``C_T`` is computed.  If ``None``, only ``C_F`` and
        ``Re`` are returned.
    ca : float
        Roughness allowance.

    Returns
    -------
    result : dict
        Keys: ``Re``, ``C_F``, ``C_T`` (if form_factor given),
        ``R_F`` (friction resistance [N]), ``R_T`` (total resistance [N]),
        ``displacement`` [kg], ``wetted_surface_approx`` [m^2].
    """
    L, B, T, Cb, V = float(L), float(B), float(T), float(Cb), float(V)
    nu, rho, ca = float(nu), float(rho), float(ca)
    for name, val in (("L", L), ("B", B), ("T", T), ("Cb", Cb), ("V", V),
                      ("nu", nu), ("rho", rho), ("ca", ca)):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be positive and finite")
    if not (0.0 < Cb <= 1.0):
        raise ValueError("Cb must be in (0, 1]")

    Re = itc1957_reynolds_number(L, V, nu)
    Cf = itc1957_friction_coefficient(Re)

    # Approximate wetted surface (Holtrop-Mennen simplified)
    S = (L * (B + T) - 0.0125 * T * Cb * (L + B)) * 2.0
    displacement = rho * L * B * T * Cb

    result: Dict[str, float] = {
        "Re": Re,
        "C_F": Cf,
        "wetted_surface_approx": S,
        "displacement": displacement,
    }

    if form_factor is not None:
        ff = float(form_factor)
        if ff <= 1.0:
            raise ValueError("form_factor (1+k) must be > 1")
        Ct = total_resistance_coefficient(Cf, ff, ca)
        result["form_factor"] = ff
        result["C_T"] = Ct
        result["R_F"] = 0.5 * rho * V ** 2 * S * Cf
        result["R_T"] = 0.5 * rho * V ** 2 * S * Ct
    else:
        result["R_F"] = 0.5 * rho * V ** 2 * S * Cf

    return result
