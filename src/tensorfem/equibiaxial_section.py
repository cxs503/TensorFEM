"""Continuous-thickness plane-stress J2 integration for equal biaxial plate strains."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SectionResultants:
    """Membrane force (N/m) and bending moment (N) in either principal direction."""
    membrane_force: float
    bending_moment: float


def equibiaxial_section_path(strain_curvature, *, young, poisson, thickness, yield_stress, hardening):
    """Integrate a virgin homogeneous rectangular section along a strain-controlled path.

    Each pair is (equal principal midplane strain, equal curvature in 1/m).
    Strain at height z is midplane strain + z*curvature. Between consecutive
    pairs use proportional increments. Isotropic linear hardening includes
    perfect plasticity at H=0. The output has one resultant per input pair.
    """
    modulus = _biaxial_modulus(young, poisson, thickness, yield_stress, hardening)
    state = _virgin(thickness)
    results = []
    for strain, curvature in strain_curvature:
        state, result, _ = _advance(state, strain, curvature, thickness, modulus, yield_stress, hardening)
        results.append(result)
    return results


def _biaxial_modulus(young, poisson, thickness, yield_stress, hardening):
    if not all(map(math.isfinite, (young, poisson, thickness, yield_stress, hardening))):
        raise ValueError("material constants and thickness must be finite")
    if young <= 0 or not -1 < poisson < .5 or thickness <= 0 or yield_stress <= 0 or hardening < 0:
        raise ValueError("invalid isotropic material or thickness")
    return young/(1-poisson)


def _virgin(thickness):
    return np.array([-thickness/2, thickness/2]), np.zeros(2), np.zeros(2)


def _advance(state, strain, curvature, thickness, modulus, yield_stress, hardening, *, tangent=False):
    if not math.isfinite(strain) or not math.isfinite(curvature):
        raise ValueError("midplane strain and curvature must be finite")
    z, plastic, alpha = state
    # On each old interval both trial stress and current strength are affine.
    # Insert every crossing of either the tensile or the compressive yield surface.
    trial = modulus*(strain + z*curvature - plastic)
    strength = yield_stress + hardening*alpha
    cuts = [z]
    for gap in (trial-strength, -trial-strength):
        a, b = gap[:-1], gap[1:]
        crosses = ((a < 0) & (b > 0)) | ((a > 0) & (b < 0))
        cuts.append(z[:-1][crosses] + np.diff(z)[crosses]*(-a[crosses]/(b[crosses]-a[crosses])))
    new_z = np.unique(np.concatenate(cuts))
    plastic = np.interp(new_z, z, plastic)
    alpha = np.interp(new_z, z, alpha)
    z = new_z
    trial = modulus*(strain + z*curvature - plastic)
    strength = yield_stress + hardening*alpha
    increment = np.maximum(abs(trial) - strength, 0.)/(modulus/2 + hardening)
    plastic += .5*np.sign(trial)*increment
    alpha += increment
    stress = modulus*(strain + z*curvature - plastic)
    # Exact integrals of affine stress and quadratic z*stress on each interval.
    dz = np.diff(z)
    force = np.sum(.5*dz*(stress[:-1]+stress[1:]))
    moment = np.sum(dz/6*((2*z[:-1]+z[1:])*stress[:-1]+(z[:-1]+2*z[1:])*stress[1:]))
    section = SectionResultants(float(force), float(moment))
    jacobian = None
    if tangent:
        # Crossings are already knots. The consistent modulus is constant on
        # each open interval; stress continuity cancels yield-front boundary terms.
        flowing = abs(.5*(trial[:-1]+trial[1:])) > .5*(strength[:-1]+strength[1:])
        moduli = np.where(flowing, modulus*hardening/(modulus/2+hardening), modulus)
        half = thickness/2
        left, right = z[:-1]/half, z[1:]/half
        weights = moduli*dz/thickness
        coupling = np.sum(weights*(left+right)/2)
        jacobian = np.array([[weights.sum(), coupling],
                             [coupling, np.sum(weights*(left*left+left*right+right*right)/3)]])
    return (z, plastic, alpha), section, jacobian


@dataclass(frozen=True)
class SectionEquilibrium:
    """Accepted midplane strain, curvature in 1/m and equilibrated resultants."""
    midplane_strain: float
    curvature: float
    resultants: SectionResultants


def equibiaxial_resultant_path(force_moment, *, young, poisson, thickness, yield_stress, hardening):
    """Solve each prescribed (N/m, N) pair from the previous accepted J2 state.

    Between accepted endpoints use a proportional strain increment. Supply
    intermediate force targets to resolve the loading history. Perfectly plastic
    sections can reach a limiting load where equilibrium ceases to be unique.
    """
    modulus = _biaxial_modulus(young, poisson, thickness, yield_stress, hardening)
    half = thickness/2
    scale = np.array([thickness, thickness*half])
    state = _virgin(thickness)
    x = np.zeros(2)  # midplane strain and outer-fibre bending strain
    results = []
    previous = np.zeros(2)
    compliance = np.array([1., 3.])/modulus
    for force, moment in force_moment:
        target = np.array([force, moment], dtype=float)/scale
        if not np.isfinite(target).all():
            raise ValueError("force and moment must be finite")
        tolerance = 1.e-12*max(yield_stress, float(np.linalg.norm(target, ord=np.inf)))
        x = x + compliance*(target-previous)
        for _ in range(60):
            trial, loads, jacobian = _advance(state, x[0], x[1]/half, thickness,
                                              modulus, yield_stress, hardening, tangent=True)
            residual = target - np.array([loads.membrane_force, loads.bending_moment])/scale
            if np.linalg.norm(residual, ord=np.inf) <= tolerance:
                state = trial
                previous = np.array([loads.membrane_force, loads.bending_moment])/scale
                results.append(SectionEquilibrium(float(x[0]), float(x[1]/half), loads))
                break
            try:
                update = np.linalg.solve(jacobian, residual)
            except np.linalg.LinAlgError as exc:
                raise ValueError("section has no incremental stiffness for this load target") from exc
            # Dissipative return mapping has a positive-semidefinite Jacobian.
            # Backtrack past active-set changes without committing trial histories.
            for cut in range(24):
                candidate = x + update*2.**-cut
                _, proposed, _ = _advance(state, candidate[0], candidate[1]/half, thickness,
                                           modulus, yield_stress, hardening)
                error = target - np.array([proposed.membrane_force, proposed.bending_moment])/scale
                if np.linalg.norm(error) < np.linalg.norm(residual):
                    x = candidate
                    break
            else:
                raise ValueError("no residual-reducing step for the prescribed section loads")
        else:
            raise ValueError("section loads did not equilibrate within 60 iterations")
    return results
