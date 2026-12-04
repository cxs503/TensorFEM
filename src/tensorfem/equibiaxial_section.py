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
    if not all(map(math.isfinite, (young, poisson, thickness, yield_stress, hardening))):
        raise ValueError("material constants and thickness must be finite")
    if young <= 0 or not -1 < poisson < .5 or thickness <= 0 or yield_stress <= 0 or hardening < 0:
        raise ValueError("invalid isotropic material or thickness")
    modulus = young/(1-poisson)
    z = np.array([-thickness/2, thickness/2])
    plastic = np.zeros(2)
    alpha = np.zeros(2)
    results = []
    for strain, curvature in strain_curvature:
        if not math.isfinite(strain) or not math.isfinite(curvature):
            raise ValueError("midplane strain and curvature must be finite")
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
        increment = np.maximum(abs(trial) - (yield_stress + hardening*alpha), 0.)/(modulus/2 + hardening)
        plastic += .5*np.sign(trial)*increment
        alpha += increment
        stress = modulus*(strain + z*curvature - plastic)
        # Exact integrals of affine stress and quadratic z*stress on each interval.
        dz = np.diff(z)
        force = np.sum(.5*dz*(stress[:-1]+stress[1:]))
        moment = np.sum(dz/6*((2*z[:-1]+z[1:])*stress[:-1]+(z[:-1]+2*z[1:])*stress[1:]))
        results.append(SectionResultants(float(force), float(moment)))
    return results
