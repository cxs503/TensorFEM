"""Verify continuous DH36 section resultants against independent fibre integration and unloading data."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from tensorfem.equibiaxial_section import equibiaxial_section_path
from verify_layered_shell_reverse_bending import fiber_response


def measure(archive):
    material = archive['material_SI']
    onset = archive['first_yield_per_m']
    peak = archive['positive_peak_per_m']
    cyclic = []
    for row in archive['rows']:
        if row['layers'] != 17:
            continue
        reverse = row['reverse_curvature_per_m']
        path = [(0., peak), (0., reverse)]
        response = equibiaxial_section_path(path, **material)[-1]
        def release(k):
            return equibiaxial_section_path([*path, (0.,k)], **material)[-1].bending_moment
        free = brentq(release, reverse, peak, xtol=1.e-14)
        cyclic.append(dict(reverse_to_surface_yield=row['reverse_to_surface_yield'], reverse_moment_N=response.bending_moment,
                           free_curvature_per_m=free, release_moment_N=release(free),
                           reference_moment_error_N=response.bending_moment-row['reference_reverse_moment_N'],
                           reference_free_error_per_m=free-row['reference_free_curvature_per_m']))
    half = material['thickness']/2
    modulus = material['young']/(1-material['poisson'])
    strain_y = material['yield_stress']/modulus
    path = [(a*strain_y, b*onset) for a,b in ((.7,1.2),(-.45,1.8),(.15,-1.4),(-.8,-.3),(.1,.0))]
    response = equibiaxial_section_path(path, **material)
    mixed = []
    for i, result in enumerate(response):
        def stress(z):
            strains = [strain+z*k for strain,k in path[:i+1]]
            return fiber_response(strains, modulus, material['yield_stress'], material['hardening'])[0]
        # Independent quadrature on fixed strips, with adaptive sampling inside each strip.
        def integrate(strips):
            edges = np.linspace(-half, half, strips+1)
            force = moment = 0.
            for lo, hi in zip(edges[:-1], edges[1:]):
                force += quad(stress,lo,hi,epsrel=1.e-10,epsabs=1.e-6)[0]
                moment += quad(lambda z: z*stress(z),lo,hi,epsrel=1.e-10,epsabs=1.e-8)[0]
            return force, moment
        coarse_force, coarse_moment = integrate(32)
        force, moment = integrate(64)
        force_scale = material['yield_stress']*material['thickness']
        moment_scale = material['yield_stress']*half**2
        if (max(abs(force-result.membrane_force),abs(force-coarse_force)) > 1.e-8*force_scale
                or max(abs(moment-result.bending_moment),abs(moment-coarse_moment)) > 1.e-8*moment_scale):
            raise ArithmeticError("continuous section or independent strip refinement disagrees")
        mixed.append(dict(midplane_strain=path[i][0], curvature_per_m=path[i][1], **asdict(result),
                          reference_membrane_N_per_m=force, reference_moment_N=moment,
                          reference_force_refinement_N_per_m=force-coarse_force, reference_moment_refinement_N=moment-coarse_moment,
                          force_error_N_per_m=result.membrane_force-force, moment_error_N=result.bending_moment-moment))
    return dict(material_SI=material, cyclic_bending=cyclic, combined_strain_path=mixed)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=measure(json.loads(args.reference.read_bytes()))
    if args.check_against:
        expected=json.loads(args.check_against.read_bytes())
        if result.keys()!=expected.keys() or result['material_SI']!=expected['material_SI']:
            raise ValueError("material or result keys differ")
        for key in ('cyclic_bending','combined_strain_path'):
            for row,old in zip(result[key],expected[key],strict=True):
                if row.keys()!=old.keys() or any(not math.isclose(v,old[k],rel_tol=1.e-10,abs_tol=1.e-8) for k,v in row.items()):
                    raise ValueError(f"{key} history differs")
    print(json.dumps(result,indent=2,allow_nan=False))
