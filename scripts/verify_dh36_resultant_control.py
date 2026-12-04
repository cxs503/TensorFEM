"""Invert independently integrated DH36 loads and check simultaneous release after each prefix."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorfem.equibiaxial_section import equibiaxial_resultant_path


def measure(history, releases):
    material = history['material_SI']
    if material != releases['material_SI']:
        raise ValueError("release and loading materials differ")
    targets, rows = [], []
    for i, (source, reference, imposed) in enumerate(zip(history['combined_strain_path'], releases['continuous'],
                                                         releases['imposed_path'], strict=True), start=1):
        if reference['step'] != i or imposed != [source['midplane_strain'],source['curvature_per_m']]:
            raise ValueError("loading paths differ")
        targets.append((source['reference_membrane_N_per_m'],source['reference_moment_N']))
        # The input is independent 64-strip fibre integration. Zero-load release
        # branches separately after each prefix to preserve the prescribed history.
        states = equibiaxial_resultant_path([*targets, (0., 0.)], **material)
        loaded, free = states[-2:]
        row = dict(step=i, prescribed_force_N_per_m=targets[-1][0], prescribed_moment_N=targets[-1][1],
                   recovered_strain=loaded.midplane_strain, recovered_curvature_per_m=loaded.curvature,
                   strain_error=loaded.midplane_strain-imposed[0], curvature_error_per_m=loaded.curvature-imposed[1],
                   free_strain=free.midplane_strain, free_curvature_per_m=free.curvature,
                   free_strain_error=free.midplane_strain-reference['midplane_strain'],
                   free_curvature_error_per_m=free.curvature-reference['curvature_per_m'],
                   max_force_residual_N_per_m=max(abs(loaded.resultants.membrane_force-targets[-1][0]),
                                                  abs(free.resultants.membrane_force)),
                   max_moment_residual_N=max(abs(loaded.resultants.bending_moment-targets[-1][1]),
                                             abs(free.resultants.bending_moment)))
        if max(abs(row[k]) for k in ('strain_error','free_strain_error')) > 1.e-10:
            raise ArithmeticError("midplane strain does not reproduce the independent path")
        if max(abs(row[k]) for k in ('curvature_error_per_m','free_curvature_error_per_m')) > 1.e-8:
            raise ArithmeticError("curvature does not reproduce the independent path")
        rows.append(row)
    return dict(material_SI=material, steps=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('loading',type=Path)
    parser.add_argument('releases',type=Path)
    parser.add_argument('--check-against',type=Path)
    args = parser.parse_args()
    result = measure(json.loads(args.loading.read_bytes()), json.loads(args.releases.read_bytes()))
    if args.check_against:
        expected = json.loads(args.check_against.read_bytes())
        assert result.keys() == expected.keys() and result['material_SI'] == expected['material_SI']
        for row,old in zip(result['steps'], expected['steps'], strict=True):
            assert row.keys()==old.keys()
            for k in row:
                np.testing.assert_allclose(row[k],old[k],rtol=1.e-10,atol=1.e-9)
    print(json.dumps(result,indent=2,allow_nan=False))
