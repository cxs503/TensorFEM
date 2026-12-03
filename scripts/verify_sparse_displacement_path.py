"""Compare full DH36 displacement and zero-pressure paths with dense and sparse tangents."""
import argparse
import json
from pathlib import Path

import torch

from tensorfem.layered_shell4_plasticity import LayeredShell4State, assemble_layered_shell4
from tensorfem.plate_patch_plastic_displacement import _augmented_tangent, run_patch_plastic_displacement_path


def path(nx, sparse):
    return run_patch_plastic_displacement_path(
        2., 1., .020, young=206e9, poisson=.3, yield_stress=374.2e6, hardening=1e9,
        nx=nx, ny=nx//2, layers=4, patch=(.5, .5), deflection_ratios=(.5, 1., 2., 3.),
        geometric=True, gauss_thickness=True, sparse_tangent=sparse,
        unload_steps=18, zero_load_residual_tolerance=1e-7)


def measure(nx):
    dense, sparse = path(nx, False), path(nx, True)
    if any(not p.permanent_set_valid or p.unloading[-1].load_factor != 0. for p in (dense,sparse)):
        raise ArithmeticError("both controls must complete the zero-load equilibrium")
    if len(dense.loading)!=len(sparse.loading) or len(dense.unloading)!=len(sparse.unloading):
        raise ArithmeticError("different number of accepted increments")
    model, info = sparse.model, sparse.info
    zero = torch.zeros_like(sparse.displacement)
    _, tangent, _, _ = assemble_layered_shell4(model, zero, LayeredShell4State.virgin(model),
                                               geometric=True, sparse_tangent=True)
    mask = torch.ones(model.n_dofs,dtype=torch.bool)
    mask[info['fixed_dofs']] = False
    free = torch.nonzero(mask).flatten()
    eq = torch.full((model.n_dofs,),-1,dtype=torch.long)
    eq[free] = torch.arange(len(free))
    centre_dof = 6*((nx//2)*(nx//2+1)+nx//4)+2
    matrix = _augmented_tangent(tangent,free,eq,int(eq[centre_dof]),info['reference_load'])
    def observe(p):
        return dict(pressure_pa=[q.load_factor for q in p.loading+p.unloading],
                    centre_m=[q.centre_deflection for q in p.loading+p.unloading],
                    peak_alpha=[q.max_alpha for q in p.loading+p.unloading],
                    permanent_m=p.permanent_deflection, free_residual=p.zero_load_residual_norm)
    def delta(key, a, b):
        return max(abs(x-y) for x,y in zip(a[key], b[key]))
    a,b=observe(dense),observe(sparse)
    result=dict(nx=nx,ny=nx//2,augmented_equations=matrix.shape[0],nonzeros=matrix._nnz(),
                dense_matrix_bytes=matrix.numel()*matrix.element_size(),
                coo_matrix_bytes=matrix.values().nbytes+matrix.indices().nbytes,
                max_pressure_difference_pa=delta('pressure_pa',a,b),
                max_centre_difference_m=delta('centre_m',a,b), max_alpha_difference=delta('peak_alpha',a,b),
                dense=a,sparse=b)
    if result['max_pressure_difference_pa']>1e-3 or result['max_centre_difference_m']>1e-9 or result['max_alpha_difference']>1e-9:
        raise ArithmeticError("paired trajectories disagree")
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nx',required=True,type=int,choices=(8,16))
    parser.add_argument('--check-against',type=Path)
    args=parser.parse_args()
    result=measure(args.nx)
    if args.check_against and result!=json.loads(args.check_against.read_bytes()):
        raise ValueError('displacement path differs from the archived single-thread CPU run')
    print(json.dumps(result,indent=2,allow_nan=False))
