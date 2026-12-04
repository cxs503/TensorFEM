"""Recover an analytic one-DOF shear displacement in a translated Shell4 frame."""
import argparse
import json
from pathlib import Path

import torch

from tensorfem.layered_shell4_plasticity import (
    LayeredShell4Model, LayeredShell4State, assemble_layered_shell4,
    solve_layered_shell4_increment,
)


def measure():
    nodes = torch.tensor([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]],dtype=torch.float64)
    model = LayeredShell4Model(nodes, torch.tensor([[0,1,2,3]]), 200000., .3, .1, 250., 1200., 5)
    state = LayeredShell4State.virgin(model)
    free = 8
    fixed = torch.arange(24)[torch.arange(24) != free]
    stiffness = .5*model.shear_correction*model.young/(2*(1+model.poisson))*model.thickness
    rows = []
    for translation in (0., 2.**30, -2.**30):
        high = nodes.new_zeros(24)
        high[2::6] = translation
        for exact in (2.**-30, -2.**-32):
            load = torch.zeros_like(high)
            load[free] = stiffness*exact
            for sparse in (False,True):
                step = solve_layered_shell4_increment(model,load,1.,fixed,state,high,tolerance=1e-14,
                                                       sparse_tangent=sparse,displacement_correction=torch.zeros_like(high))
                force, *_ = assemble_layered_shell4(model,step.displacement,state,
                                                    displacement_correction=step.displacement_correction)
                rounded, *_ = assemble_layered_shell4(model,step.displacement,state)
                displacement = float(step.displacement[free]-translation)+float(step.displacement_correction[free])
                residual = float((force-load)[free])
                if abs(displacement-exact)>1e-21 or abs(residual)>1e-14:
                    raise ValueError("one-degree-of-freedom shear control failed")
                rows.append(dict(translation_m=translation, prescribed_increment_m=exact,sparse=sparse,
                                 measured_increment_m=displacement,iterations=step.iterations,
                                 residual_N=residual,rounded_residual_N=float((rounded-load)[free])))
    return dict(stiffness_N_m=stiffness,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    result=measure()
    if args.check_against and result!=json.loads(args.check_against.read_bytes()):
        raise ValueError("analytic increment differs from the archived record")
    print(json.dumps(result,indent=2,allow_nan=False))
