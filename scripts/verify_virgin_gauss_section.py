"""Check membrane and moment resultants and integrated elastic Gauss-shell response."""
import json
import math
import statistics
import time
from contextlib import nullcontext
from unittest.mock import patch

import torch

from tensorfem import layered_shell4_plasticity as shell


def measure(layers):
    nodes = torch.tensor([[0.,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.]], dtype=torch.float64)
    model = shell.LayeredShell4Model(nodes, torch.tensor([[0,1,2,3]]), 206e9, .3,
                                     .02, 374.2e6, 1e9, layers, gauss_thickness=True)
    history = shell.LayeredShell4State.virgin(model).points[0]
    ex, curvature = .0002, .031
    u = nodes.new_zeros(24)
    u[0::6] = ex*nodes[:,0]
    u[1::6] = -model.poisson*ex*nodes[:,1]
    u[4::6] = curvature*nodes[:,0]
    u[3::6] = model.poisson*curvature*nodes[:,1]
    # The chosen transverse strain and curvature cancel Poisson stress so
    # sigma_x = E*(ex + z*curvature) at each fibre.
    dz = model.thickness/layers
    heights = -.5*model.thickness + (torch.arange(layers,dtype=u.dtype)+.5)*dz
    reference = model.young*(ex+curvature*heights)
    def evaluate():
        return shell.element_response(model, 0, u, history)

    evaluate()
    times = {"section": [], "fiber": []}
    for k in range(5):
        for name in (("fiber","section") if k%2 else ("section","fiber")):
            context = (patch.object(shell, "_virgin_gauss_resultants", return_value=None)
                       if name == "fiber" else nullcontext())
            with context:
                start = time.process_time()
                result = evaluate()
                times[name].append(time.process_time() - start)
            if name == "fiber":
                fiber = result
            else:
                section = result
    force_error = float((section[0]-fiber[0]).norm()/fiber[0].norm())
    tangent_error = float((section[1]-fiber[1]).norm()/fiber[1].norm())
    stresses = section[3][0]
    fiber_heights = heights[:,None] + dz*nodes.new_tensor([-.5,.5])/math.sqrt(3.)
    fiber_stress = torch.stack([v.quadrature_stress[:,0] for v in stresses])
    return dict(layers=layers, thickness_m=model.thickness, modulus_pa=model.young,
                membrane_strain=ex, curvature_per_m=curvature,
                max_midpoint_stress_error_pa=float((section[2][:,:,0]-reference).abs().max()),
                membrane_N_m=float(fiber_stress.sum()*dz/2), reference_membrane_N_m=model.young*model.thickness*ex,
                moment_N=float((fiber_heights*fiber_stress).sum()*dz/2),
                reference_moment_N=model.young*model.thickness**3*curvature/12,
                force_relative_difference=force_error, tangent_relative_difference=tangent_error,
                median_element_cpu_seconds={k:statistics.median(v) for k,v in times.items()})


if __name__ == "__main__":
    print(json.dumps([measure(n) for n in (1,3,9)], indent=2, allow_nan=False))
