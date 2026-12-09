"""Equal-layer strip under uniform temperature change, SI. Signed free-end displacement."""
import json
from pathlib import Path
import torch
from tensorfem.bimetal_thermoelastic import BimetalCase,solve_bimetal_strip

torch.set_num_threads(1)
rows=[]
for delta in (100.,-100.):
    case=BimetalCase(dT=delta)
    # Equal moduli and thicknesses: zero bending moment fixes this exact beam curvature.
    kappa=1.5*(case.alpha1-case.alpha2)*delta/case.h
    reference=-kappa*case.length**2/2
    for nx in (12,24,48):
        result=solve_bimetal_strip(case,nx,2)
        err=abs(result.tip_deflection/reference-1)
        # At y=0 the common axial strain is the average free thermal strain.
        top_ref = -case.E1 * (case.alpha1-case.alpha2)*delta/2
        bottom_ref = -top_ref
        stress_error = max(abs(result.sigma_interface_top/top_ref-1),
                           abs(result.sigma_interface_bottom/bottom_ref-1))
        rows.append(dict(delta_K=delta,nx=nx,ny_per_layer=2,tip_m=result.tip_deflection,
                         reference_m=reference,relative_error=err,passed=err<=0.02 and stress_error<=0.02,
                         stress_error=stress_error,top_pa=result.sigma_interface_top,bottom_pa=result.sigma_interface_bottom,top_reference_pa=top_ref,
                         displacement_m=result.displacement.tolist()))
print(json.dumps(rows,allow_nan=False))
