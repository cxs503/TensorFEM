"""Mirror both layers and test tip deflection and permuted midspan interface stresses."""
import json
import torch
from tensorfem.bimetal_thermoelastic import BimetalCase, solve_bimetal_strip
torch.set_num_threads(1)
base = BimetalCase(m=2, n=3)
swap = BimetalCase(m=1/base.m,n=1/base.n,E1=base.E2,alpha1=base.alpha2,alpha2=base.alpha1)
rows=[]
for nx in (12,24,48):
    a,b=[solve_bimetal_strip(c,nx,2) for c in (base,swap)]
    original=[a.tip_deflection,a.sigma_interface_top,a.sigma_interface_bottom]
    mirrored=[-b.tip_deflection,b.sigma_interface_bottom,b.sigma_interface_top]
    errors=[abs(x/y-1) for x,y in zip(mirrored,original)]
    rows.append(dict(nx=nx,original=original,mirrored_back=mirrored,errors=errors,passed=max(errors)<=1e-7))
print(json.dumps(rows,indent=2))
