"""Unequal thickness and modulus: independent integration of beam force and moment."""
import json
import numpy as np
import torch
from tensorfem.bimetal_thermoelastic import BimetalCase, solve_bimetal_strip

torch.set_num_threads(1)
out=[]
for m,n in [(2.,3.),(.5,1/3)]:
    c=BimetalCase(m=m,n=n)
    K=np.zeros((2,2))
    f=np.zeros(2)
    for lo,hi,E,alpha in [(0,c.t1,c.E1,c.alpha1),(-c.t2,0,c.E2,c.alpha2)]:
        moments=[(hi**k-lo**k)/k for k in (1,2,3)]
        K+=E*np.array([moments[:2],moments[1:]])
        f+=E*alpha*c.dT*np.array(moments[:2])
    strain,kappa=np.linalg.solve(K,f)
    refs=np.array([-kappa*c.length**2/2,c.E1*(strain-c.alpha1*c.dT),c.E2*(strain-c.alpha2*c.dT)])
    for nx in (12,24,48):
        s=solve_bimetal_strip(c,nx,2)
        vals=np.array([s.tip_deflection,s.sigma_interface_top,s.sigma_interface_bottom])
        errors=abs(vals/refs-1)
        out.append(dict(m=m,n=n,nx=nx,reference=refs.tolist(),measured=vals.tolist(),errors=errors.tolist(),passed=bool(max(errors)<=.02)))
print(json.dumps(out,indent=2,allow_nan=False))
