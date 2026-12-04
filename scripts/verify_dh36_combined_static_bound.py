"""Check virtual work and Johansen yield for a superposition of strip and twisting fields."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from tensorfem.plate_patch_plastic_limit import combined_patch_lower_bound


def verify(case, material):
    a,b=case['plate_m']; u,v=case['patch_m']
    solution=combined_patch_lower_bound(a,b,*material,(u,v))
    px,py,pt=(solution[k] for k in ('p_x','p_y','p_twist'))
    mp=solution['m_p']

    def strip(x,side,width):
        r=np.abs(x)
        # d²/dx² is one inside the loaded interval and zero outside; the end moment vanishes.
        return np.where(r<=width/2,r*r/2-width*(2*side-width)/8,width/2*(r-side/2))

    nodes,weights=np.polynomial.legendre.leggauss(20)
    def grid(side,width):
        split=np.unique([-side/2,-width/2,width/2,side/2])
        points=np.concatenate([(lo+hi)/2+nodes*(hi-lo)/2 for lo,hi in zip(split[:-1],split[1:])])
        w=np.concatenate([weights*(hi-lo)/2 for lo,hi in zip(split[:-1],split[1:])])
        return points,w
    x,wx=grid(a,u); y,wy=grid(b,v); x=x[None,:]; y=y[:,None]
    xx=px*strip(x,a,u)*(abs(y)<v/2)
    yy=py*strip(y,b,v)*(abs(x)<u/2)
    xy=pt/2*np.clip(x,-u/2,u/2)*np.clip(y,-v/2,v/2)
    work_errors=[]
    for m,n in ((1,1),(3,1),(1,3),(3,5)):
        k,l=m*math.pi/a,n*math.pi/b
        w=np.cos(k*x)*np.cos(l*y)
        work=wy @ (-xx*k*k*w-yy*l*l*w+2*xy*k*l*np.sin(k*x)*np.sin(l*y)) @ wx
        applied=solution['pressure']*4*math.sin(k*u/2)*math.sin(l*v/2)/(k*l)
        work_errors.append(float(work-applied))
    # Independent spectral yield check at all four corners in the (x²,y²)
    # rectangle. No larger eigenvalue can occur outside the patch.
    principal=[]
    for x in (0.,u/2):
        for y in (0.,v/2):
            shear=pt*x*y/2
            principal.append(float(np.max(abs(np.linalg.eigvalsh([[px*strip(x,a,u),shear],
                                                                  [shear,py*strip(y,b,v)]])))/mp))
    upper=case['ridge_upper_Pa']
    if max(principal)>1.+1.e-12 or max(map(abs,work_errors))>1.e-7 or solution['pressure']>upper*(1.+1.e-12):
        raise ArithmeticError("static field failed the yield, virtual work, or kinematic bound check")
    return dict(plate_m=[a,b],patch_m=[u,v],combined_field=solution,
                normalized_principal_moment_maxima=principal,virtual_work_errors_N=work_errors,
                previous_lower_Pa=case['combined_lower_Pa'],upper_Pa=upper,
                remaining_relative_gap=max(0.,1.-solution['pressure']/upper))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bounds',type=Path);p.add_argument('--check-against',type=Path)
    args=p.parse_args();archive=json.loads(args.bounds.read_bytes())
    data=[verify(c,(archive['thickness_m'],archive['yield_stress_Pa'])) for c in archive['rows'] if c['criterion']=='johansen']
    if args.check_against:
        for row,old in zip(data,json.loads(args.check_against.read_bytes()),strict=True):
            assert row.keys()==old.keys() and row['combined_field'].keys()==old['combined_field'].keys()
            for k in row.keys()-{'combined_field'}:
                np.testing.assert_allclose(row[k],old[k],atol=1.e-8,rtol=1.e-10)
            for k,v in row['combined_field'].items():
                np.testing.assert_allclose(v,old['combined_field'][k],atol=1.e-8,rtol=1.e-10)
    print(json.dumps(data,indent=2,allow_nan=False))
