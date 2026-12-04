"""Verify a statically admissible twist field by local equilibrium and virtual work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from tensorfem.plate_patch_plastic_limit import patch_twist_lower_bound, strip_lower_bound


def verify(a,b,u,v,pressure,limit):
    def moment(x,y):
        return pressure/2*np.clip(x,-u/2,u/2)*np.clip(y,-v/2,v/2)
    # Integrate the mixed derivative over control volumes that straddle the
    # patch edges. The four corners suffice even when the derivative jumps.
    x,y=np.linspace(-a/2,a/2,18),np.linspace(-b/2,b/2,14)
    moments=moment(x[None,:],y[:,None])
    internal=2*np.diff(np.diff(moments,axis=1),axis=0)
    wx=np.maximum(0,np.minimum(x[1:],u/2)-np.maximum(x[:-1],-u/2))
    wy=np.maximum(0,np.minimum(y[1:],v/2)-np.maximum(y[:-1],-v/2))
    local=float(np.max(abs(internal-pressure*wy[:,None]*wx)))
    # Smooth test displacements vanish on the supported edges. Independently
    # integrate the internal work by Gauss quadrature on the material subregions.
    nodes,weights=np.polynomial.legendre.leggauss(20)
    def factor(k,side,width):
        levels=np.unique([-side/2,-width/2,width/2,side/2])
        result=0.
        for lo,hi in zip(levels[:-1],levels[1:]):
            pos=(lo+hi)/2+(hi-lo)/2*nodes
            result+=(hi-lo)/2*np.dot(weights,np.clip(pos,-width/2,width/2)*(-k*np.sin(k*pos)))
        return result
    work=[]
    for m,n in ((1,1),(1,3),(3,5)):
        k,l=m*math.pi/a,n*math.pi/b
        virtual=pressure*factor(k,a,u)*factor(l,b,v)
        applied=pressure*4*math.sin(k*u/2)*math.sin(l*v/2)/(k*l)
        work.append(float(virtual-applied))
    if max(local,*map(abs,work))>1.e-7 or not math.isclose(float(abs(moments).max()),limit,rel_tol=1.e-13):
        raise ArithmeticError("static field failed local load, virtual work or yield check")
    return dict(max_local_force_error_N=local,virtual_work_errors_per_unit_displacement_N=work)


def study(ridge):
    t,sy=ridge['thickness_m'],ridge['yield_stress_Pa']
    rows=[]
    for case in ridge['rows']:
        a,b=case['plate_m'];u,v=case['patch_m'];rule=case['criterion']
        field=patch_twist_lower_bound(a,b,t,sy,(u,v),yield_criterion=rule)
        pressure=field['pressure']
        row=dict(plate_m=[a,b],patch_m=[u,v],criterion=rule,twist_lower_Pa=pressure,
                 ridge_upper_Pa=case['ridge_Pa'], **verify(a,b,u,v,pressure,field['max_twist_moment']))
        if rule=='johansen':
            strip=strip_lower_bound(a,b,t,sy,(u,v))['pressure']
            lower=max(pressure,strip)
            row.update(strip_lower_Pa=strip,combined_lower_Pa=lower,
                       maximum_relative_gap_to_ridge=(case['ridge_Pa']-lower)/case['ridge_Pa'])
        if pressure>case['ridge_Pa']:
            raise ArithmeticError("static bound exceeds kinematic bound")
        rows.append(row)
    return dict(thickness_m=t,yield_stress_Pa=sy,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ridge',type=Path);p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=study(json.loads(args.ridge.read_bytes()))
    if args.check_against:
        old=json.loads(args.check_against.read_bytes())
        assert old.keys()==result.keys() and old['yield_stress_Pa']==result['yield_stress_Pa'] and old['thickness_m']==result['thickness_m']
        for r,o in zip(result['rows'],old['rows'],strict=True):
            assert r.keys()==o.keys() and r['criterion']==o['criterion']
            for k in r.keys()-{'criterion'}:
                np.testing.assert_allclose(r[k],o[k],rtol=1.e-10,atol=1.e-8)
    print(json.dumps(result,indent=2,allow_nan=False))
