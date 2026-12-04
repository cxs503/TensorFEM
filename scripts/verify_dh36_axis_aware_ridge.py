"""Check both ridge directions against independent strip integration and scalar minimization."""
import json
import math

from scipy.optimize import minimize_scalar

from scripts.verify_dh36_ridge_patch import check_volume
from tensorfem.plate_patch_plastic_limit import optimal_ridge_patch_upper_bound, yield_line_patch_upper_bound


def study():
    rows=[]
    for a,b,u,v in ((2.,1.,.5,.5),(1.,2.,.5,.5),(2.,1.,2.,1.),(1.,1.,1.,1.),
                    (1.,1.,.8,.25),(1.,1.,.25,.8),(2.,1.,1.,.25)):
        for criterion in ("johansen","von_mises"):
            bound=optimal_ridge_patch_upper_bound(a,b,.02,374.2e6,(u,v),yield_criterion=criterion)
            hinge=374.2e6*.02**2/4*(2/math.sqrt(3) if criterion=="von_mises" else 1)
            reference=[]
            for length,width,xpatch,ypatch in [(a,b,u,v),(b,a,v,u)]:
                def pressure(d):
                    slopes=4*math.hypot(d,width/2)*math.hypot(1/d,2/width)+(length-2*d)*4/width
                    return hinge*slopes/check_volume(length,width,xpatch,ypatch,d)
                opt=minimize_scalar(pressure,bounds=(0,length/2),method="bounded",options={"xatol":1e-12})
                assert opt.success
                reference.append(min(opt.fun,pressure(length/2)))
            point=yield_line_patch_upper_bound(a,b,.02,374.2e6,(u,v),yield_criterion=criterion)
            exact=min(reference)
            if abs(bound['pressure']-exact)>1e-5 or bound['pressure']>point['pressure']+1e-6:
                raise ArithmeticError("ridge bound disagrees with independent work or point mechanism")
            rows.append(dict(plate_m=[a,b],patch_m=[u,v],criterion=criterion,axis=bound['ridge_axis'],
                             end_distance_m=bound['ridge_end_distance'],point_Pa=point['pressure'],
                             upper_Pa=bound['pressure'],independent_x_Pa=reference[0],independent_y_Pa=reference[1],
                             independent_error_Pa=bound['pressure']-exact))
    return rows


if __name__=="__main__":
    print(json.dumps(study(),indent=2,allow_nan=False))
