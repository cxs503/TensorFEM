"""Refit migrated equilibrium fields after stretching the plate and recheck their work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.verify_dh36_static_moment_basis import quadrature, moment_at
from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval, refit_equilibrated_coefficients, static_patch_moment_basis, transfer_equilibrium_field
from tensorfem.plate_patch_plastic_limit import optimal_ridge_patch_upper_bound


def study(directory, *, direct_fit=False):
    base=json.loads((directory/"dh36-ridge-grid-crossed.json").read_text())[0]
    geometries=json.loads((directory/"dh36-affine-equilibrium-transfer.json").read_text())
    prior={}
    if direct_fit:
        prior={tuple(r["plate_m"]+r["patch_m"]):r["retained_lower_Pa"]
               for r in json.loads((directory/"dh36-stretched-plate-refit.json").read_text())}
    rows=[]
    for case in geometries:
        sx,sy=case["scale"]
        if sx==sy:
            continue
        a,b=case["plate_m"]
        u,v=case["patch_m"]
        args=(a,b,.020,374.2e6,(u,v))
        if direct_fit:
            rectangles=[(u/2,v),(u,v/2),(u/2,v/2),(a,v),(u,b)]
            candidate=static_patch_moment_basis(
                *args,include_plate_scale=True,refine_directions=True,initial_directions=8,
                certified_fit_budget=4,redistribution_patches=rectangles,
                normal_redistribution=True,signed_load_components=True)
            previous=prior[tuple(case["plate_m"]+case["patch_m"])]
        else:
            old=transfer_equilibrium_field(base["field"],sx,sy,swap_axes=case["swap_axes"])
            candidate=refit_equilibrated_coefficients(*args,old)
            previous=case["lower_Pa"]
        cert=fixed_field_pressure_interval(*args,candidate)
        fraction=cert["fixed_field_lower_Pa"]/candidate["pressure_Pa"]
        lower=max(previous,cert["fixed_field_lower_Pa"])
        upper=optimal_ridge_patch_upper_bound(*args)["pressure"]
        cores=candidate["core_halfwidths_m"]
        rectangles=candidate["redistribution_patches_m"]
        x,wx=quadrature(a/2,u/2,[i for i,_ in cores]+[i/2 for i,_ in rectangles])
        y,wy=quadrature(b/2,v/2,[i for _,i in cores]+[i/2 for _,i in rectangles])
        x,y=x[None,:],y[:,None]
        xx,yy,xy=moment_at(x,y,a,b,u,v,candidate)
        errors=[]
        for m,n in [(1,1),(3,1),(1,3),(3,5)]:
            k,l=m*math.pi/a,n*math.pi/b
            w=np.cos(k*x)*np.cos(l*y)
            work=wy@(-(k*k*xx+l*l*yy)*w+2*k*l*xy*np.sin(k*x)*np.sin(l*y))@wx
            load=4*candidate["pressure_Pa"]*np.sin(k*u/2)*np.sin(l*v/2)/(k*l)
            errors.append(float(fraction*(work-load)))
        if max(map(abs,errors))>1e-7 or lower>upper*(1+1e-10):
            raise ArithmeticError("stretched plate exceeds upper bound or violates virtual work")
        rows.append(dict(plate_m=[a,b],patch_m=[u,v],scale=[sx,sy],swap_axes=case["swap_axes"],
                         initial_lower_Pa=previous,retained_lower_Pa=lower,upper_Pa=upper,
                         interval_percent=100*(1-lower/upper),virtual_work_errors_N=errors,
                         field=candidate,certificate=cert))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--direct-fit",action="store_true",help="fit on each target geometry and compare with the archived migrated field")
    args=parser.parse_args()
    print(json.dumps(study(args.directory,direct_fit=args.direct_fit),indent=2,allow_nan=False))
