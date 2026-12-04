"""Certify transported steel-plate moment fields and compare independent tensor samples."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.verify_dh36_static_moment_basis import moment_at
from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval, transfer_equilibrium_field
from tensorfem.plate_patch_plastic_limit import optimal_ridge_patch_upper_bound


def study(archive):
    base = json.loads(archive.read_bytes())[0]
    a,b = base["plate_m"]
    u,v = base["patch_m"]
    field=base["field"]
    rng=np.random.default_rng(241)
    x,y=rng.uniform(-.5,.5,(2,512))*np.array([[a],[b]])
    xx,yy,xy=moment_at(x,y,a,b,u,v,field)
    rows=[]
    for sx,sy,swap in [(1.,1.,False),(1.,1.,True),(.5,.5,False),(.75,1.,False),(1.25,1.,False),(.75,1.2,True)]:
        length,width=(sx*b,sy*a) if swap else (sx*a,sy*b)
        patch=(sx*v,sy*u) if swap else (sx*u,sy*v)
        mapped=transfer_equilibrium_field(field,sx,sy,swap_axes=swap)
        lateral,longitudinal=(y,x) if swap else (x,y)
        check=moment_at(sx*lateral,sy*longitudinal,length,width,*patch,mapped)
        reference=(sx*sx*(yy if swap else xx),sy*sy*(xx if swap else yy),sx*sy*xy)
        error=float(np.abs(np.asarray(check)-reference).max())
        if error>1e-7:
            raise ArithmeticError("transferred moments fail the affine tensor identity")
        certificate=fixed_field_pressure_interval(length,width,.020,374.2e6,patch,mapped)
        lower=certificate["fixed_field_lower_Pa"]
        upper=optimal_ridge_patch_upper_bound(length,width,.020,374.2e6,patch)["pressure"]
        if lower>upper*(1+1e-10):
            raise ArithmeticError("static certificate exceeds independent kinematic upper bound")
        if sx==sy:
            np.testing.assert_allclose(lower,base["certificate"]["fixed_field_lower_Pa"]/sx**2,rtol=2e-12)
        rows.append(dict(plate_m=[length,width],patch_m=patch,swap_axes=swap,scale=[sx,sy],
                         tensor_error_N=error,lower_Pa=lower,upper_Pa=upper,
                         interval_percent=100*(1-lower/upper),certificate=certificate))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    print(json.dumps(study(args.archive),indent=2,allow_nan=False))
