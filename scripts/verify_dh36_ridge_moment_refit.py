"""Independently certify diagonal-core DH36 fields and test their sine-mode virtual work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.verify_dh36_static_moment_basis import quadrature, moment_at
from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval, refit_equilibrated_coefficients, refit_ridge_moment_field


def verify(directory, *, joint=False, ridge_grid=None):
    def read(name):
        return json.loads((directory/name).read_bytes())
    archived = read("dh36-crossed-patch-extents.json")
    old_intervals = read("dh36-ridge-moment-refit.json" if joint else "dh36-fixed-field-interval.json")
    if ridge_grid:
        old_intervals = read("dh36-joint-refit.json")
    ridges = {tuple(r["plate_m"]+r["patch_m"]): r for r in read("dh36-ridge-patch-bounds.json")["rows"]
              if r["criterion"] == "johansen"}
    result = []
    for row, old in zip(archived, old_intervals, strict=True):
        plate, patch = row["plate_m"], row["patch_m"]
        if (plate, patch) != (old["plate_m"], old["patch_m"]):
            raise ValueError("certificate and equilibrium field have different geometry")
        a,b = plate
        u,v = patch
        ridge = ridges[tuple(plate+patch)]
        if ridge_grid:
            seed_cores = {tuple(pair) for pair in row["field"]["core_halfwidths_m"]}
            ridge_cores = [pair for pair in old["field"]["core_halfwidths_m"] if tuple(pair) not in seed_cores]
            extra = [(x,y) for x,_ in ridge_cores for _,y in ridge_cores] if ridge_grid == "crossed" else []
            field = refit_equilibrated_coefficients(a,b,.020,374.2e6,patch,old["field"],
                                                    additional_core_halfwidths=extra)
        elif joint:
            field = refit_equilibrated_coefficients(a,b,.020,374.2e6,patch,old["field"])
        else:
            field = refit_ridge_moment_field(a,b,.020,374.2e6,patch,row["field"],ridge["end_distance_m"])
        cert = fixed_field_pressure_interval(a,b,.020,374.2e6,patch,field)
        scale = cert["fixed_field_lower_Pa"]/field["pressure_Pa"]
        cores = field["core_halfwidths_m"]
        rect = field["redistribution_patches_m"]
        x,wx = quadrature(a/2,u/2,[sx for sx,_ in cores]+[w/2 for w,_ in rect])
        y,wy = quadrature(b/2,v/2,[sy for _,sy in cores]+[h/2 for _,h in rect])
        x,y = x[None,:], y[:,None]
        xx,yy,xy = moment_at(x,y,a,b,u,v,field)
        errors = []
        for m,n in ((1,1),(3,1),(1,3),(3,5)):
            k,l = m*math.pi/a,n*math.pi/b
            w = np.cos(k*x)*np.cos(l*y)
            internal = wy @ (-k*k*xx*w-l*l*yy*w+2*k*l*xy*np.sin(k*x)*np.sin(l*y)) @ wx
            applied = field["pressure_Pa"]*4*np.sin(k*u/2)*np.sin(l*v/2)/(k*l)
            errors.append(float(scale*(internal-applied)))
        lower = max(old["retained_lower_Pa"], cert["fixed_field_lower_Pa"])
        upper = ridge["ridge_Pa"]
        if max(map(abs,errors)) > 1e-7 or lower > upper*(1+1e-10):
            raise ArithmeticError("field fails virtual work or violates independent upper bound")
        result.append(dict(plate_m=plate,patch_m=patch,field=field,certificate=cert,
                           prior_lower_Pa=old["retained_lower_Pa"],retained_lower_Pa=lower,
                           upper_Pa=upper,interval_percent=100*(1-lower/upper),
                           rescaled_virtual_work_errors_N=errors))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    fit_mode = parser.add_mutually_exclusive_group()
    fit_mode.add_argument("--joint", action="store_true", help="refit all coefficients of the archived ridge field")
    fit_mode.add_argument("--ridge-grid", choices=["control", "crossed"],
                        help="take one further step with unchanged or crossed ridge cores")
    args=parser.parse_args()
    print(json.dumps(verify(args.archive, joint=args.joint, ridge_grid=args.ridge_grid), indent=2, allow_nan=False))
