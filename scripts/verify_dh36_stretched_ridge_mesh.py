"""Independently verify physical-axis ridge mesh work against certified stretched plate fields."""
import argparse
import json
from pathlib import Path

from scripts.plate_mechanism_lp_bound import reconstructed_hinge_work, ridge_mechanism_upper_bound
from scripts.verify_dh36_clipped_patch_work import slice_work
from tensorfem.plate_patch_plastic_limit import optimal_ridge_patch_upper_bound


def measure(source):
    rows = []
    for case in json.loads(source.read_bytes()):
        a,b = case["plate_m"]
        u,v = case["patch_m"]
        lower = case["retained_lower_Pa"]
        ridge = optimal_ridge_patch_upper_bound(a,b,.020,374.2e6,(u,v))
        previous_objective = ridge["pressure"]
        best_upper = ridge["pressure"]
        levels = []
        for level in range(3):
            fit = ridge_mechanism_upper_bound(a,b,37420.,(u,v),ridge["ridge_end_distance"],
                                              levels=level,fit_patch_edges=True,ridge_axis=ridge["ridge_axis"])
            bounds = ((a-u)/2,(a+u)/2,(b-v)/2,(b+v)/2)
            work = sum(slice_work(fit["nodes"][list(t)],fit["w"][list(t)],bounds)[1]
                       for t in fit["tris"])
            rotation_length,check = reconstructed_hinge_work(fit)
            upper = 37420.*rotation_length/work
            # The exact nested LP optimum is nonincreasing. Reconstructing
            # a feasible displacement's work can give a larger value because
            # tiny slack violations contribute positive hinge rotation.
            if (abs(work-1.)>1e-9 or check>1e-7 or lower>upper or
                    fit["pressure"]>previous_objective+1e-4):
                raise ArithmeticError("ridge mechanism fails independent work or admissible ordering")
            levels.append(dict(level=level,triangles=len(fit["tris"]),upper_Pa=upper,
                               lp_objective_Pa=fit["pressure"],
                               unit_work=work,dihedral_residual=check))
            previous_objective=fit["pressure"]
            best_upper=min(best_upper,upper)
        rows.append(dict(plate_m=[a,b],patch_m=[u,v],ridge_axis=ridge["ridge_axis"],
                         end_distance_m=ridge["ridge_end_distance"],roof_upper_Pa=ridge["pressure"],
                         static_lower_Pa=lower,levels=levels,
                         interval_percent=100*(1-lower/best_upper)))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("static_fields",type=Path)
    print(json.dumps(measure(p.parse_args().static_fields),indent=2,allow_nan=False))
