"""Continue certified nine-rectangle DH36 fields from the strongest stored seed."""
import argparse
import json
from pathlib import Path

from scripts.verify_dh36_stretched_refit import virtual_work_errors
from tensorfem.plate_patch_moment_basis import fixed_field_pressure_interval, refit_equilibrated_coefficients, static_patch_moment_basis
from tensorfem.plate_patch_plastic_limit import optimal_ridge_patch_upper_bound


def measure(directory, *, bisect_controls=False):
    five = json.loads((directory/"dh36-target-geometry-fields.json").read_bytes())
    nine = json.loads((directory/"dh36-target-redistribution.json").read_bytes())
    continued = {}
    if bisect_controls:
        archive = directory/"dh36-stretched-certified-continuation.json"
        continued = {tuple(r["plate_m"]+r["patch_m"]):r for r in json.loads(archive.read_bytes())}
    rows = []
    seeds = {tuple(r["plate_m"]+r["patch_m"]):r for r in five}
    for case in nine:
        a,b = case["plate_m"]
        u,v = case["patch_m"]
        args = (a,b,.020,374.2e6,(u,v))
        previous = seeds[(a,b,u,v)]
        key = (a,b,u,v)
        candidates = [previous, case]
        if bisect_controls:
            candidates.append(continued[key])
        seed = max(candidates, key=lambda r:r["certificate"]["fixed_field_lower_Pa"])
        old_lower = max(r["retained_lower_Pa"] for r in candidates)
        rectangles = case["field"]["redistribution_patches_m"]
        if bisect_controls:
            candidate = refit_equilibrated_coefficients(
                *args, seed["field"], coefficient_step=.05, iterations=8)
        else:
            candidate = static_patch_moment_basis(
                *args, include_plate_scale=True, refine_directions=True, initial_directions=8,
                certified_fit_budget=8, initial_field=seed["field"], redistribution_patches=rectangles,
                normal_redistribution=True, signed_load_components=True)
        cert = fixed_field_pressure_interval(*args,candidate)
        fraction = cert["fixed_field_lower_Pa"]/candidate["pressure_Pa"]
        errors = virtual_work_errors(a,b,u,v,candidate,fraction)
        lower=max(old_lower,cert["fixed_field_lower_Pa"])
        upper=optimal_ridge_patch_upper_bound(*args)["pressure"]
        if max(map(abs,errors))>1e-7 or lower>upper:
            raise ArithmeticError("independent virtual work or bound ordering failed")
        rows.append(dict(plate_m=[a,b],patch_m=[u,v],seed_rectangles=len(seed["field"]["redistribution_patches_m"]),
                         old_lower_Pa=old_lower,retained_lower_Pa=lower,upper_Pa=upper,
                         interval_percent=100*(1-lower/upper),virtual_work_errors_N=errors,
                         field=candidate,certificate=cert))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--bisect-controls",action="store_true")
    args=parser.parse_args()
    print(json.dumps(measure(args.directory,bisect_controls=args.bisect_controls),indent=2,allow_nan=False))
