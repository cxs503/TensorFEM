"""Verify the loading prefix and distinguish a partial unload from a permanent set."""
import argparse
import json
import math
from pathlib import Path


def measure(run, baseline, roots, mesh):
    for key in ("case","material","configuration","unload_target_Pa","unload_steps_requested"):
        if run[key] != baseline[key]:
            raise ValueError(f"original and extended configurations differ in {key}")
    row = run["meshes"][mesh]
    old = baseline["meshes"][mesh]["load_history"]["loading"]
    loading = row["load_history"]["loading"]
    unload = row["load_history"]["unloading"]
    for actual, expected in zip(loading[:len(old)], old, strict=True):
        for key in ("pressure_Pa","centre_deflection_m","max_alpha","extrapolated_surface_mises_Pa"):
            if not math.isclose(actual[key],expected[key],rel_tol=1.e-9,abs_tol=1.e-12):
                raise ValueError("independent earlier loading prefix differs")
    root = next(r["first_surface_yield_Pa"] for r in roots["meshes"] if f"{r['nx']}x{r['ny']}"==mesh)
    if abs(root-row["first_yield_factor"]) >= 1.:
        raise ValueError("first yield differs from independent elastic root by at least one pascal")
    peak = loading[-1]
    if not row["ramp_completed"] or not row["admissibility"]["admissible"] or peak["pressure_Pa"] != 3.e6:
        raise ValueError("expected an admissible complete 3 MPa loading ramp")
    target = run["unload_target_Pa"]
    pressures = [peak["pressure_Pa"],*[r["pressure_Pa"] for r in unload]]
    if not unload or any(a<=b for a,b in zip(pressures,pressures[1:])):
        raise ValueError("unload path must descend from the peak")
    last = unload[-1]
    complete = last["pressure_Pa"] == target and row["unload_converged_steps"]==run["unload_steps_requested"]
    if complete != row["permanent_set_valid"] or complete != (row["unload_failure"] is None):
        raise ValueError("inconsistent unloading endpoint or verdict")
    return dict(mesh=mesh,first_yield_pa=row["first_yield_factor"],elastic_root_pa=root,
                original_loading_points=len(old),accepted_loading_points=len(loading),
                peak_pa=peak["pressure_Pa"],peak_deflection_m=peak["centre_deflection_m"],
                accepted_unloading_points=len(unload),requested_targets=run["unload_steps_requested"],
                completed_targets=row["unload_converged_steps"],target_pa=target,
                last_pressure_pa=last["pressure_Pa"],last_deflection_m=last["centre_deflection_m"],
                permanent_set_m=last["centre_deflection_m"] if complete else None,
                failure=row["unload_failure"],limit_pa=row["limit_load_measured"])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","baseline","roots"):
        p.add_argument(key,type=Path)
    p.add_argument("--mesh",required=True)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(*(json.loads(f.read_text()) for f in (args.run,args.baseline,args.roots)),args.mesh)
    if args.check_against and result!=json.loads(args.check_against.read_text()):
        raise ValueError("endpoint audit differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
