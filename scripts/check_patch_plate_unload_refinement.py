"""Compare pressure-aligned unloading displacements from matched 3, 6 and 12 target paths."""
import argparse
import json
import math
from pathlib import Path


def compare(paths, mesh):
    base = paths[0]
    reference = base["meshes"][mesh]["load_history"]
    pressures = [ref["pressure_Pa"] for ref in reference["unloading"]]
    result = []
    for count, run in zip((3,6,12), paths, strict=True):
        if run["unload_steps_requested"] != count or any(run[k] != base[k] for k in (
                "configuration","case","material","load_ladder_Pa","unload_target_Pa")):
            raise ValueError("expected the same plate and load path with 3, 6 and 12 unload targets")
        m = run["meshes"][mesh]
        hist = m["load_history"]
        for a,b in zip(hist["loading"],reference["loading"],strict=True):
            for key in ("pressure_Pa","centre_deflection_m","extrapolated_surface_mises_Pa","max_alpha"):
                if not math.isclose(a[key],b[key],rel_tol=1e-9,abs_tol=1e-12):
                    raise ValueError("different accepted loading states")
        if not m["permanent_set_valid"] or m["unload_converged_steps"] != count or hist["unloading"][-1]["pressure_Pa"] != 0:
            raise ValueError("incomplete unloading path")
        shared = []
        for target,previous in zip(pressures,reference["unloading"]):
            hits = [v for v in hist["unloading"] if math.isclose(v["pressure_Pa"],target,rel_tol=0.,abs_tol=1e-6)]
            if len(hits) != 1:
                raise ValueError("expected one observation at each shared pressure")
            shared.append(dict(pressure_Pa=target,centre_deflection_m=hits[0]["centre_deflection_m"],
                               difference_from_three_m=hits[0]["centre_deflection_m"]-previous["centre_deflection_m"]))
        result.append(dict(target_count=count,accepted_unload_points=len(hist["unloading"]),
                           permanent_deflection_m=m["permanent_deflection"],shared=shared,
                           max_shared_difference_m=max(abs(x["difference_from_three_m"]) for x in shared)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=3)
    parser.add_argument("--mesh",default="24x12")
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(p.read_text()) for p in args.paths],args.mesh),indent=2,allow_nan=False))
