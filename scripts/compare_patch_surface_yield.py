"""Compare measured patch-plate onset with independent, same-mesh elastic roots."""
import argparse
import json
import math
from pathlib import Path

from gap_pp3_3grid_merge import load_shards


def compare(matrix, reference):
    case = matrix["case"]
    configuration = matrix["configuration"]
    controls = dict(a_m=case["a"], b_m=case["b"], thickness_m=case["t"], patch_m=case["patch"],
                    material=case["grade"], temperature_C=case["temperature_c"], E_Pa=case["young"],
                    poisson=case["poisson"], inplane_restrained=configuration["inplane_restrained"],
                    membrane_kinematics=configuration["membrane_kinematics"])
    for key, value in controls.items():
        if reference[key] != value:
            raise ValueError(f"reference differs in {key}")
    if not configuration["geometric"]:
        raise ValueError("reference requires geometrically nonlinear equilibrium")
    roots = {(row["nx"], row["ny"]): row for row in reference["meshes"]}
    measured = {}
    for name, mesh in matrix["meshes"].items():
        root = roots[mesh["nx"], mesh["ny"]]
        strength = root["strength_Pa"]
        if not math.isclose(strength, matrix["material"]["yield_stress_MPa"] * 1e6, rel_tol=1e-12):
            raise ValueError("reference uses a different yield stress")
        target = root["first_surface_yield_Pa"]
        loading = mesh["load_history"]["loading"]
        bracket = next(([left["pressure_Pa"], right["pressure_Pa"]] for left, right in zip(loading, loading[1:])
                        if left["extrapolated_surface_mises_Pa"] <= strength <= right["extrapolated_surface_mises_Pa"]), None)
        value = mesh["first_yield_factor"]
        measured[name] = dict(first_yield_Pa=value, elastic_root_Pa=target,
                              difference_Pa=value-target if value is not None else None,
                              relative_error=value/target-1 if value is not None else None,
                              accepted_surface_bracket_Pa=bracket, root_bracket_Pa=root["bracket_Pa"],
                              loading_points=len(loading), unload_steps=mesh["unload_converged_steps"],
                              permanent_deflection_m=mesh["permanent_deflection"])
    return dict(controls=controls, path_configuration=configuration, meshes=measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    matrix, _, missing = load_shards(args.shards)
    if missing:
        parser.error(f"missing requested shards: {missing}")
    print(json.dumps(compare(matrix, json.loads(args.reference.read_text())), indent=2, allow_nan=False))
