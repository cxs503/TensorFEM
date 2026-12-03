"""Check the 64-by-32 shell first-yield bracket, accepted path and zero-load set."""
import argparse
import json
import math
from pathlib import Path

from compare_patch_surface_yield import compare

BASE = Path(__file__).resolve().parents[1] / "docs/assets/gap_pp3_von_karman"


def check(path):
    matrix = json.loads(path.read_text())
    archived = json.loads((BASE / "plate-gauss-refined-64x32.json").read_text())
    assert matrix["configuration"] == archived["configuration"]
    result = compare(matrix, json.loads((BASE / "elastic_surface_yield.json").read_text()))["meshes"]["64x32"]
    bracket = result["accepted_surface_bracket_Pa"]
    assert bracket[0] <= result["elastic_root_Pa"] <= bracket[1]
    assert abs(result["difference_Pa"]) <= 1.
    mesh = matrix["meshes"]["64x32"]
    assert mesh["ramp_completed"] and mesh["permanent_set_valid"]
    assert not mesh["limit_load_measured"]
    history = mesh["load_history"]
    assert mesh["unload_converged_steps"] == matrix["unload_steps_requested"] == 3
    assert len(history["loading"]) == 12 and len(history["unloading"]) == 4
    for stage in ("loading", "unloading"):
        for a, b in zip(history[stage], archived["meshes"]["64x32"]["load_history"][stage], strict=True):
            for key in ("pressure_Pa", "centre_deflection_m", "extrapolated_surface_mises_Pa"):
                assert math.isclose(a[key], b[key], rel_tol=1e-7, abs_tol=1e-12), (stage, key, a[key], b[key])
    last = history["unloading"][-1]
    assert last["pressure_Pa"] == 0 and math.isclose(last["centre_deflection_m"], mesh["permanent_deflection"], abs_tol=1e-12)
    modal = json.loads((BASE / "mindlin_modal_refinement_64x32.json").read_text())
    return {row["modes_per_axis"]: 100*(result["first_yield_Pa"]/row["surface_yield_Pa"] - 1.) for row in modal}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(check(parser.parse_args().path), indent=2))
