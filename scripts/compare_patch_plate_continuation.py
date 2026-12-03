"""Compare admissible load extensions to the original two patch-plate paths."""
import argparse
import json
import math
from pathlib import Path


def compare(coarse, fine, archive):
    results = {}
    elastic = json.loads((archive / "elastic_surface_yield.json").read_text())
    roots = {f"{r['nx']}x{r['ny']}": r["first_surface_yield_Pa"] for r in elastic["meshes"]}
    baselines = {"8x4": "plate-gauss-elastic-section-8x4.json",
                 "16x8": "plate-gauss-elastic-section-16x8.json",
                 "24x12": "unload-24x12-3.json",
                 "32x16": "plate-gauss-refined-32x16.json"}
    if not coarse["meshes"] or coarse["meshes"].keys() != fine["meshes"].keys():
        raise ValueError("coarse and fine runs must contain the same nonempty mesh family")
    for mesh in coarse["meshes"]:
        if mesh not in baselines:
            raise ValueError(f"no verified loading prefix for mesh {mesh}")
        original = json.loads((archive / baselines[mesh]).read_text())
        header = original["load_ladder_Pa"]
        baseline = original["meshes"][mesh]["load_history"]["loading"]
        coarse_extension = coarse["load_ladder_Pa"][len(header):]
        fine_extension = fine["load_ladder_Pa"][len(header):]
        if len(coarse_extension) != 4 or len(fine_extension) != 8:
            raise ValueError("expected four coarse intervals, each split in two")
        for previous, current, middle, last in zip([header[-1], *coarse_extension[:-1]],
                                                   coarse_extension, fine_extension[::2],
                                                   fine_extension[1::2], strict=True):
            if last != current or not math.isclose(middle, .5*(previous+current), abs_tol=1.e-7, rel_tol=0.):
                raise ValueError("fine targets must bisect the coarse extension")
        runs = {}
        common_deflections = {}
        for label, source in (("coarse", coarse), ("fine", fine)):
            if any(source[key] != original[key] for key in ("case", "material", "configuration")):
                raise ValueError(f"{mesh} case, material or solver settings differ")
            ladder = source["load_ladder_Pa"]
            if ladder[:len(header)] != header or ladder[-1] != 3.e6:
                raise ValueError("expected the original ladder followed by a 3 MPa target")
            row = source["meshes"][mesh]
            curve = row["load_history"]["loading"]
            unload = row["load_history"]["unloading"]
            if not row["admissibility"]["admissible"] or not row["ramp_completed"]:
                raise ValueError(f"{mesh} did not accept the prescribed path")
            if not row["permanent_set_valid"] or unload[-1]["pressure_Pa"] != 0.:
                raise ValueError(f"{mesh} did not unload to zero pressure")
            if curve[-1]["pressure_Pa"] != ladder[-1]:
                raise ValueError("last equilibrium pressure differs from the prescribed target")
            for point, saved in zip(curve[:len(baseline)], baseline, strict=True):
                for key in ("pressure_Pa", "centre_deflection_m", "max_alpha", "extrapolated_surface_mises_Pa"):
                    if not math.isclose(point[key], saved[key], rel_tol=1e-9, abs_tol=1e-12):
                        raise ValueError(f"{mesh}: original loading prefix differs in {key}")
            displacements = {point["pressure_Pa"]: point["centre_deflection_m"] for point in curve}
            common_deflections[label] = [displacements[pressure] for pressure in coarse_extension]
            prev, peak = curve[-2:]
            compliance = ((peak["centre_deflection_m"]-prev["centre_deflection_m"]) /
                          (peak["pressure_Pa"]-prev["pressure_Pa"]))
            initial = curve[0]["centre_deflection_m"]/curve[0]["pressure_Pa"]
            if abs(row["first_yield_factor"] - roots[mesh]) >= 1.:
                raise ValueError("first yield differs from the independent elastic root by at least 1 Pa")
            runs[label] = dict(accepted_loads=len(curve), accepted_unloads=len(unload),
                               first_yield_pa=row["first_yield_factor"], elastic_root_pa=roots[mesh],
                               peak_pressure_pa=peak["pressure_Pa"],
                               peak_deflection_m=peak["centre_deflection_m"],
                               permanent_deflection_m=unload[-1]["centre_deflection_m"],
                               final_over_initial_incremental_stiffness=initial/compliance,
                               measured_limit_pa=row["limit_load_measured"])
        runs["fine"]["max_difference_at_shared_extension_targets_m"] = max(
            abs(a-b) for a,b in zip(common_deflections["coarse"], common_deflections["fine"], strict=True))
        results[mesh] = runs
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("fine", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(json.loads(args.coarse.read_text()), json.loads(args.fine.read_text()),
                             args.archive), indent=2, allow_nan=False))
