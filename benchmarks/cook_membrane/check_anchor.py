"""Check every requested refinement against the Cook displacement anchor."""
import argparse
import json
import math
from pathlib import Path


def audit(data, anchor):
    reference = data["spec"]["reference_uy_mid"]
    if reference != anchor["reference_values"][0]["value"]:
        raise ValueError("Reference displacement differs from anchor")
    tolerance = anchor["acceptance_criteria"]["displacement_accuracy"]["threshold_pct"]
    levels = sorted(data["levels"])
    if len(set(levels)) != len(levels) or len(levels) < 2 or not data["parties"]:
        raise ValueError("Expected distinct mesh levels and at least one element family")
    families = {}
    for family in dict.fromkeys([*data["parties"], *data["results"]]):
        rows = data["results"][family]
        errors = [100 * abs(rows[str(n)]["uy_mid"] / reference - 1) for n in levels]
        if not all(math.isfinite(value) for value in errors):
            raise ValueError(f"Nonfinite displacement for {family}")
        families[family] = {
            "error_pct": errors,
            "finest_within_tolerance": errors[-1] <= tolerance,
            "monotonic_toward_reference": all(b <= a for a, b in zip(errors, errors[1:])),
        }
    passed = all(row["finest_within_tolerance"] and row["monotonic_toward_reference"]
                 for row in families.values())
    return {"passed": passed, "levels": levels, "reference": reference,
            "tolerance_pct": tolerance, "families": families}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    anchor = json.loads(Path(__file__).with_name("anchor.json").read_text())
    report = audit(json.loads(args.results.read_text()), anchor)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
