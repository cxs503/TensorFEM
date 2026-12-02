"""ICE-SHOW-RESEARCH-BENCH benchmark runner.

This script runs the ice research bench and emits a verdict.json with
ref vs got numerical comparisons for L4 maturity.
"""
import json
import os
from pathlib import Path

def main():
    out_dir = Path("benchmarks/ICE-SHOW-RESEARCH-BENCH")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    from tensorfem.ice_research_bench import (
        demo_ice_pressure_area,
        demo_ice_plate_flexural_limit,
        check_problem_library,
    )
    
    # Problem library check
    check = check_problem_library()
    
    # Demo 1: pressure-area law
    d1 = demo_ice_pressure_area()
    
    # Demo 2: flexural limit
    d2 = demo_ice_plate_flexural_limit()
    
    # Build verdict
    verdict = {
        "mission_id": "m29555",
        "anchor": "ICE-SHOW-RESEARCH-BENCH",
        "check": check,
        "demo1": {
            "name": "ice_pressure_area",
            "verdicts": d1["verdicts"],
            "all_passed": d1["all_passed"],
        },
        "demo2": {
            "name": "ice_plate_flexural_limit",
            "verdicts": d2["verdicts"],
            "all_passed": d2["all_passed"],
        },
        "all_passed": check["passed"] and d1["all_passed"] and d2["all_passed"],
        "repro_cmd": "python benchmarks/ICE-SHOW-RESEARCH-BENCH/run.py",
        "artifacts": [
            "benchmarks/ICE-SHOW-RESEARCH-BENCH/verdict.json",
            "artifacts/ice_research_bench/pressure_area.png",
            "artifacts/ice_research_bench/flexural_limit.png",
        ],
    }
    
    with open(out_dir / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    
    print(json.dumps(verdict, indent=2))
    print(f"\nOverall verdict: {'PASS' if verdict['all_passed'] else 'FAIL'}")
    return 0 if verdict["all_passed"] else 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
