"""Independently check the two loads, refinement, truncation and ALM sweeps."""
import argparse
import json
import math
from pathlib import Path

def check_row(row, params):
    load = row["load"]
    radius = params["R"]
    modulus = params["E"] / (1 - params["nu"]**2)
    a = (3 * load * radius / (4 * modulus)) ** (1 / 3)
    delta = a*a / radius
    numeric = row["numeric"]
    return {
        "key": row["key"], "a_over_R": row["a_over_R"], "h_over_a": row["h_over_a"],
        "depth_over_a": row["domain_depth_over_a"], "rho_factor": row["rho_factor"],
        "load": load, "reference_a": a, "reference_delta": delta,
        "radius": numeric["contact_radius_linear"], "indentation": numeric["indentation"],
        "radius_error_pct": 100 * (numeric["contact_radius_linear"] / a - 1),
        "indentation_error_pct": 100 * (numeric["indentation"] / delta - 1),
        "force_error": abs(numeric["reaction"] / load - 1),
        "equilibrium_residual": row["equilibrium_residual_rel"],
        "penetration_fraction": row["penetration_over_delta"],
        "iterations": row["alm_iterations"], "alm_converged": row["alm_converged"],
        "polish_iterations": row["polish_iterations"], "converged": row["contact_converged"],
    }

def evaluate(results):
    rows = [check_row(r, results["params"]) for r in results["runs"].values()]
    truncation = [check_row(r, results["params"]) for r in results["truncation"]]
    rho = [check_row(r, results["params"]) for r in results["rho"]]
    expected = {(a, h) for a in (0.05, 0.10) for h in (0.03, 0.015, 0.0075)}
    if len(rows) != 6 or {(r["a_over_R"], r["h_over_a"]) for r in rows} != expected:
        raise ValueError("Incomplete mesh and load sweep")
    if sorted(r["depth_over_a"] for r in truncation) != [24, 48, 96]:
        raise ValueError("Incomplete depth sweep")
    if sorted(r["rho_factor"] for r in rho) != [0.3, 1.0, 3.0]:
        raise ValueError("Incomplete ALM parameter sweep")
    checks = []
    def gate(name, value, limit):
        checks.append(dict(name=name, value=value, limit=limit, passed=math.isfinite(value) and value <= limit))
    gate("unconverged states", sum(not r["converged"] for r in rows + truncation + rho), 0)
    for name in ("radius_error_pct", "indentation_error_pct"):
        gate(name, max(abs(r[name]) for r in rows), 3)
        by_depth = {r["depth_over_a"]: r[name] for r in truncation}
        gate(name+" depth change (pp)", abs(by_depth[96]-by_depth[48]), 1)
    for ratio in (0.05, 0.10):
        by_h = {r["h_over_a"]: r["indentation_error_pct"] for r in rows if r["a_over_R"]==ratio}
        gate(f"indentation refinement (pp), a/R={ratio}", abs(by_h[0.0075]-by_h[0.03]), 0.5)
    for name in ("radius","indentation"):
        values = [r[name] for r in rho]
        gate(name+" ALM spread (%)", 100*(max(values)-min(values))/(sum(values)/len(values)), 0.1)
    for key,limit in (("force_error",1e-9),("equilibrium_residual",1e-4),("penetration_fraction",1e-5)):
        gate(key,max(r[key] for r in rows+truncation+rho),limit)
    return dict(params=results["params"], mesh=rows, depth=truncation, rho=rho,
                checks=checks, passed=all(c["passed"] for c in checks))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=evaluate(json.loads(args.source.read_text()))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    raise SystemExit(0 if report["passed"] else 1)
