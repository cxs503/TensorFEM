"""Audit the interpolated top-surface pressure on the full analytic contact patch."""
import argparse
import json
import math
from bisect import bisect_right
from pathlib import Path

def patch_error(profile, radius, peak, count):
    radii, pressures = profile["radius"], profile["pressure"]
    residual = norm = 0.0
    for i in range(count):
        t = (i + 0.5) / count
        r = t * radius
        j = bisect_right(radii, r) - 1
        weight = (r - radii[j]) / (radii[j + 1] - radii[j])
        computed = (1 - weight) * pressures[j] + weight * pressures[j + 1]
        exact = peak * math.sqrt(1 - t*t)
        residual += t * (computed - exact)**2
        norm += t * exact**2
    return math.sqrt(residual / norm)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("gates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    modulus = 210e9 / (2 * (1 - 0.3**2))
    radius = (3 * 10000 * 0.025 / (4 * modulus))**(1/3)
    peak = 15000 / (math.pi * radius**2)
    levels = []
    for n in (24, 36, 48):
        row = json.loads((args.cache / f"nr{n}_nz{n}_g2.6_pf28.json").read_text())
        row.pop("seconds")
        nodes = (n + 1)**2
        row.update(nodes=nodes, dofs=2*nodes, surface_nodes=len(row["pressure_profile"]["radius"]))
        row["patch_l2"] = [patch_error(row["pressure_profile"], radius, peak, k) for k in (4096, 8192)]
        levels.append(row)
    gates = json.loads(args.gates.read_text())["gates"]
    passed = all(g["passed"] for g in gates) and levels[-1]["patch_l2"][-1] <= 0.05
    args.output.write_text(json.dumps(dict(reference_radius=radius, reference_peak=peak,
        levels=levels, gates=gates, passed=passed), indent=2, allow_nan=False)+"\n")
    return 0 if passed else 1

if __name__ == "__main__":
    raise SystemExit(main())
