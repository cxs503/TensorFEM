"""Recompute two Hertz meshes and integrate the recovered piecewise linear pressure."""
import json
import math
import sys
from pathlib import Path

from low_load_grid import evaluate
from tensorfem.hertz_halfspace_loadcontrol import row_sum_surface_pressure


def check(radial_cells, depth_cells):
    state = evaluate(True, True, radial_cells=radial_cells, depth_cells=depth_cells)
    r = state["r"]
    force = state["nodal_reaction"]
    p = row_sum_surface_pressure(r, force)
    reference = 3 * state["load"] / (2 * math.pi * state["reference_radius"]**2)
    resultant = sum(math.pi * (b-a) * ((2*a+b)*u + (a+2*b)*v) / 3
                    for a, b, u, v in zip(r, r[1:], p, p[1:]))
    peak_error = 100 * (max(p)/reference - 1)
    force_error = 100 * (resultant/state["load"] - 1)
    return dict(radial_cells=radial_cells, depth_cells=depth_cells, r=r, nodal_reaction=force,
                pressure=p.tolist(), reference_peak=reference, load=state["load"],
                peak_error_pct=peak_error, force_error_pct=force_error,
                passed=bool(state["passed"] and abs(peak_error)<=5 and abs(force_error)<=0.1))


if __name__ == "__main__":
    rows = [check(200, 24), check(300, 36)]
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if all(row["passed"] for row in rows) else 1)
