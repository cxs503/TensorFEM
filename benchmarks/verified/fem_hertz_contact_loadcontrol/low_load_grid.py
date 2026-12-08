"""Check low-load contact on a fixed domain while redistributing each mesh axis."""
import argparse
import json
from pathlib import Path

from tensorfem.hertz_halfspace_loadcontrol import (
    graded_depth,
    solve_axisymmetric_contact_load_control,
    two_zone_axis,
)


def evaluate(refine_radius, refine_depth, *, radial_cells=200, depth_cells=24):
    radius, young, poisson = 10.0, 1.0e5, 0.3
    # Prescribed load for a/R = 0.02 in the chosen consistent units.
    load = 4 * (young / (1 - poisson**2)) * 0.2**3 / (3 * radius)
    reference_radius = (3 * load * radius * (1 - poisson**2) / (4 * young)) ** (1 / 3)
    reference_depth = reference_radius**2 / radius

    r_axis = two_zone_axis(0.6 if refine_radius else 3.0, 96.0, radial_cells, 26)
    z_axis = graded_depth(96.0, 0.8 if refine_depth else 4.0, depth_cells, 16)
    _, state, diagnostics = solve_axisymmetric_contact_load_control(
        load=load, radius=radius, young=young, poisson=poisson,
        r_axis=r_axis, z_axis=z_axis, load_tol=1e-10, rho_factor=1.0,
        polish_contact=True,
    )
    radius_error = 100 * (state.contact_radius_linear / reference_radius - 1)
    depth_error = 100 * (state.prescribed_indentation / reference_depth - 1)
    converged = bool(state.metadata["contact_converged"])
    equilibrium = state.metadata["equilibrium_residual_rel"]
    load_error = diagnostics["load_residual"]
    penetration = diagnostics["penetration_over_indentation"]
    return {
        "refine_radius": refine_radius, "refine_depth": refine_depth,
        "load": load, "reference_radius": reference_radius, "reference_depth": reference_depth,
        "contact_radius": state.contact_radius_linear, "indentation": state.prescribed_indentation,
        "radius_error_pct": radius_error, "depth_error_pct": depth_error,
        "converged": converged, "active_nodes": int(state.active_nodes.sum()),
        "equilibrium": equilibrium, "load_residual": load_error, "penetration": penetration,
        "r": r_axis.tolist(), "z": z_axis.tolist(),
        "pressure_consistent": state.surface_pressure_consistent.tolist(),
        "pressure_lumped": state.surface_pressure.tolist(),
        "nodal_reaction": state.multiplier.tolist(), "gap": state.surface_gap.tolist(),
        "passed": bool(converged and max(abs(radius_error), abs(depth_error)) <= 3
                       and equilibrium <= 1e-4 and load_error <= 1e-9 and penetration <= 1e-5),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--controls", action="store_true", help="include the three diagnostic grids")
    args = parser.parse_args()
    configurations = [(True, True)]
    if args.controls:
        configurations = [(False, False), (True, False), (False, True), (True, True)]
    rows = [evaluate(r, z) for r, z in configurations]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    # The last grid is the release configuration; controls carry individual verdicts.
    raise SystemExit(0 if rows[-1]["passed"] else 1)
