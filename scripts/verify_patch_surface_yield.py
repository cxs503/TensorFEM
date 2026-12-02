"""Locate first surface yield on the membrane-restrained elastic equilibrium path."""
import argparse
import json

from scipy.optimize import brentq

from gap_pp3_3grid_study import A, B, T, E_MOD, NU, PATCH, GRADE, TEMPERATURE_C, parse_grids
from tensorfem.layered_shell4_plasticity import LayeredShell4State, solve_layered_shell4_increment
from tensorfem.plate_patch_plastic_limit import (
    low_temperature_flow_stress, patch_plate_mesh, surface_extrapolated_mises,
)


def surface_yield(nx, ny):
    strength = low_temperature_flow_stress(GRADE, TEMPERATURE_C).yield_stress
    model, info = patch_plate_mesh(A, B, T, nx, ny, young=E_MOD, poisson=NU, patch=PATCH,
                                   yield_stress=100 * strength, hardening=0., layers=2,
                                   exact_thickness=True, inplane_restrained=True)
    virgin = LayeredShell4State.virgin(model)
    u = model.nodes.new_zeros(model.n_dofs)
    evaluated = {}

    def residual(pressure):
        nonlocal u
        if pressure not in evaluated:
            step = solve_layered_shell4_increment(model, info["reference_load"], pressure,
                info["fixed_dofs"], virgin, u, geometric=True, tolerance=1e-9)
            if float(step.alpha.max()) != 0:
                raise RuntimeError("surface reference path left the elastic branch")
            u = step.displacement
            evaluated[pressure] = surface_extrapolated_mises(step.stress, T)
        return evaluated[pressure] - strength

    # Same load range brackets the surface event on the patch-aligned DH36 family.
    root = brentq(residual, .60e6, 1.2e6, xtol=0.5)
    lower, upper = root - 1., root + 1.
    if not residual(lower) <= 0 <= residual(upper):
        raise RuntimeError("surface yield is not bracketed by the reported pressures")
    return dict(nx=nx, ny=ny, first_surface_yield_Pa=root, bracket_Pa=[lower, upper],
                strength_Pa=strength, pressure_and_surface_stress_Pa=sorted(evaluated.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", default="8x4,16x8,24x12")
    args = parser.parse_args()
    print(json.dumps(dict(a_m=A, b_m=B, thickness_m=T, patch_m=PATCH, material=GRADE,
                          temperature_C=TEMPERATURE_C, E_Pa=E_MOD, poisson=NU,
                          inplane_restrained=True, membrane_kinematics="von_karman",
                          meshes=[surface_yield(nx, ny) for nx, ny in parse_grids(args.grids)]),
                     indent=2, allow_nan=False))
