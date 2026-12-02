"""Locate first surface yield on the membrane-restrained elastic equilibrium path."""
import argparse
import json

from scipy.optimize import brentq

from gap_pp3_3grid_study import A, B, T, E_MOD, NU, PATCH, GRADE, TEMPERATURE_C, parse_grids
from tensorfem.layered_shell4_plasticity import LayeredShell4State, assemble_layered_shell4, solve_layered_shell4_increment
from tensorfem.plate_patch_plastic_limit import (
    low_temperature_flow_stress, patch_plate_mesh, surface_extrapolated_mises,
)


def elastic_model(nx, ny):
    strength = low_temperature_flow_stress(GRADE, TEMPERATURE_C).yield_stress
    model, info = patch_plate_mesh(A, B, T, nx, ny, young=E_MOD, poisson=NU, patch=PATCH,
                                   yield_stress=100 * strength, hardening=0., layers=2,
                                   exact_thickness=True, inplane_restrained=True)
    return model, info, strength


def tangent_storage(nx, ny):
    model, _, _ = elastic_model(nx, ny)
    u = model.nodes.new_zeros(model.n_dofs)
    tangent = assemble_layered_shell4(model, u, LayeredShell4State.virgin(model),
                                      geometric=True, sparse_tangent=True)[1]
    return dict(nx=nx, ny=ny, degrees_of_freedom=model.n_dofs, stored_entries=tangent._nnz(),
                coo_value_index_bytes=tangent.values().nbytes + tangent.indices().nbytes,
                dense_value_bytes=model.n_dofs**2 * model.nodes.element_size())


def surface_yield(nx, ny, sparse_tangent=False):
    model, info, strength = elastic_model(nx, ny)
    virgin = LayeredShell4State.virgin(model)
    u = model.nodes.new_zeros(model.n_dofs)
    evaluated = {}

    def residual(pressure):
        nonlocal u
        if pressure not in evaluated:
            step = solve_layered_shell4_increment(model, info["reference_load"], pressure,
                info["fixed_dofs"], virgin, u, geometric=True, tolerance=1e-9, sparse_tangent=sparse_tangent)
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
    parser.add_argument("--sparse-tangent", action="store_true", help="assemble COO and factor the free tangent with SuperLU")
    parser.add_argument("--storage-only", action="store_true", help="measure full COO matrix storage at zero load")
    args = parser.parse_args()
    if args.storage_only:
        print(json.dumps([tangent_storage(nx, ny) for nx, ny in parse_grids(args.grids)], indent=2))
        raise SystemExit(0)
    print(json.dumps(dict(a_m=A, b_m=B, thickness_m=T, patch_m=PATCH, material=GRADE,
                          temperature_C=TEMPERATURE_C, E_Pa=E_MOD, poisson=NU,
                          inplane_restrained=True, membrane_kinematics="von_karman",
                          sparse_tangent=args.sparse_tangent,
                          meshes=[surface_yield(nx, ny, args.sparse_tangent) for nx, ny in parse_grids(args.grids)]),
                     indent=2, allow_nan=False))
