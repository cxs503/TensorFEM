"""Check DH36 displacement control against pressure control and the layerwise J2 bound."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorfem.layered_shell4_plasticity import LayeredShell4State, solve_layered_shell4_increment
from tensorfem.plate_patch_plastic_displacement import run_patch_plastic_displacement_path


def load_plate(hardening, refine=False, *, integration="corrected_midpoint", unload_steps=0):
    if integration not in ("corrected_midpoint", "midpoint", "gauss"):
        raise ValueError("unknown layer integration rule")
    return run_patch_plastic_displacement_path(
        2., 1., .020, young=206e9, poisson=.3, yield_stress=374.2e6,
        hardening=hardening, nx=8, ny=4, layers=4, patch=(.5, .5),
        geometric=False, deflection_ratios=(.5, 1., 2., 3., 4., 5., 6.) if refine else (.5, 1., 2., 3., 4., 6.),
        control_bisection_limit=3, unload_steps=unload_steps,
        exact_thickness=integration != "midpoint", gauss_thickness=integration == "gauss",
        zero_load_residual_tolerance=1e-7 if unload_steps else None)


def compare_controls(hardening, refine=False, integration="corrected_midpoint"):
    path = load_plate(hardening, refine, integration=integration)
    model = path.model
    state = LayeredShell4State.virgin(model)
    u = torch.zeros_like(path.displacement)
    thickness = model.thickness
    dz = thickness/model.layers
    heights = np.linspace((-thickness+dz)/2, (thickness-dz)/2, model.layers)
    weight = dz
    if integration == "gauss":
        offsets = np.array([-1., 1.])*dz/(2*np.sqrt(3))
        heights = (heights[:, None] + offsets).ravel()
        weight = dz/2
    initial_capacity = model.yield_stress * thickness**2 / 4
    rows = []
    for point in path.loading:
        step = solve_layered_shell4_increment(
            model, path.info['reference_load'], point.load_factor, path.info['fixed_dofs'],
            state, u, tolerance=1e-10, max_iterations=35)
        state, u = step.state, step.displacement
        if integration == "gauss":
            stress = np.array([[np.concatenate([p.quadrature_stress.numpy() for p in row])
                                for row in element] for element in state.points])
            alpha = np.array([[[float(f.alpha) for p in row for f in p.quadrature_points]
                               for row in element] for element in state.points])
        else:
            stress, alpha = step.stress.numpy(), step.alpha.numpy()
        moments = np.einsum('egli,l->egi', stress, heights*weight)
        mx, my, mxy = moments.transpose(2, 0, 1)
        equivalent = np.sqrt(mx**2-mx*my+my**2+3*mxy**2)
        radii = model.yield_stress + hardening*alpha
        bound = np.einsum('egl,l->eg', radii, abs(heights)*weight)
        critical = np.unravel_index((equivalent/bound).argmax(), bound.shape)
        local = getattr(point, 'critical_moment_ratio', None)
        control_utilization = local / point.critical_capacity_ratio if local is not None else None
        rows.append(dict(control_max_utilization=control_utilization, pressure_pa=point.load_factor, control_centre_m=point.centre_deflection,
                         force_minus_control_m=float(u[6*(4*5+2)+2])-point.centre_deflection,
                         moment_to_initial=point.max_moment_ratio,
                         moment_ratio_difference=float(equivalent.max()/initial_capacity)-point.max_moment_ratio,
                         critical_moment_nm_per_m=float(equivalent[critical]),
                         critical_bound_nm_per_m=float(bound[critical]),
                         max_utilization=float(equivalent[critical]/bound[critical])))
    return dict(refined_last_increment=refine, hardening_pa=hardening, nominal_plastic_moment_nm_per_m=initial_capacity,
                requested_last_ratio=6., achieved_last_ratio=.5*rows[-1]['control_centre_m']/rows[0]['control_centre_m'],
                stop_notes=path.notes, points=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    data = [compare_controls(h) for h in (1e9, 10e9)] + [compare_controls(1e9, refine=True)]
    if args.check_against and data != json.loads(args.check_against.read_bytes()):
        raise ValueError('section hardening differs from the archived single-thread CPU run')
    print(json.dumps(data, indent=2, allow_nan=False))
