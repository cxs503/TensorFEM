"""Compare restrained cylindrical bending with an independent strip ODE (SI units)."""
import json
from dataclasses import asdict

import torch

from tensorfem.grillage_plate_membrane import StripMembraneGeometry, strip_membrane_exact
from tensorfem.layered_shell4_plasticity import LayeredShell4State, solve_layered_shell4_increment
from tensorfem.plate_patch_plastic_limit import patch_plate_mesh


def measure(n, geometry, reference, width):
    model, info = patch_plate_mesh(
        geometry.span, width, geometry.thickness, n, 1, young=geometry.young, poisson=0.,
        yield_stress=geometry.yield_stress, hardening=0., layers=3,
        patch=(geometry.span, width), exact_thickness=True)
    node = torch.arange(len(model.nodes))
    ends = (model.nodes[:, 0] == 0) | (model.nodes[:, 0] == geometry.span)
    right = model.nodes[:, 0] == geometry.span
    fixed = torch.cat([6*node+1, 6*node+3, 6*node+5, 6*node[ends], 6*node[ends]+2])
    state = LayeredShell4State.virgin(model)
    u = model.nodes.new_zeros(model.n_dofs)
    for factor in (0.25, 0.5, 0.75, 1.0):
        step = solve_layered_shell4_increment(
            model, info["reference_load"], reference.pressure*factor, fixed, state, u,
            geometric=True, tolerance=1e-9)
        u, state = step.displacement, step.state
    mid = model.nodes[:, 0] == geometry.span/2
    w = float(u[6*node[mid]+2].mean())
    tension = float(step.reaction[6*node[right]].sum()) / width
    return dict(elements_along_span=n, centre_deflection_m=w, membrane_force_N_m=tension,
                relative_deflection_error=w/reference.max_deflection-1,
                relative_membrane_force_error=tension/reference.axial_force-1,
                peak_plastic_strain=float(step.alpha.max()))


def main():
    geometry = StripMembraneGeometry(span=1., thickness=.01, young=210e9, poisson=0.)
    reference = strip_membrane_exact(geometry, pressure=30000.)
    width = 0.1
    print(json.dumps(dict(span_m=geometry.span, thickness_m=geometry.thickness,
                          width_m=width, young_Pa=geometry.young, poisson=geometry.poisson,
                          yield_stress_Pa=geometry.yield_stress, reference=asdict(reference),
                          meshes=[measure(n, geometry, reference, width) for n in (4, 8, 16, 32)]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
