"""Equibiaxial bending and free springback of a rectangular J2 section in SI units."""
import json

import torch
from scipy.optimize import brentq

from tensorfem.layered_shell4_plasticity import (
    LayeredShell4Model, LayeredShell4State, element_response,
)


def reference(young, poisson, thickness, yield_stress, hardening, peak):
    # Under equal biaxial stress, equivalent stress is |sigma| and each
    # tensile principal plastic strain is one half of the equivalent strain.
    modulus = young / (1 - poisson)
    tangent = 1 / (1 / modulus + 1 / (2 * hardening))
    half = thickness / 2
    core = yield_stress / (modulus * peak)
    assert 0 < core < half
    moment = 2 * (modulus * peak * core**3 / 3
                  + yield_stress * (half**2 - core**2) / 2
                  + tangent * peak * ((half**3 - core**3) / 3
                                      - core * (half**2 - core**2) / 2))
    residual = peak - moment / (modulus * thickness**3 / 12)
    peak_surface_stress = yield_stress + tangent * peak * (half - core)
    assert modulus * (peak - residual) * half < 2 * peak_surface_stress
    return moment, residual


def section_response(layers, young, poisson, thickness, yield_stress, hardening, exact_thickness, gauss_thickness, *, pure_twist=False):
    xy = torch.tensor([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]], dtype=torch.float64)
    nodes = torch.cat((xy, xy.new_zeros(4, 1)), dim=1)
    model = LayeredShell4Model(nodes, torch.tensor([[0, 1, 2, 3]]), young, poisson,
                               thickness, yield_stress, hardening, layers, exact_thickness=exact_thickness,
                               gauss_thickness=gauss_thickness)
    mode = xy.new_zeros(4, 6)
    if pure_twist:
        # w = -xy/2 cancels transverse shear; d(ry)/dy - d(rx)/dx = 1.
        mode[:, 2] = -xy[:, 0] * xy[:, 1] / 2
        mode[:, 3], mode[:, 4] = -xy[:, 0] / 2, xy[:, 1] / 2
    else:
        mode[:, 3], mode[:, 4] = -xy[:, 1], xy[:, 0]
    direction = mode.flatten()

    def evaluate(curvature, history):
        force, _, _, updated = element_response(
            model, 0, curvature * direction, history, compute_tangent=False)
        # On a unit patch this is one twisting moment, or two equal bending moments.
        return float(force @ direction) / (1 if pure_twist else 2), updated

    return evaluate, LayeredShell4State.virgin(model).points[0]


def measure(layers, young, poisson, thickness, yield_stress, hardening, peak, exact_thickness, gauss_thickness=False):
    evaluate, virgin = section_response(layers, young, poisson, thickness, yield_stress, hardening,
                                        exact_thickness, gauss_thickness)
    peak_moment, history = evaluate(peak, virgin)
    replay_moment, _ = evaluate(peak, history)
    residual = brentq(lambda curvature: evaluate(curvature, history)[0], 0, peak)
    zero_moment, unloaded = evaluate(residual, history)
    alpha_changes = []
    for row, other in zip(history, unloaded):
        for a, b in zip(row, other):
            for before, after in zip(getattr(a, "quadrature_points", (a,)),
                                     getattr(b, "quadrature_points", (b,))):
                alpha_changes.append(abs(float(before.alpha - after.alpha)))
    max_alpha_change = max(alpha_changes)
    return dict(layers=layers, exact_thickness=exact_thickness, gauss_thickness=gauss_thickness, peak_replay_delta_N=replay_moment-peak_moment,
                peak_moment_N=peak_moment, residual_curvature_per_m=residual,
                unloaded_moment_N=zero_moment, max_alpha_change_on_unload=max_alpha_change)


def study():
    parameters = dict(young=210e9, poisson=.3, thickness=.02, yield_stress=355e6, hardening=2e9)
    peak = 2 * parameters["yield_stress"] * (1 - parameters["poisson"]) / (
        parameters["young"] * parameters["thickness"] / 2)
    moment, residual = reference(**parameters, peak=peak)
    rows = []
    for exact, gauss in ((False, False), (True, False), (False, True)):
        for layers in (4, 8, 9, 16, 32):
            row = measure(layers, **parameters, peak=peak, exact_thickness=exact, gauss_thickness=gauss)
            row["relative_moment_error"] = row["peak_moment_N"] / moment - 1
            row["relative_residual_error"] = row["residual_curvature_per_m"] / residual - 1
            rows.append(row)
    return dict(parameters_SI=parameters, peak_curvature_per_m=peak, reference_moment_N=moment,
                reference_residual_curvature_per_m=residual, layer_study=rows)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
