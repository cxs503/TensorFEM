"""Plane-stress J2 under nonproportional normal/shear strain and two reversals."""
import json

import numpy as np
from scipy.optimize import root
import torch

from tensorfem.layered_shell4_plasticity import LayeredShell4Model, plane_stress_j2_update
from tensorfem.plasticity import J2State


def planar_return(strain, plastic, alpha, elastic, young, strength, hardening):
    """Solve equilibrium and associated flow directly in the three plane-stress components."""
    metric = np.array([[1., -.5, 0.], [-.5, 1., 0.], [0., 0., 3.]])
    trial = elastic @ (strain - plastic)
    if np.sqrt(trial @ metric @ trial) <= strength + hardening*alpha:
        return trial, plastic, alpha

    def residual(unknown):
        stress = strength * unknown[:3]
        increment = strength/young * unknown[3]
        equivalent = np.sqrt(stress @ metric @ stress)
        direction = metric @ stress / equivalent
        equilibrium = stress - elastic @ (strain - plastic - increment*direction)
        yield_error = equivalent - strength - hardening*(alpha+increment)
        return np.r_[equilibrium, yield_error] / strength

    solution = root(residual, np.r_[trial/strength, 0.], tol=1.e-12)
    error = np.linalg.norm(residual(solution.x), ord=np.inf)
    if not (error <= 1.e-10 and solution.x[3] >= 0):
        raise ValueError(f"independent plane-stress reference failed: {solution.message}")
    stress = strength * solution.x[:3]
    increment = strength/young * solution.x[3]
    return stress, plastic + increment*(metric @ stress)/np.sqrt(stress @ metric @ stress), alpha+increment


def study():
    young, poisson, strength, hardening = 206.e9, .3, 374.2e6, 1.e9
    elastic = young/(1-poisson**2) * np.array(
        [[1., poisson, 0.], [poisson, 1., 0.], [0., 0., (1-poisson)/2]])
    nodes = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                         dtype=torch.float64)
    model = LayeredShell4Model(nodes, torch.tensor([[0, 1, 2, 3]]), young, poisson,
                               .02, strength, hardening, layers=9)
    state = J2State(nodes.new_zeros(3, 3), nodes.new_zeros(()))
    plastic, alpha = np.zeros(3), 0.
    path = [[.0002, .0001, 0.], [.0035, -.001, 0.], [.0035, -.001, .004],
            [-.0035, .001, .004], [-.0035, .001, -.004], [0., 0., 0.]]
    steps = []
    for target in path:
        strain = np.asarray(target, dtype=float)
        def reference(value):
            return planar_return(value, plastic, alpha, elastic, young, strength, hardening)
        stress, updated, next_alpha = reference(strain)
        calculated, tangent, state = plane_stress_j2_update(torch.from_numpy(strain), model, state)
        observed = calculated.detach().numpy()
        errors = {}
        for delta in (1.e-7, 1.e-8):
            # Hold the previously committed state fixed for all six perturbations.
            fd = np.column_stack([(reference(strain+delta*v)[0]-reference(strain-delta*v)[0])/(2*delta)
                                  for v in np.eye(3)])
            errors[str(delta)] = float(np.linalg.norm(tangent.detach().numpy()-fd)/np.linalg.norm(fd))
        actual_plastic = state.plastic_strain
        eng_plastic = np.array([float(actual_plastic[0, 0]), float(actual_plastic[1, 1]),
                                2*float(actual_plastic[0, 1])])
        steps.append(dict(engineering_strain=target, calculated_stress_Pa=observed.tolist(),
                          reference_stress_Pa=stress.tolist(), calculated_alpha=float(state.alpha),
                          reference_alpha=next_alpha,
                          max_stress_difference_Pa=float(np.max(np.abs(observed-stress))),
                          max_engineering_plastic_strain_difference=float(np.max(np.abs(eng_plastic-updated))),
                          tangent_relative_frobenius_error=errors))
        plastic, alpha = updated, next_alpha
    return dict(young_Pa=young, poisson=poisson, yield_stress_Pa=strength, hardening_Pa=hardening,
                strain_components=["xx", "yy", "engineering_xy"], steps=steps)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
