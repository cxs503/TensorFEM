"""Count local J2 trials and compare an elastic unload to an independent plane-stress path."""
import json
from unittest.mock import patch

import numpy as np
import torch

import tensorfem.layered_shell4_plasticity as shell
from tensorfem.plasticity import J2State

if __package__:
    from .verify_shell_cross_loading import planar_return
else:
    from verify_shell_cross_loading import planar_return


def study():
    young, poisson, strength, hardening = 206e9, .3, 374.2e6, 1e9
    nodes = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], dtype=torch.float64)
    model = shell.LayeredShell4Model(nodes, torch.tensor([[0, 1, 2, 3]]), young, poisson,
                                     .02, strength, hardening)
    elastic = young/(1-poisson**2) * np.array([[1., poisson, 0.], [poisson, 1., 0.],
                                               [0., 0., (1-poisson)/2]])
    state = J2State(nodes.new_zeros(3, 3), nodes.new_zeros(()))
    plastic, alpha = np.zeros(3), 0.
    results = []
    for target in ([.003, .001, .002], [.0028, .00095, .0019], [.0025, .0009, .0018],
                   [.0022, .00085, .0017], [-.002, .0001, -.002]):
        strain = np.array(target)
        reference, plastic, alpha = planar_return(strain, plastic, alpha, elastic, young, strength, hardening)
        with patch.object(shell, "update_j2", wraps=shell.update_j2) as trials:
            stress, _, state = shell.plane_stress_j2_update(torch.from_numpy(strain), model, state)
        results.append(dict(engineering_strain=target, stress_Pa=stress.tolist(), reference_stress_Pa=reference.tolist(),
                            local_trials=trials.call_count, alpha=float(state.alpha), reference_alpha=alpha,
                            max_stress_difference_Pa=float(np.max(abs(stress.numpy()-reference)))))
    return dict(young_Pa=young, poisson=poisson, yield_stress_Pa=strength, hardening_Pa=hardening, steps=results)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
