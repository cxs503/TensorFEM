"""Exercise the plate unloading bracket with an exactly solvable elastoplastic spring."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tensorfem import plate_patch_plastic_displacement as driver


def measure(*, max_increment=None):
    stiffness, yield_pressure = 100., 10.
    peak = 1.1
    exact_set = peak-yield_pressure/stiffness
    stress = torch.zeros((1, 4, 2, 3), dtype=torch.float64)
    model = SimpleNamespace(thickness=1., yield_stress=yield_pressure, layers=2, gauss_thickness=False)
    probes, failed = [], []

    def history(offset):
        return SimpleNamespace(offset=offset, points=(((SimpleNamespace(alpha=abs(offset)),),),))

    def spring(model, reference, fixed, state, displacement, centre, target, guess, **kwargs):
        if max_increment is not None and abs(target-float(displacement[0])) > max_increment:
            failed.append(target)
            raise RuntimeError("increment outside control test radius")
        elastic = stiffness*(target-state.offset)
        force = min(yield_pressure, max(-yield_pressure, elastic))
        probes.append(force)
        trial = history(target-force/stiffness)
        return displacement.new_tensor([target]), force, stress, trial, 1

    point = driver.DisplacementPathPoint(peak, yield_pressure, exact_set, yield_pressure, 0., 1)
    path = driver.DisplacementPath(model=model, info={}, loading=[point], state=history(exact_set))
    with patch.object(driver, '_solve_displacement_increment', spring):
        driver._unload_to_zero_pressure(model, None, None, 0, path, stress.new_tensor([peak]),
                                        yield_pressure, unload_steps=20, tolerance=1e-10,
                                        max_iterations=3, geometric=False)
    result = path.permanent_deflection
    return dict(exact_set_m=exact_set, estimated_set_m=result, error_m=None if result is None else result-exact_set,
                last_committed_offset_m=path.state.offset, failure=path.unload_failure,
                max_increment_m=max_increment, failed_probes=len(failed), reverse_yield_probes=probes.count(-yield_pressure),
                accepted_deflections_m=[p.centre_deflection for p in path.unloading],
                accepted_pressure_pa=[p.load_factor for p in path.unloading])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against',type=Path)
    args = parser.parse_args()
    data = [measure(), measure(max_increment=.18)]
    if args.check_against and data != json.loads(args.check_against.read_bytes()):
        raise ValueError('spring unloading differs from archive')
    print(json.dumps(data, indent=2, allow_nan=False))
