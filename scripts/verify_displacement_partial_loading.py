"""Compare a guard-limited DH36 loading path to a prescribed accepted prefix."""
import argparse
import json
from pathlib import Path

from tensorfem.plate_patch_plastic_displacement import run_patch_plastic_displacement_path


def plate(ratios, unload_steps=0):
    return run_patch_plastic_displacement_path(
        2., 1., .020, young=206e9, poisson=.3, yield_stress=374.2e6,
        hardening=1e9, nx=8, ny=4, layers=4, patch=(.5, .5), geometric=False,
        control_bisection_limit=3, max_deflection_factor=1.1,
        deflection_ratios=ratios, unload_steps=unload_steps,
        zero_load_residual_tolerance=1e-7 if unload_steps else None)


def history_max_difference(first, second, field):
    return max(float((getattr(a, field) - getattr(b, field)).abs().max())
               for el1, el2 in zip(first.points, second.points)
               for gauss1, gauss2 in zip(el1, el2)
               for a, b in zip(gauss1, gauss2))


def measure():
    attempted = plate((.5, 3.))
    reference = plate((.5, 1.75))
    unloaded = plate((.5, 3.), 16)
    unloaded_reference = plate((.5, 1.75), 16)
    end = attempted.loading[-1]
    centre_dof = 6 * (4 * 5 + 2) + 2
    return dict(
        accepted_pressures_pa=[p.load_factor for p in attempted.loading],
        accepted_deflections_m=[p.centre_deflection for p in attempted.loading],
        peak_alpha=end.max_alpha,
        guard_triggered=bool(attempted.notes),
        accepted_prefix_difference_m=end.centre_deflection-reference.loading[-1].centre_deflection,
        centre_state_minus_record_m=float(attempted.displacement[centre_dof])-end.centre_deflection,
        max_dof_difference=float((attempted.displacement-reference.displacement).abs().max()),
        max_alpha_difference=history_max_difference(attempted.state, reference.state, 'alpha'),
        max_plastic_strain_difference=history_max_difference(attempted.state, reference.state, 'plastic_strain'),
        guard_permanent_m=unloaded.permanent_deflection,
        prefix_permanent_m=unloaded_reference.permanent_deflection,
        guard_stop_pressure_pa=unloaded.unloading[-1].load_factor if unloaded.unloading else None,
        prefix_stop_pressure_pa=unloaded_reference.unloading[-1].load_factor if unloaded_reference.unloading else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    record = measure()
    if args.check_against and record != json.loads(args.check_against.read_bytes()):
        raise ValueError('partial loading differs from the single-thread CPU archive')
    print(json.dumps(record, indent=2, allow_nan=False))
