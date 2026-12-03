"""Compare Shell4 displacement-bracket unloading with independent pressure-controlled release."""
import argparse
import json
from pathlib import Path

from tensorfem.layered_shell4_plasticity import solve_layered_shell4_increment
from tensorfem.plate_patch_plastic_displacement import run_patch_plastic_displacement_path
from tensorfem.plate_patch_plastic_limit import low_temperature_flow_stress


def measure(ratio, *, zero_load_residual_tolerance=None):
    options = dict(
        young=206e9, poisson=.3, yield_stress=low_temperature_flow_stress("DH36", -20.).yield_stress,
        hardening=1e9, nx=8, ny=4, layers=4, patch=(.5, .5), geometric=True,
        deflection_ratios=tuple(r for r in (.5, 1., 2., 3., 4., 6.) if r <= ratio),
    )
    correction = {} if zero_load_residual_tolerance is None else {"zero_load_residual_tolerance": zero_load_residual_tolerance}
    control = run_patch_plastic_displacement_path(2., 1., .020, **options, unload_steps=16, **correction)
    peak = run_patch_plastic_displacement_path(2., 1., .020, **options, unload_steps=0)
    if peak.loading != control.loading:
        raise ArithmeticError("loading paths differ")
    pressure = peak.loading[-1].load_factor
    centre = 6*((options["nx"]//2)*(options["ny"]+1) + options["ny"]//2) + 2
    releases = []
    for steps in (4, 8):
        u, state = peak.displacement, peak.state
        for i in range(1, steps+1):
            result = solve_layered_shell4_increment(
                peak.model, peak.info["reference_load"], pressure*(steps-i)/steps,
                peak.info["fixed_dofs"], state, u, tolerance=1e-7, geometric=True,
            )
            state, u = result.state, result.displacement
        force_set = float(u[centre])
        difference = None if control.permanent_deflection is None else control.permanent_deflection-force_set
        releases.append(dict(steps=steps, pressure_pa=result.load_factor, centre_m=force_set,
                             control_minus_force_m=difference))
    last = control.loading[-1]
    path = control.unloading
    extra = {} if zero_load_residual_tolerance is None else dict(
        zero_load_residual_tolerance=zero_load_residual_tolerance, residual_norm=control.zero_load_residual_norm)
    return dict(**extra, ratio=ratio, peak_pressure_pa=pressure, peak_deflection_m=last.centre_deflection,
                max_alpha_at_peak=last.max_alpha, unload_control_m=[v.centre_deflection for v in path],
                unload_pressure_pa=[v.load_factor for v in path], unload_failure=control.unload_failure,
                stop_pressure_pa=path[-1].load_factor if path else None, pressure_tolerance_pa=.002*abs(pressure),
                control_permanent_m=control.permanent_deflection, force_control=releases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-against', type=Path)
    parser.add_argument('--zero-load-residual-tolerance', type=float)
    args = parser.parse_args()
    data = [measure(r, zero_load_residual_tolerance=args.zero_load_residual_tolerance) for r in (.5, 3., 6.)]
    if args.check_against and data != json.loads(args.check_against.read_bytes()):
        raise ValueError("plate unloading differs from the archived single-thread CPU run")
    print(json.dumps(data, indent=2, allow_nan=False))
