"""Compare the small-deflection plate's surface stresses at matched integration points."""
import argparse
import json
import math

from gap_pp3_3grid_study import A, B, T, PATCH, E_MOD, NU, GRADE, TEMPERATURE_C, HARDENING, LAYERS, GRIDS
from tensorfem.plate_patch_plastic_limit import elastic_patch_plate, low_temperature_flow_stress, run_patch_plastic_path


def measure(nx, ny, pressure=1000., terms=61):
    # The centred patch and boundary conditions are mirror-symmetric. The
    # two-point Gauss positions in a quarter plate include every distinct stress magnitude.
    offsets = ((1 - 1/math.sqrt(3))/2, (1 + 1/math.sqrt(3))/2)
    points = [((i+u)*A/nx, (j+v)*B/ny) for i in range(nx//2) for j in range(ny//2)
              for u in offsets for v in offsets]
    ref = elastic_patch_plate(A, B, T, E_MOD, NU, PATCH, pressure,
                              points=[(A/2, B/2), (0., 0.), *points], terms=terms)
    strength = low_temperature_flow_stress(GRADE, TEMPERATURE_C).yield_stress
    path = run_patch_plastic_path(A, B, T, young=E_MOD, poisson=NU, yield_stress=strength,
                                  hardening=HARDENING, patch=PATCH, nx=nx, ny=ny, layers=LAYERS,
                                  load_factors=[pressure], geometric=False, inplane_restrained=False)
    step, = path.loading
    if step.max_alpha != 0.:
        raise ValueError("elastic sampling comparison yielded at the probe pressure")
    gauss_peak = max(ref["sigma_eq"][2:])
    return dict(nx=nx, ny=ny, pressure_Pa=pressure, terms=terms,
                navier_centre_deflection_m=ref["deflection"][0], fe_centre_deflection_m=step.centre_deflection,
                navier_centre_mises_Pa=ref["sigma_eq"][0], navier_corner_mises_Pa=ref["sigma_eq"][1],
                navier_peak_sampled_mises_Pa=gauss_peak, fe_peak_sampled_mises_Pa=step.max_surface_mises,
                sampling_bias_fraction=gauss_peak/ref["sigma_eq"][0]-1,
                matched_peak_error_fraction=step.max_surface_mises/gauss_peak-1,
                deflection_error_fraction=step.centre_deflection/ref["deflection"][0]-1,
                elastic_yield_estimate_Pa=pressure * strength / step.max_surface_mises)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terms", type=int, default=61)
    args = parser.parse_args()
    if args.terms < 1:
        parser.error("use a positive Fourier truncation")
    print(json.dumps(dict(plate_m=[A, B, T], patch_m=PATCH, young_Pa=E_MOD, poisson=NU,
                          grade=GRADE, temperature_C=TEMPERATURE_C, layers=LAYERS, geometric=False,
                          inplane_restrained=False, rows=[measure(nx, ny, terms=args.terms) for nx, ny in GRIDS]),
                     indent=2, allow_nan=False))
