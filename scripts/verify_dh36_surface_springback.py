"""Compare early DH36 section springback with the continuous bilinear stress integral."""
import argparse
import json
from pathlib import Path

from verify_layered_shell_springback import measure, reference


def study():
    material = dict(young=206e9, poisson=.3, thickness=.020,
                    yield_stress=374.2e6, hardening=1e9)
    half = material["thickness"]/2
    modulus = material["young"]/(1-material["poisson"])
    onset = material["yield_stress"]/(half*modulus)
    rows = []
    for ratio in (1.02, 1.07, 1.7):
        peak = ratio*onset
        moment, residual = reference(**material, peak=peak)
        for layers in (5, 9, 17):
            # The outermost point of a two-point Gauss layer is below the free face.
            radius = half - half/layers*(1 - 1/3**.5)
            measured = measure(layers, **material, peak=peak,
                               exact_thickness=False, gauss_thickness=True)
            numerical = measured["residual_curvature_per_m"]
            if abs(measured["unloaded_moment_N"]) > 1.e-6 or measured["max_alpha_change_on_unload"] > 1.e-12:
                raise ArithmeticError("free release failed section equilibrium or changed plastic strain")
            if peak*radius*modulus <= material["yield_stress"] and abs(numerical) > 1.e-10:
                raise ArithmeticError("elastic Gauss points produced a nonzero residual curvature")
            rows.append(dict(layers=layers, applied_to_surface_yield=ratio,
                             first_gauss_to_surface_yield=half/radius,
                             yielded_depth_each_face_m=half*(1-1/ratio),
                             peak_moment_N=measured["peak_moment_N"], reference_moment_N=moment,
                             residual_per_m=numerical, reference_residual_per_m=residual,
                             signed_residual_error_per_m=numerical-residual,
                             unloaded_moment_N=measured["unloaded_moment_N"]))
    return dict(material_SI=material, surface_yield_curvature_per_m=onset, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = study()
    if args.check_against:
        from math import isclose
        archive = json.loads(args.check_against.read_text())
        if (archive["material_SI"] != result["material_SI"] or
                not isclose(archive["surface_yield_curvature_per_m"], result["surface_yield_curvature_per_m"], rel_tol=1.e-12)):
            raise ValueError("material or yield curvature differs")
        for expected, current in zip(archive["rows"], result["rows"], strict=True):
            if current.keys() != expected.keys() or any(
                not isclose(value, expected[key], rel_tol=1.e-10, abs_tol=1.e-12)
                for key, value in current.items()
            ):
                raise ValueError(f"section result differs at {current['layers']} layers")
    print(json.dumps(result, indent=2, allow_nan=False))
