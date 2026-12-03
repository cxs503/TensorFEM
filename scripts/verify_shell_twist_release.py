"""Compare engineering twist and free release to a piecewise-linear J2 shear section."""
import json
import math

from scipy.optimize import brentq

if __package__:
    from .verify_layered_shell_springback import section_response
else:
    from verify_layered_shell_springback import section_response


def study(layer_counts=(4, 8, 16, 32)):
    young, poisson, thickness = 206e9, .3, .02
    strength, hardening = 374.2e6, 1e9
    shear = young / (2 * (1 + poisson))
    shear_yield = strength / math.sqrt(3)
    half = thickness / 2
    first_yield = shear_yield / (half * shear)
    peak = 2.3 * first_yield
    core = half / 2.3
    # dgamma_p = sqrt(3) dalpha and dtau = H dalpha / sqrt(3).
    plastic_slope = 1 / (1 / shear + 3 / hardening)
    elastic_stiffness = shear * thickness**3 / 12
    # Integrate z*tau(z) over the elastic core and two yielded faces.
    peak_moment = 2 * (shear * peak * core**3 / 3
                       + shear_yield * (half**2 - core**2) / 2
                       + plastic_slope * peak * ((half**3 - core**3) / 3
                                                - core * (half**2 - core**2) / 2))
    residual = peak - peak_moment / elastic_stiffness
    surface = shear_yield + plastic_slope * peak * (half - core)
    assert shear * half * (peak - residual) < 2 * surface

    results = []
    for layers in layer_counts:
        evaluate, virgin = section_response(layers, young, poisson, thickness, strength, hardening,
                                             False, True, pure_twist=True)
        probe = .5 * first_yield
        probe_moment, _ = evaluate(probe, virgin)
        moment, loaded = evaluate(peak, virgin)
        free = brentq(lambda k: evaluate(k, loaded)[0], 0., peak, xtol=1e-13)
        released_moment, released = evaluate(free, loaded)
        alpha_change = max(abs(float(a.alpha - b.alpha))
                           for row, other in zip(loaded, released)
                           for left, right in zip(row, other)
                           for a, b in zip(left.quadrature_points, right.quadrature_points))
        results.append(dict(layers=layers, elastic_stiffness_N_m=probe_moment/probe,
                            peak_moment_N=moment, residual_twist_per_m=free,
                            peak_moment_relative_error=moment/peak_moment-1,
                            residual_twist_relative_error=free/residual-1,
                            release_moment_N=released_moment, maximum_alpha_change_on_release=alpha_change))
    return dict(young_Pa=young, poisson=poisson, thickness_m=thickness, yield_stress_Pa=strength,
                hardening_Pa=hardening, first_surface_yield_twist_per_m=first_yield,
                peak_engineering_twist_per_m=peak, elastic_core_half_thickness_m=core,
                reference=dict(elastic_stiffness_N_m=elastic_stiffness, peak_moment_N=peak_moment,
                               residual_twist_per_m=residual), layers=results)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
