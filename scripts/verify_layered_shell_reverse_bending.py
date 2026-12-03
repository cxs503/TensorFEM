"""Check reverse yielding and residual curvature against a scalar equibiaxial section."""
import json
import math

from scipy.integrate import quad
from scipy.optimize import brentq

if __package__:
    from .verify_layered_shell_springback import section_response
else:
    from verify_layered_shell_springback import section_response


def fiber_response(strains, modulus, strength, hardening):
    """Equal biaxial plane stress has equivalent stress |sigma| and dep = sign(sigma) dalpha/2."""
    plastic = alpha = 0.
    for strain in strains:
        stress = modulus * (strain-plastic)
        excess = abs(stress) - (strength + hardening*alpha)
        if excess > 0.:
            increment = excess / (modulus/2 + hardening)
            plastic += math.copysign(increment/2, stress)
            alpha += increment
            stress = modulus * (strain-plastic)
    return stress, alpha


def study(layer_counts=(4, 9, 16, 32)):
    parameters = dict(young=206e9, poisson=.3, thickness=.02, yield_stress=374.2e6, hardening=1e9)
    half = parameters["thickness"]/2
    modulus = parameters["young"]/(1-parameters["poisson"])
    strength, hardening = parameters["yield_stress"], parameters["hardening"]
    yield_curvature = strength/(modulus*half)
    path = [2.5*yield_curvature, -2.*yield_curvature]

    def moment(curvatures):
        # Symmetry makes the lower and upper half thickness contribute equal moments.
        def integrand(z):
            stress, _ = fiber_response([k*z for k in curvatures], modulus, strength, hardening)
            return 2*z*stress
        return quad(integrand, 0., half, epsabs=1e-6, epsrel=1e-11, limit=150)[0]

    def release(evaluate):
        return brentq(evaluate, path[-1], 0., xtol=1e-13)

    free = release(lambda k: moment(path+[k]))
    reference = dict(peak_moment_N=moment(path[:1]), reverse_moment_N=moment(path),
                     residual_curvature_per_m=free, release_moment_N=moment(path+[free]))
    results = []
    for layers in layer_counts:
        evaluate, virgin = section_response(layers, **parameters, exact_thickness=False, gauss_thickness=True)
        peak_m, loaded = evaluate(path[0], virgin)
        reverse_m, reversed_state = evaluate(path[1], loaded)
        residual = release(lambda k: evaluate(k, reversed_state)[0])
        zero_m, released = evaluate(residual, reversed_state)
        errors = {}
        dz = parameters["thickness"]/layers
        for label, curvatures, history in (("forward", path[:1], loaded),
                                           ("reversal", path, reversed_state),
                                           ("release", path+[residual], released)):
            stress_error = alpha_error = 0.
            for gauss_row in history:
                for layer, state in enumerate(gauss_row):
                    for j, point in enumerate(state.quadrature_points):
                        z = -half + (layer+.5+(2*j-1)/(2*math.sqrt(3)))*dz
                        stress, alpha = fiber_response([k*z for k in curvatures], modulus, strength, hardening)
                        sx, sy, tau = state.quadrature_stress[j].tolist()
                        stress_error = max(stress_error, abs(sx-stress), abs(sy-stress), abs(tau))
                        alpha_error = max(alpha_error, abs(float(point.alpha)-alpha))
            errors[label] = dict(max_stress_error_Pa=stress_error, max_equivalent_plastic_strain_error=alpha_error)
        row = dict(layers=layers, peak_moment_N=peak_m, reverse_moment_N=reverse_m,
                   residual_curvature_per_m=residual, release_moment_N=zero_m, fiber_errors=errors)
        row["relative_errors"] = {key: row[key]/reference[key]-1 for key in
                                  ("peak_moment_N", "reverse_moment_N", "residual_curvature_per_m")}
        results.append(row)
    return dict(parameters_SI=parameters, imposed_curvature_per_m=path, reference=reference, layers=results)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
