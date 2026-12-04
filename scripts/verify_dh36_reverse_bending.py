"""Check reversed equibiaxial bending against independent continuous-thickness integration."""
import argparse
import json
from pathlib import Path

from scipy.integrate import quad
from scipy.optimize import brentq

from verify_layered_shell_reverse_bending import fiber_response
from verify_layered_shell_springback import section_response


MATERIAL = dict(young=206e9, poisson=.3, thickness=.020, yield_stress=374.2e6, hardening=1e9)


def equivalent(state):
    return [float(g.alpha) for row in state for layer in row for g in layer.quadrature_points]


def study():
    mat = MATERIAL
    half = mat['thickness']/2
    modulus = mat['young']/(1-mat['poisson'])
    initial = mat['yield_stress']/(half*modulus)
    peak = 1.7*initial
    surface_stress, _ = fiber_response([half*peak], modulus, mat['yield_stress'], mat['hardening'])
    reverse_onset = peak-2*surface_stress/(modulus*half)

    def moment(path):
        def integrand(z):
            stress, _ = fiber_response([z*k for k in path], modulus, mat['yield_stress'], mat['hardening'])
            return 2*z*stress
        # Piecewise linear stresses have kinks at elastic/plastic transitions.
        return quad(integrand, 0., half, points=[half/1.7], epsabs=1.e-8, epsrel=1.e-12, limit=200)[0]

    rows, onsets = [], []
    for layers in (5, 9, 17):
        response, virgin = section_response(layers, **mat, exact_thickness=False, gauss_thickness=True)
        _, loaded = response(peak, virgin)
        loaded_alpha = equivalent(loaded)

        def plastic_increment(state):
            return max(b-a for a,b in zip(loaded_alpha, equivalent(state), strict=True))

        radius = half*(1-(1-3**-.5)/layers)
        stress, _ = fiber_response([radius*peak], modulus, mat['yield_stress'], mat['hardening'])
        predicted = peak-2*stress/(radius*modulus)
        # Re-evaluate every trial from the same forward peak, retaining the elastic bracket end.
        flowing, elastic = -initial, peak
        for _ in range(29):
            mid = .5*(flowing+elastic)
            if plastic_increment(response(mid, loaded)[1]) > 1.e-12:
                flowing = mid
            else:
                elastic = mid
        if abs(elastic-predicted) > 1.e-8:
            raise ArithmeticError("Gauss point reverse-yield onset disagrees with the scalar fibre")
        onsets.append(dict(layers=layers, analytical_first_point_per_m=predicted,
                           shell_flowing_bound_per_m=flowing, shell_elastic_bound_per_m=elastic))
        for factor in (.15, .38, .6, 1.7):
            reverse = -factor*initial
            path = [peak, reverse]
            reference_moment = moment(path)
            reference_free = brentq(lambda k: moment([*path, k]), reverse, peak)
            measured, reversed_state = response(reverse, loaded)
            # Each root evaluation uses the same reversed history.
            free = brentq(lambda k: response(k, reversed_state)[0], reverse, peak)
            released_moment, _ = response(free, reversed_state)
            delta = plastic_increment(reversed_state)
            expected_reverse_flow = reverse < predicted
            if (delta > 1.e-12) != expected_reverse_flow or abs(released_moment) > 1.e-6:
                raise ArithmeticError("unexpected reverse yielding or nonzero moment after release")
            rows.append(dict(layers=layers, reverse_curvature_per_m=reverse,
                             reverse_to_surface_yield=-factor, max_reverse_plastic_increment=delta,
                             reference_reverse_moment_N=reference_moment, shell_reverse_moment_N=measured,
                             signed_reverse_moment_error_N=measured-reference_moment,
                             reference_free_curvature_per_m=reference_free, shell_free_curvature_per_m=free,
                             signed_free_curvature_error_per_m=free-reference_free, release_moment_N=released_moment))
    return dict(material_SI=MATERIAL, first_yield_per_m=initial, positive_peak_per_m=peak,
                surface_reverse_yield_per_m=reverse_onset, reverse_onsets=onsets, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = study()
    if args.check_against:
        from numpy.testing import assert_allclose
        expected = json.loads(args.check_against.read_bytes())
        if expected.keys() != result.keys() or expected['material_SI'] != result['material_SI']:
            raise ValueError("material or report fields differ")
        for key in ('first_yield_per_m','positive_peak_per_m','surface_reverse_yield_per_m'):
            assert_allclose(result[key], expected[key], rtol=1.e-10, atol=1.e-12)
        for row, archived in zip(result['reverse_onsets']+result['rows'], expected['reverse_onsets']+expected['rows'], strict=True):
            if row.keys() != archived.keys():
                raise ValueError("section observations differ")
            for k in row:
                assert_allclose(row[k], archived[k], rtol=1.e-9, atol=1.e-9)
    print(json.dumps(result, indent=2, allow_nan=False))
