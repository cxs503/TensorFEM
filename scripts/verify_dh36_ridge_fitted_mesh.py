"""Compare nested mechanism LP spaces with a prescribed analytic ridge."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.plate_mechanism_lp_bound import dihedral_check, ridge_mechanism_upper_bound
from scripts.verify_dh36_clipped_patch_work import slice_work


def measure(source, *, fit_patch_edges=False):
    data = json.loads(source.read_text())
    mp = data['yield_stress_Pa'] * data['thickness_m']**2 / 4
    results = []
    for case in data['rows']:
        if case['criterion'] != 'johansen':
            continue
        a, b = case['plate_m']
        u, v = case['patch_m']
        limits = ((a-u)/2, (a+u)/2, (b-v)/2, (b+v)/2)
        previous = case['ridge_Pa']
        levels = []
        for level in range(3):
            fit = ridge_mechanism_upper_bound(a, b, mp, (u,v), case['end_distance_m'], levels=level,
                                              fit_patch_edges=fit_patch_edges)
            work = sum(slice_work(fit['nodes'][list(t)], fit['w'][list(t)], limits)[1]
                       for t in fit['tris'])
            pressure = fit['pressure']
            np.testing.assert_allclose(work, 1., atol=1e-11, rtol=0.)
            if dihedral_check(fit) > 1e-8 or pressure > previous + 2e-5:
                raise ArithmeticError("hinges or nested admissibility failed")
            if (level == 0 and not fit_patch_edges) or a == b == u == v:
                np.testing.assert_allclose(pressure, case['ridge_Pa'], rtol=1e-10)
            levels.append(dict(level=level, triangles=len(fit['tris']), pressure_Pa=pressure,
                               patch_work=work, relative_to_ridge=pressure/case['ridge_Pa']-1.))
            previous = pressure
        results.append(dict(plate_m=[a,b], patch_m=[u,v], ridge_Pa=case['ridge_Pa'], levels=levels))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ridge_records', type=Path)
    parser.add_argument('--check-against', type=Path)
    parser.add_argument('--fit-patch-edges', action='store_true',
                        help='also align mesh edges to the rectangular load before refinement')
    args = parser.parse_args()
    rows = measure(args.ridge_records, fit_patch_edges=args.fit_patch_edges)
    if args.check_against:
        expected = json.loads(args.check_against.read_text())
        for row, ref in zip(rows, expected, strict=True):
            for key in ('plate_m','patch_m','ridge_Pa'):
                np.testing.assert_allclose(row[key],ref[key])
            for level, archived in zip(row['levels'], ref['levels'], strict=True):
                for key in level:
                    np.testing.assert_allclose(level[key], archived[key], rtol=1e-10, atol=1e-11)
    print(json.dumps(rows, indent=2, allow_nan=False))
