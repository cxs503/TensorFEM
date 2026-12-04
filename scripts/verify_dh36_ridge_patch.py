"""Compare ridge and point mechanisms for centred DH36 patch loading by independent virtual work."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from tensorfem.ice_plate_plasticity import yield_line_limit_pressure
from tensorfem.plate_patch_plastic_limit import yield_line_patch_upper_bound


def check_volume(a, b, u, v, distance):
    # Integrate the deflection directly in each vertical strip of the patch.
    def strip(x):
        end_height = min(1.,(a/2-x)/distance)
        switch = min(v/2, b/2*(1-end_height))
        return end_height*switch + (v/2-switch) - ((v/2)**2-switch**2)/b
    points = [x for x in (a/2-distance, a/2-distance*(1-v/b)) if 0<x<u/2]
    return 4*quad(strip,0,u/2,points=points,epsabs=1.e-13)[0]


def study():
    thickness, strength = .02, 374.2e6
    rows = []
    for a,b,u,v in ((2.,1.,.5,.5),(2.,1.,2.,1.),(1.,1.,1.,1.),(2.,1.,1.,.25)):
        for rule in ('johansen','von_mises'):
            def candidate(d):
                return yield_line_patch_upper_bound(a,b,thickness,strength,(u,v),
                                                    yield_criterion=rule,ridge_end_distance=d)
            point = yield_line_patch_upper_bound(a,b,thickness,strength,(u,v),yield_criterion=rule)
            fit = minimize_scalar(lambda d: candidate(d)['pressure'],bounds=(0.,a/2),method='bounded',
                                  options=dict(xatol=1.e-13))
            if not fit.success:
                raise ArithmeticError("ridge search did not converge")
            d = min((a/2,fit.x), key=lambda dist: candidate(dist)['pressure'])
            r = candidate(d)
            volume = check_volume(a,b,u,v,d)
            # Across each diagonal the two unit-height facet gradients are (1/d,0)
            # and (0,2/b); the central ridge separates (0,2/b) and (0,-2/b).
            diagonal = 4*np.hypot(d,b/2)*np.hypot(1/d,2/b)
            ridge = (a-2*d)*4/b
            independent = r['hinge_moment']*(diagonal+ridge)/volume
            assert abs(independent-r['pressure']) < 1.e-7 and abs(candidate(a/2)['pressure']-point['pressure']) < 1.e-7
            row = dict(plate_m=[a,b], patch_m=[u,v], criterion=rule, end_distance_m=d,
                       ridge_length_m=a-2*d, original_Pa=point['pressure'], ridge_Pa=r['pressure'],
                       work_volume_m2=volume, direct_work_difference_Pa=independent-r['pressure'])
            if (u,v)==(a,b) and rule=='johansen':
                uniform=yield_line_limit_pressure(a,b,strength,thickness)
                row['uniform_reference_Pa']=uniform
                assert abs(uniform-r['pressure']) < 1.e-5
            rows.append(row)
    return dict(thickness_m=thickness,yield_stress_Pa=strength,rows=rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check-against',type=Path)
    args=p.parse_args(); data=study()
    if args.check_against:
        expected=json.loads(args.check_against.read_bytes())
        assert data.keys()==expected.keys()
        for k in ('thickness_m','yield_stress_Pa'):
            assert data[k]==expected[k]
        for row,old in zip(data['rows'],expected['rows'],strict=True):
            assert row.keys()==old.keys() and row['criterion']==old['criterion']
            for key in row.keys()-{'criterion'}:
                np.testing.assert_allclose(row[key],old[key],rtol=1.e-8,atol=1.e-8)
    print(json.dumps(data,indent=2,allow_nan=False))
