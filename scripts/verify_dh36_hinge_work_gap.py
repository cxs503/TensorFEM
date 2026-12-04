"""Resolve the certified DH36 static-to-kinematic work gap along each ridge mechanism."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.verify_dh36_static_moment_basis import moment_at


def hinge_work(start, end, rotation, copies, plate, patch, field, scale, mp, order, component="total"):
    a, b = plate
    u, v = patch
    delta = end-start
    length = np.linalg.norm(delta)
    normal = np.array([-delta[1], delta[0]]) / length
    # The archived tensors are polynomial on axis-aligned pieces. Split before
    # quadrature, including load edges so their two sides can be reported.
    corners = [(u/2, v/2), *field["core_halfwidths_m"],
               *[(w/2,h/2) for w,h in field["redistribution_patches_m"]]]
    knots = {0., 1.}
    for axis in (0,1):
        if delta[axis] != 0:
            for corner in corners:
                t = (corner[axis]-start[axis])/delta[axis]
                if 0 < t < 1:
                    knots.add(t)
    knots = sorted(knots)
    xi, weights = np.polynomial.legendre.leggauss(order)
    contributions = {"inside": 0., "outside": 0.}
    for lo, hi in zip(knots, knots[1:]):
        mid = (lo+hi)/2
        t = mid + (hi-lo)*xi/2
        x, y = start[:,None] + delta[:,None]*t
        xx, yy, xy = moment_at(x, y, a, b, u, v, field)
        mnn = scale*(xx*normal[0]**2 + 2*xy*normal.prod() + yy*normal[1]**2)
        slack = mp + mnn  # The tent is concave, so its hinge curvature is negative.
        if component != "total":
            least = scale * (.5*(xx+yy) - np.hypot(.5*(xx-yy), xy))
            if component == "capacity":
                slack = mp + least
            elif component == "direction":
                slack = mnn - least
            else:
                raise ValueError("unknown hinge gap component")
        if min(slack) < -1e-8*mp:
            raise ValueError("field exceeds the certified directional moment capacity")
        inside = np.all(start+mid*delta <= np.asarray(patch)/2)
        contributions["inside" if inside else "outside"] += float(
            copies*length*rotation*(hi-lo)/2 * (weights @ slack))
    return contributions


def measure(directory, order=8, component="total"):
    def read(name):
        return json.loads((directory/name).read_bytes())
    archive = read("dh36-crossed-patch-extents.json")
    intervals = read("dh36-fixed-field-interval.json")
    ridges = {tuple(r["plate_m"]+r["patch_m"]): r for r in read("dh36-ridge-patch-bounds.json")["rows"]
              if r["criterion"] == "johansen"}
    rows = []
    mp = 374.2e6*.020**2/4
    for row, cert in zip(archive, intervals, strict=True):
        plate, patch, field = row["plate_m"], row["patch_m"], row["field"]
        if (plate, patch) != (cert["plate_m"], cert["patch_m"]):
            raise ValueError("inconsistent static field and certificate")
        a,b = plate
        ridge = ridges[tuple(plate+patch)]
        lower = cert["adaptive"]["fixed_field_lower_Pa"]
        args = (plate, patch, field, lower/field["pressure_Pa"], mp, order, component)
        d = ridge["end_distance_m"]
        start = np.array([a/2-d, 0.])
        diagonal = hinge_work(start, np.array([a/2,b/2]), math.hypot(1/d,2/b), 4, *args)
        central = (hinge_work(np.zeros(2), start, 4/b, 2, *args)
                   if start[0] > 0 else dict(inside=0., outside=0.))
        work = ridge["work_volume_m2"]
        terms = {f"{label}_{side}_Pa": value/work for label, group in (
            ("diagonals", diagonal), ("ridge", central)) for side,value in group.items()}
        residual = sum(terms.values()) - (ridge["ridge_Pa"]-lower)
        if component == "total" and abs(residual) > 1e-6:
            raise ArithmeticError("hinge budget does not recover the independent pressure bounds")
        rows.append(dict(plate_m=plate, patch_m=patch, lower_field_Pa=lower,
                         retained_lower_Pa=cert["retained_lower_Pa"], upper_Pa=ridge["ridge_Pa"],
                         work_area_m2=work, work_gap_components=terms, **({"closure_Pa": residual} if component == "total" else {})))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    result = measure(args.archive)
    for row, reference in zip(result, measure(args.archive, 3), strict=True):
        for key,value in row["work_gap_components"].items():
            np.testing.assert_allclose(value, reference["work_gap_components"][key], atol=1e-7, rtol=1e-12)
    print(json.dumps(result, indent=2, allow_nan=False))
