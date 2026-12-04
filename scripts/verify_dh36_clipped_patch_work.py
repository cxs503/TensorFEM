"""Cross-check patch work by integrating vertical slices of each planar facet."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.plate_mechanism_lp_bound import mechanism_upper_bound


def slice_work(points, values, limits):
    x0, x1, y0, y1 = limits
    edges = list(zip(points, np.roll(points, -1, axis=0)))
    knots = {x0, x1}
    for a, b in edges:
        if x0 < a[0] < x1:
            knots.add(a[0])
        for y in (y0, y1):
            if min(a[1], b[1]) < y < max(a[1], b[1]):
                x = a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1])
                if x0 < x < x1:
                    knots.add(x)
    slope_x, slope_y, offset = np.linalg.solve(np.column_stack((points, np.ones(3))), values)
    area = work = 0.
    knots = sorted(knots)
    for left, right in zip(knots, knots[1:]):
        half = (right-left)/2
        for sign in (-1, 1):
            x = (right+left)/2 + sign*half/np.sqrt(3.)
            hits = [a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0]) for a, b in edges
                    if min(a[0], b[0]) < x < max(a[0], b[0])]
            if not hits:
                continue
            low, high = max(y0, min(hits)), min(y1, max(hits))
            if low < high:
                weight = half*(high-low)
                area += weight
                work += weight*(slope_x*x + slope_y*(high+low)/2 + offset)
    return area, work


def measure():
    rows = []
    mp = 374.2e6 * .020**2 / 4
    for a, b, u, v, nx, ny in [(1, 1, 1, 1, 8, 8), (2, 1, .5, .5, 8, 4),
                                (2, 1, .5, .5, 6, 4), (2, 1, .65, .35, 8, 6)]:
        result = mechanism_upper_bound(a, b, mp, (u, v), nx=nx, ny=ny)
        limits = ((a-u)/2, (a+u)/2, (b-v)/2, (b+v)/2)
        area = actual = equal_share = 0.
        normals = []
        for t in result["tris"]:
            points, values = result["nodes"][list(t)], result["w"][list(t)]
            piece, integral = slice_work(points, values, limits)
            area += piece
            actual += integral
            equal_share += piece*values.mean()
            normals.append(np.linalg.solve(np.column_stack((points, np.ones(3))), values)[:2])
        dissipation = 0.
        for (p, q), ((first, _), (second, _)) in result["hinge_list"]:
            length = np.linalg.norm(result["nodes"][p]-result["nodes"][q])
            dissipation += mp*length*np.linalg.norm(normals[first]-normals[second])
        np.testing.assert_allclose([area, actual, dissipation/actual],
                                   [u*v, 1., result["pressure"]], rtol=2e-10, atol=1e-13)
        if a == b == u == v:
            np.testing.assert_allclose(result["pressure"], 24*mp/a**2, rtol=2e-10)
        rows.append(dict(plate_m=[a,b], patch_m=[u,v], grid=[nx,ny], patch_area_m2=area,
                         reference_work=actual, equal_share_work=equal_share,
                         equal_share_relative_error=equal_share/actual-1.,
                         mechanism_pressure_Pa=result["pressure"], independent_pressure_Pa=dissipation/actual))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.check_against:
        expected = json.loads(args.check_against.read_text())
        if len(expected) != len(rows):
            raise ValueError("unexpected number of patch cases")
        for row, ref in zip(rows, expected):
            if row.keys() != ref.keys():
                raise ValueError("patch record fields differ")
            for key in row:
                np.testing.assert_allclose(row[key], ref[key], rtol=2e-10, atol=1e-12)
    print(json.dumps(rows, indent=2, allow_nan=False))
