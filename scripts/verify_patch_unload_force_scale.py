"""Compare the assembled patch-load norm to tributary areas at each unload endpoint."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfem.plate_patch_plastic_limit import patch_plate_mesh


def measure(archive):
    records = json.loads((archive/"dh36-3mpa-three-grids.json").read_bytes())
    rows = []
    for grid in ("24x12", "32x16", "48x24"):
        nx, ny = map(int, grid.split("x"))
        dx, dy = 2/nx, 1/ny
        mx, my = round(.5/dx), round(.5/dy)
        # One-dimensional weight vector (1/2, 1, ..., 1, 1/2) in each direction.
        exact = dx*dy*math.sqrt((mx-.5)*(my-.5))
        _, info = patch_plate_mesh(2.,1.,.02,nx,ny,young=206e9,poisson=.3,
                                       yield_stress=374.2e6,hardening=1e9,patch=(.5,.5),
                                       layers=9,gauss_thickness=True,inplane_restrained=True)
        force = info["reference_load"].clone()
        force[info["fixed_dofs"]] = 0.
        norm = float(torch.linalg.vector_norm(force))
        if not math.isclose(exact,norm,rel_tol=1e-13) or not math.isclose(float(force.sum()),.25,rel_tol=1e-13):
            raise ValueError("assembled load disagrees with the integrated rectangular patch")
        endpoints = []
        for mode in ("coarse","fine"):
            row = next(r for r in records if r["mesh"] == grid and r["ladder"] == mode)
            pressure = row["last_pressure_pa"]
            load_norm = pressure*norm
            endpoints.append(dict(ladder=mode,pressure_pa=pressure,free_load_norm=load_norm,
                                  newton_residual_limit=1e-8*max(load_norm,1.),
                                  completed_zero=(row["permanent_set_m"] is not None)))
        rows.append(dict(mesh=grid,analytic_norm_per_pa=exact,assembled_norm_per_pa=norm,
                         one_newton_crossover_pa=1/norm,endpoints=endpoints))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--check-against",type=Path)
    args = parser.parse_args()
    result = measure(args.archive)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("force normalization differs from archive")
    print(json.dumps(result,indent=2,allow_nan=False))
