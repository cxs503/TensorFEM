"""Measure the rigid-translation invariance of a deformed inclined layered shell."""
import argparse
import json
from pathlib import Path

import torch

from tensorfem.layered_shell4_plasticity import (
    LayeredShell4Model, LayeredShell4State, assemble_layered_shell4,
)


def measure():
    dtype = torch.float64
    nodes = torch.tensor([[0., 0., 0.], [1., .125, .25], [1.25, 1.125, .6875],
                          [.25, 1., .4375]], dtype=dtype)
    model = LayeredShell4Model(nodes, torch.tensor([[0,1,2,3]]), 2.e11, .3, .02,
                               3.55e8, 1.e9, 3, gauss_thickness=True)
    initial = LayeredShell4State.virgin(model)
    rows = []
    for amplitude in (2.**-19, 2.**-12):
        u = amplitude * torch.arange(24, dtype=dtype).reshape(4,6)
        for geometric in (False, True):
            base = assemble_layered_shell4(model, u.flatten(), initial, geometric=geometric)
            for distance in (1., 1024., 1048576.):
                shift = distance * torch.tensor([1., -.5, .25], dtype=dtype)
                moved = u.clone()
                moved[:,:3] += shift
                # Use dyadic offsets and nodal inputs to keep relative positions exact.
                assert torch.equal(moved[:,:3]-moved[:1,:3], u[:,:3]-u[:1,:3])
                actual = assemble_layered_shell4(model, moved.flatten(), initial, geometric=geometric)
                rows.append(dict(amplitude=amplitude, geometric=geometric, translation_scale_m=distance,
                                 force_abs_N=float(abs(actual[0].reshape(4,6)[:,:3]-base[0].reshape(4,6)[:,:3]).max()),
                                 moment_abs_Nm=float(abs(actual[0].reshape(4,6)[:,3:]-base[0].reshape(4,6)[:,3:]).max()),
                                 stress_abs_Pa=float(abs(actual[2]-base[2]).max()),
                                 tangent_relative=float(torch.linalg.vector_norm(actual[1]-base[1])/
                                                        torch.linalg.vector_norm(base[1])),
                                 max_equivalent_plastic_strain=max(float(p.alpha) for e in base[3].points for q in e for p in q)))
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    rows=measure()
    if args.check_against and rows!=json.loads(args.check_against.read_text()):
        raise ValueError("rigid translation differs from archived verification")
    print(json.dumps(rows,indent=2,allow_nan=False))
