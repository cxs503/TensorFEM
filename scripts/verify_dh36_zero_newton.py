"""Measure the free residual in each Newton iterate on the first zero-pressure trial."""
import argparse
import json
import tempfile
from contextlib import redirect_stdout
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import tensorfem.layered_shell4_plasticity as shell


def trace(model, reference, pressure, fixed, state, initial, options):
    if pressure != 0 or not options["geometric"] or not options["sparse_tangent"]:
        raise ValueError("expected a zero-pressure geometric sparse Newton step")
    free = torch.ones_like(initial, dtype=torch.bool)
    free[fixed] = False
    original = shell.assemble_layered_shell4
    trace = []
    centre = int(((model.nodes[:, :2]-model.nodes.new_tensor([1., .5]))**2).sum(dim=1).argmin())

    def observe(model, u, *args, **kwargs):
        internal, tangent, stress, trial = original(model, u, *args, **kwargs)
        residual = (reference*pressure-internal).masked_fill(~free,0)
        norms = torch.linalg.vector_norm(residual.reshape(-1,6),dim=0)
        norm = float(residual.norm())
        if not torch.allclose(norms.norm(),residual.norm(),rtol=1e-12,atol=0.):
            raise ValueError("component norms do not recover the assembled norm")
        trace.append(dict(iteration=len(trace)+1, free_residual_norm=norm,
                          component_norms=norms.tolist(),centre_deflection_m=float(u[6*centre+2])))
        return internal,tangent,stress,trial

    with patch.object(shell,"assemble_layered_shell4",observe):
        try:
            step = shell.solve_layered_shell4_increment(model,reference,pressure,fixed,state,initial,**options)
        except RuntimeError as error:
            if str(error) != f"layered Shell4 Newton failed after {options['max_iterations']} iterations":
                raise
            accepted = False
        else:
            accepted = True
            if step.residual_norm != trace[-1]["free_residual_norm"]:
                # Reducing a zero-padded vector can use a different summation order.
                torch.testing.assert_close(step.residual_norm,trace[-1]["free_residual_norm"],rtol=1.e-12,atol=0.)
    return dict(elements=len(model.elements), requested_pressure_pa=pressure,
                absolute_threshold=options["tolerance"], max_iterations=options["max_iterations"],
                accepted=accepted, history=trace)


def measure(mesh, ladder):
    import gap_pp3_3grid_study as study
    import tensorfem.plate_patch_plastic_limit as plate

    nx, ny = map(int, mesh.split("x"))
    loads = [2250000,2500000,2750000,3000000]
    if ladder == "fine":
        loads = [2086894.0845,2250000,2375000,2500000,2625000,2750000,2875000,3000000]
    solve = plate.solve_layered_shell4_increment
    result = None

    class FirstZeroCompleted(Exception):
        pass

    def observe(model, reference, pressure, fixed, state, u, **options):
        nonlocal result
        if pressure == 0.:
            result = trace(model, reference, pressure, fixed, state, u, options)
            raise FirstZeroCompleted()
        return solve(model, reference, pressure, fixed, state, u, **options)

    with tempfile.TemporaryDirectory() as directory, patch.object(plate, "solve_layered_shell4_increment", observe):
        try:
            with redirect_stdout(sys.stderr):
                study.main([(nx,ny)],out=str(Path(directory)/"path.json"),gauss_thickness=True,
                           yield_bracket_Pa=5000,sparse_tangent=True,additional_load_pa=loads)
        except FirstZeroCompleted:
            return result
    raise ValueError("unload path did not reach its first zero-pressure trial")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",choices=("24x12","48x24"),required=True)
    parser.add_argument("--ladder",choices=("coarse","fine"),required=True)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    result=measure(args.mesh,args.ladder)
    if args.check_against and result != json.loads(args.check_against.read_bytes()):
        raise ValueError("Newton iteration trace differs from archived values")
    print(json.dumps(result,indent=2,allow_nan=False))
