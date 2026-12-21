"""Compute a fresh full-domain section refinement and derivative check.

Example after installing the package:
    python benchmarks/flow_airfoil.py --re 400 --degrees 3 --levels 1 2 3 --check
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

from tensorfem.flow.airfoil import solve_airfoil


def measure(re, thickness, degrees, extent, backend, device, levels, check):
    """Return JSON-safe diagnostics. Timings include explicit device synchronization."""

    def sync():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    if not levels or sorted(set(levels)) != levels:
        raise ValueError("levels must be a strictly increasing sequence")
    runs = []
    data = {
        "reynolds": re,
        "thickness_fraction": thickness,
        "degrees": degrees,
        "extent_chords": extent,
        "backend_request": backend,
        "device": str(torch.device(device)),
        "torch": str(torch.__version__),
        "runs": runs,
    }
    if torch.device(device).type == "cuda":
        data["gpu"] = torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
    values = torch.tensor([thickness, math.radians(degrees)], device=device, dtype=torch.float64)

    def sample(dims, level):
        return solve_airfoil(
            re, dims[0], dims[1], resolution=level, extent=extent, backend=backend, tol=1e-11
        )

    for level in levels:
        x = values.clone().requires_grad_(True)
        sync()
        tick = time.perf_counter()
        s = sample(x, level)
        sync()
        primal = time.perf_counter()
        (drag,) = torch.autograd.grad(s.cd, x, retain_graph=True)
        (lift,) = torch.autograd.grad(s.cl, x)
        sync()
        reverse = time.perf_counter()
        row = {
            "level": level,
            "elements": s.mesh.cells.shape[0],
            "dofs": s.flow.state.numel(),
            "backend": s.flow.backend,
            "determinant_lower_bound": s.mesh.minimum_jacobian_bound,
            "newton_iterations_final": s.flow.iterations,
            "residual": s.flow.residual,
            "flux_error": float(s.flux_error.detach()),
            "cd": float(s.cd.detach()),
            "cl": float(s.cl.detach()),
            "dcd_dthickness": float(drag[0]),
            "dcd_dradians": float(drag[1]),
            "dcl_dthickness": float(lift[0]),
            "dcl_dradians": float(lift[1]),
            "seconds_forward": primal - tick,
            "seconds_two_reverse": reverse - primal,
        }
        if runs:
            for k in (
                "cd",
                "cl",
                "dcd_dthickness",
                "dcl_dthickness",
                "dcd_dradians",
                "dcl_dradians",
            ):
                row["abs_change_" + k] = abs(row[k] - runs[-1][k])
        if check and not runs:
            increments = torch.eye(2, device=device, dtype=values.dtype) * 1e-5
            for i, name in enumerate(["thickness", "radians"]):
                lower, upper = [sample(values + sign * increments[i], level) for sign in (-1, 1)]
                for var in ["cd", "cl"]:
                    fd = float((getattr(upper, var) - getattr(lower, var)) / 2e-5)
                    key = "d" + var + "_d" + name
                    row["fd_" + key] = fd
                    row["absolute_fd_gap_" + key] = abs(row[key] - fd)
                    if not math.isclose(row[key], fd, rel_tol=1e-5, abs_tol=2.0e-7):
                        raise RuntimeError(f"coarsest-grid finite difference disagrees for {key}")
            reflected = sample(values * values.new_tensor([1.0, -1.0]), level)
            row["mirror_drag_gap"] = abs(row["cd"] - float(reflected.cd))
            row["mirror_lift_gap"] = abs(row["cl"] + float(reflected.cl))
            if max(row["mirror_drag_gap"], row["mirror_lift_gap"]) > 2.0e-7:
                raise RuntimeError("coarsest-grid angle-reflection check failed")
            del lower, upper, reflected
        runs.append(row)
        del s
    if torch.device(device).type == "cuda":
        data["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--re", type=float, default=400)
    parser.add_argument("--degrees", type=float, default=3.0)
    parser.add_argument("--thickness", type=float, default=0.12)
    parser.add_argument("--extent", type=float, default=2.0)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--backend", choices=("auto", "torch", "gmres", "scipy"), default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            measure(
                args.re,
                args.thickness,
                args.degrees,
                args.extent,
                args.backend,
                args.device,
                args.levels,
                args.check,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
