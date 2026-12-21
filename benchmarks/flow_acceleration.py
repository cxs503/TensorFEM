"""Compare CPU and optional CUDA flow solves against an exact channel and its VJP."""

from __future__ import annotations

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import torch

from tensorfem.flow.solver import solve
from tensorfem.flow.spatial import box_mesh


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _trial(ny, device, backend):
    """Time mesh, BCs, solve and observable, then its implicit backward pass."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    start = perf_counter()
    params = torch.tensor([1.0, 0.1, 2.0], dtype=torch.float64, device=device, requires_grad=True)
    speed, viscosity, length = params.unbind()
    mesh = box_mesh((2 * ny, ny), lengths=(length, 1.0), device=device)
    y = mesh.coordinates[:, 1]
    exact_u = torch.stack((4 * speed * y * (1 - y), torch.zeros_like(y)), dim=1)
    fixed = mesh.lower[:, 0] | mesh.lower[:, 1] | mesh.upper[:, 1]
    bc = torch.where(fixed[:, None], exact_u, torch.full_like(exact_u, torch.nan))
    flow = solve(mesh.coordinates, mesh.cells, bc, viscosity, backend=backend, tol=1e-11)
    drop = flow.pressure[0] - flow.pressure[-1]
    _synchronize(device)
    middle = perf_counter()
    grad = torch.autograd.grad(drop, params)[0]
    _synchronize(device)
    end = perf_counter()
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None

    with torch.no_grad():
        exact_p = 8 * viscosity * speed * (length - mesh.coordinates[flow.pressure_nodes, 0])
        exact_grad = 8 * torch.stack((viscosity * length, speed * length, speed * viscosity))
        errors = {}
        fields = {}
        for name, value, ref in (
            ("velocity", flow.velocity, exact_u),
            ("pressure", flow.pressure, exact_p),
            ("gradient", grad, exact_grad),
        ):
            torch.testing.assert_close(value, ref, atol=1e-7, rtol=0)
            errors[name] = float((value - ref).abs().max())
            fields[name] = value.detach().cpu()
    if flow.backend != backend or flow.velocity.device != device or grad.device != device:
        raise RuntimeError("Unexpected flow backend or output device")
    return {
        "forward_s": middle - start,
        "backward_s": end - middle,
        "total_s": end - start,
        "gpu_peak_allocated_bytes": peak,
        "dofs": flow.state.numel(),
        "newton_iterations": flow.iterations,
        "residual": flow.residual,
        "pressure_drop": float(drop.detach()),
        "d_drop_d_speed_viscosity_length": grad.tolist(),
        "max_abs_error": errors,
    }, fields


def _measure(args, device, backend, reference=None):
    for _ in range(args.warmup):
        _trial(args.ny, device, backend)
    samples = []
    for _ in range(args.repeat):
        data, fields = _trial(args.ny, device, backend)
        if reference is not None:
            data["max_abs_difference_to_cpu"] = {}
            for name, value in fields.items():
                torch.testing.assert_close(value, reference[name], atol=1e-7, rtol=0)
                data["max_abs_difference_to_cpu"][name] = float(
                    (reference[name] - value).abs().max()
                )
        samples.append(data)
    medians = {k: median(r[k] for r in samples) for k in ("forward_s", "backward_s", "total_s")}
    return {"backend": backend, "samples": samples, "median": medians}, fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--backend", choices=("torch", "gmres"), default="torch")
    parser.add_argument(
        "--cpu-backend", choices=("torch", "scipy", "gmres"), help="Default matches --backend"
    )
    parser.add_argument("--ny", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.ny < 1 or args.warmup < 0 or args.repeat < 1:
        parser.error("Require ny >= 1, warmup >= 0 and repeat >= 1.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable. No CPU timings will be substituted.")
    report = {
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu_architecture": platform.machine(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "hip_runtime": getattr(torch.version, "hip", None),
        "dtype": "float64",
        "cells": [2 * args.ny, args.ny],
        "warmup": args.warmup,
        "repeat": args.repeat,
    }
    cpu, fields = _measure(args, torch.device("cpu"), args.cpu_backend or args.backend)
    report["cpu"] = cpu
    if args.device == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
        gpu, _ = _measure(args, device, args.backend, fields)
        gpu["name"] = torch.cuda.get_device_name(device)
        report["cuda"] = gpu
        report["speedup_cpu_over_cuda"] = {
            key.removesuffix("_s"): t / gpu["median"][key] for key, t in cpu["median"].items()
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
