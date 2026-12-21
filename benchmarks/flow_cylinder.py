"""DFG 2D-1 steady refinement and 2D-2 shedding. See docs/flow-cylinder.md."""

import argparse
import csv
import json
import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from tensorfem.flow.cylinder import cylinder_channel, cylinder_step, solve_cylinder

# TU Dortmund FeatFlow DFG 2D-1 stationary references, and 2D-2 level 6.
ROOT = "https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/"
STEADY = {"cd": 5.57953523384, "cl": 0.010618948146, "dp": 0.11752016697}
PERIODIC = {"cd_min": 3.1569, "cd_max": 3.2200, "cl_min": -1.0206, "cl_max": 0.9859, "St": 0.30188}


@torch.no_grad()
def write_snapshot(path, mesh, state):
    """Write the converged solution as VTK biquadratic quads in an XML .vtu."""
    coords, cells, u = mesh.coordinates.cpu(), mesh.cells.cpu(), state.velocity.cpu()
    vertices = cells[:, [0, 2, 6, 8]]
    ids = torch.searchsorted(state.pressure_nodes.cpu(), vertices)
    p = state.pressure.cpu()[ids].reshape(-1, 2, 2)
    # Prolong the continuous Q1 solution to all nine Q2 interpolation nodes.
    basis = p.new_tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    pressure = p.new_zeros(len(coords))
    # Each shared edge has identical traces from the adjacent elements.
    pressure.scatter_reduce_(
        0, cells.flatten(), (basis @ p @ basis.T).flatten(), "mean", include_self=False
    )

    def derivative(values):
        return 0.5 * (values[cells[:, [5, 7]]] - values[cells[:, [3, 1]]])

    # At the reference centre only the four edge midpoints enter dN.
    grad_u = torch.linalg.solve(derivative(coords), derivative(u))
    vorticity = grad_u[:, 0, 1] - grad_u[:, 1, 0]
    xml = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian")
    grid = ET.SubElement(xml, "UnstructuredGrid")
    piece = ET.SubElement(
        grid, "Piece", NumberOfPoints=str(len(coords)), NumberOfCells=str(len(cells))
    )

    def array(section, name, v, dtype="Float64", components=1):
        tag = ET.SubElement(
            section,
            "DataArray",
            Name=name,
            type=dtype,
            NumberOfComponents=str(components),
            format="ascii",
        )
        tag.text = " ".join(map(str, v.flatten().tolist()))

    zero = coords.new_zeros((len(coords), 1))
    fields = ET.SubElement(piece, "PointData", Scalars="pressure", Vectors="velocity")
    array(fields, "pressure", pressure)
    array(fields, "velocity", torch.cat((u, zero), 1), components=3)
    array(ET.SubElement(piece, "CellData"), "vorticity_z_center", vorticity)
    array(ET.SubElement(piece, "Points"), "Points", torch.cat((coords, zero), 1), components=3)
    topology = ET.SubElement(piece, "Cells")
    array(topology, "connectivity", cells[:, [0, 2, 8, 6, 1, 5, 7, 3, 4]], "Int64")
    array(topology, "offsets", torch.arange(1, len(cells) + 1) * 9, "Int64")
    array(topology, "types", torch.full((len(cells),), 28), "UInt8")
    with Path(path).open("xb") as f:
        ET.ElementTree(xml).write(f, encoding="utf-8", xml_declaration=True)


def steady(n, backend="auto", device="cpu", log_radius=0.0, fd_step=None, snapshot=None):
    t = torch.tensor(log_radius, dtype=torch.float64, device=device, requires_grad=True)
    mesh, state = solve_cylinder(n, log_radius=t, backend=backend, device=device)
    cd, cl, dp = mesh.loads(state)
    (slope,) = torch.autograd.grad(cd, t)
    loads = dict(cd=cd.detach().item(), cl=cl.detach().item(), dp=dp.detach().item())
    record = dict(
        n=n,
        cells=len(mesh.cells),
        backend=state.backend,
        device=str(state.velocity.device),
        dofs=state.state.numel(),
        **loads,
        flux_error=mesh.discharge(state.velocity).detach().item() - 0.082,
        log_radius=log_radius,
        dcd_dt=slope.item(),
        residual=state.residual,
        iterations=state.iterations,
    )
    if log_radius == 0.0:
        record["relative_errors"] = {
            key: abs(loads[key] / target - 1) for key, target in STEADY.items()
        }
    if fd_step is not None:
        if not math.isfinite(fd_step) or fd_step <= 0:
            raise ValueError("Require a positive finite difference step")

        def drag(at):
            domain, result = solve_cylinder(n, log_radius=at, backend=backend, device=device)
            return domain.loads(result)[0].item()

        fd = (drag(log_radius + fd_step) - drag(log_radius - fd_step)) / (2 * fd_step)
        record.update(fd_step=fd_step, dcd_dt_fd=fd, abs_ad_fd=abs(fd - slope.item()))
    if snapshot is not None:
        write_snapshot(snapshot, mesh, state)
    return record


def cycle_metrics(rows, after):
    """Lift-minimum cycles. Return no frequency when the record is insufficient."""
    cl = [r["cl"] for r in rows]
    ids = [
        i
        for i in range(1, len(rows) - 1)
        if rows[i]["time"] >= after and cl[i - 1] > cl[i] <= cl[i + 1]
    ]
    if len(ids) < 2:
        return {"cycles": 0}
    cycles = []
    for i, j in zip(ids, ids[1:]):
        if j - i < 4:
            return {"cycles": 0, "reason": "fewer than four time samples per detected cycle"}
        period = rows[j]["time"] - rows[i]["time"]
        stats = dict(start=rows[i]["time"], end=rows[j]["time"], period=period, St=0.1 / period)
        for name in ("cd", "cl", "dp"):
            values = [row[name] for row in rows[i : j + 1]]
            lo, hi = min(values), max(values)
            stats.update(
                {
                    name + "_min": lo,
                    name + "_max": hi,
                    name + "_midrange": (lo + hi) / 2,
                    name + "_amplitude": hi - lo,
                }
            )
        if stats["cl_amplitude"] < 1e-8:
            return {"cycles": 0, "reason": "negligible lift oscillation"}
        cycles.append(stats)
    duration = rows[ids[-1]]["time"] - rows[ids[0]]["time"]
    last = cycles[-1]
    return {
        "cycles": len(cycles),
        "last_cycle": last,
        "St_multicycle": 0.1 * len(cycles) / duration,
        "cl_amplitude_range": [
            min(c["cl_amplitude"] for c in cycles),
            max(c["cl_amplitude"] for c in cycles),
        ],
        "last_relative_errors": {k: abs(last[k] / v - 1) for k, v in PERIODIC.items()},
        "period_std": statistics.pstdev(c["period"] for c in cycles),
    }


@torch.no_grad()
def unsteady(n, dt, end, after, history, backend="auto", device="cpu", snapshot=None):
    if not (math.isfinite(end) and 0 <= after < end and math.isfinite(dt) and dt > 0):
        raise ValueError("Require dt>0 and 0<=after<end with finite times")
    steps = round(end / dt)
    if steps < 1 or not math.isclose(steps * dt, end, rel_tol=1e-12):
        raise ValueError("end must be a positive integer number of steps")
    mesh = cylinder_channel(n, mean_speed=1.0, device=device)
    older = None
    previous = torch.zeros_like(mesh.coordinates)
    rows = []
    with Path(history).open("x", newline="") as f:
        for k in range(1, steps + 1):
            result = cylinder_step(mesh, previous, dt, older=older, backend=backend)
            cd, cl, dp = mesh.loads(result)
            record = dict(
                time=k * dt,
                cd=cd.item(),
                cl=cl.item(),
                dp=dp.item(),
                flux_error=mesh.discharge(result.velocity).item() - 0.41,
                residual=result.residual,
                iterations=result.iterations,
            )
            if not all(map(math.isfinite, record.values())):
                raise RuntimeError(f"nonfinite at step {k}")
            if k == 1:
                writer = csv.DictWriter(f, fieldnames=record.keys())
                writer.writeheader()
            writer.writerow(record)
            rows.append(record)
            if k % 50 == 0:
                f.flush()
            older, previous = previous, result.velocity
    if snapshot is not None:
        write_snapshot(snapshot, mesh, result)
    return dict(
        n=n,
        dt=dt,
        end=end,
        after=after,
        backend=result.backend,
        device=str(result.velocity.device),
        cells=len(mesh.cells),
        dofs=result.state.numel(),
        reference_window=(after >= 25 and end <= 30),
        max_flux_error=max(abs(z["flux_error"]) for z in rows),
        max_residual=max(z["residual"] for z in rows),
        **cycle_metrics(rows, after),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--backend", choices=["auto", "torch", "scipy", "gmres"], default="auto")
    p.add_argument("--log-radius", type=float, default=0.0)
    p.add_argument("--fd-step", type=float, help="Also solve at log-radius +/- step")
    p.add_argument("--history", type=Path, help="New CSV path, selects time-dependent Re=100")
    p.add_argument("--snapshot", type=Path, help="New .vtu file for the last solution")
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--end", type=float, default=30.0)
    p.add_argument("--after", type=float, default=25.0)
    a = p.parse_args()
    if a.snapshot is not None:
        if a.snapshot.suffix.lower() != ".vtu" or a.snapshot.exists():
            p.error("snapshot requires a new .vtu path")
        if a.history is not None and a.snapshot.resolve() == a.history.resolve():
            p.error("snapshot and history require distinct paths")
    if a.history is None:
        sizes = a.n or [4, 8]
        report = dict(
            benchmark="DFG 2D-1",
            url=ROOT + "dfg_benchmark1_re20.html",
            runs=[
                steady(
                    n,
                    a.backend,
                    a.device,
                    a.log_radius,
                    a.fd_step,
                    a.snapshot if i == len(sizes) - 1 else None,
                )
                for i, n in enumerate(sizes)
            ],
        )
    else:
        if (a.n is not None and len(a.n) != 1) or a.log_radius != 0.0 or a.fd_step is not None:
            p.error("unsteady mode requires one n, nominal log-radius and no fd-step")
        report = dict(
            benchmark="DFG 2D-2",
            url=ROOT + "dfg_benchmark2_re100.html",
            run=unsteady(
                (a.n or [4])[0], a.dt, a.end, a.after, a.history, a.backend, a.device, a.snapshot
            ),
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
