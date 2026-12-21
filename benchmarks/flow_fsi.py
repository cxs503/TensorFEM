"""Pulsed flow past a clamped panel. Run with --refine for matched-time histories."""

from __future__ import annotations

import argparse
import csv
import json
import math

import torch

from tensorfem.flow.fsi import Panel, advance_panel


def pulse(nx, steps, device, backend):
    panel = Panel(nx, nx // 4, device=device)
    state = panel.rest()
    rows = []
    for i in range(1, steps + 1):
        t = i / steps
        speed = 0.1 * math.sin(math.pi * t) ** 2
        step = advance_panel(panel, state, 1 / steps, speed, backend=backend)
        state = step.state
        rows.append(
            dict(
                nx=nx,
                ny=panel.ny,
                steps=steps,
                time=t,
                inlet=speed,
                midpoint=float(state.displacement[nx // 2]),
                beam_energy=float(step.energy),
                iterations=step.iterations,
                flow_residual=step.flow.residual,
                motion_residual=step.motion_residual,
                force_residual=step.force_residual,
                mass_defect=float(step.mass_defect),
                work_defect=float(step.work_defect),
                energy_defect=float(step.energy_defect),
            )
        )
    return rows


def summarize(rows):
    last = rows[-1]
    report = {key: last[key] for key in ("nx", "ny", "steps")}
    report["peak_midpoint"] = max(row["midpoint"] for row in rows)
    report["final_midpoint"] = last["midpoint"]
    report["max_abs"] = {
        key: max(abs(row[key]) for row in rows)
        for key in last
        if key.endswith(("_residual", "_defect")) or key == "iterations"
    }
    return report


def rms(coarse, fine):
    """Compare midpoint histories at the coarser output times."""
    stride = len(fine) // len(coarse)
    assert len(fine) == stride * len(coarse)
    return math.sqrt(
        math.fsum(
            (a["midpoint"] - b["midpoint"]) ** 2 for a, b in zip(coarse, fine[stride - 1 :: stride])
        )
        / len(coarse)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--csv", help="Save the individual time steps")
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    grids = [4, 8, 12, 16]
    counts = [10, 20, 40, 80]
    cases = [(8, 20)]
    if args.refine:
        cases = [(8, n) for n in counts] + [(m, 40) for m in grids if m != 8]
    histories = {k: pulse(*k, args.device, args.backend) for k in cases}
    report = dict(
        device=args.device,
        backend_request=args.backend,
        torch=str(torch.__version__),
        runs=[summarize(rows) for rows in histories.values()],
    )
    if args.refine:
        report["time_rms_nx8"] = [
            rms(histories[8, a], histories[8, b]) for a, b in zip(counts, counts[1:])
        ]
        report["mesh_rms_steps40"] = [
            rms(histories[a, 40], histories[b, 40]) for a, b in zip(grids, grids[1:])
        ]
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=histories[cases[0]][0].keys())
            writer.writeheader()
            for rows in histories.values():
                writer.writerows(rows)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
