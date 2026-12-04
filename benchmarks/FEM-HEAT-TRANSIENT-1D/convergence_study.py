"""Convergence study for FEM-HEAT-TRANSIENT-1D (report evidence, m29943).

Runs the FEM solve once per configuration and records the probe value
against the full-series reference.  Spatial: n_elements in (50,100,200) at
fixed dt=0.01.  Temporal: dt in (0.02,0.01,0.005) at fixed n=200.
Writes artifacts/FEM-HEAT-TRANSIENT-1D/convergence.json.
"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tensorfem.thermal import ThermalModel, solve_transient_thermal

FLOAT = torch.float64
DEV = torch.device("cpu")
L, T1, alpha = 1.0, 100.0, 0.01
t_end, probe_x = 10.0, 0.5
REF = 26.275626981012547  # full-series Carslaw & Jaeger value


def solve(n_elements, dt):
    n_steps = int(round(t_end / dt))
    x = torch.linspace(0.0, L, n_elements + 1, dtype=FLOAT, device=DEV)
    conn = torch.stack([torch.arange(n_elements),
                        torch.arange(1, n_elements + 1)], dim=1)
    model = ThermalModel(
        nodes=x.reshape(-1, 1), elements=conn,
        conductivity=torch.tensor(alpha, dtype=FLOAT, device=DEV),
        density=torch.tensor(1.0, dtype=FLOAT, device=DEV),
        specific_heat=torch.tensor(1.0, dtype=FLOAT, device=DEV),
        fixed_nodes=torch.tensor([0, n_elements], dtype=torch.long, device=DEV),
        fixed_temperatures=torch.tensor([T1, 0.0], dtype=FLOAT, device=DEV),
        element_type="line2")
    t0 = torch.zeros(len(x), dtype=FLOAT, device=DEV)
    t0[0] = T1
    time = torch.linspace(0.0, t_end, n_steps + 1, dtype=FLOAT, device=DEV)
    res = solve_transient_thermal(model, time, t0, theta=1.0)
    idx = int(torch.argmin(torch.abs(x - probe_x)))
    return res.temperature[-1, idx].item()


def main():
    out = {"ref": REF, "spatial": [], "temporal": []}
    for n in (50, 100, 200):
        T = solve(n, 0.01)
        out["spatial"].append({"n_elements": n, "T_numeric": T,
                               "rel_error": abs(T - REF) / REF})
        print(f"spatial n={n}: T={T:.6f} rel={abs(T-REF)/REF:.3e}")
    for dt in (0.02, 0.01, 0.005):
        T = solve(200, dt)
        out["temporal"].append({"dt": dt, "T_numeric": T,
                                "rel_error": abs(T - REF) / REF})
        print(f"temporal dt={dt}: T={T:.6f} rel={abs(T-REF)/REF:.3e}")
    dest = Path("artifacts/FEM-HEAT-TRANSIENT-1D/convergence.json")
    dest.write_text(json.dumps(out, indent=2))
    print("wrote", dest)


if __name__ == "__main__":
    main()
