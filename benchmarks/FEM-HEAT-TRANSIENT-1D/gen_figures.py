"""Generate plots for FEM-HEAT-TRANSIENT-1D benchmark."""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorfem.thermal import ThermalModel, solve_transient_thermal

FLOAT = torch.float64
DEV = torch.device("cpu")

L_m = 1.0
T1_K = 100.0
alpha_m2_s = 0.01
n_elements = 200
t_end_s = 10.0
dt_s = 0.01
n_steps = int(t_end_s / dt_s)
theta = 1.0

def exact_T(x: torch.Tensor, t: float) -> torch.Tensor:
    xi = torch.as_tensor(x, dtype=FLOAT, device=DEV)
    steady = T1_K * (1.0 - xi / L_m)
    transient = torch.zeros_like(xi)
    for n in range(1, 2000):
        term = (1.0 / n) * torch.sin(n * math.pi * xi / L_m) * \
               math.exp(-alpha_m2_s * (n * math.pi / L_m) ** 2 * t)
        transient = transient + term
        # Even modes vanish at the probe (sin(n*pi/2)=0), so a bare
        # ``abs(term) < eps`` break would truncate the series at n=2 and
        # skip the significant n=3,5,... odd modes.  Only break once the
        # series has genuinely converged (past the first few modes).
        if n > 2 and torch.all(torch.abs(term) < 1e-14):
            break
    return steady - (2.0 * T1_K / math.pi) * transient

# Load profile
with open("artifacts/FEM-HEAT-TRANSIENT-1D/profile.json") as f:
    profile = json.load(f)

x = torch.tensor(profile["x"], dtype=FLOAT, device=DEV)
T_numeric = torch.tensor(profile["T"], dtype=FLOAT, device=DEV)
T_exact = torch.tensor(profile["T_exact"], dtype=FLOAT, device=DEV)

# Plot 1: Temperature profile at t=10
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(x.numpy(), T_numeric.numpy(), "o-", label="FEM (LINE2, 200 elem)", markersize=4)
ax.plot(x.numpy(), T_exact.numpy(), "r--", label="Exact (Carslaw & Jaeger)", linewidth=2)
ax.set_xlabel("x / L")
ax.set_ylabel("T (K)")
ax.set_title(f"1-D Transient Heat Conduction at t={t_end_s} s")
ax.legend()
ax.grid(True)
fig.savefig("artifacts/FEM-HEAT-TRANSIENT-1D/fig_profile.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Plot 2: Error profile
fig, ax = plt.subplots(figsize=(8, 6))
error = torch.abs(T_numeric - T_exact)
ax.plot(x.numpy(), error.numpy(), "b-", linewidth=2)
ax.set_xlabel("x / L")
ax.set_ylabel("Absolute Error (K)")
ax.set_title(f"Absolute Error at t={t_end_s} s")
ax.grid(True)
fig.savefig("artifacts/FEM-HEAT-TRANSIENT-1D/fig_error.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("Plots saved to artifacts/FEM-HEAT-TRANSIENT-1D/")
