"""Benchmark: FEM-HEAT-TRANSIENT-1D

1-D bar transient conduction, step at one end vs Fourier-series closed form.

Physics:
  1-D bar, initially at 0 K, left end stepped to T1 at t=0 and held,
  right end held at 0. The mid-length temperature at a fixed time is
  compared against the Fourier-series closed form.

Reference:
  Carslaw & Jaeger, 'Conduction of Heat in Solids' (1959):
  T = T1(1-x/L) - (2T1/pi) sum_n (1/n) sin(n pi x/L) exp(-alpha (n pi/L)^2 t)

Params:
  L_m = 1.0
  T1_K = 100.0
  probe: t_s = 10.0, x_m = 0.5
  alpha_m2_s = 0.01
  element_family = LINE2, 200 elements
  theta = 1.0 (Backward Euler)
  dt = 0.01 (1000 steps)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch

# Ensure the local src is on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorfem.thermal import ThermalModel, solve_transient_thermal

FLOAT = torch.float64
DEV = torch.device("cpu")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
L_m = 1.0
T1_K = 100.0
alpha_m2_s = 0.01
n_elements = 200
t_end_s = 10.0
dt_s = 0.01
n_steps = int(t_end_s / dt_s)
theta = 1.0  # Backward Euler
probe_x_m = 0.5
probe_t_s = 10.0

# Reference value from Carslaw & Jaeger
REF_T_mid = 26.2756
REL_TOL = 0.02

# ---------------------------------------------------------------------------
# Exact solution (Carslaw & Jaeger)
# ---------------------------------------------------------------------------
def exact_T(x: torch.Tensor, t: float) -> torch.Tensor:
    """T(x,t) = T1(1-x/L) - (2T1/pi) sum_{n=1}^{inf} (1/n) sin(n pi x/L) exp(-alpha (n pi/L)^2 t)"""
    xi = torch.as_tensor(x, dtype=FLOAT, device=DEV)
    if t < 0 or not math.isfinite(t):
        raise ValueError("time must be finite and nonnegative")
    if t == 0:
        return torch.where(xi == 0, T1_K, 0.0).to(xi)
    fourier = alpha_m2_s * t / L_m**2
    if fourier <= 0.01:
        # Image solution on [0,L]. The next image starts at 2L, so its
        # erfc argument is at least 10 throughout this short-time branch.
        scale = 2 * math.sqrt(alpha_m2_s * t)
        return T1_K * (torch.erfc(xi / scale) - torch.erfc((2*L_m - xi) / scale))
    decay = math.pi**2 * fourier
    # The omitted coefficient sum is bounded by exp(-a*N²)/(2*a*N²).
    modes = math.ceil(math.sqrt(36 / decay))
    transient = torch.zeros_like(xi)
    for n in range(1, modes + 1):
        transient += torch.sin(n * math.pi * xi / L_m) * (math.exp(-decay * n*n) / n)
    return T1_K * (1 - xi / L_m - 2 * transient / math.pi)

# ---------------------------------------------------------------------------
# Mesh & Model
# ---------------------------------------------------------------------------
def build_model():
    x = torch.linspace(0.0, L_m, n_elements + 1, dtype=FLOAT, device=DEV)
    conn = torch.stack([torch.arange(n_elements), torch.arange(1, n_elements + 1)], dim=1)
    
    # Boundary nodes: 0 (left) and n_elements (right)
    fixed_nodes = torch.tensor([0, n_elements], dtype=torch.long, device=DEV)
    fixed_temps = torch.tensor([T1_K, 0.0], dtype=FLOAT, device=DEV)
    
    # Material: alpha = k / (rho * cp) => k = alpha * rho * cp
    # Set rho=1, cp=1 => k = alpha
    model = ThermalModel(
        nodes=x.reshape(-1, 1),
        elements=conn,
        conductivity=torch.tensor(alpha_m2_s, dtype=FLOAT, device=DEV),
        density=torch.tensor(1.0, dtype=FLOAT, device=DEV),
        specific_heat=torch.tensor(1.0, dtype=FLOAT, device=DEV),
        fixed_nodes=fixed_nodes,
        fixed_temperatures=fixed_temps,
        element_type="line2",
    )
    return model, x

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run():
    model, x = build_model()
    
    # Initial condition: T(x,0) = 0
    t0 = torch.zeros(len(x), dtype=FLOAT, device=DEV)
    t0[0] = T1_K  # Left end stepped to T1 at t=0
    t0[-1] = 0.0  # Right end held at 0
    
    time = torch.linspace(0.0, t_end_s, n_steps + 1, dtype=FLOAT, device=DEV)
    
    result = solve_transient_thermal(model, time, t0, theta=theta)
    
    # Extract T at probe point
    # Find node closest to probe_x_m
    idx = torch.argmin(torch.abs(x - probe_x_m))
    T_numeric = result.temperature[-1, idx].item()
    
    # Exact value at probe point
    T_exact = exact_T(torch.tensor([probe_x_m], dtype=FLOAT, device=DEV), probe_t_s).item()
    
    rel_error = abs(T_numeric - T_exact) / abs(T_exact)
    
    return {
        "T_numeric": T_numeric,
        "T_exact": T_exact,
        "rel_error": rel_error,
        "pass": rel_error <= REL_TOL,
        "n_elements": n_elements,
        "n_steps": n_steps,
        "dt": dt_s,
        "theta": theta,
    }

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    out_dir = Path("artifacts/FEM-HEAT-TRANSIENT-1D")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    res = run()
    
    # Save results
    with open(out_dir / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    
    # Save temperature profile for plotting
    model, x = build_model()
    t0 = torch.zeros(len(x), dtype=FLOAT, device=DEV)
    t0[0] = T1_K
    t0[-1] = 0.0
    time = torch.linspace(0.0, t_end_s, n_steps + 1, dtype=FLOAT, device=DEV)
    result = solve_transient_thermal(model, time, t0, theta=theta)
    
    with open(out_dir / "profile.json", "w") as f:
        json.dump({
            "x": x.tolist(),
            "T": result.temperature[-1].tolist(),
            "T_exact": exact_T(x, t_end_s).tolist()
        }, f, indent=2)
        
    print(f"PASS" if res["pass"] else "FAIL")
    print(f"T_numeric = {res['T_numeric']:.6f} K")
    print(f"T_exact   = {res['T_exact']:.6f} K")
    print(f"rel_error = {res['rel_error']:.6f}")
    print(f"tol       = {REL_TOL}")
