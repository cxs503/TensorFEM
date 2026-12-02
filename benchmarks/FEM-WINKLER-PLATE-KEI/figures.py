#!/usr/bin/env python3
"""Generate benchmark figures for FEM-WINKLER-PLATE-KEI."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorfem.foundation_plate_bending import (
    assemble_plate_foundation_system,
    graded_square_mesh,
    plate_rigidity,
    solve_assembled_system,
    winkler_characteristic_length,
)
from tensorfem.hetenyi_reference import infinite_plate_point_load, kelvin_kei

CASE = {
    "nu": 0.3, "P_N": 10000.0, "h_m": 0.15, "E_Pa": 3.0e9,
    "k_N_m3": 10055.25, "domain_in_lengths": 20, "beta": 4.0,
    "shear_treatment": "mitc",
}

def main():
    out_dir = Path(__file__).parent
    E = CASE["E_Pa"]; h = CASE["h_m"]; nu = CASE["nu"]
    k = CASE["k_N_m3"]; P = CASE["P_N"]
    D = plate_rigidity(E, nu, h)
    l = winkler_characteristic_length(D, k)
    length = CASE["domain_in_lengths"] * l

    # Analytical solution along x-axis (y=0)
    r_analytical = torch.linspace(0, length, 500, dtype=torch.float64)
    w_analytical = infinite_plate_point_load(r_analytical, P, D, k)

    # FE solutions for different meshes
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Deflection profile along x-axis
    ax1 = axes[0]
    ax1.plot(r_analytical / l, w_analytical * 1000, 'k-', linewidth=2, label='Hetenyi kei (analytical)')

    colors = ['b', 'g', 'r', 'm']
    markers = ['o', 's', '^', 'd']
    for idx, n in enumerate([20, 30, 40, 60]):
        nodes, elements = graded_square_mesh(n, length, CASE["beta"])
        system = assemble_plate_foundation_system(
            nodes, elements, young=E, poisson=nu, thickness=h,
            winkler=k, pasternak=0.0, shear_treatment=CASE["shear_treatment"],
            pressure=0.0, nodal_loads={0: 0.25 * P})
        tol = 1e-9 * length
        on_x0 = nodes[:, 0].abs() <= tol
        on_y0 = nodes[:, 1].abs() <= tol
        fixed = torch.cat((
            3 * torch.nonzero(on_x0, as_tuple=False).flatten() + 1,
            3 * torch.nonzero(on_y0, as_tuple=False).flatten() + 2,
        )).unique()
        u = solve_assembled_system(system, fixed, dense_limit=4000)
        # Extract deflection along x-axis (y=0 nodes)
        x_axis_mask = nodes[:, 1].abs() < 1e-9 * length
        x_axis_nodes = nodes[x_axis_mask]
        w_axis = u[0::3][x_axis_mask]
        ax1.plot(x_axis_nodes[:, 0] / l, w_axis * 1000, colors[idx] + markers[idx],
                label=f'FE n={n}', markersize=4, alpha=0.7)

    ax1.set_xlabel('x / l (characteristic length)', fontsize=12)
    ax1.set_ylabel('w (mm)', fontsize=12)
    ax1.set_title('Deflection profile along x-axis', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, CASE["domain_in_lengths"])

    # Plot 2: Convergence of centre deflection
    ax2 = axes[1]
    w0_ref = P / (8.0 * math.sqrt(D * k))
    n_values = [20, 30, 40, 60]
    w0_fem_values = []
    for n in n_values:
        nodes, elements = graded_square_mesh(n, length, CASE["beta"])
        system = assemble_plate_foundation_system(
            nodes, elements, young=E, poisson=nu, thickness=h,
            winkler=k, pasternak=0.0, shear_treatment=CASE["shear_treatment"],
            pressure=0.0, nodal_loads={0: 0.25 * P})
        tol = 1e-9 * length
        on_x0 = nodes[:, 0].abs() <= tol
        on_y0 = nodes[:, 1].abs() <= tol
        fixed = torch.cat((
            3 * torch.nonzero(on_x0, as_tuple=False).flatten() + 1,
            3 * torch.nonzero(on_y0, as_tuple=False).flatten() + 2,
        )).unique()
        u = solve_assembled_system(system, fixed, dense_limit=4000)
        w0_fem_values.append(float(u[0]))

    rel_errors = [abs(w - w0_ref) / w0_ref for w in w0_fem_values]
    ax2.semilogy(n_values, rel_errors, 'bo-', markersize=8, label='Relative error')
    ax2.axhline(y=0.05, color='r', linestyle='--', linewidth=1.5, label='Tolerance (5%)')
    ax2.set_xlabel('Mesh parameter n', fontsize=12)
    ax2.set_ylabel('Relative error |w_FE - w_ref| / |w_ref|', fontsize=12)
    ax2.set_title('Centre deflection convergence', fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    fig_path = out_dir / "figure_deflection.png"
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure saved to {fig_path}")

    # Also save a deflection contour plot for the finest mesh
    fig2, ax = plt.subplots(1, 1, figsize=(8, 7))
    n = 60
    nodes, elements = graded_square_mesh(n, length, CASE["beta"])
    system = assemble_plate_foundation_system(
        nodes, elements, young=E, poisson=nu, thickness=h,
        winkler=k, pasternak=0.0, shear_treatment=CASE["shear_treatment"],
        pressure=0.0, nodal_loads={0: 0.25 * P})
    tol = 1e-9 * length
    on_x0 = nodes[:, 0].abs() <= tol
    on_y0 = nodes[:, 1].abs() <= tol
    fixed = torch.cat((
        3 * torch.nonzero(on_x0, as_tuple=False).flatten() + 1,
        3 * torch.nonzero(on_y0, as_tuple=False).flatten() + 2,
    )).unique()
    u = solve_assembled_system(system, fixed, dense_limit=4000)

    # Create grid for contour
    x = nodes[:, 0].cpu().numpy()
    y = nodes[:, 1].cpu().numpy()
    w = u[0::3].cpu().numpy()

    # Use tricontourf for unstructured grid
    cf = ax.tricontourf(x, y, w * 1000, levels=20, cmap='viridis')
    plt.colorbar(cf, ax=ax, label='w (mm)')
    ax.set_xlabel('x (m)', fontsize=12)
    ax.set_ylabel('y (m)', fontsize=12)
    ax.set_title(f'Quarter-symmetry deflection contour (n={n})', fontsize=13)
    ax.set_aspect('equal')

    fig2_path = out_dir / "figure_contour.png"
    fig2.savefig(fig2_path, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"Contour figure saved to {fig2_path}")

if __name__ == "__main__":
    main()
