"""Generate figures for stiffened panel ultimate strength under ice loading.

Campaign node: p262w2-n05-fem-stiffened-panel
"""
from __future__ import annotations

import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorfem.stiffened_panel_ice_ultimate import (
    verify_elastic_buckling,
    verify_ultimate_strength_paik,
    verify_ultimate_three_slenderness,
    verify_energy_conservation,
    verify_ice_pressure_collapse,
    EH36Steel,
    StiffenedPanelGeometry,
    PolarClassIcePressure,
    build_stiffened_panel_model,
    timoshenko_plate_buckling_stress,
    plate_slenderness_parameter,
)
from tensorfem.ice_belt_collapse import (
    elastic_perfectly_plastic,
    E_STEEL,
    NU_STEEL,
    PlateModel,
    structured_mesh,
    simply_supported_edges,
    edge_nodes,
    buckling_eigenvalue,
    DOF_PER_NODE,
    I_U,
    I_V,
    I_W,
)


def generate_figures(output_dir: str = "/root/tp-agent/work/m34475/artifacts/figures"):
    """Generate all required figures."""
    os.makedirs(output_dir, exist_ok=True)

    # Figure 1: Load-deflection curve for moderate slenderness
    fig1 = generate_load_deflection_curve()
    fig1.savefig(os.path.join(output_dir, "fig1_load_deflection.png"), dpi=150, bbox_inches='tight')
    plt.close(fig1)

    # Figure 2: Buckling mode shape
    fig2 = generate_buckling_mode()
    fig2.savefig(os.path.join(output_dir, "fig2_buckling_mode.png"), dpi=150, bbox_inches='tight')
    plt.close(fig2)

    # Figure 3: Ultimate strength vs slenderness (Paik comparison)
    fig3 = generate_paik_comparison()
    fig3.savefig(os.path.join(output_dir, "fig3_paik_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close(fig3)

    # Figure 4: Energy conservation
    fig4 = generate_energy_conservation()
    fig4.savefig(os.path.join(output_dir, "fig4_energy_conservation.png"), dpi=150, bbox_inches='tight')
    plt.close(fig4)

    print(f"Figures saved to {output_dir}")


def generate_load_deflection_curve():
    """Figure 1: Load-deflection curve for moderate slenderness."""
    result = verify_ultimate_strength_paik(
        span_x=2.0, width=0.5, thickness=0.012,
        nx=16, ny=6, n_steps=60)

    lam = np.array(result["path_lam"])
    w = np.array(result["path_w"])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(lam, w, 'b-', linewidth=2, label='FE solution')
    ax.axvline(x=result["peak_load_factor"], color='r', linestyle='--',
               label=f'Peak (λ={result["peak_load_factor"]:.3f})')
    ax.set_xlabel('Load factor λ', fontsize=12)
    ax.set_ylabel('Centre deflection w [m]', fontsize=12)
    ax.set_title('Load-Deflection Curve (Moderate Slenderness, β=1.73)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    return fig


def generate_buckling_mode():
    """Figure 2: First buckling mode shape."""
    grade = elastic_perfectly_plastic(sigma_0=355.0e6)
    span_x, width, thickness = 2.0, 0.5, 0.012
    nx, ny = 16, 6

    nodes, elems = structured_mesh(span_x, width, nx, ny)
    model = PlateModel(nodes, elems, thickness, grade)
    model.von_karman = False

    fixed = simply_supported_edges(model)
    fixed += [DOF_PER_NODE * int(n) + I_U for n in edge_nodes(model, 'x0')]
    corner = int(np.argmin(model.nodes[:, 0] ** 2 + model.nodes[:, 1] ** 2))
    fixed = sorted(set(fixed + [DOF_PER_NODE * corner + I_V]))

    _, _, modes = buckling_eigenvalue(model, 1.0e6, fixed, direction='x', return_modes=True)
    shape = modes[I_W::DOF_PER_NODE]
    shape = shape / np.max(np.abs(shape))

    # Reshape to 2D grid
    nx_mesh, ny_mesh = nx + 1, ny + 1
    w_grid = shape.reshape((ny_mesh, nx_mesh))

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.pcolormesh(nodes[:, 0].reshape((ny_mesh, nx_mesh)),
                       nodes[:, 1].reshape((ny_mesh, nx_mesh)),
                       w_grid, shading='gouraud', cmap='RdBu_r')
    plt.colorbar(im, ax=ax, label='Normalized w')
    ax.set_xlabel('x [m]', fontsize=12)
    ax.set_ylabel('y [m]', fontsize=12)
    ax.set_title('First Buckling Mode Shape (Simply-Supported Plate)', fontsize=14)
    ax.set_aspect('equal')

    return fig


def generate_paik_comparison():
    """Figure 3: Ultimate strength vs slenderness (Paik comparison)."""
    results = verify_ultimate_three_slenderness(n_steps=60)

    betas = [r["beta"] for r in results]
    sigma_fem = [r["sigma_fem"] / 1e6 for r in results]
    sigma_paik = [r["sigma_paik"] / 1e6 for r in results]
    labels = [r["label"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot FE results
    ax.plot(betas, sigma_fem, 'bo-', markersize=10, label='FE solution', zorder=3)
    # Plot Paik reference
    ax.plot(betas, sigma_paik, 'rs--', markersize=10, label='Paik-Thayamballi', zorder=3)

    # Add error bars
    for i, (beta, sf, sp) in enumerate(zip(betas, sigma_fem, sigma_paik)):
        rel_err = abs(sf - sp) / sp * 100
        ax.annotate(f'{rel_err:.1f}%', xy=(beta, sf), xytext=(0, 10),
                    textcoords='offset points', ha='center', fontsize=9)

    ax.set_xlabel('Plate slenderness β', fontsize=12)
    ax.set_ylabel('Ultimate stress σ_u [MPa]', fontsize=12)
    ax.set_title('Ultimate Strength vs Slenderness (Paik-Thayamballi Comparison)', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Add vertical lines for slenderness regimes
    ax.axvline(x=1.0, color='g', linestyle=':', alpha=0.5, label='Yield-controlled')
    ax.axvline(x=2.0, color='orange', linestyle=':', alpha=0.5, label='Transition')

    return fig


def generate_energy_conservation():
    """Figure 4: Energy conservation check."""
    result = verify_energy_conservation(nx=8, ny=6, n_steps=10)

    fig, ax = plt.subplots(figsize=(8, 6))

    categories = ['External Work\nW_ext', 'Elastic Energy\nU', 'Plastic Work\nD_p', 'Sum\nU+D_p']
    values = [result["external_work"] / 1e6,
              result["elastic_energy"] / 1e6,
              result["plastic_dissipation"] / 1e6,
              result["energy_sum"] / 1e6]

    bars = ax.bar(categories, values, color=['#2196F3', '#4CAF50', '#FF9800', '#9C27B0'],
                  edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                f'{val:.2f} MJ', ha='center', va='bottom', fontsize=11)

    ax.set_ylabel('Energy [MJ]', fontsize=12)
    ax.set_title('Energy Conservation Check\n|W_ext - (U + D_p)| / W_ext = '
                 f'{result["energy_residual"]:.4f}', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')

    return fig


if __name__ == "__main__":
    generate_figures()
