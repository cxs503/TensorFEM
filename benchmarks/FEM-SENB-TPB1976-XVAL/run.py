#!/usr/bin/env python3
"""Benchmark runner for FEM-SENB-TPB1976-XVAL.

Runs the Hillerborg (1976) SENB three-point bend benchmark and compares
the simulated peak load against the LEFM analytical reference.

Usage:
    python benchmarks/FEM-SENB-TPB1976-XVAL/run.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Repo root is two levels up from this file (benchmarks/<CASE>/run.py); the
# package under test must be the *repository* src, not any pip-installed copy.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from tensorfem.fictitious_crack import (
    ExponentialSoftening,
    SENBGeometry,
    build_influence_model,
    senb_handbook_shape_factor,
    senb_lefm_peak_load,
    solve_cmod_control,
)

# ---------------------------------------------------------------------------
# Load case configuration
# ---------------------------------------------------------------------------
CASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_JSON = os.path.join(CASE_DIR, "case.json")

with open(CASE_JSON) as f:
    case = json.load(f)

params = case["params"]
ref = case["ref"]
tolerance = case["tolerance"]

# Material properties
E = params["E_Pa"]
nu = params["nu"]
ft = params["ft_Pa"]
Gf = params["Gf_J_m2"]

# Geometry
W = params["W_m"]  # depth
B = params["B_m"]  # thickness
S = params["S_over_W"] * W  # span
a0 = params["a0_over_W"] * W  # notch depth

# Characteristic length
l_ch = E * Gf / ft**2

print(f"=== FEM-SENB-TPB1976-XVAL Benchmark ===")
print(f"W = {W:.5f} m, B = {B:.5f} m, S = {S:.5f} m")
print(f"a0/W = {a0/W:.4f}, S/W = {S/W:.2f}")
print(f"E = {E:.2e} Pa, nu = {nu}, f_t = {ft:.2e} Pa, G_F = {Gf:.2f} J/m²")
print(f"l_ch = {l_ch:.5f} m")
print(f"K_Ic = sqrt(E*G_F) = {math.sqrt(E * Gf):.1f} Pa^0.5")
print(f"Shape factor f(a/W=0.2) = {senb_handbook_shape_factor(0.2):.5f}")
print(f"LEFM peak load P_ref = {ref['P_LEFM_N']['value']:.1f} N")
print()

# ---------------------------------------------------------------------------
# Build the influence model
# ---------------------------------------------------------------------------
geom = SENBGeometry(
    depth=W,
    span=S,
    thickness=B,
    notch=a0,
    cut_fraction=0.9,
    young=E,
    poisson=nu,
)

# Penalty stiffness: k0 = factor * E / W
# Use k0 = 1000 * E / W (standard for influence method)
k0 = 1e3 * E / W

law = ExponentialSoftening(
    tensile_strength=ft,
    fracture_energy=Gf,
    initial_stiffness=k0,
)

# Build the influence model with Q4 elements
# nodes_y controls mesh density in the vertical direction
nodes_y = 48  # fine mesh for accuracy

model = build_influence_model(geom, law, nodes_y=nodes_y)

print(f"Model: {model.n_active} active cohesive nodes, {model.n_dof} DOFs")
print(f"Characteristic length check: l_ch = {model.characteristic_length:.5f} m")
print(f"Reciprocity error: {model.reciprocity_error():.2e}")
print()

# ---------------------------------------------------------------------------
# Run the CMOD-controlled simulation
# ---------------------------------------------------------------------------
n_steps = 60
t_start = time.time()

path = solve_cmod_control(model, n_steps=n_steps, max_iter=400, tol=1e-9)

t_elapsed = time.time() - t_start
print(f"Simulation completed in {t_elapsed:.1f} s")
print(f"Peak load: {path.peak_load:.2f} N")
print(f"Peak CMOD: {path.cmod[path.peak_index]:.6e} m")
print(f"Peak deflection: {path.deflection[path.peak_index]:.6e} m")
print(f"Peak process zone: {path.process_zone[path.peak_index]:.6e} m")
print(f"Total dissipated energy: {path.dissipated[-1]:.4f} J")
print()

# ---------------------------------------------------------------------------
# Compare with reference
# ---------------------------------------------------------------------------
P_ref = ref["P_LEFM_N"]["value"]
P_got = path.peak_load
rel_error = abs(P_got - P_ref) / abs(P_ref)

print(f"=== Verification ===")
print(f"Reference P_LEFM = {P_ref:.1f} N")
print(f"Simulated P_peak = {P_got:.2f} N")
print(f"Relative error   = {rel_error:.4%}")
print(f"Tolerance        = {tolerance['rel_tol']:.0%}")
print(f"PASS/FAIL        = {'PASS' if rel_error <= tolerance['rel_tol'] else 'FAIL'}")
print()

# Additional checks
K_Ic_ref = ref["K_Ic_Pa_sqrt"]["value"]
K_Ic_got = math.sqrt(E * Gf)
K_Ic_err = abs(K_Ic_got - K_Ic_ref) / K_Ic_ref
print(f"K_Ic reference   = {K_Ic_ref:.1f} Pa^0.5")
print(f"K_Ic computed    = {K_Ic_got:.1f} Pa^0.5")
print(f"K_Ic error       = {K_Ic_err:.6%}")
print()

f_aW_ref = ref["f_aW"]["value"]
f_aW_got = senb_handbook_shape_factor(0.2)
f_aW_err = abs(f_aW_got - f_aW_ref) / f_aW_ref
print(f"Shape factor ref = {f_aW_ref:.5f}")
print(f"Shape factor got = {f_aW_got:.5f}")
print(f"Shape factor err = {f_aW_err:.6%}")
print()

# Energy balance check
crack_area = B * (model.effective_cut - model.effective_notch)
Gf_backcalc = path.dissipated[-1] / crack_area
Gf_err = abs(Gf_backcalc - Gf) / Gf
print(f"Crack area       = {crack_area:.6e} m²")
print(f"G_F back-calc    = {Gf_backcalc:.4f} J/m²")
print(f"G_F error        = {Gf_err:.4%}")
print()

# ---------------------------------------------------------------------------
# Generate figures
# ---------------------------------------------------------------------------
fig_dir = os.path.join(CASE_DIR, "figures")
os.makedirs(fig_dir, exist_ok=True)

# Figure 1: Load-CMOD curve
fig1, ax1 = plt.subplots(1, 1, figsize=(8, 6))
ax1.plot(path.cmod * 1e3, path.load / 1e3, "b-", linewidth=2, label="FE simulation")
ax1.axvline(path.cmod[path.peak_index] * 1e3, color="r", linestyle="--", alpha=0.5,
            label=f"Peak at {path.cmod[path.peak_index]*1e3:.4f} mm")
ax1.axhline(P_ref / 1e3, color="g", linestyle="--", alpha=0.5,
            label=f"LEFM ref = {P_ref:.1f} N")
ax1.set_xlabel("CMOD (mm)", fontsize=12)
ax1.set_ylabel("Load (kN)", fontsize=12)
ax1.set_title(f"SENB Three-Point Bend (a/W={a0/W:.2f}, S/W={S/W:.1f})", fontsize=14)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig(os.path.join(fig_dir, "load_cmod.png"), dpi=150)
plt.close(fig1)
print(f"Figure saved: {os.path.join(fig_dir, 'load_cmod.png')}")

# Figure 2: Load-Deflection curve
fig2, ax2 = plt.subplots(1, 1, figsize=(8, 6))
ax2.plot(path.deflection * 1e3, path.load / 1e3, "b-", linewidth=2, label="FE simulation")
ax2.axvline(path.deflection[path.peak_index] * 1e3, color="r", linestyle="--", alpha=0.5,
            label=f"Peak at {path.deflection[path.peak_index]*1e3:.4f} mm")
ax2.axhline(P_ref / 1e3, color="g", linestyle="--", alpha=0.5,
            label=f"LEFM ref = {P_ref:.1f} N")
ax2.set_xlabel("Deflection (mm)", fontsize=12)
ax2.set_ylabel("Load (kN)", fontsize=12)
ax2.set_title(f"SENB Load-Deflection (a/W={a0/W:.2f})", fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig(os.path.join(fig_dir, "load_deflection.png"), dpi=150)
plt.close(fig2)
print(f"Figure saved: {os.path.join(fig_dir, 'load_deflection.png')}")

# Figure 3: Process zone evolution
fig3, ax3 = plt.subplots(1, 1, figsize=(8, 6))
ax3.plot(path.cmod * 1e3, path.process_zone * 1e3, "b-", linewidth=2)
ax3.axvline(path.cmod[path.peak_index] * 1e3, color="r", linestyle="--", alpha=0.5,
            label=f"Peak at step {path.peak_index}")
ax3.set_xlabel("CMOD (mm)", fontsize=12)
ax3.set_ylabel("Process zone length (mm)", fontsize=12)
ax3.set_title(f"Process Zone Evolution (a/W={a0/W:.2f})", fontsize=14)
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
fig3.tight_layout()
fig3.savefig(os.path.join(fig_dir, "process_zone.png"), dpi=150)
plt.close(fig3)
print(f"Figure saved: {os.path.join(fig_dir, 'process_zone.png')}")

# Figure 4: Energy balance
fig4, ax4 = plt.subplots(1, 1, figsize=(8, 6))
ax4.plot(path.cmod * 1e3, path.dissipated, "b-", linewidth=2, label="Dissipated energy")
ax4.axhline(Gf * crack_area, color="g", linestyle="--", alpha=0.5,
            label=f"Total G_F * A = {Gf * crack_area:.4f} J")
ax4.set_xlabel("CMOD (mm)", fontsize=12)
ax4.set_ylabel("Energy (J)", fontsize=12)
ax4.set_title(f"Energy Dissipation (a/W={a0/W:.2f})", fontsize=14)
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)
fig4.tight_layout()
fig4.savefig(os.path.join(fig_dir, "energy_balance.png"), dpi=150)
plt.close(fig4)
print(f"Figure saved: {os.path.join(fig_dir, 'energy_balance.png')}")

# ---------------------------------------------------------------------------
# Write verdict.json
# ---------------------------------------------------------------------------
verdict = {
    "mission_id": "m28949",
    "round": 1,
    "verdict": "PASS" if rel_error <= tolerance["rel_tol"] else "FAIL",
    "ref": {
        "K_Ic_Pa_sqrt": ref["K_Ic_Pa_sqrt"]["value"],
        "P_LEFM_N": ref["P_LEFM_N"]["value"],
        "f_aW": ref["f_aW"]["value"]
    },
    "got": {
        "K_Ic_Pa_sqrt": K_Ic_got,
        "P_peak_N": P_got,
        "f_aW": f_aW_got,
        "Gf_backcalc_J_m2": Gf_backcalc,
        "crack_area_m2": crack_area,
        "nodes_y": nodes_y,
        "n_active": model.n_active,
        "n_dof": model.n_dof,
        "reciprocity_error": model.reciprocity_error(),
        "l_ch_m": model.characteristic_length,
        "simulation_time_s": t_elapsed
    },
    "rel_error": {
        "K_Ic": K_Ic_err,
        "P_LEFM": rel_error,
        "f_aW": f_aW_err,
        "Gf": Gf_err
    },
    "tolerance": {
        "rel_tol": tolerance["rel_tol"],
        "quantity": "LEFM_peak_load_P"
    },
    "repro_cmd": f"cd {CASE_DIR} && python run.py",
    "artifacts": [
        "figures/load_cmod.png",
        "figures/load_deflection.png",
        "figures/process_zone.png",
        "figures/energy_balance.png"
    ],
    "notes": (
        f"SENB three-point bend benchmark with a/W={a0/W:.2f}, S/W={S/W:.1f}. "
        f"Q4 plane-stress half-model with {nodes_y} nodes in y-direction. "
        f"Exponential softening law with k0={k0:.2e} Pa/m. "
        f"Peak load {P_got:.2f} N vs LEFM reference {P_ref:.1f} N, "
        f"relative error {rel_error:.4%}. "
        f"Energy balance: G_F back-calculation error {Gf_err:.4%}. "
        f"Reciprocity error: {model.reciprocity_error():.2e}."
    )
}

verdict_path = os.path.join(CASE_DIR, "verdict.json")
with open(verdict_path, "w") as f:
    json.dump(verdict, f, indent=2)
print(f"Verdict written to: {verdict_path}")

# Print summary
print()
print("=" * 60)
print(f"VERDICT: {verdict['verdict']}")
print(f"Peak load error: {rel_error:.4%} (tolerance: {tolerance['rel_tol']:.0%})")
print("=" * 60)

# Exit with appropriate code
sys.exit(0 if verdict["verdict"] == "PASS" else 1)
