#!/usr/bin/env python3
"""Benchmark runner for FEM-ICE-PLATE-FLEXURAL.

Runs the ice plate flexural limit load case on 4 meshes and compares
the FE first-crack load against the Nevel/Westergaard analytical reference.

Reference values (Nevel/Westergaard, a=0.5l):
  P_f = 66459.0 N
  M_c = 9000.0 N.m
  m_hat = 0.13542 N.m/N

Tolerance: 5% relative error.
"""
import sys
import os
import json
import math
import numpy as np

# Add the source directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tensorfem.ice_plate_flexural_limit import first_crack_load

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Physical parameters (from benchmark spec)
nu = 0.3
h = 0.3  # m
E = 7.0e9  # Pa
rho_w = 1025.0  # kg/m^3
g = 9.81  # m/s^2
k = rho_w * g  # N/m^3
sigma_f = 600000.0  # Pa (flexural strength)

# Derived parameters
D = E * h**3 / (12.0 * (1.0 - nu**2))
l = (D / k)**0.25  # characteristic length
a = 0.5 * l  # patch radius

# Reference values (Nevel/Westergaard)
# m_hat = (1+nu)/(4*pi) * (ln(l/a) + 0.6159)
m_hat_ref = (1.0 + nu) / (4.0 * math.pi) * (math.log(l / a) + 0.6159)
P_f_ref = sigma_f * h**2 / (6.0 * m_hat_ref)
M_c_ref = sigma_f * h**2 / 6.0  # centre moment at first crack

# Meshes to test (cells per side)
meshes = [20, 40, 80, 160]

# Solver parameters
beta = 5.0  # grading factor
half_width_in_lengths = 20.0  # domain size in characteristic lengths
subcells = 8  # sub-cell quadrature for patch load

# ---------------------------------------------------------------------------
# Run benchmark
# ---------------------------------------------------------------------------

results = []
for cells in meshes:
    print(f"Running mesh: {cells}x{cells} cells...")
    res = first_crack_load(
        patch_radius=a,
        flexural_strength=sigma_f,
        young=E,
        poisson=nu,
        thickness=h,
        foundation=k,
        cells=cells,
        beta=beta,
        half_width_in_lengths=half_width_in_lengths,
        subcells=subcells,
    )
    results.append({
        "cells": cells,
        "P_fem": res["first_crack_load_fem"],
        "P_ref": P_f_ref,
        "rel_error": abs(res["first_crack_load_fem"] - P_f_ref) / P_f_ref,
        "M_c_fem": res["first_crack_load_fem"] * res["m_hat_fem"],
        "M_c_ref": M_c_ref,
        "M_c_rel_error": abs(res["first_crack_load_fem"] * res["m_hat_fem"] - M_c_ref) / M_c_ref,
        "m_hat_fem": res["m_hat_fem"],
        "m_hat_ref": m_hat_ref,
        "m_hat_rel_error": abs(res["m_hat_fem"] - m_hat_ref) / m_hat_ref,
        "error_vs_kelvin": res["error_vs_kelvin"],
        "error_vs_nevel": res["error_vs_nevel"],
    })
    print(f"  P_fem = {res['first_crack_load_fem']:.2f} N, rel_error = {res['error_vs_nevel']*100:.2f}%")

# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------

tolerance = 0.05  # 5%
max_rel_error = max(r["rel_error"] for r in results)
verdict = "PASS" if max_rel_error <= tolerance else "FAIL"

# Find the finest mesh result
finest = results[-1]

verdict_json = {
    "mission_id": "m28948",
    "round": 1,
    "verdict": verdict,
    "ref": {
        "first_crack_load_Pf": P_f_ref,
        "centre_moment_at_Pf": M_c_ref,
        "moment_per_unit_load_mhat": m_hat_ref,
        "source": "Nevel/Westergaard closed form, a=0.5l"
    },
    "got": {
        "first_crack_load_Pf_fem": finest["P_fem"],
        "centre_moment_at_Pf_fem": finest["M_c_fem"],
        "moment_per_unit_load_mhat_fem": finest["m_hat_fem"],
        "mesh_cells": finest["cells"]
    },
    "rel_error": {
        "first_crack_load_Pf": finest["rel_error"],
        "centre_moment_at_Pf": finest["M_c_rel_error"],
        "moment_per_unit_load_mhat": finest["m_hat_rel_error"]
    },
    "tolerance": {
        "rel_tol": tolerance,
        "quantity": "first_crack_load_Pf"
    },
    "convergence": [
        {
            "cells": r["cells"],
            "P_fem": r["P_fem"],
            "rel_error": r["rel_error"]
        }
        for r in results
    ],
    "repro_cmd": "python benchmarks/FEM-ICE-PLATE-FLEXURAL/run.py",
    "artifacts": [
        "benchmarks/FEM-ICE-PLATE-FLEXURAL/verdict.json",
        "benchmarks/FEM-ICE-PLATE-FLEXURAL/results.json"
    ],
    "notes": f"Max relative error {max_rel_error*100:.2f}% vs {tolerance*100:.0f}% tolerance. {'PASS' if verdict == 'PASS' else 'FAIL'}."
}

# Save results
with open("benchmarks/FEM-ICE-PLATE-FLEXURAL/results.json", "w") as f:
    json.dump(results, f, indent=2)

with open("benchmarks/FEM-ICE-PLATE-FLEXURAL/verdict.json", "w") as f:
    json.dump(verdict_json, f, indent=2)

print(f"\nVerdict: {verdict}")
print(f"Max rel error: {max_rel_error*100:.2f}%")
print(f"Results saved to benchmarks/FEM-ICE-PLATE-FLEXURAL/")
