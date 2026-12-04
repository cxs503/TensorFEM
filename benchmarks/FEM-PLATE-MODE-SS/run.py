#!/usr/bin/env python3
"""Benchmark: Simply-supported square plate first natural frequency vs Navier closed form.

Case: FEM-PLATE-MODE-SS
Physics: Square plate, all edges simply supported, free vibration.
Reference: Navier double-sine closed form (Leissa 1969).

Run:
    PYTHONPATH=src python3 benchmarks/FEM-PLATE-MODE-SS/run.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorfem.plate_vibration import (
    kirchhoff_angular_frequency,
    solve_plate_vibration,
)

# ── Parameters (from case.json) ────────────────────────────────────────
NU = 0.3
A_M = 1.0
B_M = 1.0
H_M = 0.01
E_PA = 210_000_000_000.0
RHO_KG_M3 = 7800.0
MESH_X = 40
MESH_Y = 40
SHEAR_TREATMENT = "mitc"
BOUNDARY = "simple"
REL_TOL = 0.02

# ── Derived quantities ─────────────────────────────────────────────────
D_NM = E_PA * H_M**3 / (12.0 * (1.0 - NU**2))

# ── Reference (Navier closed form) ─────────────────────────────────────
omega_ref = kirchhoff_angular_frequency(
    length=A_M, width=B_M,
    density=RHO_KG_M3, young=E_PA, poisson=NU, thickness=H_M,
    half_waves_x=1, half_waves_y=1,
)
f_ref = omega_ref / (2.0 * math.pi)

print(f"Reference (Navier):")
print(f"  omega_11 = {omega_ref:.6f} rad/s")
print(f"  f_11     = {f_ref:.6f} Hz")
print(f"  D        = {D_NM:.6f} N.m")
print()

# ── Solve ──────────────────────────────────────────────────────────────
print(f"Solving {MESH_X}x{MESH_Y} Q4-Mindlin MITC4, {BOUNDARY} boundary ...")
result = solve_plate_vibration(
    MESH_X, MESH_Y,
    modes=1,
    young=E_PA, poisson=NU,
    density=RHO_KG_M3, thickness=H_M,
    boundary=BOUNDARY,
    shear_treatment=SHEAR_TREATMENT,
)

omega_got = float(result.angular_frequencies[0])
f_got = float(result.frequencies_hz[0])

print(f"FE result:")
print(f"  omega_11 = {omega_got:.6f} rad/s")
print(f"  f_11     = {f_got:.6f} Hz")
print()

# ── Error analysis ─────────────────────────────────────────────────────
rel_err_omega = abs(omega_got - omega_ref) / abs(omega_ref)
rel_err_f = abs(f_got - f_ref) / abs(f_ref)

print(f"Relative errors:")
print(f"  omega_11: {rel_err_omega*100:.6f}%  (tol={REL_TOL*100:.1f}%)  {'PASS' if rel_err_omega <= REL_TOL else 'FAIL'}")
print(f"  f_11:     {rel_err_f*100:.6f}%  (tol={REL_TOL*100:.1f}%)  {'PASS' if rel_err_f <= REL_TOL else 'FAIL'}")
print()

# ── Write results.json ─────────────────────────────────────────────────
OUT_DIR = Path(__file__).resolve().parent / "artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

results = {
    "mission_id": "m29915",
    "case_code": "FEM-PLATE-MODE-SS",
    "reference": {
        "omega_11": {
            "unit": "rad/s",
            "value": round(omega_ref, 6),
            "source": "Navier double-sine closed form; Leissa (1969)",
        },
        "f_11": {
            "unit": "Hz",
            "value": round(f_ref, 6),
            "source": "f_11 = omega_11 / (2*pi)",
        },
    },
    "computed": {
        "omega_11": {
            "unit": "rad/s",
            "value": round(omega_got, 6),
            "solver": "tensorfem.plate_vibration.solve_plate_vibration",
            "mesh": f"{MESH_X}x{MESH_Y}",
            "element": "Q4 Mindlin MITC4",
            "shear_treatment": SHEAR_TREATMENT,
            "boundary": BOUNDARY,
            "mass_type": "consistent (with rotary inertia)",
        },
        "f_11": {
            "unit": "Hz",
            "value": round(f_got, 6),
        },
    },
    "errors": {
        "omega_11": {
            "unit": "ratio",
            "relative_error": round(rel_err_omega, 10),
            "relative_error_pct": round(rel_err_omega * 100, 6),
        },
        "f_11": {
            "unit": "ratio",
            "relative_error": round(rel_err_f, 10),
            "relative_error_pct": round(rel_err_f * 100, 6),
        },
    },
    "tolerance": {
        "rel_tol": REL_TOL,
        "quantity": "omega_11",
    },
    "verdict": "PASS" if rel_err_omega <= REL_TOL else "FAIL",
    "params": {
        "nu": NU,
        "a_m": A_M,
        "b_m": B_M,
        "h_m": H_M,
        "D_Nm": round(D_NM, 6),
        "E_Pa": E_PA,
        "rho_kg_m3": RHO_KG_M3,
        "mesh": f"{MESH_X}x{MESH_Y}",
        "shear_treatment": SHEAR_TREATMENT,
        "boundary": BOUNDARY,
    },
}

results_path = OUT_DIR / "results.json"
results_path.write_text(json.dumps(results, indent=2))
print(f"Results written to: {results_path.relative_to(Path(__file__).resolve().parents[1])}")

# ── Write verdict.json ─────────────────────────────────────────────────
verdict = {
    "mission_id": "m29915",
    "round": 1,
    "verdict": results["verdict"],
    "ref": {
        "omega_11": {
            "unit": "rad/s",
            "value": round(omega_ref, 6),
            "source": "Navier solution; Leissa, 'Vibration of Plates and Shells' (1969): omega_11 = pi^2 * sqrt(D/(rho*h)) * ((1/a)^2 + (1/b)^2) for a square",
            "locator": "src/tensorfem/plate_vibration.py:kirchhoff_angular_frequency",
            "quantity": "omega_11",
        },
        "f_11": {
            "unit": "Hz",
            "value": round(f_ref, 6),
            "source": "f_11 = omega_11 / (2*pi)",
            "locator": "benchmarks/FEM-PLATE-MODE-SS/run.py",
            "quantity": "f_11",
        },
    },
    "got": {
        "omega_11": {
            "unit": "rad/s",
            "value": round(omega_got, 6),
            "solver": "tensorfem.plate_vibration.solve_plate_vibration",
            "mesh": f"{MESH_X}x{MESH_Y}",
            "element": "Q4 Mindlin MITC4",
            "shear_treatment": SHEAR_TREATMENT,
            "boundary": BOUNDARY,
            "mass_type": "consistent (with rotary inertia)",
        },
        "f_11": {
            "unit": "Hz",
            "value": round(f_got, 6),
        },
    },
    "rel_error": {
        "omega_11": {
            "unit": "ratio",
            "value": round(rel_err_omega, 10),
            "pct": round(rel_err_omega * 100, 6),
        },
        "f_11": {
            "unit": "ratio",
            "value": round(rel_err_f, 10),
            "pct": round(rel_err_f * 100, 6),
        },
    },
    "tolerance": {
        "rel_tol": REL_TOL,
        "quantity": "omega_11",
    },
    "repro_cmd": "PYTHONPATH=src python3 benchmarks/FEM-PLATE-MODE-SS/run.py",
    "artifacts": [
        str(p.relative_to(Path(__file__).resolve().parents[1]))
        for p in OUT_DIR.glob("*")
    ],
    "notes": (
        f"Q4 Mindlin MITC4 plate, {MESH_X}x{MESH_Y} mesh, simply-supported (w=0 on all edges). "
        f"Consistent mass matrix with rotary inertia block. "
        f"Navier closed form: omega_11 = pi^2*sqrt(D/(rho*h))*((1/a)^2+(1/b)^2). "
        f"D = E*h^3/(12*(1-nu^2)) = {D_NM:.6f} N.m. "
        f"Mesh-independent reference (analytical), so FE error is purely discretisation error."
    ),
}

verdict_path = Path(__file__).resolve().parent / "verdict.json"
verdict_path.write_text(json.dumps(verdict, indent=2))
print(f"Verdict written to: {verdict_path.relative_to(Path(__file__).resolve().parents[1])}")

# ── Summary ────────────────────────────────────────────────────────────
print()
print(f"{'='*60}")
print(f"VERDICT: {results['verdict']}")
print(f"{'='*60}")
print(f"  omega_11: got={omega_got:.6f} vs ref={omega_ref:.6f} rad/s  err={rel_err_omega*100:.4f}%")
print(f"  f_11:     got={f_got:.6f} vs ref={f_ref:.6f} Hz         err={rel_err_f*100:.4f}%")
print(f"  tolerance: {REL_TOL*100:.1f}%")
print(f"{'='*60}")

sys.exit(0 if results["verdict"] == "PASS" else 1)
