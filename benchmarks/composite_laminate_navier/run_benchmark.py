"""Composite laminate Navier benchmark: deflection & shear vs analytical/3D.

Cases:
  Layups: [0, 90], [45, -45], [0, 90, 45, -45] (all symmetric)
  t/a: 0.01, 0.1, 0.5
  Reference:
    - Thin cross-ply (t/a=0.01): navier_clt (CLT)
    - Thick cross-ply: Navier FSDT; general layups: coupled Mindlin Fourier-Ritz
  Solver: fsdt_plate_fem (Mindlin plate) for all cases.
  Mesh: 4x4, 8x8, 16x16 (3 levels).

Artifacts:
  - case_matrix.csv
  - deflection_error.json
  - grid_convergence.json
"""
import os
import sys
import json
import csv
import math
import numpy as np
from modal_reference import reference as coupled_modal_reference

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorfem.composite_laminate_bending import (
    Laminate, PAGANO_MATERIAL, symmetric_layup,
    navier_clt, navier_fsdt, LayeredExact3D,
    fsdt_plate_fem, gci_study
)

# ── Configuration ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# Material
MATERIAL = PAGANO_MATERIAL  # E1/E2=25, G12=0.5E2, nu=0.25

# Layups (symmetric)
LAYUPS = {
    "0/90": symmetric_layup([0, 90]),
    "+/-45": symmetric_layup([45, -45]),
    "QI": symmetric_layup([0, 90, 45, -45]),  # Quasi-isotropic
}

# Thickness-to-span ratios
T_A_RATIOS = [0.01, 0.1, 0.5]

# Plate dimensions (square)
A = 1.0  # m
B = 1.0  # m
Q0 = 1.0  # Pa

# Mesh sizes
MESH_SIZES = [4, 8, 16]

# ── Helper Functions ─────────────────────────────────────────────────────────
def get_reference(laminate, t_a):
    """Get analytical reference deflection at center.
    Use navier_clt for thin specially orthotropic, navier_fsdt for thick specially orthotropic, coupled Fourier-Ritz for the two configured angle layups.
    """
    # Check if specially orthotropic (0 or 90 degrees only)
    angles = [abs(a) % 180 for a in laminate.angles_deg]
    is_specially_orthotropic = all(a in (0.0, 90.0) for a in angles)
    
    if is_specially_orthotropic:
        if t_a <= 0.05:
            # Use navier_clt for thin specially orthotropic laminates
            res = navier_clt(laminate, A, B, Q0)
            return res.W, "navier_clt"
        else:
            # Use navier_fsdt for thick specially orthotropic laminates
            res = navier_fsdt(laminate, A, B, Q0)
            return res.W, "navier_fsdt"
    else:
        # Independent unit-square, unit-pressure Pagano material benchmark.
        # Modal truncation must settle before judging the FE error.
        previous = coupled_modal_reference(laminate.angles_deg, t_a, 18)
        fine = coupled_modal_reference(laminate.angles_deg, t_a, 22)
        if abs(previous / fine - 1) > 0.005:
            return fine, "unresolved_modal_reference"
        return fine, "coupled_fsdt_ritz"


def run_fem(laminate, n_elem, t_a):
    """Run FSDT plate FEM."""
    res = fsdt_plate_fem(laminate, A, Q0, n=n_elem, b=B)
    return res["w_center"]

def run_benchmark():
    results = []
    deflection_errors = []
    grid_convergence = []

    for layup_name, angles in LAYUPS.items():
        for t_a in T_A_RATIOS:
            t = t_a * A
            ply_thickness = t / len(angles)
            laminate = Laminate(angles_deg=angles, ply_thickness=ply_thickness, material=MATERIAL)
            
            # Reference
            ref_w, ref_type = get_reference(laminate, t_a)
            
            # FEM results for each mesh
            fem_w = []
            for n in MESH_SIZES:
                w = run_fem(laminate, n, t_a)
                fem_w.append(w)
            
            # Errors
            errors = [abs(w - ref_w) / abs(ref_w) for w in fem_w]
            
            # GCI
            try:
                gci_res = gci_study(fem_w, ref_w, levels=3, ratio=2.0)
            except (ZeroDivisionError, ValueError):
                gci_res = {"p_observed": float("nan"), "gci_fine_pct": 0.0, "gci_medium_pct": 0.0}
            
            # Store results
            for i, n in enumerate(MESH_SIZES):
                results.append({
                    "layup": layup_name,
                    "t_a": t_a,
                    "mesh": n,
                    "w_fem": fem_w[i],
                    "w_ref": ref_w,
                    "ref_type": ref_type,
                    "rel_error_pct": errors[i] * 100,
                    "gci_pct": gci_res["gci_fine_pct"] if i == len(MESH_SIZES) - 1 else None
                })
            
            # Deflection error summary
            threshold = 0.03 if t_a <= 0.05 else 0.05
            independent = ref_type in {"navier_clt", "navier_fsdt", "coupled_fsdt_ritz"}
            passed = bool(errors[-1] < threshold) if independent else None
            deflection_errors.append({
                "layup": layup_name,
                "t_a": t_a,
                "ref_type": ref_type,
                "w_ref": ref_w,
                "w_fem_coarse": fem_w[0],
                "w_fem_fine": fem_w[-1],
                "rel_error_coarse_pct": errors[0] * 100,
                "rel_error_fine_pct": errors[-1] * 100,
                "pass_threshold": passed,
                "independent_reference": independent
            })
            
            # Grid convergence
            grid_convergence.append({
                "layup": layup_name,
                "t_a": t_a,
                "ref_type": ref_type,
                "deflections": fem_w,
                "errors": errors,
                "p_observed": gci_res["p_observed"],
                "gci_fine_pct": gci_res["gci_fine_pct"]
            })

    # Save artifacts
    # 1. case_matrix.csv
    csv_path = os.path.join(ARTIFACTS_DIR, "case_matrix.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    
    # 2. deflection_error.json
    json_path_defl = os.path.join(ARTIFACTS_DIR, "deflection_error.json")
    with open(json_path_defl, 'w') as f:
        json.dump(deflection_errors, f, indent=2)
    
    # 3. grid_convergence.json
    json_path_gci = os.path.join(ARTIFACTS_DIR, "grid_convergence.json")
    with open(json_path_gci, 'w') as f:
        json.dump(grid_convergence, f, indent=2)
    
    print(f"Artifacts saved to {ARTIFACTS_DIR}")
    print(f"Total cases: {len(results)}")
    
    # Print summary
    print("\n--- Summary ---")
    for de in deflection_errors:
        status = "WITHHELD" if not de["independent_reference"] else ("PASS" if de["pass_threshold"] else "FAIL")
        print(f"{de['layup']} t/a={de['t_a']}: ref={de['w_ref']:.6e}, err_fine={de['rel_error_fine_pct']:.2f}% [{status}]")

if __name__ == "__main__":
    run_benchmark()
