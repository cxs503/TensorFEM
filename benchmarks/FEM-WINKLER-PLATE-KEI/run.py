#!/usr/bin/env python3
"""Benchmark: Infinite Mindlin plate on Winkler foundation vs Hetenyi kei closed form.

Runs a quarter-symmetry Q4 Mindlin plate on graded mesh, compares centre deflection
with the Hetenyi closed-form w(0) = P/(8*sqrt(D*k)).

Usage:
    PYTHONPATH=src:benchmarks/verified python benchmarks/FEM-WINKLER-PLATE-KEI/run.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorfem.foundation_plate_bending import (
    assemble_plate_foundation_system,
    graded_square_mesh,
    plate_rigidity,
    solve_assembled_system,
    winkler_characteristic_length,
)
from tensorfem.hetenyi_reference import kelvin_kei

# ---------------------------------------------------------------------------
# Case parameters (from case.json)
# ---------------------------------------------------------------------------
CASE = {
    "nu": 0.3,
    "P_N": 10000.0,
    "h_m": 0.15,
    "E_Pa": 3.0e9,
    "k_N_m3": 10055.25,
    "domain_in_lengths": 20,
    "mesh_sizes": [20, 30, 40, 60],
    "beta": 4.0,
    "shear_treatment": "mitc",
}

# ---------------------------------------------------------------------------
# Reference values (verified independently)
# ---------------------------------------------------------------------------

def compute_reference_values() -> dict:
    """Compute and verify all reference values."""
    E = CASE["E_Pa"]
    h = CASE["h_m"]
    nu = CASE["nu"]
    k = CASE["k_N_m3"]
    P = CASE["P_N"]

    D = plate_rigidity(E, nu, h)
    l = winkler_characteristic_length(D, k)
    w0_ref = P / (8.0 * math.sqrt(D * k))

    return {
        "D": D,
        "l": l,
        "w0_ref": w0_ref,
    }


def kelvin_kei_center_deflection(P: float, D: float, k: float) -> float:
    """Via kei(0) = -pi/4: w(0) = -(P/(2*pi*k*l^2))*kei(0) = P/(8*sqrt(D*k))."""
    l = (D / k) ** 0.25
    xi = torch.tensor(0.0, dtype=torch.float64)
    kei0 = kelvin_kei(xi)
    w0 = -(P / (2.0 * math.pi * k * l * l)) * float(kei0)
    return w0


# ---------------------------------------------------------------------------
# FE solver
# ---------------------------------------------------------------------------

def run_fem_mesh(n: int, case: dict, ref: dict) -> dict:
    """Run one mesh size and return results."""
    P = case["P_N"]
    E = case["E_Pa"]
    nu = case["nu"]
    h = case["h_m"]
    k = case["k_N_m3"]
    beta = case["beta"]
    half_width_in_lengths = case["domain_in_lengths"]
    shear_treatment = case["shear_treatment"]

    D = ref["D"]
    l = ref["l"]

    # Build graded mesh
    length = half_width_in_lengths * l
    nodes, elements = graded_square_mesh(n, length, beta)

    # Assemble system
    system = assemble_plate_foundation_system(
        nodes, elements,
        young=E, poisson=nu, thickness=h,
        winkler=k, pasternak=0.0,
        shear_treatment=shear_treatment,
        pressure=0.0,
        nodal_loads={0: 0.25 * P},  # quarter load at symmetry corner
    )

    # Apply symmetry BCs: theta_x=0 on x=0, theta_y=0 on y=0
    tol = 1e-9 * length
    on_x0 = nodes[:, 0].abs() <= tol
    on_y0 = nodes[:, 1].abs() <= tol
    fixed = torch.cat((
        3 * torch.nonzero(on_x0, as_tuple=False).flatten() + 1,  # theta_x
        3 * torch.nonzero(on_y0, as_tuple=False).flatten() + 2,  # theta_y
    )).unique()

    u = solve_assembled_system(system, fixed, dense_limit=4000)

    # Extract centre deflection (node 0 is at origin)
    w0_fem = float(u[0])  # w at node 0 (first dof)

    # Foundation reaction via sparse assembly
    conn = elements.reshape(-1, 4)
    xy = nodes[conn]
    from tensorfem.foundation_plate_bending import batched_plate_foundation_element_stiffness
    ke = batched_plate_foundation_element_stiffness(
        xy, E, nu, h,
        winkler=k, pasternak=0.0, shear_treatment=shear_treatment,
    )
    # Foundation part is in ke[:, 0::3, 0::3]
    ke_f = ke[:, 0::3, 0::3]  # (ne, 4, 4)
    dofs = torch.stack((3 * conn, 3 * conn + 1, 3 * conn + 2), dim=2).reshape(-1, 12)
    # Build sparse Kw
    nnodes = nodes.shape[0]
    Kw = torch.zeros((nnodes, nnodes), dtype=torch.float64)
    for e in range(ke_f.shape[0]):
        for ii in range(4):
            for jj in range(4):
                ni = conn[e, ii]
                nj = conn[e, jj]
                Kw[ni, nj] += ke_f[e, ii, jj]
    u_w = u[0::3]  # w dofs only
    R_w = Kw @ u_w
    foundation_reaction = float(R_w.sum())

    return {
        "n": n,
        "n_elements": int(elements.shape[0]),
        "ndof": int(system[4]),
        "w0_fem": w0_fem,
        "w0_ref": ref["w0_ref"],
        "rel_error": abs(w0_fem - ref["w0_ref"]) / abs(ref["w0_ref"]),
        "foundation_reaction": foundation_reaction,
        "applied_load": 0.25 * P,
        "equilibrium_error": abs(foundation_reaction - 0.25 * P) / abs(0.25 * P),
        "domain_half_width": length,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Benchmark: FEM-WINKLER-PLATE-KEI")
    print("Infinite Mindlin plate on Winkler foundation vs Hetenyi kei")
    print("=" * 70)

    # Compute reference values
    ref = compute_reference_values()
    print(f"\nReference values:")
    print(f"  D (flexural rigidity) = {ref['D']:.1f} N.m")
    print(f"  l (characteristic length) = {ref['l']:.5f} m")
    print(f"  w0_ref (centre deflection) = {ref['w0_ref']:.8f} m")

    # Cross-check: kelvin_kei
    w0_kei = kelvin_kei_center_deflection(CASE["P_N"], ref["D"], CASE["k_N_m3"])
    print(f"\nCross-check:")
    print(f"  Kelvin kei w(0) = {w0_kei:.8f} m")
    print(f"  Match with Hetenyi: {abs(w0_kei - ref['w0_ref']) < 1e-12}")

    # Run FE meshes
    tol = 0.05  # 5% tolerance
    results = []
    all_pass = True

    print(f"\nFE results (tolerance = {tol*100:.0f}%):")
    print(f"{'Mesh n':>8} {'N_elem':>8} {'NDOF':>8} {'w0_fem':>12} {'w0_ref':>12} {'rel_err':>10} {'PASS':>6}")
    print("-" * 70)

    for n in CASE["mesh_sizes"]:
        r = run_fem_mesh(n, CASE, ref)
        results.append(r)
        status = "PASS" if r["rel_error"] <= tol else "FAIL"
        if r["rel_error"] > tol:
            all_pass = False
        print(f"{n:>8} {r['n_elements']:>8} {r['ndof']:>8} "
              f"{r['w0_fem']:>12.8f} {r['w0_ref']:>12.8f} "
              f"{r['rel_error']:>10.4%} {status:>6}")

    # Equilibrium check on finest mesh
    finest = results[-1]
    print(f"\nEquilibrium check (finest mesh n={finest['n']}):")
    print(f"  Applied load (quarter) = {finest['applied_load']:.2f} N")
    print(f"  Foundation reaction = {finest['foundation_reaction']:.2f} N")
    print(f"  Equilibrium error = {finest['equilibrium_error']:.2e}")

    # Overall verdict
    verdict = "PASS" if all_pass else "FAIL"
    print(f"\n{'='*70}")
    print(f"VERDICT: {verdict}")
    print(f"{'='*70}")

    # Write results JSON
    out_dir = Path(__file__).parent
    results_path = out_dir / "results.json"
    output = {
        "mission_id": "m28947",
        "benchmark_code": "FEM-WINKLER-PLATE-KEI",
        "round": 1,
        "verdict": verdict,
        "reference": {
            "centre_deflection_w0": {
                "unit": "m",
                "value": ref["w0_ref"],
                "source": "Hetenyi (1946) Beams on Elastic Foundation: w(0)=P/(8*sqrt(D*k))"
            },
            "characteristic_length_l": {
                "unit": "m",
                "value": ref["l"],
                "source": "l=(D/k)^(1/4), D=E*h^3/(12*(1-nu^2))"
            },
            "flexural_rigidity_D": {
                "unit": "N.m",
                "value": ref["D"],
                "source": "D=E*h^3/(12*(1-nu^2))"
            }
        },
        "got": {
            "centre_deflection_w0": {
                "unit": "m",
                "values": {str(r["n"]): r["w0_fem"] for r in results}
            }
        },
        "rel_error": {
            "centre_deflection_w0": {
                "unit": "ratio",
                "values": {str(r["n"]): r["rel_error"] for r in results}
            }
        },
        "tolerance": {
            "rel_tol": tol,
            "quantity": "centre_deflection_w0"
        },
        "mesh_results": results,
        "repro_cmd": "PYTHONPATH=src:benchmarks/verified python benchmarks/FEM-WINKLER-PLATE-KEI/run.py",
        "artifacts": ["results.json"],
        "notes": f"Quarter-symmetry Q4 Mindlin plate, {CASE['shear_treatment']} shear, "
                 f"graded mesh on [0,{CASE['domain_in_lengths']*ref['l']:.2f}]^2, "
                 f"domain = {CASE['domain_in_lengths']} characteristic lengths."
    }

    with open(results_path, "w") as fp:
        json.dump(output, fp, indent=2)
    print(f"\nResults written to {results_path}")

    # Write verdict.json (overwrite any old file)
    verdict_path = out_dir / "verdict.json"
    verdict_output = {
        "mission_id": "m28947",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "centre_deflection_w0": {
                "unit": "m",
                "value": ref["w0_ref"],
                "source": "Hetenyi (1946) Beams on Elastic Foundation: w(0)=P/(8*sqrt(D*k))"
            },
            "characteristic_length_l": {
                "unit": "m",
                "value": ref["l"],
                "source": "l=(D/k)^(1/4), D=E*h^3/(12*(1-nu^2))"
            },
            "flexural_rigidity_D": {
                "unit": "N.m",
                "value": ref["D"],
                "source": "D=E*h^3/(12*(1-nu^2))"
            }
        },
        "got": {
            "centre_deflection_w0": {
                "unit": "m",
                "values": {str(r["n"]): r["w0_fem"] for r in results}
            }
        },
        "rel_error": {
            "centre_deflection_w0": {
                "unit": "ratio",
                "values": {str(r["n"]): r["rel_error"] for r in results}
            }
        },
        "tolerance": {
            "rel_tol": tol,
            "quantity": "centre_deflection_w0"
        },
        "repro_cmd": "PYTHONPATH=src:benchmarks/verified python benchmarks/FEM-WINKLER-PLATE-KEI/run.py",
        "artifacts": ["results.json"],
        "notes": f"Quarter-symmetry Q4 Mindlin plate, {CASE['shear_treatment']} shear, "
                 f"graded mesh on [0,{CASE['domain_in_lengths']*ref['l']:.2f}]^2, "
                 f"domain = {CASE['domain_in_lengths']} characteristic lengths. "
                 f"Equilibrium error (finest): {finest['equilibrium_error']:.2e}."
    }

    with open(verdict_path, "w") as fp:
        json.dump(verdict_output, fp, indent=2)
    print(f"Verdict written to {verdict_path}")

    return verdict


if __name__ == "__main__":
    verdict = main()
    sys.exit(0 if verdict == "PASS" else 1)
