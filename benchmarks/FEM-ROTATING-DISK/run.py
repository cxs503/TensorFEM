"""Benchmark: FEM-ROTATING-DISK (one-click reproduction).

Rotating annular disk under centrifugal body force vs the Timoshenko &
Goodier (3rd ed., Sec. 32) closed form.  First body-force (volume-load)
correctness case in the registry.

What this script does
---------------------
1. Loads case.json (single source of truth for parameters and references).
2. Runs the HEX8 quarter-annulus ladder (8,4,1)/(16,8,2)/(32,16,2)/(64,32,2)
   on the merged solid path (tensorfem.rotating_disk.rotating_disk_run):
   free rims, symmetry-only Dirichlet, consistent centrifugal nodal loads
   from an independent trilinear Gauss quadrature.
3. Extracts the three gate quantities from the *finest* mesh:
     sigma_theta_peak_bore -- max centroid hoop stress (the exact peak sits
                              on the bore, half an element inside, so the
                              centroid max is a convergent lower bound);
     sigma_theta_mid       -- centroid hoop stress, angular-averaged per
                              radius, linearly interpolated to r = 0.75 m;
     u_r_mid               -- FEM nodal radial displacement on the node ring
                              r = 0.75 m (an exact node ring on the 64-radial
                              mesh), u_r = (u_x*x + u_y*y)/r.
4. Writes results.json, verdict.json and three figures into --out.

Gate: rel_error = |got - ref| / |ref| <= 0.03 for ALL three quantities.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from tensorfem.rotating_disk import RotatingDisk, rotating_disk_run  # noqa: E402

LADDER = ((8, 4, 1), (16, 8, 2), (32, 16, 2), (64, 32, 2))
R_MID = 0.75
REL_TOL = 0.03


def build_disk(case: dict) -> RotatingDisk:
    p = case["params"]
    return RotatingDisk(
        outer=p["outer_radius_m"],
        inner=p["inner_radius_m"],
        young_modulus=p["E_Pa"],
        poisson_ratio=p["nu"],
        density=p["rho_kg_m3"],
        omega=p["omega_rad_s"],
        thickness=p["thickness_m"],
    )


def gate_quantities(finest: dict, disk: RotatingDisk) -> dict:
    """The three gate quantities from the finest-mesh result dict."""
    # -- peak hoop stress: max over element centroids ----------------------
    peak_got = finest["hoop_peak_fe"]

    # -- hoop stress at r = 0.75: angular average per radius, then linear
    #    interpolation in r (bracketing centroids are 0.74609375 /
    #    0.75390625 on the 64-radial mesh; interpolation error ~ 1e-8 rel)
    rc = torch.tensor(finest["centre_radii"], dtype=torch.float64)
    st = torch.tensor(finest["hoop_fe"], dtype=torch.float64)
    uniq, inv = torch.unique(rc, return_inverse=True)
    st_ang_avg = torch.zeros(len(uniq), dtype=torch.float64)
    cnt = torch.zeros(len(uniq), dtype=torch.float64)
    st_ang_avg.index_add_(0, inv, st)
    cnt.index_add_(0, inv, torch.ones_like(st))
    st_ang_avg = st_ang_avg / cnt
    i0 = int(torch.searchsorted(uniq, torch.tensor(R_MID, dtype=torch.float64)))
    r_lo, r_hi = float(uniq[i0 - 1]), float(uniq[i0])
    w = (R_MID - r_lo) / (r_hi - r_lo)
    st_mid_got = float((1.0 - w) * st_ang_avg[i0 - 1] + w * st_ang_avg[i0])

    # -- radial displacement at r = 0.75: nodal ring (exact on this mesh)
    nodes = torch.tensor(finest["nodes"], dtype=torch.float64)
    u = torch.tensor(finest["displacement_fe"], dtype=torch.float64)
    r_n = torch.sqrt(nodes[:, 0] ** 2 + nodes[:, 1] ** 2)
    ring = (r_n - R_MID).abs() <= 1e-9
    if not bool(ring.any()):
        raise RuntimeError("no node ring at r = 0.75 on the finest mesh")
    ur = (u[ring, 0] * nodes[ring, 0] + u[ring, 1] * nodes[ring, 1]) / r_n[ring]
    ur_mid_got = float(ur.mean())
    ur_spread = float((ur - ur.mean()).abs().max())

    return {
        "sigma_theta_peak_bore": peak_got,
        "sigma_theta_mid": st_mid_got,
        "u_r_mid": ur_mid_got,
        "u_r_mid_nodal_spread": ur_spread,
        "u_r_mid_n_nodes": int(ring.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/FEM-ROTATING-DISK")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    case = json.loads((HERE / "case.json").read_text())
    refs = {r["quantity"]: r for r in case["ref"]}
    disk = build_disk(case)

    ladder = []
    for radial, angular, layers in LADDER:
        t0 = time.time()
        res = rotating_disk_run(disk, radial, angular, layers)
        dt = time.time() - t0
        entry = res.as_dict()
        entry["wall_seconds"] = dt
        entry["h_radial"] = (disk.outer - disk.inner) / radial
        ladder.append(entry)
        print(f"mesh ({radial},{angular},{layers}): {dt:6.1f} s  "
              f"peak_rel={abs(res.hoop_peak_got - res.hoop_peak_exact) / res.hoop_peak_exact:.5f}  "
              f"u_rel={res.u_error:.5f}  hoop_L2={res.hoop_error:.5f}")

    finest = ladder[-1]
    got = gate_quantities(finest, disk)

    rel_error = {q: abs(got[q] - refs[q]["value"]) / abs(refs[q]["value"])
                 for q in refs}
    verdict = "PASS" if all(v <= REL_TOL for v in rel_error.values()) else "FAIL"

    results = {
        "case": case["code"],
        "disk": disk.as_dict(),
        "refs": {q: {"value": r["value"], "unit": r["unit"],
                     "source": r["source"]} for q, r in refs.items()},
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "verdict": verdict,
        "ladder": ladder,
        "convergence": [
            {"mesh": f"({e['radial']},{e['angular']},{e['layers']})",
             "h_radial": e["h_radial"],
             "peak_hoop_rel_error": abs(e["hoop_peak_fe"] - e["hoop_peak_exact"]) / e["hoop_peak_exact"],
             "hoop_l2_rel_error": e["relative_l2_hoop_stress_error"],
             "radial_l2_rel_error": e["relative_l2_radial_stress_error"],
             "u_l2_rel_error": e["relative_l2_displacement_error"],
             "bore_ring_hoop_rel_error": e["bore_ring_hoop_error"],
             "cg_iterations": e["cg_iterations"],
             "cg_relative_residual": e["cg_relative_residual"],
             "reaction_closure": e["reaction_closure"]}
            for e in ladder
        ],
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    # verdict lives in the benchmark directory (tracked); results and
    # figures live in --out (artifacts, not pushed)

    # ------------------------------------------------------------------ #
    # figures
    # ------------------------------------------------------------------ #
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rc = np.array(finest["centre_radii"])
    st_fe = np.array(finest["hoop_fe"])
    st_ex = np.array(finest["hoop_exact"])
    sr_fe = np.array(finest["radial_fe"])
    sr_ex = np.array(finest["radial_exact"])
    nodes = np.array(finest["nodes"])
    u = np.array(finest["displacement_fe"])
    r_n = np.sqrt(nodes[:, 0] ** 2 + nodes[:, 1] ** 2)
    ur_n = (u[:, 0] * nodes[:, 0] + u[:, 1] * nodes[:, 1]) / r_n
    # one angular slice (theta ~ 45 deg) for the nodal profile
    theta = np.arctan2(nodes[:, 1], nodes[:, 0])
    sl = (theta > 0.7) & (theta < 0.8) & (r_n > 0.501) & (r_n < 0.999)
    rprof = np.sort(r_n[sl])
    urprof = ur_n[sl][np.argsort(r_n[sl])]
    rr = np.linspace(disk.inner, disk.outer, 400)
    st_exact_r = disk.sigma_theta(torch.tensor(rr, dtype=torch.float64)).numpy()
    ur_exact_r = disk.u_r(torch.tensor(rr, dtype=torch.float64)).numpy()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rc, st_fe / 1e6, "o", ms=2, alpha=0.5, label="FEM HEX8 (64,32,2) centroids")
    ax.plot(rr, st_exact_r / 1e6, "k-", lw=2, label="Timoshenko-Goodier Sec. 32")
    ax.axvline(R_MID, color="gray", ls=":", lw=1)
    ax.set_xlabel("r [m]")
    ax.set_ylabel(r"$\sigma_\theta$ [MPa]")
    ax.set_title("FEM-ROTATING-DISK: hoop stress profile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_hoop_profile.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rprof, urprof * 1e3, "o", ms=2, alpha=0.6,
            label="FEM HEX8 (64,32,2) nodes")
    ax.plot(rr, ur_exact_r * 1e3, "k-", lw=2, label="Timoshenko-Goodier Sec. 32")
    ax.axvline(R_MID, color="gray", ls=":", lw=1)
    ax.set_xlabel("r [m]")
    ax.set_ylabel(r"$u_r$ [mm]")
    ax.set_title("FEM-ROTATING-DISK: radial displacement profile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_displacement.png", dpi=100)
    plt.close(fig)

    conv = results["convergence"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    hs = [c["h_radial"] for c in conv]
    ax.loglog(hs, [c["peak_hoop_rel_error"] for c in conv], "o-",
              label="peak hoop (centroid max)")
    ax.loglog(hs, [c["hoop_l2_rel_error"] for c in conv], "s-",
              label=r"$\sigma_\theta$ L2")
    ax.loglog(hs, [c["radial_l2_rel_error"] for c in conv], "^-",
              label=r"$\sigma_r$ L2")
    ax.loglog(hs, [c["u_l2_rel_error"] for c in conv], "d-",
              label=r"$u$ L2")
    ax.axhline(REL_TOL, color="r", ls="--", lw=1, label="3% gate")
    ax.set_xlabel("radial element size h [m]")
    ax.set_ylabel("relative error [-]")
    ax.set_title("FEM-ROTATING-DISK: convergence ladder")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_convergence.png", dpi=100)
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # verdict
    # ------------------------------------------------------------------ #
    peak_by_mesh = {f"({c['mesh'].strip('()')})": c["peak_hoop_rel_error"]
                    for c in conv}
    verdict_doc = {
        "mission_id": "m30074",
        "round": 1,
        "verdict": verdict,
        "ref": {q: {"value": r["value"], "unit": r["unit"],
                    "source": r["source"]} for q, r in refs.items()},
        "got": {q: got[q] for q in refs},
        "rel_error": {q: {"value": rel_error[q], "tolerance": REL_TOL,
                          "unit": "relative",
                          "basis": "|got-ref|/|ref|, finest mesh (64,32,2)"}
                     for q in refs},
        "tolerance": case["tolerance"],
        "repro_cmd": ("cd <worktree> && OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src "
                      "python3 benchmarks/FEM-ROTATING-DISK/run.py "
                      "--out artifacts/FEM-ROTATING-DISK"),
        "artifacts": [
            "benchmarks/FEM-ROTATING-DISK/case.json",
            "benchmarks/FEM-ROTATING-DISK/run.py",
            "benchmarks/FEM-ROTATING-DISK/verify_refs.py",
            "artifacts/FEM-ROTATING-DISK/results.json",
            "artifacts/FEM-ROTATING-DISK/fig_hoop_profile.png",
            "artifacts/FEM-ROTATING-DISK/fig_displacement.png",
            "artifacts/FEM-ROTATING-DISK/fig_convergence.png",
        ],
        "notes": (
            "Gate quantities evaluated on the finest ladder mesh (64,32,2): "
            "peak = max centroid hoop stress (exact peak sits on the bore, "
            "half an element inside, so the centroid max is a convergent "
            "lower bound); sigma_theta_mid = angular-averaged centroid hoop "
            "stress interpolated to r=0.75 m; u_r_mid = FEM nodal u_r on the "
            "r=0.75 m node ring. Peak rel error by mesh: "
            + ", ".join(f"{k} {v:.4f}" for k, v in peak_by_mesh.items())
            + ". NOTE: the design spec claimed the (16,8,2) mesh is already "
            "within the 3% gate; by the centroid-max peak metric it is "
            f"{peak_by_mesh.get('(16,8,2)', float('nan')):.4f} (> 3%), so the "
            "gate is met from (32,16,2) upward. References independently "
            "re-derived by shooting the axisymmetric equilibrium/"
            "compatibility ODEs (verify_refs.py, no repo code in the physics "
            "path): all three case.json refs reproduced to < 1e-6 relative, "
            "and the repo closed form matches the shooting solution to ~1e-12. "
            "Ref note: the design spec's sigma_theta_mid (438024064.0 Pa) and "
            "u_r_mid (0.0015552024124190211 m) refs carry last-digit rounding "
            "vs the exact closed form (438024095.22110736 Pa and "
            "0.001555202431587378 m; 7.1e-8 and 1.2e-8 relative, negligible "
            "against the 3% gate); the peak ref matches the closed form "
            "exactly. Spec values kept as the gate references."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=1))

    print()
    for q in refs:
        mark = "OK " if rel_error[q] <= REL_TOL else "BAD"
        print(f"[{mark}] {q:24s} got={got[q]:.9e}  ref={refs[q]['value']:.9e}  "
              f"rel={rel_error[q]:.5f} (tol {REL_TOL})")
    print(f"\n{verdict}: all three gate quantities "
          f"{'within' if verdict == 'PASS' else 'NOT within'} the 3% gate "
          f"(finest mesh 64,32,2)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
