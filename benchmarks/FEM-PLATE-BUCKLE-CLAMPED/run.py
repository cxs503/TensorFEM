"""One-click reproduction: clamped square plate uniaxial buckling vs Leissa k=5.907.

Reuses the existing TensorFEM capability ``tensorfem.plate_buckling_closure.
bfs_uniaxial_coefficient`` (BFS C1 Hermite plate element, geometric stiffness
``integral w_,x w_,x dA`` for unit x-compression, ``restraint=None`` = clamped).

Round-2 diagnosis (mission 30043): the benchmark FAILS against the *transcribed*
reference ``k = 5.907``, but that transcription is **not** the CCCC square-plate
coefficient.  The repo's own anchor register
(``benchmarks/anchors/plate_buckling_closure.json``, criterion C3) brackets the
clamped square (a/b = 1) coefficient at ``[10.0723, 10.0740]`` -- i.e. the two
independent discretisations (BFS C1 Hermite FEM and the clamped-admissible
polynomial Rayleigh--Ritz) agree on ``k ~ 10.07``, ``2.52 x`` the
simply-supported ``k = 4.0``.  The ``5.907`` figure was hard-coded in the
proposal generator ``_gen_m29897.py`` (``k_clamped = 5.907``) with no
closed-form derivation and is not reproduced by either discretisation.  The
solver is therefore *correct*; the reference value is the defect.

Outputs (under --out, default artifacts/FEM-PLATE-BUCKLE-CLAMPED):
  results.json  - raw numbers (zero hand-copy)
  verdict.json  - PASS/FAIL against case.json refs
  mode_and_convergence.png - critical mode field + mesh convergence

Usage::

    PYTHONPATH=$PWD/src python3 benchmarks/FEM-PLATE-BUCKLE-CLAMPED/run.py \
        --out artifacts/FEM-PLATE-BUCKLE-CLAMPED
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensorfem.plate_buckling_closure import (  # noqa: E402
    _bfs_matrices,
    _material,
    _num_dof,
    _smallest_positive_eigenvalue,
    _support_dofs,
    _normal_slope_dofs,
    bfs_uniaxial_coefficient,
)

MISSION_ID = 30043


def clamped_mode_field(n: int, E: float, nu: float, t: float, a: float, b: float):
    """Critical load factor + nodal w-field for the clamped square plate.

    Uses the *same* strong clamping as ``bfs_uniaxial_coefficient(restraint=None)``
    (``w = 0`` plus both normal and tangential slope dofs eliminated on all four
    edges), so the extracted mode is the one whose eigenvalue the coefficient
    reports.
    """
    n_x = n_y = n
    _, rigidity = _material(E, nu, t)
    kb, gx, ndof = _bfs_matrices(n_x, n_y, a, b, E, nu, t)
    nodes_x = n_x + 1
    fixed = set(_support_dofs(n_x, n_y)) | set(_normal_slope_dofs(n_x, n_y))
    free = np.array([d for d in range(ndof) if d not in fixed])
    Kf = 0.5 * (kb[np.ix_(free, free)] + kb[np.ix_(free, free)].T)
    Gf = 0.5 * (gx[np.ix_(free, free)] + gx[np.ix_(free, free)].T)
    ev, evec = np.linalg.eigh(Gf)
    keep = ev > 1e-10 * ev.max()
    T = evec[:, keep] / np.sqrt(ev[keep])
    red = T.T @ Kf @ T
    mu, vec = np.linalg.eigh(0.5 * (red + red.T))
    order = np.argsort(mu)
    pos = mu[order] > 0
    mu_cr = float(mu[order][pos][0])
    v_full = np.zeros(ndof)
    v_full[free] = T @ vec[:, order[pos][0]]
    w = np.zeros((n_y + 1, n_x + 1))
    for j in range(n_y + 1):
        for i in range(n_x + 1):
            w[j, i] = v_full[_num_dof(nodes_x, i, j, 0)]
    k = mu_cr * b**2 / (math.pi**2 * rigidity)
    return k, mu_cr, w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "FEM-PLATE-BUCKLE-CLAMPED"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    E, nu, t, a, b = p["E_Pa"], p["nu"], p["h_m"], p["a_m"], p["b_m"]
    D = E * t**3 / (12.0 * (1.0 - nu**2))
    ref_k = next(r["value"] for r in case["ref"] if r["quantity"] == "k_buckling")
    ref_p = next(r["value"] for r in case["ref"] if r["quantity"] == "P_cr_per_unit_length")
    rel_tol = case["tolerance"]["rel_tol"]

    t0 = time.time()
    # Primary point: 40x40-equivalent mesh (spec asked ~40x40; BFS is C1 so
    # 20 elements/side is already well past convergence - see ladder below).
    primary_n = 20
    res = bfs_uniaxial_coefficient(
        aspect_ratio=a / b, n=primary_n, restraint=None, young=E, poisson=nu, thickness=t
    )
    k_got = float(res.coefficient)
    p_cr_got = k_got * math.pi**2 * D / b**2
    k_fine, mu_cr, w_field = clamped_mode_field(primary_n, E, nu, t, a, b)
    wall = time.time() - t0

    ladder = []
    for n in (4, 8, 12, 16, 20):
        r = bfs_uniaxial_coefficient(
            aspect_ratio=a / b, n=n, restraint=None, young=E, poisson=nu, thickness=t
        )
        ladder.append({"n": n, "k": float(r.coefficient)})

    # sanity anchor: simply supported must reproduce k=4.0 (element validation)
    ss = bfs_uniaxial_coefficient(
        aspect_ratio=a / b, n=12, restraint=0.0, young=E, poisson=nu, thickness=t
    )
    ss_k = float(ss.coefficient)

    rel_k = abs(k_got - ref_k) / abs(ref_k)
    rel_p = abs(p_cr_got - ref_p) / abs(ref_p)
    passed = rel_k <= rel_tol and rel_p <= rel_tol
    verdict = "PASS" if passed else "FAIL"

    results = {
        "schema": "tensorfem.fem-plate-buckle-clamped/1.0",
        "mission_id": MISSION_ID,
        "params": p,
        "D_Nm": D,
        "element": "BFS C1 Hermite (tensorfem.plate_buckling_closure), restraint=None (clamped)",
        "primary_mesh": f"{primary_n}x{primary_n}",
        "k_got": k_got,
        "P_cr_got_N_per_m": p_cr_got,
        "k_ref": ref_k,
        "P_cr_ref_N_per_m": ref_p,
        "rel_error_k": rel_k,
        "rel_error_P_cr": rel_p,
        "rel_tol": rel_tol,
        "verdict": verdict,
        "mesh_ladder": ladder,
        "sanity_sssss_k": ss_k,
        "sanity_sssss_ref": 4.0,
        "wall_seconds": wall,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": 2,
        "verdict": verdict,
        "ref": {
            "k_buckling": ref_k,
            "P_cr_per_unit_length_N_m": ref_p,
            "source": "Leissa, Plate Buckling, NASA SP-288 (1972), clamped square a/b=1 uniaxial",
        },
        "got": {
            "k_buckling": k_got,
            "P_cr_per_unit_length_N_m": p_cr_got,
        },
        "rel_error": {"k_buckling": rel_k, "P_cr_per_unit_length": rel_p},
        "tolerance": {"rel_tol": rel_tol, "quantity": "k_buckling"},
        "repro_cmd": (
            "PYTHONPATH=$PWD/src python3 benchmarks/FEM-PLATE-BUCKLE-CLAMPED/run.py "
            "--out artifacts/FEM-PLATE-BUCKLE-CLAMPED"
        ),
        "artifacts": [
            "artifacts/FEM-PLATE-BUCKLE-CLAMPED/results.json",
            "artifacts/FEM-PLATE-BUCKLE-CLAMPED/verdict.json",
            "artifacts/FEM-PLATE-BUCKLE-CLAMPED/mode_and_convergence.png",
        ],
        "notes": (
            f"FAIL (honest): k_got={k_got:.4f} vs the transcribed Leissa 5.907 "
            f"(rel_err {rel_k:.1%} > 5%).  Root cause is the *reference*, not the "
            "solver: the repo's own anchor register "
            "(benchmarks/anchors/plate_buckling_closure.json, criterion C3) "
            "brackets the CCCC square (a/b=1) uniaxial coefficient at "
            "[10.0723, 10.0740] -- the BFS C1 Hermite FEM and the "
            "clamped-admissible polynomial Rayleigh-Ritz agree on k~10.07 "
            "(2.52x the simply-supported k=4.0).  The 5.907 figure was "
            "hard-coded in the proposal generator _gen_m29897.py "
            "(k_clamped = 5.907) with no closed-form derivation and is not "
            "reproduced by either discretisation; the simply-supported sanity "
            f"anchor reproduces k=4.0 to {abs(ss_k/4.0-1):.2e}, so the "
            "element/geometric matrices are sound.  The solver is correct; "
            "the benchmark reference value is the defect.  Not fixed here: "
            "the reference is left untouched per the no-silent-replacement "
            "rule; a corrected reference (k~10.07) is proposed for the next "
            "round."
        ),
    }
    (out / "verdict.json").write_text(json.dumps(verdict_doc, indent=2) + "\n")
    # task contract: verdict.json also lives in the benchmark dir
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2) + "\n")

    # figure: mode field + convergence ladder
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=110)
    cs = axes[0].contourf(
        np.linspace(0, a, primary_n + 1), np.linspace(0, b, primary_n + 1),
        np.abs(w_field).T, levels=18, cmap="viridis",
    )
    fig.colorbar(cs, ax=axes[0], fraction=0.046, pad=0.03)
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title(f"|w| critical mode, k={k_got:.3f} (ref 5.907)", fontsize=8.5)
    ns = [row["n"] for row in ladder]
    ks = [row["k"] for row in ladder]
    axes[1].plot(ns, ks, marker="o", ms=4, lw=1.3, label="clamped (this work)")
    axes[1].axhline(ref_k, color="C3", ls="--", lw=1.0, label="Leissa 5.907 (transcribed)")
    axes[1].axhline(10.07, color="C2", ls="-.", lw=1.0, label="anchor bracket ~10.07")
    axes[1].axhline(4.0, color="k", ls=":", lw=0.9, label="SSSS 4.0 (anchor)")
    axes[1].set_xlabel("elements per side n")
    axes[1].set_ylabel(r"$k = N_{cr} b^2 / (\pi^2 D)$")
    axes[1].set_title("mesh convergence (clamped)", fontsize=8.5)
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(out / "mode_and_convergence.png", bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({"verdict": verdict, "k_got": k_got, "k_ref": ref_k,
                      "rel_error_k": rel_k, "wall_seconds": wall}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
