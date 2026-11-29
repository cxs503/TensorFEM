#!/usr/bin/env python3
"""W55 paper-exp · stiffened-plate vs orthotropic-plate approximation.

Experiment (per mission 28457 goal, re-run of the suspended W52-line task):

  For >= 3 ship-relevant stiffened panels (SS1 on all edges):

  1. Smear the flat-bar stiffener grid into an equivalent orthotropic
     rigidity (Timoshenko smearing, ``smeared_panel_rigidity``).
  2. FE side ("stiffened plate in TensorFEM"): Q4 Mindlin eigen-solve of the
     smeared orthotropic panel (``solve_panel_vibration``), three mesh levels.
  3. Reference side ("orthotropic plate approximation"): closed-form
     first-order-shear (Mindlin) Navier eigenvalue of the *same* smeared
     rigidity (``fsdt_navier_angular_frequency``) -- an independent
     closed-form anchor, not the solver's own output.
  4. Criteria:
       C1  |f1_FE - f1_Navier| / f1_Navier <= 5 %   (first-order frequency)
       C2  |f1_fine - f1_medium| / f1_fine   <= 3 %  (mesh sensitivity)
     plus per-case mode tables, GCI and the smearing-wavelength validity
     check for the fundamental.

All numbers are computed from the live solves; nothing is hand-copied.
Honest FAILs are recorded in the artifact, not papered over.

Outputs:
  papers/data/w42-2026-11-22/vibration/stiffened_plate.json   (main artifact)
  artifacts/w55-stiffened-plate/fig_*.png
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorfem.plate import PlateRigidity
from tensorfem.plate_vibration import kirchhoff_angular_frequency
from tensorfem.stiffened_panel_vibration import (
    StiffenerGeometry,
    fsdt_navier_angular_frequency,
    panel_mode_table,
    smeared_panel_rigidity,
    smearing_wavelength_warning,
    solve_panel_vibration,
)

STEEL = dict(young=200.0e9, poisson=0.3, density=7850.0)

C1_GATE = 0.05   # first-order frequency relative difference
C2_GATE = 0.03   # mesh sensitivity

OUT_DIR = os.path.join(ROOT, "artifacts", "w55-stiffened-plate")
ARTIFACT = os.path.join(
    ROOT, "papers", "data", "w42-2026-11-22", "vibration", "stiffened_plate.json"
)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(ARTIFACT), exist_ok=True)


def _hz(omega: float) -> float:
    return omega / (2.0 * math.pi)


def _case(name: str, label: str, length: float, width: float, thickness: float,
          longitudinal: StiffenerGeometry | None,
          transverse: StiffenerGeometry | None,
          mesh_levels: list[tuple[int, int]]) -> dict:
    """Run one stiffened-panel case: smearing, FE ladder, closed-form anchor."""
    rigidity = smeared_panel_rigidity(
        young=STEEL["young"], poisson=STEEL["poisson"], thickness=thickness,
        longitudinal=longitudinal, transverse=transverse,
    )
    # Closed-form anchor (independent of the FE solver).
    f1_navier = _hz(fsdt_navier_angular_frequency(
        rigidity=rigidity, density=STEEL["density"], thickness=thickness,
        length=length, width=width, half_waves_x=1, half_waves_y=1))

    ladder = []
    for nx, ny in mesh_levels:
        result = solve_panel_vibration(
            nx, ny, rigidity=rigidity, length=length, width=width,
            thickness=thickness, density=STEEL["density"], modes=4,
        )
        rows = panel_mode_table(
            result, rigidity=rigidity, length=length, width=width,
            thickness=thickness, density=STEEL["density"],
        )
        ladder.append({
            "elements": [nx, ny],
            "f1_fe_hz": float(result.frequencies_hz[0]),
            "modes": [
                {
                    "label": [row.half_waves_x, row.half_waves_y],
                    "overlap": row.overlap,
                    "fe_hz": row.frequency_fe_hz,
                    "reference_hz": row.frequency_reference_hz,
                    "relative_error": row.relative_error,
                }
                for row in rows
            ],
        })

    f1_fine = ladder[-1]["f1_fe_hz"]
    f1_medium = ladder[-2]["f1_fe_hz"]
    f1_coarse = ladder[0]["f1_fe_hz"]

    c1 = abs(f1_fine - f1_navier) / f1_navier
    c2 = abs(f1_fine - f1_medium) / f1_fine

    # GCI (ASME V&V 20) on the fundamental, r = 4/3 between successive levels.
    r = mesh_levels[-1][0] / mesh_levels[-2][0]
    p = math.log((f1_coarse - f1_medium) / (f1_medium - f1_fine)) / math.log(r)
    gci_fine = 1.25 * abs(f1_fine - f1_medium) / f1_fine / (r**p - 1.0)

    # Smearing validity for the fundamental: half wavelength vs 2*spacing.
    spacings = [s.spacing for s in (longitudinal, transverse) if s is not None]
    spacing = min(spacings) if spacings else None
    unsafe = []
    if spacing is not None:
        unsafe = [
            [m.half_waves_x, m.half_waves_y]
            for m in smearing_wavelength_warning(
                rigidity=rigidity, density=STEEL["density"], thickness=thickness,
                length=length, width=width, stiffener_spacing=spacing,
                max_half_waves_x=3, max_half_waves_y=3,
            )
        ]
    fundamental_safe = not any(
        (m[0] == 1 and m[1] == 1) for m in unsafe
    )

    def _stiff(s: StiffenerGeometry | None) -> dict | None:
        if s is None:
            return None
        return {"depth_m": s.depth, "web_thickness_m": s.web_thickness,
                "spacing_m": s.spacing, "area_m2": s.area,
                "second_moment_m4": s.second_moment}

    return {
        "name": name,
        "label": label,
        "geometry": {"length_m": length, "width_m": width,
                     "thickness_m": thickness,
                     "aspect_a_over_b": length / width},
        "material": dict(STEEL),
        "stiffeners": {
            "longitudinal_x": _stiff(longitudinal),
            "transverse_y": _stiff(transverse),
        },
        "rigidity": {
            "dx": rigidity.dx, "dy": rigidity.dy, "dxy": rigidity.dxy,
            "dt": rigidity.dt, "sx": rigidity.sx, "sy": rigidity.sy,
            "navier_twist_H": rigidity.navier_twist,
            "dx_over_dy": rigidity.dx / rigidity.dy,
        },
        "reference": {
            "kind": "closed_form_fsdt_navier",
            "f1_hz": f1_navier,
            "note": ("independent closed-form anchor: smallest root of the 3x3 "
                     "FSDT Navier eigenproblem of the same smeared rigidity"),
        },
        "mesh_ladder": ladder,
        "first_order": {
            "f1_fe_fine_hz": f1_fine,
            "f1_navier_hz": f1_navier,
            "relative_difference": c1,
            "c1_pass": c1 <= C1_GATE,
        },
        "mesh_sensitivity": {
            "f1_coarse_hz": f1_coarse,
            "f1_medium_hz": f1_medium,
            "f1_fine_hz": f1_fine,
            "fine_vs_medium_rel": c2,
            "c2_pass": c2 <= C2_GATE,
            "gci_fine": gci_fine,
            "apparent_order": p,
        },
        "smearing_validity": {
            "stiffener_spacing_m": spacing,
            "fundamental_half_wavelength_m": min(length, width),
            "fundamental_safe": fundamental_safe,
            "unsafe_modes_up_to_3x3": unsafe,
        },
    }


def main() -> None:
    t_start = time.time()
    dtype = torch.float64  # noqa: F841 (solvers default to float64)

    cases = [
        _case(
            "deck_grillage", "deck grillage, two-way 200x12 flats @ 0.8 m",
            length=3.2, width=2.4, thickness=0.012,
            longitudinal=StiffenerGeometry(depth=0.2, web_thickness=0.012, spacing=0.8),
            transverse=StiffenerGeometry(depth=0.2, web_thickness=0.012, spacing=0.8),
            mesh_levels=[(12, 9), (16, 12), (20, 15)],
        ),
        _case(
            "side_shell_longitudinals", "side shell, longitudinals only 150x10 @ 0.6 m",
            length=4.0, width=2.0, thickness=0.010,
            longitudinal=StiffenerGeometry(depth=0.15, web_thickness=0.010, spacing=0.6),
            transverse=None,
            mesh_levels=[(12, 6), (16, 8), (20, 10)],
        ),
        _case(
            "bottom_panel_anisotropic", "bottom panel, anisotropic spacing 0.5/0.8 m",
            length=3.0, width=2.0, thickness=0.014,
            longitudinal=StiffenerGeometry(depth=0.2, web_thickness=0.012, spacing=0.5),
            transverse=StiffenerGeometry(depth=0.2, web_thickness=0.012, spacing=0.8),
            mesh_levels=[(12, 8), (15, 10), (18, 12)],
        ),
    ]

    # Sanity anchor: unstiffened isotropic plate, same pipeline.
    sanity = {}
    for thickness in (0.012,):
        length, width = 3.2, 2.4
        rigidity = PlateRigidity.isotropic(STEEL["young"], STEEL["poisson"], thickness)
        result = solve_panel_vibration(
            20, 15, rigidity=rigidity, length=length, width=width,
            thickness=thickness, density=STEEL["density"], modes=4,
        )
        f1_fe = float(result.frequencies_hz[0])
        f1_fsdt = _hz(fsdt_navier_angular_frequency(
            rigidity=rigidity, density=STEEL["density"], thickness=thickness,
            length=length, width=width))
        f1_kirchhoff = _hz(kirchhoff_angular_frequency(
            length=length, width=width, young=STEEL["young"],
            poisson=STEEL["poisson"], thickness=thickness,
            density=STEEL["density"], half_waves_x=1, half_waves_y=1))
        sanity = {
            "note": ("unstiffened isotropic plate through the same pipeline; "
                     "confirms the FE/closed-form machinery before smearing is applied"),
            "geometry": {"length_m": length, "width_m": width, "thickness_m": thickness},
            "f1_fe_hz": f1_fe,
            "f1_fsdt_navier_hz": f1_fsdt,
            "f1_kirchhoff_navier_hz": f1_kirchhoff,
            "fe_vs_fsdt_rel": abs(f1_fe - f1_fsdt) / f1_fsdt,
            "fsdt_vs_kirchhoff_rel": abs(f1_fsdt - f1_kirchhoff) / f1_kirchhoff,
        }

    # ------------------------------------------------------------------
    # Criteria
    # ------------------------------------------------------------------
    criteria = []
    for case in cases:
        c1 = case["first_order"]["relative_difference"]
        c2 = case["mesh_sensitivity"]["fine_vs_medium_rel"]
        criteria.append({
            "id": f"C1-{case['name']}",
            "name": f"一阶频率相对差 ≤5%（{case['name']}：FE 细网格 vs 闭式 FSDT Navier 锚）",
            "quantity": "f1",
            "value": case["first_order"]["f1_fe_fine_hz"],
            "reference": case["first_order"]["f1_navier_hz"],
            "reference_label": "closed-form FSDT Navier (independent anchor)",
            "rel_error": c1,
            "threshold": C1_GATE,
            "unit": "Hz",
            "verdict": "PASS" if c1 <= C1_GATE else "FAIL",
            "pass": c1 <= C1_GATE,
            "honest_fail": c1 > C1_GATE,
        })
        criteria.append({
            "id": f"C2-{case['name']}",
            "name": f"网格敏感性 ≤3%（{case['name']}：f1 细 vs 中网格）",
            "quantity": "f1 fine-vs-medium",
            "value": case["mesh_sensitivity"]["f1_fine_hz"],
            "reference": case["mesh_sensitivity"]["f1_medium_hz"],
            "reference_label": "medium mesh FE",
            "rel_error": c2,
            "threshold": C2_GATE,
            "unit": "Hz",
            "verdict": "PASS" if c2 <= C2_GATE else "FAIL",
            "pass": c2 <= C2_GATE,
            "honest_fail": c2 > C2_GATE,
        })
    criteria.append({
        "id": "C3-sanity",
        "name": "管线自检：无筋各向同性板 FE vs 闭式 FSDT Navier（信息项）",
        "quantity": "f1",
        "value": sanity["f1_fe_hz"],
        "reference": sanity["f1_fsdt_navier_hz"],
        "reference_label": "closed-form FSDT Navier (isotropic)",
        "rel_error": sanity["fe_vs_fsdt_rel"],
        "threshold": C1_GATE,
        "unit": "Hz",
        "verdict": "PASS" if sanity["fe_vs_fsdt_rel"] <= C1_GATE else "FAIL",
        "pass": sanity["fe_vs_fsdt_rel"] <= C1_GATE,
        "informational": True,
        "honest_fail": sanity["fe_vs_fsdt_rel"] > C1_GATE,
    })

    n_pass = sum(1 for c in criteria if c["pass"])
    n_fail = sum(1 for c in criteria if c.get("honest_fail"))
    summary = {
        "total": len(criteria),
        "pass": n_pass,
        "fail": n_fail,
        "informational": sum(1 for c in criteria if c.get("informational")),
        "honest_fail": n_fail,
        "thresholds": {"c1_first_order": C1_GATE, "c2_mesh_sensitivity": C2_GATE},
    }

    artifact = {
        "mission": {
            "id": 28457,
            "week": "W55",
            "date": "2026-11-22",
            "repo": "TensorFEM",
            "topic": "stiffened-plate-vs-orthotropic-approximation",
            "discipline": "vibration",
            "criterion": ("一阶频率相对差 ≤5%（FE 加筋板 vs 正交各向异性板闭式 FSDT Navier 锚）；"
                          "网格敏感性 ≤3%；≥3 算例全报"),
            "task": "paper-exp-stiffened-plate-orthotropic-w55",
        },
        "provenance": {
            "git_commit": os.popen("git rev-parse HEAD").read().strip(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "script": "scripts/w55_stiffened_plate_orthotropic.py",
            "elapsed_s": None,  # filled below
        },
        "method": {
            "fe_side": ("smeared orthotropic Q4 Mindlin panel, "
                        "tensorfem.stiffened_panel_vibration.solve_panel_vibration"),
            "reference_side": ("closed-form first-order-shear (Mindlin) Navier eigenvalue "
                               "of the same smeared rigidity, "
                               "tensorfem.stiffened_panel_vibration.fsdt_navier_angular_frequency"),
            "smearing": ("Timoshenko equivalent orthotropic plate, flat bars: "
                         "dx = Dp + E(Is + A e^2)/s, e = (h + depth)/2, "
                         "dxy = nu sqrt(dx dy), dt = G h^3/12, sx = sy = kappa G h"),
            "boundary": "simply supported (SS1) on all edges",
            "scope_note": ("FE-vs-closed-form of the *same* smeared rigidity is a "
                           "discretisation verification; it does not bound the "
                           "smearing error itself (no full 3-D / experimental "
                           "reference for these panels exists in this repository)."),
        },
        "cases": cases,
        "sanity_isotropic_plate": sanity,
        "criteria": criteria,
        "criterion_summary": summary,
        "honest_failures": [
            {"id": c["id"], "rel_error": c["rel_error"], "threshold": c["threshold"]}
            for c in criteria if c.get("honest_fail")
        ],
        "artifact_paths": {
            "stiffened_plate_json": "papers/data/w42-2026-11-22/vibration/stiffened_plate.json",
            "fig_first_order": "artifacts/w55-stiffened-plate/fig_first_order.png",
            "fig_mesh_convergence": "artifacts/w55-stiffened-plate/fig_mesh_convergence.png",
            "fig_mode_shapes": "artifacts/w55-stiffened-plate/fig_mode_shapes.png",
        },
    }
    artifact["provenance"]["elapsed_s"] = round(time.time() - t_start, 2)

    with open(ARTIFACT, "w") as fh:
        json.dump(artifact, fh, indent=1, ensure_ascii=False)
    print(f"artifact written: {ARTIFACT}")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    # Fig 1: first-order frequency FE vs Navier per case.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = [c["name"] for c in cases]
    fe = [c["first_order"]["f1_fe_fine_hz"] for c in cases]
    nav = [c["first_order"]["f1_navier_hz"] for c in cases]
    x = np.arange(len(names))
    ax.bar(x - 0.2, fe, width=0.4, label="FE (smeared orthotropic, fine mesh)")
    ax.bar(x + 0.2, nav, width=0.4, label="closed-form FSDT Navier (anchor)")
    for i, (f, n) in enumerate(zip(fe, nav)):
        err = abs(f - n) / n * 100.0
        ax.text(i, max(f, n) * 1.02, f"{err:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylabel("first-order frequency [Hz]")
    ax.set_title("Stiffened panel f1: FE vs orthotropic closed-form anchor (gate 5%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_first_order.png"), dpi=140)
    plt.close(fig)

    # Fig 2: mesh convergence of f1 per case.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for case in cases:
        elems = [tuple(l["elements"]) for l in case["mesh_ladder"]]
        f1s = [l["f1_fe_hz"] for l in case["mesh_ladder"]]
        ax.plot([e[0] for e in elems], f1s, "o-", label=case["name"])
        ax.axhline(case["first_order"]["f1_navier_hz"], ls=":", lw=1.0)
    ax.set_xlabel("mesh elements in x")
    ax.set_ylabel("f1 [Hz]")
    ax.set_title("Mesh sensitivity of f1 (dotted: closed-form anchor per case)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_mesh_convergence.png"), dpi=140)
    plt.close(fig)

    # Fig 3: FE (1,1) mode shape vs analytic sine for each case (fine mesh).
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    for ax, case in zip(axes, cases):
        length, width = case["geometry"]["length_m"], case["geometry"]["width_m"]
        thickness = case["geometry"]["thickness_m"]
        rig = case["rigidity"]
        rigid = PlateRigidity(dx=rig["dx"], dy=rig["dy"], dxy=rig["dxy"],
                              dt=rig["dt"], sx=rig["sx"], sy=rig["sy"])
        nx, ny = case["mesh_ladder"][-1]["elements"]
        result = solve_panel_vibration(
            nx, ny, rigidity=rigid, length=length, width=width,
            thickness=thickness, density=STEEL["density"], modes=4,
        )
        w = result.modes[0::3, 0].reshape(ny + 1, nx + 1)
        w = w / w.abs().max()
        xx, yy = torch.meshgrid(
            torch.linspace(0.0, length, nx + 1, dtype=torch.float64),
            torch.linspace(0.0, width, ny + 1, dtype=torch.float64), indexing="xy")
        analytic = torch.sin(math.pi * xx / length) * torch.sin(math.pi * yy / width)
        analytic = analytic / analytic.abs().max()
        if float(w.flatten() @ analytic.flatten()) < 0.0:
            w = -w
        residual = float((w - analytic).abs().max())
        ax.pcolormesh(xx, yy, w, cmap="RdBu_r", shading="auto")
        ax.set_title(f"{case['name']}\nFE (1,1) {case['first_order']['f1_fe_fine_hz']:.2f} Hz, "
                    f"shape diff {residual * 100:.2f}%")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    fig.suptitle("FE fundamental mode shape vs analytic sine product (sign-aligned)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_mode_shapes.png"), dpi=140)
    plt.close(fig)

    print(f"figures written to {OUT_DIR}")
    print(f"elapsed {time.time() - t_start:.1f} s")
    for c in criteria:
        print(f"  {c['id']}: {c['verdict']}  rel={c['rel_error'] * 100:.3f}% "
              f"(gate {c['threshold'] * 100:.0f}%)")


if __name__ == "__main__":
    main()
