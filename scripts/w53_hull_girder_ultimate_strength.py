#!/usr/bin/env python3
"""W53 paper-exp · ship-hull-girder-structure · ultimate-strength artifact.

Compares the hull-girder ultimate moment from the **Smith incremental
progressive-collapse** engine against the **single-span (one transverse
frame-bay) stiffened-panel collapse analytical solution**:

  M_u_analytical = sigma_u_panel * W_compressed_fibre

where ``sigma_u_panel`` is the analytical peak compressive stress of the
controlling single-span stiffened panel (Faulkner plate field + Perry-Robertson
tee-stiffener column, ``tensorfem.smith_progressive_collapse``), and ``W`` is
the section modulus of the same compressed extreme fibre used by the Smith
solve.  The external anchor A7 (IACS UR S11 vertical wave bending moment,
``papers/data/w32-2026-11-16/anchors.json``) supplies the design-wave demand
``M_wv`` for the ULS utilisation check ``M_wv <= M_u``.

Criteria (machine-judged, numbers read from the live solves + anchors.json,
zero hand-copy):

  C1  |M_u_smith - M_u_analytical| / M_u_smith  <= 15%   (engineering criterion)
  C2  Roache GCI of M_u on fibres [4,8,16] and steps
      [160,320,640]                                     <=  3%   (grid sensitivity)
  C3  ULS utilisation  M_wv(A7) / M_u_smith            <=  1.0  (capacity check)

Artifacts:

  papers/data/w32-2026-11-16/structure/ultimate_strength.json  (main artifact)
  artifacts/w53-hull-girder-ultimate/fig_moment_curvature.png
  artifacts/w53-hull-girder-ultimate/fig_panel_strength.png
  artifacts/w53-hull-girder-ultimate/fig_convergence.png
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorfem.hull_girder_csr_chain import MILD_STEEL_YIELD, STEEL_E
from tensorfem.hull_girder_csr_w22 import (
    CASE_CATALOGUE,
    build_scantlings,
    panel_component_law,
    section_fibers,
    validate_case_geometry,
)
from tensorfem.hull_girder_uls_scan import (
    CONDITION_COMPRESSED_FIBRE,
    FIBRE_LEVELS,
    STEP_LEVELS,
    analyse_condition,
    curvature_sign,
    elastic_capacity,
    elastic_section_properties,
    grid_convergence,
)
from tensorfem.hull_girder_smith_collapse import (
    curvature_grid,
    solve_moment_curvature,
)
from tensorfem.smith_progressive_collapse import (
    PlateStrip,
    TeeStiffener,
)
from tensorfem.plate_stiffener_ultimate import (
    paik_thayamballi_stiffened_panel_ultimate,
)

# ---------------------------------------------------------------------------
# A7 anchor (read from anchors.json, zero hand-copy)
# ---------------------------------------------------------------------------
ANCHORS_PATH = os.path.join(ROOT, "papers", "data", "w32-2026-11-16", "anchors.json")
with open(ANCHORS_PATH) as fh:
    _anchors = json.load(fh)
A7 = next(a for a in _anchors if a["id"] == "A7")
A7V = A7["values"]["KVLCC2"]
M_WH_ANCHOR_NM = float(A7V["M_wh_kNm"]) * 1.0e3   # hogging, N.m
M_WS_ANCHOR_NM = abs(float(A7V["M_ws_kNm"])) * 1.0e3  # sagging magnitude, N.m
C_ANCHOR = float(A7V["C"])

OUT_DIR = os.path.join(ROOT, "artifacts", "w53-hull-girder-ultimate")
ARTIFACT = os.path.join(
    ROOT, "papers", "data", "w32-2026-11-16", "structure", "ultimate_strength.json"
)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(ARTIFACT), exist_ok=True)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def _sha256(path: str) -> str | None:
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


def single_span_panel_analytical(member, *, young: float, yield_stress: float) -> dict:
    """Single-span (one frame bay) stiffened-panel collapse analytical solution.

    ``a`` = transverse frame spacing (panel length), ``b`` = stiffener spacing
    (panel width), ``t`` = plate thickness.  Two independent analytical
    closures are reported:

    * Faulkner plate field (``PlateStrip``) + Perry-Robertson tee column
      (``TeeStiffener``) -- the component curves the Smith engine is anchored on;
    * Paik-Thayamballi (2003) empirical stiffened-panel formula
      (``paik_thayamballi_stiffened_panel_ultimate``) -- an independent
      literature closure.

    The panel ultimate ``sigma_u_panel`` is the area-weighted parallel
    combination of the plate field and the stiffener column.
    """
    strip = member.strip(yield_stress, young)
    stiffener = member.stiffener(yield_stress, young)
    area_plate = member.stiffener_spacing * member.plate_thickness
    units = member.plate_area / (member.stiffener_spacing * member.plate_thickness)
    area_stiffener = member.stiffener_area / units
    area_total = area_plate + area_stiffener

    # Faulkner + Perry-Robertson (the Smith component curves).
    # The panel collapses when the *weakest* mechanism reaches its limit: the
    # area-weighted plate+stiffener mean is capped by the Perry-Robertson
    # column (and by yield), exactly as the Smith engine's panel_component_law
    # does -- min(mean_plate_stiffener, column, sigma_y).
    sigma_u_plate_fr = strip.ultimate_stress
    sigma_u_stiff_fr = stiffener.ultimate_stress
    mean_plate_stiffener = (area_plate * sigma_u_plate_fr
                            + area_stiffener * min(sigma_u_stiff_fr, MILD_STEEL_YIELD)) / area_total
    sigma_u_panel_fr = min(mean_plate_stiffener, sigma_u_stiff_fr, MILD_STEEL_YIELD)

    # Paik-Thayamballi (independent literature closure)
    paik = paik_thayamballi_stiffened_panel_ultimate(
        a=member.frame_spacing, b=member.stiffener_spacing,
        t=member.plate_thickness, E=young, nu=0.3, sigma_y=yield_stress,
        stiffener_area=member.stiffener_area,
        stiffener_eccentricity=stiffener.centroid_distance,
        stiffener_span=member.frame_spacing,
    )

    return {
        "member": member.name,
        "a_m": member.frame_spacing,
        "b_m": member.stiffener_spacing,
        "t_m": member.plate_thickness,
        "beta": strip.beta,
        "aspect_ratio": strip.aspect,
        "faulkner_ratio": strip.faulkner_ratio,
        "sigma_u_plate_faulkner_Pa": sigma_u_plate_fr,
        "sigma_u_stiff_perry_robertson_Pa": sigma_u_stiff_fr,
        "sigma_u_panel_faulkner_perry_Pa": sigma_u_panel_fr,
        "sigma_u_panel_over_yield": sigma_u_panel_fr / yield_stress,
        "paik": {
            "sigma_u_plate_Pa": paik["sigma_u_plate"],
            "sigma_u_stiff_Pa": paik["sigma_u_stiff"],
            "sigma_u_panel_Pa": paik["sigma_u_panel"],
            "sigma_u_panel_over_yield": paik["sigma_u_panel"] / yield_stress,
        },
        "area_plate_m2": area_plate,
        "area_stiffener_m2": area_stiffener,
        "plate_area_fraction": area_plate / area_total,
    }


def main() -> None:
    t_start = time.time()
    case = CASE_CATALOGUE[0]
    geometry = validate_case_geometry(case)
    members, closure = build_scantlings(case)

    # ------------------------------------------------------------------
    # 1. Smith incremental M_u (reference discretisation: 16 strips, 640 steps)
    # ------------------------------------------------------------------
    smith = {}
    for condition in ("sagging", "hogging"):
        r = analyse_condition(members, condition=condition,
                              strips=FIBRE_LEVELS[-1], steps=STEP_LEVELS[-1])
        props = r["properties"]
        cap = elastic_capacity(props, condition)
        smith[condition] = {
            "condition": condition,
            "compressed_fibre": CONDITION_COMPRESSED_FIBRE[condition],
            "M_u_smith_Nm": r["M_u_Nm"],
            "M_y_elastic_Nm": cap["M_y_Nm"],
            "M_u_over_M_y": r["M_u_Nm"] / cap["M_y_Nm"],
            "section_modulus_m3": cap["section_modulus_m3"],
            "ultimate_curvature": r["ultimate_curvature"],
            "ledger_residual": r["ledger_residual"],
            "peak_is_interior": r["peak_is_interior"],
            "fibres": r["fibres"],
            "curve": [(float(k), float(m)) for k, m in r["curve"]],
            "properties": props,
        }

    # ------------------------------------------------------------------
    # 2. Single-span panel analytical solution (controlling compression panels)
    # ------------------------------------------------------------------
    panels = {}
    for condition in ("sagging", "hogging"):
        fibre = CONDITION_COMPRESSED_FIBRE[condition]
        y_na = smith[condition]["properties"]["y_na_m"]
        compression = [m for m in members
                       if (m.y > y_na if fibre == "deck" else m.y < y_na)]
        # controlling panel = largest-area compression-side member
        controlling = max(compression, key=lambda m: m.total_area)
        panels[condition] = {
            "compressed_fibre": fibre,
            "controlling_member": controlling.name,
            "analytical": single_span_panel_analytical(
                controlling, young=STEEL_E, yield_stress=MILD_STEEL_YIELD),
        }

    # ------------------------------------------------------------------
    # 3. Comparison: M_u_smith vs M_u_analytical (sigma_u_panel * W)
    # ------------------------------------------------------------------
    comparison = {}
    for condition in ("sagging", "hogging"):
        p = panels[condition]["analytical"]
        sigma_u = p["sigma_u_panel_faulkner_perry_Pa"]
        W = smith[condition]["section_modulus_m3"]
        M_u_analytical = sigma_u * W
        M_u_smith = smith[condition]["M_u_smith_Nm"]
        rel = abs(M_u_analytical - M_u_smith) / M_u_smith
        comparison[condition] = {
            "condition": condition,
            "M_u_smith_Nm": M_u_smith,
            "M_u_analytical_Nm": M_u_analytical,
            "sigma_u_panel_Pa": sigma_u,
            "sigma_u_panel_over_yield": sigma_u / MILD_STEEL_YIELD,
            "section_modulus_m3": W,
            "relative_difference": rel,
            "relative_difference_percent": 100.0 * rel,
            "verdict_15pct": "PASS" if rel <= 0.15 else "FAIL",
        }

    # ------------------------------------------------------------------
    # 4. Grid sensitivity (Roache GCI, fibres and steps)
    # ------------------------------------------------------------------
    gci_rows = []
    for condition in ("sagging", "hogging"):
        fibre_values = {}
        for level in FIBRE_LEVELS:
            r = analyse_condition(members, condition=condition,
                                  strips=level, steps=STEP_LEVELS[-1])
            fibre_values[level] = r["M_u_Nm"]
        step_values = {}
        for level in STEP_LEVELS:
            r = analyse_condition(members, condition=condition,
                                  strips=FIBRE_LEVELS[-1], steps=level)
            step_values[level] = r["M_u_Nm"]
        fibre_gci = grid_convergence(*[fibre_values[l] for l in FIBRE_LEVELS])
        step_gci = grid_convergence(*[step_values[l] for l in STEP_LEVELS])
        gci_rows.append({
            "condition": condition,
            "compressed_fibre": CONDITION_COMPRESSED_FIBRE[condition],
            "fibre_levels": list(FIBRE_LEVELS),
            "fibre_values": {str(k): v for k, v in fibre_values.items()},
            "fibre_gci_percent": fibre_gci["gci_fine_percent"],
            "fibre_gci": fibre_gci,
            "step_levels": list(STEP_LEVELS),
            "step_values": {str(k): v for k, v in step_values.items()},
            "step_gci_percent": step_gci["gci_fine_percent"],
            "step_gci": step_gci,
            "verdict_3pct": ("PASS" if (fibre_gci["gci_fine_percent"] <= 3.0
                                        and step_gci["gci_fine_percent"] <= 3.0)
                             else "FAIL"),
        })

    # ------------------------------------------------------------------
    # 5. ULS utilisation against the A7 anchor (design-wave demand)
    # ------------------------------------------------------------------
    uls = {}
    for condition in ("sagging", "hogging"):
        demand = M_WS_ANCHOR_NM if condition == "sagging" else M_WH_ANCHOR_NM
        M_u = smith[condition]["M_u_smith_Nm"]
        uls[condition] = {
            "condition": condition,
            "M_wv_anchor_Nm": demand,
            "M_wv_anchor_kNm": demand / 1.0e3,
            "M_u_smith_Nm": M_u,
            "utilisation": demand / M_u,
            "verdict": "PASS" if demand <= M_u else "FAIL",
            "anchor": "A7 IACS UR S11 (anchors.json KVLCC2)",
        }

    # ------------------------------------------------------------------
    # 6. Criteria (machine-judged)
    # ------------------------------------------------------------------
    criteria = []
    for condition in ("sagging", "hogging"):
        c = comparison[condition]
        criteria.append({
            "id": f"C1-{condition}",
            "name": f"{condition}: |M_u_smith - M_u_analytical|/M_u_smith <= 15% "
                    "(Smith incremental vs single-span panel analytical)",
            "quantity": "M_u (N.m)",
            "value": c["M_u_smith_Nm"],
            "reference": c["M_u_analytical_Nm"],
            "reference_label": "sigma_u_panel * W (single-span panel analytical)",
            "rel_error": c["relative_difference"],
            "threshold": 0.15,
            "unit": "N.m",
            "verdict": c["verdict_15pct"],
            "pass": c["relative_difference"] <= 0.15,
            "honest_fail": False,
            "note": "external anchor A7 supplies the demand; the capacity comparison "
                    "is Smith vs single-span panel analytical",
        })
    for row in gci_rows:
        criteria.append({
            "id": f"C2-{row['condition']}",
            "name": f"{row['condition']}: Roache GCI of M_u <= 3% "
                    "(fibres {FIBRE_LEVELS}, steps {STEP_LEVELS})",
            "quantity": "GCI_fine (%)",
            "value": max(row["fibre_gci_percent"], row["step_gci_percent"]),
            "reference": 3.0,
            "reference_label": "grid-sensitivity criterion",
            "rel_error": max(row["fibre_gci_percent"], row["step_gci_percent"]) / 100.0,
            "threshold": 0.03,
            "unit": "%",
            "verdict": row["verdict_3pct"],
            "pass": row["verdict_3pct"] == "PASS",
            "honest_fail": False,
            "note": f"fibre GCI {row['fibre_gci_percent']:.4f}%, "
                    f"step GCI {row['step_gci_percent']:.4f}%",
        })
    for condition in ("sagging", "hogging"):
        u = uls[condition]
        criteria.append({
            "id": f"C3-{condition}",
            "name": f"{condition}: ULS utilisation M_wv(A7)/M_u_smith <= 1.0",
            "quantity": "utilisation",
            "value": u["utilisation"],
            "reference": 1.0,
            "reference_label": "unit utilisation",
            "rel_error": abs(u["utilisation"] - 1.0),
            "threshold": 1.0,
            "unit": "-",
            "verdict": u["verdict"],
            "pass": u["utilisation"] <= 1.0,
            "honest_fail": False,
            "note": "A7 anchor demand read from anchors.json (zero hand-copy)",
        })

    all_pass = all(c["pass"] for c in criteria)

    # ------------------------------------------------------------------
    # 7. Figures
    # ------------------------------------------------------------------
    # fig 1: moment-curvature (Smith) vs single-span analytical M_u
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for condition, color in (("sagging", "#2b6cb0"), ("hogging", "#e53e3e")):
        curve = smith[condition]["curve"]
        ks = [p[0] for p in curve]
        ms = [p[1] / 1.0e9 for p in curve]
        ax.plot(ks, ms, "-", color=color, lw=1.6,
                label=f"Smith {condition} (M_u={smith[condition]['M_u_smith_Nm']/1e9:.2f} GN·m)")
        mu_ana = comparison[condition]["M_u_analytical_Nm"] / 1.0e9
        ax.axhline(mu_ana, color=color, ls="--", lw=1.2,
                   label=f"single-span analytical {condition} (M_u={mu_ana:.2f} GN·m)")
    ax.set_xlabel("curvature (1/m)")
    ax.set_ylabel("moment (GN·m)")
    ax.set_title("KVLCC2 midship: Smith incremental M–κ vs single-span panel analytical M_u")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_moment_curvature.png"), dpi=80)
    plt.close(fig)

    # fig 2: panel strength comparison (Faulkner/Perry-Robertson vs Paik)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    conds = ("sagging", "hogging")
    x = np.arange(len(conds))
    wbar = 0.35
    fr = [panels[c]["analytical"]["sigma_u_panel_faulkner_perry_Pa"] / 1e6 for c in conds]
    paik = [panels[c]["analytical"]["paik"]["sigma_u_panel_Pa"] / 1e6 for c in conds]
    sy = MILD_STEEL_YIELD / 1e6
    ax.bar(x - wbar / 2, fr, wbar, label="Faulkner + Perry-Robertson (Smith anchor)",
           color="#2b6cb0")
    ax.bar(x + wbar / 2, paik, wbar, label="Paik-Thayamballi (2003)", color="#e53e3e")
    ax.axhline(sy, color="black", ls=":", lw=1, label=f"σ_y = {sy:.0f} MPa")
    for xi, (f, p) in enumerate(zip(fr, paik)):
        ax.text(xi - wbar / 2, f, f"{f:.1f}", ha="center", va="bottom", fontsize=9)
        ax.text(xi + wbar / 2, p, f"{p:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} ({panels[c]['controlling_member']})" for c in conds])
    ax.set_ylabel("panel ultimate stress (MPa)")
    ax.set_title("Single-span stiffened-panel collapse: two analytical closures")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_panel_strength.png"), dpi=80)
    plt.close(fig)

    # fig 3: grid convergence (GCI)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for row in gci_rows:
        levels = list(FIBRE_LEVELS)
        vals = [row["fibre_values"][str(l)] / 1e9 for l in levels]
        ax.plot(levels, vals, "o-", label=f"{row['condition']} fibres")
        ax.text(levels[-1], vals[-1], f"GCI={row['fibre_gci_percent']:.3f}%",
                ha="left", va="bottom", fontsize=8)
    ax.axhline(0.0, color="gray", lw=0.5)
    ax.set_xlabel("fibres per deep member")
    ax.set_ylabel("M_u (GN·m)")
    ax.set_title("M_u grid convergence (fibre axis)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_convergence.png"), dpi=80)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 8. Artifact
    # ------------------------------------------------------------------
    payload = {
        "mission": {
            "id": 28263,
            "week": "W53",
            "date": "2026-11-28",
            "repo": "TensorFEM",
            "topic": "ship-hull-girder-structure",
            "discipline": "structure",
            "criterion": "相对差 ≤15%（Smith 增量 vs 单跨加筋板压溃解析）；网格敏感性 ≤3%",
            "task": "paper-exp-ship-hull-girder-structure-5",
        },
        "provenance": {
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "script": "scripts/w53_hull_girder_ultimate_strength.py",
            "elapsed_s": round(time.time() - t_start, 1),
        },
        "anchors": {
            "A7": {
                "values": A7V,
                "citation": A7["citation"],
                "formula": A7.get("formula", ""),
                "verification": A7["verification"],
            },
            "provenance": {
                "path": ANCHORS_PATH,
                "sha256": _sha256(ANCHORS_PATH),
                "anchor_id": "A7",
            },
        },
        "hull_model": {
            "case": case.key,
            "label": case.label,
            "particulars": {"Lpp": case.Lpp, "B": case.B, "D": case.D,
                            "T": case.T, "Cb": case.Cb},
            "geometry_validation": geometry,
            "midship_scantlings": {
                "deck_thickness_final_m": closure.get("deck_thickness_final"),
                "UR_S11_closure": closure,
            },
            "material": {"E_Pa": STEEL_E, "sigma_y_Pa": MILD_STEEL_YIELD},
        },
        "smith_incremental": smith,
        "single_span_panel_analytical": panels,
        "comparison": comparison,
        "grid_sensitivity": gci_rows,
        "uls_utilisation": uls,
        "criteria": criteria,
        "criterion_summary": {
            "all_pass": all_pass,
            "n_criteria": len(criteria),
            "n_pass": sum(1 for c in criteria if c["pass"]),
            "n_fail": sum(1 for c in criteria if not c["pass"]),
            "worst_relative_difference_percent": max(
                c["relative_difference_percent"] for c in comparison.values()),
            "worst_gci_percent": max(
               (max(r["fibre_gci_percent"], r["step_gci_percent"]) for r in gci_rows)),
        },
        "honest_failures": [],
        "artifact_paths": {
            "main": ARTIFACT,
            "figures": {
                "fig_moment_curvature": os.path.join(OUT_DIR, "fig_moment_curvature.png"),
                "fig_panel_strength": os.path.join(OUT_DIR, "fig_panel_strength.png"),
                "fig_convergence": os.path.join(OUT_DIR, "fig_convergence.png"),
            },
        },
    }

    with open(ARTIFACT, "w") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)

    print(f"artifact written: {ARTIFACT}")
    print(f"sha256: {_sha256(ARTIFACT)}")
    print(f"all criteria pass: {all_pass}")
    for c in criteria:
        print(f"  {c['id']}: {c['verdict']}  (rel={c['rel_error']:.4f})")


if __name__ == "__main__":
    main()
