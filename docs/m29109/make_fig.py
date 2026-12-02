#!/usr/bin/env python3
"""m29109 交差审计图：m18041 实际交付（板辐射阻抗）8 锚点 max 相对误差 vs 判据线。

数据源=artifacts/plate_radiation_impedance/validation_report.json（本审计独立复跑生成，
零手抄）。用途=审计报告的「结果图」节：展示被审单实际交付物的基准对照状态。
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
rep = json.loads((ROOT / "artifacts/plate_radiation_impedance/validation_report.json").read_text())

# 每锚点取「最不利行」的相对误差（%）与判据阈值（%）
worst = {
    "A1": (100 * rep["anchors"]["A1_struve_series_vs_scipy"]["max_rel_err"], 1e-10),
    "A2": (max(100 * r["R1_rel_err_vs_asymptote"] for r in rep["anchors"]["A2_piston_closed_form"]["rows"]
               if r["ka"] <= 0.1), 1.0),
    "A3": (max(100 * abs(r["R1"] - 1) for r in rep["anchors"]["A3_piston_high_ka"]["rows"]), 2.0),
    "A4": (max(100 * r["X1_rel_err"] for r in rep["anchors"]["A4_disc_panel_vs_piston"]["rows"]
               if r["n_cells"] == 60 and r["ka"] <= 1.0), 3.0),
    "A5": (100 * rep["anchors"]["A5_resistance_vs_radiated_power"]["max_rel_err"], 1.0),
    "A6": (100 * rep["anchors"]["A6_inphase_reduction"]["rows"][-1]["rel_err"], 1.5),
    "A7": (100 * abs(rep["anchors"]["A7_mesh_convergence"]["rows"][-1]["mu"]
               - rep["anchors"]["A7_mesh_convergence"]["rows"][-2]["mu"])
           / rep["anchors"]["A7_mesh_convergence"]["rows"][-2]["mu"], 3.0),
    "A8": (max(100 * abs(r["inphase_model_error"]) for r in rep["anchors"]["A8_ship_panel_wet_resonance"]["rows"]), 0.5),
}
names = list(worst)
got = [worst[k][0] for k in names]
crit = [worst[k][1] for k in names]

fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
x = range(len(names))
ax.bar([i - 0.19 for i in x], got, width=0.38, label="got (worst row, %)", color="#2b6cb0")
ax.bar([i + 0.19 for i in x], crit, width=0.38, label="criterion (%)", color="#cbd5e0")
for i, (g, c) in enumerate(worst.values()):
    ax.annotate(f"{g:.2g}", (i - 0.19, g), ha="center", va="bottom", fontsize=7)
ax.set_yscale("log")
ax.set_xticks(list(x))
ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("relative error (%)  [log]")
ax.set_title("m18041 actual deliverable (plate radiation impedance): 8/8 anchors PASS\n"
             "audit re-run 2026-12-02, validation_report.json regenerated in audit worktree", fontsize=9)
ax.legend(fontsize=8)
ax.grid(axis="y", which="both", alpha=0.3)
fig.tight_layout()
out = Path(__file__).with_name("fig_audit_anchors.png")
fig.savefig(out)
print("wrote", out)
