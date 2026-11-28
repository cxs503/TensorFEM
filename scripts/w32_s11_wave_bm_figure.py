#!/usr/bin/env python
"""W53 · ship-hull-girder-structure · S11 wave bending moment comparison figure.

Figure (report six-element item 4): two ships (KCS / KVLCC2) M_wh / M_ws
platform implementation vs anchor A7 closed-form, with |M_ws|/M_wh ratio and
the Cb<0.9625 sagging-dominant region annotated.
All numbers read from papers/data/w32-2026-11-16/structure/s11_wave_bm.json
(programmatic injection, zero hand-copy).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ART = json.loads(
    (REPO / "papers" / "data" / "w32-2026-11-16" / "structure" / "s11_wave_bm.json")
    .read_text()
)

OUT_DIR = REPO / "artifacts" / "w32-s11-wave-bm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = ART["platform"]["rows"]
anchor = ART["anchors"]["A7"]["values"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ---- left: M_wh / M_ws platform vs anchor (GN.m) ----
ships = [r["ship"] for r in rows]
x = range(len(ships))
for i, r in enumerate(rows):
    ship = r["ship"]
    a = anchor[ship]
    p_wh = r["M_wh_kNm"] / 1e6
    p_ws = r["M_ws_kNm"] / 1e6
    a_wh = a["M_wh_kNm"] / 1e6
    a_ws = abs(a["M_ws_kNm"]) / 1e6
    w = 0.35
    axes[0].bar(i - w / 2, p_wh, w, label=f"{ship} M_wh platform", color="#1f77b4")
    axes[0].bar(i + w / 2, p_ws, w, label=f"{ship} M_ws platform", color="#ff7f0e")
    axes[0].plot([i - w / 2, i - w / 2], [0, a_wh], "k--", lw=1)
    axes[0].plot([i + w / 2, i + w / 2], [0, a_ws], "k--", lw=1)
    axes[0].text(i - w / 2, a_wh * 1.02, f"anchor {a_wh:.1f}", ha="center", fontsize=8)
    axes[0].text(i + w / 2, a_ws * 1.02, f"anchor {a_ws:.1f}", ha="center", fontsize=8)
axes[0].set_xticks(list(x))
axes[0].set_xticklabels(ships)
axes[0].set_ylabel("Wave bending moment (GN.m)")
axes[0].set_title("M_wh / M_ws: platform vs anchor A7 closed form")
axes[0].legend(fontsize=8, loc="upper left")
axes[0].grid(axis="y", alpha=0.3)

# ---- right: |M_ws|/M_wh ratio and Cb<0.9625 sagging-dominant region ----
ratios = [r["abs_M_ws_over_M_wh"] for r in rows]
cbs = [r["Cb"] for r in rows]
axes[1].bar(x, ratios, 0.5, color=["#2ca02c", "#2ca02c"])
axes[1].axhline(1.0, color="k", ls="--", lw=1, label="|M_ws|=M_wh")
axes[1].axhspan(1.0, max(ratios) * 1.05, color="#2ca02c", alpha=0.08)
for i, (r, cb) in enumerate(zip(ratios, cbs)):
    axes[1].text(
        i, r * 1.02, f"|M_ws|/M_wh={r:.4f}\nCb={cb}", ha="center", fontsize=9
    )
axes[1].set_xticks(list(x))
axes[1].set_xticklabels(ships)
axes[1].set_ylabel("|M_ws| / M_wh")
axes[1].set_title("Sagging-dominant region (Cb<0.9625 => |M_ws|>M_wh)")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.3)

fig.suptitle(
    "IACS UR S11 longitudinal wave bending moment: platform vs closed-form anchor A7 (mission 28261)",
    fontsize=12,
)
fig.tight_layout(rect=[0, 0, 1, 0.95])

out = OUT_DIR / "s11_wave_bm_comparison.png"
fig.savefig(out, dpi=150)
print(f"figure: {out} ({out.stat().st_size} bytes)")
