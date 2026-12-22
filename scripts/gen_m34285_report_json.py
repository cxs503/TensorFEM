"""Build /tmp/report.json for the m34285 paper-level report (API submission)."""
import base64
import json
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "m34285")
MARKDOWN = open(os.path.join(OUT, "REPORT.md")).read()

figures = []
for name, caption in [
    ("fig_temperature.png", "Harmonic ice-sheet temperature T (del^2 T = 0), peak at top-centre (L/2, L)"),
    ("fig_sigma1.png", "Max principal stress sigma_1 field; red star = crack / max-stress element (grid distance 0)"),
    ("fig_convergence.png", "Left: C6 mesh convergence (peak sigma_1 vs n, monotone, fine/medium 3.99%); Right: C4 dT linearity (sigma_1 vs |dT|, 6x over 5-30 K)"),
]:
    with open(os.path.join(OUT, name), "rb") as fh:
        figures.append({"name": name, "caption": caption, "png_base64": base64.b64encode(fh.read()).decode()})

report = {
    "title": "Ice-Sheet Thermal-Stress Cracking Validation Surface (m34285): T -> eps_th -> sigma -> sigma_1 -> crack",
    "summary": "TensorFEM 新增冰盖热应力致裂验证面：稳态热传导 del^2T=0 -> 热应变 -> 平面应力 Q4 热应力 -> Rankine 最大主应力 -> 开裂判据。六项机器验收判据 C1-C6 全部 PASS（C1/C2/C4 机器零，C6 单调收敛 3.99%），附 3 张图与零手抄 results.json。",
    "scenario_key": "IN422-W4-N01",
    "mission_id": 34285,
    "tags": ["TensorFEM", "ice-sheet", "thermal-stress", "cracking", "validation-surface", "thermo-mechanical"],
    "markdown": MARKDOWN,
    "figures": figures,
}

with open("/tmp/report.json", "w") as fh:
    json.dump(report, fh)
print("report.json written,", os.path.getsize("/tmp/report.json"), "bytes")
