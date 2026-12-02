#!/usr/bin/env python
"""Print the current verdict table from the committed three-grid plate bundle."""
import json
from pathlib import Path

bundle = Path(__file__).resolve().parents[1] / "docs/assets/gap_pp3_3grid_results.json"
meshes = json.loads(bundle.read_text())["meshes"]
print("| 网格 | 单元 | 自由度 | 弹性偏置 | 首次屈服 (MPa) | 原始偏差 | 路径极限估计 (MPa) | 相对屈服线上限 | 零压残余挠度 (mm) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for name, m in sorted(meshes.items(), key=lambda item: item[1]["elements"]):
    limit = m["limit_load_measured"]
    limit_mpa = f"{limit / 1e6:.4f}" if limit is not None else "待定"
    error = m["limit_load_error_vs_ub"]
    limit_error = f"{100 * error:+.2f}%" if error is not None else "待定"
    residual = f"{1000 * m['permanent_deflection']:.3f}" if m["permanent_set_valid"] else "卸载未完成"
    print(f"| {name} | {m['elements']} | {m['dofs']} | {100 * m['elastic_bias']:+.2f}% "
          f"| {m['first_yield_factor'] / 1e6:.4f} | {100 * m['first_yield_error']:+.2f}% "
          f"| {limit_mpa} | {limit_error} | {residual} |")
