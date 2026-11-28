# W53 · 船体梁总纵极限强度：Smith 增量迭代 vs 单跨加筋板压溃解析

> 仓库 TensorFEM · 任务 28263（paper-exp-ship-hull-girder-structure-5）· 学科域：结构
> 工件：`papers/data/w32-2026-11-16/structure/ultimate_strength.json`（主工件）
> 图：`artifacts/w53-hull-girder-ultimate/fig_{moment_curvature,panel_strength,convergence}.png`
> 报告：POST /tensor/reports → id **25207**
> 复现：`python3 scripts/w53_hull_girder_ultimate_strength.py`

## 判据（逐条机判，数字从工件直读）

| 判据 | 量值 | 阈值 | 判决 |
|---|---|---|---|
| C1-sagging | \|M_u_smith − M_u_analytical\|/M_u_smith = **1.75%** | ≤15% | **PASS** |
| C1-hogging | 同上 = **7.21%** | ≤15% | **PASS** |
| C2-sagging | 纤维 GCI **0.177%** · 曲率步 GCI **0.000%** | ≤3% | **PASS** |
| C2-hogging | 纤维 GCI **0.054%** · 曲率步 GCI **0.000%** | ≤3% | **PASS** |
| C3-sagging | ULS 利用率 M_wv(A7)/M_u = **0.676** | ≤1 | **PASS** |
| C3-hogging | ULS 利用率 = **0.438** | ≤1 | **PASS** |

`criterion_summary.all_pass = true`（6/6）。

## 核心数字（零手抄，从工件直读）

- KVLCC2 中剖面（L=320 m, B=58 m, D=30 m, Cb=0.8095，Cb 积分误差 1.4e-16）：
  - **Smith 增量** M_u = 15.69 GN·m（sagging）/ 22.42 GN·m（hogging），M_u/M_y = 0.693 / 0.719；
  - **单跨加筋板压溃解析**（控制受压板：sagging→甲板、hogging→船底）：
    σ_u_panel = 159.9 MPa（0.68 σ_y，Faulkner+Perry-Robertson min 机制），
    M_u_analytical = σ_u_panel × W = 15.42 / 20.80 GN·m；
  - 相对差 **1.75% /755 7.21%**（≤15% 工程判据）；
- **网格敏感性**：Roache GCI（F_s=1.25, r=2）纤维轴最差 0.177%、曲率步轴 0.000%（≤3%）；
- **A7 锚 ULS**：M_ws=10.60 GN·m / M_wh=9.82 GN·m（anchors.json 直读），利用率 0.676 / 0.438（≤1）。

## 关键发现（缺陷修复）

单跨加筋板压溃解析的 `σ_u_panel` 必须取 **min(板场+纵骨面积加权均值, Perry-Robertson 柱, σ_y)**——
纵骨柱是控制机制（deck 柱 σ_u=159.9 MPa < 板场 235 MPa）。若用面积加权均值会高估 29%（sagging），
与 Smith 引擎 `panel_component_law` 的 min 闭合不一致；本单已按 min 机制闭合，两法相对差收敛到 <8%。

## 局限

- 平面截面假设（无剪切滞后/扭转/断裂）；scantlings 为参数化 CSR 一致重建；
- 单工况（均质装载油船）提供 M_sw，中拱静水为零；
- Paik-Thayamballi 闭合（β<1 时 σ_y 控制）为独立文献交叉校验，非主判据。
