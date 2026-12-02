# W50 · 船体梁总纵极限强度：Smith 增量迭代 vs 单跨加筋板压溃解析（research_plan 销项）

> 仓库 TensorFEM · 任务 28002（paper-exp-ship-hull-girder-structure · research_plan 销项）· 学科域：结构
> 工件：`artifacts/w40-ship-hull-girder-structure/ultimate_strength.json`（主工件，绝对路径
> `/root/tp-agent/work/m28002/artifacts/w40-ship-hull-girder-structure/ultimate_strength.json`）
> CSV：`artifacts/w40-ship-hull-girder-structure/ultimate_strength.csv` · `criteria_table.csv`
> 图：`artifacts/w40-ship-hull-girder-structure/fig_{moment_curvature,comparison,convergence}.png`
> 论文线归档：`papers/data/w32-2026-11-16/structure/ultimate_strength.json`（一致性 **True**，KVLCC2 M_u 差 0.00e+00%）
> 报告：POST /tensor/reports → id **26282**
> 复现：`python3 scripts/w50_hull_girder_ultimate_strength.py`（本机 <10 min 短测试，86.5 s）

## 系综

4 船型 × 2 工况 = 8 载荷工况（KVLCC2 / Capesize BC / Aframax tanker / Panamax BC；
sagging=甲板受压、hogging=船底受压）。参考离散 16 条纤维 × 640 曲率增量。

## 判据（逐条机判，数字从工件直读，零手抄）

| 判据 | 量值（最差） | 阈值 | 判决 |
|---|---|---|---|
| C1 相对差 \|M_u_smith − M_u_analytical\|/M_u_smith | **7.21%**（KVLCC2 hogging） | ≤15% | **PASS**（8/8） |
| C2 能量残差（Smith 解） | **7.63e-04%** | <5% | **PASS**（8/8） |
| C3 ULS 利用率 M_wv(A7)/M_u | **0.676**（KVLCC2 sagging） | ≤1 | **PASS**（8/8） |
| C4 Roache GCI（纤维+曲率步） | **0.177%** | ≤3% | **PASS**（8/8） |

`criterion_summary.all_pass = true`（**32/32**）。

## 核心数字（零手抄，从工件直读）

| 船型 | 工况 | M_u_smith [GN·m] | M_u_analytical [GN·m] | σ_u_panel [MPa] | σ_u/σ_y | 相对差 |
|---|---|---|---|---|---|---|
| kvlcc2 | sagging | 15.693 | 15.418 | 159.9 | 0.681 | **1.75%** |
| kvlcc2 | hogging | 22.416 | 20.799 | 156.7 | 0.667 | **7.21%** |
| capesize_bc | sagging | 10.452 | 10.227 | 164.8 | 0.701 | **2.16%** |
| capesize_bc | hogging | 14.811 | 13.846 | 160.2 | 0.682 | **6.51%** |
| aframax_tanker | sagging | 7.555 | 7.424 | 164.8 | 0.701 | **1.73%** |
| aframax_tanker | hogging | 11.099 | 10.631 | 160.2 | 0.682 | **4.22%** |
| panamax_bc | sagging | 5.201 | 4.927 | 164.8 | 0.701 | **5.25%** |
| panamax_bc | hogging | 7.324 | 6.832 | 160.2 | 0.682 | **6.73%** |

- **网格敏感性**：Roache GCI（F_s=1.25, r=2）纤维轴最差 0.177%、曲率步轴 0.000%（≤3%）；
- **A7 锚 ULS**：各船型 M_wv（IACS UR S11 闭式，anchors.json 直读）全部 ≤ M_u_smith（利用率 ≤0.676）。

## 关键发现

- 单跨加筋板压溃解析的 `σ_u_panel` 取 **min(板场+纵骨面积加权均值, Perry-Robertson 柱, σ_y)**——
  纵骨柱是控制机制（KVLCC2 deck 柱 σ_u=159.9 MPa < 板场 235 MPa）；与 Smith 引擎
  `panel_component_law` 的 min 闭合同构，两法相对差收敛到 <8%；
- **hogging 相对差系统性大于 sagging**（7.21% vs 1.75%）：船底受压时控制板为底部板架，
  其柱屈曲软化对 M_u 的折减更大——物理趋势，非数值误差；
- 论文线归档一致性：W53 已归档 `papers/data/w32-2026-11-16/structure/ultimate_strength.json`
  与本次实跑 KVLCC2 M_u 逐点一致（Δ=0.00e+00%）。

## 局限

- 平面截面假设（无剪切滞后/扭转/断裂）；scantlings 为参数化 CSR 一致重建；
- Paik-Thayamballi 闭合（β<1 时 σ_y 控制）为独立文献交叉校验，非主判据；
- 本单为 research_plan 销项：判据达标（32/32 PASS），无 honest FAIL 项。
