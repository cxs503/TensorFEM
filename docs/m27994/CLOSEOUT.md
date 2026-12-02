# W50 销项：cook-membrane-stress-recovery · 任务2 网格收敛与单元对比

> mission 27994 · TensorFEM · research_plan `cook-membrane-stress-recovery` · task-2
> 判据：达标（PASS）——非 honest-FAIL。报告已 POST /tensor/reports（id 26294）。

## 1. 任务与判据

| 项 | 内容 |
|---|---|
| 任务 | 网格收敛与单元对比：≥4 档网格 × 2 单元类型，算位移与应力，做收敛与外推 |
| 判据1 | 最细档位移相对参考偏差 ≤3% |
| 判据2 | 收敛率与外推值报出（GCI） |
| 判据3 | 单元间差异量化 |
| 目标工件 | `benchmarks/cook_membrane/convergence.json` |
| 依赖 | 任务1 锚件 `benchmarks/cook_membrane/anchor.json`（m28265）已在盘 |

## 2. 工件状态

`benchmarks/cook_membrane/convergence.json`（前序单 m28266 落盘，本单只读+独立复跑验证）：

- **4 档网格**：n = 8 / 16 / 32 / 64（h~1/n，比 2）
- **3 条单元路径**（≥2 类）：`tensorfem_q4`（生产 Q4 双线性 2×2 Gauss）、
  `skfem_quad2`（scikit-fem ElementQuad2 双二次，第三方）、`tensorfem_q8`（仓内独立 Q8
  serendipity 3×3 Gauss）
- **指标**：u_y(48,52) 位移 + 5 个内部材料点 von Mises 应力探针 + 节点恢复场最大值
- **收敛分析**：最细 3 档 Richardson 外推 + Roache GCI（安全因子 1.25）
- **单元间差异**：每档跨单元最大相对差（spread）

## 3. 判据机判（convergence.json → verdicts）

| 判据 | 结果 | 关键数字 |
|---|---|---|
| 1 最细档位移 ≤3% | **PASS** | Q4 n=64 u_y=23.9245，偏差 **0.148%**；skfem_quad2 0.021%；Q8 0.012%（参考 23.96） |
| 2 收敛率+GCI 报出 | **PASS** | Q4 观测收敛阶 **1.86**，Richardson 外推 **23.9653**，GCI(fine,rel) **0.213%** |
| 3 单元间差异量化 | **PASS** | u_y 跨单元最大相对差 **8.36%(n=8) → 0.17%(n=64)** |
| 总体 | **PASS** | 三判据全过 |

## 4. 独立复跑验证（本单新增）

三条单元路径全部重算，逐档与已落盘值对账（u_y(48,52)）：

| 单元路径 | 复跑环境 | 最大相对差 |
|---|---|---|
| tensorfem_q4 | 集群 run_compute cj6759（node n330，stage_dir=本工作树） | ≤1.8e-8 |
| skfem_quad2 | 本机重跑（skfem 12.0.2） | 0.0（机器精度） |
| tensorfem_q8 | 集群 run_compute cj6760（node n330） | ≤9.0e-14 |

对账达机器精度 → 已落盘工件**可复现、非手抄**。复跑原始输出：
`artifacts/cook_membrane_convergence_verify_q8.json`（Q8 全档）、`/tmp/verify_skfem.json`（skfem 全档）。

## 5. 注意点

- Q4 粗档偏软（n=8 偏差 -7.85%）是双线性单元在畸变网格上的已知行为，非求解器缺陷；
  二次单元 n=8 即 <0.5%。
- 夹持角 (0,44) 奇异，vm_max 只作量级对照；精度声明只落在 5 个远离奇异的内部探针点。
- 外部锚 23.96 只标定位移响应；应力参考来自仓内独立 Q8 参考件，本单不重复其点值审计。
- 集群节点未装 scikit-fem，skfem_quad2 路径在本机重跑（版本一致）；Q4/Q8 在集群重跑。

## 6. 结论

任务2 三判据全部 PASS，目标工件在位且经独立复跑验证可复现 → **销项（PASS）**。
报告（六要素，含 6 图）已 POST /tensor/reports id 26294。
