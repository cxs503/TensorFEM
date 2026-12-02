# 交差核验审计 m21532：XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION（TensorFEM）——三件套核验+基准裁判，判级 L2 落表（verdict id=1004）

## 1. 案例介绍（物理背景/几何/参数）

被审对象 m21532（status=succeeded，PR 1257 已并入 main）：Shan-Chen 伪势 LBM（D2Q9、SRT 碰撞、Guo 2002 外力、指数伪势 psi=rho0(1-exp(-rho/rho0))）中圆形液滴的 Young-Laplace 压力标定。参考律为 dP = sigma/R（Young-Laplace；热力学状态方程取 Yuan & Schaefer 2006, Phys. Fluids 18, 042101）。几何：64×64 周期域内半径 R=8/12/16/20/24（格点单位）的液滴，每半径平衡 3000 步。参数（程序化注入自 results.json 的 config 段，零手抄）：

| 参数 | 值 |
|---|---|
| 域 | 64 × 64 周期（格点） |
| 相互作用 g_ab = g_ba | 5.0（无量纲） |
| rho_in / rho_out | 1.4 / 0.2（格点密度单位） |
| tau_a = tau_b | 1.0（无量纲） |
| 平衡步数 | 3000 步/半径 |
| 液滴半径 | 8, 12, 16, 20, 24（格点单位） |

本单 m29209 为交差核验单（非重做）：逐项核验收三件套是否真存在，基准判据为唯一裁判。

## 2. 怎么做的（审计方法/流程/工具链）

1. 取证：读 m21532 的 mission result（tensor_missions）、tensor_reports（mission_id=21532 共 0 行，未发布报告；仓内 docs 文档 8 节充当报告）、当前 main 工作树（PR 1257 交付物均在树内）。
2. 基准裁判：对 tensor_benchmark_cases 按 anchor_slug 查询 → **0 行**（该锚点未注册基准案例，裁判表无法机器确认）。
3. repro_cmd 可执行性：原命令路径（/srv/tensor/agent/work/m21532）已随工作树清理失效；改为从仓库根执行 `PYTHONPATH=src python examples/lbm_shan_chen_laplace_pressure_xval.py`，递交集群作业 cj6933（节点 n330，4 核，rc=0），取回工件与提交树 results.json 逐键比对。
4. 测试复跑：pytest 对 tests/test_lbm_shan_chen_mcmp.py 全量 → **35 passed**（70.1 s，当前 main）。
5. 判级 L0-L5 并按 owner 任务榜令落表 tensor_maturity_verdicts。

## 3. 计算结果（数字表，程序化注入自 results.json，零手抄）

拟合质量 R2 = 0.9881（无量纲）；表面张力估计 sigma = 0.0366（格点压力单位）；墙钟 76.7 s。

| R | dP measured | dP Laplace fit | error % | 15% gate |
|---|---|---|---|---|
| 8 | 0.006394 | 0.004579 | 28.40 | FAIL |
| 12 | 0.004852 | 0.003052 | 37.09 | FAIL |
| 16 | 0.003869 | 0.002289 | 40.82 | FAIL |
| 20 | 0.003784 | 0.001831 | 51.60 | FAIL |
| 24 | 0.003313 | 0.001526 | 53.94 | FAIL |

审计复跑 cj6933 与提交树 results.json 逐键比对：**0 个数值键差异 > 1e-9**（sigma、R2、逐半径 dP 与误差全部逐位一致，墙钟同为 76.7 s）——交付数字可逐位复现。

## 4. 结果图

图 1（见发布报告 id=26560 内嵌图；本文件为文本版）：左=实测 dP 与 Laplace 拟合线（R2=0.9881）；右=逐点误差对 15% 验收门（5/5 点超门）。由 results.json 经 matplotlib 程序化生成。

## 5. 注意点（坑/局限/适用范围）

- 基准裁判表 tensor_benchmark_cases 对该锚点 0 行：锚点未注册基准案例，「基准判据唯一裁判」在本锚点缺位，只能以仓内自洽参考（Young-Laplace 律 + 同数据拟合 sigma）裁判——sigma 由同一组 dP 数据拟合再回代，属自指参考，只验证标度律（dP 正比于 1/R），不构成绝对标定。
- 文档 repro_cmd 中的工作树路径已失效（工作树被清理），命令本体在任意检出根可执行（本审计已验证）；建议后续交付把 repro_cmd 写成检出根相对路径。
- m21532 未向 tensor_reports 发布报告（0 行），仓内 8 节文档（问题设定/方法/参数/结果/图/误差/失败模式/复现）充当报告，六段齐全。
- 逐点误差 28.40%–53.94% 的成因文档已归因：3000 步未完全平衡（共存密度仍在漂移、伪流平台 ~2.5e-3、外侧压力剖面未平）；文档如实标 honest-FAIL (partial)，未粉饰。
- 测试面：交付时 mission result 记 5 个单测；当前 main 该测试文件已扩至 35 个测试且全绿（后续轮次扩充），不构成对 m21532 交付物的加分。

## 6. 误差判定（关键量 vs 基准，逐项）

| 判据 | got | 门限 | 判定 |
|---|---|---|---|
| Laplace 拟合 R2（无量纲） | 0.9881 | ≥ 0.95 | PASS |
| 逐点 Laplace 误差（%） | 28.40 / 37.09 / 40.82 / 51.60 / 53.94 | < 15 | FAIL（5/5 点） |
| 基准裁判表行数 | 0 | ≥ 1 才可机器确认 | 缺位 |

**是否 <3%？否。** 主判据（逐点 Laplace 误差）28.40%–53.94%，远超 3% 生态自标与 15% 验收门；仅 R2 标度律判据通过。

**判级：L2（独立功能实现）**。依据：真代码输入→计算→输出（求解器 lbm_shan_chen_mcmp.py 的 ShanChenMCMP 类与 pressure_field 方法 + xval 驱动脚本），完整算例+误差分析+逐位可复现（cj6933 复跑 0 差异），测试 35 绿；但主判据 FAIL 且锚点未注册基准案例，L4（基准验证）不成立；xval 驱动为独立算例脚本、未接入主求解路径，L3 亦不成立。虚标差异已写明：交付自述「R2=0.988 (Laplace scaling verified)」属实，但逐点 28–54% 超门，honest-FAIL (partial) 定性准确。

**落表**：tensor_maturity_verdicts id=1004（repo=TensorFEM, scope=m21532 XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION, mission_id=29209, level=2, verdict_by=board-audit），evidence 含 impl_files/entry/run_artifacts/tests/integration_callers/benchmark/repro_cmd/external_anchor 八键真实指针。


---
发布版报告: tensor_reports id=26560 (mission_id=29209)
verdict: tensor_maturity_verdicts id=1004 (level=2, verdict_by=board-audit)
