# m18041 交差审计（锚点 FEAT-CONTEXT-CRAFT）：锚点验收三件套缺失，判 L0

审计单 m29109（board-audit）· 被审单 m18041（TensorFEM，succeeded）· 2026-12-02

## ① 案例介绍（审计对象与判据）

被审单 m18041 由任务榜按功能总账锚点 **FEAT-CONTEXT-CRAFT**（干货工程：任务干货包协议 +
三层记忆压缩策略（信息策展））派发，repo=TensorFEM，终态 succeeded。owner 2026-11-11 任务榜令：
结榜要回来交差——本单为交差核验，非重做。

锚点验收判据（feature_ledger，status=open，审计时点原文）：

> ①干货包=工作包按任务类型带足当次决策所需（KO/负面知识/同域verdict/容差判据）且仅带这些，
> token 预算+密度判据成文；②三层记忆(全局bootstrap/席位个体/knowledge_base)压缩策略：
> 留去规则+压缩节奏+use_count衰减+遗忘日志；③A/B 实证=注入干货包 vs 裸单的完成质量对照≥40 单。

基准裁判判据（本单任务书指定）：`SELECT case_name,metric,tolerance FROM
tensor_benchmark_cases WHERE anchor_slug='FEAT-CONTEXT-CRAFT'` 逐项核 got 是否在容差内；
报告六段齐全性；验收三件套（run_artifacts 文件 / benchmark ref vs got 数值 / repro_cmd 可执行）。

## ② 怎么做的（取证方法）

1. **mission 账**：API GET /tensor/missions/18041 取 result/headline/changed_files/on_disk_changes；
   psql（postgres 角色，Unix socket）核 tensor_dev_missions、feature_ledger、
   tensor_benchmark_cases、tensor_maturity_verdicts。
2. **工作树**：/root/tp-agent/work/m18041 已回收（不存在）；改在审计工作树
   /root/tp-agent/work/m29109（TensorFEM main，含 PR 903 合并提交 e9371be8）独立复跑。
3. **独立复算**：`python3 -m pytest tests/test_plate_radiation_impedance.py -q` →
   12 passed（首跑 11 passed+1 skipped，skip 因 validation 工件未入库；复跑 benchmark 生成工件后 12/12）；
   `PYTHONPATH=src python3 benchmarks/plate_radiation_impedance.py` → 8/8 PASS，
   gated_anchors_passed=True，15.15 s，重新生成 artifacts/plate_radiation_impedance/validation_report.json。
4. **报告核**：API GET /tensor/reports/16957，六段标题 ①–⑥ 齐全；关键数字逐项对
   validation_report.json 复算（见 ③⑥）。
5. **锚点旁证**：同锚点他单 m15946（TensorPlatform，succeeded）、m17171（TensorBEM，succeeded）、
   m18119（TensorPlatform，failed，llm_error 未 finish）的 result 与落盘文件核对。

## ③ 计算结果（审计发现，全部 SQL/复跑溯源）

| # | 核验项 | 结果 | 溯源 |
|---|---|---|---|
| F1 | m18041 是否交付锚点功能（干货包协议/三层记忆压缩/A/B） | **否**。mission 自身 result.headline 承认 pivot：锚点验收属 TensorPlatform 共性机制，2026-11-02 控仓令禁求解器席动 TensorPlatform，故改做板辐射阻抗 | tensor_dev_missions.id=18041 result->>'headline' |
| F2 | 锚点基准算例登记 | **0 行**：`tensor_benchmark_cases WHERE anchor_slug='FEAT-CONTEXT-CRAFT'` 无记录，基准裁判无 ref 值可裁 | psql 查询（本单任务书指定 SQL） |
| F3 | 锚点 run_artifacts | **不存在**：m18041 工作树已回收；合并提交 e9371be8 的 8 个文件中无锚点工件（artifacts/plate_radiation_impedance/validation_report.json 被门禁滤除，未入库） | git show e9371be8 --stat |
| F4 | 锚点 repro_cmd | **不存在**：无任何针对锚点验收的可复现命令 | 工作树/仓库全量核对 |
| F5 | 锚点总账状态 | feature_ledger FEAT-CONTEXT-CRAFT **status=open**（未消账） | psql feature_ledger |
| F6 | 锚点功能实际交付方 | m15946（TensorPlatform：config/context_package.v1.json 落盘、12 测试、A/B N=82、report#15077）与 m17171（TensorBEM：tools/context_craft 7 模块落盘、25 测试、40 单 A/B） | 两单 result->>'checks' + 生态仓文件存在性 |
| F7 | m18041 实际交付物（板辐射阻抗）真实性 | **真**：12/12 测试、8/8 锚点 PASS、gated_anchors_passed=True，审计工作树独立复跑通过（15.15 s） | 本单复跑 + validation_report.json |
| F8 | 报告 16957 六段 | ①–⑥ 齐全；关键数字（A4 0.039%/1.71%、A5 0.41%、A6 1.27%、A8 0.07%、ka=2 电抗 4.19% 超线如实申报）与复算一致 | API GET /tensor/reports/16957 + 复算 |

## ④ 结果图

图 1（fig_audit_anchors.png）：m18041 **实际交付物**（板辐射阻抗，非锚点功能）8 锚点最不利行
相对误差 vs 判据线（对数轴）。数据=审计工作树独立复跑生成的 validation_report.json，零手抄。
本单为纯审计任务，无场量云图；被审单报告 16957 已含 3 张场量/对拍图（fig1–fig3）。

## ⑤ 注意点（局限与适用范围）

1. **级别=功能实质，非报告质量**：m18041 报告 16957 六段齐全、数字真实，但其对象是板辐射阻抗
   （另一功能，无独立总账锚点），对 FEAT-CONTEXT-CRAFT 锚点的功能实质为零。
2. **基准裁判空转**：锚点未登记任何 tensor_benchmark_cases，验收①②③均无机器可裁的 ref 值——
   这是锚点侧的登记欠账（m15946/m17171 交付后亦未补登记），非 m18041 独有。
3. **总账未消账**：锚点功能已由 m15946/m17171 实质交付，但 feature_ledger 仍 open；
   m18041 的 pivot 决策本身合规（goal 允许次优项），但其转派单 m18119 failed（llm_error），
   锚点闭环（总账消账+基准登记）无人完成。
4. 本审计不重做锚点功能；返修轮由 maturity_gate 机制自动开线（gate_level≤1 且原单 succeeded）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

**锚点 FEAT-CONTEXT-CRAFT 范围（本 verdict 对象）**：无 got 数值可判——锚点验收三件套
（run_artifacts / ref vs got / repro_cmd）全部缺失，基准算例 0 行。**不满足验收，判 L0。**

**m18041 实际交付物（板辐射阻抗，供返修/后续审计参考）**，审计独立复跑 vs 判据：

| 锚点 | got（最不利行） | 判据 | 是否达标 |
|---|---|---|---|
| A1 Struve 级数 vs scipy | 1.4e-14 | <1e-12 | 是（<3%） |
| A2 活塞闭式低 ka 渐近 | 0.27%（ka≤0.1 最大） | <1% | 是（<3%） |
| A3 高 ka 活塞 | 0.87%（\|R1−1\| 最大） | <2% | 是（<3%） |
| A4 面板算子 vs 精确活塞（60 单元, ka≤1） | R1 0.038% / X1 1.71% | R1<2%, X1<3% | 是（<3%）；ka=2 电抗 4.19% 超线，被审单已如实申报 |
| A5 R vs 2P_rad | 0.41% | <1% | 是（<3%） |
| A6 同相归约（最细网格） | 1.27% | <1.5% 且收敛比∈[1.7,2.3] | 是（<3%） |
| A7 网格收敛（两最细网格） | 2.51% | <3% | 是（<3%） |
| A8 湿共振同相模型 | 0.07%（最不利模态） | <0.5% | 是（<3%） |

**显式回答**：锚点范围——无基准可判（0 行登记），不满足验收；实际交付物 8/8 锚点全部 <3%
（唯一超判据线者为 A4 ka=2 电抗 4.19%，超的是该锚点自设 3% 线而非 3% 通用线，且被审单已如实申报）。

## 裁定

- **verdict**：repo=TensorFEM，scope=`m18041 FEAT-CONTEXT-CRAFT`，**level=0**（L0=文档成果；
  锚点功能实质=零，仅存 pivot 决策记录）。
- **差异写明**：mission 声明 succeeded 且实际交付物（板辐射阻抗）真实达 L4 水准，但该交付物
  不属本锚点；锚点验收①②③在 m18041 交付中不存在，基准算例 0 行。
- **落表**：INSERT INTO tensor_maturity_verdicts（见 verdict_insert.sql）；maturity_gate 将按
  达标判断方案机器复核（L0 → gate_level≤1 → 预期 reopened 开返修轮）。
