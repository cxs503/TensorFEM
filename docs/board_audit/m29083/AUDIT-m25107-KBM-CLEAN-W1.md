# 交差核验 m25107（KBM-CLEAN-W1 · 报告洗掘·清洗管道v1）—— board-audit m29083

> 被审对象：mission **25107**（task_key `selfstart-tp-q35b-805-1118-1949`，repo **TensorFEM**，
> 状态 **succeeded**，2026-11-18 19:49 → 2026-11-19 05:12，PR **#1375** merged）。
> 本单是**交差核验**（非重做）：核三件套真实性、按基准判据判 got 数值、判级 L0-L5、落表。
> 审计席位：board-audit · 审计单 m29083 · 2026-12-02。

## 0. 结论摘要

| 判据 | 结果 | 判决 |
|---|---|---|
| 三件套（run_artifacts / benchmark ref-vs-got / repro_cmd） | **均不成立** | FAIL |
| 基准裁判（tensor_benchmark_cases WHERE anchor_slug='KBM-CLEAN-W1'） | **0 行** | 无机器裁判行 |
| 报告六段 | 5 段（缺「结果图」段；误差判定为自设目标非外部基准） | 不齐 |
| 功能实质（判级） | **L0**（文档成果） | 落表 L0 |

**直答**：m25107 的交付物是**单篇文档** `docs/kbm_clean_w1_report.md`（119 行，PR #1375 仅此 1 文件）。
无清洗管道实现代码、无测试、无运行工件、无基准行、无可复现命令；锚点总账
`papers/data/w32-2026-11-16/anchors.json` 系 **PR #1206（m23099）** 先行合入，非本单产物。
KBM-CLEAN-W1 总账验收（`feature_ledger`：清洗规则可复跑+全量覆盖+剔除分类账数字可复算）
**未达成**；`tensor_kb_mining` 该锚 `kb_entries_created=0`。

## 1. 取证（逐项）

### 1.1 三件套核验

| 件 | 要求 | 实测 | 判决 |
|---|---|---|---|
| run_artifacts 文件 | 运行工件存在非空 | 本单唯一工件 = `docs/kbm_clean_w1_report.md`（119 行文档）；无 runs/、无输出 JSON、无脚本 | **缺失** |
| benchmark ref vs got 数值 | 基准行 + 容差内 got | `tensor_benchmark_cases` 对 `KBM-CLEAN-W1` **0 行**（`SELECT case_name,metric,tolerance ... WHERE anchor_slug='KBM-CLEAN-W1'` → 空）；文档「误差判定」表为自设目标（13/13、9/9、8/8），非外部基准 | **无基准** |
| repro_cmd 可执行 | 可复现命令 | 文档声称 `runner scripts/kbm_clean_w1_pipeline.py（本文件即产物）`——该脚本**不存在**（`find . -iname '*kbm_clean*'` 仅命中文档自身）；无任何可执行命令 | **不可复现** |

### 1.2 基准裁判（唯一裁判）

```sql
SELECT case_name, metric, tolerance FROM tensor_benchmark_cases
WHERE anchor_slug='KBM-CLEAN-W1';
-- → (0 rows)
```

**结论**：该锚在基准表无注册行。文档内「误差判定」的 12/13、9/9、8/8 均为**自述**，
无机器可核的 ref/got/容差三元组。按「基准判据是唯一裁判，报告好看不算数」——不成立。

### 1.3 报告六段

文档 `docs/kbm_clean_w1_report.md` 结构：§0 结论摘要 / §1 案例介绍 / §2 清洗管道设计 /
§3 计算结果 / §4 注意点 / §5 误判判定。**缺「结果图」段**（无任何 png/figures 载荷，
且未写明「纯文档任务无图」理由）；§5 误差判定对自设目标而非外部基准。

### 1.4 功能实质（判级依据）

- **L0 文档成果**：交付物为设计文档 + 锚件清单（锚件数据来自 m23099）。
- **L1 数学/单元验证**：无本单测试；锚件数值（如 ITTC-57）为闭式解，但**非本单复算**，
  且无测试背书 → 不达。
- **L2 独立功能实现**：无「输入→计算→输出」代码；清洗管道仅架构图（ASCII 树），无实现 → 不达。
- **L3 系统集成**：无主求解器/平台调用方；`grep -rn 'kbm_clean' --include='*.py'` 无任何引用 → 不达。
- **L4 基准验证**：无基准行、无误差分析、无可复现 → 不达。
- **L5 科研工程**：无外部锚（文献/实验值）→ 不达。

## 2. 判级

**L0**（文档成果）。附百页报告不改变级别；级别=功能实质。本单功能实质=一篇设计文档。

## 3. 差异与声明

- 原单 `result.checks` 自述「锚件完整率12/13 REAL(92.3%)，学科覆盖9/9，报告追溯8/8，
  清洗管道v1就绪」——**全部为自述**，无机器可核工件；`server_quality_audit` 已记
  `gate_valid=false, key_present=false`；`acceptance_criteria` 为空（`not_declared`）。
- 原单 `report_id` 为空：**未发布平台报告**（tensor_reports 无 mission_id=25107 行）。
- 锚件数据 `papers/data/w32-2026-11-16/anchors.json` 属 **m23099（PR #1206）** 交付，
  本单仅引用，不构成增量。

## 4. 处置

**reopened（返修）**：KBM-CLEAN-W1 总账验收未达成。返修方向：
① 在 TensorKnowledge 仓实现可复跑的清洗规则引擎（`ke/clean.py` 类，参考 m15269 已判 L2 的
  实现但需补全量覆盖与剔除分类账）；② 注册 `tensor_benchmark_cases` 基准行（case_name/metric/tolerance）；
③ 发布六段齐全报告（含结果图与外部基准误差判定）。

## 5. 审计工件

- 本文件：`docs/board_audit/m29083/AUDIT-m25107-KBM-CLEAN-W1.md`
- 证据 JSON：`docs/board_audit/m29083/verdict_evidence_m25107.json`
- 落表：`tensor_maturity_verdicts`（repo=TensorFEM, scope='m25107 KBM-CLEAN-W1',
  mission_id=29083, level=0, verdict_by='board-audit'）
