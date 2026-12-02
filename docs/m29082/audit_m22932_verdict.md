# m22932 交差审计（AUDIT-RESTAT v3）· verdict 落表报告

审计单：m29082（board-audit 席）· 审计对象：m22932（TensorFEM，succeeded，PR 1191 merged）
verdict：tensor_maturity_verdicts id=936，level=2，gate_state=pending（待 maturity_gate 周期裁定）

## ① 案例介绍（对象与判据）

m22932 是 AUDIT-RESTAT 锚点的第四层交付（v3「落地存活层」）：把 14,855 张 succeeded 任务单的
自述文件清单（changed_files/on_disk_changes）逐条搬到 16 个生态仓的 HEAD 上核对，产出
「宣称→落地」存活矩阵。其自述验收三件套：

| 件 | 自述 | 判据来源 |
|---|---|---|
| run_artifacts | artifacts/audit_restat/restat_v3_2026-11-16T050000.json + docs/audit_restat/*（2 md + 4 png） | on_disk_changes |
| benchmark ref vs got | 报告 20597 §6 误差表（自洽性 + 独立原型互核 1.4%） | tensor_benchmark_cases WHERE anchor_slug='AUDIT-RESTAT' |
| repro_cmd | python3 tools/audit_restat/restat_v3_survival.py --snapshot '2026-11-16 05:00:00+00' | 实际执行 |

判级标尺（owner 2026-11-11 任务榜令）：L0 文档 / L1 数学单元验证 / L2 独立功能实现
（真代码 输入→计算→输出）/ L3 系统集成 / L4 基准验证（完整算例+误差分析+可复现）/ L5 科研工程。
附百页报告不改变级别；级别=功能实质。

## ② 怎么做的（取证方法）

1. **DB 取证**（psql，tensorplatform）：tensor_dev_missions id=22932 的 goal/result/acceptance_criteria；
   tensor_reports id=20597 全文（六段核对）；tensor_benchmark_cases 锚点查询；feature_ledger 锚点状态。
2. **仓库取证**（TensorFEM main，PR 1191 已并）：git log 确认合并（commit a6659db8，
   提交注记「1 个文件被门禁滤除」）；ls 核对 on_disk_changes 逐项在 HEAD 的存在性。
3. **测试复跑**：pytest tests/test_restat_survival.py -q（审计工作树内）。
4. **repro_cmd 复跑**：原命令默认 --repos-root /srv/tensor/workspace 在本机不存在（exit 2），
   改 --repos-root /root/tensor-ecosystem 后全量复跑（--no-figures --history-probe 0），
   产物落 /tmp/m29082_repro/ 并复制进 docs/m29082/。
5. **gate 契约核对**：读 /root/tp-agent/maturity_gate.py 的 JUDGE_SCHEME 与 files_exist 语义，
   把 evidence 写成机器可核的干净路径（差异如实记入 findings 键）。

## ③ 计算结果（核验数字表，程序化注入）

三件套核验：

| 件 | 结果 | 判定 |
|---|---|---|
| run_artifacts | docs/audit_restat/ 下 2 md + 4 png 在 HEAD ✓；JSON 工件被推送门禁滤除，不在 HEAD ✗（commit 注记自认） | 部分存在 |
| benchmark | tensor_benchmark_cases WHERE anchor_slug='AUDIT-RESTAT' → **0 行**（未登记裁判带） | 缺 |
| repro_cmd | 可执行（exit 0，JSON/MD 结构有效，账恒等式 89598+18296+140527=248421 成立） | 通过（带注记） |

测试复跑（2026-12-02，审计工作树）：

| 项 | 原单自述 | 本次复跑 |
|---|---|---|
| pytest tests/test_restat_survival.py | 49 passed | 48 passed, 1 skipped |
| skip 原因 | — | tests/test_restat_survival.py:228 工件不变量测试，因 JSON 工件不在树内而**诚实跳过**（非粉饰） |

报告 20597 六段核对：①案例介绍 ②怎么做的 ③计算结果 ④结果图 ⑤注意点 ⑥误差判定 —— **六段齐全**。

复跑 vs 报告（live-DB 漂移，非工具误差）：

| 量 | 报告 20597 | 复跑 2026-12-02 | 相对差 |
|---|---:|---:|---:|
| succeeded 单 | 14,855 | 14,489 | -2.46% |
| 宣称文件条目 | 254,378 | 248,421 | -2.34% |
| 严格存活率 | 42.9% | 36.1% | -15.8%（相对） |
| 0 存活单（P0） | 3,409 | 2,974 | -12.8%（相对） |

漂移归因：工具的「快照」是时间谓词（coalesce(finished_at,created_at) <= snapshot）而非数据冻结，
DB 为活库（快照后任务状态变更 14,855→14,489）；仓 HEAD 自 11-16 后移动（存活率 42.9%→36.1%）。
方向与量级同归因一致，非工具缺陷，但**报告数字今日不可逐位复现**。

## ④ 结果图

本单为后端/审计任务，无物理场量云图；图=报告宣称值 vs 独立复跑值对照（最接近「与基线比较曲线」
的可用形态）。

![report vs rerun](fig_m22932_report_vs_rerun.png)

图1：左=四关键量对照（log 轴，混合单位）；右=同量纲漂移（相对变化标注）。

## ⑤ 注意点（发现与局限）

- **F1（中）JSON 运行工件不在仓库**：artifacts/audit_restat/restat_v3_2026-11-16T050000.json 被推送
  门禁滤除（commit a6659db8 自认「1 个文件被门禁滤除」）。报告数字的原始载体不在 HEAD，只能靠
  repro_cmd 再生；工件不变量测试因此诚实 skip。
- **F2（信息）基准裁判带未登记**：tensor_benchmark_cases 无 AUDIT-RESTAT 行，L4 判据按定义不可达；
  报告 §6 已如实声明「无外部基准（审计统计类，非物理量）」，裁判带=自洽性+独立原型互核（1.4%，
  自认弱核）。
- **F3（信息）快照非冻结**：时间谓词快照 + 活库 + HEAD 移动 ⇒ 复跑漂移 2.3%~15.8%（相对）。
  原命令默认 --repos-root 在本机不存在，需显式传参。
- **F4（信息）级别依据**：L2=真代码 输入(DB+git 清单)→计算(存活统计)→输出(JSON/MD/图)，
  22 个测试函数（49 用例）；非 L3（无集成调用方，独立审计工具）；非 L4（无登记基准、无 ref vs got 容差核）。
- 局限：m22932 工作树越界不可读，JSON 工件内容无法直接读回，仅能经复跑再生核对结构；
  报告数字与工件的逐位一致性无法独立复核（工件缺失），以复跑结构有效性+测试不变量背书。

## ⑥ 误差判定（关键量 vs 基准，逐项显式回答「是否<3%」）

| 关键量 | 基准 | 报告值 | 复跑值 | 相对差 | <3% |
|---|---|---:|---:|---:|---|
| succeeded 单数 | 报告 20597 §3 | 14,855 | 14,489 | -2.46% | 是（漂移非误差） |
| 宣称条目数 | 报告 20597 §3 | 254,378 | 248,421 | -2.34% | 是（漂移非误差） |
| 严格存活率 | 报告 20597 §3 | 42.9% | 36.1% | -15.8% | **否**（HEAD 移动+活库漂移，方向量级与归因一致） |
| 账恒等式 宣称=存活+仅同名+丢失 | 分类定义 | 254,378=254,378 | 248,421=248,421 | 0 条差 | 是 |
| 落地档计数守恒 | succeeded 总数 | 14,855=14,855 | 14,489=14,489 | 0 | 是 |
| 测试数 | 原单自述 | 49 passed | 48 passed+1 skipped | -2.0% | 是（skip 有诚实原因） |
| 外部基准（文献/实验） | tensor_benchmark_cases | 0 行 | — | — | **无法判定**（声明原因：审计统计量无解析/实验真值，锚点未登记裁判带） |

**结论**：m22932 交付为真代码独立功能实现（L2），三件套中 repro_cmd 通过、run_artifacts 部分存在
（JSON 被门禁滤除）、benchmark 裁判带缺失（0 行，报告已如实声明）。verdict level=2 已落表
（id=936，verdict_by=board-audit），待 maturity_gate 机器复核裁定（预期 confirmed=消账）。
feature_ledger AUDIT-RESTAT 仍 in_progress（本单不闭合锚点，仅交差核验）。
