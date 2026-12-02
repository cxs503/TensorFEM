# 交差审计 m22878（锚点 HOTFIX-CAVITATION-WIRING）— 判级 L0

审计单: m29196（board-audit 席）· 审计对象: m22878（TensorFEM 租户，tp-ver-2 席执行，
deepseek-v4-flash，2026-11-16 04:21 UTC 终态 succeeded）
审计基准: feature_ledger slug=HOTFIX-CAVITATION-WIRING（status=open）+
tensor_benchmark_cases 基准裁判 + 验收三件套（run_artifacts / ref-vs-got / repro_cmd）

## 1. 锚点与验收判据

feature_ledger（2026-12-02 只读）:

    slug=HOTFIX-CAVITATION-WIRING
    title=空泡判据量真实集成（cavitation_detailed 五桩解除）
    acceptance=五量返回真值非 NotImplementedError 桩；Burrill 图谱特征点核对通过；backend import main 可启动
    status=open

五量 = burrill_verdict / keller_min_area_ratio / screen_cavitation_regime / tau_c /
vapour_pressure，代码实体在 **ship-performance-platform** 仓
`backend/api/cavitation_detailed.py`（m22878 派发时挂 `_cav_wiring_pending` 桩，
调用即 NotImplementedError / HTTP 500）。

## 2. 取证过程（全部只读）

1. API `GET /tensor/missions/22878`：result.headline=「锚点·repo 错配结论」——
   执行席自认锚点代码实体在 ship-performance-platform 而非租户仓 TensorFEM；
   fail_stage=`budget_exhausted+forced_finish`；checks 自述「docs 审计文档与平台报告
   未发布；未 git commit」；server_quality_audit=`gate_valid:false, key_present:false,
   gate_missing_warning:true`；approval=auto（TP_AUTO_APPROVE_DEV_ACCEPTANCE，仅
   dev_acceptance）。
2. 工作树 `/root/tp-agent/work/m22878` 已清理不存在；on_disk_changes（result 内）=
   5 个 xval 文件（见 §4，全部 off-anchor）。
3. `tensor_benchmark_cases`（181 行）:
   `SELECT case_name,metric,tolerance FROM tensor_benchmark_cases
   WHERE anchor_slug='HOTFIX-CAVITATION-WIRING'` → **0 行**（ILIKE '%CAVITATION%' /
   '%HOTFIX%' 亦 0 行）→ 基准裁判无判据可裁，ref-vs-got 容差核对不可满足。
4. `tensor_reports WHERE mission_id=22878` → **0 行** → 报告六段缺失。
5. git 取证（ship-performance-platform，/root/ship-performance-platform-incoming）:
   - 本地 main（62ec12a78，2026-11-14 停更）与 agent 分支上
     `backend/api/cavitation_detailed.py:92-102` 五桩仍在（`_cav_wiring_pending`）。
   - **origin/main（21d4ab52f，2026-11-17 16:28 +0800）五桩已删除**：
     五量改由物理层单源 `backend/physics/cavitation_criteria.py`（17 个 def，
     逐量证据等级标注）经 `backend/api/cavitation_criteria.py` 转发；
     文件内注释明示「m22129（HOTFIX-CAVITATION-WIRING）：五量真集成」。
   - 该集成来自 **m22129**（PR#1150，1413 行插入，含
     `backend/tests/test_cavitation_detailed_wiring.py` 20 个 test）：
     merge 提交 9cd2a1da7 / b49364a26 均为 origin/main 祖先；
     经 merge #1210 (m24200) 于 2026-11-17 入 origin/main。
   - 同锚点历史: m17753（2026-11-13，ship-performance-platform，succeeded，
     物理层重建+22 回归）→ m22122（2026-11-15，TensorFVM，awaiting_pr_merge，
     同样发现 repo 错配，PR#993 open）→ m22129（2026-11-15，succeeded，五桩解除）
     → m22878（2026-11-16，TensorFEM，本审计对象）。

## 3. 验收三件套核对（对锚点）

| 件 | 判据 | 实测 | 结论 |
|---|---|---|---|
| impl | 五量真值实现 | m22878 未产出任何空泡实现；on_disk_changes 全为 xval 文件 | ✗ |
| run_artifacts | 锚点运行工件 | 无空泡工件；仅 off-anchor xval 工件（§4） | ✗ |
| benchmark ref vs got | 基准裁判容差内 | tensor_benchmark_cases 0 行 → 无判据可裁 | ✗（不可满足） |
| repro_cmd | 可执行复现 | 锚点无 repro_cmd | ✗ |
| 报告六段 | 齐全 | tensor_reports 0 行 | ✗ |

## 4. m22878 实际交付（off-anchor，如实记录）

执行席在发现 repo 错配后转向 TensorFEM 的
`benchmarks/xval_implicit_ibm_aitken_v4*`（锚点
XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION，非本单锚点）：
- `tests/test_xval_ibm_aitken_v4.py` 8 passed（result 自述）；
- `benchmarks/xval_implicit_ibm_aitken_v4_artifacts/{evidence.json,
  xval_summary.md, plate_full_run.json}` 已在 TensorFEM main
  （merge cf2f506c = PR#1187 (m22878)；pr_gate 另记 PR#1331 merged）；
- xval_summary.md: checks 11 / pass 7 / all_pass False（4 项 open failures 如实标注）。
该 off-anchor 交付属另一锚点，已有独立审计（tensor_maturity_verdicts id=544，
scope=m17361 XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION，L2，gate reopened@L1），
不计入本锚点判级。

## 5. 判级

**L0（文档成果）**。对锚点 HOTFIX-CAVITATION-WIRING，m22878 的产出仅为
「repo 错配结论」一段文档级发现：无实现（非 L2）、无集成（非 L3）、
无基准行与工件（非 L4）。级别=功能实质，附带的 off-anchor xval 工作不改变
本锚点级别。

## 6. 裁定与后续

- verdict 落表: level=0，verdict_by=board-audit（evidence JSON 见
  tensor_maturity_verdicts，scope='m22878 HOTFIX-CAVITATION-WIRING'）。
- 预期 gate 裁定: **reopened（返修）**——m22878 对锚点的交付不成立。
- 返修路径（供后续单参考，非本单范围）: 锚点实体工作已由 m22129 完成并于
  2026-11-17 入 origin/main（21d4ab52f）；ledger 仍 open，需对 m22129 交付做
  独立验收（五量真值 / Burrill 特征点 / import main 三判据）后消账，
  不应再按 m22878 的 TensorFEM 口径返修。
- 流程缺陷（供平台参考）: ① 锚点代码在 A 仓、任务派给 B 仓租户，执行席无跨仓
  写权限，只能转向 off-anchor 工作；② budget_exhausted+forced_finish 的单仍被
  dev_acceptance 自动批准且 server_quality_audit gate_valid=false 未拦截。

## 7. 未运行项（如实）

- 未在 origin/main 上实跑 `backend/tests/test_cavitation_detailed_wiring.py`
  （ship-performance-platform 非本单租户仓，审计只读；m22129 交付的独立验收
  属另一审计单范围）。
- 未实跑 `import main` 启动检查（同上）。
- 未复核 m22122 的 TensorFVM PR#993 内容（与本锚点判级无关）。
