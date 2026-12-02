# m29189 交差审计 — m23052（ICE-SHOW-RESEARCH-BENCH·冰区研究台，TensorFEM）

审计单（非重做）。基准裁判=tensor_benchmark_cases；判级 L0-L5；verdict 落表 tensor_maturity_verdicts。

## 取证结果（2026-12-02，全部机器可复核）

| 项 | 结果 | 证据 |
|---|---|---|
| 代码在 main | 是 | src/tensorfem/ice_research_bench.py（430 行）+ tests/test_ice_research_bench.py；git log: Merge #1204 (m23052)；mission pr_gate PR#1343 merged |
| 测试 | 9 passed, 7.43s | 审计复跑（合并后 main） |
| demo1 ice_pressure_area | all_passed=True，出图 | route_agreement 4.44e-16；exponent 恢复 9.25e-16 |
| demo2 ice_plate_flexural_limit | all_passed=True，出图 | fe_vs_kelvin 2.178%<3%；fe_vs_nevel 2.158%<3% |
| 问题库自检 | 14 条全带判据+参考，unique_ids | check_problem_library passed=true |
| 任务榜 | 14 行 | ice_task_board |
| **报告** | **缺失** | tensor_reports mission_id=23052 → 0 行（fail_stage=budget_exhausted+forced_finish） |
| **基准登记** | **缺失** | tensor_benchmark_cases anchor_slug='ICE-SHOW-RESEARCH-BENCH' → 0 行（全表 177 行） |
| **一键复现** | **断链** | `python3 -m tensorfem.ice_research_bench` → exit 0 零输出（无 `__main__` 守卫）；可用路径=python API `main([])` |
| **持久工件** | **缺失** | m23052 工作树已删；demo 图写 tempfile 即删 |
| 验收记录 | 弱 | acceptance_criteria_status=not_declared；server_quality_audit.gate_valid=false |
| feature_ledger | status=open | 验收含「红队=demo 一键复现（第三者环境跑通）」→ 按交付态 FAIL |

## 判级：L2（独立功能实现：真代码 输入→计算→输出）

- 是 L2：两 demo 真跑通（FE 首裂弯矩场 vs Kelvin/Nevel 解析极限 2.16-2.18%<3%；解析压力-面积律三路线机器精度一致），出图，9 测试绿。
- 非 L3：无主求解器/平台集成（独立展示面，指向已验证模块的策展指针）。
- 非 L4：基准验证链断——无登记基准 case（裁判无法按注册容差裁 got）、无持久工件、无报告、一键复现断链。
- 问题库本体=L0 策展；demo 承载 L2 实质。

## 落表

INSERT tensor_maturity_verdicts → **id=983**（repo=TensorFEM, scope='m23052 ICE-SHOW-RESEARCH-BENCH',
mission_id=29189, level=2, verdict_by=board-audit, gate_state=pending 待 maturity_gate 自动裁定
confirmed=消账 / reopened=返修）。

## 产物

- docs/m29189/fig_demo1_pressure_area.png / fig_demo2_flexural_limit.png（demo 复跑原图）
- docs/m29189/fig_audit_verdicts.png（4 判据 rel_error vs gate）
- docs/m29189/audit_verdict_table.json（判据数值表，程序化生成零手抄）
- 平台报告 id=26522（六要素齐全）
