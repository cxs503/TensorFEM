# m29757 交差核验审计：m29687 XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION

审计单 m29757（board-audit）· 2026-12-03 · 对象 m29687（返修轮6，succeeded，commit 06a29b2a）
· 基准裁判：`tensor_benchmark_cases` id=241（anchor 已登记，status=passed）

## 结论

**判级 L4**（基准验证：完整算例 + 误差分析 + 可复现）。verdict id=1156 落表
`tensor_maturity_verdicts`（repo=TensorFEM, scope='m29687 XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION',
mission_id=29757, level=4, verdict_by=board-audit, gate_state=pending 待 maturity_gate 裁定）。

## 三件套核验（逐项）

| 核验项 | 结论 | 证据 |
|---|---|---|
| run_artifacts | ✅ 存在 | `docs/assets/lbm_shan_chen_laplace/results.json`（9094B）+ 4 PNG（45.8/54.5/21.6/23.5 KB）+ 报告文档，全 git-tracked |
| benchmark ref vs got | ✅ 在容差内 | `tensor_benchmark_cases` id=241：R10 err=0.27%、R15 err=3.71%、R20 err=0.06%（max 3.71706% < 15%），R²=0.9956 ≥ 0.95，status=passed |
| repro_cmd | ✅ 可执行 | `PYTHONPATH=src python examples/lbm_shan_chen_laplace_pressure_xval.py` → 71.1s，Verdict PASS，results.json 逐位一致 |

## 独立复算

- 测试：`tests/test_lbm_shan_chen_laplace.py` 13 passed（0.28s）；`tests/test_lbm_shan_chen_mcmp.py` 35 passed（66.91s）
- 集成：`src/tensorfem/benchmark_registry.py:625-631` 导入并扩展 `shan_chen_mcmp_evidence` + `laplace_pressure_evidence`；
  `run_registered_benchmarks()` 返回 79 行，含 `lbm.laplace_pressure.r_squared`（computed=0.9956 vs ref=1.0，err=0.44%，tolerance=0.03，passed=True）
- 独立复算：σ/R 预测、逐点误差、R² 与提交值一致（max_err=3.71% < 15%，R²=0.9956 ≥ 0.95）

## 注意点（honest）

1. **自指标定**：σ 由同一组 dP 数据拟合，无独立外部 σ 参考——只验证标度律（dP ∝ 1/R），
   本锚点判据是拟合质量 R² + 逐点误差，非 σ 绝对值对标。
2. **平台 L4 门**：`/tensor/bench/l4-verdict/29687` = CLAIMED_NOT_PROVEN（tensorbench_results 0 行、
   无集群作业绑定）——与 m29663/m29676 先例同态；本审计按 tensor_benchmark_cases 登记基准 + 独立重跑裁 L4。
3. **m29687 分支未并 main**：`laplace_pressure_evidence` 仅在 agent/m29687（06a29b2a），origin/main 尚无；
   交付物以 m29687 工作树为准，平台自动推送后生效。
4. **收敛性**：仅参数扫描（3 半径），无分辨率阶梯——L4 判据未要求，如实记录。

## 误差判定

- 最大逐点 Laplace 误差 3.71% < 15%（声明验收带，owner 标准）→ **PASS**；是否 <3%（生态自目标）：**否**（3.71% ≥ 3%），按声明判据裁 PASS。
- R² = 0.9956 ≥ 0.95 → **PASS**。
- spurious current 2.38e-03 ≪ 1、mass drift 2.89e-13 ≪ 1 → 守恒/伪流健康。

## 工件

- `insert_verdict_m29757.py` — 落表脚本（含独立复算断言）
- `gen_audit_m29687_report.py` — 报告生成（六段 + 图）
- `scratch/dryrun_gate_m29757_ev.py` — maturity_gate 预演（L4 confirmed）
- 报告：tensor_reports id=27045（mission_id=29757）
