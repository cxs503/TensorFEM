#!/bin/sh
# m29109 交差审计复现命令（在 TensorFEM 工作树内执行）
set -e
PG="postgresql://postgres@/tensorplatform?host=/var/run/postgresql"
# 1) 锚点基准算例登记（基准裁判判据；预期 0 行）
psql "$PG" -c "SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='FEAT-CONTEXT-CRAFT'"
# 2) 锚点总账状态（预期 open）
psql "$PG" -c "SELECT slug,status FROM feature_ledger WHERE slug='FEAT-CONTEXT-CRAFT'"
# 3) 被审单实际交付物复跑（预期 12 passed；8/8 PASS gated_anchors_passed=True）
python3 -m pytest tests/test_plate_radiation_impedance.py -q
PYTHONPATH=src python3 benchmarks/plate_radiation_impedance.py
# 4) 审计图（数据=上一步生成的 validation_report.json）
python3 docs/m29109/make_fig.py
# 5) verdict 落表（幂等：唯一约束 repo+scope+verdict_by）
psql "$PG" -f docs/m29109/verdict_insert.sql
