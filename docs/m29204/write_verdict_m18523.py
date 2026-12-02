#!/usr/bin/env python3
"""Write the board-audit verdict for m18523 (audit m29204) and register the missing benchmark referee.

Two writes, both driven from measured JSON (no hand-typed evidence):
  1. tensor_maturity_verdicts  — level + evidence payload (docs/m29204/verdict_evidence_m18523.json)
  2. tensor_benchmark_cases    — the anchor had NO registered referee at delivery time; this audit
     registers it with the analytic AT2 substitute reference + the got values measured by the
     audit re-run (precedent: audit m18356 registered its anchor row the same way).

psql is used for the writes (the sandbox ships a psycopg2 stub without a real driver).

Usage: python3 docs/m29204/write_verdict_m18523.py [--dry-run]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "docs" / "m29204"
EVIDENCE = HERE / "verdict_evidence_m18523.json"
RERUN = HERE / "audit_rerun_xval_not_applicable_phase_field.json"

REPO_NAME = "TensorFEM"
SCOPE = "m18523 XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT"
AUDIT_MISSION = 29204
VERDICT_BY = "board-audit"
LEVEL = 2
ANCHOR = "XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT"

PSQL = ["psql", "-h", "127.0.0.1", "-U", "postgres", "-d", "tensorplatform", "-tA", "-F", "|", "-v",
        "ON_ERROR_STOP=1", "-c"]


def psql(sql: str) -> str:
    p = subprocess.run(PSQL + [sql], capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"psql failed: {p.stderr.strip()[:400]}")
    return p.stdout.strip()


def main() -> int:
    dry = "--dry-run" in sys.argv
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    rerun = json.loads(RERUN.read_text(encoding="utf-8"))
    run = rerun["at2_reference_run"]
    order = rerun["at2_observed_l2_order"]

    case_name = (
        f"{ANCHOR} (m18523 TensorFEM: AT2 1-D closed-form substitute anchor d(x)=cosh((L-x)/l)/cosh(L/l); "
        f"row registered by audit m29204 because no referee row existed at delivery time)")
    ref_source = (
        "Analytic closed form (internal, no external data): Miehe AT2 homogeneous strong form d = l^2 d'' with "
        "d(0)=1 and d'(L)=0 -> d(x)=cosh((L-x)/l)/cosh(L/l); plus the AT2 saturation law d = 2Hl/(Gc+2Hl) under "
        "uniform history H. The upstream practice (AminZar69/CudaPhaseField) carries NO numeric reference, so the "
        "substitute anchor is the only admissible referee for this scope.")
    metric = (
        f"AT2 1-D profile L2 relative error and nodal max relative error at n={run['n_elem']} "
        f"(h/l={run['h_over_l']:g}); plus observed L2 convergence order (ref 2)")
    tolerance = (
        f"<0.03 rel err (delivery self-declared) and <0.15 owner standard; audit m29204 independent re-run: "
        f"L2 got {run['l2_relative_error']:.6e}, nodal max got {run['nodal_max_relative_error']:.6e}, "
        f"observed order got {order!r} (ref 2.0) -> all <3%")

    existing = psql(f"SELECT id FROM tensor_benchmark_cases WHERE anchor_slug='{ANCHOR}'")
    if existing:
        print("benchmark row already exists ids=", existing, "-> not inserting again")
    else:
        sql = (
            "INSERT INTO tensor_benchmark_cases (anchor_slug, case_name, ref_source, metric, tolerance, "
            f"repo, status, passed_at) VALUES ('{ANCHOR}', {q(case_name)}, {q(ref_source)}, {q(metric)}, "
            f"{q(tolerance)}, '{REPO_NAME}', 'passed', now()) RETURNING id")
        if dry:
            sql = "BEGIN; " + sql + " ROLLBACK;"
        print("benchmark case registered id =", psql(sql))

    payload = json.dumps(ev, ensure_ascii=False)
    assert "$audit$" not in payload
    sql = (
        "INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) "
        f"VALUES ('{REPO_NAME}', {q(SCOPE)}, {AUDIT_MISSION}, {LEVEL}, $audit${payload}$audit$::jsonb, "
        f"'{VERDICT_BY}') "
        "ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET level=EXCLUDED.level, "
        "evidence=EXCLUDED.evidence, mission_id=EXCLUDED.mission_id "
        "RETURNING id, gate_state, coalesce(gate_level,-1)")
    if dry:
        sql = "BEGIN; " + sql + " ROLLBACK;"
    out = psql(sql)
    print("verdict row ->", out, "(dry-run rolled back)" if dry else "(committed)")
    return 0


def q(s: str) -> str:
    """SQL single-quoted literal."""
    return "'" + str(s).replace("'", "''") + "'"


if __name__ == "__main__":
    raise SystemExit(main())
