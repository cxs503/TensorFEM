import json, subprocess

evidence = {
    "impl_files": [
        "src/tensorfem/ice_research_bench.py:67 ICE_PROBLEMS (14 entries, all with criterion+reference)",
        "src/tensorfem/ice_research_bench.py:226 check_problem_library",
        "src/tensorfem/ice_research_bench.py:266 demo_ice_pressure_area",
        "src/tensorfem/ice_research_bench.py:338 demo_ice_plate_flexural_limit",
        "src/tensorfem/ice_research_bench.py:401 ice_task_board",
        "src/tensorfem/ice_research_bench.py:415 main",
        "tests/test_ice_research_bench.py"
    ],
    "entry": "tensorfem.ice_research_bench.main (line 415); CLI 'python -m tensorfem.ice_research_bench' is a SILENT NO-OP: no __main__ guard, file ends line 430 with 'return 0' (audit-verified: exit 0, zero output)",
    "run_artifacts": "NONE persistent: m23052 worktree deleted; demo figures written to tempfile.TemporaryDirectory (auto-deleted); tensor_reports mission_id=23052 -> 0 rows (report never published; mission fail_stage=budget_exhausted+forced_finish)",
    "tests": "tests/test_ice_research_bench.py: 9 passed in 7.43s (audit re-run 2026-12-02 on merged main, commit 6877e546 lineage PR#1204/#1343)",
    "integration_callers": "none - standalone showcase module; curated pointers to tensorfem.ice_belt_pressure_area etc.; no main-solver/platform integration",
    "benchmark": "tensor_benchmark_cases WHERE anchor_slug='ICE-SHOW-RESEARCH-BENCH' -> 0 rows (table n=177; ICE anchors present: CASE-BEM-ICE-DISPERSION, CASE-BEM-ICE-SPHERE-HEAVE, H1-BROKEN-ICE-DEM, H3-ICE-PLATE-FEM, JOUR-ICE-STRUCT-GUARD). Demo-internal refs (audit re-run 2026-12-02): fe_vs_kelvin got=28021.021192998935 ref=27423.625474215485 rel_err=2.178% gate=3% PASS; fe_vs_nevel got=28021.021192998935 ref=27429.005852079346 rel_err=2.158% PASS; route_agreement_logspace rel_err=4.44e-16 gate=1e-9 PASS; recovered_exponent rel_err=9.25e-16 gate=1e-9 PASS",
    "repro_cmd": "python3 -m tensorfem.ice_research_bench -> exit 0 NO OUTPUT (one-click repro BROKEN); working path: python3 -c 'from tensorfem.ice_research_bench import main; main([])' -> 14 problems all with criterion+reference, 2 demos all_passed=True, figures generated",
    "external_anchor": "IACS UR I2 / ISO 19906:2010 pressure-area law; Kelvin/Nevel flexural limit; feature_ledger slug=ICE-SHOW-RESEARCH-BENCH status=open (acceptance: >=12 problems with criteria + >=2 demos with figures + red-team one-click repro)",
    "gaps": [
        "no tensor_reports row for mission 23052 (goal required platform report publication)",
        "no tensor_benchmark_cases row for anchor -> benchmark referee cannot adjudicate got vs registered ref/tolerance",
        "one-click CLI repro is silent no-op (no __main__ guard) -> feature_ledger red-team criterion 'demo 一键复现' FAILS as shipped",
        "no persistent run artifacts (tempdir figures; worktree deleted)",
        "mission record: acceptance_criteria_status=not_declared; server_quality_audit.gate_valid=false key_present=false"
    ],
    "level_rationale": "L2: real code input->compute->output (2 demos run real solver paths; FE first-crack moment vs Kelvin/Nevel analytic 2.16-2.18% < 3% gate; figures emitted; 9 tests green on merged main). NOT L3: no main-solver/platform integration (standalone showcase surface). NOT L4: benchmark-verification chain broken - no registered benchmark case, no persistent artifacts, no report, one-click repro broken. Problem library itself is L0 curation; the two demos carry the L2 substance."
}

ev_sql = json.dumps(evidence, ensure_ascii=False).replace("'", "''")
sql = (
    "INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) "
    "VALUES ('TensorFEM', 'm23052 ICE-SHOW-RESEARCH-BENCH', 29189, 2, '" + ev_sql + "', 'board-audit') "
    "RETURNING id, gate_state;"
)
r = subprocess.run(
    ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform", "-tA", "-c", sql],
    capture_output=True, text=True)
print("RC=", r.returncode)
print("OUT=", r.stdout.strip())
print("ERR=", r.stderr.strip()[:500])
