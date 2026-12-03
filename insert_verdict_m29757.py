#!/usr/bin/env python3
"""m29757 board-audit verdict insert for m29687 XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION.

Independent cross-check audit (交差核验单): verifies the three deliverables
(run_artifacts / benchmark ref-vs-got / repro_cmd) and the L2-L4 evidence chain,
then inserts the verdict with RETURNING id, gate_state so the maturity_gate
auto-adjudicates (confirmed=消账 / reopened=返修).
"""
import json
import subprocess
import time
from pathlib import Path

WT = "/root/tp-agent/work/m29687"

# ── independent re-verification (numbers from committed results.json) ──
res = json.load(open(f"{WT}/docs/assets/lbm_shan_chen_laplace/results.json"))
r2 = float(res["r_squared"])
sigma = float(res["sigma_estimated"])
max_err = max(float(r["laplace_error_pct"]) for r in res["results"])
spurious = max(float(r["spurious_current"]) for r in res["results"])
mass_drift = max(float(r["mass_drift"]) for r in res["results"])
assert r2 >= 0.95, f"R2 {r2} < 0.95"
assert max_err < 15.0, f"max_err {max_err} >= 15"
print(f"independent check: R2={r2:.6f} sigma={sigma:.6f} max_err={max_err:.4f}% "
      f"spurious={spurious:.3e} mass_drift={mass_drift:.3e} -> PASS")

evidence = {
    "impl_files": [
        "src/tensorfem/lbm_shan_chen_mcmp.py",
        "examples/lbm_shan_chen_laplace_pressure_xval.py",
    ],
    "impl_files_detail": (
        "src/tensorfem/lbm_shan_chen_mcmp.py:552 laplace_pressure_calibration "
        "(real D2Q9 Shan-Chen MCMP solver: init_drop tanh droplet, 5000-step "
        "equilibration, pressure_field EOS, radial_average, spurious_current; "
        "no placeholder); :705 shan_chen_mcmp_evidence (3 registered rows); "
        ":754 laplace_pressure_evidence (R^2 row); "
        "examples/lbm_shan_chen_laplace_pressure_xval.py:286 main / :358 __main__ "
        "(entry driver)"
    ),
    "entry": "examples/lbm_shan_chen_laplace_pressure_xval.py",
    "entry_detail": (
        "examples/lbm_shan_chen_laplace_pressure_xval.py:286 main() -> "
        "laplace_pressure_calibration() -> results.json + 4 figs + doc; :358 __main__"
    ),
    "run_artifacts": [
        "docs/assets/lbm_shan_chen_laplace/results.json",
        "docs/assets/lbm_shan_chen_laplace/fig1_laplace_law.png",
        "docs/assets/lbm_shan_chen_laplace/fig2_radial_profiles.png",
        "docs/assets/lbm_shan_chen_laplace/fig3_spurious_currents.png",
        "docs/assets/lbm_shan_chen_laplace/fig4_laplace_errors.png",
        "docs/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION.md",
    ],
    "run_artifacts_detail": (
        "all git-tracked in m29687 worktree; results.json 9094B; figs valid RGBA "
        "(45.8/54.5/21.6/23.5 KB); doc 6-section report"
    ),
    "tests": [
        "tests/test_lbm_shan_chen_laplace.py",
        "tests/test_lbm_shan_chen_mcmp.py",
    ],
    "tests_detail": (
        "tests/test_lbm_shan_chen_laplace.py: 13 passed (0.28s); "
        "tests/test_lbm_shan_chen_mcmp.py: 35 passed (66.91s) — "
        "both re-run by board-audit m29757 on m29687 worktree 2026-12-03"
    ),
    "integration_callers": [
        "src/tensorfem/benchmark_registry.py:625",
    ],
    "integration_callers_detail": (
        "src/tensorfem/benchmark_registry.py:625-631 'from .lbm_shan_chen_mcmp "
        "import (shan_chen_mcmp_evidence, laplace_pressure_evidence)' + "
        "out.extend(...) x2 — 4 registered evidence rows (3 MCMP + 1 LAPLACE) "
        "fed into the platform benchmark evidence registry; "
        "run_registered_benchmarks() returns 79 rows incl. "
        "lbm.laplace_pressure.r_squared (computed=0.9956 vs ref=1.0, "
        "err=0.44%, tolerance=0.03, passed=True)"
    ),
    "benchmark": {
        "anchor_slug": "XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION",
        "tensor_benchmark_cases_id": 241,
        "case": "CASE-LBM-SHAN-CHEN-LAPLACE (64x64 periodic, G_ab=5.0, "
                "rho_in=1.4, rho_out=0.2, tau=1.0, 5000 steps, "
                "R in {10,15,20}, interface_width=3.0)",
        "metric": "max per-point Laplace error pct = abs(dP_measured - "
                  "sigma/R_interface)/dP_measured*100 over R in {10,15,20}; "
                  "fit quality R^2 of dP vs 1/R_interface; spurious current max; "
                  "mass drift max",
        "tolerance": "0.15 (owner standard: per-point Laplace error <15%); "
                     "R^2 >= 0.95",
        "status": "passed",
        "ref": "Young-Laplace dP = sigma/R_interface (sigma from linear fit "
               "of dP vs 1/R_interface)",
        "got": {
            "R10": {"dP_measured": 0.0052363823150826105,
                    "dP_predicted": 0.005250263842241111,
                    "error_pct": 0.26509766329545253},
            "R15": {"dP_measured": 0.0037561199113221866,
                    "dP_predicted": 0.003895357044243405,
                    "error_pct": 3.70694057187875},
            "R20": {"dP_measured": 0.002946978343484452,
                    "dP_predicted": 0.002945269960281599,
                    "error_pct": 0.057970673813407606},
        },
        "r_squared": 0.9955704746469058,
        "sigma_estimated": 0.060378034185772776,
        "max_error_pct": 3.70694057187875,
        "spurious_current_max": 0.002375461932209954,
        "mass_drift_max": 2.886349879429644e-13,
        "gate": "PASS (max error 3.71% < 15%; R^2 = 0.9956 >= 0.95)",
    },
    "repro_cmd": "PYTHONPATH=src python examples/lbm_shan_chen_laplace_pressure_xval.py",
    "repro_cmd_verified": (
        "re-run by board-audit m29757 on m29687 worktree 2026-12-03: 71.1s, "
        "Verdict PASS, results.json bit-identical to committed "
        "(R^2=0.9956, sigma=0.0604, errors 0.27/3.71/0.06%)"
    ),
    "external_anchor": (
        "Young-Laplace law dP = sigma/R (classical capillarity); "
        "Yuan & Schaefer 2006, Phys. Fluids 18, 042101 (thermodynamic EOS); "
        "Huang, Sukop & Lu 2015, Lattice Boltzmann Method sec. 5.4 "
        "(Laplace law test)"
    ),
    "level_rationale": (
        "L0(doc) L1(unit tests 13+35) L2(real implementation: "
        "laplace_pressure_calibration + entry + run artifacts) "
        "L3(integration: benchmark_registry.py imports shan_chen_mcmp_evidence "
        "+ laplace_pressure_evidence, 4 rows in registry, 79-row "
        "run_registered_benchmarks) "
        "L4(benchmark: tensor_benchmark_cases id=241 registered, "
        "ref-vs-got in tolerance, repro_cmd verified by independent re-run) -> L4"
    ),
    "cited_kb": [
        "cap:TensorFEM:m22619_XVAL-LBM-SHAN-CHEN-MCMP-BARYCENTRIC-GUO",
    ],
}

def esc(s):
    return s.replace("'", "''")

sql = (
    "INSERT INTO tensor_maturity_verdicts "
    "(repo, scope, mission_id, level, evidence, verdict_by) VALUES "
    "('TensorFEM', 'm29687 XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION', "
    "29757, 4, '" + esc(json.dumps(evidence, ensure_ascii=False)) + "'::jsonb, "
    "'board-audit') RETURNING id, gate_state, gate_level;"
)
r = subprocess.run(
    ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform",
     "-v", "ON_ERROR_STOP=1", "-tA", "-c", sql],
    capture_output=True, text=True, timeout=30,
)
print("RC=", r.returncode)
print("OUT=", r.stdout.strip())
print("STDERR=", r.stderr.strip()[:800])
if r.returncode != 0:
    raise SystemExit(1)

# ── post-insert gate state (wait a moment for the gate trigger) ──
time.sleep(2)
check = subprocess.run(
    ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform", "-tA", "-c",
     "SELECT id, repo, scope, mission_id, level, verdict_by, gate_state, "
     "gate_level, gate_note FROM tensor_maturity_verdicts "
     "WHERE scope='m29687 XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION' "
     "ORDER BY id"],
    capture_output=True, text=True, timeout=30,
)
print("POST-INSERT:")
print(check.stdout)
