"""Round-3 reopen verification driver for the m21648 deliverables (TensorFEM#1264).

Pre-declared protocol -- fixed and committed before the run it drives; no gate
is tuned after seeing a result, and the stopping rule is "single run, no
re-run on failure":

1. Fast lane: ``tests/test_grillage_plastic_doc_artifact_gate.py -m "not slow"``
   must pass (5 tests, no solver call).
2. Slow lane: ``test_round2_report_numbers_reproduce_from_current_code`` is run
   exactly as landed on main (m21648, PR #1061), once.  The pass/fail receipt
   is recorded verbatim; a failure is an honest result, not something to fix
   here (the fix belongs to the branch that owns those files).
3. Diagnosis (runs regardless, to separate the two candidate root causes):
   * variant ``as_main``   -- one fresh ``run_grillage_plastic_verification``
     call with the module exactly as checked out;
   * variant ``plate_mid`` -- one fresh call with ``MemberSection`` patched to
     default ``web_origin="plate_mid"`` (the convention the round-2 report was
     published with, before the round-7 junction fix moved the default to
     ``plate_bottom``).
   Each variant's case-study / member-system / sensitivity cells are compared
   programmatically against the report's printed cells.

Pass bands (fixed before the run):
* pressure cells: the report prints 3 decimals in MPa, so agreement means
  ``|fresh_Pa / 1e6 - printed| <= 1.1e-3`` (half-ulp 5e-4 plus rounding slack);
* dimensionless cells (reserve, margin): ``abs <= 1.1e-3``;
* gate-table got/reference cells: printed in the module's native units,
  agreement means relative deviation ``<= 1e-5`` (the landed test's own band).

Output: one JSON (comparison tables + pytest receipts + environment) written to
``--out`` and echoed on stdout.  No number in the round-3 document is typed by
hand; every figure is injected from this JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round2.md"

PRINT_BAND = 1.1e-3
GATE_REL_BAND = 1e-5
SLOW_TEST = (
    "tests/test_grillage_plastic_doc_artifact_gate.py::"
    "test_round2_report_numbers_reproduce_from_current_code"
)


# --- report parsing (same conventions as the landed gate test) ---------------

def _num(cell: str) -> float:
    text = cell.replace("%", "").replace("\u2212", "-").replace("**", "").strip()
    return float(text)


def _table(markdown: str, header_key: str) -> list[list[str]]:
    lines = markdown.splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.strip().startswith("|") and header_key in line)
    rows: list[list[str]] = []
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):
            continue
        rows.append(cells)
    return rows


# --- comparison helpers -------------------------------------------------------

def _entry(cell: str, fresh: float, *, scale: float = 1.0) -> dict:
    """Compare one printed cell against a fresh module value.

    ``scale`` converts the fresh value into the printed unit (1e6 for Pa->MPa).
    """
    printed = _num(cell)
    converted = fresh / scale
    return {
        "printed": printed,
        "fresh_raw": fresh,
        "fresh_converted": converted,
        "abs_dev": abs(converted - printed),
        "within_band": abs(converted - printed) <= PRINT_BAND,
    }


def _rel_entry(cell: str, fresh: float) -> dict:
    printed = _num(cell)
    rel = abs(fresh - printed) / max(abs(printed), 1e-30)
    return {
        "printed": printed,
        "fresh_raw": fresh,
        "rel_dev": rel,
        "within_band": rel <= GATE_REL_BAND,
    }


def _compare_variant(fresh: dict, doc: str) -> dict:
    case = fresh["case_study"]["16"]
    panel, grillage, ultimate, governing, margin = _table(
        doc, "| plate-field limit [MPa] |")[0]

    cells: dict[str, dict] = {
        "case_panel_MPa": _entry(panel, case["ice_pressure_panel_limit"], scale=1e6),
        "case_grillage_MPa": _entry(grillage, case["ice_pressure_grillage_plastic"], scale=1e6),
        "case_ultimate_MPa": _entry(ultimate, case["ice_pressure_ultimate"], scale=1e6),
        "case_margin": _entry(margin, case["margin_vs_design"]),
        "case_governing_matches": {
            "printed": governing,
            "fresh": f"{case['governing_mode']} ({case['governing_member_line']})",
            "within_band": governing == f"{case['governing_mode']} ({case['governing_member_line']})",
        },
    }
    for row in _table(doc, "| member system |"):
        name = row[0]
        record = case["systems"][name]
        cells[f"{name}_p_ult_MPa"] = _entry(row[1], record["ice_pressure_ultimate"], scale=1e6)
        cells[f"{name}_first_hinge_MPa"] = _entry(row[2], record["ice_pressure_first_hinge"], scale=1e6)
        cells[f"{name}_reserve"] = _entry(row[3], record["plastic_reserve_ratio"])
        cells[f"{name}_hinge_count"] = {
            "printed": int(_num(row[4])),
            "fresh": len(record["hinges"]),
            "within_band": int(_num(row[4])) == len(record["hinges"]),
        }

    sens = fresh["sensitivity"]
    rows = _table(doc, "| patch length [m] |")
    for k, (row, record) in enumerate(zip(rows, sens)):
        cells[f"sens{k}_grillage_MPa"] = _entry(
            row[2], record["ice_pressure_grillage_plastic"], scale=1e6)
        cells[f"sens{k}_panel_MPa"] = _entry(
            row[3], record["ice_pressure_panel_limit"], scale=1e6)
        cells[f"sens{k}_ultimate_MPa"] = _entry(
            row[4], record["ice_pressure_ultimate"], scale=1e6)
        cells[f"sens{k}_governing_matches"] = {
            "printed": row[5],
            "fresh": record["governing_mode"],
            "within_band": row[5] == record["governing_mode"],
        }

    by_name = {c["gate"]: c for c in fresh["checks"]}
    gates = {}
    for name, got, reference, error, allowed, verdict in _table(
            doc, "| gate | got | reference | error | allowed | verdict |"):
        record = by_name[name]
        gates[name] = {
            "got": _rel_entry(got, record["got"]),
            "reference": _rel_entry(reference, record["reference"]),
        }

    def _all_ok(d: dict) -> bool:
        out = True
        for v in d.values():
            if isinstance(v, dict):
                out = out and (_all_ok(v) if "within_band" not in v
                               else bool(v["within_band"]))
        return out

    return {"cells": cells, "gates": gates,
            "all_cells_within_band": _all_ok(cells),
            "all_gates_within_band": _all_ok(gates)}


# --- driver -------------------------------------------------------------------

def run_pytest(args: list[str]) -> dict:
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *args, "-q", "--no-header"],
        cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "src"},
    )
    tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
    return {"args": args, "returncode": proc.returncode,
            "passed": proc.returncode == 0,
            "wall_seconds": time.time() - t0, "output_tail": tail}


def fresh_run(pinned: bool) -> tuple[dict, float]:
    import tensorfem.grillage_ice_ultimate as giu
    from tensorfem.grillage_plastic_verification import (
        run_grillage_plastic_verification,
    )

    original = giu.MemberSection
    if pinned:
        class _PlateMid(original):
            def __init__(self, *args, **kwargs):
                kwargs.setdefault("web_origin", "plate_mid")
                super().__init__(*args, **kwargs)
        giu.MemberSection = _PlateMid
    try:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            result = run_grillage_plastic_verification(out_dir=tmp,
                                                       make_figures=False)
        return result, time.time() - t0
    finally:
        giu.MemberSection = original


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="round3_reproducibility.json")
    args = parser.parse_args()

    doc = DOC.read_text()
    import tensorfem
    receipt: dict = {
        "protocol": {
            "print_band_abs": PRINT_BAND,
            "gate_rel_band": GATE_REL_BAND,
            "stopping_rule": "single run per variant, no re-run on failure",
            "slow_lane_fix_policy": (
                "the slow-lane test is run exactly as landed (m21648); a "
                "failure is recorded honestly and its root cause diagnosed "
                "by the two fresh-run variants; no test or module file is "
                "edited here because another open branch owns those files"),
        },
        "environment": {
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                     capture_output=True,
                                     text=True).stdout.strip(),
            "dirty": subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                    capture_output=True,
                                    text=True).stdout.strip() != "",
            "python": platform.python_version(),
            "tensorfem_path": tensorfem.__file__,
        },
        "report_printed_case_row": _table(
            doc, "| plate-field limit [MPa] |")[0],
    }

    receipt["fast_lane"] = run_pytest(
        ["tests/test_grillage_plastic_doc_artifact_gate.py", "-m", "not slow"])
    receipt["slow_lane_as_landed"] = run_pytest([SLOW_TEST])

    fresh_a, wall_a = fresh_run(pinned=False)
    receipt["diagnostic_as_main"] = {
        "wall_seconds": wall_a,
        "n_failed_gates": fresh_a["n_failed"],
        "comparison": _compare_variant(fresh_a, doc),
    }
    fresh_b, wall_b = fresh_run(pinned=True)
    receipt["diagnostic_plate_mid_pinned"] = {
        "wall_seconds": wall_b,
        "n_failed_gates": fresh_b["n_failed"],
        "comparison": _compare_variant(fresh_b, doc),
    }

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=False) + "\n")
    print(json.dumps(receipt, indent=1, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
