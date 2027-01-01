"""Fast-lane gate on the committed round-2 evidence JSON -- no solver call.

Background.  Audit finding **F6** of
``docs/AUDIT-GAP-PP-5-GRILLAGE-ULTIMATE-independent-review.md`` complained that
the machine-readable evidence behind the round-2 report never reached the tree.
That was closed in two steps: the report<->code link became the slow-lane test
``test_grillage_plastic_doc_artifact_gate.py::test_round2_report_numbers_reproduce_from_current_code``
(recomputes everything from the current code), and mission m21686 committed the
evidence itself to the tracked directory ``docs/grillage_plastic_collapse/``.

Nothing, however, gated the *committed* file: it can silently drift from the
report (a regeneration under a different ``web_origin`` convention, a partial
copy, a bad merge) and no CI lane would notice, because the slow lane recomputes
into ``tmp_path`` and never reads the tracked copy.  This module closes that
hole in the fast lane: every number the round-2 report prints must equal the
corresponding cell of the committed evidence JSON.

Convention note (round 7).  ``docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round7.md``
changed the ``MemberSection`` web-root default from ``plate_mid`` (historic,
double-counted web/plate overlap) to ``plate_bottom`` and kept ``plate_mid``
"only to reproduce numbers published before the junction was corrected".  The
round-2 report is exactly such a published record: its member-governed numbers
(transverse frame 6.938 MPa, longitudinal stiffener 118.260 MPa, ...) are
``plate_mid`` numbers.  The committed evidence must therefore be a ``plate_mid``
run to be the report's evidence; the test below pins that convention explicitly
so a future regeneration under the new default fails here loudly instead of
drifting silently.  Current-convention (``plate_bottom``) numbers are reported
in the round-7 document and must not be written into this file.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.test_grillage_plastic_doc_artifact_gate import (
    DESIGN_PRESSURE,
    _case_study_row,
    _convergence_rows,
    _doc,
    _gate_rows,
    _num,
    _sensitivity_rows,
    _table,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "grillage_plastic_collapse" / "grillage_plastic_verification.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    assert EVIDENCE.is_file(), (
        f"{EVIDENCE} is missing: the round-2 report's committed evidence must "
        "stay in the tree (audit finding F6)")
    return json.loads(EVIDENCE.read_text())


# --- the file is the report's evidence, under the report's convention ---------

def test_committed_evidence_is_clean_and_uses_the_report_convention(evidence: dict):
    assert evidence["anchor"] == "GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE"
    assert evidence["module"] == "tensorfem.grillage_plastic_collapse"
    assert evidence["n_failed"] == 0 and evidence["all_passed"], (
        "the committed evidence itself records failed gates")
    # the round-2 report is a plate_mid record (round-7 convention split):
    # its transverse-frame hinge moment is the plate_mid plastic modulus.
    assert evidence.get("web_origin", "plate_mid") == "plate_mid", (
        "committed evidence is not a plate_mid run; regenerate with "
        "web_origin='plate_mid' or move it to the round-7 convention explicitly")
    assert evidence["reference"]["Mp_frame"] == pytest.approx(904843.38, rel=1e-4)


# --- every printed number of the report equals the committed cell -------------

def test_committed_evidence_gate_table_matches_the_report(evidence: dict):
    by_name = {c["gate"]: c for c in evidence["checks"]}
    for name, got, reference, error, allowed, verdict in _gate_rows(_doc()):
        assert name in by_name, f"report names gate {name!r}, evidence lacks it"
        record = by_name[name]
        assert record["passed"], name
        assert _num(got) == pytest.approx(record["got"], rel=1e-5), name
        assert _num(reference) == pytest.approx(record["reference"], rel=1e-5), name
        assert _num(error) == pytest.approx(100.0 * record["rel_error"], abs=1e-3), name
        assert _num(allowed) == pytest.approx(100.0 * record["allowed"], abs=6e-3), name


def test_committed_evidence_case_study_matches_the_report(evidence: dict):
    case = evidence["case_study"]["16"]
    panel, grillage, ultimate, governing, margin = _case_study_row(_doc())
    # the report prints MPa, the evidence JSON stores Pa
    assert _num(panel) == pytest.approx(case["ice_pressure_panel_limit"] / 1e6,
                                        abs=1e-3)
    assert _num(grillage) == pytest.approx(
        case["ice_pressure_grillage_plastic"] / 1e6, abs=1e-3)
    assert _num(ultimate) == pytest.approx(case["ice_pressure_ultimate"] / 1e6,
                                           abs=1e-3)
    assert governing == f"{case['governing_mode']} ({case['governing_member_line']})"
    assert _num(margin) == pytest.approx(case["margin_vs_design"], abs=1e-3)
    for row in _table(_doc(), "| member system |"):
        record = case["systems"][row[0]]
        assert _num(row[1]) == pytest.approx(
            record["ice_pressure_ultimate"] / 1e6, abs=1e-3), row[0]
        assert _num(row[2]) == pytest.approx(
            record["ice_pressure_first_hinge"] / 1e6, abs=1e-3), row[0]
        assert _num(row[3]) == pytest.approx(
            record["plastic_reserve_ratio"], abs=1e-3), row[0]
        assert int(_num(row[4])) == len(record["hinges"]), row[0]


def test_committed_evidence_convergence_matches_the_report(evidence: dict):
    convergence = {int(c["elements_per_span"]): c for c in evidence["convergence"]}
    for elements, v1, v4 in _convergence_rows(_doc()):
        record = convergence[int(_num(elements))]
        assert _num(v1) == pytest.approx(
            100.0 * record["V1_relative_error"], abs=1e-3), elements
        assert _num(v4) == pytest.approx(
            100.0 * record["V4_relative_error"], abs=1e-3), elements


def test_committed_evidence_sensitivity_matches_the_report(evidence: dict):
    rows = _sensitivity_rows(_doc())
    assert len(rows) == len(evidence["sensitivity"])
    for row, record in zip(rows, evidence["sensitivity"]):
        assert _num(row[0]) == pytest.approx(record["patch_length"], abs=1e-3)
        assert _num(row[1]) == pytest.approx(record["axial_ratio"], abs=1e-3)
        assert _num(row[2]) == pytest.approx(
            record["ice_pressure_grillage_plastic"] / 1e6, abs=1.1e-3)
        assert _num(row[3]) == pytest.approx(
            record["ice_pressure_panel_limit"] / 1e6, abs=1.1e-3)
        assert _num(row[4]) == pytest.approx(
            record["ice_pressure_ultimate"] / 1e6, abs=1.1e-3)
        assert row[5] == record["governing_mode"]


def test_committed_evidence_margin_is_against_the_design_pressure(evidence: dict):
    """The printed margin must stay ultimate / 4.000 MPa (caller-supplied)."""
    case = evidence["case_study"]["16"]
    assert case["margin_vs_design"] == pytest.approx(
        case["ice_pressure_ultimate"] / (DESIGN_PRESSURE * 1e6), abs=1e-3)
