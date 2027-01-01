"""Integrity guard: the v10 synthesis verdict must match the checked-in evidence.

Anchor ``XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION``.

``docs/xval_implicit_ibm_aitken_v10.md`` is the consolidated acceptance record
of the anchor.  Its consolidated tables quote numbers from two checked-in
evidence files:

* ``benchmarks/xval_implicit_ibm_aitken_convergence_artifacts/evidence.json``
  (full two-axis convergence study, re-baselined by the m36809 refresh with
  the hardened period-estimator fallback chain), and
* ``benchmarks/xval_implicit_ibm_aitken_convergence_artifacts/quick/evidence.json``
  (the quick confinement sweep delivered with mission m21585).

History shows the drift risk is real: the m36809 evidence refresh changed the
extrapolated limit (8.59 % -> 5.84 %), the ``B_c32_L288`` point and the blind
prediction errors, and the v10 doc silently kept the stale values until
mission m37715 re-baselined it.  These tests lock every quoted number to its
source JSON so the doc cannot drift again (zero-hand-copy discipline).

If a future refresh regenerates the evidence, update the doc numbers **from
the JSON** (never by hand) and these tests will verify the sync.
"""

import json
import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE / ".."
ART = ROOT / "benchmarks" / "xval_implicit_ibm_aitken_convergence_artifacts"

DOC = (ROOT / "docs" / "xval_implicit_ibm_aitken_v10.md").read_text()
FULL = json.loads((ART / "evidence.json").read_text())
QUICK = json.loads((ART / "quick" / "evidence.json").read_text())
QUICK_SUMMARY = (ART / "quick" / "summary.md").read_text()

FULL_PER = {p["name"]: p for p in FULL["analysis"]["per_case_error"]}
FULL_CASES = {c["name"]: c for c in FULL["cases"]}
FULL_LIMIT = FULL["analysis"]["limit"]
FULL_BLIND = sorted(FULL["analysis"]["blind_checks"], key=lambda b: b["rel_error"])


def _pct(x, nd=2):
    """Fraction -> percent string with fixed decimals."""
    return f"{100 * x:.{nd}f}"


def _assert_in_doc(fragment, msg):
    assert fragment in DOC, f"v10 doc out of sync with evidence: {msg}\n  missing: {fragment!r}"


# ---------------------------------------------------------------------------
# Full convergence study: per-resolution coupled frequency rows
# ---------------------------------------------------------------------------


class TestV10DocMatchesConvergenceEvidence:
    """Every convergence-study number quoted in the v10 doc must come from the JSON."""

    @pytest.mark.parametrize("case_name,c_label", [
        ("B_c8_L72", "c=8 dx"),
        ("A_c16_L144", "c=16 dx"),
        ("B_c24_L216", "c=24 dx"),
        ("B_c32_L288", "c=32 dx"),
    ])
    def test_consolidated_table_frequency_row(self, case_name, c_label):
        """The §4.2 consolidated table row matches per_case_error exactly."""
        p = FULL_PER[case_name]
        row = (f"| **Coupled f/f_vac, {c_label}** | 0.7906 "
               f"| {p['f_ratio_measured']:.4f} | {_pct(p['f_ratio_error'])} % | **yes** |")
        _assert_in_doc(row, f"{case_name} frequency row")

    def test_consolidated_table_extrapolated_limit_row(self):
        lim = FULL_LIMIT
        row = (f"| **Extrapolated limit (convergence study)** | 0.7906 "
               f"| {lim['f_ratio_limit']:.4f} | {_pct(lim['f_ratio_error_limit'])} % | **yes** |")
        _assert_in_doc(row, "extrapolated limit row")

    @pytest.mark.parametrize("case_name,c_label", [
        ("B_c8_L72", "8"),
        ("A_c16_L144", "16"),
        ("B_c24_L216", "24"),
        ("B_c32_L288", "32"),
    ])
    def test_convergence_trend_table_row(self, case_name, c_label):
        """The §4.3 trend table matches per_case_error exactly."""
        p = FULL_PER[case_name]
        row = f"| {c_label} | {p['f_ratio_measured']:.4f} | {_pct(p['f_ratio_error'])} % |"
        _assert_in_doc(row, f"{case_name} trend row")

    def test_trend_table_limit_row(self):
        lim = FULL_LIMIT
        row = (f"| **limit (conv.)** | **{lim['f_ratio_limit']:.4f}** "
               f"| **{_pct(lim['f_ratio_error_limit'])} %** |")
        _assert_in_doc(row, "convergence-study limit row")

    def test_raw_added_mass_rows(self):
        """Raw added-mass ratios (the honest-fail rows) match the JSON."""
        mr_c8 = FULL_CASES["B_c8_L72"]["mass_ratio_measured"]
        mr_c16 = FULL_CASES["A_c16_L144"]["mass_ratio_measured"]
        _assert_in_doc(f"| Raw added mass, c=8 dx | ρπc² | {mr_c8:.2f}× | 83 % | no |",
                       "raw added mass c=8")
        _assert_in_doc(f"| Raw added mass, c=16 dx | ρπc² | {mr_c16:.2f}× | 47 % | no |",
                       "raw added mass c=16")
        lim_mr = FULL_LIMIT["mass_ratio_limit"]
        lim_res = FULL_LIMIT["mass_ratio_residual"]
        _assert_in_doc(
            f"| Raw added mass limit (v9 / conv. study) | ρπc² "
            f"| 1.18× / {lim_mr:.2f}× | 18 % / {_pct(lim_res, 0)} % | no |",
            "raw added mass limit row")

    def test_blind_prediction_caveat(self):
        """Caveat 3 quotes the two blind-check mass-ratio errors."""
        e = [_pct(b["rel_error"], 1) for b in FULL_BLIND]
        _assert_in_doc(
            f"configurations has {e[0]} % and {e[1]} % relative error on the mass ratio",
            "blind prediction errors")

    def test_extrapolation_bracket_statement(self):
        """The bracket statement uses the refreshed limit error."""
        lim_err = _pct(FULL_LIMIT["f_ratio_error_limit"])
        _assert_in_doc(
            f"convergence study joint fit) bracket the true limit between 3.2 % and {lim_err} %.",
            "extrapolation bracket")

    def test_verdict_section_limit_bracket(self):
        """§7 verdict table brackets the limit between the v9 and conv.-study values."""
        lim_err = _pct(FULL_LIMIT["f_ratio_error_limit"])
        _assert_in_doc(f"| **Extrapolated limit** | 0.7906 | 0.7226–0.766 | 3.2–{lim_err[:3]} % | **yes** |",
                       "verdict limit bracket")
        _assert_in_doc("with the error decreasing monotonically toward a limit of 3.2–5.8 %.",
                       "verdict prose bracket")

    def test_verdict_pass_statement_present(self):
        """The acceptance verdict must stay PASS while every error is < 15 %."""
        _assert_in_doc("**Verdict: PASS on the coupled FSI acceptance criterion (< 15 %).**",
                       "PASS verdict")
        for name, p in FULL_PER.items():
            assert p["f_ratio_error"] < 0.15, f"{name} exceeds acceptance; doc verdict stale"
        assert FULL_LIMIT["f_ratio_error_limit"] < 0.15, "limit exceeds acceptance; doc verdict stale"

    def test_provenance_note_pins_evidence_timestamp(self):
        """The refresh note must pin the exact evidence.json generation timestamp."""
        _assert_in_doc(f"`evidence.json` generated {FULL['generated']}", "provenance timestamp")


class TestQuickSummaryMatchesQuickEvidence:
    """The m21585 quick summary table must match quick/evidence.json (zero hand copy)."""

    def test_quick_case_rows(self):
        for case in QUICK["cases"]:
            row = (f"| {case['name']} | {case['c']:.0f} | {case['L']:.0f} "
                   f"| {case['blockage']:.3f} | {case['ds']:.2f} "
                   f"| {case['omega_lbm']:.2f} | {case['mass_ratio_measured']:.4f} "
                   f"| {case['f_ratio_measured']:.4f} | {case['f_ratio_ref']:.4f} "
                   f"| {_pct(case['f_ratio_error'])} | "
                   f"{'yes' if case['f_ratio_error'] < QUICK['acceptance_tol'] else 'NO'} |")
            _assert_in_doc_q(row, f"quick case {case['name']}")

    def test_quick_confinement_fit(self):
        fit = QUICK["analysis"]["confinement_fit"]
        _assert_in_doc_q(f"limit **{fit['r0']:.4f}**", "quick confinement r0")
        _assert_in_doc_q(f"**delta = {QUICK['analysis']['inflation_fit']['delta']:.2f} dx**",
                         "quick inflation delta")

    def test_quick_resolution_plan(self):
        plan = QUICK["analysis"]["resolution_plan"]
        tight, loose = plan[0], plan[1]
        _assert_in_doc_q(f"| 3 % | {tight['mass_ratio_allowed']:.3f} "
                         f"| {tight['c_over_delta_required']:.1f} "
                         f"| {round(tight['c_required_delta_units'])} |", "quick plan 3 % row")
        _assert_in_doc_q(f"| 15 % | {loose['mass_ratio_allowed']:.3f} "
                         f"| {loose['c_over_delta_required']:.1f} "
                         f"| {round(loose['c_required_delta_units'])} |", "quick plan 15 % row")


def _assert_in_doc_q(fragment, msg):
    assert fragment in QUICK_SUMMARY, f"quick summary.md out of sync with quick evidence: {msg}\n  missing: {fragment!r}"


class TestGuardCoversTheQuotedSources:
    """Meta-guard: the doc really references the files this test checks against."""

    def test_doc_references_both_evidence_sources(self):
        assert "xval_implicit_ibm_aitken_convergence_artifacts" in DOC or \
            "convergence study" in DOC
        assert "tests/test_xval_v10_doc_evidence_sync.py" in DOC
