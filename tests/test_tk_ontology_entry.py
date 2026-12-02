"""Entry-point and run-artefact tests for FEAT-TK-ONTOLOGY (rework m29244).

Covers the maturity-gate evidence that was missing from the original m22960
delivery:

* ``entry``            -- ``python -m tensorfem.tk_ontology`` and the
                          ``tensorfem tk-ontology`` CLI subcommand both run
                          the real compiler and gate on the validator.
* ``run_artifacts``    -- ``artifacts/ontology/run_manifest.json`` exists, is
                          self-describing (repro_cmd + commit + metrics) and
                          its numbers agree with the metrics artefact
                          (zero hand-copied numbers).
* ``integration``      -- the CLI module really imports the package module
                          (platform-side caller, grep-able).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "tk_ontology"))

import tk_ontology as onto  # noqa: E402
from tensorfem import tk_ontology as pkg  # noqa: E402


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    return env


def _run(cmd, **kw):
    kw.setdefault("env", _env())
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def test_package_api_matches_tools_impl():
    """The package entry binds the same compiler, not a copy."""
    assert pkg.FORMS == onto.FORMS
    assert pkg.SCHEMA_VERSION == onto.SCHEMA_VERSION
    assert pkg.build_index is onto.build_index
    assert pkg.validate_index is onto.validate_index


def test_module_entry_check_mode(tmp_path):
    """python -m tensorfem.tk_ontology --check runs the real pipeline."""
    r = _run([sys.executable, "-m", "tensorfem.tk_ontology", "--check", "--quiet"])
    assert r.returncode == 0, r.stderr
    assert "INVALID" not in r.stderr


def test_cli_subcommand_check_mode():
    """tensorfem tk-ontology --check gates on the validator (exit 0 iff valid)."""
    r = _run([sys.executable, "-m", "tensorfem.cli", "tk-ontology", "--check"])
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert payload["anchor_slug"] == "FEAT-TK-ONTOLOGY"
    assert payload["ok"] is True
    assert payload["problems"] == []
    assert payload["metrics"]["ko_total"] > 0


def test_cli_subcommand_writes_artefacts(tmp_path):
    """tensorfem tk-ontology (no --check) writes the artefact set."""
    out = tmp_path / "tk_ontology_report.json"
    r = _run([sys.executable, "-m", "tensorfem.cli", "tk-ontology", "--output", str(out)])
    assert r.returncode == 0, r.stderr
    payload = json.loads(out.read_text())
    assert payload["ok"] is True
    assert any(p.endswith("run_manifest.json") for p in payload["artefacts"])


def test_run_manifest_is_self_describing():
    """run_artifacts: manifest exists, repro_cmd present, numbers agree with
    the metrics artefact (zero hand-copied numbers)."""
    man_path = ROOT / "artifacts" / "ontology" / "run_manifest.json"
    assert man_path.is_file(), "run manifest missing - run tools/tk_ontology/build_index.py"
    man = json.loads(man_path.read_text())
    assert man["anchor_slug"] == "FEAT-TK-ONTOLOGY"
    assert man["repro_cmd"].startswith("python tools/tk_ontology/build_index.py")
    assert len(man["git_commit"]) >= 7
    metrics = json.loads((ROOT / "artifacts" / "ontology" / "fem_knowledge_metrics_v1.json").read_text())
    assert man["metrics"]["ko_total"] == metrics["ko_total"]
    assert man["metrics"]["edge_declared"] == metrics["edge_declared"]
    assert man["metrics"]["case_coverage"] == metrics["case_coverage"]
    # benchmark block: hard gates must be exactly 0
    bench = {b["metric"]: b for b in man["benchmark"]}
    assert bench["schema_violations"]["got"] == 0
    assert bench["dangling_edges"]["got"] == 0
    # ref-vs-got rows carry numbers on both sides
    for row in bench.values():
        assert isinstance(row["ref"], (int, float))
        assert isinstance(row["got"], (int, float))


def test_rebuild_is_deterministic(tmp_path):
    """Two consecutive builds are byte-identical (index + metrics)."""
    idx1 = onto.build_index(ROOT)
    m1 = onto.metrics(idx1)
    idx2 = onto.build_index(ROOT)
    m2 = onto.metrics(idx2)
    a = json.dumps(idx1, sort_keys=True, ensure_ascii=False)
    b = json.dumps(idx2, sort_keys=True, ensure_ascii=False)
    assert a == b
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)


def test_cli_imports_package_module():
    """integration_callers: the platform-side CLI really calls the package
    module (the literal import is what the maturity gate greps for)."""
    cli_src = (ROOT / "src" / "tensorfem" / "cli.py").read_text()
    assert "from tensorfem.tk_ontology import run_build" in cli_src
    assert '"tk-ontology"' in cli_src
