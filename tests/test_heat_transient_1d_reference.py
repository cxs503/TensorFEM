"""Regression gate for benchmark FEM-HEAT-TRANSIENT-1D (BENCH-FEM-HEAT-TRANSIENT-1D).

Root cause guarded here (R2, m29943):

The benchmark's Carslaw & Jaeger reference series was summed with a bare
``abs(term) < 1e-12`` break.  At the mid-length probe x = L/2 every even
mode vanishes (sin(n*pi/2) = 0), so the loop stopped at n = 2 and skipped
the still-significant n = 3 odd mode, returning a wrong "exact" value of
26.272682 K instead of the full-series 26.275627 K (the case.json
reference 26.2756 K is the correct full-series value).

The FEM solve itself was never wrong (26.265157 K); the comparison target
was.  These tests fail on the old truncation and pass on the guarded
break (``n > 2 and abs(term) < 1e-14``).
"""
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "FEM-HEAT-TRANSIENT-1D"
FLOAT = torch.float64

# Probe point of the benchmark case
PROBE_X = 0.5
PROBE_T = 10.0
# Full-series value, evaluated independently below (no early break)
FULL_SERIES_T_MID = 26.275626981012547


def _load_run_module():
    spec = importlib.util.spec_from_file_location(
        "heat_transient_1d_run", BENCH / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _full_series(x: float, t: float, n_max: int = 200) -> float:
    """Independent full-series evaluation of the Carslaw & Jaeger closed form."""
    L, T1, alpha = 1.0, 100.0, 0.01
    steady = T1 * (1.0 - x / L)
    s = 0.0
    for n in range(1, n_max + 1):
        s += ((1.0 / n) * math.sin(n * math.pi * x / L)
              * math.exp(-alpha * (n * math.pi / L) ** 2 * t))
    return steady - (2.0 * T1 / math.pi) * s


@pytest.fixture(scope="module")
def run_mod():
    return _load_run_module()


def test_full_series_reference_value():
    """Sanity: the independent full-series evaluation reproduces the ref."""
    assert abs(_full_series(PROBE_X, PROBE_T) - FULL_SERIES_T_MID) < 1e-9


def test_reference_series_not_truncated_at_probe(run_mod):
    """exact_T at the probe must include the n=3 mode (fails on old break)."""
    got = float(run_mod.exact_T(
        torch.tensor([PROBE_X], dtype=FLOAT), PROBE_T)[0])
    want = _full_series(PROBE_X, PROBE_T)
    assert abs(got - want) < 1e-8, (
        f"reference series truncated at probe: got {got!r}, "
        f"full series {want!r}")


def test_reference_matches_carslaw_jaeger_ref(run_mod):
    """The probe value must reproduce the case.json ref 26.2756 K."""
    got = float(run_mod.exact_T(
        torch.tensor([PROBE_X], dtype=FLOAT), PROBE_T)[0])
    ref = json.loads((BENCH / "case.json").read_text(encoding="utf-8"))
    ref_value = ref["ref"]["value"]
    rel = abs(got - ref_value) / ref_value
    assert rel < 5e-5, f"got {got!r} vs ref {ref_value!r} (rel {rel:.3e})"


def test_fem_probe_within_two_percent_of_ref(run_mod):
    """End-to-end: FEM probe value inside the 2% benchmark gate of the ref."""
    res = run_mod.run()
    ref = json.loads((BENCH / "case.json").read_text(encoding="utf-8"))
    ref_value = ref["ref"]["value"]
    rel = abs(res["T_numeric"] - ref_value) / ref_value
    assert rel < ref["tolerance"]["rel_tol"], (
        f"FEM {res['T_numeric']!r} vs ref {ref_value!r} (rel {rel:.3e})")


@pytest.mark.parametrize("t", [0.01, 0.5, 1.0, 1.01, 2.0])
def test_early_reference_at_single_nodes(run_mod, t):
    # A single nodal probe can annul every second or every fourth mode.
    for x in (0.05, 0.25, 0.5, 0.75):
        got = run_mod.exact_T(torch.tensor(x, dtype=FLOAT), t).item()
        assert got == pytest.approx(_full_series(x, t, 1000), abs=1e-10)
