"""Regression gate for benchmark FEM-ROTATING-DISK (BENCH-FEM-ROTATING-DISK).

Guards the case.json reference values against drift: the three refs must
match the Timoshenko-Goodier Sec. 32 closed form (repo oracle) to 1e-6
relative, and the oracle's own self-checks (free rims, radial equilibrium,
compatibility, global hoop-force balance) must still vanish.  The 1e-6
tolerance (not tighter) is deliberate: the design spec's sigma_theta_mid and
u_r_mid refs carry last-digit rounding (7.1e-8 and 1.2e-8 relative vs the
exact closed form), which is negligible against the 3% gate.  The full FEM
ladder is exercised by run.py (one-click) and by tests/test_rotating_disk.py;
this file is the cheap reference-integrity gate.
"""
import json
from pathlib import Path

import pytest
import torch

from tensorfem.rotating_disk import RotatingDisk

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks" / "FEM-ROTATING-DISK"

R_MID = 0.75


@pytest.fixture(scope="module")
def case():
    return json.loads((BENCH / "case.json").read_text())


@pytest.fixture(scope="module")
def disk(case):
    p = case["params"]
    return RotatingDisk(
        outer=p["outer_radius_m"],
        inner=p["inner_radius_m"],
        young_modulus=p["E_Pa"],
        poisson_ratio=p["nu"],
        density=p["rho_kg_m3"],
        omega=p["omega_rad_s"],
        thickness=p["thickness_m"],
    )


def _refs(case):
    return {r["quantity"]: r["value"] for r in case["ref"]}


def test_case_refs_match_closed_form(case, disk):
    refs = _refs(case)
    a = disk.inner
    got = {
        "sigma_theta_peak_bore": disk.sigma_peak(),
        "sigma_theta_mid": float(
            disk.sigma_theta(torch.tensor(R_MID, dtype=torch.float64))),
        "u_r_mid": float(disk.u_r(torch.tensor(R_MID, dtype=torch.float64))),
    }
    for q in refs:
        assert abs(got[q] - refs[q]) / abs(refs[q]) < 1e-6, q


def test_oracle_self_checks_vanish(disk):
    r = torch.linspace(disk.inner, disk.outer, 25, dtype=torch.float64)
    assert float(disk.equilibrium_residual(r).abs().max()) < 1e-8
    assert float(disk.compatibility_residual(r).abs().max()) < 1e-10
    inner, outer = disk.rim_tractions()
    peak = disk.sigma_peak()
    assert abs(inner) <= 1e-12 * peak
    assert abs(outer) <= 1e-12 * peak
    lhs, rhs = disk.hoop_force_balance()
    assert abs(lhs - rhs) / abs(rhs) < 1e-6


def test_case_params_are_si_and_consistent(case):
    p = case["params"]
    # rpm and omega must agree (omega = 2*pi*rpm/60)
    import math
    assert abs(p["omega_rad_s"] - 2.0 * math.pi * p["rpm"] / 60.0) \
        < 1e-9 * p["omega_rad_s"]
    assert p["inner_radius_m"] < p["outer_radius_m"]
    assert p["thickness_m"] > 0.0
    assert -1.0 < p["nu"] < 0.5
