"""GAP-PP-3-ICE-STRUCT-PLASTIC-SET — HPC-verification regression tests.

This file pins the two defects that kept the anchor's HPC verification
(``scripts/run_gap_pp3_hpc_verification.py``, job cj3393) from ever producing
results, plus the honest model-offset semantics the run exposes:

1. **Patch/mesh alignment** — ``patch_plate_mesh`` requires the patch edges to
   fall on node lines.  For the anchor geometry (1.0 m plate, 0.5 m centred
   patch) the patch edges sit at 0.25 / 0.75, so the mesh count must be a
   multiple of 4.  The original HPC script used ``[6, 8, 10]``; 6 and 10 raise
   ``ValueError`` and the whole verification died on the first mesh.  The fast
   test below pins the constraint so a future edit cannot silently re-break the
   script.

2. **Limit-load extraction** — with in-plane restraint + geometric membrane
   action the load-deflection path stiffens and never turns over, so
   ``PatchPath.measured_limit_load`` (the structural limit point) is ``None``.
   The plastic (bending) limit load that the Ilyushin / yield-line bounds
   bracket is read with ``limit_load_from_path`` instead.  The slow test runs a
   coarse FE path and checks the permanent-set semantics and the honest
   first-yield model offset (geometric + restrained first yield sits *above*
   the linear Navier pressure, it is not a 5 % violation).

The heavy three-grid sweep itself runs on the compute queue (see the HPC
script); only the coarse 4x4 path is exercised here so the slow lane stays
bounded.
"""
from __future__ import annotations

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensorfem.plate_patch_plastic_limit import (  # noqa: E402
    analytic_first_yield_pressure,
    limit_load_from_path,
    patch_plate_mesh,
    run_patch_plastic_path,
    yield_line_patch_upper_bound,
)

# Anchor geometry / material (identical to the HPC script and the anchor evidence)
A = B = 1.0
T = 0.02
E = 210.0e9
NU = 0.3
SY = 355.0e6          # DH36 @ -20 C nominal
PATCH = (0.5, 0.5)
HARDENING = 1.0e6     # near-perfectly plastic


# ---------------------------------------------------------------------------
# 1. patch/mesh alignment constraint (root cause of the cj3393 failure)
# ---------------------------------------------------------------------------

def _mesh_ok(nx: int) -> bool:
    try:
        patch_plate_mesh(A, B, T, nx, nx, young=E, poisson=NU,
                         yield_stress=SY, hardening=HARDENING,
                         layers=3, patch=PATCH)
        return True
    except ValueError:
        return False


@pytest.mark.parametrize("nx", [4, 8, 12])
def test_anchor_mesh_levels_align_with_patch(nx):
    """The HPC script's mesh levels must all be valid for the anchor patch."""
    assert _mesh_ok(nx), f"nx={nx} must align the 0.5 m patch on the 1.0 m plate"


@pytest.mark.parametrize("nx", [6, 10])
def test_non_aligned_mesh_levels_rejected(nx):
    """The original [6, 8, 10] levels: 6 and 10 do NOT align the patch edges."""
    assert not _mesh_ok(nx), f"nx={nx} must be rejected (patch edge off node line)"


def test_alignment_rule_is_multiple_of_four():
    """For a centred 50% patch the valid mesh counts are exactly multiples of 4."""
    valid = [nx for nx in range(2, 21) if _mesh_ok(nx)]
    assert valid == [4, 8, 12, 16, 20]


# ---------------------------------------------------------------------------
# 2. coarse FE path: permanent-set semantics + honest first-yield model offset
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_coarse_path_permanent_set_and_model_offset():
    """4x4 path with in-plane restraint + geometric membrane action.

    * the unload leg converges and the residual is a real, smaller permanent set;
    * the geometric + restrained first yield sits *above* the linear Navier
      pressure (membrane tension unloads the bending field) -- reported as a
      model offset, not judged against the linear 5 % gate;
    * ``limit_load_from_path`` is callable on the path and, when it withholds a
      number (stiffening path), says so with a reason instead of a fake value.
    """
    import numpy as np
    py = analytic_first_yield_pressure(A, B, T, E, NU, SY, PATCH)["pressure"]
    load_factors = [f * py for f in np.linspace(0.5, 2.5, 25)]
    path = run_patch_plastic_path(
        A, B, T, young=E, poisson=NU, yield_stress=SY, hardening=HARDENING,
        patch=PATCH, load_factors=load_factors,
        nx=4, ny=4, layers=3,
        inplane_restrained=True, geometric=True,
        unload_steps=3, unload_to=0.0,
    )

    # permanent set: a converged unload leg gives a real residual
    assert path.permanent_set_valid, f"unload leg failed: {path.unload_failure}"
    peak = path.loading[-1].centre_deflection
    resid = path.permanent_deflection
    assert resid is not None and 0.0 < resid < peak

    # honest model offset: geometric + restrained first yield > linear Navier
    fy = path.first_yield_factor
    assert fy is not None
    assert fy > py, "membrane action must raise the first yield above linear Navier"

    # limit-load extraction is well-defined on the path (fail-closed, not fake)
    out = limit_load_from_path(path)
    assert "limit_load" in out and "admissibility" in out
    if out["limit_load"] is None:
        # stiffening path: a reason must be recorded, never a silent None
        assert out.get("reason")
    else:
        # when a number is quoted it must sit inside the ramp and below the
        # yield-line upper bound (an upper bound is an upper bound)
        ub = yield_line_patch_upper_bound(A, B, T, SY, PATCH)["pressure"]
        assert 0.0 < out["limit_load"] <= path.loading[-1].load_factor
        assert out["limit_load"] <= ub * 1.05
