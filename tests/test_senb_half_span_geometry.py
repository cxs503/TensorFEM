"""Regression test: SENB half-model must span the symmetry plane -> support.

Bug fixed (m28983): ``build_influence_model`` built the half body over
``x in [0.5W, S]`` so that the *support* sat at the far corner ``x = S``.  By
symmetry the full specimen then had a support-to-support distance of
``2S - W`` (7W for S=4W) instead of the specified span ``S`` (4W).  The LEFM
peak load scales as ``1/span``, so the simulated peak load came out
``S/(2S-W) = 4/7`` of the reference (a 43% low bias on top of the other
defects).

The correct half model runs from the symmetry plane to the *support*, a
half-span of ``S/2``; the mirrored full specimen then has span exactly ``S``.

This test asserts the geometric invariants that were violated:
  * the half body's x-extent equals ``S/2`` (half-span), and
  * the support (fixed y-DOF at the far corner) sits a half-span from the
    symmetry plane, so the full span is ``S``.

It fails on the pre-fix code (half-span ``S - 0.5W = 3.5W``) and passes on the
fixed code (half-span ``S/2 = 2W``).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from tensorfem.fictitious_crack import (  # noqa: E402
    ExponentialSoftening,
    SENBGeometry,
    build_influence_model,
)


@pytest.fixture(scope="module")
def model():
    W = 0.33333
    S = 4.0 * W
    B = 0.33333
    geom = SENBGeometry(
        depth=W, span=S, thickness=B, notch=0.2 * W,
        cut_fraction=0.9, young=30.0e9, poisson=0.2,
    )
    law = ExponentialSoftening(
        tensile_strength=3.0e6, fracture_energy=100.0,
        initial_stiffness=1.0e3 * 30.0e9 / W,
    )
    return build_influence_model(geom, law, nodes_y=24), geom


def test_half_span_is_half_of_specimen_span(model):
    m, geom = model
    x = m.nodes[:, 0]
    half_span = float(x.max() - x.min())
    # The half body must run symmetry-plane -> support = S/2, NOT S - 0.5W.
    assert half_span == pytest.approx(0.5 * geom.span, rel=1e-9), (
        f"half-span {half_span} != S/2 = {0.5*geom.span}; "
        f"full span would be {2*half_span} != S = {geom.span}"
    )


def test_full_specimen_span_equals_S(model):
    m, geom = model
    x = m.nodes[:, 0]
    full_span = 2.0 * float(x.max() - x.min())
    assert full_span == pytest.approx(geom.span, rel=1e-9), (
        f"mirrored full span {full_span} != specified span S = {geom.span}"
    )


def test_support_at_far_corner_is_half_span_from_symmetry(model):
    m, geom = model
    # The fixed support is the far-bottom corner node nid(nx, 0).
    x = m.nodes[:, 0]
    symmetry_x = float(x.min())
    support_x = float(x.max())
    assert (support_x - symmetry_x) == pytest.approx(0.5 * geom.span, rel=1e-9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
