"""Regression guard for the clamped-square uniaxial buckling benchmark.

The benchmark ``FEM-PLATE-BUCKLE-CLAMPED`` (mission 29914 / 30043) compares the
TensorFEM clamped-plate uniaxial coefficient against a *transcribed* Leissa
value ``k = 5.907``.  That transcription is **not** the CCCC square-plate
coefficient: the repo's own anchor register
(``benchmarks/anchors/plate_buckling_closure.json``, criterion C3) brackets the
clamped square (a/b = 1) coefficient at

    k_clamped_bracket = [10.072258227606568, 10.074020843612919]

i.e. the two independent discretisations (BFS C1 Hermite FEM and the
clamped-admissible polynomial Rayleigh--Ritz) agree on ``k ~ 10.07``, which is
``2.52 x`` the simply-supported value ``k = 4.0``.  The ``5.907`` figure was
hard-coded in the proposal generator ``_gen_m29897.py`` (``k_clamped = 5.907
# Leissa (1972), clamped square, uniaxial``) with no closed-form derivation,
and no independent computation in this repo reproduces it for the CCCC
uniaxial case.

These tests pin the *correct* behaviour so a future solver regression (one that
would move the clamped coefficient back toward the spurious ``5.907`` or break
the BFS/Ritz bracket) is caught at the unit level, independently of the
benchmark's (incorrect) reference value.
"""

from __future__ import annotations

import pytest

from tensorfem.plate_buckling_closure import (
    bfs_uniaxial_coefficient,
    ritz_uniaxial_coefficient,
)

#: Repo anchor register, criterion C3, aspect ratio 1.0 (clamped square).
#: The two independent discretisations bracket the true CCCC coefficient.
K_CLAMPED_BRACKET = (10.072258227606568, 10.074020843612919)
K_SIMPLE_EXACT = 4.0
#: The benchmark's transcribed (incorrect) reference -- kept here only to
#: document that it is *not* reproduced by either discretisation.
K_LEISSA_TRANSCRIBED = 5.907


def test_clamped_square_coefficient_matches_the_repo_anchor_bracket() -> None:
    """The BFS C1 Hermite and the Ritz must both land near the anchor bracket.

    The anchor register brackets the CCCC square coefficient at
    ``[10.0723, 10.0740]``; a solver that returned the transcribed ``5.907``
    (or anything below ``~10``) would be a regression of the clamped-BC path.
    The BFS at ``n=12`` is still converging from below (``~10.062``), so the
    guard uses a 1% band around the bracket rather than requiring the raw
    value to sit inside it.
    """
    fe = bfs_uniaxial_coefficient(aspect_ratio=1.0, n=12, restraint=None)
    ritz = ritz_uniaxial_coefficient(degree=6)
    mid = 0.5 * (K_CLAMPED_BRACKET[0] + K_CLAMPED_BRACKET[1])
    assert abs(fe.coefficient - mid) / mid < 1.0e-2
    assert abs(ritz - mid) / mid < 1.0e-2
    # both routes must be well above the simply-supported value
    assert fe.coefficient > 2.0 * K_SIMPLE_EXACT
    assert ritz > 2.0 * K_SIMPLE_EXACT


def test_transcribed_leissa_value_is_not_reproduced_by_either_discretisation() -> None:
    """The ``5.907`` transcription is not the CCCC coefficient.

    Both independent discretisations (BFS and Ritz) return ``k ~ 10.07`` for
    the clamped square; the transcribed ``5.907`` is ``~41%`` below the
    bracket and is *not* an eigenvalue of either discretisation.  This test
    documents the reference error so it is not silently "fixed" by loosening
    a tolerance or by re-labelling the boundary condition.
    """
    fe = bfs_uniaxial_coefficient(aspect_ratio=1.0, n=12, restraint=None)
    ritz = ritz_uniaxial_coefficient(degree=6)
    assert abs(fe.coefficient - K_LEISSA_TRANSCRIBED) / K_LEISSA_TRANSCRIBED > 0.5
    assert abs(ritz - K_LEISSA_TRANSCRIBED) / K_LEISSA_TRANSCRIBED > 0.5


def test_clamped_bracket_is_tight_and_consistent_with_simple_support() -> None:
    """The two routes agree to <1% and the ratio to the SSSS value is ~2.5.

    This is the operator-level statement the anchor register makes: clamping
    raises the uniaxial coefficient by a factor ``~2.52`` on the square, and
    the two independent discretisations agree to well under 1% at this
    resolution.
    """
    fe = bfs_uniaxial_coefficient(aspect_ratio=1.0, n=12, restraint=None)
    ritz = ritz_uniaxial_coefficient(degree=6)
    assert abs(ritz - fe.coefficient) / ritz < 1.0e-2
    ratio = fe.coefficient / K_SIMPLE_EXACT
    assert 2.4 < ratio < 2.6
