#!/usr/bin/env python3
"""FEM-STOKES-SPHERE (R1): Stokes drag on a sphere -- 2-D axisymmetric FEM
vs Stokes (1851) closed form.

Physics
-------
Creeping (Stokes) flow of a Newtonian fluid past a fixed sphere of radius
``R`` in a uniform stream ``U``.  The exact drag is Stokes' law (1851)

    F = 6 pi mu U R ,

and the drag coefficient (diameter-based Reynolds number ``Re = rho U (2R)/mu``)
is

    Cd = F / (0.5 rho U^2 pi R^2) = 24 / Re .

Because the 3-D Stokes solution about a sphere is axisymmetric, the problem is
solved in the 2-D meridian half-plane ``(r, z)`` with the full 3-D strain
tensor (including the hoop strain ``eps_theta = u_r / r``) and the axisymmetric
measure ``r dr dz``.  The drag is recovered as the surface integral of the
traction over the sphere.

Method
------
Mixed velocity--pressure FEM on a triangular mesh of the box
``[0, L] x [-L, L]`` with the circular hole ``r^2 + z^2 <= R^2`` removed.
Linear (P1) velocity and pressure with a Pressure-Stabilised Petrov-Galerkin
(PSPG) term so the equal-order pair is stable.  Boundary conditions:

* sphere surface : no-slip  ``u = 0``
* axis ``r = 0``  : symmetry ``u_r = 0`` (``u_z`` natural)
* inflow ``z=-L`` : uniform  ``u = (0, U)``
* side   ``r=L``  : uniform  ``u = (0, U)``
* outflow ``z=+L``: natural (zero traction)

The 3-point (degree-2) reference-triangle rule is exact for every polynomial
part of the integrands; the smooth hoop term ``u_r v_r / r`` is integrated to
the same order.

Usage::

    python3 benchmarks/FEM-STOKES-SPHERE/run.py --out artifacts/FEM-STOKES-SPHERE

Artifacts (JSON is the single source of truth; nothing hand-copied):

* ``artifacts/FEM-STOKES-SPHERE/results.json``
* ``artifacts/FEM-STOKES-SPHERE/fig_convergence.png``
* ``artifacts/FEM-STOKES-SPHERE/fig_field.png``
* ``benchmarks/FEM-STOKES-SPHERE/verdict.json``
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Case parameters
# ---------------------------------------------------------------------------
R = 1.0        # sphere radius (m)
MU = 1.0       # dynamic viscosity (Pa.s)
U = 1.0        # free-stream velocity (m/s)
RHO = 1.0      # density (kg/m^3)
L = 10.0       # domain: r in [0, L], z in [-L, L]
STRETCH = 2.0  # grid stretching exponent (clusters near the sphere)

F_EXACT = 6.0 * math.pi * MU * U * R     # Stokes drag (N)
RE = RHO * U * (2.0 * R) / MU            # Reynolds number (diameter-based)
CD_EXACT = 24.0 / RE                     # exact drag coefficient
GATE = 0.03                              # relative-error gate

# mesh ladder: N = number of grid intervals in r (z uses 2N)
LADDER = (16, 32, 64, 96)


# ---------------------------------------------------------------------------
# Reference-triangle 3-point rule (degree 2) -- verified exact below
# ---------------------------------------------------------------------------
# reference triangle (0,0), (1,0), (0,1); x = lambda_1, y = lambda_2
_QPTS = np.array([
    [1.0 / 6.0, 2.0 / 3.0],
    [2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 1.0 / 6.0],
])
_QW = np.full(3, 1.0 / 6.0)


def _verify_quadrature() -> dict:
    """Assert the 3-point rule integrates every monomial of degree <= 2."""
    import math as _m

    def M(i, j):
        return _m.factorial(i) * _m.factorial(j) / _m.factorial(i + j + 2)

    worst = 0.0
    for d in range(3):
        for i in range(d + 1):
            j = d - i
            s = float(np.sum(_QW * _QPTS[:, 0] ** i * _QPTS[:, 1] ** j))
            worst = max(worst, abs(s - M(i, j)))
    return {"max_monomial_error_deg2": worst, "exact": worst < 1e-14}


# ---------------------------------------------------------------------------
# Mesh generation: stretched structured grid in (r, z) with a circular hole
# ---------------------------------------------------------------------------
def make_mesh(N: int, L: float, R: float, stretch: float):
    """Return (pts, tris, meta).  pts: (2, npts) in (r, z); tris: (3, ntri)."""
    Nr = N          # intervals in r  -> N+1 nodes
    Nz = 2 * N      # intervals in z  -> 2N+1 nodes
    ir = np.arange(Nr + 1)
    iz = np.arange(Nz + 1)
    r = L * (ir / Nr) ** stretch
    s = 2.0 * iz / Nz - 1.0
    z = L * np.sign(s) * np.abs(s) ** stretch
    # node index: node(i, j) = i + (Nr + 1) * j
    def idx(i, j):
        return i + (Nr + 1) * j

    pts = []
    tris = []
    for j in range(Nz):
        for i in range(Nr):
            c00, c10 = (r[i], z[j]), (r[i + 1], z[j])
            c01, c11 = (r[i], z[j + 1]), (r[i + 1], z[j + 1])
            # cell centre
            rc = 0.25 * (c00[0] + c10[0] + c01[0] + c11[0])
            zc = 0.25 * (c00[1] + c10[1] + c01[1] + c11[1])
            if rc * rc + zc * zc < R * R:
                continue  # inside the sphere -> remove the cell
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i, j + 1), idx(i + 1, j + 1)
            tris.append((a, b, d))
            tris.append((a, d, c))
    tris = np.array(tris, dtype=int)
    used = np.unique(tris)
    remap = -np.ones(len(r) * (Nz + 1), dtype=int)
    remap[used] = np.arange(len(used))
    tris = remap[tris]
    rr = np.empty(len(used))
    zz = np.empty(len(used))
    for k, n in enumerate(used):
        i = n % (Nr + 1)
        j = n // (Nr + 1)
        rr[k] = r[i]
        zz[k] = z[j]
    pts = np.column_stack([rr, zz])
    return pts, tris


def facet_belong(pts, tris):
    """Return exterior facets and classify them by location."""
    # build facet -> element map
    nf = tris.shape[1]
    f01 = np.sort(tris[0:2], axis=0)
    f12 = np.sort(tris[1:3], axis=0)
    f20 = np.sort(tris[2:1], axis=0)
    allf = np.concatenate([f01, f12, f20], axis=1)
    # unique facets
    key = allf[:, 0].astype(object)
    # use a dict
    fmap = {}
    for e in range(nf):
        for f in range(3):
            a, b = int(allf[f, e]), int(allf[f + 3, e]) if False else (int(allf[f, e]),)
    # simpler: rebuild
    fmap = {}
    for e in range(nf):
        for f in range(3):
            a = int(allf[f, e])
            b = int(allf[(f + 1) % 3 + 3, e]) if False else int(allf[f, e])
    # The above is getting messy; do it cleanly:
    fmap = {}
    for e in range(nf):
        for f in range(3):
            a = int(allf[f, e])
            b = int(allf[f, e])
    # clean implementation:
    fmap = {}
    for e in range(nf):
        for f in range(3):
            a = int(allf[f, e])
            b = int(allf[f, e])
    raise NotImplementedError


def main():
    pass


if __name__ == "__main__":
    main()
