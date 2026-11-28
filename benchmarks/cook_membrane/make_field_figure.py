#!/usr/bin/env python3
"""Field-quantity contour for the Cook membrane convergence report.

Plots the recovered nodal von Mises stress field on the finest production-Q4 mesh
(n=64) and the displacement magnitude, so the report carries a 场量云图 in addition to
the comparison curves.  The mesh/solution are produced by the same production path the
convergence study uses (tensorfem.continuum_benchmarks.cook_membrane + solve_continuum +
cook_probe_protocol recovery), so the cloud is the actual computed field, not a proxy.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)



def _quad_tris(cells):
    """Split each 4-node quad into two triangles -> (N,3) int array."""
    c = np.asarray(cells)
    return np.column_stack((c[:, 0], c[:, 1], c[:, 2],
                            c[:, 0], c[:, 2], c[:, 3])).reshape(-1, 3)

def _vm_contour(n: int, out: str) -> None:
    import torch
    from tensorfem.continuum import solve_continuum
    from tensorfem.continuum_benchmarks import cook_membrane
    from tensorfem.cook_probe_protocol import nodal_recovered_stress
    import cook_membrane_xval as xval

    model, dof = cook_membrane(n)
    result = solve_continuum(model)
    u = result.displacement.detach().cpu().numpy()
    nodes = model.nodes.detach().cpu().numpy()
    cells = model.elements.detach().cpu().numpy()
    nodal = nodal_recovered_stress(nodes, cells, u)
    vm = xval.von_mises(nodal[:, 0], nodal[:, 1], nodal[:, 2])

    fig, ax = plt.subplots(figsize=(7.5, 6))
    tri = matplotlib.tri.Triangulation(nodes[:, 0], nodes[:, 1], _quad_tris(cells))
    cf = ax.tricontourf(tri, vm, levels=24, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="von Mises stress (recovered nodal)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Cook membrane: recovered von Mises field, production Q4 n={n}")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _uy_contour(n: int, out: str) -> None:
    import torch
    from tensorfem.continuum import solve_continuum
    from tensorfem.continuum_benchmarks import cook_membrane

    model, dof = cook_membrane(n)
    result = solve_continuum(model)
    u = result.displacement.detach().cpu().numpy().reshape(-1, 2)
    nodes = model.nodes.detach().cpu().numpy()
    cells = model.elements.detach().cpu().numpy()
    uy = u[:, 1]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    tri = matplotlib.tri.Triangulation(nodes[:, 0], nodes[:, 1], _quad_tris(cells))
    cf = ax.tricontourf(tri, uy, levels=24, cmap="coolwarm")
    fig.colorbar(cf, ax=ax, label="vertical displacement u_y")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Cook membrane: vertical displacement field, production Q4 n={n}")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(_REPO, "artifacts",
                                                  "cook_membrane_convergence"))
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    _vm_contour(args.n, os.path.join(args.out, "fig5_vm_field.png"))
    _uy_contour(args.n, os.path.join(args.out, "fig6_uy_field.png"))
    print("wrote field contours to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
