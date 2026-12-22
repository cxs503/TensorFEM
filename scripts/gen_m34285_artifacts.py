"""Generate the m34285 validation artifacts: results JSON + figures.

Runs the ice-sheet thermal-stress cracking validation surface (C1-C6),
writes ``results.json`` (zero hand-copying: every number comes from the
``run_validation`` dict) and three matplotlib figures:

* ``fig_temperature.png``  -- the harmonic ``T`` field (del^2 T = 0) on the
  ``8 x 8`` sheet with the crack-scaled ``dT``;
* ``fig_sigma1.png``       -- the max-principal-stress ``sigma_1`` field and
  the crack element (``sigma_1 >= sigma_t``);
* ``fig_convergence.png``  -- the C6 mesh-convergence curve (peak ``sigma_1``
  vs ``n``) and the C4 ``dT``-linearity line.
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensorfem.ice_sheet_thermal_cracking import (
    IceSheetConfig,
    biaxial_restraint_dofs,
    harmonic_temperature_bc,
    linear_temperature_bc,
    run_validation,
    solve_ice_sheet_temperature,
    solve_ice_sheet_thermal_stress,
    uniform_temperature_bc,
)
from tensorfem.thermal_analytic import structured_quad_mesh

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "m34285")
os.makedirs(OUT, exist_ok=True)

CFG = IceSheetConfig()
L = 10.0


def _mesh(n: int):
    return structured_quad_mesh(n, n, lx=L, ly=L)


def main() -> None:
    # ---- full validation surface ------------------------------------------
    r = run_validation(n=8)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(r, fh, indent=2, default=str)

    # ---- figure 1: harmonic temperature field ------------------------------
    mesh = _mesh(8)
    dT_crack = -10.0 * (CFG.sigma_t / r["C1"]["fem_sigma_1_Pa"])
    T = solve_ice_sheet_temperature(mesh, harmonic_temperature_bc(mesh, dT_crack, CFG), CFG)
    fig, ax = plt.subplots(figsize=(6, 5))
    Tf = T.reshape(9, 9).numpy()
    im = ax.imshow(Tf, origin="lower", extent=(0, L, 0, L), cmap="coolwarm")
    ax.set_title("Harmonic ice-sheet temperature $T$ (del$^2$T = 0), dT = %.2f K" % dT_crack)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.colorbar(im, label="T [K]")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_temperature.png"), dpi=150)
    plt.close(fig)

    # ---- figure 2: sigma_1 field + crack element ----------------------------
    res = solve_ice_sheet_thermal_stress(mesh, T, CFG, biaxial_restraint_dofs(mesh))
    s1 = res["sigma_1"].reshape(8, 8).numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(s1, origin="lower", extent=(0, L, 0, L), cmap="viridis")
    crack_e = res["sigma_1_argmax"]
    ax.plot((crack_e % 8 + 0.5) * L / 8, (crack_e // 8 + 0.5) * L / 8, "r*", ms=14,
            label="crack / max $\\sigma_1$")
    ax.set_title("Max principal stress $\\sigma_1$ [Pa] (crack at $\\sigma_1 \>= \\sigma_t$)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.colorbar(im, label="$\\sigma_1$ [Pa]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sigma1.png"), dpi=150)
    plt.close(fig)

    # ---- figure 3: C6 convergence + C4 linearity ------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    # C6: peak sigma_1 vs mesh
    ns = [4, 8, 16]
    sig = []
    for n in ns:
        m = _mesh(n)
        Tm = solve_ice_sheet_temperature(m, linear_temperature_bc(m, -10.0, CFG), CFG)
        rm = solve_ice_sheet_thermal_stress(m, Tm, CFG, biaxial_restraint_dofs(m))
        sig.append(float(rm["sigma_1"].max()))
    ax1.plot(ns, [s / 1e6 for s in sig], "o-", label="peak $\\sigma_1$")
    ax1.set_xlabel("mesh n x n")
    ax1.set_ylabel("$\\sigma_1$ [MPa]")
    ax1.set_title("C6 mesh convergence (monotone, fine/medium <= 5 %)")
    ax1.grid(True)
    # C4: sigma vs |dT|
    ds = [5, 10, 15, 20, 25, 30]
    sig4 = []
    for d in ds:
        m = _mesh(8)
        Td = solve_ice_sheet_temperature(m, uniform_temperature_bc(m, -d, CFG), CFG)
        rd = solve_ice_sheet_thermal_stress(m, Td, CFG, biaxial_restraint_dofs(m))
        sig4.append(float(rd["sigma_1"].max()))
    ax2.plot(ds, [s / 1e6 for s in sig4], "s-", label="peak $\\sigma_1$")
    ax2.plot([5, 30], [sig4[0] / 1e6, 6 * sig4[0] / 1e6], "k--", label="6x closed form")
    ax2.set_xlabel("|dT| [K]")
    ax2.set_ylabel("$\\sigma_1$ [MPa]")
    ax2.set_title("C4 dT linearity ($\\sigma_1 \\propto$ |dT|, 6x over 5-30 K)")
    ax2.grid(True)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_convergence.png"), dpi=150)
    plt.close(fig)

    print("artifacts written to", OUT)
    print("all_pass:", r["all_pass"])
    for k in ("C1", "C2", "C3", "C4", "C5", "C6"):
        print(k, r[k])


if __name__ == "__main__":
    main()
