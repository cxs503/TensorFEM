"""Independent verification of the FEM-ROTATING-DISK reference values.

The three reference values in case.json are the Timoshenko & Goodier
(*Theory of Elasticity*, 3rd ed., Sec. 32) closed form for a thin rotating
annular disk (free rims, plane stress).  This script re-derives them from the
governing equations *without importing any repo code*:

  unknowns y = [sigma_r, sigma_theta](r)

    radial equilibrium   d(sigma_r)/dr + (sigma_r - sigma_theta)/r
                         + rho*omega^2*r = 0
    compatibility        d(r*eps_theta)/dr = eps_r,
                         eps_r  = (sigma_r - nu*sigma_theta)/E
                         eps_th = (sigma_theta - nu*sigma_r)/E
                         (plane stress, u_theta = 0  =>  eps_th = u_r/r)
    free rims            sigma_r(a) = 0,  sigma_r(b) = 0

  Shooting: start at the bore with sigma_r(a) = 0 and an unknown
  sigma_theta(a) = X; integrate to r = b and find X such that sigma_r(b) = 0.
  The radial displacement follows algebraically:

    u_r(r) = r * (sigma_theta - nu*sigma_r) / E

The shooting solution is then compared against (i) the case.json reference
values and (ii) the repo closed form (imported only for the cross-check).
Exit code 0 iff all three reference values are reproduced to < 1e-6 relative.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent


def main() -> int:
    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    nu = p["nu"]
    E = p["E_Pa"]
    rho = p["rho_kg_m3"]
    omega = p["omega_rad_s"]
    a = p["inner_radius_m"]
    b = p["outer_radius_m"]
    refs = {r["quantity"]: r["value"] for r in case["ref"]}

    def f(r: float, y):
        sr, st = y
        dsr = -(sr - st) / r - rho * omega**2 * r
        dst = (1.0 + nu) * (sr - st) / r + nu * dsr
        return (dsr, dst)

    def shoot(X: float) -> float:
        sol = solve_ivp(f, (a, b), (0.0, X), rtol=1e-12, atol=1e-3,
                        dense_output=True)
        return float(sol.y[0, -1])

    X = brentq(shoot, 1e6, 2e9, xtol=1e-3, rtol=1e-14)
    sol = solve_ivp(f, (a, b), (0.0, X), rtol=1e-12, atol=1e-3,
                    dense_output=True)

    def fields(rr: float):
        sr, st = (float(v) for v in sol.sol(rr))
        return sr, st, rr * (st - nu * sr) / E

    _, st_bore, _ = fields(a)
    _, st_mid, u_mid = fields(0.75)
    got = {
        "sigma_theta_peak_bore": st_bore,
        "sigma_theta_mid": st_mid,
        "u_r_mid": u_mid,
    }

    print(f"shooting: sigma_theta(a) = {X:.9e} Pa, "
          f"sigma_r(b) residual = {sol.y[0, -1]:.3e} Pa")
    ok = True
    for k in refs:
        rel = abs(got[k] - refs[k]) / abs(refs[k])
        ok &= rel < 1e-6
        print(f"{k:24s} ref={refs[k]:.9e}  shooting={got[k]:.9e}  "
              f"rel={rel:.3e}")

    # cross-check: repo closed form vs shooting (imported here only)
    sys.path.insert(0, str(HERE.parent.parent / "src"))
    from tensorfem.rotating_disk import RotatingDisk  # noqa: E402
    import torch  # noqa: E402
    disk = RotatingDisk(outer=b, inner=a, young_modulus=E, poisson_ratio=nu,
                        density=rho, omega=omega, thickness=p["thickness_m"])
    for k, rr in (("sigma_theta_peak_bore", a), ("sigma_theta_mid", 0.75)):
        v = float(disk.sigma_theta(torch.tensor(rr, dtype=torch.float64)))
        rel = abs(v - got[k]) / abs(got[k])
        print(f"repo closed form {k:20s} {v:.9e}  vs shooting rel={rel:.3e}")
    v = float(disk.u_r(torch.tensor(0.75, dtype=torch.float64)))
    rel = abs(v - got["u_r_mid"]) / abs(got["u_r_mid"])
    print(f"repo closed form u_r_mid           {v:.9e}  "
          f"vs shooting rel={rel:.3e}")

    print("REFS VERIFIED:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
