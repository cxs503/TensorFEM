"""INDEPENDENT audit check (R3 review, mission 30117): clamped-square-plate
uniaxial buckling coefficient via a *beam-mode* Rayleigh-Ritz basis.

This is deliberately a different approximation space from both
- the repo BFS C1 Hermite FEM (``bfs_uniaxial_coefficient``), and
- the R3 polynomial Ritz (``independent_ritz.py``, basis x^{i+2}(1-x)^2 ...).

It uses the exact clamped-clamped beam eigenfunctions
    phi_n(t) = cosh(beta_n t) - cos(beta_n t)
             - alpha_n [sinh(beta_n t) - sin(beta_n t)]
with cosh(beta) cos(beta) = 1, so phi(0)=phi(1)=0 and phi'(0)=phi'(1)=0
by construction (fully clamped on all four edges).  The FULL Kirchhoff
bending energy (incl. the 2*nu*wxx*wyy and 2(1-nu)*wxy^2 terms) is used,
which is the correct energy for a clamped plate.

Answer sought: does the CCCC square (a/b=1) uniaxial coefficient converge
to ~10.07 (as the R3 polynomial Ritz and the repo BFS FEM claim), or to
5.907 (the value transcribed in the proposal generator)?
"""
from __future__ import annotations

import math

import numpy as np


def _beam_betas(n: int) -> list[float]:
    """First n roots of cosh(beta) cos(beta) = 1 (clamped-clamped beam)."""
    betas: list[float] = []
    # good starting guesses: (2k+1) pi/2
    for k in range(1, n + 1):
        x0 = (2 * k + 1) * math.pi / 2.0
        # Newton on f(beta) = cosh(beta) cos(beta) - 1
        x = x0
        for _ in range(60):
            f = math.cosh(x) * math.cos(x) - 1.0
            fp = math.sinh(x) * math.cos(x) - math.cosh(x) * math.sin(x)
            x -= f / fp
        betas.append(x)
    return betas


def _beam_mode(beta: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (phi, phi', phi'') of the clamped-clamped beam mode on [0,1]."""
    alpha = (math.cosh(beta) - math.cos(beta)) / (math.sinh(beta) - math.sin(beta))
    phi = (np.cosh(beta * t) - np.cos(beta * t)
           - alpha * (np.sinh(beta * t) - np.sin(beta * t)))
    d1 = (beta * np.sinh(beta * t) + beta * np.sin(beta * t)
          - alpha * (beta * np.cosh(beta * t) - beta * np.cos(beta * t)))
    d2 = (beta**2 * np.cosh(beta * t) + beta**2 * np.cos(beta * t)
          - alpha * (beta**2 * np.sinh(beta * t) + beta**2 * np.sin(beta * t)))
    return phi, d1, d2


def _gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def clamped_beam_k(n_modes: int, nu: float = 0.3, quad: int = 48) -> float:
    """CCCC unit square, uniaxial x-compression, beam-mode Ritz.

    Basis: w(x,y) = sum_{m,n} c_mn phi_m(x) phi_n(y), m,n = 1..n_modes.
    Eigenproblem: K c = mu G c,  k = mu / pi^2  (b=1, D=1).
    """
    nodes, weights = _gauss(quad)
    betas = _beam_betas(n_modes)
    # 1D beam-mode values/derivatives on the quadrature nodes
    phi = np.zeros((n_modes, nodes.size))
    d1 = np.zeros((n_modes, nodes.size))
    d2 = np.zeros((n_modes, nodes.size))
    for i, beta in enumerate(betas):
        phi[i], d1[i], d2[i] = _beam_mode(beta, nodes)

    w2d = (weights[:, None] * weights[None, :]).ravel()

    def grid(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
        # a1: (n_modes, quad) over X, a2: (n_modes, quad) over Y
        # -> (quad^2, n_modes^2) with entry (q, i*n_modes+j) = a1[i,ix]*a2[j,iy]
        prod = np.einsum("ix,jy->xyij", a1, a2)
        return prod.reshape(quad * quad, n_modes * n_modes)

    Fxx = grid(d2, phi)   # w_,xx
    Fyy = grid(phi, d2)   # w_,yy
    Fx = grid(d1, phi)    # w_,x
    Fy = grid(phi, d1)    # w_,y
    Fxy = grid(d1, d1)    # w_,xy

    def integ(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return (A * w2d[:, None]).T @ B

    # full Kirchhoff energy: wxx^2 + 2*nu*wxx*wyy + wyy^2 + 2(1-nu)*wxy^2
    K = (integ(Fxx, Fxx) + integ(Fyy, Fyy)
         + nu * (integ(Fxx, Fyy) + integ(Fxx, Fyy).T)
         + 2.0 * (1.0 - nu) * integ(Fxy, Fxy))
    G = integ(Fx, Fx)
    K = 0.5 * (K + K.T)
    G = 0.5 * (G + G.T)

    # generalised eigenvalue K c = mu G c
    ev, evec = np.linalg.eigh(G)
    keep = ev > 1e-12 * ev.max()
    T = evec[:, keep] / np.sqrt(ev[keep])
    red = T.T @ K @ T
    red = 0.5 * (red + red.T)
    mu, _ = np.linalg.eigh(red)
    order = np.argsort(mu)
    idx = int(order[mu[order] > 0.0][0])
    return float(mu[idx]) / math.pi**2


if __name__ == "__main__":
    print("Independent beam-mode Rayleigh-Ritz, CCCC unit square, uniaxial x-compression")
    print("full Kirchhoff bending energy; basis = clamped-clamped beam eigenfunctions")
    print(f"{'n_modes':>8} {'k':>12}")
    for nm in (2, 3, 4, 5, 6):
        k = clamped_beam_k(nm, nu=0.3, quad=48)
        print(f"{nm:>8} {k:>12.6f}")
    k6 = clamped_beam_k(6, nu=0.3, quad=48)
    print(f"\nconverged k (6x6 beam modes) = {k6:.6f}")
    print(f"R3 polynomial Ritz k         = 10.074183")
    print(f"repo BFS C1 Hermite FEM k    = 10.279538 (n=24)")
    print(f"proposed (defective) k       = 5.907")
    print(f"rel err vs 10.0742           = {abs(k6 - 10.0742) / 10.0742:.4%}")
    print(f"rel err vs 5.907             = {abs(k6 - 5.907) / 5.907:.4%}")
