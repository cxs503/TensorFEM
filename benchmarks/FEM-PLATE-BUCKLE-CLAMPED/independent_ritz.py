"""INDEPENDENT verification of the clamped-square-plate uniaxial buckling coefficient.

This module is deliberately written from scratch (no import from tensorfem) so it
shares no code, no element, and no approximation space with the repo's
``bfs_uniaxial_coefficient`` / ``ritz_uniaxial_coefficient``.  It exists to answer
one question: is the literature value k = 5.907 (Leissa, clamped square, uniaxial)
correct, or is the repo's ~10.07 correct?

Method: Rayleigh-Ritz with a clamped-admissible polynomial basis and the FULL
bending strain energy (the 2(1-nu) cross term included), which is the correct
energy for a clamped plate.  The repo's Ritz uses the Laplacian-squared energy
(∇²W)², which equals the full energy only when the boundary terms vanish
(simply supported); for a clamped plate the two differ.

Basis (a = b = 1):  phi_ij(x,y) = x^{i+2}(1-x)^2 * y^{j+2}(1-y)^2,  i,j = 0..p
  -> w = 0 and dw/dn = 0 on all four edges by construction (clamped).

Buckling eigenproblem:  K c = N_cr G c
  K_ij = ∫ [W_i,xx W_j,xx + 2(1-nu) W_i,xy W_j,xy + W_i,yy W_j,yy] dA
  G_ij = ∫ W_i,x W_j,x dA          (unit x-compression geometric stiffness)
  k    = N_cr b^2 / (pi^2 D)  ->  with b = 1, D = 1:  k = N_cr / pi^2
"""
from __future__ import annotations

import math

import numpy as np


def _gauss(n: int):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def clamped_k(p: int, nu: float = 0.3, quad: int = 24) -> tuple[float, np.ndarray]:
    """Return (k, critical mode coefficients) for the clamped unit square plate."""
    nodes, weights = _gauss(quad)
    count = p + 1
    # 1D basis values and derivatives on the quadrature nodes
    phi = np.zeros((count, nodes.size))
    d1 = np.zeros((count, nodes.size))
    d2 = np.zeros((count, nodes.size))
    for i in range(count):
        # phi_i(t) = t^{i+2} (1-t)^2  as a polynomial in t
        # build coefficients: t^{i+2}(1 - 2t + t^2)
        c = np.zeros(i + 5)
        c[i + 2] += 1.0
        c[i + 3] -= 2.0
        c[i + 4] += 1.0
        poly = np.polynomial.Polynomial(c)
        phi[i] = poly(nodes)
        d1[i] = poly.deriv(1)(nodes)
        d2[i] = poly.deriv(2)(nodes)

    # 2D separable basis on the tensor grid
    # basis index (i,j) -> flat i*count + j
    # W_{ij}(X,Y) = phi_i(X) phi_j(Y)
    # derivatives:
    #  W_,x  = d1_i(X) phi_j(Y)
    #  W_,y  = phi_i(X) d1_j(Y)
    #  W_,xx = d2_i(X) phi_j(Y)
    #  W_,yy = phi_i(X) d2_j(Y)
    #  W_,xy = d1_i(X) d1_j(Y)

    # Build the 2D quadrature weight vector
    w2d = (weights[:, None] * weights[None, :]).ravel()  # size quad^2

    def grid(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
        # a1: (count, quad) over X, a2: (count, quad) over Y
        # return (quad^2, count^2) with entry (q, i*count+j) = a1[i, ix] * a2[j, iy]
        prod = np.einsum("ix,jy->xyij", a1, a2)
        return prod.reshape(quad * quad, count * count)

    Fxx = grid(d2, phi)   # W_,xx
    Fyy = grid(phi, d2)   # W_,yy
    Fx = grid(d1, phi)    # W_,x
    Fy = grid(phi, d1)    # W_,y
    Fxy = grid(d1, d1)    # W_,xy

    def integ(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return (A * w2d[:, None]).T @ B

    # correct Kirchhoff energy: wxx^2 + 2*nu*wxx*wyy + wyy^2 + 2*(1-nu)*wxy^2
    K = (integ(Fxx, Fxx) + integ(Fyy, Fyy)
         + nu * (integ(Fxx, Fyy) + integ(Fxx, Fyy).T)
         + 2.0 * (1.0 - nu) * integ(Fxy, Fxy))
    G = integ(Fx, Fx)
    K = 0.5 * (K + K.T)
    G = 0.5 * (G + G.T)

    # generalised eigenvalue K c = mu G c, project out null space of G
    ev, evec = np.linalg.eigh(G)
    keep = ev > 1e-10 * ev.max()
    T = evec[:, keep] / np.sqrt(ev[keep])
    red = T.T @ K @ T
    red = 0.5 * (red + red.T)
    mu, vec = np.linalg.eigh(red)
    order = np.argsort(mu)
    idx = int(order[mu[order] > 0.0][0])
    mu_cr = float(mu[idx])
    c_full = T @ vec[:, idx]
    k = mu_cr / math.pi**2  # b=1, D=1
    return k, c_full


def mode_field(c: np.ndarray, p: int, nx: int = 121) -> np.ndarray:
    """Reconstruct w on an nx x nx grid from Ritz coefficients."""
    count = p + 1
    c2 = c.reshape(count, count)
    xs = np.linspace(0.0, 1.0, nx)
    W = np.zeros((nx, nx))
    for i in range(count):
        for j in range(count):
            if abs(c2[i, j]) < 1e-14:
                continue
            # phi_i(x) phi_j(y)
            pi_ = xs ** (i + 2) * (1.0 - xs) ** 2
            pj_ = xs ** (j + 2) * (1.0 - xs) ** 2
            W += c2[i, j] * np.outer(pi_, pj_)
    return W


if __name__ == "__main__":
    print("Independent Rayleigh-Ritz, clamped unit square, uniaxial x-compression")
    print("full bending energy (2(1-nu) cross term included)")
    print(f"{'p':>3} {'k':>12}")
    for p in (3, 4, 5, 6, 7, 8):
        k, _ = clamped_k(p, nu=0.3, quad=24)
        print(f"{p:>3} {k:>12.6f}")
    k, c = clamped_k(8, nu=0.3, quad=24)
    print(f"\nconverged k (p=8) = {k:.6f}")
    print(f"Leissa literature k = 5.907")
    print(f"repo BFS/Ritz k     ~ 10.07")
    print(f"rel err vs 5.907    = {abs(k - 5.907) / 5.907:.4%}")
