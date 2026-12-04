"""Validate the independent Ritz machinery on the SIMPLY-SUPPORTED square plate,
where the exact answer is k = 4.0 (Navier, m=n=1).  If this Ritz reproduces 4.0,
the machinery (full bending energy + geometric stiffness + eigenvalue) is sound and
the clamped result (9.355) is trustworthy.
"""
from __future__ import annotations

import math

import numpy as np


def _gauss(n: int):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def ssss_k(p: int, nu: float = 0.3, quad: int = 24) -> float:
    """SSSS unit square, uniaxial x-compression. Basis x(1-x)y(1-y)*poly (w=0 on edges)."""
    nodes, weights = _gauss(quad)
    count = p + 1
    phi = np.zeros((count, nodes.size))
    d1 = np.zeros((count, nodes.size))
    d2 = np.zeros((count, nodes.size))
    for i in range(count):
        # phi_i(t) = t(1-t) t^i  (degree i+2)
        c = np.zeros(i + 3)
        c[i + 1] += 1.0
        c[i + 2] -= 1.0
        poly = np.polynomial.Polynomial(c)
        phi[i] = poly(nodes)
        d1[i] = poly.deriv(1)(nodes)
        d2[i] = poly.deriv(2)(nodes)

    w2d = (weights[:, None] * weights[None, :]).ravel()

    def grid(a1, a2):
        prod = np.einsum("ix,jy->xyij", a1, a2)
        return prod.reshape(quad * quad, count * count)

    Fxx = grid(d2, phi)
    Fyy = grid(phi, d2)
    Fx = grid(d1, phi)
    Fy = grid(phi, d1)
    Fxy = grid(d1, d1)

    def integ(A, B):
        return (A * w2d[:, None]).T @ B

    # correct Kirchhoff energy: wxx^2 + 2*nu*wxx*wyy + wyy^2 + 2*(1-nu)*wxy^2
    K = (integ(Fxx, Fxx) + integ(Fyy, Fyy)
         + nu * (integ(Fxx, Fyy) + integ(Fxx, Fyy).T)
         + 2.0 * (1.0 - nu) * integ(Fxy, Fxy))
    G = integ(Fx, Fx)
    K = 0.5 * (K + K.T)
    G = 0.5 * (G + G.T)

    ev, evec = np.linalg.eigh(G)
    keep = ev > 1e-10 * ev.max()
    T = evec[:, keep] / np.sqrt(ev[keep])
    red = T.T @ K @ T
    red = 0.5 * (red + red.T)
    mu, _ = np.linalg.eigh(red)
    order = np.argsort(mu)
    idx = int(order[mu[order] > 0.0][0])
    return float(mu[idx]) / math.pi**2


if __name__ == "__main__":
    print("SSSS unit square, uniaxial x-compression (exact k = 4.0)")
    for p in (2, 3, 4, 5, 6, 8):
        print(f"p={p}: k = {ssss_k(p):.6f}")
