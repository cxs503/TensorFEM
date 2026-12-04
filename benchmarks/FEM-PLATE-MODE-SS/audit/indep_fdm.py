"""Independent FDM cross-check (sparse, memory-safe)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

NU = 0.3
A = B = 1.0
H = 0.01
E = 210e9
RHO = 7800.0
D = E * H**3 / (12.0 * (1.0 - NU**2))
rho_h = RHO * H

def lap1d_sp(n, h):
    main = -2.0 / h**2
    off = 1.0 / h**2
    d = np.full(n, main)
    o = np.full(n - 1, off)
    return sp.diags([o, d, o], [-1, 0, 1], format="csr")

for N in (80, 160):
    h = A / (N + 1)
    Lx = lap1d_sp(N, h)
    I = sp.eye(N, format="csr")
    L = (sp.kron(Lx, I) + sp.kron(I, Lx)).tocsr()
    K = (D * (L @ L)).tocsr()
    M = (rho_h * sp.eye(N * N, format="csr"))
    vals, vecs = spla.eigsh(K, k=3, M=M, sigma=0.0, which="LM")
    omega = float(np.sqrt(max(float(np.min(vals)), 0.0)))
    f = omega / (2.0 * np.pi)
    ref_omega = 309.94224033071915
    print(f"FDM N={N}: omega_11 = {omega:.6f} rad/s  f_11 = {f:.6f} Hz  "
          f"rel_err_vs_Navier = {abs(omega-ref_omega)/ref_omega:.3e}")
