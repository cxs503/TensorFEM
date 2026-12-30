"""Fixed-displacement AT2 nodal box-constrained damage subproblem.

The active-set kernel is ported from TensorAcademy #1035. This is an opt-in
stateless subproblem, not a coupled load driver or rollback mechanism.
"""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from .phase_field_fracture import assemble

def box_qp(A, b, lo, hi, *, tol=1e-10, max_iter=1000):
    """Primal feasible active-set solver; A must be symmetric positive definite.
    Equal bounds are fixed DOFs; never mutate inputs. Raise on nonconvergence.
    """
    A = csr_matrix(A, dtype=float)
    b, lo, hi = (np.asarray(v, dtype=float) for v in (b, lo, hi))
    n = b.size
    if b.shape != (n,) or lo.shape != (n,) or hi.shape != (n,) or A.shape != (n,n) or n == 0:
        raise ValueError('incompatible shapes')
    if not all(np.isfinite(v).all() for v in (A.data,b,lo,hi)) or np.any(lo > hi) or not np.isfinite(tol) or tol <= 0 or max_iter < 0:
        raise ValueError('invalid bounds or solver parameters')
    if np.max(np.abs((A-A.T).data), initial=0.) > 1e-12 or np.any(A.diagonal() <= 0):
        raise ValueError('A must be symmetric with positive diagonal; SPD is a caller contract')
    raw = spsolve(A.tocsc(), b)
    if not np.isfinite(raw).all():
        raise RuntimeError('nonfinite unconstrained solution')
    x = np.clip(raw, lo, hi)
    fixed = lo == hi
    status = np.where(x == lo, -1, np.where(x == hi, 1, 0))
    for it in range(max_iter+1):
        r = A@x-b
        free = status == 0
        bad = np.where(free, np.abs(r), np.where(status < 0, np.maximum(-r,0), np.maximum(r,0)))
        bad[fixed] = 0.
        if np.max(bad) <= tol:
            return x, it, float(np.max(bad))
        if it == max_iter:
            break
        if np.max(np.abs(r[free]), initial=0.) <= tol:
            # Release one active variable with wrong multiplier sign.
            status[int(np.argmax(bad))] = 0
            free = status == 0
        ids = np.flatnonzero(free)
        p = np.zeros(n)
        p[ids] = spsolve(A[ids][:,ids].tocsc(), -r[ids])
        if not np.isfinite(p).all():
            raise RuntimeError('nonfinite reduced solution')
        # Feasible step to the first obstructing bound, or full Newton step.
        ratios = np.full(n, np.inf)
        pos, neg = p > 0., p < 0.
        ratios[pos] = (hi[pos]-x[pos])/p[pos]
        ratios[neg] = (lo[neg]-x[neg])/p[neg]
        hit = int(np.argmin(ratios))
        alpha = min(1., float(ratios[hit]))
        x = np.clip(x+alpha*p,lo,hi)
        if alpha < 1.:
            status[hit] = 1 if p[hit] > 0 else -1
            x[hit] = hi[hit] if status[hit] == 1 else lo[hit]
    raise RuntimeError('box QP did not meet KKT tolerance')

@dataclass(frozen=True)
class DamageBoxResult:
    damage: np.ndarray
    iterations: int
    kkt_residual: float


def solve_damage_box(problem, u, history, committed_damage, *, prescribed=None,
                     tol=1e-10, max_iter=1000):
    """Solve the AT2 damage block with displacement and history held fixed.

    Enforce committed_damage <= d <= 1 and optional nodal Dirichlet values.
    The actual drive is max(history, psi_plus(u)), as in production assemble.
    Only positive-thickness, non-void, fully incident meshes are supported.
    No mutation of problem, inputs, or solver history; no implicit commitment.
    """
    n = problem.n_nodes
    u = np.asarray(u, dtype=float)
    history = np.asarray(history, dtype=float)
    lo = np.asarray(committed_damage, dtype=float).copy()
    if (u.shape != (2*n,) or history.shape != (problem.n_elem, 4) or
            lo.shape != (n,) or n == 0):
        raise ValueError('invalid displacement, history or damage shape')
    if (not all(np.isfinite(v).all() for v in (u, history, lo)) or
            np.any(history < 0) or np.any(lo < 0) or np.any(lo > 1)):
        raise ValueError('invalid committed history or damage')
    if (not np.isfinite(problem.thickness) or problem.thickness <= 0 or
            problem.void_elements is not None or
            np.unique(problem.elements).size != n):
        raise ValueError('requires positive thickness and fully incident non-void mesh')
    hi = np.ones(n)
    for i, value in (prescribed or {}).items():
        if (not isinstance(i, Integral) or not 0 <= i < n or
                not np.isfinite(value) or not lo[i] <= value <= 1):
            raise ValueError('prescribed damage conflicts with committed bounds')
        lo[i] = hi[i] = value
    R, K, _ = assemble(problem, u, np.zeros(n), history)
    damage, it, _ = box_qp(K[2*n:, 2*n:], -R[2*n:], lo, hi,
                          tol=tol, max_iter=max_iter)
    # Independent residual evaluation with the actual assembled production API.
    R, _, _ = assemble(problem, u, damage, history)
    r = R[2*n:]
    kkt = np.where(damage == lo, np.maximum(-r, 0),
                   np.where(damage == hi, np.maximum(r, 0), np.abs(r)))
    kkt[lo == hi] = 0
    err = float(np.max(kkt))
    if not np.isfinite(err) or err > tol or np.any(damage < lo) or np.any(damage > hi):
        raise RuntimeError('assembled damage KKT verification failed')
    return DamageBoxResult(damage, it, err)
