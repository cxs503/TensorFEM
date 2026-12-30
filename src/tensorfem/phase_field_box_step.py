"""Opt-in transactional alternating AT2 step (no mutation of caller state)."""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
from scipy.sparse.linalg import spsolve
from .phase_field_fracture import assemble
from .phase_field_damage_box import solve_damage_box


@dataclass(frozen=True)
class BoxStepResult:
    u: np.ndarray
    damage: np.ndarray
    history: np.ndarray
    reaction: np.ndarray
    iterations: int
    equilibrium_residual: float
    kkt_residual: float


def advance_box_step(problem, u, damage, history, fixed_u, *, load=None,
                     prescribed_damage=None, tol=1e-9, max_iter=100):
    """Return a new committed candidate only after both residuals pass.

    Use the previous committed history, not a running maximum over trial iterates.
    Fixed-displacement controls are global displacement DOFs. Non-void meshes
    only, with rigid modes constrained. Caller owns the load/energy ledger and
    commits the returned state; exceptions leave all input arrays untouched.
    """
    n = problem.n_nodes
    u, d0, H0 = (np.asarray(v, dtype=float).copy() for v in (u, damage, history))
    load = np.zeros(2*n) if load is None else np.asarray(load, dtype=float).copy()
    if (u.shape != (2*n,) or d0.shape != (n,) or H0.shape != (problem.n_elem, 4)
            or load.shape != (2*n,) or not all(np.isfinite(v).all() for v in (u,d0,H0,load))
            or np.any(d0 < 0) or np.any(d0 > 1) or np.any(H0 < 0)
            or not np.isfinite(tol) or tol <= 0 or not isinstance(max_iter, Integral) or max_iter < 0):
        raise ValueError('invalid step state or solver parameters')
    free = np.ones(2*n, dtype=bool)
    for i, value in fixed_u.items():
        if not isinstance(i, Integral) or not 0 <= i < 2*n or not np.isfinite(value):
            raise ValueError('invalid displacement constraint')
        free[i] = False
        u[i] = value
    ids = np.flatnonzero(free)
    d = d0.copy()
    for it in range(1, max_iter+1):
        R, K, _ = assemble(problem, u, d, H0, load)
        if ids.size:
            du = spsolve(K[ids][:,ids].tocsc(), -R[ids])
            if not np.isfinite(du).all():
                raise RuntimeError('nonfinite mechanical correction')
            u[ids] += du
        result = solve_damage_box(problem, u, H0, d0, prescribed=prescribed_damage,
                                  tol=tol)
        d = result.damage
        R, _, diag = assemble(problem, u, d, H0, load)
        eq = float(np.max(np.abs(R[ids]), initial=0.))
        if (np.isfinite(eq) and eq <= tol and result.kkt_residual <= tol
                and np.isfinite(diag['history']).all() and np.all(diag['history'] >= H0)):
            return BoxStepResult(u.copy(), d.copy(), diag['history'].copy(),
                                 R[:2*n].copy(), it, eq, result.kkt_residual)
    raise RuntimeError('coupled AT2 step did not converge; no state committed')
