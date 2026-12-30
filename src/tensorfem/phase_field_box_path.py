"""Opt-in displacement-controlled AT2 path with atomic accepted-state ledger."""
from dataclasses import dataclass
import numpy as np
from .phase_field_fracture import assemble, energies
from .phase_field_box_step import advance_box_step


@dataclass(frozen=True)
class BoxPathState:
    u: np.ndarray
    damage: np.ndarray
    history: np.ndarray
    reaction: np.ndarray
    fixed: tuple
    work: float
    elastic: float
    fracture: float
    steps: int


def _snapshot(u, d, H, reaction, fixed, work, en, steps):
    arrays = [np.array(x, dtype=float, copy=True) for x in (u,d,H,reaction)]
    if not all(np.isfinite(x).all() for x in arrays) or not np.isfinite([work,en['elastic'],en['fracture']]).all():
        raise RuntimeError('nonfinite accepted state')
    for x in arrays:
        x.setflags(write=False)
    return BoxPathState(*arrays, fixed, float(work), float(en['elastic']), float(en['fracture']), steps)


def initialize_box_path(problem, u, damage, history, controls, *, tol=1e-9, max_iter=100):
    """Equilibrate initial state; work is measured relative to this state."""
    result = advance_box_step(problem,u,damage,history,controls,tol=tol,max_iter=max_iter)
    en = energies(problem,result.u,result.damage,result.history)
    return _snapshot(result.u,result.damage,result.history,result.reaction,tuple(sorted(controls)),0.,en,0)


def advance_box_path(problem, state, controls, *, tol=1e-9, max_iter=100):
    """One accepted step, fixed Dirichlet DOF set, zero applied forces.

    No prescribed damage work; no mutation or work increment on failure.
    Signed trapezoidal work is not an energy convergence gate.
    """
    if tuple(sorted(controls)) != state.fixed:
        raise ValueError('constraint set changed')
    result = advance_box_step(problem,state.u,state.damage,state.history,controls,tol=tol,max_iter=max_iter)
    ids = np.asarray(state.fixed,dtype=int)
    dw = .5*(state.reaction[ids]+result.reaction[ids]) @ (result.u[ids]-state.u[ids])
    en = energies(problem,result.u,result.damage,result.history)
    return _snapshot(result.u,result.damage,result.history,result.reaction,state.fixed,state.work+dw,en,state.steps+1)


def run_box_load_path(problem, initial, controls_path, *, tol=1e-9, max_iter=100):
    """Yield accepted states only. On failure raise; caller retains last yield."""
    state = initial
    for controls in controls_path:
        state = advance_box_path(problem,state,controls,tol=tol,max_iter=max_iter)
        yield state
