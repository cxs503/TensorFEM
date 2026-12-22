"""Dynamic phase-field fracture (AT2) with explicit central-difference mechanics.

This module extends :mod:`tensorfem.phase_field_fracture` with a staggered
dynamic solver:

1. Mechanics step: explicit central-difference integration of the momentum
   equation ``M ü + K(u) u = F`` with a *degraded* stiffness matrix that
   depends on the current damage field ``d``.
2. Phase-field step: implicit update of ``d`` from the history variable
   ``H = max(psi_plus)`` using the staggered scheme (mechanics frozen).

The solver is conditionally stable; the user must supply a time step ``dt``
smaller than the critical time step of the *undamaged* mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from .phase_field_fracture import (
    PhaseFieldProblem,
    PhaseFieldSolver,
    assemble,
    run_load_path,
    nodes_on_segment,
    structured_quad_mesh,
)


@dataclass
class DynamicState:
    """State of the dynamic phase-field solver."""
    u: np.ndarray           # displacement [2*n_nodes]
    v: np.ndarray           # velocity [2*n_nodes]
    a: np.ndarray           # acceleration [2*n_nodes]
    d: np.ndarray           # damage [n_nodes]
    history: np.ndarray     # history variable [n_elem, 4]
    fixed: dict             # fixed DOFs
    fixed_values: dict      # fixed DOF values
    load: np.ndarray        # external force [2*n_nodes]
    mass: np.ndarray        # lumped mass matrix diagonal [2*n_nodes]
    problem: PhaseFieldProblem


def lumped_mass(problem: PhaseFieldProblem, density: float = 1.0) -> np.ndarray:
    """Compute a consistent lumped mass matrix diagonal."""
    n_nodes = problem.n_nodes
    mass = np.zeros(2 * n_nodes, dtype=np.float64)
    # Simple lumping: mass per element / 4 per node
    elem_mass = density * problem.thickness * 1.0  # Assume unit area for now
    for e, conn in enumerate(problem.elements):
        m = elem_mass / 4.0
        for nd in conn:
            mass[2 * nd] += m
            mass[2 * nd + 1] += m
    return mass


def dynamic_step(state: DynamicState, dt: float) -> DynamicState:
    """One explicit dynamic step (mechanics) + staggered phase-field update."""
    problem = state.problem
    u = state.u.copy()
    v = state.v.copy()
    a = state.a.copy()
    d = state.d.copy()
    history = state.history.copy()
    fixed = state.fixed
    fixed_values = state.fixed_values
    load = state.load.copy()
    mass = state.mass

    # --- Mechanics step (explicit central difference) ---
    # Assemble degraded stiffness matrix
    R, K, _ = assemble(problem, u, d, history)
    
    # Apply fixed DOFs
    for dof, val in fixed_values.items():
        R[dof] -= K[dof, :] @ u
        K[dof, :] = 0.0
        K[:, dof] = 0.0
        K[dof, dof] = 1.0
        R[dof] = val

    # Solve for acceleration (only free DOFs)
    free_dofs = np.array([d for d in fixed if d not in fixed_values])
    if len(free_dofs) > 0:
        K_free = K[np.ix_(free_dofs, free_dofs)]
        R_free = R[free_dofs] - K_free @ u[free_dofs]
        a_free = R_free / mass[free_dofs]
        a[free_dofs] = a_free

    # Update velocity and displacement
    v = v + a * dt
    u = u + v * dt

    # Update history variable
    e = problem.strain(u)
    psi_p = problem.split(e)[0].numpy()
    history = np.maximum(history, psi_p)

    # --- Phase-field step (staggered) ---
    # Assemble phase-field residual with frozen u and history
    R_d, K_d, _ = assemble(problem, u, d, history)
    
    # Apply fixed damage DOFs (if any)
    # For now, no fixed damage DOFs in dynamic case
    
    # Solve for damage increment
    n2 = 2 * problem.n_nodes
    d_free = np.arange(n2, 2 * n2)  # Damage DOFs are after displacement DOFs
    K_dd = K_d[np.ix_(d_free, d_free)]
    R_dd = R_d[d_free]
    
    # Solve K_dd * dd = -R_dd
    try:
        dd = spla.spsolve(K_dd, -R_dd)
        d[d_free - n2] = np.clip(d[d_free - n2] + dd, 0.0, 1.0)
    except Exception:
        pass  # If solve fails, keep old damage

    return DynamicState(
        u=u, v=v, a=a, d=d, history=history,
        fixed=fixed, fixed_values=fixed_values, load=load, mass=mass,
        problem=problem
    )


def run_dynamic(problem: PhaseFieldProblem, density: float, dt: float,
                n_steps: int, fixed: dict, initial_damage: np.ndarray = None,
                load: np.ndarray = None, control_dofs: list = None,
                control_values: list = None) -> list:
    """Run a dynamic phase-field simulation.
    
    Returns a list of records: time, displacement, velocity, damage, energies.
    """
    if initial_damage is None:
        initial_damage = np.zeros(problem.n_nodes)
    if load is None:
        load = np.zeros(2 * problem.n_nodes)
    
    # Initialize state
    state = DynamicState(
        u=np.zeros(2 * problem.n_nodes),
        v=np.zeros(2 * problem.n_nodes),
        a=np.zeros(2 * problem.n_nodes),
        d=initial_damage.copy(),
        history=np.zeros((problem.n_elem, 4)),
        fixed=fixed,
        fixed_values={},
        load=load.copy(),
        mass=lumped_mass(problem, density),
        problem=problem
    )
    
    records = []
    for step in range(n_steps):
        # Apply control DOFs
        if control_dofs is not None and control_values is not None:
            val = control_values[step] if step < len(control_values) else control_values[-1]
            for dof in control_dofs:
                state.fixed_values[int(dof)] = float(val)
        
        # Dynamic step
        state = dynamic_step(state, dt)
        
        # Record energies
        e = problem.strain(state.u)
        psi_p, psi_m, _, _ = problem.split(e)
        elastic = float((psi_p + psi_m).sum())
        fracture = float((state.d ** 2).sum())
        kinetic = float((state.mass * state.v ** 2).sum())
        
        records.append({
            "time": step * dt,
            "u": state.u.copy(),
            "v": state.v.copy(),
            "d": state.d.copy(),
            "elastic": elastic,
            "fracture": fracture,
            "kinetic": kinetic,
            "total": elastic + fracture + kinetic,
        })
        
    return records
