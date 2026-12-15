"""Q4 thermal compliance and conductivity sensitivity with a continuous error budget.

Unit source, zero trace, scalar constant k, unit thickness. The auxiliary Q2
stream function gives a statically admissible flux on conforming square cells.
Bounds are exact-arithmetic statements. Float64 results are numerical audits.
"""
from __future__ import annotations

import math
from dataclasses import replace
from dataclasses import dataclass

import torch

from .thermal import ThermalModel, assemble_thermal, solve_steady_thermal


@dataclass(frozen=True)
class ThermalGoal:
    cells: int
    value: float
    derivative: float
    midpoint: float
    lower: float
    upper: float
    derivative_lower: float
    derivative_upper: float
    radius: float
    stationarity: float
    meets_budget: bool


def _grid(n, domain):
    if type(n) is not int or n < 2:
        raise ValueError("n must be an integer >= 2")
    if domain not in ("square", "L"):
        raise ValueError("use square or L")
    # Cartesian integer indices make all shared edge midpoints identical.
    origin = 0 if domain == "square" else -n
    cells = [(i, j) for j in range(origin, n) for i in range(origin, n)
             if not (i >= 0 and j < 0)]
    vertices = {}
    edges = set()
    elements = []
    for i, j in cells:
        quad = [vertices.setdefault((i + a, j + b), len(vertices))
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        elements.append(quad)
        for a, b in zip(quad, quad[1:] + quad[:1]):
            edge = (min(a, b), max(a, b))
            edges.symmetric_difference_update([edge])
    boundary = sorted({i for edge in edges for i in edge})
    nodes = torch.tensor(list(vertices), dtype=torch.float64) / n
    return cells, nodes, torch.tensor(elements), torch.tensor(boundary)


def _flux_energy(cells, n):
    # Optional CPU verification path only. Q2 curl has continuous normal
    # trace. Its divergence vanishes for every coefficient vector.
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    index = {}
    conn = np.array([[index.setdefault((2*i+a, 2*j+b), len(index))
                      for b in range(3) for a in range(3)] for i, j in cells])
    x, w = np.polynomial.legendre.leggauss(3)
    basis = np.column_stack((x*(x-1)/2, 1-x*x, x*(x+1)/2))
    grad = np.column_stack((x-.5, -2*x, x+.5)) * (2*n)
    # Local ordering is y-major. curl(phi) = (phi_y, -phi_x).
    curl = np.stack([np.kron(grad, basis), -np.kron(basis, grad)], axis=-1)
    weights = np.kron(w, w) / (4*n*n)
    coords = (np.asarray(cells)[:, None, :] +
              .5*(np.stack([np.tile(x, 3), np.repeat(x, 3)], axis=1)+1)) / n
    particular = -coords / 2
    local = np.einsum("qid,qjd,q->ij", curl, curl, weights)
    rhs = -np.einsum("qid,eqd,q->ei", curl, particular, weights)
    rows = np.repeat(conn, 9, axis=1).ravel()
    cols = np.tile(conn, (1, 9)).ravel()
    matrix = coo_matrix((np.tile(local.ravel(), len(conn)), (rows, cols)),
                        shape=(len(index), len(index))).tocsc()
    load = np.bincount(conn.ravel(), weights=rhs.ravel(), minlength=len(index))
    # Fix one constant mode only. Dirichlet data constrain the temperature,
    # not this auxiliary potential.
    psi = np.zeros(len(index))
    psi[1:] = spsolve(matrix[1:, 1:], load[1:])
    stationarity = float(np.abs(matrix @ psi - load).max())
    flux = particular + np.einsum("qid,ei->eqd", curl, psi[conn])
    return float(np.einsum("eqd,eqd,q->", flux, flux, weights)), stationarity


def _state(mesh, n, k, sparse):
    _, nodes, elements, boundary = mesh
    one = nodes.new_tensor(1.)
    model = ThermalModel(nodes, elements, k, one, one, boundary,
                         nodes.new_zeros(len(boundary)), heat_source=one, element_type="q4")
    u = solve_steady_thermal(model, sparse=sparse)
    q = u[elements]
    # Exact cell integrals independent of the assembly implementation.
    value = q.mean(1).sum() / n**2
    a, b, c, d = q.unbind(1)
    dx0, dx1, dy0, dy1 = b-a, c-d, d-a, c-b
    energy = (dx0**2 + dx0*dx1 + dx1**2 + dy0**2 + dy0*dy1 + dy1**2).sum()/3
    return value, energy, model, u


def thermal_goal(n: int, *, conductivity: float = 1., domain: str = "square",
                 backend: str = "analytic", budget: float = 1.e-4,
                 fd_relative_step: float = 1.e-5) -> ThermalGoal:
    """Audit J = integral T and dJ/dk on [0,1]^2 or [-1,1]^2 minus SE quadrant.

    n is cells per unit length. AD differentiates the actual dense solve.
    'sparse' is the separate CPU SciPy analytic control. The budget is an
    absolute radius for the midpoint estimate of J, not its raw Q4 value.
    'implicit_ad' differentiates the assembled sparse bilinear form with
    a detached primal, using self-adjointness for this one compliance goal.
    """
    if backend not in ("analytic", "ad", "fd", "sparse", "implicit_ad"):
        raise ValueError("invalid backend")
    if not all(math.isfinite(v) and v > 0 for v in (conductivity, budget)):
        raise ValueError("conductivity and budget must be positive and finite")
    if not (0 < fd_relative_step < 1):
        raise ValueError("invalid relative FD step")
    mesh = _grid(n, domain)
    k = torch.tensor(conductivity, dtype=torch.float64, requires_grad=backend == "ad")
    sparse = backend in ("sparse", "implicit_ad")
    value, energy, model, u = _state(mesh, n, k, sparse)
    if backend == "ad":
        derivative = float(torch.autograd.grad(value, k)[0])
    elif backend == "implicit_ad":
        # For self-adjoint compliance the adjoint equals the primal.
        # Differentiate K only, never the SciPy factorization.
        parameter = k.detach().requires_grad_()
        operator = assemble_thermal(replace(model, conductivity=parameter), sparse=True)
        matrix = operator.conductivity.coalesce()
        i, j = matrix.indices()
        functional = -(matrix.values() * u[i] * u[j]).sum()
        derivative = float(torch.autograd.grad(functional, parameter)[0])
    elif backend == "fd":
        h = conductivity * fd_relative_step
        vp = _state(mesh, n, k+h, False)[0]
        vm = _state(mesh, n, k-h, False)[0]
        derivative = float((vp-vm)/(2*h))
    else:
        derivative = -float(energy)
    raw = float(value.detach())
    lower = 2*raw - conductivity*float(energy.detach())
    flux_energy, stationarity = _flux_energy(mesh[0], n)
    upper = flux_energy / conductivity
    if (not all(math.isfinite(z) for z in (raw, derivative, lower, upper, stationarity))
            or stationarity > 1.e-8 or lower > upper):
        raise ArithmeticError("invalid thermal goal audit")
    radius = (upper-lower)/2
    return ThermalGoal(len(mesh[0]), raw, derivative, (lower+upper)/2, lower, upper,
                       -upper/conductivity, -lower/conductivity, radius, stationarity,
                       radius <= budget)
