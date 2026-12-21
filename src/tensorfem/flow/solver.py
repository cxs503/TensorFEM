"""Incompressible tensor-product mixed FEM with a discrete implicit adjoint.

Convection is in advective form. Density is one. Coordinates, connectivity
and nodal components are ordered as in the public flow documentation.
"""

from dataclasses import dataclass
from itertools import product
from math import isfinite

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from .elements import local_system
from .linear import linear_solve


@dataclass(frozen=True)
class FlowResult:
    """Momentum residual is the nodal support force on the fluid.

    Sum its negative on a prescribed body to get force on that body.
    Pressure nodes are global Q2 node ids in ascending order.
    """

    velocity: Tensor
    pressure: Tensor
    pressure_nodes: Tensor
    reaction: Tensor
    state: Tensor
    iterations: int
    residual: float
    backend: str


@dataclass(frozen=True)
class _Plan:
    cells: Tensor
    corners: Tensor
    dofs: Tensor
    free: Tensor
    mapping: Tensor
    nquad: int
    chunk: int
    backend: str
    max_iter: int
    tol: float
    gauge: int | None


def _assemble(plan, state, x, nu, force, prev, dt, mesh_speed, jacobian, check_pressure=False):
    """Scatter batches without an element loop or a global dense Jacobian."""
    n, d = x.shape
    u = state[: n * d].view(d, n).T
    p = state[n * d :]
    F = torch.zeros_like(state)
    rows, vals = [], []
    if check_pressure:
        sums = torch.zeros_like(state)
        scale = torch.zeros_like(state)
    for start in range(0, plan.cells.shape[0], plan.chunk):
        section = slice(start, start + plan.chunk)
        cell = plan.cells[section]
        ids = plan.dofs[section]
        r, j = local_system(
            x[cell],
            u[cell],
            p[plan.corners[section]],
            nu,
            force=force[cell] if force is not None else None,
            previous=prev[cell] if prev is not None else None,
            dt=dt,
            mesh_velocity=mesh_speed[cell] if mesh_speed is not None else None,
            nquad=plan.nquad,
            jacobian=jacobian,
        )
        F.index_add_(0, ids.reshape(-1), r.reshape(-1))
        if jacobian:
            if check_pressure:
                # Test the *full* pressure block before eliminating any pin.
                # A natural outlet fixes absolute pressure. Pinning it removes
                # a real divergence equation even if the current flow is zero.
                split = d * 3**d
                g = j[:, :split, split:]
                vel = ids[:, :split].reshape(-1)
                sums.index_add_(0, vel, g.sum(-1).reshape(-1))
                scale.index_add_(0, vel, g.abs().sum(-1).reshape(-1))
            local = plan.mapping[ids]
            i, k = torch.broadcast_tensors(local[:, :, None], local[:, None, :])
            # Retain structural zeros. Removing entries based on current
            # flow values would change the sparsity pattern across iterations.
            active = (i >= 0) & (k >= 0)
            rows.append(torch.stack((i[active], k[active])))
            vals.append(j[active])
    if not jacobian:
        return F
    if check_pressure:
        null = bool(sums[plan.free].abs().amax() <= 1e-12 * scale[plan.free].amax())
        if null and plan.gauge is None:
            raise ValueError("closed flow needs a pressure_node to fix constant pressure")
        if not null and plan.gauge is not None:
            raise ValueError("pressure_node overconstrains a natural outlet")
    return F, torch.cat(rows, dim=1), torch.cat(vals)


def _newton(plan, z, *data):
    z = z.clone()
    free = plan.free
    for iteration in range(plan.max_iter + 1):
        F, indices, values = _assemble(plan, z, *data, True, check_pressure=(iteration == 0))
        err = float(F[free].abs().amax())
        if not isfinite(err) or not bool(torch.isfinite(F).all() & torch.isfinite(values).all()):
            raise RuntimeError("nonfinite mixed residual or tangent")
        if err <= plan.tol:
            if plan.gauge is not None and abs(float(F[plan.gauge])) > max(
                plan.tol * 10, plan.tol * (F.numel() - data[0].numel())
            ):
                raise RuntimeError("incompatible continuity at the pressure gauge; check net flux")
            return z, F, indices, values, iteration, err
        if iteration == plan.max_iter:
            break
        dz = linear_solve(indices, values, -F[free], backend=plan.backend)
        # Full Newton first. Use backtracking if the free residual grows.
        for ncut in range(12):
            trial = z.index_add(0, free, dz, alpha=0.5**ncut)
            trial_f = _assemble(plan, trial, *data, False)
            score = float(trial_f[free].abs().amax())
            if score < err or score <= plan.tol:
                z = trial
                break
        else:
            raise RuntimeError(
                f"flow Newton line search failed at iteration {iteration}, residual {err:g}"
            )
    raise RuntimeError(f"flow Newton failed after {plan.max_iter} iterations, residual {err:g}")


class _FlowRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, prescribed, initial, x, nu, force, prev, dt, mesh_speed):
        z, F, idx, values, its, err = _newton(plan, initial, x, nu, force, prev, dt, mesh_speed)
        ctx.plan = plan
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(z, idx, values, prescribed, x, nu, force, prev, dt, mesh_speed)
        info = z.new_tensor([its, err])
        ctx.mark_non_differentiable(info)
        return z, F, info

    @staticmethod
    @once_differentiable
    def backward(ctx, g_z, g_F, _info):
        # With free s and fixed b, z=s+b, solve J_ff^T lambda =
        # (g_z + F_z^T g_F)_f. Re-evaluate F once, differentiating the
        # geometry, transport, history, moving mesh, loads and BCs, without
        # differentiating a factorization or an iteration stopping decision.
        plan = ctx.plan
        z, idx, values, *saved = ctx.saved_tensors
        if g_z is None:
            g_z = torch.zeros_like(z)
        with torch.enable_grad():
            params = [v.detach().requires_grad_(True) if v is not None else None for v in saved]
            b, *data = params
            state = z.detach().requires_grad_(True)
            F = _assemble(plan, state, *data, False)
            if g_F is not None:
                dstate = torch.autograd.grad(F, state, g_F, retain_graph=True)[0]
                right = g_z + dstate
            else:
                right = g_z
                g_F = torch.zeros_like(z)
            adjoint = linear_solve(
                idx, values, right[plan.free], backend=plan.backend, transpose=True
            )
            seed = g_F.index_add(0, plan.free, -adjoint)
            requested = [state] + [v for v in data if v is not None]
            deriv = iter(torch.autograd.grad(F, requested, seed))
            # Only fixed entries of prescribed depend on user inputs.
            bgrad = g_z + next(deriv)
            bgrad = bgrad.index_fill(0, plan.free, 0.0)
            gradients = [next(deriv) if v is not None else None for v in data]
        return None, bgrad, None, *gradients


def solve(
    coordinates: Tensor,
    cells: Tensor,
    velocity_bc: Tensor,
    viscosity: float | Tensor,
    *,
    pressure_node: int | None = None,
    pressure_value: float | Tensor = 0.0,
    body_force: Tensor | None = None,
    previous: Tensor | None = None,
    dt: float | Tensor | None = None,
    mesh_velocity: Tensor | None = None,
    initial: Tensor | None = None,
    nquad: int = 3,
    backend: str = "auto",
    tol: float = 1e-10,
    max_iter: int = 25,
    chunk_size: int = 512,
) -> FlowResult:
    """Solve steady or backward-Euler ALE Navier--Stokes on Q2/Q1 cells.

    coordinates and velocity_bc are (nodes, dim) float64 tensors. Use NaN for
    a free velocity component, prescribed values otherwise. cells has rows of
    9 or 27 long node ids, local x varying fastest. Kinematic viscosity is a
    positive scalar. Optional volume acceleration, old velocity at the same
    reference nodes and mesh velocity all have the coordinate shape. Supply
    previous and dt together. The ALE form uses the relative advecting speed.

    The default outlet is natural (nu grad(u) - p I)n = 0. For closed
    problems set pressure_node to a global corner id, with a compatible
    prescribed flux. initial is only a warm start. The implicit first-order
    derivative assumes fixed connectivity, fixed constraint masks and a
    locally unique differentiable root. It does not differentiate the guess.
    """
    x = coordinates
    if (
        not isinstance(x, Tensor)
        or x.ndim != 2
        or x.shape[1] not in (2, 3)
        or x.dtype != torch.float64
    ):
        raise ValueError("coordinates must be a float64 tensor of shape (N,2) or (N,3)")
    n, d = x.shape
    if not bool(torch.isfinite(x).all()):
        raise ValueError("nonfinite coordinates")
    if (
        not isinstance(cells, Tensor)
        or cells.dtype != torch.long
        or cells.device != x.device
        or cells.ndim != 2
        or cells.shape[1] != 3**d
        or cells.shape[0] == 0
    ):
        raise ValueError("expected Q2 long connectivity on coordinate device")
    if not n or bool((cells < 0).any() | (cells >= n).any()) or torch.unique(cells).numel() != n:
        raise ValueError("invalid or unused Q2 nodes")
    if bool((cells.sort(dim=1).values.diff(dim=1) == 0).any()):
        raise ValueError("cell has repeated nodes")
    for key, val in (
        ("velocity_bc", velocity_bc),
        ("body_force", body_force),
        ("previous", previous),
        ("mesh_velocity", mesh_velocity),
        ("initial", initial),
    ):
        if val is None and key != "velocity_bc":
            continue
        if (
            not isinstance(val, Tensor)
            or val.shape != x.shape
            or val.device != x.device
            or val.dtype != x.dtype
        ):
            raise ValueError(f"{key} must match coordinates in shape, dtype and device")
        if bool(torch.isinf(val).any()) or (key != "velocity_bc" and bool(torch.isnan(val).any())):
            raise ValueError(f"invalid {key}")
    if (previous is None) != (dt is None):
        raise ValueError("previous and dt must be supplied together")

    def scalar(a, name, positive=False):
        v = torch.as_tensor(a, dtype=x.dtype, device=x.device)
        if v.ndim or not bool(torch.isfinite(v)) or (positive and float(v.detach()) <= 0):
            raise ValueError(f"invalid {name}")
        return v

    nu = scalar(viscosity, "viscosity", True)
    step = scalar(dt, "dt", True) if dt is not None else None
    if (
        not all(type(i) is int and i > 0 for i in (max_iter, chunk_size))
        or not isfinite(tol)
        or tol <= 0
    ):
        raise ValueError("invalid solver tolerance, chunk size or iteration limit")
    if backend not in ("auto", "torch", "scipy", "gmres"):
        raise ValueError("backend must be auto, torch, scipy or gmres")
    if backend == "scipy" and x.device.type != "cpu":
        raise ValueError("scipy backend requires CPU tensors")
    corners = [i for i, k in enumerate(product(range(3), repeat=d)) if 1 not in k]
    pn, pi = torch.unique(cells[:, corners], sorted=True, return_inverse=True)
    pi = pi.reshape(-1, 2**d)
    ids = torch.cat([*(cells + j * n for j in range(d)), pi + n * d], dim=1)
    mask = torch.cat(
        [torch.isnan(velocity_bc.T).reshape(-1), torch.ones_like(pn, dtype=torch.bool)]
    )
    pres = scalar(pressure_value, "pressure_value")
    gauge = None
    pb = x.new_zeros(pn.shape)
    if pressure_node is not None:
        if type(pressure_node) is not int or not bool((pn == pressure_node).any()):
            raise ValueError("pressure_node must be a global Q2 corner id")
        where = pn == pressure_node
        gauge = n * d + int(where.nonzero()[0, 0])
        mask[gauge] = False
        pb = torch.where(where, pres, pb)
    elif float(pres.detach()) != 0.0:
        raise ValueError("specify pressure_node to set a pressure value")
    if previous is None and bool(torch.isnan(velocity_bc).all(dim=0).any()):
        raise ValueError("steady flow needs constraints for each velocity component")
    fixed = torch.nan_to_num(velocity_bc, nan=0.0).T.reshape(-1)
    prescribed = torch.cat([fixed, pb])
    guess = initial if initial is not None else previous
    guess = torch.zeros_like(x) if guess is None else guess
    start = torch.where(mask, torch.cat([guess.T.reshape(-1), torch.zeros_like(pb)]), prescribed)
    free = mask.nonzero().flatten()
    if len(free) < 2 * (pn.numel() - int(gauge is not None)):
        raise ValueError("too few free velocities for the pressure constraints")
    mapping = torch.full_like(mask, -1, dtype=torch.long)
    mapping[free] = torch.arange(len(free), device=x.device)
    if backend == "auto":
        if len(free) <= 1800:
            backend = "torch"
        elif x.device.type == "cpu":
            from importlib.util import find_spec

            backend = "scipy" if find_spec("scipy") is not None else "gmres"
        else:
            backend = "gmres"
    plan = _Plan(
        cells.clone(), pi, ids, free, mapping, nquad, chunk_size, backend, max_iter, tol, gauge
    )
    z, F, info = _FlowRoot.apply(
        plan, prescribed, start.detach(), x, nu, body_force, previous, step, mesh_velocity
    )
    return FlowResult(
        z[: n * d].view(d, n).T,
        z[n * d :],
        pn,
        F[: n * d].view(d, n).T,
        z,
        int(info[0]),
        float(info[1]),
        backend,
    )
