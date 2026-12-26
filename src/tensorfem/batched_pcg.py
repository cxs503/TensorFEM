"""Independent FP64 Jacobi-PCG solves with one batched operator application.

Example for an affine family of sparse FEM stiffness matrices::

    def apply(x):
        return torch.sparse.mm(K1, x) * moduli[0] + torch.sparse.mm(K2, x) * moduli[1]

    result = batched_pcg(apply, loads, d1[:, None]*moduli[0] + d2[:, None]*moduli[1])

K1 and K2 are constrained phase contributions and d1, d2 are their diagonals.
The caller must supply symmetric positive-definite systems with independent
columns. Encountered nonpositive curvature is a breakdown. Passing this check
does not establish positive definiteness. Forward solve only, no autograd.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BatchedPCGResult:
    x: torch.Tensor
    iterations: torch.Tensor
    relative_residual: torch.Tensor


@torch.no_grad()
def batched_pcg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    diagonal: torch.Tensor,
    *,
    x0: torch.Tensor | None = None,
    rtol: float = 1e-9,
    maxiter: int = 3000,
    check_every: int = 8,
) -> BatchedPCGResult:
    """Solve A_j x_j = b_j for each column of a dense [ndof, ncase] tensor.

    matvec must preserve the input shape, device and FP64 dtype. The
    Jacobi diagonal has the same shape, or [ndof, 1] for a shared diagonal.
    Iteration counts exclude masked steps. Zero loads return exact zero.
    Results are accepted only after checking the true per-column residual.
    Raises on invalid inputs, breakdown, or any column missing tolerance.
    """
    if (
        b.ndim != 2
        or b.numel() == 0
        or b.dtype != torch.float64
        or b.layout != torch.strided
    ):
        raise ValueError("b must be a nonempty dense FP64 matrix")
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must lie in (0, 1)")
    if any(type(i) is not int or i < 1 for i in (maxiter, check_every)):
        raise ValueError("maxiter and check_every must be positive integers")

    def check_matrix(t, name, shared=False):
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != b.dtype
            or t.device != b.device
            or t.layout != b.layout
            or (t.shape != b.shape and not (shared and t.shape == (b.size(0), 1)))
        ):
            raise ValueError(f"incompatible {name}")

    def apply(v):
        out = matvec(v)
        check_matrix(out, "matvec output")
        return out

    def norms(v):
        return torch.linalg.vector_norm(v, dim=0)

    check_matrix(diagonal, "Jacobi diagonal", shared=True)
    if x0 is not None:
        check_matrix(x0, "initial guess")
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    scale = norms(b)
    zero = (b == 0).all(dim=0)
    valid = (
        torch.isfinite(scale).all()
        & (zero | (scale > 0)).all()
        & torch.isfinite(x).all()
        & torch.isfinite(diagonal).all()
        & (diagonal > 0).all()
    )
    if not bool(valid):
        raise ValueError(
            "nonfinite inputs, underflowed RHS norm, or nonpositive diagonal"
        )
    x.masked_fill_(zero, 0.0)
    scale = torch.where(zero, 1.0, scale)
    iterations = torch.zeros(b.size(1), device=b.device, dtype=torch.int64)

    def verify():
        residual = b - apply(x)
        norm = norms(residual)
        invalid = (
            ~torch.isfinite(norm)
            | ~torch.isfinite(x).all(dim=0)
            | ((norm == 0) & (residual != 0).any(dim=0))
            | (zero & (norm != 0))
        )
        rel = norm / scale
        invalid |= ~torch.isfinite(rel)
        return residual, rel, invalid

    r, rel, failed = verify()
    active = rel > rtol
    if not bool(active.any() | failed.any()):
        return BatchedPCGResult(x, iterations, rel)

    inv_diag = diagonal.reciprocal()
    z = r * inv_diag
    p = torch.where(active, z, 0.0)
    rz = (r * z).sum(dim=0)

    for i in range(1, maxiter + 1):
        ap = apply(p)
        pap = (p * ap).sum(dim=0)
        failed |= active & (
            (pap <= 0) | (rz <= 0) | ~torch.isfinite(pap) | ~torch.isfinite(rz)
        )
        active = active & ~failed
        alpha = torch.where(active, rz / pap, 0.0)
        x = x + p * alpha
        r = r - ap * alpha
        iterations += active
        active = active & (norms(r) > rtol * scale)

        restart = None
        if i % check_every == 0 or i == maxiter:
            true_r, rel, invalid = verify()
            failed |= invalid
            needs_work = rel > rtol
            # Single host decision per window in the steady state.
            if bool(failed.any() | ~needs_work.any()):
                if bool(failed.any()):
                    raise RuntimeError(
                        "PCG breakdown: nonfinite value or nonpositive curvature"
                    )
                return BatchedPCGResult(x, iterations, rel)
            # Restart only if recursive residual falsely reported convergence.
            restart = needs_work & ~active
            r = torch.where(restart, true_r, r)
            active = needs_work

        z = r * inv_diag
        next_rz = (r * z).sum(dim=0)
        beta = torch.where(active, next_rz / rz, 0.0)
        if restart is not None:
            beta = beta.masked_fill(restart, 0.0)
        p = torch.where(active, z + p * beta, 0.0)
        rz = next_rz

    raise RuntimeError(
        f"PCG failed to reach the true residual tolerance in {maxiter} iterations"
    )
