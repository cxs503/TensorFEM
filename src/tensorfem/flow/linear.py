"""Linear algebra for a Newton step and its implicit adjoint.

The caller supplies a free-DOF matrix. Coefficients of shared nodes may
appear repeatedly. The differentiation rule is at the flow-solve boundary,
so the numerical factorization and Arnoldi basis never enter its tape.
"""

from __future__ import annotations

import warnings

import torch
from torch import Tensor


def _direct(index: Tensor, values: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    if b.device.type != "cpu":
        raise ValueError("SciPy requires CPU input. No device transfer is performed.")
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import splu
    except ImportError as exc:
        raise RuntimeError("The scipy flow backend requires SciPy.") from exc
    # Let the CSC conversion sum duplicates. Drop the zero pressure block
    # before computing a fill-reducing ordering for the indefinite problem.
    n = b.numel()
    i, j = index.detach().numpy()
    a = coo_matrix((values.detach().numpy(), (i, j)), shape=(n, n)).tocsc()
    a.eliminate_zeros()
    x = splu(a, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.03).solve(b.detach().numpy())
    return torch.from_numpy(x), torch.from_numpy(a @ x)


def _scaled_operator(a: Tensor, b: Tensor):
    """Symmetric row/column scaling and a block factorization preconditioner."""
    i, j = a.indices()
    v = a.values()
    d = torch.zeros_like(b)
    same = i == j
    d[i[same]] = v[same].abs()
    norms = torch.zeros_like(b).scatter_add_(0, i, v.square()).sqrt()
    if not bool((torch.isfinite(norms) & (norms > 0)).all()):
        raise RuntimeError("Zero or invalid free row. Check pressure and velocity constraints.")
    # For [K G; -G^T 0], scale velocity by the row norms D of K, then
    # pressure by diag(G^T D^-1 G). K's diagonal can be tiny when advection
    # dominates. The zero pressure diagonal is part of the Taylor-Hood form.
    velocity = d > torch.finfo(v.dtype).eps * norms
    pressure = ~velocity
    d = torch.zeros_like(b).scatter_add_(0, i, v.square() * velocity[j]).sqrt()
    d = torch.where(velocity, d, norms)
    schur = torch.zeros_like(b).scatter_add_(0, i, v.square() / d[j])
    scale = torch.where(velocity | (schur == 0), d, schur).rsqrt()
    scaled = torch.sparse_coo_tensor(
        a.indices(), v * scale[i] * scale[j], a.shape, is_coalesced=True, check_invariants=True
    )
    # Reuse the same compressed operators for all Arnoldi iterations.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        matrix = scaled.to_sparse_csr()
        original = a.to_sparse_csr()

    def precondition(w):
        # Two Richardson velocity updates, a pressure correction using the
        # unit scaled Schur diagonal, then two more velocity updates.
        q = velocity * w
        q = velocity * (2 * q - matrix @ q)
        p = pressure * (w - matrix @ q)
        v = q - velocity * (matrix @ p)
        return v + p + velocity * (w - matrix @ (v + p))

    return original, matrix, scale, precondition


def _krylov(a: Tensor, b: Tensor, *, restart: int = 96, cycles: int = 18) -> Tensor:
    """Sparse, device-native GMRES. Check the *original* residual at each probe."""
    n = b.numel()
    width = min(n, restart)
    # Enlarge the Krylov space for slowly converging systems while bounding
    # extra storage for large meshes. 2**25 doubles use 256 MiB.
    limit = min(n, 512, max(width, (2**25) // n - 1))
    a, scaled, scale, precondition = _scaled_operator(a, b)
    x = torch.zeros_like(b)
    tol = 1.0e-10 * torch.linalg.vector_norm(b)
    if not bool(tol > 0):
        return x
    basis = b.new_empty((width + 1, n))
    h = b.new_zeros((width + 1, width))
    e = b.new_zeros(width + 1)
    tiny = torch.finfo(b.dtype).eps
    r = b
    for _ in range(cycles):
        previous_norm = torch.linalg.vector_norm(r)
        w = precondition(scale * r)
        e[0] = torch.linalg.vector_norm(w)
        if not bool(torch.isfinite(e[0]) & (e[0] > 0)):
            raise RuntimeError("Flow GMRES preconditioner annihilated or overflowed a residual.")
        basis[0] = w / e[0]
        for k in range(1, width + 1):
            w = precondition(scaled @ basis[k - 1])
            # Two classical Gram-Schmidt sweeps. Four matrix-vector products
            # per column avoid one kernel launch per preceding direction.
            q = basis[:k]
            col = q @ w
            w = w - q.T @ col
            correction = q @ w
            w = w - q.T @ correction
            h[:k, k - 1] = col + correction
            h[k, k - 1] = torch.linalg.vector_norm(w)
            basis[k] = w / h[k, k - 1].clamp_min(tiny)
            interval = 12 if k <= 96 else 48
            if k % interval and k != width:
                continue
            # Trim a happy breakdown before solving the small least-squares
            # problem. CUDA gels expects a full-column-rank Hessenberg block.
            breakdown = (h.diagonal(offset=-1)[:k] <= tiny).nonzero()
            m = int(breakdown[0, 0]) + 1 if breakdown.numel() else k
            y = torch.linalg.lstsq(h[: m + 1, :m], e[: m + 1]).solution
            trial = x + scale * (basis[:m].T @ y)
            r = b - a @ trial
            if bool(torch.linalg.vector_norm(r) <= tol):
                return trial
            if m < k or k == width:
                x = trial
                break
        if width < limit and bool(torch.linalg.vector_norm(r) > 0.01 * previous_norm):
            width = min(2 * width, limit)
            basis = b.new_empty((width + 1, n))
            h = b.new_zeros((width + 1, width))
            e = b.new_zeros(width + 1)
    rel_err = float(torch.linalg.vector_norm(r) / torch.linalg.vector_norm(b))
    raise RuntimeError(
        f"Flow GMRES failed the true residual test after {cycles} cycles (relative error {rel_err:.3g})."
    )


@torch.no_grad()
def linear_solve(
    index: Tensor,
    values: Tensor,
    rhs: Tensor,
    *,
    backend: str,
    transpose: bool = False,
) -> Tensor:
    """Solve A x = rhs or A.T x = rhs, accepting duplicate COO entries.

    Never moves an operand across devices or retries with another backend.
    The SciPy path is optional. Torch and GMRES work entirely on the tensor
    device, with scalar health and stopping checks on the host.
    """
    if backend not in ("scipy", "torch", "gmres"):
        raise ValueError(f"Unknown flow linear backend {backend!r}")
    n = rhs.numel()
    if rhs.ndim != 1 or n == 0 or values.ndim != 1 or index.shape != (2, values.numel()):
        raise ValueError("Expected a nonempty vector and COO indices (2, nnz), values (nnz,).")
    if index.dtype != torch.long or values.dtype != torch.float64 or rhs.dtype != values.dtype:
        raise TypeError("Expected long COO indices and float64 values and rhs.")
    if values.device != rhs.device or index.device != rhs.device:
        raise ValueError("Flow linear operands must share a device.")
    if not bool(torch.isfinite(values).all() & torch.isfinite(rhs).all()):
        raise ValueError("Nonfinite flow coefficients or right-hand side.")
    if not bool(((index >= 0) & (index < n)).all()):
        raise ValueError("Free COO index out of bounds.")
    ij = index.flip(0) if transpose else index
    # Taking the 2-norm directly can overflow or underflow even for the
    # identity matrix. Keep a zero RHS exactly zero.
    magnitude = rhs.abs().amax()
    divisor = torch.where(magnitude == 0, torch.ones_like(magnitude), magnitude)
    if backend == "scipy":
        x, ax = _direct(ij, values, rhs)
    elif backend == "torch":
        a = rhs.new_zeros((n, n))
        a.index_put_((ij[0], ij[1]), values, accumulate=True)
        x = torch.linalg.solve(a, rhs)
        ax = a @ x
    else:
        a = torch.sparse_coo_tensor(ij, values, (n, n), check_invariants=True).coalesce()
        x = _krylov(a, rhs / divisor) * divisor
        ax = a @ x
    norm = torch.linalg.vector_norm
    relative_test = norm((ax - rhs) / divisor) <= 1.0e-9 * norm(rhs / divisor)
    if not bool(torch.isfinite(x).all() & torch.isfinite(ax).all() & relative_test):
        raise RuntimeError(f"{backend} failed the flow linear residual test.")
    return x
