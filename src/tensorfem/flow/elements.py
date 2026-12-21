"""Isoparametric Q2/Q1 elements for the incompressible momentum and continuity equations.

Reference axes run from -1 to +1, with x varying fastest in the connectivity of
both fields. Nodal vector inputs are node major. Residuals and Jacobians have one
block per velocity component followed by one block for the pressure.
"""

from functools import lru_cache
from itertools import product

import torch
from torch import Tensor


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _rule(dim: int, nquad: int, device: torch.device, dtype: torch.dtype):
    """Tensor-product Gauss rule and shape tables, cached independently of the mesh."""
    # The symmetric Legendre recurrence gives the 1D abscissas and weights.
    k = torch.arange(1, nquad, dtype=torch.float64, device="cpu")
    off = torch.diag(k / (4 * k.square() - 1).sqrt(), diagonal=1)
    z, vectors = torch.linalg.eigh(off + off.T)
    weights = 2 * vectors[0].square()
    q = torch.cartesian_prod(*([z] * dim)).flip(1)
    weight = torch.cartesian_prod(*([weights] * dim)).prod(-1)
    line = torch.stack(((1 - q) / 2, (1 + q) / 2), dim=-1)
    quad = torch.stack((q * (q - 1) / 2, 1 - q.square(), q * (q + 1) / 2), dim=-1)
    slope = torch.stack((q - 0.5, -2 * q, q + 0.5), dim=-1)

    def basis(values, axis=None):
        # Take products over reference axes. The last index of product() varies fastest.
        index = list(product(range(values.size(-1)), repeat=dim))
        value = 1
        for a in range(dim):
            v = slope if a == axis else values
            value = value * v[:, a, [t[dim - a - 1] for t in index]]
        return value

    deriv = torch.stack([basis(quad, a) for a in range(dim)], dim=1)
    return tuple(
        v.to(device=device, dtype=dtype) for v in (weight, basis(quad), deriv, basis(line))
    )


def _pullback(x, deriv):
    """Return the oriented determinant and physical basis gradients at quadrature points."""
    batch, _, dim = x.shape
    # J[r,a] = dx_a/dxi_r. Explicit cofactors avoid a batched tiny LU on each cell.
    j = (deriv.flatten(0, 1) @ x).reshape(batch, -1, dim, dim)
    if dim == 2:
        a, b = j.unbind(-2)
        cofactors = torch.stack((b, -a), dim=-2).flip(-1)
        cofactors = torch.stack((cofactors[..., 0], -cofactors[..., 1]), dim=-1)
    else:
        a, b, c = j.unbind(-2)
        cofactors = torch.stack(
            (torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)), dim=-2
        )
    det = (a * cofactors[..., 0, :]).sum(-1)
    valid = (det > 0) & torch.isfinite(det)
    if not bool(valid.all()):
        cell, point = (~valid).nonzero()[0].tolist()
        raise ValueError(
            f"nonpositive or nonfinite element Jacobian determinant in batch cell {cell}, "
            f"quadrature point {point}"
        )
    gradient = (cofactors.transpose(-2, -1) @ deriv) / det[..., None, None]
    return det, gradient


def local_system(
    x: Tensor,
    u: Tensor,
    p: Tensor,
    nu: Tensor | float,
    *,
    force: Tensor | None = None,
    previous: Tensor | None = None,
    dt: Tensor | float | None = None,
    mesh_velocity: Tensor | None = None,
    nquad: int = 3,
    jacobian: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Integrate a batch of cells and optionally their exact Newton blocks.

    For dimension d, x and u have shape (batch, 3**d, d), p has shape
    (batch, 2**d), and the optional vector fields have the same shape as u.
    The viscosity is kinematic, density is one and force is a volume acceleration.
    Backward Euler compares nodal values at fixed reference coordinates. The ALE
    advective velocity is u minus the prescribed mesh velocity. The viscous term
    uses the full gradient and the pressure term is minus pressure times the test
    function divergence. No pressure constraint or Dirichlet elimination occurs here.

    Only sampled Jacobian determinants are tested. Positivity between quadrature
    points must be checked independently on highly curved or moving cells.
    """
    if x.ndim != 3 or x.shape[-1] not in (2, 3) or x.shape[1] != 3 ** x.shape[-1]:
        raise ValueError("expected batched Q2 coordinates for quadrilaterals or hexahedra")
    batch, nodes, dim = x.shape
    if u.shape != x.shape or p.shape != (batch, 2**dim) or not batch:
        raise ValueError("expected compatible Q2 velocity and Q1 corner pressure arrays")
    for v in (previous, mesh_velocity, force):
        if v is not None and v.shape != x.shape:
            raise ValueError("all vector fields must match the Q2 coordinate shape")
    if (previous is None) != (dt is None):
        raise ValueError("backward Euler requires both previous velocity and dt")
    if not isinstance(nquad, int) or not 3 <= nquad <= 8:
        raise ValueError("use 3 to 8 Gauss points per axis")
    weights, phi, deriv, psi = _rule(dim, nquad, x.device, x.dtype)
    det, grad = _pullback(x, deriv)
    w = (det * weights)[..., None]
    # grad[b,q,a,i] = partial_a phi_i. Flatten axes to use batched GEMMs.
    flat = grad.flatten(1, 2)
    du = (flat @ u).reshape(batch, -1, dim, dim)
    advector = phi @ (u if mesh_velocity is None else u - mesh_velocity)
    acceleration = (advector[..., None] * du).sum(2)
    if previous is not None:
        acceleration = acceleration + (phi @ (u - previous)) / dt
    if force is not None:
        acceleration = acceleration - phi @ force
    # G maps pressure coefficients to the momentum test-gradient integral.
    g = grad.permute(0, 2, 3, 1).flatten(1, 2) @ (w * psi)
    du_w = (du * w.unsqueeze(-1)).flatten(1, 2)
    momentum = phi.T @ (w * acceleration) + nu * (flat.transpose(1, 2) @ du_w)
    momentum = momentum.transpose(1, 2).flatten(1) - (g @ p.unsqueeze(-1)).squeeze(-1)
    div = du.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
    continuity = (psi.T @ (w * div)).squeeze(-1)
    residual = torch.cat((momentum, continuity), dim=1)
    if not jacobian:
        return residual, None

    # Identical on the velocity diagonal: diffusion, transport, and optional mass.
    transport = (advector[..., None] * grad).sum(2)
    if previous is not None:
        transport = transport + phi / dt
    weighted = (grad * w.unsqueeze(-1)).flatten(1, 2)
    diagonal = nu * (flat.transpose(1, 2) @ weighted) + phi.T @ (w * transport)
    # Newton term due to the perturbation of the advecting velocity itself.
    # axes: [batch, equation component, unknown component, test node, trial node].
    adv_derivative = du_w.reshape(batch, -1, dim, dim).permute(0, 3, 2, 1)
    coupling = phi.T @ (adv_derivative[..., None] * phi)
    eye = torch.eye(dim, dtype=x.dtype, device=x.device)
    vel = coupling + eye[None, :, :, None, None] * diagonal[:, None, None]
    # Place the component blocks into the final storage without concatenating
    # multiple full matrices (an 89 by 89 block per hexahedron).
    split = nodes * dim
    size = split + 2**dim
    tangent = x.new_empty((batch, size, size))
    tangent[:, :split, :split].view(batch, dim, nodes, dim, nodes).copy_(vel.transpose(2, 3))
    tangent[:, :split, split:] = -g
    tangent[:, split:, :split] = g.transpose(1, 2)
    tangent[:, split:, split:] = 0
    return residual, tangent
