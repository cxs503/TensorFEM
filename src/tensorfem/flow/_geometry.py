"""Geometry and input checks shared by the body-fitted planar examples."""

from math import isfinite

import torch


def _scalar(value, device, name):
    if isinstance(value, (bool, complex)) or (
        isinstance(value, torch.Tensor) and (value.is_complex() or value.dtype == torch.bool)
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    v = torch.as_tensor(value, dtype=torch.float64, device=device)
    if v.ndim != 0 or not bool(torch.isfinite(v)):
        raise ValueError(f"{name} must be a finite real scalar")
    return v


@torch.no_grad()
def _jacobian_bound(x: torch.Tensor, cells: torch.Tensor) -> float:
    # The determinant of a tensor-product Q2 chart has bidegree at most
    # (3,3). The minimum Bernstein coefficient bounds it throughout each cell.
    q = x.new_tensor([-1.0, -1.0 / 3, 1.0 / 3, 1.0])
    basis = torch.stack((q * (q - 1) * 0.5, 1 - q * q, q * (q + 1) * 0.5), 1)
    dl = torch.stack((q - 0.5, -2 * q, q + 0.5), 1)
    t = (q + 1) * 0.5
    B = torch.stack(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3), 1)
    # Inverse of the cubic Bernstein collocation matrix at 0,1/3,2/3,1.
    transform = torch.linalg.inv(B)
    nodes = x[cells].reshape(-1, 3, 3, 2)
    dx = torch.einsum("ik,jl,ekld->eijd", basis, dl, nodes)
    dy = torch.einsum("ik,jl,ekld->eijd", dl, basis, nodes)
    det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    coeff = transform @ det @ transform.T
    bound = float(coeff.amin())
    if not isfinite(bound) or bound <= 0:
        raise ValueError(
            "Could not certify positive element Jacobians. Refine or reduce the shape change."
        )
    return bound
