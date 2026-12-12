"""Compressible neo-Hookean stress and consistent material tangent.

Indices of A are (i,J,k,L), i.e. dP_iJ/dF_kL. The analytic backend
uses no automatic differentiation. The AD backend differentiates the same
stress function locally and batches independent material points.
"""
from __future__ import annotations

import torch
from torch.func import jacrev, vmap


def energy_piola_unchecked(F, young, poisson, J=None):
    """Pure constitutive kernel; callers must validate positive det(F)."""
    mu = young / (2 * (1 + poisson))
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    log_j = torch.log(torch.linalg.det(F) if J is None else J)
    inv_t = torch.linalg.inv(F).transpose(-1, -2)
    energy = .5 * mu * ((F * F).sum(dim=(-2, -1)) - 3) - mu * log_j + .5 * lam * log_j**2
    P = mu * (F - inv_t) + lam * log_j[..., None, None] * inv_t
    return energy, P


def neo_hookean_material_tangent(F, young, poisson, *, backend="analytic"):
    """Return dP/dF, with shape (...,3,3,3,3), on the smooth positive-J domain."""
    if F.shape[-2:] != (3, 3) or not F.is_floating_point():
        raise ValueError("F must be a floating tensor ending in (3,3)")
    if not (young > 0 and -1 < poisson < .5):
        raise ValueError("invalid compressible elastic constants")
    j = torch.linalg.det(F)
    if not bool(torch.all(torch.isfinite(j) & (j > torch.finfo(F.dtype).eps))):
        raise ValueError("deformation gradient is inverted or singular")
    if backend == "analytic":
        mu = young / (2 * (1 + poisson))
        lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
        H = torch.linalg.inv(F).transpose(-1, -2)
        eye = torch.eye(3, dtype=F.dtype, device=F.device)
        return (mu * torch.einsum("ik,JL->iJkL", eye, eye)
                + lam * torch.einsum("...iJ,...kL->...iJkL", H, H)
                + (mu - lam * torch.log(j))[..., None, None, None, None]
                * torch.einsum("...iL,...kJ->...iJkL", H, H))
    if backend == "ad_batch":
        def stress(q):
            return energy_piola_unchecked(q, young, poisson)[1]

        a = vmap(jacrev(stress))(F.reshape(-1, 3, 3))
        return a.reshape(*F.shape[:-2], 3, 3, 3, 3)
    raise ValueError("backend must be analytic or ad_batch")
