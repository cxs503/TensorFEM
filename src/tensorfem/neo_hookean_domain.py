"""Opt-in rank-one stability diagnostic for logarithmic Neo-Hookean materials."""
import math

import torch


@torch.no_grad()
def neo_hookean_rank_one_margin(F, young, poisson):
    """Return (minimum curvature, a, n) for unit rank-one direction a outer n.

    Supports batched 3D FP32/FP64 deformation gradients. The input domain
    matches the positive-J cutoff of neo_hookean_material_tangent. This is
    a diagnostic, not a differentiable constitutive update or a global
    structural stability test. Near zero, use a scale-aware tolerance and
    higher precision rather than interpreting the floating-point sign alone.
    """
    if F.shape[-2:] != (3, 3) or F.dtype not in (torch.float32, torch.float64):
        raise ValueError("F must end in (3,3) with FP32 or FP64 dtype")
    if not (math.isfinite(young) and young > 0 and -1 < poisson < 0.5):
        raise ValueError("invalid compressible elastic constants")
    if not bool(torch.isfinite(F).all()):
        raise ValueError("nonfinite deformation gradient")
    j = torch.linalg.det(F)
    if not bool(torch.all(torch.isfinite(j) & (j > torch.finfo(F.dtype).eps))):
        raise ValueError("deformation gradient is inverted or singular")
    mu = young / (2 * (1 + poisson))
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    b = mu + lam * (1 - torch.log(j))
    u, s, vh = torch.linalg.svd(F, full_matrices=False)
    if not bool(torch.all(torch.isfinite(s) & (s > 0))):
        raise ValueError("nonfinite or singular SVD")
    correction = torch.minimum(b, torch.zeros_like(b)) / s[..., -1] / s[..., -1]
    margin = mu + correction
    if not bool(torch.isfinite(margin).all() & torch.isfinite(b).all()):
        raise ValueError("nonfinite material stability margin")
    a = torch.where((b < 0)[..., None], u[..., :, -1], u[..., :, 0])
    n = vh[..., -1, :]
    return margin, a, n
