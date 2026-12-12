"""Shared AT2 Q4 residual and local derivatives, at fixed committed history.

No global dense AD graph. A history-floor tie selects the inactive history
branch, and zero volumetric strain selects the tensile tangent. The history
field is not differentiated through time. CPU FP64 as in phase_field_fracture.
"""
from __future__ import annotations

import math
import torch
from torch.func import jacrev, vmap


def element_response(problem, q, history, b, n, dndx, weight, keep):
    """Return local residual and fields; leading batch axes are independent."""
    e = torch.einsum('...gij,...j->...gi', b, q[..., :8])
    psi_p, psi_m, sig_p, sig_m = problem.split(e)
    dgp = torch.einsum('...gk,...k->...g', n, q[..., 8:])
    grad_d = torch.einsum('...gkb,...k->...gb', dndx, q[..., 8:])
    g = problem.degradation(dgp) * keep
    gp = -2.0 * (1.0 - dgp) * keep
    sig = g[..., None] * sig_p + keep[..., None] * sig_m
    drive = torch.where(psi_p > history, psi_p, history)
    bt_sig = torch.einsum('...gij,...gi->...gj', b, sig)
    bt_sig_p = torch.einsum('...gij,...gi->...gj', b, sig_p)
    ru = torch.einsum('...g,...gj->...j', weight, bt_sig)
    rd = torch.einsum('...g,...gk->...k', weight * keep,
                      (problem.Gc / problem.l) * dgp[..., None] * n
                      + problem.Gc * problem.l * torch.einsum('...gkb,...gb->...gk', dndx, grad_d)
                      + gp[..., None] * drive[..., None] * n)
    return torch.cat((ru, rd), -1), (e, psi_p, psi_m, dgp, grad_d, drive, g, gp, bt_sig_p)


def element_jacobian(problem, q, history, b, n, dndx, weight, keep, *, backend='ad', fd_step=1e-6):
    """Local 12x12 residual Jacobians. FD is a central difference, not AD."""
    def residual(q, history, b, n, dndx, weight, keep):
        return element_response(problem, q, history, b, n, dndx, weight, keep)[0]

    if backend == 'ad':
        return vmap(jacrev(residual))(q, history, b, n, dndx, weight, keep)
    if backend != 'fd' or not math.isfinite(fd_step) or fd_step <= 0:
        raise ValueError('expected ad or fd with a positive finite FD step')
    step = fd_step * q.abs().amax(-1).clamp_min(1.0)
    delta = step[:, None, None] * torch.eye(12, dtype=q.dtype, device=q.device)
    args = tuple(x[:, None] for x in (history, b, n, dndx, weight, keep))
    plus = residual(q[:, None] + delta, *args)
    minus = residual(q[:, None] - delta, *args)
    return ((plus - minus) / (2 * step[:, None, None])).transpose(-1, -2)
