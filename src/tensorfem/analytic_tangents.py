"""Hand-derived consistent tangents for matched AD verification (no autograd calls)."""
from __future__ import annotations

import torch


def corotational_beam_response(q, nodes, ea, ei, l0):
    """Batched 2D beam gradient/Hessian on the smooth atan2 branch.

    q: (...,6), nodes: (...,4), l0: (...,). Formula matches
    beam_large_deflection._element_scalar_energy. No AD is required.
    """
    dx = nodes[..., 2] - nodes[..., 0] + q[..., 3] - q[..., 0]
    dy = nodes[..., 3] - nodes[..., 1] + q[..., 4] - q[..., 1]
    d = torch.stack((dx, dy), dim=-1)
    l = torch.linalg.vector_norm(d, dim=-1)
    if bool(torch.any(l <= torch.finfo(q.dtype).eps)):
        raise ValueError("collapsed beam chord")
    n = d / l[..., None]
    phi = torch.atan2(dy, dx)
    t = torch.stack((q[..., 2] - phi, q[..., 5] - phi), dim=-1)
    p = torch.stack((-dy, dx), dim=-1) / l[..., None].square()
    hp = torch.stack((2*dx*dy, dy.square()-dx.square(),
                      dy.square()-dx.square(), -2*dx*dy), dim=-1)
    hp = hp.reshape(*l.shape, 2, 2) / l[..., None, None].pow(4)
    hl = (torch.eye(2, dtype=q.dtype, device=q.device) - n[..., :, None]*n[..., None, :]) / l[..., None, None]
    # z=(dx,dy,theta1,theta2), t=(theta1-phi, theta2-phi).
    D = torch.cat((-p[..., None, :].expand(*l.shape, 2, 2),
                   torch.eye(2, dtype=q.dtype, device=q.device).expand(*l.shape, 2, 2)), dim=-1)
    H = q.new_tensor([[2., 1.], [1., 2.]])
    c = 2*ei/l0
    b = (H @ t[..., None]).squeeze(-1)
    g = c[..., None] * (D.transpose(-1, -2) @ b[..., None]).squeeze(-1)
    g[..., :2] += (ea/l0*(l-l0))[..., None]*n
    K = c[..., None, None] * (D.transpose(-1, -2) @ H @ D)
    K[..., :2, :2] += ((ea/l0)[..., None, None]*(n[..., :, None]*n[..., None, :] + (l-l0)[..., None, None]*hl)
                         - (3*c*t.sum(-1))[..., None, None]*hp)
    B = q.new_tensor([[-1,0,0,1,0,0], [0,-1,0,0,1,0],
                      [0,0,1,0,0,0], [0,0,0,0,0,1]])
    energy = .5*ea/l0*(l-l0).square()+.5*c*(t*b).sum(-1)
    return energy, (B.T @ g[..., None]).squeeze(-1), B.T @ K @ B


def neo_hookean_tet4_tangent(F, gradients, volume, young, poisson):
    """Hand-coded TL TET4 consistent tangent, for J>0 and fixed reference gradients.

    A_iJkL = mu delta_ik delta_JL + lambda G_iJ G_kL
              + (mu-lambda log(J)) G_iL G_kJ, G=F^{-T}.
    Returns (12,12), node-major DOF ordering. Does not call AD.
    """
    J = torch.linalg.det(F)
    if bool(J <= torch.finfo(F.dtype).eps):
        raise ValueError("deformation gradient is inverted or singular")
    mu = young/(2*(1+poisson))
    lam = young*poisson/((1+poisson)*(1-2*poisson))
    G = torch.linalg.inv(F).T
    I = torch.eye(3, dtype=F.dtype, device=F.device)
    A = (mu*torch.einsum('ik,JL->iJkL', I, I)
         +lam*torch.einsum('iJ,kL->iJkL', G, G)
         +(mu-lam*torch.log(J))*torch.einsum('iL,kJ->iJkL', G, G))
    return (volume*torch.einsum('aJ,iJkL,bL->aibk', gradients,A,gradients)).reshape(12,12)
