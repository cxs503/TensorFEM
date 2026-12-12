"""Local AD of an existing J2 radial return, in engineering Voigt coordinates."""
from __future__ import annotations

import torch
from torch.func import jacrev, vmap


def j2_ad_tangent(return_map, mat, strain, plastic_strain, alpha):
    """Differentiate stress at fixed committed state; elastic branch at yield.

    return_map is the shared batched 3-D radial-return kernel. It must be
    torch.func-compatible, including a safe derivative at zero trial norm.
    Output order [xx, yy, zz, xy, yz, zx]; engineering shear columns.
    """
    basis = strain.new_tensor([
        [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 1]],
        [[0, .5, 0], [.5, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, .5], [0, .5, 0]],
        [[0, 0, .5], [0, 0, 0], [.5, 0, 0]],
    ])
    def response(dq, e, ep, a):
        trial = e + torch.einsum('k,kij->ij', dq, basis)
        s = return_map(mat, trial[None], ep[None], a[None])[0][0]
        return torch.stack((s[0, 0], s[1, 1], s[2, 2], s[0, 1], s[1, 2], s[2, 0]))

    return vmap(jacrev(response))(strain.new_zeros((strain.shape[0], 6)),
                                   strain, plastic_strain, alpha)
