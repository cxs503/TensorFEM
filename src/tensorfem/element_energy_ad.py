"""Element-local energy differentiation for traditional finite elements.

The energy callback is scalar, pure, and operates on one element. The batch
contains independent elements, not a global dense Hessian. No model training.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch.func import grad_and_value, jacfwd, jacrev, vmap

__all__ = ["element_energy_response"]


def element_energy_response(
    energy: Callable[..., torch.Tensor],
    dofs: torch.Tensor,
    *element_fields: torch.Tensor,
    tangent: bool = True,
    mode: str = "reverse",
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return per-element energies, internal forces and consistent tangents.

    ``dofs`` has shape (elements, local_dofs); every field has the same leading
    element dimension. Shared constants belong in the callback closure. The
    callback must be smooth on the evaluated branch and compatible with
    torch.func (no mutation, data-dependent Python branches, or detach).
    ``reverse`` uses reverse-over-reverse; ``forward`` uses forward-over-reverse
    and requires forward AD support for all callback operations. ``chunk_size``
    limits the element batch per transform, not the returned Hessian storage.
    Only conservative energies are covered; history-dependent material residuals
    and nonconservative loads require their own consistent linearization.
    No global assembly, solver, or acceptance policy is changed by this API.
    """
    if dofs.ndim != 2 or min(dofs.shape) < 1 or not dofs.is_floating_point():
        raise ValueError("dofs must be a nonempty floating (elements, local_dofs) tensor")
    if any(f.ndim == 0 or f.shape[0] != dofs.shape[0] or f.device != dofs.device
           for f in element_fields):
        raise ValueError("element fields must share the element dimension and device")
    if mode not in {"reverse", "forward"}:
        raise ValueError("mode must be reverse or forward")
    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    response = grad_and_value(energy, argnums=0)
    axes = (0,) * (1 + len(element_fields))
    if not tangent:
        force, value = vmap(response, in_dims=axes, chunk_size=chunk_size)(
            dofs, *element_fields
        )
        return value, force, None

    def force_with_aux(q, *fields):
        force, value = response(q, *fields)
        return force, (value, force)

    differentiate = jacrev if mode == "reverse" else jacfwd
    local = differentiate(force_with_aux, argnums=0, has_aux=True)
    stiffness, (value, force) = vmap(local, in_dims=axes, chunk_size=chunk_size)(
        dofs, *element_fields
    )
    return value, force, stiffness
