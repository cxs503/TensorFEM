"""Structured, body-fitted Q2 meshes with device-local, differentiable geometry."""

from dataclasses import dataclass
from math import pi
from typing import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class BoxMesh:
    """Q2 nodes and volume cells, with boolean face masks indexed by node and axis."""

    coordinates: Tensor
    cells: Tensor
    lower: Tensor
    upper: Tensor

    @property
    def boundary(self) -> Tensor:
        """Boolean mask selecting every exterior node once."""
        return (self.lower | self.upper).any(dim=1)


@dataclass(frozen=True)
class PipeMesh:
    """Q2 hexahedra aligned with +z. Wall nodes include both end rims."""

    coordinates: Tensor
    cells: Tensor
    inlet: Tensor
    outlet: Tensor
    wall: Tensor


def _size(values, device):
    if isinstance(values, Tensor):
        dims = values.to(device=device, dtype=torch.float64)
    else:
        if device is None:
            device = next((v.device for v in values if isinstance(v, Tensor)), "cpu")
        lengths = [torch.as_tensor(v, device=device, dtype=torch.float64) for v in values]
        if not lengths or any(v.ndim != 0 for v in lengths):
            raise ValueError("each physical length must be a scalar")
        dims = torch.stack(lengths)
    if dims.ndim != 1 or not bool((torch.isfinite(dims) & (dims > 0)).all()):
        raise ValueError("each physical length must be a finite positive scalar")
    return dims


def _valid_count(n: int) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n > 0


def _tensor_grid(sizes, device):
    # Cartesian product enumerates the last axis fastest. Reverse twice for x-fastest.
    ranges = [torch.arange(n, device=device) for n in reversed(sizes)]
    return torch.cartesian_prod(*ranges).flip(1)


def box_mesh(
    counts: Sequence[int],
    lengths: Sequence[float | Tensor] | Tensor | None = None,
    *,
    device: str | torch.device | None = None,
) -> BoxMesh:
    """Origin-based rectangle or brick with positive cell counts in (x, y[, z]).

    Q2 nodes lie at half-cell intervals. Both global node IDs and local node
    numbers vary fastest in x. Every Q1 corner has even indices in all axes.
    The lengths default to one and may carry gradients. Face masks are based
    on integer topology, so changing a length preserves the constrained set.
    """
    dim = len(counts)
    if dim not in (2, 3) or not all(map(_valid_count, counts)):
        raise ValueError("need two or three positive integer element counts")
    size = _size((1.0,) * dim if lengths is None else lengths, device)
    if size.numel() != dim:
        raise ValueError("provide one physical length per axis")
    steps = tuple(2 * n for n in counts)
    nodes = _tensor_grid(tuple(s + 1 for s in steps), size.device)
    end = nodes.new_tensor(steps)
    coords = (nodes / end.to(size.dtype)) * size
    # Index of a point (i,j,k) is i + Nx*j + Nx*Ny*k.
    stride = nodes.new_tensor((1, steps[0] + 1, (steps[0] + 1) * (steps[1] + 1))[:dim])
    first = (_tensor_grid(counts, size.device) * (2 * stride)).sum(dim=1)
    local = (_tensor_grid((3,) * dim, size.device) * stride).sum(dim=1)
    return BoxMesh(coords, first[:, None] + local, nodes == 0, nodes == end)


def pipe_mesh(
    n: int,
    axial: int,
    *,
    radius: float | Tensor = 1.0,
    length: float | Tensor = 2.0,
    device: str | torch.device | None = None,
) -> PipeMesh:
    """Extrude a five-block disk into a pipe with 5*n**2*axial hexahedra.

    A square core of half-width 0.45 R avoids a polar singularity. The surrounding
    four sectors share all nodes at the seams. Their outer edges interpolate
    circular arcs through three points, so the wall converges to a circle under
    refinement. Geometry changes with radius and length at fixed connectivity.
    """
    if not (_valid_count(n) and _valid_count(axial)):
        raise ValueError("pipe counts must be positive integers")
    size = _size((radius, length), device)
    radius_t, length_t = size.unbind()
    device = size.device
    m = 2 * n
    side = m + 1
    core = box_mesh((n, n), device=device)
    core_xy = 0.9 * (core.coordinates - 0.5)
    j = torch.arange(m, device=device)
    # Counterclockwise around the square starting from the bottom right vertex.
    seam = torch.cat((j * side + m, m * side + (m - j), (m - j) * side, j))
    ray = torch.arange(4 * m, device=device)
    angle = (pi / (2 * m)) * ray.to(size.dtype) - pi / 4
    circle = torch.stack((angle.cos(), angle.sin()), dim=1)
    t = (j.to(size.dtype) + 1)[:, None, None] / m
    ring = core_xy[seam] * (1 - t) + circle * t
    xy = torch.cat((core_xy, ring.flatten(0, 1))) * radius_t
    ids = torch.arange(m * 4 * m, device=device).view(m, 4 * m) + len(core_xy)
    levels = torch.cat((seam[None, :], ids))
    bases = 2 * _tensor_grid((n, 4 * n), device)
    radial, angular = (bases[:, None, :] + _tensor_grid((3, 3), device)).unbind(-1)
    ring_cells = levels[radial, angular % (4 * m)]
    section = torch.cat((core.cells, ring_cells))
    z_index = torch.arange(2 * axial + 1, device=device)
    z = length_t * z_index.to(size.dtype) / (2 * axial)
    coords = torch.cat(
        (xy.expand(len(z), -1, -1), z[:, None, None].expand(-1, len(xy), -1)), dim=2
    ).flatten(0, 1)
    planes = z_index.unfold(0, 3, 2)
    cells = (section[None, :, None, :] + len(xy) * planes[:, None, :, None]).reshape(-1, 27)
    wall = torch.arange(len(xy), device=device) >= len(xy) - 4 * m
    return PipeMesh(
        coords,
        cells,
        (z_index == 0).repeat_interleave(len(xy)),
        (z_index == 2 * axial).repeat_interleave(len(xy)),
        wall.repeat(len(z)),
    )
