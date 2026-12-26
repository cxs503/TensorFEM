"""Independent CPU refinement of an external symmetric, closed airfoil section."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import torch

from tensorfem.flow.airfoil import solve_symmetric_airfoil


def read_profile(raw, tangents=()):
    """Read x and positive half-height y in chord units. Read selected dy/dp columns."""
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if (
        not rows.fieldnames
        or rows.fieldnames[:2] != ["x", "y"]
        or len(set(rows.fieldnames)) != len(rows.fieldnames)
    ):
        raise ValueError("expected CSV header x,y followed by optional auxiliary columns")
    if len(set(tangents)) != len(tangents) or not set(tangents).issubset(rows.fieldnames[2:]):
        raise ValueError("expected unique tangent columns after x,y")
    data = torch.tensor(
        [[float(r[name]) for name in ("x", "y", *tangents)] for r in rows], dtype=torch.float64
    )
    if len(data) < 3 or not torch.isfinite(data).all():
        raise ValueError("need at least three finite sample pairs")
    x, y = data[:, :2].unbind(1)
    if x[0] != 0 or x[-1] != 1 or (x.diff() <= 0).any():
        raise ValueError("x must increase strictly from 0 to 1")
    if y[0] != 0 or y[-1] != 0 or (y[1:-1] <= 0).any() or (y > 0.16).any():
        raise ValueError("a closed, positive profile inside the rotation tube is required")
    if (data[[0, -1], 2:] != 0).any():
        raise ValueError("tangents must preserve the endpoints")
    return x, y, data[:, 2:]


def interpolant(x, y):
    u = x.sqrt()

    def profile(stations):
        q = stations.sqrt()
        i = torch.searchsorted(u, q).clamp(1, len(u) - 1)
        weight = (q - u[i - 1]) / (u[i] - u[i - 1])
        return torch.lerp(y[i - 1], y[i], weight)

    return profile


def wall_area(mesh):
    """Integrate -x dy on the clockwise quadratic boundary by Gauss quadrature."""
    contour = torch.cat((mesh.wall, mesh.wall[:1]))
    nodes = mesh.coordinates.detach()[contour.unfold(0, 3, 2)]
    area = 0.0
    for q in (-(3**-0.5), 3**-0.5):
        basis = nodes.new_tensor([q * (q - 1) / 2, 1 - q * q, q * (q + 1) / 2])
        grad = nodes.new_tensor([q - 0.5, -2 * q, q + 0.5])
        area -= float((nodes[:, :, 0] @ basis) @ (nodes[:, :, 1] @ grad))
    return area


def measure(raw, levels, re=40.0, extent=2.0, tangents=(), check=False):
    import scipy

    if not levels or sorted(set(levels)) != levels:
        raise ValueError("require strictly increasing mesh levels")
    if check and not tangents:
        raise ValueError("select tangent columns to check")
    x, y, variations = read_profile(raw, tangents)
    area = float(2 * torch.trapezoid(y, x))
    y.requires_grad_(bool(tangents))

    def evaluate(ordinates, level):
        return solve_symmetric_airfoil(
            re,
            interpolant(x, ordinates),
            resolution=level,
            extent=extent,
            backend="scipy",
            continuation=(),
            tol=1e-11,
        )

    runs = []
    for level in levels:
        result = evaluate(y, level)
        row = {
            "level": level,
            "elements": len(result.mesh.cells),
            "jacobian_lower_bound": result.mesh.minimum_jacobian_bound,
            "wall_area": wall_area(result.mesh),
            "residual": result.flow.residual,
            "flux_error": float(result.flux_error.detach()),
            "cd": float(result.cd.detach()),
            "cl": float(result.cl.detach()),
        }
        if not (
            row["residual"] <= 1e-11
            and abs(row["flux_error"]) < 1e-8
            and row["cd"] > 0
            and abs(row["cl"]) < 1e-8
            and row["wall_area"] > 0
        ):
            raise RuntimeError(f"steady section diagnostics failed: {row}")
        if tangents:
            (grad,) = torch.autograd.grad(result.cd, y)
            ad = grad @ variations
            if not torch.isfinite(ad).all():
                raise RuntimeError("non-finite drag gradient")
            row["drag_derivatives"] = dict(zip(tangents, ad.tolist(), strict=True))
            if check and not runs:
                # Check the discrete sensitivity to each supplied shape velocity.
                # This does not validate the upstream decoder's own derivatives.
                fd = []
                h = 1e-5
                for vector in variations.T:
                    plus = evaluate(y.detach() + h * vector, level)
                    minus = evaluate(y.detach() - h * vector, level)
                    fd.append((plus.cd - minus.cd) / (2 * h))
                fd = torch.stack(fd)
                torch.testing.assert_close(ad, fd, rtol=1e-5, atol=2e-7)
                row["fd_step"] = h
                row["fd_drag_derivatives"] = dict(zip(tangents, fd.tolist(), strict=True))
                row["max_abs_gradient_gap"] = float((ad - fd).abs().max())
        if runs:
            row["cd_change"] = row["cd"] - runs[-1]["cd"]
        runs.append(row)
    return {
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "area_by_trapezoids": area,
        "interpolation": "linear in sqrt(x), followed by Q2 wall fitting",
        "re": re,
        "extent": extent,
        "angle_rad": 0.0,
        "torch": str(torch.__version__),
        "scipy": scipy.__version__,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--re", type=float, default=40.0)
    parser.add_argument("--extent", type=float, default=2.0)
    parser.add_argument("--tangents", nargs="+", default=[], help="CSV columns of dy/dp")
    parser.add_argument("--check", action="store_true", help="check tangents by FD at first level")
    args = parser.parse_args()
    data = measure(
        args.csv_path.read_bytes(), args.levels, args.re, args.extent, args.tangents, args.check
    )
    print(json.dumps(data, indent=2, allow_nan=False))
