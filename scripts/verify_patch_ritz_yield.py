"""Independent restrained von Karman plate solutions for the centred DH36 pressure patch."""

import argparse
import json

import numpy as np
from scipy.optimize import brentq

if __package__:
    from .gap_pp3_3grid_study import A, B, T, E_MOD, NU, PATCH, GRADE, TEMPERATURE_C
else:
    from gap_pp3_3grid_study import A, B, T, E_MOD, NU, PATCH, GRADE, TEMPERATURE_C
from tensorfem.plate_patch_plastic_limit import elastic_patch_plate, low_temperature_flow_stress


def mode_numbers(order):
    modes = np.arange(1, 2 * order, 2)
    m, n = np.meshgrid(modes, modes, indexing="ij")
    return m.ravel(), n.ravel()


def derivatives(x, y, m, n):
    kx, ky = m * np.pi / A, n * np.pi / B
    sx, cx = np.sin(x[:, None] * kx), np.cos(x[:, None] * kx)
    sy, cy = np.sin(y[:, None] * ky), np.cos(y[:, None] * ky)
    w = sx * sy
    return w, kx * cx * sy, ky * sx * cy, -kx * kx * w, -ky * ky * w, kx * ky * cx * cy


def basis(x, y, order):
    m, n = mode_numbers(order)
    # Reflection about the midlines makes u odd in x and v odd in y.
    ux, uy = derivatives(x, y, m + 1, n)[1:3]
    vx, vy = derivatives(x, y, m, n + 1)[1:3]
    w, wx, wy, wxx, wyy, wxy = derivatives(x, y, m, n)
    return w, (ux, uy, vx, vy), (wx, wy), np.stack((wxx, wyy, 2 * wxy), axis=1)


def kinematics(fields, q):
    _, (ux, uy, vx, vy), (wx, wy), _ = fields
    u, v, w = np.split(q, 3)
    gx, gy = wx @ w, wy @ w
    strain = np.column_stack(
        (ux @ u + 0.5 * gx**2, vy @ v + 0.5 * gy**2, uy @ u + vx @ v + gx * gy)
    )
    return strain, gx, gy


def rotation_basis(x, y, order):
    """Independent rotations, including tangential traces on simply supported edges."""
    m, n = mode_numbers(order)
    kx, ky = m * np.pi / A, n * np.pi / B
    cx, sx = np.cos(x[:, None] * kx), np.sin(x[:, None] * kx)
    cy, sy = np.cos(y[:, None] * ky), np.sin(y[:, None] * ky)
    odd = np.arange(1, 2 * order, 2) * np.pi
    edge_x, edge_y = odd / A, odd / B
    # Constant-in-y and constant-in-x extensions release the tangential rotations.
    bx = np.column_stack((cx * sy, np.cos(x[:, None] * edge_x)))
    by = np.column_stack((sx * cy, np.cos(y[:, None] * edge_y)))
    bx_x = np.column_stack((-kx * sx * sy, -np.sin(x[:, None] * edge_x) * edge_x))
    by_y = np.column_stack((-ky * sx * sy, -np.sin(y[:, None] * edge_y) * edge_y))
    zeros = np.zeros((len(x), order))
    bx_y = np.column_stack((ky * cx * cy, zeros))
    by_x = np.column_stack((kx * cx * cy, zeros))
    curvature = np.zeros((len(x), 3, 2 * bx.shape[1]))
    curvature[:, 0, : bx.shape[1]] = bx_x
    curvature[:, 1, bx.shape[1] :] = by_y
    curvature[:, 2, : bx.shape[1]] = bx_y
    curvature[:, 2, bx.shape[1] :] = by_x
    return bx, by, curvature


class RitzPlate:
    def __init__(self, order, quadrature, plate_theory="kirchhoff", fold_quadrature=False):
        if order < 1 or quadrature < 4 * order:
            raise ValueError(
                "use positive order and at least four quadrature points per retained mode"
            )
        self.order = order
        z, weights = np.polynomial.legendre.leggauss(quadrature)
        if fold_quadrature:
            # Every energy product is even about each midline in this basis.
            # Pair the original Gauss nodes; an odd rule has one unpaired centre.
            pairs = quadrature // 2
            weights = weights[:quadrature - pairs].copy()
            weights[:pairs] *= 2.
            z = z[:len(weights)]
        x, y = np.meshgrid((z + 1) * A / 2, (z + 1) * B / 2, indexing="ij")
        self.weights = (np.outer(weights, weights) * A * B / 4).ravel()
        self.fields = basis(x.ravel(), y.ravel(), order)
        self.elasticity = (
            E_MOD
            / (1 - NU**2)
            * np.array([[1.0, NU, 0.0], [NU, 1.0, 0.0], [0.0, 0.0, (1 - NU) / 2]])
        )
        m, n = mode_numbers(order)
        kx, ky = m * np.pi / A, n * np.pi / B
        # Orthogonality diagonalizes the Kirchhoff bending energy.
        self.bending = E_MOD * T**3 / (12 * (1 - NU**2)) * A * B / 4 * (kx**2 + ky**2) ** 2
        self.bending = np.diag(self.bending)
        self.rotation_map = None
        if plate_theory == "mindlin":
            self.condense_rotations(x.ravel(), y.ravel())
        elif plate_theory != "kirchhoff":
            raise ValueError("unknown plate theory")
        patch_integral = (
            2
            * np.sin(kx * PATCH[0] / 2)
            * np.sin(kx * A / 2)
            / kx
            * 2
            * np.sin(ky * PATCH[1] / 2)
            * np.sin(ky * B / 2)
            / ky
        )
        self.load = np.concatenate((np.zeros(2 * len(kx)), patch_integral))

    def condense_rotations(self, x, y):
        bx, by, curvature = rotation_basis(x, y, self.order)
        wx, wy = self.fields[2]
        shear_weights = self.weights * (5.0 / 6.0) * E_MOD * T / (2 * (1 + NU))
        bend_weights = self.weights * T**3 / 12
        bend = curvature.reshape(-1, curvature.shape[-1])
        stiffness = bend.T @ ((self.elasticity @ curvature) * bend_weights[:, None, None]).reshape(
            bend.shape
        )
        nrot = bx.shape[1]
        stiffness[:nrot, :nrot] += bx.T @ (shear_weights[:, None] * bx)
        stiffness[nrot:, nrot:] += by.T @ (shear_weights[:, None] * by)
        coupling = np.vstack(
            (bx.T @ (shear_weights[:, None] * wx), by.T @ (shear_weights[:, None] * wy))
        )
        self.rotation_map = np.linalg.solve(stiffness, coupling)
        # Assemble the minimized energy directly to avoid cancellation in the Schur complement.
        mapped = curvature @ self.rotation_map
        mapped_flat = mapped.reshape(-1, self.order**2)
        self.bending = mapped_flat.T @ (
            (self.elasticity @ mapped) * bend_weights[:, None, None]
        ).reshape(mapped_flat.shape)
        for mismatch in (wx - bx @ self.rotation_map[:nrot], wy - by @ self.rotation_map[nrot:]):
            self.bending += mismatch.T @ (shear_weights[:, None] * mismatch)

    def observation_fields(self, x, y):
        fields = basis(x, y, self.order)
        if self.rotation_map is None:
            return fields
        return (*fields[:3], rotation_basis(x, y, self.order)[2] @ self.rotation_map)

    def equilibrium(self, pressure):
        modes = self.order**2
        q = np.zeros(3 * modes)
        if pressure == 0.0:
            return q, 0.0
        q[2 * modes :] = np.linalg.solve(self.bending, pressure * self.load[2 * modes :])
        _, (ux, uy, vx, vy), (wx, wy), _ = self.fields
        # Each row stores the three engineering membrane strains and their derivatives.
        deriv = np.zeros((len(self.weights), 3, len(q)))
        deriv[:, 0, :modes], deriv[:, 2, :modes] = ux, uy
        deriv[:, 1, modes : 2 * modes], deriv[:, 2, modes : 2 * modes] = vy, vx
        for _ in range(25):
            strain, gx, gy = kinematics(self.fields, q)
            deriv[:, 0, 2 * modes :] = gx[:, None] * wx
            deriv[:, 1, 2 * modes :] = gy[:, None] * wy
            deriv[:, 2, 2 * modes :] = gx[:, None] * wy + gy[:, None] * wx
            weighted = self.weights[:, None] * T * (strain @ self.elasticity)
            dflat = deriv.reshape(-1, len(q))
            residual = dflat.T @ weighted.ravel() - pressure * self.load
            residual[2 * modes :] += self.bending @ q[2 * modes :]
            residual_ratio = np.linalg.norm(residual) / np.linalg.norm(pressure * self.load)
            if residual_ratio < 1.0e-10:
                return q, float(residual_ratio)
            tangent = dflat.T @ (
                (self.elasticity @ deriv) * (self.weights * T)[:, None, None]
            ).reshape(-1, len(q))
            nx, ny, nxy = weighted.T
            geometric = wx.T @ (nx[:, None] * wx + nxy[:, None] * wy) + wy.T @ (
                nxy[:, None] * wx + ny[:, None] * wy
            )
            tangent[2 * modes :, 2 * modes :] += geometric + self.bending
            q -= np.linalg.solve(tangent, residual)
        raise RuntimeError("Ritz equilibrium did not converge")


def surface_peak(fields, q, elasticity):
    strain, _, _ = kinematics(fields, q)
    curvature = fields[3] @ q[2 * (len(q) // 3) :]
    top_bottom = (
        strain[None, :, :] + np.array([-0.5 * T, 0.5 * T])[:, None, None] * curvature
    ) @ elasticity
    sx, sy, tau = top_bottom.transpose(2, 0, 1)
    mises = np.sqrt(sx * sx - sx * sy + sy * sy + 3 * tau * tau)
    return float(mises.max()), int(np.argmax(mises) % len(strain))


def gauss_positions(span, cells):
    if cells < 1:
        raise ValueError("positive number of shell elements required")
    offsets = 0.5 * (1 + np.array([-1.0, 1.0]) / np.sqrt(3))
    return (span / cells * (np.arange(cells)[:, None] + offsets)).ravel()


def study(order, quadrature, samples, plate_theory="kirchhoff", shell_grid=None, fold_quadrature=False):
    if samples < 2:
        raise ValueError("at least two stress sample positions per axis are required")
    plate = RitzPlate(order, quadrature, plate_theory, fold_quadrature)
    if shell_grid is None:
        xs, ys = np.linspace(0, A / 2, samples), np.linspace(0, B / 2, samples)
        observation = {"quarter_plate_samples_per_axis": samples}
    else:
        nx, ny = shell_grid
        xs, ys = gauss_positions(A, nx), gauss_positions(B, ny)
        observation = {"shell_gauss_grid": [nx, ny]}
    sample_x, sample_y = np.meshgrid(xs, ys, indexing="ij")
    x, y = sample_x.ravel(), sample_y.ravel()
    observed = plate.observation_fields(x, y)
    strength = low_temperature_flow_stress(GRADE, TEMPERATURE_C).yield_stress

    def event(p):
        q, _ = plate.equilibrium(p)
        return surface_peak(observed, q, plate.elasticity)[0] - strength

    pressure = brentq(event, 0.4e6, 1.6e6, xtol=0.05)
    q, residual = plate.equilibrium(pressure)
    peak, position = surface_peak(observed, q, plate.elasticity)
    linear_q = np.linalg.solve(plate.bending, plate.load[2 * order**2 :])
    centre = basis(np.array([A / 2]), np.array([B / 2]), order)[0][0]
    navier = elastic_patch_plate(A, B, T, E_MOD, NU, PATCH, 1.0, terms=2 * order - 1)
    return dict(
        plate_theory=plate_theory,
        modes_per_axis=order,
        quadrature_per_axis=quadrature,
        **observation,
        **({"integration_points": len(plate.weights), "fold_quadrature": True} if fold_quadrature else {}),
        surface_yield_Pa=pressure,
        strength_Pa=strength,
        computed_mises_Pa=peak,
        peak_xy_m=[x[position], y[position]],
        relative_equilibrium_residual=residual,
        centre_displacement_m=float(centre @ q[2 * order**2 :]),
        linear_centre_compliance_m_Pa=float(centre @ linear_q),
        navier_compliance_m_Pa=navier["deflection"][0],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--fold-quadrature", action="store_true",
                        help="pair reflected Gauss nodes in the symmetric centred-patch basis")
    parser.add_argument("--samples", type=int, default=65)
    parser.add_argument("--quadrature-factor", type=int, default=6)
    parser.add_argument("--plate-theory", choices=["kirchhoff", "mindlin"], default="kirchhoff")
    parser.add_argument(
        "--shell-gauss-grid",
        nargs=2,
        type=int,
        metavar=("NX", "NY"),
        help="sample surface stress at four in-plane Gauss points of each shell element",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            [
                study(
                    n,
                    args.quadrature_factor * n,
                    args.samples,
                    args.plate_theory,
                    args.shell_gauss_grid,
                    args.fold_quadrature,
                )
                for n in args.orders
            ],
            indent=2,
            allow_nan=False,
        )
    )
