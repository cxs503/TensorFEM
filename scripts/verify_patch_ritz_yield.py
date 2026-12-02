"""Independent restrained von Karman thin-plate solution for the centred DH36 pressure patch."""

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


class RitzPlate:
    def __init__(self, order, quadrature):
        if order < 1 or quadrature < 4 * order:
            raise ValueError(
                "use positive order and at least four quadrature points per retained mode"
            )
        self.order = order
        z, weights = np.polynomial.legendre.leggauss(quadrature)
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

    def equilibrium(self, pressure):
        modes = self.order**2
        q = np.zeros(3 * modes)
        if pressure == 0.0:
            return q, 0.0
        q[2 * modes :] = pressure * self.load[2 * modes :] / self.bending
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
            residual[2 * modes :] += self.bending * q[2 * modes :]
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
            tangent[2 * modes :, 2 * modes :] += geometric + np.diag(self.bending)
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


def study(order, quadrature, samples):
    if samples < 2:
        raise ValueError("at least two stress sample positions per axis are required")
    plate = RitzPlate(order, quadrature)
    sample_x, sample_y = np.meshgrid(
        np.linspace(0, A / 2, samples), np.linspace(0, B / 2, samples), indexing="ij"
    )
    x, y = sample_x.ravel(), sample_y.ravel()
    observed = basis(x, y, order)
    strength = low_temperature_flow_stress(GRADE, TEMPERATURE_C).yield_stress

    def event(p):
        q, _ = plate.equilibrium(p)
        return surface_peak(observed, q, plate.elasticity)[0] - strength

    pressure = brentq(event, 0.4e6, 1.6e6, xtol=0.05)
    q, residual = plate.equilibrium(pressure)
    peak, position = surface_peak(observed, q, plate.elasticity)
    linear_q = plate.load[2 * order**2 :] / plate.bending
    centre = basis(np.array([A / 2]), np.array([B / 2]), order)[0][0]
    navier = elastic_patch_plate(A, B, T, E_MOD, NU, PATCH, 1.0, terms=2 * order - 1)
    return dict(
        modes_per_axis=order,
        quadrature_per_axis=quadrature,
        quarter_plate_samples_per_axis=samples,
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
    parser.add_argument("--samples", type=int, default=65)
    parser.add_argument("--quadrature-factor", type=int, default=6)
    args = parser.parse_args()
    print(
        json.dumps(
            [study(n, args.quadrature_factor * n, args.samples) for n in args.orders],
            indent=2,
            allow_nan=False,
        )
    )
