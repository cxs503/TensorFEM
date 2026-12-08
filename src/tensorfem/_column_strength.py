"""Column strength equations shared by hull-girder and grillage models."""
import math


def perry_quadratic_root(sigma_y: float, sigma_e: float, eta: float) -> float:
    """Lower Perry-Robertson root for positive stresses and nonnegative imperfection."""
    # Rationalize the smaller quadratic root. Scaling keeps the stresses
    # dimensionless. The sum of squares resolves nearly coincident roots.
    scale = max(sigma_y, sigma_e)
    y, e = sigma_y/scale, sigma_e/scale
    imperfection = e*eta
    discriminant_root = math.hypot(y-e, math.sqrt(2*(y+e))*math.sqrt(imperfection),
                                   imperfection)
    return min(sigma_y, sigma_e) / (.5*(y + e) + .5*imperfection + .5*discriminant_root)


def johnson_ostenfeld_curve(yield_stress: float, euler_stress: float) -> float:
    """Euler or parabolic limiting stress for positive finite inputs."""
    if euler_stress < 0.5 * yield_stress:
        return euler_stress
    # The stress ratio here is at most two. Form it before scaling by 1/4.
    return yield_stress * (1.0 - 0.25 * (yield_stress / euler_stress))
