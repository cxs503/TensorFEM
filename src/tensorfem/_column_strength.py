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
