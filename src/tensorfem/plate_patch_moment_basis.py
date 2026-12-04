"""Statically admissible Johansen plate moments for a central pressure patch."""
from itertools import product
import math

import numpy as np

from .plate_patch_plastic_limit import plastic_moment


def _moment_controls(a, b, u, v, cores):
    """Tensor quadratic Bernstein coefficients of the moments per load amplitude."""
    # Map values at the start, midpoint and end to Bernstein coefficients.
    transform = np.array([[1.,0.,0.],[-.5,2.,-.5],[0.,0.,1.]])
    xs = sorted({0., a/2, u/2, *(sx for sx, _ in cores)})
    ys = sorted({0., b/2, v/2, *(sy for _, sy in cores)})
    controls = []

    def strip(x, span, half_patch):
        return np.where(x <= half_patch, x*x/2 - half_patch*(span-half_patch/2),
                        half_patch*(x-span))

    def rounded(x, span, core):
        return np.where(x < core, span-core/2-x*x/(2*core), span-x)

    for (x0,x1), (y0,y1) in product(zip(xs,xs[1:]),zip(ys,ys[1:])):
        x, y = np.meshgrid(np.linspace(x0,x1,3), np.linspace(y0,y1,3), indexing="ij")
        values = np.zeros((3,3,3,3+len(cores)))
        # First three columns carry unit patch pressures independently.
        values[:,:,2,0] = np.minimum(x,u/2)*np.minimum(y,v/2)/2
        values[:,:,0,1] = strip(x,a/2,u/2)*(y1 <= v/2)
        values[:,:,1,2] = strip(y,b/2,v/2)*(x1 <= u/2)
        # Each remaining column is the rotated Hessian of a C1 product potential.
        for col, (sx,sy) in enumerate(cores,3):
            values[:,:,0,col] = -rounded(x,a/2,sx)/sy*(y1 <= sy)
            values[:,:,1,col] = -rounded(y,b/2,sy)/sx*(x1 <= sx)
            values[:,:,2,col] = -np.minimum(x/sx,1.)*np.minimum(y/sy,1.)
        coeff = np.einsum("ij,jkab,lk->ilab", transform, values, transform)
        controls.append(coeff.reshape(9,3,-1))
    return np.concatenate(controls)


def static_patch_moment_basis(a, b, thickness, yield_stress, patch, *, include_plate_scale=False,
                              refine_directions=False):
    """Certify a collapse-pressure lower bound using stripes, twist and equilibrated potentials.

    The plate is simply supported on all sides with corners held down. All
    lengths are metres and stresses are pascals. Airy amplitudes have units
    of pressure times length squared. Each core is specified by half-widths.
    Include the plate half-span and a width midway from the patch edge to redistribute moments outside
    a local pressure patch. The default uses only patch-scale cores.
    With refine_directions, add violated principal directions until the yield
    overshoot is at most one part per million before final rescaling.
    """
    from scipy.optimize import linprog

    u, v = patch
    if not all(math.isfinite(z) and z > 0 for z in (a,b,thickness,yield_stress,u,v)) or u>a or v>b:
        raise ValueError("expected positive plate dimensions and a patch within the plate")
    mp = plastic_moment(thickness, yield_stress)
    widths_x = [u*f/2 for f in (.4, .7, 1.)]
    widths_y = [v*f/2 for f in (.4, .7, 1.)]
    if include_plate_scale:
        if u < a:
            widths_x.extend(((u+a)/4, a/2))
        if v < b:
            widths_y.extend(((v+b)/4, b/2))
    cores = list(product(widths_x, widths_y))
    controls = _moment_controls(a,b,u,v,cores)
    angles = np.pi*np.arange(48)/48
    directions = np.stack([np.cos(angles)**2, np.sin(angles)**2, np.sin(2*angles)],axis=1)
    projected = (directions @ controls).reshape(-1,3+len(cores))
    matrix = np.concatenate([projected, -projected])
    for iteration in range(50):
        fit = linprog([-1.]*3+[0.]*len(cores), A_ub=matrix, b_ub=np.ones(len(matrix)),
                      bounds=[(0., None)]*3+[(None,None)]*len(cores), method="highs")
        if not fit.success:
            raise RuntimeError(f"static moment optimization failed: {fit.message}")
        xx, yy, xy = (controls @ fit.x).T
        # Convex combinations of the certified Bernstein tensors satisfy yield.
        radius = np.hypot(xx-yy, 2*xy)
        norm = (np.abs(xx+yy) + radius)/2
        peak = float(norm.max())
        if not math.isfinite(peak) or peak <= 0:
            raise ArithmeticError("invalid principal-moment certificate")
        if not refine_directions or peak <= 1. + 1.e-6:
            break
        active = norm > 1. + 1.e-6
        # atan2 gives the major principal axis. A negative trace selects
        # the minor axis and the opposite sign of the yield inequality.
        angle = np.arctan2(2*xy[active], (xx-yy)[active])/2
        negative = (xx+yy)[active] < 0.
        angle[negative] += np.pi/2
        axis = np.column_stack((np.cos(angle)**2, np.sin(angle)**2, np.sin(2*angle)))
        axis[negative] *= -1.
        cuts = np.einsum("ij,ijk->ik", axis, controls[active])
        matrix = np.concatenate((matrix, np.unique(cuts, axis=0)))
    else:
        raise RuntimeError("principal-direction refinement did not reach the yield tolerance")
    amplitudes = fit.x*(mp/peak)
    return dict(pressure_Pa=float(sum(amplitudes[:3])),
                twist_pressure_Pa=float(amplitudes[0]), x_strip_pressure_Pa=float(amplitudes[1]),
                y_strip_pressure_Pa=float(amplitudes[2]), core_halfwidths_m=cores,
                airy_amplitudes_N=amplitudes[3:].tolist(), direction_fit_peak=peak,
                control_tensors=len(controls),
                **({"direction_refinements": iteration} if refine_directions else {}))
