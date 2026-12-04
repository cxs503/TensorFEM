"""Statically admissible Johansen plate moments for a central pressure patch."""
from itertools import product
import math

import numpy as np

from .plate_patch_plastic_limit import plastic_moment


def _moment_controls(a, b, u, v, cores, subpatches=(), *, bisect=False, normal_redistribution=False):
    """Tensor quadratic Bernstein coefficients of the moments per load amplitude."""
    # Map values at the start, midpoint and end to Bernstein coefficients.
    transform = np.array([[1.,0.,0.],[-.5,2.,-.5],[0.,0.,1.]])
    xs = sorted({0., a/2, u/2, *(sx for sx, _ in cores), *(w/2 for w, _ in subpatches)})
    ys = sorted({0., b/2, v/2, *(sy for _, sy in cores), *(h/2 for _, h in subpatches)})
    if bisect:
        # The polynomial pieces and amplitudes are unchanged. Re-express each
        # piece on four smaller rectangles before bounding its spectral radius.
        xs = sorted(xs + [(left+right)/2 for left,right in zip(xs,xs[1:])])
        ys = sorted(ys + [(left+right)/2 for left,right in zip(ys,ys[1:])])
    controls = []

    def strip(x, span, half_patch):
        return np.where(x <= half_patch, x*x/2 - half_patch*(span-half_patch/2),
                        half_patch*(x-span))

    def rounded(x, span, core):
        return np.where(x < core, span-core/2-x*x/(2*core), span-x)

    for (x0,x1), (y0,y1) in product(zip(xs,xs[1:]),zip(ys,ys[1:])):
        x, y = np.meshgrid(np.linspace(x0,x1,3), np.linspace(y0,y1,3), indexing="ij")
        values = np.zeros((3,3,3,3+len(cores)+2*len(subpatches)))
        # First three columns carry unit patch pressures independently.
        values[:,:,2,0] = np.minimum(x,u/2)*np.minimum(y,v/2)/2
        values[:,:,0,1] = strip(x,a/2,u/2)*(y1 <= v/2)
        values[:,:,1,2] = strip(y,b/2,v/2)*(x1 <= u/2)
        # Rotated Hessians of C1 product potentials carry no additional load.
        for col, (sx,sy) in enumerate(cores,3):
            values[:,:,0,col] = -rounded(x,a/2,sx)/sy*(y1 <= sy)
            values[:,:,1,col] = -rounded(y,b/2,sy)/sx*(x1 <= sx)
            values[:,:,2,col] = -np.minimum(x/sx,1.)*np.minimum(y/sy,1.)
        for i, (width,height) in enumerate(subpatches):
            # Either strip and the twisting field carry the same unit patch
            # pressure, so their difference adds zero external work.
            col = 3+len(cores)+2*i
            values[:,:,0,col] = strip(x,a/2,width/2)*(y1 <= height/2)
            values[:,:,1,col+1] = strip(y,b/2,height/2)*(x1 <= width/2)
            twist = np.minimum(x,width/2)*np.minimum(y,height/2)/2
            values[:,:,2,col:col+2] = -twist[:,:,None]
        if normal_redistribution:
            # For F=f(x)g(y), adding (F_yy,-F_xx,0) to (Mxx,Myy,Mxy)
            # gives div div M = F_xxyy - F_yyxx = 0. Both supported
            # normal moments vanish because f and g vanish at their ends.
            extra = values[:,:,:,3:3+len(cores)].copy()
            extra[:,:,1,:] *= -1.
            extra[:,:,2,:] = 0.
            values = np.concatenate((values, extra), axis=-1)
        coeff = np.einsum("ij,jkab,lk->ilab", transform, values, transform)
        controls.append(coeff.reshape(9,3,-1))
    return np.concatenate(controls)


def _principal_cuts(controls, xx, yy, xy):
    """Supporting inequalities for the signed largest-magnitude eigenvalues."""
    angle = .5 * np.arctan2(2*xy, xx-yy)
    negative = (xx+yy) < 0.
    angle[negative] += np.pi/2
    axis = np.column_stack((np.cos(angle)**2, np.sin(angle)**2, np.sin(2*angle)))
    axis[negative] *= -1.
    return np.unique(np.einsum("ij,ijk->ik", axis, controls), axis=0)


def _seed_coefficients(field, cores, subpatches, signed_load_components, normal_redistribution):
    """Read the physical amplitudes only after checking their basis and shapes."""
    seed_cores = list(map(tuple, field["core_halfwidths_m"]))
    seed_rectangles = list(map(tuple, field.get("redistribution_patches_m", ())))
    if not seed_cores or seed_cores != list(map(tuple, cores[:len(seed_cores)])) or (
            seed_rectangles != list(map(tuple, subpatches[:len(seed_rectangles)]))):
        raise ValueError("initial field must use the same potential cores and redistribution rectangles")
    loads = np.array([field[k] for k in ("twist_pressure_Pa","x_strip_pressure_Pa","y_strip_pressure_Pa")])
    airy = np.asarray(field["airy_amplitudes_N"])
    strip = np.asarray(field.get("strip_minus_twist_Pa", ()))
    if loads.shape != (3,) or airy.shape != (len(seed_cores),) or (
            strip.shape != (len(seed_rectangles), 2) and not (not seed_rectangles and strip.shape == (0,))):
        raise ValueError("initial field has the wrong number of amplitudes")
    values = np.concatenate((loads, airy, np.zeros(len(cores)-len(seed_cores)),
                             strip.ravel(), np.zeros(2*(len(subpatches)-len(seed_rectangles))))).astype(float)
    if "normal_redistribution_N" in field:
        extra = np.asarray(field["normal_redistribution_N"], dtype=float)
        if not normal_redistribution or extra.shape != (len(seed_cores),):
            raise ValueError("incompatible initial normal redistribution modes")
    else:
        extra = np.zeros(len(seed_cores))
    if normal_redistribution:
        values = np.concatenate((values, extra, np.zeros(len(cores)-len(seed_cores))))
    if not np.isfinite(values).all() or not loads.sum() > 0.:
        raise ValueError("initial field needs finite amplitudes and positive total pressure")
    if not signed_load_components and np.any(loads < 0.):
        raise ValueError("initial field needs nonnegative pressure components for this fit")
    return values


def static_patch_moment_basis(a, b, thickness, yield_stress, patch, *, include_plate_scale=False,
                              refine_directions=False, redistribution_patches=(), certified_fit_budget=None,
                              initial_directions=48, relative_fit_tolerance=None, bisect_control_patches=False,
                              initial_field=None, additional_core_halfwidths=(), signed_load_components=False, normal_redistribution=False,
                              cross_core_extents=False):
    """Certify a collapse-pressure lower bound using stripes, twist and equilibrated potentials.

    The plate is simply supported on all sides with corners held down. All
    lengths are metres and stresses are pascals. Airy amplitudes have units
    of pressure times length squared. Each core is specified by half-widths.
    Include the plate half-span and a width midway from the patch edge to redistribute moments outside
    a local pressure patch. The default uses only patch-scale cores.
    With refine_directions, add violated principal directions until the yield
    overshoot is at most one part per million before final rescaling.
    Each (width, height) in redistribution_patches adds two self-equilibrated
    strip-minus-twist fields over a centered rectangle (dimensions in metres).
    With a certified_fit_budget, return the best exactly rescaled feasible
    result encountered in at most that many fits. initial_directions selects
    the number of evenly spaced initial axes over a half-turn. With a budget,
    relative_fit_tolerance may end the search when the best rescaled pressure
    is within that fraction of the current directional LP objective. This
    measures numerical optimization of this Bernstein basis only. With
    bisect_control_patches, impose yield on the Bernstein controls of the
    four equal subrectangles of each polynomial piece. A budgeted fit can
    start from a prior returned field in the same basis. Re-evaluate its
    tensors on the current controls, rescale it to the current yield moment
    and initialize the LP with its supporting principal directions. A
    selected_fit of -1 denotes the recertified initial field.
    additional_core_halfwidths appends equilibrated product potentials with
    the supplied (x,y) half-widths in metres. cross_core_extents appends any
    missing width/height pairings without reordering the existing modes.
    Prior fields may omit trailing
    cores or trailing redistribution rectangles, whose seed amplitudes are then zero. With signed_load_components
    the twist and two strip pressures can offset each other on the same
    loaded rectangle. Their sum is the applied pressure. With normal_redistribution
    each product potential F may also shift the normal moments by
    (F_yy, -F_xx) without changing the twisting moment or applied load.
    """
    from scipy.optimize import linprog

    if certified_fit_budget is not None and (not refine_directions or
            type(certified_fit_budget) is not int or certified_fit_budget < 1):
        raise ValueError("a certified fit budget needs principal refinement and a positive integer")

    if relative_fit_tolerance is not None and (
            certified_fit_budget is None or not math.isfinite(relative_fit_tolerance)
            or not 0 < relative_fit_tolerance < 1):
        raise ValueError("relative fit tolerance must lie between zero and one and needs a fit budget")

    if type(initial_directions) is not int or initial_directions < 3:
        raise ValueError("at least three initial principal directions are needed")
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
    for sx,sy in additional_core_halfwidths:
        if not (0. < sx <= a/2 and 0. < sy <= b/2):
            raise ValueError("additional core half-widths must be positive and within the plate")
        if (sx,sy) not in cores:
            cores.append((sx,sy))
    if cross_core_extents:
        widths = {x for x, _ in cores}
        heights = {y for _, y in cores}
        cores.extend(sorted(set(product(widths, heights)) - set(cores)))
    subpatches = list(redistribution_patches)
    for width,height in subpatches:
        if not (0 < width <= a and 0 < height <= b):
            raise ValueError("redistribution rectangles must fit within the plate")
    controls = _moment_controls(a,b,u,v,cores,subpatches,bisect=bisect_control_patches,
                                normal_redistribution=normal_redistribution)
    free_modes = controls.shape[-1]-3
    angles = np.pi*np.arange(initial_directions)/initial_directions
    directions = np.stack([np.cos(angles)**2, np.sin(angles)**2, np.sin(2*angles)],axis=1)
    projected = (directions @ controls).reshape(-1,3+free_modes)
    matrix = np.concatenate([projected, -projected])
    # A budgeted search may stop at any iteration: rescaling by the exact
    # Bernstein spectral radius certifies each candidate independently.
    best_pressure = -np.inf
    if initial_field is not None:
        if certified_fit_budget is None:
            raise ValueError("using an initial field requires a certified fit budget")
        seed = _seed_coefficients(initial_field, cores, subpatches, signed_load_components, normal_redistribution) / mp
        xx, yy, xy = (controls @ seed).T
        norm = (np.abs(xx+yy) + np.hypot(xx-yy, 2*xy))/2
        peak = float(norm.max())
        if not math.isfinite(peak) or peak <= 0.:
            raise ValueError("initial field has no finite positive principal-moment radius")
        seed_pressure = float(seed[:3].sum() * mp / peak)
        best_pressure = seed_pressure
        best_fit = seed, peak, -1
        occupied = norm > 0.
        seed_cuts = _principal_cuts(controls[occupied], xx[occupied], yy[occupied], xy[occupied])
        matrix = np.concatenate((matrix, seed_cuts))
    load_bound = (None, None) if signed_load_components else (0., None)
    for iteration in range(certified_fit_budget or 50):
        objective = [-1.]*3 + [0.]*free_modes
        constraints = dict(A_ub=matrix, b_ub=np.ones(len(matrix)),
                           bounds=[load_bound]*3 + [(None,None)]*free_modes)
        fit = linprog(objective, **constraints, method="highs")
        # Large crossed-patch bases can stall the default dual simplex solve.
        # Retry the same relaxation using the interior-point algorithm.
        if fit.status == 4:
            fit = linprog(objective, **constraints, method="highs-ipm")
        if not fit.success:
            raise RuntimeError(f"static moment optimization failed: {fit.message}")
        xx, yy, xy = (controls @ fit.x).T
        # Convex combinations of the certified Bernstein tensors satisfy yield.
        radius = np.hypot(xx-yy, 2*xy)
        norm = (np.abs(xx+yy) + radius)/2
        peak = float(norm.max())
        if not math.isfinite(peak) or peak <= 0:
            raise ArithmeticError("invalid principal-moment certificate")
        if certified_fit_budget is not None:
            certified_pressure = float(fit.x[:3].sum() * mp / peak)
            if certified_pressure > best_pressure:
                best_pressure = certified_pressure
                best_fit = fit.x.copy(), peak, iteration
            if relative_fit_tolerance is not None:
                relaxed_pressure = float(-fit.fun * mp)
                if relaxed_pressure <= 0 or best_pressure > relaxed_pressure*(1+1e-7):
                    raise ArithmeticError("directional LP objective inconsistent with feasible pressure")
                relative_fit_gap = max(0., 1-best_pressure/relaxed_pressure)
                if relative_fit_gap <= relative_fit_tolerance:
                    break
            if iteration + 1 == certified_fit_budget:
                break
        if not refine_directions or peak <= 1. + 1.e-6:
            break
        active = norm > 1. + 1.e-6
        cuts = _principal_cuts(controls[active], xx[active], yy[active], xy[active])
        matrix = np.concatenate((matrix, cuts))
    else:
        raise RuntimeError("principal-direction refinement did not reach the yield tolerance")
    coefficients = fit.x
    if certified_fit_budget is not None:
        coefficients, peak, selected_iteration = best_fit
    amplitudes = coefficients*(mp/peak)
    return dict(pressure_Pa=float(sum(amplitudes[:3])),
                twist_pressure_Pa=float(amplitudes[0]), x_strip_pressure_Pa=float(amplitudes[1]),
                y_strip_pressure_Pa=float(amplitudes[2]), core_halfwidths_m=cores,
                airy_amplitudes_N=amplitudes[3:3+len(cores)].tolist(), direction_fit_peak=peak,
                control_tensors=len(controls),
                **({"initial_field_pressure_Pa": seed_pressure, "initial_field_cuts": len(seed_cuts)}
                   if initial_field is not None else {}),
                **({"normal_redistribution_N": amplitudes[-len(cores):].tolist()} if normal_redistribution else {}),
                **({"signed_load_components": True} if signed_load_components else {}),
                **({"bisected_control_patches": True} if bisect_control_patches else {}),
                **({"relative_fit_tolerance": relative_fit_tolerance,
                    "directional_lp_objective_Pa": relaxed_pressure, "relative_fit_gap": relative_fit_gap,
                    "fit_tolerance_met": relative_fit_gap <= relative_fit_tolerance}
                   if relative_fit_tolerance is not None else {}),
                **({"redistribution_patches_m":subpatches,
                    "strip_minus_twist_Pa":amplitudes[3+len(cores):3+len(cores)+2*len(subpatches)].reshape(-1,2).tolist()}
                   if subpatches else {}),
                **({"initial_directions": initial_directions,
                    "initial_yield_inequalities": 2*initial_directions*len(controls)}
                   if initial_directions != 48 else {}),
                **({"certified_fit_budget": certified_fit_budget, "selected_fit": selected_iteration}
                   if certified_fit_budget is not None else {}),
                **({"direction_refinements": iteration} if refine_directions else {}))


def fixed_field_pressure_interval(a, b, thickness, yield_stress, patch, field, *, tolerance=1e-8,
                                  max_subdivisions=4096):
    """Bracket the collapse pressure attainable by proportional scaling of one field.

    Bernstein control tensors bound the principal-moment radius on each smooth
    polynomial piece by convexity. Corner values provide attained one-sided
    limits. Subdivide the piece with the largest outstanding upper bound.
    """
    import heapq
    from numbers import Integral

    if not math.isfinite(tolerance) or tolerance < 0 or not isinstance(max_subdivisions, Integral) or max_subdivisions < 0:
        raise ValueError("expected finite nonnegative tolerance and a nonnegative subdivision budget")
    u, v = patch
    if not (0 < u <= a and 0 < v <= b):
        raise ValueError("expected a positive patch within the plate")
    mp = plastic_moment(thickness, yield_stress)
    cores = list(map(tuple, field["core_halfwidths_m"]))
    rectangles = list(map(tuple, field.get("redistribution_patches_m", [])))
    if any(not (0 < x <= a/2 and 0 < y <= b/2) for x, y in cores) or any(
            not (0 < x <= a and 0 < y <= b) for x, y in rectangles):
        raise ValueError("field widths must fit within the plate")
    normal = "normal_redistribution_N" in field
    coefficients = _seed_coefficients(field, cores, rectangles, True, normal)
    controls = _moment_controls(a, b, u, v, cores, rectangles, normal_redistribution=normal)
    blocks = (controls @ coefficients).reshape(-1, 3, 3, 3)
    del controls

    def radii(tensors):
        xx, yy, xy = np.moveaxis(tensors, -1, 0)
        return (np.abs(xx + yy) + np.hypot(xx - yy, 2*xy))/2

    def halve(net, axis):
        p, q, r = np.moveaxis(net, axis, 0)
        pq, qr = (p + q)/2, (q + r)/2
        mid = (pq + qr)/2
        return np.stack((p, pq, mid), axis=axis), np.stack((mid, qr, r), axis=axis)

    radius = radii(blocks)
    lower = float(radius[:, ::2, ::2].max())
    serial = len(blocks)
    queue = [(-float(peak), i, block) for i, (peak, block) in enumerate(zip(radius.max(axis=(1, 2)), blocks))]
    heapq.heapify(queue)
    count = 0
    while -queue[0][0] - lower > tolerance * (-queue[0][0]) and count < max_subdivisions:
        _, _, block = heapq.heappop(queue)
        for half in halve(block, 0):
            for child in halve(half, 1):
                local = radii(child)
                lower = max(lower, float(local[::2, ::2].max()))
                heapq.heappush(queue, (-float(local.max()), serial, child))
                serial += 1
        count += 1
    upper = max(lower, -queue[0][0])
    if not math.isfinite(upper) or upper <= 0:
        raise ValueError("expected finite nonzero moment controls")
    load = float(coefficients[:3].sum())
    return dict(moment_lower_N=lower, moment_upper_N=upper, fixed_field_lower_Pa=load*mp/upper,
                fixed_field_upper_Pa=load*mp/lower if lower > 0 else None, subdivisions=count,
                relative_interval=1 - lower/upper)


def refit_ridge_moment_field(a, b, thickness, yield_stress, patch, field, ridge_end_distance):
    """Fit balanced moment modes along a diagonal of a simply supported Johansen plate.

    Retain a multiple of the supplied field. Release both strip load amplitudes
    and add Airy and normal redistribution modes whose knots lie along the
    diagonal outside the central load. The LP proposes fields; the maximum
    absolute principal moment of all Bernstein tensors certifies each one.
    """
    from scipy.optimize import linprog

    u, v = patch
    d = ridge_end_distance
    if not (0 < u <= a and 0 < v <= b and 0 < d <= a/2):
        raise ValueError("invalid plate, central load or ridge end distance")
    mp = plastic_moment(thickness, yield_stress)
    cores = list(map(tuple, field["core_halfwidths_m"]))
    rectangles = list(map(tuple, field.get("redistribution_patches_m", ())))
    exit_fraction = max(0., min((u/2 - (a/2-d))/d, v/b))
    # A full-plate load has no unloaded diagonal. In that case sample the whole
    # diagonal, without repeating a corner or appending duplicate variables.
    start = 0. if exit_fraction >= 1. else exit_fraction
    ids = []
    for t in np.linspace(start, 1., 7)[1:-1]:
        core = (a/2-d+t*d, t*b/2)
        if core not in cores:
            cores.append(core)
        ids.append(cores.index(core))
    controls = _moment_controls(a, b, u, v, cores, rectangles, bisect=True, normal_redistribution=True)
    seed = _seed_coefficients(field, cores, rectangles, True, True) / mp
    columns = [1, 2] + [3+i for i in ids] + [controls.shape[-1]-len(cores)+i for i in ids]
    reduced = np.concatenate(((controls@seed)[:,:,None], controls[:,:,columns]), axis=2)
    del controls
    def principal_radius(tensors):
        xx, yy, xy = tensors.T
        return (np.abs(xx+yy) + np.hypot(xx-yy, 2*xy))/2

    seed_peak = principal_radius(reduced[:,:,0]).max()
    best = seed / seed_peak
    best_load = best[:3].sum()
    load = np.zeros(reduced.shape[2])
    load[:3] = (seed[:3].sum(), 1., 1.)
    angles = np.arange(6)*np.pi/6
    axes = np.column_stack((np.cos(angles)**2, np.sin(angles)**2, np.sin(2*angles)))
    initial = (axes @ reduced).reshape(-1, len(load))
    matrix = np.unique(np.concatenate((initial, -initial)), axis=0)
    for _ in range(15):
        fit = linprog(-load, A_ub=matrix, b_ub=np.ones(len(matrix)),
                      bounds=[(0., None)] + [(None, None)]*(len(load)-1), method="highs")
        if not fit.success:
            raise ArithmeticError(f"ridge moment fit failed: {fit.message}")
        tensors = reduced @ fit.x
        radius = principal_radius(tensors)
        peak = float(radius.max())
        if not math.isfinite(peak) or peak <= 0:
            raise ArithmeticError("invalid ridge field for spectral certification")
        feasible = -fit.fun/peak
        if feasible > best_load:
            best = seed*fit.x[0]
            best[columns] += fit.x[1:]
            best /= peak
            best_load = feasible
        active = radius > 1. + 1e-9
        if -fit.fun <= best_load*(1. + 1e-8) or not np.any(active):
            break
        matrix = np.vstack((matrix, _principal_cuts(reduced[active], *tensors[active].T)))
    coeff = mp*best
    return _ridge_field_from_coefficients(coeff, cores, rectangles)


def _ridge_field_from_coefficients(coeff, cores, rectangles):
    end_airy = 3+len(cores)
    end_strips = end_airy+2*len(rectangles)
    return dict(pressure_Pa=float(coeff[:3].sum()), twist_pressure_Pa=float(coeff[0]),
                x_strip_pressure_Pa=float(coeff[1]), y_strip_pressure_Pa=float(coeff[2]),
                core_halfwidths_m=cores, airy_amplitudes_N=coeff[3:end_airy].tolist(),
                redistribution_patches_m=rectangles,
                strip_minus_twist_Pa=coeff[end_airy:end_strips].reshape(-1,2).tolist(),
                normal_redistribution_N=coeff[end_strips:].tolist())

def refit_equilibrated_coefficients(a, b, thickness, yield_stress, patch, field, *,
                                    coefficient_step=.05, iterations=30, additional_core_halfwidths=()):
    """Refit all archived pressure and self-equilibrated modes in a bounded LP step.

    Additional cores extend the seed field with zero initial amplitudes.
    Bound each coefficient increment after normalising its maximum Bernstein
    tensor entry. Only violated principal-axis inequalities are added to the
    relaxation. Exact spectral rescaling over all controls certifies candidates.
    """
    from scipy.optimize import linprog

    if not math.isfinite(coefficient_step) or coefficient_step <= 0 or type(iterations) is not int or iterations < 1:
        raise ValueError("expected a positive coefficient step and iteration count")
    u, v = patch
    if not (0 < u <= a and 0 < v <= b):
        raise ValueError("expected a positive pressure patch within the plate")
    mp = plastic_moment(thickness, yield_stress)
    cores = list(map(tuple, field["core_halfwidths_m"]))
    for sx, sy in additional_core_halfwidths:
        if (sx, sy) not in cores:
            cores.append((sx, sy))
    rectangles = list(map(tuple, field.get("redistribution_patches_m", ())))
    if any(not (0 < x <= a/2 and 0 < y <= b/2) for x,y in cores) or any(
            not (0 < x <= a and 0 < y <= b) for x,y in rectangles):
        raise ValueError("all moment modes must fit the plate")
    controls = _moment_controls(a,b,u,v,cores,rectangles,bisect=True,normal_redistribution=True)
    seed = _seed_coefficients(field,cores,rectangles,True,True)/mp
    def radii(tensors):
        xx, yy, xy = tensors.T
        return (abs(xx+yy)+np.hypot(xx-yy, 2*xy))/2

    tensors = controls @ seed
    radius = radii(tensors)
    peak = radius.max()
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("the seed moment field must have positive finite strength")
    scales = np.max(abs(controls), axis=(0,1))
    scales[scales == 0] = 1.
    controls /= scales
    base = seed*scales/peak
    load = np.zeros_like(seed)
    load[:3] = mp/scales[:3]
    best = base.copy()
    active = radius >= .999*peak
    matrix = _principal_cuts(controls[active], *tensors[active].T)
    for _ in range(iterations):
        result = linprog(-load/load.max(), A_ub=matrix, b_ub=1-matrix@base,
                         bounds=(-coefficient_step, coefficient_step), method="highs")
        if not result.success:
            raise ArithmeticError(f"equilibrium coefficient fit failed: {result.message}")
        trial = base + result.x
        tensors = controls @ trial
        radius = radii(tensors)
        peak = radius.max()
        if not math.isfinite(peak) or peak <= 0:
            raise ArithmeticError("invalid moment controls in fitted field")
        feasible = trial/peak
        if load @ feasible > load @ best:
            best = feasible
        if load @ trial <= (load @ best)*(1+1e-6):
            break
        active = np.flatnonzero(radius > 1+1e-9)
        if not len(active):
            break
        # Limit rows per iteration, while checking every control for feasibility.
        active = active[np.argsort(radius[active])[-256:]]
        matrix = np.vstack((matrix, _principal_cuts(controls[active], *tensors[active].T)))
    return _ridge_field_from_coefficients(mp*best/scales, cores, rectangles)


def transfer_equilibrium_field(field, scale_x, scale_y, *, swap_axes=False):
    """Carry an equilibrated field and its centred patch to a stretched rectangle.

    Swap x and y first if requested. For D=diag(scale_x,scale_y) the new
    moment tensor is D M D^T at the mapped location, leaving div div M and
    thus the applied pressure unchanged. Yield must be certified again.
    Returns physical coefficients only, since fit diagnostics are geometry-specific.
    """
    if not all(math.isfinite(s) and s > 0 for s in (scale_x, scale_y)):
        raise ValueError("expected positive finite coordinate scales")
    cores = list(map(tuple, field["core_halfwidths_m"]))
    rectangles = list(map(tuple, field.get("redistribution_patches_m", ())))
    normal = "normal_redistribution_N" in field
    values = _seed_coefficients(field, cores, rectangles, True, normal)
    pressure_x, pressure_y = values[1:3]
    def dimensions(pairs):
        if swap_axes:
            pairs = [(y,x) for x,y in pairs]
        return [(scale_x*x,scale_y*y) for x,y in pairs]
    area_scale = scale_x*scale_y
    result = dict(pressure_Pa=float(sum(values[:3])), twist_pressure_Pa=float(values[0]),
                  x_strip_pressure_Pa=float(pressure_y if swap_axes else pressure_x),
                  y_strip_pressure_Pa=float(pressure_x if swap_axes else pressure_y),
                  core_halfwidths_m=dimensions(cores),
                  airy_amplitudes_N=(values[3:3+len(cores)]*area_scale).tolist())
    if rectangles:
        strip = np.asarray(field["strip_minus_twist_Pa"])
        result.update(redistribution_patches_m=dimensions(rectangles),
                      strip_minus_twist_Pa=(strip[:,::-1] if swap_axes else strip).tolist())
    if normal:
        result["normal_redistribution_N"] = (values[-len(cores):]*area_scale*(-1 if swap_axes else 1)).tolist()
    return result
