"""Verify a multi-potential static moment field independently of its optimization."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.verify_dh36_airy_patch_field import potential
from tensorfem.plate_patch_moment_basis import static_patch_moment_basis


def quadrature(half_side, half_patch, widths):
    nodes, weights = np.polynomial.legendre.leggauss(16)
    knots = sorted({0.,half_side,half_patch,*widths})
    intervals = list(zip(knots,knots[1:]))
    x = np.concatenate([(hi+lo)/2+nodes*(hi-lo)/2 for lo,hi in intervals])
    wx = np.concatenate([weights*(hi-lo)/2 for lo,hi in intervals])
    return np.r_[-x[::-1],x], np.r_[wx[::-1],wx]


def moment_at(x, y, a, b, u, v, field):
    """Evaluate the archived strip, twisting and self-equilibrated moments."""
    cores = field['core_halfwidths_m']
    subpatches = field.get('redistribution_patches_m', [])
    def strip(x, span, width):
        # Integrate curvature twice from the symmetry line, subtract end moment.
        z=np.minimum(abs(x),width/2)
        return z*z/2 + z*(abs(x)-z) - width*(2*span-width)/8
    xx=field['x_strip_pressure_Pa']*strip(x,a,u)*(abs(y)<v/2)
    yy=field['y_strip_pressure_Pa']*strip(y,b,v)*(abs(x)<u/2)
    xy=field['twist_pressure_Pa']*np.clip(x,-u/2,u/2)*np.clip(y,-v/2,v/2)/2
    shifts = field.get('normal_redistribution_N', np.zeros(len(cores)))
    for (sx,sy),amplitude,shift in zip(cores,field['airy_amplitudes_N'],shifts,strict=True):
        f,fx,fxx=potential(x,a,sx)
        g,gy,gyy=potential(y,b,sy)
        xx+=(amplitude+shift)*f*gyy
        yy+=(amplitude-shift)*fxx*g
        xy-=amplitude*fx*gy
    for (width,height),(px,py) in zip(subpatches,field.get('strip_minus_twist_Pa',[]),strict=True):
        xx += px*strip(x,a,width)*(abs(y)<height/2)
        yy += py*strip(y,b,height)*(abs(x)<width/2)
        xy -= (px+py)*np.clip(x,-width/2,width/2)*np.clip(y,-height/2,height/2)/2
    return xx, yy, xy


def check(previous, *, include_plate_scale=False, refine_directions=False, redistribute=False, support_regions=False, quarter_spans=False, initial_directions=48, inner_regions=False, fit_budget=None, relative_fit_tolerance=None, bisect_control_patches=False, use_previous_field=False, enrich_patch_cores=False, signed_load_components=False, normal_redistribution=False, cross_patch_extents=False, cross_core_extents=False):
    a,b=previous['plate_m']
    u,v=previous['patch_m']
    subpatches = [(u/2,v),(u,v/2),(u/2,v/2)] if redistribute else []
    if support_regions or quarter_spans or inner_regions:
        # Extend the equilibrium basis past the loaded rectangle to the supports.
        widths = sorted({u/2, u, (u+a)/2, a})
        heights = sorted({v/2, v, (v+b)/2, b})
        subpatches = [(w,h) for w in widths for h in heights if (w,h) != (u,v)]
    if quarter_spans or inner_regions:
        # Additional length scales through the unloaded ligaments. Pair each
        # new scale with the original load extent or the full transverse span.
        extra = [(u+t*(a-u),h) for t in (.25,.75) for h in (v,b)]
        extra += [(w,v+t*(b-v)) for t in (.25,.75) for w in (u,a)]
        subpatches = sorted((set(subpatches) | set(extra)) - {(u,v)})
    if inner_regions:
        # Complement the exterior ligament modes by redistributing moments
        # over quarter and three-quarter extents inside the loaded rectangle.
        extra = [(t*u,h) for t in (.25,.75) for h in (v/2,v)]
        extra += [(w,t*v) for t in (.25,.75) for w in (u/2,u)]
        subpatches = sorted(set(subpatches) | set(extra))
    if cross_patch_extents:
        if not subpatches:
            raise ValueError("crossed extents need an existing set of redistribution patches")
        widths = {w for w,_ in subpatches}
        heights = {h for _,h in subpatches}
        pairs = {(w,h) for w in widths for h in heights}
        subpatches.extend(sorted(pairs - set(subpatches) - {(u,v)}))
    # Add load-interior curvatures and two fields extending across a full span.
    additional = [(u/4,v/4),(u/8,v/4),(u/4,v/8),(u/8,v/8),(u/4,b/2),(a/2,v/4)] if enrich_patch_cores else []
    field=static_patch_moment_basis(a,b,.020,374.2e6,(u,v),include_plate_scale=include_plate_scale,
                                    refine_directions=refine_directions,redistribution_patches=subpatches,
                                    certified_fit_budget=(fit_budget if fit_budget is not None else
                                                          (12 if support_regions or quarter_spans or inner_regions else None)),
                                    relative_fit_tolerance=relative_fit_tolerance, bisect_control_patches=bisect_control_patches,
                                    initial_directions=initial_directions,
                                    additional_core_halfwidths=additional, signed_load_components=signed_load_components,
                                    normal_redistribution=normal_redistribution,
                                    cross_core_extents=cross_core_extents,
                                    initial_field=previous["field"] if use_previous_field else None)
    cores=field['core_halfwidths_m']
    x,wx=quadrature(a/2,u/2,[s for s,_ in cores]+[w/2 for w,_ in subpatches])
    y,wy=quadrature(b/2,v/2,[s for _,s in cores]+[h/2 for _,h in subpatches])
    x,y=x[None,:],y[:,None]
    xx, yy, xy = moment_at(x, y, a, b, u, v, field)
    matrix=np.stack([np.stack([xx,xy],axis=-1),np.stack([xy,yy],axis=-1)],axis=-2)
    observed=float(np.max(abs(np.linalg.eigvalsh(matrix)))/(374.2e6*.020**2/4))
    work_errors=[]
    for m,n in ((1,1),(3,1),(1,3),(3,5)):
        k,l=m*math.pi/a,n*math.pi/b
        w=np.cos(k*x)*np.cos(l*y)
        internal=wy @ (-xx*k*k*w-yy*l*l*w+2*xy*k*l*np.sin(k*x)*np.sin(l*y)) @ wx
        applied=field['pressure_Pa']*4*math.sin(k*u/2)*math.sin(l*v/2)/(k*l)
        work_errors.append(float(internal-applied))
    upper=previous['upper_Pa']
    best=max(field['pressure_Pa'],previous['lower_Pa'])
    if observed>1+1e-10 or max(map(abs,work_errors))>1e-7 or best>upper*(1+1e-12):
        raise ArithmeticError("yield, equilibrium or kinematic reference failed")
    return dict(plate_m=[a,b],patch_m=[u,v],field=field,observed_yield_ratio=observed,
                virtual_work_errors_N=work_errors,previous_Pa=previous['lower_Pa'],lower_Pa=best,
                upper_Pa=upper,relative_interval=max(0.,1-best/upper))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('previous',type=Path)
    p.add_argument('--check-against',type=Path)
    p.add_argument('--include-plate-scale', action='store_true', help='also fit cores spanning the plate')
    p.add_argument("--refine-directions", action="store_true", help="fit violated principal axes iteratively")
    p.add_argument("--redistribute", action="store_true", help="fit strip-minus-twist fields on three subpatches")
    p.add_argument("--support-regions", action="store_true",
                   help="fit nested strip-minus-twist fields extending to the supports")
    p.add_argument("--quarter-spans", action="store_true",
                   help="add quarter and three-quarter ligament widths to the support regions")
    p.add_argument("--initial-directions", type=int, default=48,
                   help="number of initial yield axes before adding violated principal directions")
    p.add_argument("--inner-regions", action="store_true",
                   help="combine support-region fields with quarter and three-quarter load extents")
    p.add_argument('--bisect-control-patches', action='store_true')
    p.add_argument("--enrich-patch-cores", action="store_true", help="add interior and full-span potential cores")
    p.add_argument("--use-previous-field", action="store_true", help="recertify the preceding coefficients and seed principal cuts")
    p.add_argument('--signed-load-components', action='store_true',
                   help='allow the three unit-patch pressure amplitudes to offset each other')
    p.add_argument('--normal-redistribution', action='store_true',
                   help='fit independent equilibrated normal moments without a twisting increment')
    p.add_argument('--cross-patch-extents', action='store_true',
                   help='add all pairings of existing redistribution widths and heights')
    p.add_argument('--cross-core-extents', action='store_true', help='pair all existing potential core half-widths')
    p.add_argument('--fit-budget', type=int)
    p.add_argument('--relative-fit-tolerance', type=float)
    args=p.parse_args()
    result=[check(case, include_plate_scale=args.include_plate_scale, refine_directions=args.refine_directions, redistribute=args.redistribute, support_regions=args.support_regions, quarter_spans=args.quarter_spans, initial_directions=args.initial_directions, inner_regions=args.inner_regions, fit_budget=args.fit_budget, relative_fit_tolerance=args.relative_fit_tolerance, bisect_control_patches=args.bisect_control_patches, use_previous_field=args.use_previous_field, enrich_patch_cores=args.enrich_patch_cores, signed_load_components=args.signed_load_components, normal_redistribution=args.normal_redistribution, cross_patch_extents=args.cross_patch_extents, cross_core_extents=args.cross_core_extents) for case in json.loads(args.previous.read_bytes())]
    if args.check_against:
        for row,ref in zip(result,json.loads(args.check_against.read_bytes()),strict=True):
            for actual,expected in ((row,ref),(row['field'],ref['field'])):
                assert actual.keys()==expected.keys()
                for k in actual.keys()-{'field'}:
                    np.testing.assert_allclose(actual[k],expected[k],rtol=1e-8,atol=1e-7)
    print(json.dumps(result,indent=2,allow_nan=False))
