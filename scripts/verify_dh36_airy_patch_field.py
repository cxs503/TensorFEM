"""Certify a self-equilibrated redistribution of the localized twisting field."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from tensorfem.plate_patch_plastic_limit import airy_patch_lower_bound


def axis(side, patch, core):
    points, weights = np.polynomial.legendre.leggauss(12)
    knots = np.unique([-side/2, -patch/2, -core, 0., core, patch/2, side/2])
    x = np.concatenate([(l+r)/2+(r-l)*points/2 for l,r in zip(knots,knots[1:])])
    w = np.concatenate([(r-l)*weights/2 for l,r in zip(knots,knots[1:])])
    return x, w


def potential(x, side, core):
    inside = abs(x) < core
    value = np.where(inside, side/2-core/2-x*x/(2*core), side/2-abs(x))
    return value, -np.clip(x/core, -1., 1.), -inside.astype(float)/core


def check(case, *, exact_principal=False):
    a,b = case['plate_m']
    u,v = case['patch_m']
    strength, thick = 374.2e6, .020
    mp = strength*thick**2/4
    candidates = []
    for fx,fy,scale in product((.5, 2/3, .75, .8), (.5, 2/3, .75, .8), (0., 1/16, 1/12, .1, .125)):
        sx,sy,c = fx*u/2, fy*v/2, scale*u*v/8
        p = airy_patch_lower_bound(a,b,thick,strength,(u,v),(sx,sy),c, exact_principal=exact_principal)['pressure']
        candidates.append((p,sx,sy,c))
    pressure,sx,sy,c = max(candidates)
    x,wx = axis(a,u,sx)
    y,wy = axis(b,v,sy)
    x,y = x[None,:], y[:,None]
    f,fx,fxx = potential(x,a,sx)
    g,gy,gyy = potential(y,b,sy)
    xx,yy = pressure*c*f*gyy, pressure*c*fxx*g
    xy = pressure*(np.clip(x,-u/2,u/2)*np.clip(y,-v/2,v/2)/2-c*fx*gy)
    mats = np.stack([np.stack([xx,xy],axis=-1),np.stack([xy,yy],axis=-1)],axis=-2)
    peak = float(np.max(abs(np.linalg.eigvalsh(mats)))/mp)
    if exact_principal:
        # Approach both sides of every material knot and evaluate actual tensors
        # independently using LAPACK. Include regular interior samples as well.
        def sample(side, load, core):
            knots = np.unique([0., core, load/2, side/2])
            return np.concatenate([lo+(hi-lo)*np.linspace(1e-10, 1-1e-10, 41)
                                   for lo, hi in zip(knots, knots[1:])])
        xs = sample(a,u,sx)[None,:]
        ys = sample(b,v,sy)[:,None]
        fv,fp,fpp = potential(xs,a,sx)
        gv,gp,gpp = potential(ys,b,sy)
        shear = pressure*(np.minimum(xs,u/2)*np.minimum(ys,v/2)/2-c*fp*gp)
        tensor = np.stack([np.stack([pressure*c*fv*gpp,shear],axis=-1),
                           np.stack([shear,pressure*c*fpp*gv],axis=-1)],axis=-2)
        peak = float(np.max(abs(np.linalg.eigvalsh(tensor)))/mp)
        np.testing.assert_allclose(peak, 1., atol=2e-9, rtol=0.)
    residuals = []
    for m,n in ((1,1),(3,1),(1,3),(3,5)):
        k,l = m*math.pi/a, n*math.pi/b
        w = np.cos(k*x)*np.cos(l*y)
        internal = wy @ (-xx*k*k*w-yy*l*l*w+2*xy*k*l*np.sin(k*x)*np.sin(l*y)) @ wx
        applied = pressure*4*math.sin(k*u/2)*math.sin(l*v/2)/(k*l)
        residuals.append(float(internal-applied))
    upper = case['upper_Pa']
    previous = case['combined_field']['pressure']
    best = max(previous,pressure)
    if peak>1+1e-12 or max(map(abs,residuals))>1e-7 or best>upper*(1+1e-12):
        raise ArithmeticError("principal moment, equilibrium or kinematic bound failed")
    return dict(plate_m=[a,b],patch_m=[u,v],core_halfwidth_m=[sx,sy],coefficient_m2=c,
                airy_pressure_Pa=pressure,previous_Pa=previous,lower_Pa=best,upper_Pa=upper,
                gap=max(0.,1-best/upper),sampled_yield_ratio=peak,virtual_work_errors_N=residuals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('combined_bounds',type=Path)
    parser.add_argument('--check-against',type=Path)
    parser.add_argument('--exact-principal',action='store_true')
    args = parser.parse_args()
    rows = [check(case, exact_principal=args.exact_principal) for case in json.loads(args.combined_bounds.read_text())]
    if args.check_against:
        for row, old in zip(rows,json.loads(args.check_against.read_text()),strict=True):
            if row.keys()!=old.keys():
                raise ValueError("archive fields differ")
            for key in row:
                np.testing.assert_allclose(row[key],old[key],rtol=1e-10,atol=1e-8)
    print(json.dumps(rows,indent=2,allow_nan=False))
