"""ADNUM R3 paired solver cases, independent no-AD analytical tangents."""
from __future__ import annotations
import argparse
from collections import Counter
from itertools import permutations, combinations
import hashlib
import json
import platform
from pathlib import Path
import time
import numpy as np
import scipy
from scipy.integrate import simpson, solve_bvp
import torch
from tensorfem.beam_large_deflection import solve_corotational_beam, _element_scalar_energy
from tensorfem.element_energy_ad import element_energy_response
from tensorfem.analytic_tangents import corotational_beam_response
from tensorfem.finite_strain_elasticity import (
    FiniteStrainTet4Model, assemble_finite_tet4, solve_finite_elastic_path,
)


def oracle(load):
    x = np.linspace(0., 1., 101)
    r = solve_bvp(lambda x, y: np.vstack((y[1], -load*np.cos(y[0]))),
                  lambda a, b: np.array([a[0], b[1]]), x,
                  np.zeros((2, len(x))), tol=1e-10)
    if not r.success:
        raise RuntimeError(r.message)
    xx = np.linspace(0, 1, 2001)
    return float(simpson(np.sin(r.sol(xx)[0]), x=xx))


def affine_tet_case(nx, name):
    """Cube with positive Freudenthal tetrahedra and independent surface traction."""
    x = np.array([(i/nx, j, k) for i in range(nx+1) for j in range(2) for k in range(2)])
    def idx(i, j, k):
        return 4*i+2*j+k
    tet = []
    for i in range(nx):
        for p in permutations(range(3)):
            v = np.array([i, 0, 0]); ids = [idx(*v)]
            for axis in p:
                v[axis] += 1; ids.append(idx(*v))
            if np.linalg.det(x[ids[1:]]-x[ids[0]]) < 0:
                ids[1], ids[2] = ids[2], ids[1]
            tet.append(ids)
    F = np.eye(3)
    if name == 'tension':
        F[0, 0] = 1.15
    elif name == 'shear':
        F[0, 1] = .10
    elif name == 'compression_shear':
        F[0, 0] = .85; F[0, 1] = .20
    else:
        raise ValueError(name)
    young, nu = 1000., .30
    mu, lam = young/(2*(1+nu)), young*nu/((1+nu)*(1-2*nu))
    J = np.linalg.det(F); G = np.linalg.inv(F).T
    P = mu*F+(lam*np.log(J)-mu)*G
    faces = Counter(tuple(sorted(f)) for e in tet for f in combinations(e, 3))
    load = np.zeros_like(x); center = np.array([.5, .5, .5])
    for face, count in faces.items():
        if count != 1:
            continue
        a, b, c = x[list(face)]; area_vec = np.cross(b-a, c-a)/2
        if area_vec @ ((a+b+c)/3-center) < 0:
            area_vec *= -1
        load[list(face)] += (P@area_vec)/3
    fixed = [0, 1, 2, 3*idx(nx,0,0)+1, 3*idx(nx,0,0)+2, 3*idx(0,1,0)+2]
    model = FiniteStrainTet4Model(torch.tensor(x), torch.tensor(tet,dtype=torch.long), young, nu,
                                 torch.tensor(fixed,dtype=torch.long))
    exact = torch.tensor((x@(F-np.eye(3)).T).ravel())
    return model, torch.tensor(load.ravel()), exact, float(J)


def rel(a, b):
    return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b))


def beam_checks():
    g = torch.Generator().manual_seed(253)
    q = .1*torch.randn(64,6,dtype=torch.float64,generator=g)
    nodes = q.new_tensor([0,0,1,0]).repeat(len(q),1); L = q.new_ones(len(q))
    e,f,k = corotational_beam_response(q,nodes,1e4,1.,L)
    def energy(q,n,L):
        return _element_scalar_energy(q,n,1e4,1.,L)
    ea,fa,ka = element_energy_response(energy,q,nodes,L)
    v = torch.randn(q.shape,dtype=q.dtype,generator=g)
    fd = []
    for h in (1e-3,1e-4,1e-5,1e-6,1e-7):
        fp=corotational_beam_response(q+h*v,nodes,1e4,1.,L)[1]
        fm=corotational_beam_response(q-h*v,nodes,1e4,1.,L)[1]
        fd.append([h,rel((fp-fm)/(2*h),(k@v[...,None]).squeeze(-1))])
    return dict(energy=rel(e,ea),force=rel(f,fa),tangent=rel(k,ka),fd=fd)


def tet_checks(model,exact,force):
    f,k,*_=assemble_finite_tet4(model,exact,derivative_backend='analytic')
    fa,ka,*_=assemble_finite_tet4(model,exact,derivative_backend='ad')
    v=torch.cos(torch.arange(exact.numel(),dtype=exact.dtype)); fd=[]
    for h in (1e-4,1e-5,1e-6,1e-7):
        fp=assemble_finite_tet4(model,exact+h*v,tangent=False)[0]
        fm=assemble_finite_tet4(model,exact-h*v,tangent=False)[0]
        fd.append([h,rel((fp-fm)/(2*h),k@v)])
    return dict(force=rel(f,fa),tangent=rel(k,ka),surface_traction=rel(f,force),fd=fd)


def measure_pair(backends,work,repeats):
    records={m:[] for m in backends}
    for m in backends:
        try:
            work(m)
        except (RuntimeError,ValueError,np.linalg.LinAlgError):
            pass
    for j in range(repeats):
        for m in (backends if j%2==0 else backends[::-1]):
            t=time.perf_counter()
            try:
                result=work(m)
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                result=dict(converged=False,error=str(exc))
            result['seconds']=time.perf_counter()-t
            records[m].append(result)
    return records


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='evidence.json');p.add_argument('--repeats',type=int,default=5);p.add_argument('--family',choices=['all','beam','tet4'],default='all');p.add_argument('--tet-load',choices=['all','tension','shear','compression_shear'],default='all');p.add_argument('--nx',type=int,choices=[0,1,2,4],default=0);a=p.parse_args()
    torch.set_num_threads(1)
    output=dict(schema='adnum-matched-cases/1',base='6283593375f782528c8678a4c170442616b56c92',scope='local isolated source replay; not complete TensorFEM CI',env=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,machine=platform.machine(),threads=torch.get_num_threads()),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),beam_check=beam_checks(),rows=[])
    if a.family in ('all','beam'):
        for load in (.25,1.):
            ref=oracle(load)
            for n in (4,8,16):
                def work(m):
                    r=solve_corotational_beam(n_elements=n,ea=1e4,ei=1.,tip_force=load,load_steps=6,derivative_backend=m)
                    return dict(converged=bool(r.converged),iterations=r.iterations,residual=r.residual_norm,tip=float(r.tip_y),relative_error=abs(r.tip_y-ref)/abs(ref),state=r.displacement.tolist())
                records=measure_pair(['analytic','reverse'],work,a.repeats)
                output['rows'].append(dict(case='beam',load=load,n=n,dofs=3*(n+1),reference=ref,records=records))
                print('beam',load,n,[(m,sum(r['converged'] for r in ss),np.median([r['seconds'] for r in ss])) for m,ss in records.items()],flush=True)
    if a.family in ('all','tet4'):
        for name in ('tension','shear','compression_shear'):
            if a.tet_load != 'all' and name != a.tet_load:
                continue
            for nx in (1,2,4):
                if a.nx and nx != a.nx:
                    continue
                model,force,exact,J=affine_tet_case(nx,name);check=tet_checks(model,exact,force)
                def work(m):
                    r=solve_finite_elastic_path(model,force,[1.],derivative_backend=m)[0]
                    fixed=set(model.fixed_dofs.tolist());free=[i for i in range(model.n_dofs) if i not in fixed]
                    err=float(torch.linalg.vector_norm(r.displacement-exact)/torch.linalg.vector_norm(exact))
                    return dict(converged=r.load_factor==1.,iterations=sum(len(i.iterations) for i in r.increments),retries=sum(i.retries for i in r.increments),residual=float(torch.linalg.vector_norm(r.reaction[free])),relative_error=err,j_error=float((r.jacobian-J).abs().max()),state=r.displacement.tolist())
                records=measure_pair(['analytic','ad'],work,a.repeats)
                output['rows'].append(dict(case='tet4',load=name,n=len(model.elements),dofs=model.n_dofs,check=check,records=records))
                print('tet4',name,nx,[(m,sum(r['converged'] for r in ss),np.median([r['seconds'] for r in ss])) for m,ss in records.items()],flush=True)
                Path(a.output).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    Path(a.output).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
