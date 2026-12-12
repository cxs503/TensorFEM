"""C03 paired compressible neo-Hookean TET4 CPU benchmark."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
from tensorfem.finite_strain_elasticity import (
    FiniteStrainTet4Model, assemble_finite_tet4, solve_finite_elastic_path,
)
from tensorfem.neo_hookean_tangent import neo_hookean_material_tangent

D = torch.float64
MODES = ('legacy', 'analytic', 'ad_batch')


def bar(n, stretch):
    nodes = torch.tensor([(i/n,y,z) for i in range(n+1)
                          for z in (0.,1.) for y in (0.,1.)], dtype=D)
    pattern = ((0,6,4,7),(0,2,6,7),(0,3,2,7),(0,1,3,7),(0,5,1,7),(0,4,5,7))
    conn = torch.tensor([[4*i+j for j in tet] for i in range(n) for tet in pattern])
    fixed = [3*i+d for i in range(len(nodes)) for d in range(3) if d != 0 or i < 4]
    model = FiniteStrainTet4Model(nodes,conn,1000.,.3,torch.tensor(fixed))
    lam, mu = 1000.*.3/(1.3*.4), 1000./2.6
    p = mu*(stretch-1/stretch)+lam*math.log(stretch)/stretch
    force = torch.zeros(model.n_dofs,dtype=D)
    force[-12::3] = p*torch.tensor([1/3,1/6,1/6,1/3],dtype=D)
    exact = torch.zeros_like(force)
    exact[::3] = (stretch-1)*nodes[:,0]
    return model,force,exact,p


def timed(fn):
    fn()
    samples=[]
    for _ in range(5):
        start=time.perf_counter()
        out=fn()
        samples.append(time.perf_counter()-start)
    return out,samples


def relative(a,b):
    return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--slabs",type=int,choices=(1,2,4),nargs="+",default=[1,2,4])
    parser.add_argument("--stretch",type=float,choices=(1.2,1.5),nargs="+",default=[1.2,1.5])
    parser.add_argument("--output",default="c03_evidence.json")
    args=parser.parse_args()
    torch.set_num_threads(1)
    data=dict(schema='adnum-c03/1',python=platform.python_version(),torch=torch.__version__,
              cpu=platform.machine(),threads=1,dtype='float64',material=[],assembly=[],solve=[])
    gen=torch.Generator().manual_seed(42)
    for n in (16,128,1024):
        F=torch.eye(3,dtype=D).expand(n,3,3)+.08*torch.randn(n,3,3,generator=gen,dtype=D)
        ref=neo_hookean_material_tangent(F,1000.,.3)
        for mode in ('analytic','ad_batch'):
            out,times=timed(lambda:neo_hookean_material_tangent(F,1000.,.3,backend=mode))
            data['material'].append(dict(points=n,mode=mode,seconds=times,error=relative(out,ref)))
    for n in args.slabs:
        for stretch in args.stretch:
            m,f,u,p=bar(n,stretch)
            ref=assemble_finite_tet4(m,u,derivative_backend='analytic')
            for mode in MODES:
                got,times=timed(lambda:assemble_finite_tet4(m,u,derivative_backend=mode))
                errors=[relative(a,b) for a,b in zip(got,ref)]
                assert max(errors)<1e-10
                data['assembly'].append(dict(elements=len(m.elements),stretch=stretch,mode=mode,
                                              seconds=times,errors=errors))
                out,times=timed(lambda:solve_finite_elastic_path(m,f,[1.],derivative_backend=mode)[-1])
                free=torch.ones(m.n_dofs,dtype=torch.bool); free[m.fixed_dofs]=False
                err=relative(out.displacement,u)
                se=float((out.first_piola[:,0,0]-p).abs().max()/abs(p))
                assert err<1e-9 and se<1e-9 and float(out.jacobian.min())>0
                row=dict(elements=len(m.elements),stretch=stretch,mode=mode,seconds=times,
                         displacement_error=err,stress_error=se,
                         residual=float(torch.linalg.vector_norm(out.reaction[free])),
                         min_j=float(out.jacobian.min()),increments=len(out.increments),
                         corrections=sum(len(i.iterations) for i in out.increments),
                         retries=sum(i.retries for i in out.increments))
                data['solve'].append(row)
                print(row['elements'],stretch,mode,round(1000*statistics.median(times),3),err,flush=True)
    Path(args.output).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
