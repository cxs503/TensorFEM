"""C19 CPU paired thermomechanical benchmark, manufactured and decay anchors."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from tensorfem.coupled_thermoelastic_line import Material,ThermoelasticLine,element_jacobian

D=torch.float64


def exact(x,t,mat):
    a=.2*(1-t); w=2*math.pi
    return torch.cat((mat.expansion*a/w*(1-torch.cos(w*x)),a*torch.sin(w*x)))


def initial(model):
    z=exact(model.nodes,0.,model.mat)
    # Equilibrate the discrete mechanical field at the initial thermal state.
    t=z[model.n:]; avg=(t[1:]+t[:-1])/2
    du=model.mat.expansion*model.h*(avg-(model.h*avg).sum()/model.h.sum())
    z[:model.n]=torch.cat((z.new_zeros(1),du.cumsum(0)))
    z[[0,model.n-1,model.n,2*model.n-1]]=0.
    return z


def manufactured_load(model,t):
    m=model.mat; a=.2*(1-t); w=2*math.pi
    points,weights=np.polynomial.legendre.leggauss(8)
    N=model.nodes.new_tensor(np.stack(((1-points)/2,(1+points)/2),1))
    x=model.nodes[model.conn]@N.T
    theta=a*torch.sin(w*x); tx=a*w*torch.cos(w*x)
    theta_t=-.2*torch.sin(w*x)
    k=m.conductivity*(1+m.nonlinearity*theta.square())
    # Independent continuum source: c_eff*theta_t - d_x(k(theta)*theta_x).
    q=(m.heat_capacity+m.reference_temperature*m.young*m.expansion**2)*theta_t+k*w*w*theta-2*m.conductivity*m.nonlinearity*theta*tx.square()
    local=(q*model.nodes.new_tensor(weights))@N*model.h[:,None]/2
    heat=torch.zeros_like(model.nodes).index_add(0,model.conn.flatten(),local.flatten())
    return torch.cat((torch.zeros_like(heat),heat))


def relative(a,b): return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b).clamp_min(1e-30))


def trajectory(n,mat,backend,coupling,steps=8,final=.1,manufactured=True):
    model=ThermoelasticLine(torch.linspace(0,1,n+1,dtype=D),mat); z=initial(model)
    hist=[]; dt=final/steps
    for i in range(1,steps+1):
        load=manufactured_load(model,i*dt) if manufactured else torch.zeros_like(z)
        new,info=model.step(z,dt,load,backend=backend,coupling=coupling)
        bal=model.energy_balance(new,z,dt,load)
        scale=max(abs(bal['change']),bal['numerical_dissipation'],bal['conduction'],abs(bal['work']),1e-16)
        assert abs(bal['defect'])/scale<1e-7
        hist.append(dict(time=i*dt,**info,**bal,relative_balance_defect=abs(bal['defect'])/scale))
        z=new
    if manufactured:
        ref=exact(model.nodes,final,mat)
    else:
        rate=mat.conductivity*(2*math.pi)**2/(mat.heat_capacity+mat.reference_temperature*mat.young*mat.expansion**2)
        ref=exact(model.nodes,0,mat)*math.exp(-rate*final)
    eu=relative(z[:model.n],ref[:model.n]); et=relative(z[model.n:],ref[model.n:])
    return dict(u_error=eu,theta_error=et,history=hist,state=z.tolist(),reference=ref.tolist(),iterations=sum(x['iterations'] for x in hist))


def timed(fn):
    def one():
        start=time.perf_counter()
        try:
            out=fn(); return dict(status='PASS',seconds=time.perf_counter()-start,**out)
        except (RuntimeError,AssertionError) as e:
            return dict(status='FAIL',seconds=time.perf_counter()-start,reason=str(e))
    one()
    return [one() for _ in range(5)]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='c19_evidence.json');p.add_argument('--cells',nargs='+',type=int,default=[16,32,64]);a=p.parse_args()
    torch.set_num_threads(1)
    data=dict(schema='adnum-c19/1',python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,machine=platform.machine(),threads=1,dtype='float64',local=[],solves=[],decay=[])
    mat=Material()
    for n in (32,256,4096):
        q=torch.randn(n,4,dtype=D,generator=torch.Generator().manual_seed(42))*.02; old=.9*q; h=torch.full((n,),1/64,dtype=D)
        ref=element_jacobian(q,old,h,mat,.01)
        for mode in ('analytic','fd','ad'):
            def fn(): return element_jacobian(q,old,h,mat,.01,backend=mode)
            fn(); samples=[]
            for _ in range(5):
                start=time.perf_counter(); j=fn(); elapsed=time.perf_counter()-start
                samples.append(dict(status='PASS',seconds=elapsed,error=relative(j,ref),block_errors=[relative(j[:,i:i+2,k:k+2],ref[:,i:i+2,k:k+2]) for i in (0,2) for k in (0,2)]))
            assert all(max(r['block_errors'])<1e-7 for r in samples)
            data['local'].append(dict(elements=n,backend=mode,samples=samples));print('local',n,mode,statistics.median(r['seconds'] for r in samples),flush=True)
    for n in a.cells:
        for expansion in (.005,.02):
            mat=Material(expansion=expansion)
            ref=trajectory(n,mat,'analytic','monolithic')
            for mode,coupling in [('analytic','monolithic'),('fd','monolithic'),('ad','monolithic'),('analytic','staggered')]:
                def fn():
                    row=trajectory(n,mat,mode,coupling)
                    row['state_difference']=relative(torch.tensor(row['state'],dtype=D),torch.tensor(ref['state'],dtype=D))
                    assert row['state_difference']<1e-7 and max(row['u_error'],row['theta_error'])<.04
                    return row
                samples=timed(fn)
                data['solves'].append(dict(elements=n,expansion=expansion,backend=mode,coupling=coupling,samples=samples))
                print('solve',n,expansion,mode,coupling,[r['status'] for r in samples],statistics.median(r['seconds'] for r in samples),flush=True)
                Path(a.output).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for n in (16,32,64):
        mat=Material(nonlinearity=0.)
        r=trajectory(n,mat,'analytic','monolithic',steps=n,manufactured=False)
        data['decay'].append(dict(elements=n,**r))
    Path(a.output).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
