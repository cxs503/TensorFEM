"""Two-way small-strain LINE2 thermoelasticity, CPU FP64 reference.

Temperature is the increment from Tref. Unit cross-sectional area. Mechanical
quasi-static equilibrium, backward Euler heat equation, constant E,c,beta and
positive k(theta)=k0*(1+eta*theta**2). No inertia, plasticity or large strain.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.func import jacrev, vmap


@dataclass(frozen=True)
class Material:
    young: float = 1000.
    expansion: float = .02
    heat_capacity: float = 2.
    reference_temperature: float = 10.
    conductivity: float = .1
    nonlinearity: float = 4.

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError('finite material constants required')
        if min(self.young,self.heat_capacity,self.reference_temperature,self.conductivity)<=0 or self.nonlinearity<0:
            raise ValueError('positive E,c,Tref,k; nonnegative eta required')

    @property
    def beta(self): return self.young*self.expansion


def _basis(q,h):
    s=1/math.sqrt(3)
    N=q.new_tensor([[(1+s)/2,(1-s)/2],[(1-s)/2,(1+s)/2]])
    B=q.new_tensor([-1.,1.])/h[...,None]
    return N,B


def element_residual(q,old,h,mat,dt):
    """Local DOFs [u0,u1,theta0,theta1]; mechanical force and thermal power."""
    N,B=_basis(q,h)
    u,t=q[...,:2],q[...,2:]; du,dtv=(q-old)[...,:2],(q-old)[...,2:]
    eps=(B*u).sum(-1); th=t@N.T; tx=(B*t).sum(-1)
    stress=mat.young*eps[...,None]-mat.beta*th
    rate=mat.heat_capacity*(dtv@N.T)/dt+mat.beta*mat.reference_temperature*(B*du).sum(-1)[...,None]/dt
    k=mat.conductivity*(1+mat.nonlinearity*th.square())
    ru=(h/2*stress.sum(-1))[...,None]*B
    rt=h[...,None]/2*(rate@N+k.sum(-1)[...,None]*tx[...,None]*B)
    return torch.cat((ru,rt),-1)


def element_jacobian(q,old,h,mat,dt,*,backend='analytic',fd_step=1e-5):
    """Batched local 4x4 tangents; AD does not build a global dense graph."""
    if backend=='ad':
        return vmap(jacrev(element_residual),in_dims=(0,0,0,None,None))(q,old,h,mat,dt)
    if backend=='fd':
        if not math.isfinite(fd_step) or fd_step<=0: raise ValueError('positive finite FD step required')
        step=fd_step*q.abs().amax(-1).clamp_min(1.)
        delta=step[:,None,None]*torch.eye(4,dtype=q.dtype,device=q.device)
        p=element_residual(q[:,None]+delta,old[:,None],h[:,None],mat,dt)
        m=element_residual(q[:,None]-delta,old[:,None],h[:,None],mat,dt)
        return ((p-m)/(2*step[:,None,None])).transpose(-1,-2)
    if backend!='analytic': raise ValueError('unknown derivative backend')
    N,B=_basis(q,h); mean=N.mean(0); th=q[:,2:]@N.T; tx=(B*q[:,2:]).sum(-1)
    bb=B[:,:,None]*B[:,None,:]
    kuu=mat.young*h[:,None,None]*bb
    kut=-mat.beta*h[:,None,None]*B[:,:,None]*mean[None,None,:]
    ktu=mat.beta*mat.reference_temperature/dt*h[:,None,None]*mean[None,:,None]*B[:,None,:]
    k=mat.conductivity*(1+mat.nonlinearity*th.square())
    dk=2*mat.conductivity*mat.nonlinearity*th
    ktt=h[:,None,None]/2*(mat.heat_capacity/dt*(N.T@N)+k.sum(-1)[:,None,None]*bb
        +tx[:,None,None]*B[:,:,None]*(dk@N)[:,None,:])
    return torch.cat((torch.cat((kuu,kut),-1),torch.cat((ktu,ktt),-1)),-2)


class ThermoelasticLine:
    """Monolithic FE rod; homogeneous Dirichlet displacement and theta at ends.

    Free DOFs ordered [u interior, theta interior]. Nodal force and heat loads
    use assembled weak-form units. Original sequential thermal solver unchanged.
    """
    def __init__(self,nodes,material=Material()):
        if nodes.ndim!=1 or nodes.numel()<3 or nodes.dtype!=torch.float64 or nodes.device.type!='cpu':
            raise ValueError('require >=3 CPU FP64 nodes')
        if not bool(torch.isfinite(nodes).all() and (nodes.diff()>0).all()):
            raise ValueError('strictly increasing finite nodes required')
        self.nodes=nodes.clone(); self.mat=material; self.n=len(nodes); self.h=nodes.diff()
        e=torch.arange(self.n-1); self.conn=torch.stack((e,e+1),1)
        self.dofs=torch.cat((self.conn,self.conn+self.n),1)
        self.free=torch.cat((torch.arange(1,self.n-1),torch.arange(self.n+1,2*self.n-1)))
        self.rows=self.dofs[:,:,None].expand(-1,4,4).numpy().ravel()
        self.cols=self.dofs[:,None,:].expand(-1,4,4).numpy().ravel()

    def _check(self,q):
        if q.shape!=(2*self.n,) or q.dtype!=self.nodes.dtype or q.device!=self.nodes.device or not bool(torch.isfinite(q).all()):
            raise ValueError('expected finite CPU FP64 state of length 2*n')
        if not bool((q[[0,self.n-1,self.n,2*self.n-1]]==0).all()):
            raise ValueError('homogeneous endpoint constraints required')
        if not bool((self.mat.reference_temperature+q[self.n:]>0).all()):
            raise ValueError('nonpositive absolute temperature')

    def residual(self,q,old,dt,load):
        elem=element_residual(q[self.dofs],old[self.dofs],self.h,self.mat,dt)
        return torch.zeros_like(q).index_add(0,self.dofs.flatten(),elem.flatten())-load

    def jacobian(self,q,old,dt,*,backend='analytic'):
        from scipy.sparse import coo_matrix
        k=element_jacobian(q[self.dofs],old[self.dofs],self.h,self.mat,dt,backend=backend)
        return coo_matrix((k.detach().numpy().ravel(),(self.rows,self.cols)),shape=(2*self.n,2*self.n)).tocsr()

    def step(self,old,dt,load,*,backend='analytic',coupling='monolithic',tol=1e-10,max_iterations=30):
        from scipy.sparse.linalg import spsolve
        self._check(old)
        if load.shape!=old.shape or load.dtype!=old.dtype or load.device!=old.device or not bool(torch.isfinite(load).all()):
            raise ValueError('matching finite nodal loads required')
        if not (math.isfinite(dt) and dt>0 and math.isfinite(tol) and tol>0 and max_iterations>=1):
            raise ValueError('invalid solver controls')
        if coupling not in ('monolithic','staggered') or backend not in ('analytic','fd','ad'):
            raise ValueError('invalid coupling or derivative backend')
        q=old.clone(); free=self.free.numpy(); nf=self.n-2; history=[]
        def update(z,idx):
            r=self.residual(z,old,dt,load)[idx]
            j=self.jacobian(z,old,dt,backend=backend)[idx][:,idx]
            d=spsolve(j,-r.detach().numpy())
            if not np.isfinite(d).all(): raise RuntimeError('linear correction failed')
            return torch.from_numpy(d)
        for it in range(max_iterations+1):
            rn=float(self.residual(q,old,dt,load)[self.free].abs().max()); history.append(rn)
            if math.isfinite(rn) and rn<=tol:
                self._check(q); return q,dict(iterations=it,residual=rn,history=history)
            if it==max_iterations or not math.isfinite(rn): break
            if coupling=='monolithic':
                d=update(q,free)
                for ls in range(12):
                    trial=q.clone(); trial[self.free]+=.5**ls*d
                    if bool((self.mat.reference_temperature+trial[self.n:]>0).all()) and float(self.residual(trial,old,dt,load)[self.free].abs().max())<rn:
                        q=trial; break
                else: raise RuntimeError('Newton line search failed')
            else:
                for idx in (free[:nf],free[nf:]): q[idx]+=update(q,idx)
                if not bool(torch.isfinite(q).all() and (self.mat.reference_temperature+q[self.n:]>0).all()):
                    raise RuntimeError('staggered iteration left admissible domain')
        raise RuntimeError(f'{coupling} did not converge: residual={history[-1]}')

    def energy_balance(self,q,old,dt,load):
        """Exact discrete BE quadratic energy identity for this linearized model.

        Work includes prescribed nodal loads (homogeneous endpoint DOFs).
        Returns energy change, numerical dissipation, conduction, work, defect.
        This is a perturbation energy, not absolute thermodynamic internal energy.
        """
        def fields(z):
            qe=z[self.dofs]; N,B=_basis(qe,self.h)
            return (B*qe[:,:2]).sum(-1),qe[:,2:]@N.T,(B*qe[:,2:]).sum(-1)
        e,t,tx=fields(q); eo,to,_=fields(old); m=self.mat; h=self.h
        def energy(e,t): return .5*m.young*(h*e.square()).sum()+m.heat_capacity/(4*m.reference_temperature)*(h*t.square().sum(-1)).sum()
        change=energy(e,t)-energy(eo,to)
        diss=energy(e-eo,t-to)
        conduction=dt/(2*m.reference_temperature)*(h*m.conductivity*(1+m.nonlinearity*t.square()).sum(-1)*tx.square()).sum()
        work=load[:self.n]@(q-old)[:self.n]+dt/m.reference_temperature*(load[self.n:]@q[self.n:])
        return dict(change=float(change),numerical_dissipation=float(diss),conduction=float(conduction),work=float(work),defect=float(change+diss+conduction-work))
