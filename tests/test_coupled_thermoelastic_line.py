import pytest
import torch
from tensorfem.coupled_thermoelastic_line import Material,ThermoelasticLine,element_residual,element_jacobian
from examples.adnum_c19 import trajectory,initial,relative

D=torch.float64


@pytest.mark.parametrize('eta',[0.,4.])
@pytest.mark.parametrize('alpha',[0.,.005,.02])
def test_all_four_blocks(eta,alpha):
    mat=Material(expansion=alpha,nonlinearity=eta)
    q=torch.randn(32,4,dtype=D,generator=torch.Generator().manual_seed(3))*.02;old=q*.7;h=torch.linspace(.02,.1,len(q),dtype=D)
    a=element_jacobian(q,old,h,mat,.03)
    for mode in ('fd','ad'):
        b=element_jacobian(q,old,h,mat,.03,backend=mode)
        torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-8)
    # Thermodynamic reciprocal cross-coupling, including time and Tref scaling.
    torch.testing.assert_close(a[:,2:,:2],-mat.reference_temperature/.03*a[:,:2,2:].transpose(1,2))
    v=torch.cos(q);eps=1e-5
    fd=(element_residual(q+eps*v,old,h,mat,.03)-element_residual(q-eps*v,old,h,mat,.03))/(2*eps)
    assert relative((a@v[...,None]).squeeze(-1),fd)<1e-8


@pytest.mark.parametrize('mode',['analytic','ad','fd'])
def test_manufactured_and_energy(mode):
    r=trajectory(16,Material(),mode,'monolithic',steps=4)
    assert max(r['theta_error'],r['u_error'])<.04
    assert max(x['residual'] for x in r['history'])<=1e-10
    assert max(x['relative_balance_defect'] for x in r['history'])<1e-7


def test_zero_load_decay_and_refinement():
    errs=[]
    for n in (16,32,64):
        r=trajectory(n,Material(nonlinearity=0.),'analytic','monolithic',steps=n,manufactured=False)
        errs.append(r['theta_error'])
        assert all(x['change']<0 and x['conduction']>=0 and x['numerical_dissipation']>=0 for x in r['history'])
    assert errs[2]<errs[1]<errs[0]


def test_zero_coupling_and_no_ad(monkeypatch):
    import tensorfem.coupled_thermoelastic_line as mod
    def forbidden(*a,**kw):raise AssertionError('AD invoked')
    monkeypatch.setattr(mod,'jacrev',forbidden)
    m=ThermoelasticLine(torch.linspace(0,1,9,dtype=D),Material(expansion=0.,nonlinearity=0.))
    z=initial(m);j=m.jacobian(z,z,.02).toarray();assert not j[:m.n,m.n:].any() and not j[m.n:,:m.n].any()
    # Independent closed-form LINE2 K,C assembly as in uncoupled thermal solver.
    n=m.n;h=1/(n-1);K=torch.zeros(n,n,dtype=D);C=K.clone()
    for i in range(n-1):
        K[i:i+2,i:i+2]+=m.mat.conductivity/h*torch.tensor([[1.,-1.],[-1.,1.]],dtype=D)
        C[i:i+2,i:i+2]+=m.mat.heat_capacity*h/6*torch.tensor([[2.,1.],[1.,2.]],dtype=D)
    ref=torch.linalg.solve((C/.02+K)[1:-1,1:-1],(C@z[n:]/.02)[1:-1])
    for mode in ('analytic','fd'):
        out,_=m.step(z,.02,torch.zeros_like(z),backend=mode)
        torch.testing.assert_close(out[n+1:-1],ref,atol=1e-12,rtol=1e-10)


def test_failure_transactional():
    m=ThermoelasticLine(torch.linspace(0,1,17,dtype=D));z=initial(m);before=z.clone()
    with pytest.raises(RuntimeError,match='did not converge'):
        m.step(z,.1,torch.zeros_like(z),max_iterations=1,tol=1e-15)
    assert torch.equal(z,before)


def test_strong_coupling_monolithic_vs_staggered():
    mat=Material(); m=ThermoelasticLine(torch.linspace(0,1,17,dtype=D),mat)
    from examples.adnum_c19 import manufactured_load
    z=initial(m);before=z.clone(); dt=.0125; load=manufactured_load(m,dt)
    out,info=m.step(z,dt,load,backend='ad')
    assert info['residual']<=1e-10
    with pytest.raises(RuntimeError,match='staggered'):
        m.step(z,dt,load,coupling='staggered')
    assert torch.equal(z,before)
