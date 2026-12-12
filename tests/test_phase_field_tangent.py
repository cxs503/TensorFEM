import numpy as np
import pytest
import torch
from tensorfem.phase_field_fracture import PhaseFieldProblem,PhaseFieldSolver,assemble,structured_quad_mesh
from examples.adnum_c06 import mixed_state,trajectory

@pytest.mark.parametrize('void',[False,True])
@pytest.mark.parametrize('history',['mixed','active','inactive'])
def test_cross_blocks(void,history):
    p,u,d,h=mixed_state(3,void=void)
    if history=='active':h=np.zeros_like(h)
    if history=='inactive':h=3*p.split(p.strain(u))[0].numpy()+.001
    r,k,_=assemble(p,u,d,h);ra,ka,_=assemble(p,u,d,h,derivative_backend='ad')
    np.testing.assert_allclose(r,ra,rtol=0,atol=0)
    n=2*p.n_nodes
    for rr in (slice(None,n),slice(n,None)):
        for cc in (slice(None,n),slice(n,None)):
            a,b=k[rr,cc],ka[rr,cc]
            assert np.linalg.norm((a-b).data)<1e-11*max(1.,np.linalg.norm(a.data))
    v=np.random.default_rng(12).standard_normal(p.n_dof);eps=1e-8
    rp=assemble(p,u+eps*v[:n],d+eps*v[n:],h)[0];rm=assemble(p,u-eps*v[:n],d-eps*v[n:],h)[0]
    numerical=(rp-rm)/(2*eps);analytic=k@v
    assert np.linalg.norm(numerical-analytic)<1e-7*np.linalg.norm(analytic)
    if history=='inactive': assert np.linalg.norm(ka[n:,:n].data)==0


def test_void_residual_and_tangent_zero():
    x,c=structured_quad_mesh(0,1,0,1,2,2)
    p=PhaseFieldProblem(x,c,1000.,.3,.001,.1,void_elements=np.arange(len(c)))
    for mode in ('analytic','fd','ad'):
        r,k,_=assemble(p,np.zeros(2*p.n_nodes),np.linspace(.1,.3,p.n_nodes),np.ones((p.n_elem,4)),derivative_backend=mode)
        assert not r.any() and not k.data.any()


def test_tie_branch():
    p,u,d,h=mixed_state(3)
    u[:]=0;h[:]=0
    _,k,_=assemble(p,u,d,h);_,ka,_=assemble(p,u,d,h,derivative_backend='ad')
    np.testing.assert_allclose(k.toarray(),ka.toarray(),atol=1e-10,rtol=1e-12)
    assert np.linalg.norm(ka[2*p.n_nodes:,:2*p.n_nodes].data)==0

@pytest.mark.parametrize('mode',['analytic','fd','ad'])
def test_load_unload_closed_form(mode):
    h=trajectory(4,mode)
    assert len(h)==7
    assert h[3]['damage']==pytest.approx(h[4]['damage'],abs=1e-10)
    assert h[4]['damage']==pytest.approx(h[5]['damage'],abs=1e-10)
    assert h[-1]['damage']>h[5]['damage']


def test_nonad_and_invalid(monkeypatch):
    import tensorfem.phase_field_tangent as mod
    def forbidden(*a,**kw):raise AssertionError('AD invoked')
    monkeypatch.setattr(mod,'jacrev',forbidden)
    p,u,d,h=mixed_state(3)
    assemble(p,u,d,h);assemble(p,u,d,h,derivative_backend='fd')
    with pytest.raises(ValueError,match='unknown'):assemble(p,u,d,h,derivative_backend='other')
    with pytest.raises(ValueError,match='history'):assemble(p,u,d,h[:1])
