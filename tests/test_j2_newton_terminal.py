import pytest
import torch
from tensorfem.j2_plane_stress import J2PlaneStressMaterial, MembraneState, make_problem, solve_step

@pytest.mark.parametrize('backend',['analytic','ad'])
@pytest.mark.parametrize('sigma,max_iter',[(1.,1),(3.,1),(3.,2),(4.5,3),(3.,40),(0.,0)])
def test_terminal_diagnostics(backend,sigma,max_iter):
    p=make_problem([[0,0],[1,0],[1,1],[0,1]],[[0,1,2,3]],1.,J2PlaneStressMaterial(1000.,.3,2.,100.),[0,1,6])
    st=MembraneState.virgin(p.n_gauss)
    before=st.clone()
    u=torch.zeros(p.n_dofs,dtype=torch.float64)
    f=torch.zeros_like(u); f[[2,4]]=sigma/2
    x,r,ok=solve_step(p,st,u,fext=f,derivative_backend=backend,max_iter=max_iter)
    free=torch.ones_like(u,dtype=torch.bool); free[p.fixed_dofs]=False
    actual=float((f-r.fint)[free].abs().max())/max(float(f.abs().max()),1e-30)
    assert abs(r.residual_norm-actual)<=1e-14
    assert ok == r.converged == (actual<=1e-11)
    assert 0<=r.iterations<=max_iter
    if not ok: assert r.iterations==max_iter
    if sigma==1.: assert r.iterations==1
    if sigma==3. and max_iter==40: assert r.iterations>1
    for key in ('alpha','plastic_strain','eps_zz'):
        assert torch.equal(getattr(st,key),getattr(before,key))
    assert torch.equal(u,torch.zeros_like(u))
    print(backend,sigma,max_iter,ok,r.residual_norm,r.iterations)
