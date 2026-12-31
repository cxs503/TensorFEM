import json
from pathlib import Path
import pytest
import torch
from tensorfem.j2_plane_stress import J2PlaneStressMaterial, MembraneState, make_problem, solve_step

def history(n, backend):
    nodes = torch.tensor([(i/n,j/n) for j in range(n+1) for i in range(n+1)], dtype=torch.float64)
    elements = [[j*(n+1)+i,j*(n+1)+i+1,(j+1)*(n+1)+i+1,(j+1)*(n+1)+i] for j in range(n) for i in range(n)]
    left = torch.where(nodes[:,0] == 0)[0]
    right = torch.where(nodes[:,0] == 1)[0]
    fixed = torch.cat((2*left, torch.tensor([1])))
    E,nu,Y,H=1000.,.3,2.,100.
    p=make_problem(nodes,elements,1.,J2PlaneStressMaterial(E,nu,Y,H),fixed)
    state=MembraneState.virgin(p.n_gauss)
    u=torch.zeros(p.n_dofs,dtype=torch.float64)
    a=ep=0.
    rows=[]
    for sigma in [1.,3.,1.,0.,-2.,-4.,-1.,0.,4.5]:
        olda=a
        da=max(0.,(abs(sigma)-Y-H*a)/H)
        a+=da
        ep+=(1 if sigma>=0 else -1)*da
        expected=torch.stack(((sigma/E+ep)*nodes[:,0],(-nu*sigma/E-ep/2)*nodes[:,1]),dim=1).flatten()
        force=torch.zeros_like(u)
        force[2*right]=sigma/n
        force[2*right[[0,-1]]]*=.5
        before=state.clone()
        u,r,ok=solve_step(p,state,u,fext=force,derivative_backend=backend)
        assert ok, (n,backend,sigma,r.residual_norm)
        assert r.residual_norm<=1e-11
        torch.testing.assert_close(u,expected,atol=1e-9,rtol=1e-8)
        torch.testing.assert_close(r.state.alpha,torch.full_like(state.alpha,a),atol=1e-9,rtol=1e-8)
        torch.testing.assert_close(r.state.plastic_strain[:,0,0],torch.full_like(state.alpha,ep),atol=1e-9,rtol=1e-8)
        expected_work=Y*(a-olda)+.5*H*(a*a-olda*olda)
        work=float((r.dWp*p.kinematics.weight).sum())
        assert abs(work-expected_work)<1e-9
        for key in ('alpha','plastic_strain','eps_zz'):
            assert torch.equal(getattr(state,key),getattr(before,key))
        rows.append(dict(n=n,backend=backend,sigma=sigma,alpha=a,plastic_x=ep,ux=float(u[2*right[0]]),max_u_error=float((u-expected).abs().max()),max_alpha_error=float((r.state.alpha-a).abs().max()),work=work,work_error=abs(work-expected_work),residual=r.residual_norm))
        state=r.state
    return rows

@pytest.mark.parametrize('n',[1,2,4])
@pytest.mark.parametrize('backend',['analytic','ad'])
def test_load_unload_reverse(n,backend):
    history(n,backend)

if __name__=='__main__':
    rows=[r for n in [1,2,4] for b in ['analytic','ad'] for r in history(n,b)]
    Path('history.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('rows',len(rows),{k:max(r[k] for r in rows) for k in ['max_u_error','max_alpha_error','work_error','residual']})
