"""Proportional Q4 reload: independent closed-form displacement and work."""
import pytest
import torch
from tensorfem.j2_plane_stress import J2PlaneStressMaterial, make_problem, run_path

@pytest.mark.parametrize('n',[16,32])
@pytest.mark.parametrize('sign',[1,-1])
@pytest.mark.parametrize('backend',['analytic','ad'])
def test_yield_restart(n,sign,backend):
    p = make_problem([[0.,0.],[1.,0.],[0.,1.],[1.,1.]], [[0,1,3,2]], 1.,
                     J2PlaneStressMaterial(1000.,.3,2.,100.), [0,4,1])
    targets = []
    for i in range(1,n+1):
        f = torch.zeros(p.n_dofs,dtype=torch.float64)
        f[[2,6]] = sign*3*i/n/2
        targets.append({'fext':f})
    out = run_path(p,targets,derivative_backend=backend,response_dofs=[2])
    assert len(out['history'])==n and all(h['converged'] for h in out['history'])
    for i,h in enumerate(out['history'],1):
        sigma=3*i/n
        alpha=max(0.,(sigma-2)/100)
        assert abs(h['response'][0]-sign*(sigma/1000+alpha))<1e-9
        assert abs(h['max_alpha']-alpha)<1e-9
        assert h['residual']<=1e-11
        assert abs(h['plastic_work_incremental']-(2*alpha+50*alpha**2))<1e-9
    error=sum(max(0.,2-3*i/n)*max(0.,3*(i+1)/n-2)/200 for i in range(n))
    assert abs(out['external_work']-(.0295-error))<1e-9
