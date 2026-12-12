import pytest
import torch
from tensorfem.j2_plane_stress import (
    J2PlaneStressMaterial, MembraneState, plane_stress_return, _return_3d, _tangent_3d,
)
from tensorfem.j2_ad_tangent import j2_ad_tangent
D = torch.float64
MAT = J2PlaneStressMaterial(210000., .3, 250., 2000.)

@pytest.mark.parametrize('hardening',[0.,2000.,100000.])
def test_smooth_branches_and_hydrostatic(hardening):
    mat = J2PlaneStressMaterial(210000., .3, 250., hardening)
    gen = torch.Generator().manual_seed(4)
    e = .006*torch.randn(32,3,3,dtype=D,generator=gen)
    e = (e+e.transpose(-1,-2))/2
    e[:2] = torch.stack((torch.zeros(3,3,dtype=D), .002*torch.eye(3,dtype=D)))
    s = MembraneState.virgin(32)
    dg = _return_3d(mat,e,s.plastic_strain,s.alpha)[3]
    a = _tangent_3d(mat,e,s.plastic_strain,dg)
    b = j2_ad_tangent(_return_3d,mat,e,s.plastic_strain,s.alpha)
    torch.testing.assert_close(a,b,atol=1e-8,rtol=1e-11)
    assert torch.isfinite(b).all()

@pytest.mark.parametrize('scale',[.0001,.003,.012])
def test_condensed_directional_fd(scale):
    g=torch.Generator().manual_seed(9)
    e = scale*torch.randn(12,3,dtype=D,generator=g)
    state=MembraneState.virgin(len(e))
    a=plane_stress_return(MAT,e,state)
    b=plane_stress_return(MAT,e,state,derivative_backend='ad')
    assert a[4]['sigma_zz_max_abs'] < 1e-9*MAT.yield_stress
    assert b[4]['sigma_zz_max_abs'] < 1e-9*MAT.yield_stress
    torch.testing.assert_close(a[0],b[0],atol=1e-9,rtol=1e-10)
    torch.testing.assert_close(a[3],b[3],atol=1e-7,rtol=1e-10)
    v=torch.randn(e.shape,dtype=D,generator=g); h=1e-8
    fd=(plane_stress_return(MAT,e+h*v,state)[0]-plane_stress_return(MAT,e-h*v,state)[0])/(2*h)
    d=(b[3]@v[...,None]).squeeze(-1)
    assert torch.linalg.vector_norm(d-fd)/torch.linalg.vector_norm(d)<1e-7

@pytest.mark.parametrize('mode',['analytic','ad'])
def test_monotone_reference_and_unload(mode):
    mat=MAT; state=MembraneState.virgin(1); peak=.012
    def step(x,stress,alpha,st):
        y=-mat.poisson*stress/mat.young-.5*alpha
        return plane_stress_return(mat,torch.tensor([[x,y,0]],dtype=D),st,derivative_backend=mode)
    for x in torch.linspace(0.,peak,21,dtype=D).tolist():
        alpha=max(0.,(mat.young*x-mat.yield_stress)/(mat.young+mat.hardening))
        stress=mat.yield_stress+mat.hardening*alpha if alpha else mat.young*x
        got=step(x,stress,alpha,state)
        assert abs(float(got[0][0,0])-stress)<1e-7
        assert abs(float(got[0][0,1]))<1e-7
        assert float(got[2].min())>=0
        state=got[1]
    delta=stress/(2*mat.young); got=step(peak-delta,stress/2,alpha,state)
    assert abs(float(got[0][0,0])-stress/2)<1e-7
    assert abs(float(got[1].alpha)-alpha)<1e-10
    assert abs(float(got[2]))<1e-10

def test_non_ad_path(monkeypatch):
    import tensorfem.j2_ad_tangent as mod
    def forbidden(*a,**kw): raise AssertionError('AD called')
    monkeypatch.setattr(mod,'jacrev',forbidden)
    out=plane_stress_return(MAT,torch.tensor([[.004,0.,.001]],dtype=D),MembraneState.virgin(1))
    assert out[4]['sigma_zz_max_abs']<1e-7
