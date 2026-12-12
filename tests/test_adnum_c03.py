import pytest
import torch
from tensorfem.finite_strain_elasticity import assemble_finite_tet4, solve_finite_elastic_path
from tensorfem.neo_hookean_tangent import energy_piola_unchecked, neo_hookean_material_tangent
from examples.adnum_c03 import bar, relative

D=torch.float64

@pytest.mark.parametrize('poisson',[.0,.3,.45])
def test_material(poisson):
    gen=torch.Generator().manual_seed(17)
    F=torch.eye(3,dtype=D).expand(32,3,3)+.1*torch.randn(32,3,3,dtype=D,generator=gen)
    v=torch.randn(F.shape,dtype=D,generator=gen)
    A=neo_hookean_material_tangent(F,1000.,poisson)
    B=neo_hookean_material_tangent(F,1000.,poisson,backend='ad_batch')
    assert relative(A,B)<1e-12
    def p(q):
        return energy_piola_unchecked(q,1000.,poisson)[1]
    exact=torch.einsum('...iJkL,...kL->...iJ',A,v)
    fd=(p(F+1e-6*v)-p(F-1e-6*v))/2e-6
    assert relative(exact,fd)<1e-8
    torch.testing.assert_close(A,A.permute(0,3,4,1,2),rtol=1e-12,atol=1e-9)

@pytest.mark.parametrize('mode',['analytic','ad_batch'])
def test_equilibrium(mode):
    m,f,u,p=bar(2,1.5)
    expected=assemble_finite_tet4(m,u)
    got=assemble_finite_tet4(m,u,derivative_backend=mode)
    for a,b in zip(got,expected):
        torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-9)
    v=torch.cos(torch.arange(m.n_dofs,dtype=D)); eps=1e-6
    fp=assemble_finite_tet4(m,u+eps*v,tangent=False,derivative_backend=mode)[0]
    fm=assemble_finite_tet4(m,u-eps*v,tangent=False,derivative_backend=mode)[0]
    assert relative(got[1]@v,(fp-fm)/(2*eps))<1e-8
    result=solve_finite_elastic_path(m,f,[1.],derivative_backend=mode)[-1]
    assert relative(result.displacement,u)<1e-9
    assert float((result.first_piola[:,0,0]-p).abs().max()/abs(p))<1e-9

def test_no_ad(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('automatic differentiation called')
    monkeypatch.setattr('tensorfem.neo_hookean_tangent.jacrev',forbidden)
    monkeypatch.setattr(torch.autograd.functional,'jacobian',forbidden)
    m,f,u,_=bar(1,1.2)
    result=solve_finite_elastic_path(m,f,[1.],derivative_backend='analytic')[-1]
    assert relative(result.displacement,u)<1e-9

@pytest.mark.parametrize('mode',['analytic','ad_batch'])
def test_inversion(mode):
    F=torch.diag(torch.tensor([-1.,1.,1.],dtype=D))
    with pytest.raises(ValueError,match='inverted'):
        neo_hookean_material_tangent(F,1000.,.3,backend=mode)
