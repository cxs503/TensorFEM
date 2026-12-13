import numpy as np
import pytest
import torch
from examples.adnum_c05 import path, relative
from tensorfem.shallow_shell_postbuckling import ShallowShellStrip


@pytest.mark.parametrize('curvature',[0.,.1])
@pytest.mark.parametrize('n',[8,16,32])
def test_critical_and_consistent_tangent(curvature,n):
    model=ShallowShellStrip(n,curvature=curvature)
    ref,mode=model.continuous_critical()
    assert mode==(1 if curvature==0 else 2)
    critical=model.critical()
    assert abs(critical/ref-1)<.001
    assert abs(model.critical(backend='ad')/critical-1)<1e-10
    assert abs(model.critical(backend='fd')/critical-1)<1e-6
    q=model.sine(mode,.01)
    d=torch.randn(q.shape,dtype=q.dtype,generator=torch.Generator().manual_seed(2))
    e,f,K=model.response(q,.001)
    for backend in ('fd','ad'):
        ee,ff,KK=model.response(q,.001,backend=backend)
        assert abs(float(e-ee))<1e-12 and relative(f,ff)<1e-10
        assert relative(K,KK)<1e-6
    eps=1e-6
    assert abs(float((model.energy(q+eps*d,.001)-model.energy(q-eps*d,.001))/(2*eps)-f@d))<1e-6
    assert relative((model.force(q+eps*d,.001)-model.force(q-eps*d,.001))/(2*eps),K@d)<1e-6


@pytest.mark.parametrize('backend',['analytic','fd','ad'])
def test_postbuckling_and_unstable_root(backend):
    model=ShallowShellStrip(8)
    out=path(model,backend)
    assert len(out['rows'])==8
    crit=model.critical()
    q=torch.zeros(len(model.free),dtype=torch.float64)
    before=q.clone()
    # Perfect, zero-displacement solution still satisfies force balance above buckling.
    _,bad=model.solve(1.2*crit/model.A,q,backend=backend,require_stable=False)
    assert bad['residual']==0 and bad['minimum_eigenvalue']<0
    with pytest.raises(RuntimeError,match='nonpositive tangent'):
        model.solve(1.2*crit/model.A,q,backend=backend)
    assert torch.equal(q,before)


def test_refinement_and_no_ad(monkeypatch):
    import tensorfem.shallow_shell_postbuckling as mod
    def forbidden(*a,**kw): raise AssertionError('AD called')
    monkeypatch.setattr(mod,'jacrev',forbidden)
    errors=[]
    for n in (8,16,32):
        m=ShallowShellStrip(n)
        errors.append(abs(m.critical()/m.continuous_critical()[0]-1))
    assert errors[2]<errors[1]<errors[0]
    assert min(np.log2(np.array(errors[:-1])/errors[1:]))>3.8
    path(ShallowShellStrip(8),'fd')
    with pytest.raises(ValueError): ShallowShellStrip(1)
