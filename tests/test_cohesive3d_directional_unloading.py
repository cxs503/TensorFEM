"""Regression for #1549: consistent tangent of current-direction envelope only.

Does NOT certify thermodynamic irreversibility under rotating mode mix.
"""
import pytest
import torch
from tensorfem.cohesive3d import BKCohesive3DLaw

def law():
    return BKCohesive3DLaw(1e12,4e11,5e6,3e6,500,1200,1.6)

POINTS = [
    ([4e-5,5e-5,2e-5],1.5e-4),
    ([5e-5,3e-5,4e-5],1.5e-4),
    ([2e-5,5e-5,5e-5],1.5e-4),
    ([4e-5,5e-5,2e-5],0.),
    ([1e-6,2e-6,1e-6],0.),
    ([4e-5,5e-5,2e-5],.002),
    ([-4e-5,5e-5,2e-5],1.5e-4),
]

@pytest.mark.parametrize("v,h", POINTS)
def test_bk_directional_tangent(v,h):
    model=law()
    x=torch.tensor(v,dtype=torch.float64)
    hist=torch.tensor(h,dtype=torch.float64)
    out=model.update(x,hist)
    ad=torch.autograd.functional.jacobian(lambda y:model.update(y,hist).traction,x)
    scale=ad.abs().max().clamp(min=1.)
    assert (out.tangent-ad).abs().max()/scale < 1e-12
    for step in (1e-8,1e-9,1e-10):
        fd=torch.stack([(model.update(x+step*e,hist).traction-model.update(x-step*e,hist).traction)/(2*step) for e in torch.eye(3,dtype=x.dtype)],dim=1)
        assert (out.tangent-fd).abs().max()/fd.abs().max().clamp(min=1.) < 1e-6

def test_bk_mixed_branch_batch():
    model=law()
    x=torch.tensor([v for v,h in POINTS]+[[0.,0.,0.]],dtype=torch.float64)
    hist=torch.tensor([h for v,h in POINTS]+[0.],dtype=torch.float64)
    batch=model.update(x,hist).tangent
    scalar=torch.stack([model.update(a,b).tangent for a,b in zip(x,hist)])
    assert torch.isfinite(batch).all()
    assert (batch-scalar).abs().max()/scalar.abs().max().clamp(min=1.) < 1e-12
