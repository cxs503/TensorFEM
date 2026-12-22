"""Q4 Jacobian positivity must hold at the parent-square corners."""
import pytest
import torch
from tensorfem.j2_plane_stress import q4_kinematics


CASES = [
    ([(0,0),(1,0),(1,1),(0,1)], True),
    ([(0,0),(1,0),(1.5,1),(0,1)], True),
    ([(0,0),(1,0),(.5009765625,.5009765625),(0,1)], True),
    ([(0,0),(1,0),(.4,.4),(0,1)], False),
    ([(0,0),(1,0),(.5,.5),(0,1)], False),
    ([(0,0),(0,1),(1,1),(1,0)], False),
]
TRANSFORMS = [
    ([[1,0],[0,1]], [0,0]), ([[0,-1],[1,0]], [2,1]),
    ([[2,0],[0,.5]], [-1,2]), ([[1,1],[0,1]], [0,0]),
]


@pytest.mark.parametrize("coords,valid", CASES)
@pytest.mark.parametrize("a,t", TRANSFORMS)
def test_q4_corner_jacobian(coords,valid,a,t):
    dtype = torch.float64
    x = torch.tensor(coords,dtype=dtype) @ torch.tensor(a,dtype=dtype).T + torch.tensor(t,dtype=dtype)
    e = torch.tensor([[0,1,2,3]])
    if not valid:
        with pytest.raises(ValueError,match="non-positive Jacobian"):
            q4_kinematics(x,e,1.)
        return
    k = q4_kinematics(x,e,1.)
    assert k.det_j.shape == (1,4)
    assert k.b.shape == (1,4,3,8)
    area = .5*torch.sum(x[:,0]*x[:,1].roll(-1)-x[:,1]*x[:,0].roll(-1))
    assert abs(float(k.weight.sum()-area)) < 1e-10
    u = torch.stack((2*x[:,0]+3*x[:,1],-x[:,0]+4*x[:,1]),dim=1).reshape(8)
    assert float((k.b[0]@u-torch.tensor([2.,4.,2.],dtype=dtype)).abs().max()) < 1e-10


def test_q4_nonfinite_geometry():
    x = torch.tensor(CASES[0][0],dtype=torch.float64)
    x[2,0] = float("nan")
    with pytest.raises(ValueError,match="non-finite Jacobian"):
        q4_kinematics(x,torch.tensor([[0,1,2,3]]),1.)


def test_q4_batch_rejects_one_invalid_element():
    x = torch.tensor(CASES[0][0]+CASES[3][0],dtype=torch.float64)
    with pytest.raises(ValueError,match="non-positive Jacobian"):
        q4_kinematics(x,torch.tensor([[0,1,2,3],[4,5,6,7]]),1.)
