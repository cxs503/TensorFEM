"""Regression for #1566; analytic constrained NH and real TET4 path."""
import math
import pytest
import torch
from tensorfem.nonlinear_step import InadmissibleTrialError, NonlinearConvergenceError, StepState, solve_adaptive
from tensorfem.finite_strain_elasticity import FiniteStrainTet4Model, solve_finite_elastic_path

@pytest.mark.parametrize("load", [-200., -100., 100.])
@pytest.mark.parametrize("line_search", [True, False])
def test_domain_recovery_and_history(load, line_search):
    q = load / 50
    exact = 2 / (math.sqrt(q*q+4)-q) if q < 0 else (q+math.sqrt(q*q+4))/2
    rejected = []
    def evaluate(u, factor, state):
        state["calls"][0] += 1
        s = 1 + u[0]
        if s <= torch.finfo(u.dtype).eps:
            rejected.append(float(s))
            raise InadmissibleTrialError("invalid J")
        p = 50*(s-1/s)
        k = 50*(1+1/s**2)
        return (factor*load-p).reshape(1), k.reshape(1,1), state
    initial = StepState(0., torch.zeros(1,dtype=torch.float64), {"calls":[0]})
    result = solve_adaptive(evaluate,initial,initial_increment=1.,maximum_increment=1.,
                            tolerance=1e-12,line_search=line_search)
    s = 1 + float(result.displacement[0])
    assert s > 0 and abs(s-exact) < 1e-10
    assert abs(50*(s-1/s)-load) < 1e-8
    assert initial.material_state == {"calls":[0]}
    assert result.material_state["calls"][0] == len(result.history)
    if load < 0:
        assert rejected

def test_only_typed_domain_errors_recover():
    initial = StepState(0.,torch.zeros(1,dtype=torch.float64))
    def unrelated(*args):
        raise ValueError("unrelated input error")
    def impossible(*args):
        raise InadmissibleTrialError("invalid J")
    with pytest.raises(ValueError,match="unrelated input error") as err:
        solve_adaptive(unrelated,initial)
    assert type(err.value) is ValueError
    with pytest.raises(NonlinearConvergenceError,match="minimum increment exhausted"):
        solve_adaptive(impossible,initial,initial_increment=1.,maximum_increment=1.,minimum_increment=.25)

@pytest.mark.parametrize("load", [-200., -100., 100.])
@pytest.mark.parametrize("backend", ["legacy","analytic","ad_batch"])
def test_constrained_production_tet4_path(load,backend):
    x = torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=torch.float64)
    # Only node 1 x is free; F=diag(s,1,1), reference volume=1/6.
    model = FiniteStrainTet4Model(x,torch.tensor([[0,1,2,3]]),100.,0.,
                                  torch.tensor([i for i in range(12) if i != 3]))
    force = torch.zeros(12,dtype=x.dtype)
    force[3] = load/6
    out, = solve_finite_elastic_path(model,force,[1.],initial_increment=1.,
                        maximum_increment=1.,tolerance=1e-12,derivative_backend=backend)
    q = load/50
    exact = 2/(math.sqrt(q*q+4)-q) if q < 0 else (q+math.sqrt(q*q+4))/2
    assert abs(1+float(out.displacement[3])-exact) < 1e-10
    assert abs(float(out.reaction[3])) < 1e-8
    assert bool(torch.all(out.jacobian > torch.finfo(x.dtype).eps))
