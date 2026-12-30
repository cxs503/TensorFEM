"""Run against TensorFEM #1579 candidate or the documented assembly replay."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from tensorfem.phase_field_fracture import PhaseFieldProblem, structured_quad_mesh
from tensorfem.phase_field_box_step import advance_box_step


def run_case(n):
    nodes, els = structured_quad_mesh(0, 1, 0, 1, n, 1)
    p = PhaseFieldProblem(nodes, els, E=1000., nu=.3, Gc=.5, l=.1)
    u = np.zeros(2*p.n_nodes); d = np.zeros(p.n_nodes); H = np.zeros((p.n_elem,4))
    M = p.E*(1-p.nu)/((1+p.nu)*(1-2*p.nu))
    peak = 0.; rows = []
    for strain in (.01,.05,0.,.03,.08,.01):
        fixed = {2*i+1:0. for i in range(p.n_nodes)}
        fixed.update({2*i:strain*float(x) for i,(x,y) in enumerate(nodes) if x in (0.,1.)})
        saved = [v.copy() for v in (u,d,H)]
        # Zero budget is a real rejected step, even after imposing trial BCs.
        with pytest.raises(RuntimeError, match='no state committed'):
            advance_box_step(p,u,d,H,fixed,max_iter=0)
        assert all(np.array_equal(a,b) for a,b in zip((u,d,H),saved))
        a = advance_box_step(p,u,d,H,fixed)
        b = advance_box_step(p,*saved,fixed)
        retry = max(float(np.max(abs(x-y))) for x,y in zip((a.u,a.damage,a.history,a.reaction),(b.u,b.damage,b.history,b.reaction)))
        peak = max(peak,strain)
        h = .5*M*peak**2
        ref = 2*h/(p.Gc/p.l+2*h)
        react = M*strain*((1-ref)**2+p.k_res)
        err = float(np.max(abs(a.damage-ref)))
        uerr = float(np.max(abs(a.u[::2]-strain*nodes[:,0])))
        rerr = abs(float(a.reaction[::2][nodes[:,0]==1.].sum())-react)
        assert err < 1e-10 and uerr < 1e-10 and rerr < 1e-8 and retry == 0
        assert np.all(a.damage >= d) and np.all(a.history >= H)
        assert all(np.array_equal(x,y) for x,y in zip((u,d,H),saved))
        rows.append(dict(n=n,strain=strain,damage=float(a.damage.max()),reference=ref,
                         damage_error=err,displacement_error=uerr,reaction_error=rerr,
                         eq=a.equilibrium_residual,kkt=a.kkt_residual,retry_error=retry,
                         iterations=a.iterations))
        u,d,H = a.u,a.damage,a.history
    # Heterogeneous state forces a real nonconverged iteration, not only zero budget.
    H = np.repeat(np.where(np.arange(n)<n//2,10.,.5)[:,None],4,axis=1)
    u = np.zeros_like(u); d = np.full_like(d,1/6)
    fixed = {2*i+1:0. for i in range(p.n_nodes)}
    fixed.update({2*i:.04*float(x) for i,(x,y) in enumerate(nodes) if x in (0.,1.)})
    saved = [v.copy() for v in (u,d,H)]
    with pytest.raises(RuntimeError,match='no state committed'):
        advance_box_step(p,u,d,H,fixed,max_iter=1)
    assert all(np.array_equal(a,b) for a,b in zip((u,d,H),saved))
    a = advance_box_step(p,u,d,H,fixed,max_iter=500)
    b = advance_box_step(p,*saved,fixed,max_iter=500)
    retry = max(float(np.max(abs(x-y))) for x,y in zip((a.u,a.damage,a.history,a.reaction),(b.u,b.damage,b.history,b.reaction)))
    assert retry == 0 and np.all(a.damage >= d) and a.equilibrium_residual <= 1e-9
    return rows, dict(n=n,iterations=a.iterations,retry_error=retry,eq=a.equilibrium_residual,kkt=a.kkt_residual,damage_min=float(a.damage.min()),damage_max=float(a.damage.max()))


def run():
    torch.set_num_threads(1)
    rows=[]; failures=[]
    for n in (2,4,8):
        a,b=run_case(n); rows.extend(a); failures.append(b)
    return dict(scope='candidate transactional driver with production assembly replay; not full package',rows=rows,rejected_iteration_retry=failures)


def test_transactional_step():
    run()


if __name__ == '__main__':
    data=run()
    Path(__file__).with_name('at2-transaction.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    print({k:max(r[k] for r in data['rows']) for k in ('damage_error','displacement_error','reaction_error','eq','kkt','retry_error','iterations')})
    print(data['rejected_iteration_retry'])
