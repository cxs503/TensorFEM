"""Independent AT2 path checks; run with the real tensorfem package or replay."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from tensorfem.phase_field_fracture import PhaseFieldProblem, structured_quad_mesh, assemble
from tensorfem.phase_field_box_path import initialize_box_path, advance_box_path, run_box_load_path


def case(n, heterogeneous):
    nodes, els = structured_quad_mesh(0,1,0,1,n,1)
    p = PhaseFieldProblem(nodes,els,E=1000.,nu=.3,Gc=.5,l=.1)
    def bc(e):
        fixed = {2*i+1:0. for i in range(p.n_nodes)}
        fixed.update({2*i:e*float(x) for i,(x,y) in enumerate(nodes) if x in (0.,1.)})
        return fixed
    H=np.zeros((p.n_elem,4))
    if heterogeneous: H[:n//2]=10.
    s=initialize_box_path(p,np.zeros(2*p.n_nodes),np.zeros(p.n_nodes),H,bc(0.))
    first=next(run_box_load_path(p,s,[bc(.01)]))
    right=np.flatnonzero(nodes[:,0]==1.)*2
    first_ref=.005*sum(first.reaction[right]+s.reaction[right])
    assert abs(first.work-first_ref)<1e-10 and first.work>0
    before=[x.copy() for x in (first.u,first.damage,first.history,first.reaction)]
    old=(first.work,first.elastic,first.fracture,first.steps)
    if heterogeneous:
        with pytest.raises(RuntimeError,match='no state committed'):
            list(run_box_load_path(p,first,[bc(.08)],max_iter=1))
    with pytest.raises(ValueError,match='constraint set changed'):
        advance_box_path(p,first,{})
    retry=list(run_box_load_path(p,first,[bc(.08),bc(0.)],max_iter=500))
    clean=[advance_box_path(p,first,bc(.08),max_iter=500)]
    clean.append(advance_box_path(p,clean[-1],bc(0.),max_iter=500))
    work_error=0.; previous=first; strain=.01
    for i,(a,b) in enumerate(zip(retry,clean)):
        for k in ('u','damage','history','reaction'):
            assert np.array_equal(getattr(a,k),getattr(b,k))
            assert not getattr(a,k).flags.writeable
        assert (a.work,a.elastic,a.fracture,a.steps)==(b.work,b.elastic,b.fracture,b.steps)
        e=[.08,0.][i]
        expected=previous.work+.5*sum(previous.reaction[right]+a.reaction[right])*(e-strain)
        work_error=max(work_error,abs(expected-a.work))
        assert np.all(a.damage>=previous.damage) and np.all(a.history>=previous.history)
        previous=a; strain=e
    assert retry[-1].work<retry[0].work and retry[-1].steps==3
    assert all(np.array_equal(x,y) for x,y in zip(before,(first.u,first.damage,first.history,first.reaction)))
    assert old==(first.work,first.elastic,first.fracture,first.steps)
    assert work_error<1e-10
    if not heterogeneous:
        M=p.E*(1-p.nu)/((1+p.nu)*(1-2*p.nu)); d=M*.08**2/(p.Gc/p.l+M*.08**2)
        assert np.max(abs(retry[-1].damage-d))<1e-10
    return dict(n=n,heterogeneous=heterogeneous,first_work=first.work,peak_work=retry[0].work,unloaded_work=retry[-1].work,work_error=work_error,rejected=heterogeneous,accepted=retry[-1].steps,retry_exact=True)


def run():
    torch.set_num_threads(1)
    return [case(n,h) for n in (2,4,8) for h in (False,True)]


def test_path():
    run()


if __name__=='__main__':
    data=run()
    Path(__file__).with_name('at2-box-path.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))
