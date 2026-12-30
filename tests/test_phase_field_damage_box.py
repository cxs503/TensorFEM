"""AT2 production assembly versus exact P1 and independent BVLS.
Run with TensorFEM src on PYTHONPATH; candidate solve_damage_box required.
Local qualification uses fingerprint-checked executable assembly excerpt.
This does not execute the coupled load driver or certify rollback.
"""
import json
from pathlib import Path
import numpy as np
import scipy
import torch
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import spsolve
from tensorfem.phase_field_fracture import PhaseFieldProblem, structured_quad_mesh, assemble
from tensorfem.phase_field_damage_box import solve_damage_box


def strip(n):
    A = np.zeros((n+1, n+1)); b = np.zeros(n+1)
    h = 1/n
    for e in range(n):
        H = 10. if e < n//2 else .5
        A[e:e+2, e:e+2] += h/6*(5+2*H)*np.array([[2,1],[1,2]]) + .05/h*np.array([[1,-1],[-1,1]])
        b[e:e+2] += H*h
    return A, b


def case(n, angle=0):
    nodes, els = structured_quad_mesh(0, 1, 0, 1, n, 1)
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = PhaseFieldProblem(nodes@rot.T, els, E=1000., nu=.3, Gc=.5, l=.1)
    u = np.zeros(2*p.n_nodes); old = np.full(p.n_nodes, 1/6)
    H = np.repeat(np.where(np.arange(n)<n//2, 10., .5)[:,None], 4, axis=1)
    R, K, _ = assemble(p, u, np.zeros(p.n_nodes), H)
    A = K[2*p.n_nodes:, 2*p.n_nodes:]; b = -R[2*p.n_nodes:]
    P = np.vstack((np.eye(n+1), np.eye(n+1)))
    Ar, br = strip(n)
    materr = float(np.max(abs(P.T@A@P-Ar))); rhserr = float(np.max(abs(P.T@b-br)))
    raw = spsolve(A, b); raw_ref = P@np.linalg.solve(Ar, br)
    L = np.linalg.cholesky(Ar)
    ref = P@lsq_linear(L.T, np.linalg.solve(L, br), bounds=(np.full(n+1,1/6),np.ones(n+1)), method='bvls',tol=1e-13).x
    result = solve_damage_box(p, u, H, old)
    solerr = float(np.max(abs(result.damage-ref)))
    rawerr = float(np.max(abs(raw-raw_ref)))
    drop = float(max(0.,np.max(old-raw)))
    assert materr < 1e-12 and rhserr < 1e-12 and rawerr < 1e-12
    assert solerr < 1e-9 and result.kkt_residual <= 1e-10 and np.all(result.damage >= old)
    if n == 2:
        assert drop > .17 and raw.min() < 0
        assert np.max(abs(result.damage[:3]-[.8728596329334565,.6432599493196236,1/6])) < 1e-10
    return dict(n=n,angle=angle,matrix_error=materr,rhs_error=rhserr,raw_error=rawerr,raw_min=float(raw.min()),raw_drop=drop,solution_error=solerr,kkt=result.kkt_residual,iterations=result.iterations,damage=result.damage[:n+1].tolist())


def controls():
    nodes, els = structured_quad_mesh(0,1,0,1,2,1)
    p = PhaseFieldProblem(nodes,els,E=1000.,nu=.3,Gc=.5,l=.1)
    u = np.zeros(2*p.n_nodes); H = np.array([[10.]*4,[.5]*4]); old = np.full(p.n_nodes,1/6)
    saved = [v.copy() for v in (u,H,old)]
    result = solve_damage_box(p,u,H,old,prescribed={0:.9,3:.9})
    assert result.damage[0] == .9 and result.damage[3] == .9 and result.kkt_residual <= 1e-10
    for kwargs, error in (({'prescribed':{0:0.}}, ValueError), ({'max_iter':0}, RuntimeError)):
        try: solve_damage_box(p,u,H,old,**kwargs)
        except error: pass
        else: raise AssertionError('must reject invalid bound or unconverged solve')
    assert all(np.array_equal(x,y) for x,y in zip((u,H,old),saved))
    return dict(prescribed_pass=True,invalid_bound_rejected=True,nonconvergence_rejected=True,inputs_unchanged=True)


def run():
    torch.set_num_threads(1)
    rows = [case(n,angle) for n in (2,4,8,16,32) for angle in (0,30,90)]
    return dict(scope='production assembly executable excerpt and candidate subproblem; not full package or load driver',base='0e10197491310d6231a055ceb4b8ca8620dfe7e0',torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,rows=rows,controls=controls())


def test_production_assembly_and_box():
    torch.set_num_threads(1)
    for n in (2,4,8,16,32):
        for angle in (0,30,90):
            case(n,angle)


def test_damage_box_controls():
    assert all(controls().values())


if __name__ == '__main__':
    data=run()
    Path(__file__).with_name('at2-production.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    print({k:max(r[k] for r in data['rows']) for k in ('matrix_error','rhs_error','raw_error','raw_drop','solution_error','kkt','iterations')})
    print(data['controls'])
