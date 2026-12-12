"""C06 FD step sweep and Gauss-point branch-crossing diagnostic."""
import json
from pathlib import Path
import numpy as np
import torch
from tensorfem.phase_field_fracture import assemble
from examples.adnum_c06 import mixed_state


def main():
    torch.set_num_threads(1)
    out=[]
    for n in (8,16,32):
        p,u,d,h=mixed_state(n,void=True)
        r0,k0,_=assemble(p,u,d,h); nu=2*p.n_nodes
        q=torch.cat((torch.as_tensor(u)[p.element_u_dofs],torch.as_tensor(d)[p.element_d_dofs-nu]),1)
        hist=torch.as_tensor(h)
        for eps in (1e-5,1e-6,1e-7,1e-8,1e-9):
            _,k,_=assemble(p,u,d,h,derivative_backend='fd',fd_step=eps)
            errors=[]
            for rr in (slice(None,nu),slice(nu,None)):
                for cc in (slice(None,nu),slice(nu,None)):
                    a,b=k0[rr,cc],k[rr,cc]
                    errors.append(float(np.linalg.norm((a-b).data)/max(np.linalg.norm(a.data),1e-30)))
            delta=eps*q.abs().amax(-1).clamp_min(1.)[:,None,None]*torch.eye(12,dtype=q.dtype)
            ep=torch.einsum('mgij,msj->msgi',p._b,(q[:,None]+delta)[...,:8])
            em=torch.einsum('mgij,msj->msgi',p._b,(q[:,None]-delta)[...,:8])
            trp=ep[...,0]+ep[...,1]; trm=em[...,0]+em[...,1]
            hp=p.split(ep)[0]>hist[:,None]; hm=p.split(em)[0]>hist[:,None]
            keep=p._keep[:,None].bool()
            row=dict(elements=p.n_elem,eps=eps,block_errors=errors,passed=max(errors)<1e-5,
                     volumetric_switches=int((((trp>=0)!=(trm>=0))&keep).sum()),
                     history_switches=int(((hp!=hm)&keep).sum()))
            out.append(row);print(row,flush=True)
    Path('fd_branch_sweep.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
