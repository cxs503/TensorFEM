"""FD step sensitivity and independent-process local tangent RSS probes."""
import json
import resource
import subprocess
import sys
from pathlib import Path
import torch
from tensorfem.coupled_thermoelastic_line import Material,element_residual,element_jacobian
from examples.adnum_c19 import relative

D=torch.float64

def probe(n,mode):
    torch.set_num_threads(1);mat=Material()
    q=torch.randn(n,4,dtype=D,generator=torch.Generator().manual_seed(42))*.02;old=.9*q;h=torch.full((n,),1/64,dtype=D)
    for _ in range(3): element_jacobian(q[:32],old[:32],h[:32],mat,.01,backend=mode)
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out=element_jacobian(q,old,h,mat,.01,backend=mode)
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(elements=n,backend=mode,baseline_kib=before,peak_kib=after,delta_kib=after-before,output_bytes=out.numel()*out.element_size())


def sweep():
    out=[];torch.set_num_threads(1)
    for eta in (0.,4.):
        for alpha in (0.,.005,.02):
            mat=Material(expansion=alpha,nonlinearity=eta)
            q=torch.randn(32,4,dtype=D,generator=torch.Generator().manual_seed(3))*.02;old=q*.7;h=torch.linspace(.02,.1,len(q),dtype=D)
            a=element_jacobian(q,old,h,mat,.03);v=torch.cos(q)
            for eps in (1e-3,1e-4,1e-5,1e-6,1e-7):
                b=element_jacobian(q,old,h,mat,.03,backend='fd',fd_step=eps)
                fd=(element_residual(q+eps*v,old,h,mat,.03)-element_residual(q-eps*v,old,h,mat,.03))/(2*eps)
                out.append(dict(eta=eta,alpha=alpha,eps=eps,direction_error=relative((a@v[...,None]).squeeze(-1),fd),entry_gate=bool(torch.allclose(a,b,rtol=1e-8,atol=1e-8))))
    return out


if __name__=='__main__':
    if len(sys.argv)==3: print(json.dumps(probe(int(sys.argv[1]),sys.argv[2])))
    else:
        Path('fd_sweep.json').write_text(json.dumps(sweep(),indent=2)+'\n')
        rows=[]
        for n in (4096,32768):
            for mode in ('analytic','fd','ad'):
                row=json.loads(subprocess.check_output([sys.executable,'-m','examples.adnum_c19_diagnostics',str(n),mode],text=True));rows.append(row);print(row,flush=True)
        Path('c19_memory.json').write_text(json.dumps(rows,indent=2)+'\n')
