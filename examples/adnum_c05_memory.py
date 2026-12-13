"""Independent CPU-process RSS high-water measurement for one shell Hessian."""
import json
import resource
import subprocess
import sys
from pathlib import Path

import torch
from tensorfem.shallow_shell_postbuckling import ShallowShellStrip


def probe(n, backend):
    torch.set_num_threads(1)
    warm=ShallowShellStrip(8)
    for _ in range(3):
        warm.response(warm.sine(2,.01),.001,backend=backend)
    model=ShallowShellStrip(n)
    q=model.sine(2,.01)
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    _,_,K=model.response(q,.001,backend=backend)
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(elements=n,backend=backend,baseline_kib=before,peak_kib=after,
                delta_kib=after-before,output_bytes=K.numel()*K.element_size())


if __name__=='__main__':
    if len(sys.argv)==3:
        print(json.dumps(probe(int(sys.argv[1]),sys.argv[2])))
    else:
        rows=[]
        for n in (32,128,256):
            for backend in ('analytic','fd','ad'):
                row=json.loads(subprocess.check_output([sys.executable,'-m',
                    'examples.adnum_c05_memory',str(n),backend],text=True))
                rows.append(row)
                print(row,flush=True)
        Path('c05_memory.json').write_text(json.dumps(rows,indent=2)+'\n')
