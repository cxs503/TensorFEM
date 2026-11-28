import time, sys
sys.path.insert(0, "src")
import numpy as np

# Q4 runtime probe
t0 = time.time()
from tensorfem.continuum_benchmarks import cook_membrane
from tensorfem.continuum import solve_continuum
for n in (8, 16, 32, 64):
    t0 = time.time()
    model, dof = cook_membrane(n)
    res = solve_continuum(model)
    u = res.displacement.detach().cpu().numpy()
    print(f"Q4 n={n:3d} ndof={2*len(model.nodes):6d} uy_mid={u[dof]:.6f} wall={time.time()-t0:.2f}s", flush=True)

# Q8 runtime probe
t0 = time.time()
from tensorfem import cook_stress_reference as csr
for n in (8, 16, 32, 64):
    t0 = time.time()
    sol = csr.solve_q8(n)
    pd = csr.probe_displacement(sol)
    print(f"Q8 n={n:3d} uy_mid={pd['value']:.6f} wall={time.time()-t0:.2f}s", flush=True)
