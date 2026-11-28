import time, sys
sys.path.insert(0, "src")
import numpy as np
from tensorfem import cook_stress_reference as csr
for n in (8, 16):
    t0 = time.time()
    sol = csr.solve_q8(n)
    pd = csr.probe_displacement(sol)
    print(f"Q8 n={n:3d} uy_mid={pd['value']:.6f} wall={time.time()-t0:.2f}s", flush=True)
