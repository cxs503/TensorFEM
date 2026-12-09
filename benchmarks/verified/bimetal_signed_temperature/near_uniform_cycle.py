import math
import json
import torch
from tensorfem.bimetal_thermoelastic import BimetalCase, solve_bimetal_strip

torch.set_num_threads(1)
rows = []
for ratio in (1 - 3e-12, 1 + 3e-12):
    for dt in (-100., 100.):
        case = BimetalCase(m=2., n=3., alpha1=1.2e-5, alpha2=1.2e-5, dT=dt)
        nx = 48
        state = solve_bimetal_strip(case, nx, 2, grading=ratio, sliding_left_edge=True)
        weights = [ratio**i for i in range(nx)]
        edges = [math.fsum(weights[:i])/math.fsum(weights) for i in range(nx+1)]
        grid_error = max(abs(v/case.length-u) for v,u in zip(state.mesh.x_lines.tolist(), edges, strict=True))
        strain = case.alpha1 * dt
        u = state.displacement.reshape(-1,2)
        error = float((u-strain*state.mesh.nodes).abs().max())/(abs(strain)*case.length)
        stress = float(state.gauss_sigma_xx.abs().max())/(abs(strain)*max(case.E1,case.E2))
        rows.append(dict(ratio=ratio,delta_K=dt,grid_error=grid_error,displacement_error=error,
                         stress_error=stress,coordinates=state.mesh.nodes.tolist(), displacement=u.tolist(),
                         axial_stress=state.gauss_sigma_xx.tolist(),passed=grid_error<1e-14 and max(error,stress)<1e-8))
print(json.dumps(rows,allow_nan=False))
raise SystemExit(0 if all(r['passed'] for r in rows) else 1)
