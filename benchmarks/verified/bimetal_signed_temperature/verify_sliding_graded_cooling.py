"""Compare the complete sliding-edge FE displacement field with uniform thermal expansion."""
import json
from tensorfem.bimetal_thermoelastic import BimetalCase, solve_bimetal_strip
import torch

torch.set_num_threads(1)
rows = []
for m, n in ((2., 3.), (.5, 1/3)):
    for nx in (12, 24, 48):
        case = BimetalCase(m=m, n=n, alpha1=1.2e-5, alpha2=1.2e-5, dT=-100.)
        state = solve_bimetal_strip(case, nx, 2, sliding_left_edge=True, grading=1.15)
        strain = case.alpha1 * case.dT
        u = state.displacement.reshape(-1, 2)
        u_error = float((u - strain * state.mesh.nodes).abs().max()) / (abs(strain) * case.length)
        s_error = float(state.gauss_sigma_xx.abs().max()) / (abs(strain) * max(case.E1, case.E2))
        rows.append(dict(m=m, n=n, delta_K=case.dT, grading=1.15, nx=nx, ny_per_layer=2, displacement_error=u_error,
                         axial_stress_error=s_error, coordinates=state.mesh.nodes.tolist(),
                         displacement=u.tolist(), axial_stress_pa=state.gauss_sigma_xx.tolist(),
                         passed=max(u_error, s_error)<1e-8))
print(json.dumps(rows, allow_nan=False))
raise SystemExit(0 if all(row['passed'] for row in rows) else 1)
