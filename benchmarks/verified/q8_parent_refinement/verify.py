"""Refine one fixed distorted parent mesh by bilinear subdivision."""
import json
from dataclasses import asdict
from unittest.mock import patch
import torch
import tensorfem.patch_test as pt

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
parent, faces = pt.q4_patch_mesh(5, 5, 1.0)

def nested_mesh(n, distortion):
    factor = n // 5
    assert n == 5 * factor and distortion == 1.0
    points = []
    _, cells = pt.q4_patch_mesh(n, n, 0.0)
    for j in range(n+1):
        for i in range(n+1):
            col, row = min(i//factor, 4), min(j//factor, 4)
            u, v = i/factor-col, j/factor-row
            weights = torch.tensor([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v])
            points.append(weights @ parent[faces[5*row+col]])
    return pt.q8_mesh(torch.stack(points), cells)

with patch.object(pt, 'q8_patch_mesh', nested_mesh):
    rows = [asdict(pt.run_q8_patch('C', n, 1.0)) for n in (5,10,15,20,25)]
errors = [row['stress_error'] for row in rows]
print(json.dumps(dict(parent=5,subdivisions=[1,2,3,4,5],source='6f0c916575dd0d2e795fabd5780147af1a59fe11',
                      passed=all(a>b for a,b in zip(errors,errors[1:])) and errors[-1]<0.0001,
                      criterion='strict decrease and finest stress error < 0.0001',results=rows),indent=2,allow_nan=False))
