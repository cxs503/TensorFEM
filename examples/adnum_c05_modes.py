"""Numerical eigenvector mode identification, independent of reference mode labels."""
import json
from pathlib import Path
import torch
from tensorfem.shallow_shell_postbuckling import ShallowShellStrip


def mode_audit():
    torch.set_num_threads(1)
    rows = []
    for curvature in (0., .1):
        for n in (8, 16, 32):
            model = ShallowShellStrip(n, curvature=curvature)
            L = torch.linalg.cholesky(model.G)
            H = torch.linalg.solve_triangular(L, model.K, upper=False)
            H = torch.linalg.solve_triangular(L, H.T, upper=False).T
            eig, vec = torch.linalg.eigh((H+H.T)/2)
            v = torch.linalg.solve_triangular(L.T, vec[:, :1], upper=True).flatten()
            # Compare only radial displacement samples, not dimensionally mixed slopes.
            w = model.displacement(v)
            cosines = []
            for m in range(1, n):
                s = model.displacement(model.sine(m, 1.))
                cosines.append(float(abs(w@s)/(w.norm()*s.norm())))
            identified = 1+max(range(len(cosines)), key=cosines.__getitem__)
            expected = model.continuous_critical()[1]
            assert identified == expected and cosines[identified-1] > .9999
            residual = (model.K@v-eig[0]*(model.G@v)).norm()/(model.K@v).norm()
            assert float(residual) < 1e-7
            rows.append(dict(curvature=curvature,elements=n,identified_mode=identified,
                             reference_mode=expected,cosine=cosines[identified-1],
                             critical=float(eig[0]),next_eigenvalue=float(eig[1]),
                             relative_eigen_residual=float(residual)))
    return rows


if __name__ == '__main__':
    rows = mode_audit()
    Path('c05_modes.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
