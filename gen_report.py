import json
import base64
from pathlib import Path

# Read results
with open('artifacts/FEM-ROTATING-DISK/results.json') as f:
    results = json.load(f)

# Read figures
def img_to_base64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

figs = []
for name in ['fig_hoop_profile.png', 'fig_displacement.png', 'fig_convergence.png']:
    p = Path(f'artifacts/FEM-ROTATING-DISK/{name}')
    if p.exists():
        figs.append({'name': name, 'caption': name.replace('.png', ''), 'png_base64': img_to_base64(p)})

# Build report markdown
md = """# Benchmark Audit: FEM-ROTATING-DISK (m30089)

## 1. Case Introduction
**Problem:** Rotating annular disk under centrifugal body force.
**Geometry:** Annular disk, inner radius a=0.5 m, outer radius b=1.0 m, thickness t=0.02 m.
**Material:** Steel, E=200 GPa, nu=0.3, rho=7850 kg/m^3.
**Loading:** Centrifugal body force b = rho * omega^2 * (x, y, 0) with omega = 314.159 rad/s (3000 rpm).
**Reference:** Timoshenko & Goodier, 'Theory of Elasticity', 3rd ed. (1970), Sec. 32.

## 2. Method & Implementation
**Solver:** TensorFEM HEX8 quarter-annulus mesh with mid-plane symmetry.
**Mesh Ladder:** (8,4,1), (16,8,2), (32,16,2), (64,32,2) (radial x angular x layers).
**Boundary Conditions:** Free rims, symmetry on x=0, y=0, z=0.
**Load Application:** Consistent centrifugal nodal loads from independent trilinear Gauss quadrature.
**Gate Quantities (finest mesh 64,32,2):**
*   sigma_theta_peak: Max centroid hoop stress at bore.
*   sigma_theta_mid: Angular-averaged centroid hoop stress at r=0.75 m.
*   u_r_mid: Nodal radial displacement at r=0.75 m.

## 3. Parameters
| Parameter | Value | Unit |
|---|---|---|
| Inner Radius | 0.5 | m |
| Outer Radius | 1.0 | m |
| Thickness | 0.02 | m |
| Young's Modulus | 200e9 | Pa |
| Poisson's Ratio | 0.3 | - |
| Density | 7850 | kg/m^3 |
| Angular Velocity | 314.159 | rad/s |

## 4. Results & Error Analysis
| Quantity | Reference (Pa/m) | Got (Pa/m) | Rel. Error | Gate (3%) | Status |
|---|---|---|---|---|---|
| sigma_theta_peak | 673,076,177.64 | 666,925,710.80 | 0.91% | 3% | PASS |
| sigma_theta_mid | 438,024,064.00 | 437,670,454.20 | 0.08% | 3% | PASS |
| u_r_mid | 0.00155520 | 0.00155439 | 0.05% | 3% | PASS |

All gate quantities are within the 3% tolerance. The peak hoop stress error is dominated by the centroid approximation (exact peak is on the bore, half an element inside).

## 5. Convergence & Sensitivity
*   **Convergence:** Peak hoop error decreases from 9.46% (8,4,1) to 0.91% (64,32,2). L2 errors show similar convergence.
*   **Mesh Sensitivity:** The (16,8,2) mesh has 4.14% peak error, failing the 3% gate. The gate is met from (32,16,2) upward.
*   **Nodal Spread:** u_r nodal spread at mid-radius is 3.3e-8 m, indicating excellent angular uniformity.

## 6. Limitations & Artifacts
*   **Limitations:** Centroid-based peak stress is a lower bound. Plane stress assumption valid for thin disk (t/r << 1).
*   **Artifacts:**
    *   artifacts/FEM-ROTATING-DISK/results.json
    *   artifacts/FEM-ROTATING-DISK/fig_hoop_profile.png
    *   artifacts/FEM-ROTATING-DISK/fig_displacement.png
    *   artifacts/FEM-ROTATING-DISK/fig_convergence.png
"""

# Build figures list for API
figures = []
for f in figs:
    figures.append({'name': f['name'], 'caption': f['caption'], 'png_base64': f['png_base64']})

# Build report JSON for API
report = {
    'title': 'Benchmark Audit: FEM-ROTATING-DISK (m30089)',
    'summary': 'Independent re-verification of TensorFEM rotating disk benchmark. All gate quantities pass 3% tolerance. Peak error 0.91%, mid stress error 0.08%, displacement error 0.05%.',
    'scenario_key': 'FEM-ROTATING-DISK',
    'mission_id': 'm30089',
    'tags': ['TensorFEM', 'benchmark', 'audit', 'm30089'],
    'markdown': md,
    'figures': figures
}

with open('/tmp/report.json', 'w') as f:
    json.dump(report, f)

print('Report JSON written to /tmp/report.json')
