# Detecting surface yield in a DH36 section springback calculation

Bend a 20 mm DH36 section equally in two principal directions. Use Young’s modulus 206 GPa, Poisson ratio 0.3, initial yield stress 374.2 MPa and isotropic hardening modulus 1 GPa. Apply the specified positive curvature, then release to zero moment. The planar Shell4 patch has two Gauss points in each of 5, 9 or 17 layers.

For half-thickness h and biaxial modulus B = E/(1−ν), the free face yields at κᵧ = σᵧ/(Bh). The first integration point yields at κᵧ h/zₘₐₓ, where zₘₐₓ = h[1−(1−1/√3)/n]. The continuous reference integrates the bilinear stress profile, splitting the section at z = σᵧ/(Bκ). Elastic unloading removes curvature M/(Bt³/12) from the peak. The computed residual is obtained by finding the zero of the Shell4 element moment using its committed peak history. Check the zero moment and absence of further plastic flow on release.

| Peak / surface yield | Layers | First point / surface yield | Continuous residual (1/m) | Shell4 residual (1/m) | Signed error (1/m) |
|---:|---:|---:|---:|---:|---:|
| 1.02 | 5 | 1.09234 | 0.00007381 | 0.00000000 | -0.00007381 |
| 1.02 | 9 | 1.04928 | 0.00007381 | 0.00000000 | -0.00007381 |
| 1.02 | 17 | 1.02550 | 0.00007381 | 0.00000000 | -0.00007381 |
| 1.07 | 5 | 1.09234 | 0.00084864 | 0.00000000 | -0.00084864 |
| 1.07 | 9 | 1.04928 | 0.00084864 | 0.00079248 | -0.00005616 |
| 1.07 | 17 | 1.02550 | 0.00084864 | 0.00094319 | +0.00009456 |
| 1.70 | 5 | 1.09234 | 0.04711010 | 0.04708353 | -0.00002657 |
| 1.70 | 9 | 1.04928 | 0.04711010 | 0.04691527 | -0.00019483 |
| 1.70 | 17 | 1.02550 | 0.04711010 | 0.04721151 | +0.00010141 |

This isolates through-thickness sampling in uniform bending. The patch-loaded plate additionally has a nonuniform bending and membrane field. [Inputs and measured moments](assets/gap_pp3_von_karman/dh36-surface-springback.json)

```sh
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_dh36_surface_springback.py --check-against docs/assets/gap_pp3_von_karman/dh36-surface-springback.json
```
