# XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION

Anchor: `XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION`  
External reference: Young-Laplace law ΔP = σ/R (classical capillarity; Yuan & Schaefer 2006)  
Acceptance: Laplace-law fit R² ≥ 0.95 and per-point error < 15%  
**Verdict: PASS** (R² = 0.9956, σ = 0.0604)

Every number in this document is injected from
`docs/assets/lbm_shan_chen_laplace/results.json` by
`examples/lbm_shan_chen_laplace_pressure_xval.py` (no hand-typed value).

## 1. Problem setting and reference

The Young-Laplace law is the fundamental relation for curved fluid interfaces:

$$\Delta P = \frac{\sigma}{R}$$

where ΔP is the pressure jump across the interface, σ is the surface tension,
and R is the radius of curvature.

For the Shan-Chen pseudo-potential LBM, the thermodynamic equation of state
(Yuan & Schaefer 2006, Phys. Fluids 18, 042101) is:

$$P = c_s^2 \rho_{\text{tot}} + \frac{c_s^2}{2} \sum_{s,s'} G_{ss'} \psi_s \psi_{s'}$$

For D2Q9, $c_s^2 = 1/3$. With $G_{aa} = G_{bb} = 0$ and $G_{ab} = G_{ba} = G$:

$$P = c_s^2 (\rho_a + \rho_b) + c_s^2 G \psi_a \psi_b$$

A circular droplet of the dense phase (component a, $\rho_{\text{in}}$) in the
dilute phase (component b, $\rho_{\text{out}}$) should exhibit a pressure jump
consistent with the Young-Laplace law.

## 2. Method

The solver `src/tensorfem/lbm_shan_chen_mcmp.py` implements the two-component
Shan-Chen MCMP model with:
- D2Q9 lattice, SRT collision, Guo (2002) forcing
- Barycentric velocity (validated against lbmpy)
- Exponential pseudo-potential $\psi = \rho_0(1 - e^{-\rho/\rho_0})$

The `pressure_field()` method computes the thermodynamic pressure from the EOS.
For each droplet radius R, a circular drop is initialized with a tanh profile
and equilibrated for 5000 steps. The radial pressure profile is averaged,
and ΔP is measured as the difference between the plateau values inside and
outside the interface.

Key implementation details:
- Interface location is found by max density gradient (more precise than mid-density)
- Pressure averaging uses adaptive margin to avoid interfacial oscillations
- The Young-Laplace fit uses the measured interface radius (not initial R)

## 3. Parameters

| parameter | value |
|---|---|
| domain | 64 × 64, periodic |
| relaxation | $\tau_a = \tau_b = 1.0$ ($\omega = 1$) |
| interaction | $g_{ab} = g_{ba} = 5.0$ |
| pseudo potential | exponential, $\rho_0 = 1.0$ |
| droplet radii | 10, 15, 20 |
| $\rho_{\text{in}}$ | 1.4 |
| $\rho_{\text{out}}$ | 0.2 |
| equilibration | 5000 steps per radius |
| interface width | 3.0 |

## 4. Results

| R | R_interface | P_inside | P_outside | ΔP measured | ΔP predicted (σ/R) | error | spurious current | pass |
|---|---|---|---|---|---|---|---|---|
| 10 | 11.50 | 0.713608 | 0.708372 | 0.005236 | 0.005250 | 0.27% | 2.38e-03 | ✓ |
| 15 | 15.50 | 0.695364 | 0.691607 | 0.003756 | 0.003895 | 3.71% | 2.34e-03 | ✓ |
| 20 | 20.50 | 0.685253 | 0.682306 | 0.002947 | 0.002945 | 0.06% | 2.34e-03 | ✓ |

Surface tension estimate: **σ = 0.0604** (from linear fit of ΔP vs 1/R_interface)  
Fit quality: **R² = 0.9956**

## 5. Figures

![fig1_laplace_law.png](docs/assets/lbm_shan_chen_laplace/fig1_laplace_law.png)
![fig2_radial_profiles.png](docs/assets/lbm_shan_chen_laplace/fig2_radial_profiles.png)
![fig3_spurious_currents.png](docs/assets/lbm_shan_chen_laplace/fig3_spurious_currents.png)
![fig4_laplace_errors.png](docs/assets/lbm_shan_chen_laplace/fig4_laplace_errors.png)

## 6. Error assessment

- Laplace law fit R² = 0.9956 ≥ 0.95 → PASS
- Maximum per-point Laplace error = 3.71% < 15% → PASS
- Maximum spurious current = 2.38e-03 (should be ≪ 1 for equilibrium)
- Maximum mass drift = 2.89e-13 (should be ≪ 1)

**Overall verdict: PASS**

## 7. Reproduction

```bash
cd /root/tp-agent/work/m29582
PYTHONPATH=src python examples/lbm_shan_chen_laplace_pressure_xval.py
```

Artifacts: `docs/assets/lbm_shan_chen_laplace/results.json`, `fig*.png`
