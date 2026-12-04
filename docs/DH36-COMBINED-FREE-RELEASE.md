# Free membrane and bending equilibrium of a DH36 section

Use the [five prescribed mixed strain increments and 20 mm section](DH36-CONTINUOUS-YIELD-FRONTS.md). After each accepted loading state, release both equal principal membrane forces and both equal bending moments. For the rectangular Shell4 patch, extract the membrane force and bending moment per unit width by virtual work on a unit square. Solve both equilibrium equations for midplane strain and curvature; every candidate release reads the same committed loading history. Continue the subsequent loading increments from their original states. Check all fifteen shell releases against residual thresholds 1e−5 N/m and 1e−7 N.

The continuous-thickness reference tracks tensile and compressive yield fronts. Integrating independent scalar fibres in 64 strips at its released states gives maximum residuals 6.051e-08 N/m and 4.550e-10 N. The table reports shell minus continuous errors.

| Layers | Release after step | Free strain (µε) | Free curvature (1/m) | Strain error (µε) | Curvature error (1/m) |
|---:|---:|---:|---:|---:|---:|
| 5 | 1 | +212.1790 | +0.0478918 | -0.9472 | -6.156979e-05 |
| 5 | 2 | -60.3505 | +0.1110442 | +0.6053 | -1.003522e-04 |
| 5 | 3 | +103.6073 | -0.0067943 | +6.6532 | -3.550217e-04 |
| 5 | 4 | +44.7629 | -0.0171560 | +3.7321 | -9.001435e-04 |
| 5 | 5 | +44.7629 | -0.0171560 | +3.7321 | -9.001435e-04 |
| 9 | 1 | +213.5575 | +0.0479753 | +0.4313 | +2.190982e-05 |
| 9 | 2 | -60.0860 | +0.1111238 | +0.8698 | -2.072517e-05 |
| 9 | 3 | +99.7172 | -0.0067118 | +2.7630 | -2.725329e-04 |
| 9 | 4 | +43.3639 | -0.0166615 | +2.3331 | -4.056515e-04 |
| 9 | 5 | +43.3639 | -0.0166615 | +2.3331 | -4.056515e-04 |
| 17 | 1 | +213.2471 | +0.0479609 | +0.1209 | +7.517328e-06 |
| 17 | 2 | -60.7606 | +0.1111454 | +0.1952 | +8.717200e-07 |
| 17 | 3 | +96.8856 | -0.0063418 | -0.0686 | +9.743682e-05 |
| 17 | 4 | +40.7907 | -0.0161800 | -0.2401 | +7.585224e-05 |
| 17 | 5 | +40.7907 | -0.0161800 | -0.2401 | +7.585224e-05 |

[Loading and release records](assets/gap_pp3_von_karman/dh36-combined-free-release.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_dh36_combined_release.py docs/assets/gap_pp3_von_karman/dh36-continuous-yield-fronts.json --check-against docs/assets/gap_pp3_von_karman/dh36-combined-free-release.json
```
