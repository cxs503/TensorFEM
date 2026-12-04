# Reverse-yield onset and springback in a DH36 section

Use [the forward surface-yield case and material constants](DH36-SURFACE-YIELD-SPRINGBACK.md). Bend the 20 mm section equally in both directions to 1.7 times the first surface-yield curvature, reverse to the prescribed negative curvature, then release to zero moment. The reference uses scalar equibiaxial isotropic hardening at each fibre and integrates stress times distance over the continuous thickness. At positive peak the stressed surface has stress S. Its elastic stress excursion to reverse yield is 2S, giving the new curvature as peak − 2S/(Bz) where B=E/(1−ν). Apply this formula at the surface and at the outermost integration point separately. Bisect the Shell4 curvature increment from the committed peak until the maximum additional equivalent plastic strain exceeds 1e−12. The bisection endpoints and moments are archived.

The surface reverses at -0.03934826 m⁻¹. The first Gauss points on 5, 9 and 17 layers reverse at -0.06267154, -0.05179486, -0.04578830 m⁻¹, respectively. Free release uses the committed reversed state for every trial and requires absolute moment below 1e−6 N per unit width.

| Layers | Reverse / first yield | Plastic strain increment | Reference free curvature (1/m) | Shell4 free curvature (1/m) | Signed error (1/m) |
|---:|---:|---:|---:|---:|---:|
| 5 | -0.15 | 0.00000e+00 | 0.0471101 | 0.0470835 | -2.6570e-05 |
| 5 | -0.38 | 0.00000e+00 | 0.0466570 | 0.0470835 | +4.2657e-04 |
| 5 | -0.60 | 2.47721e-04 | 0.0403853 | 0.0402801 | -1.0525e-04 |
| 5 | -1.70 | 2.79139e-03 | -0.0464741 | -0.0464479 | +2.6212e-05 |
| 9 | -0.15 | 0.00000e+00 | 0.0471101 | 0.0469153 | -1.9483e-04 |
| 9 | -0.38 | 0.00000e+00 | 0.0466570 | 0.0469153 | +2.5832e-04 |
| 9 | -0.60 | 4.63805e-04 | 0.0403853 | 0.0395482 | -8.3715e-04 |
| 9 | -1.70 | 3.11186e-03 | -0.0464741 | -0.0462819 | +1.9220e-04 |
| 17 | -0.15 | 0.00000e+00 | 0.0471101 | 0.0472115 | +1.0141e-04 |
| 17 | -0.38 | 4.90230e-05 | 0.0466570 | 0.0467897 | +1.3275e-04 |
| 17 | -0.60 | 5.90914e-04 | 0.0403853 | 0.0405243 | +1.3897e-04 |
| 17 | -1.70 | 3.30037e-03 | -0.0464741 | -0.0465741 | -1.0004e-04 |

[All twelve paths and three onset brackets](assets/gap_pp3_von_karman/dh36-reverse-bending.json)

```bash
python -m pip install -e .
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_layered_shell_reverse_bending.py tests/test_layered_shell4_plasticity.py
python scripts/verify_dh36_reverse_bending.py --check-against docs/assets/gap_pp3_von_karman/dh36-reverse-bending.json
```
