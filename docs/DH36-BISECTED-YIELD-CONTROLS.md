# 细分检查屈服的区域，能否收紧静力承载下界？

固定 20 mm DH36 简支板的材料、载荷斑和允许的平衡弯矩场。每块分片的弯矩都是双二次多项式。沿两个坐标方向各平分一次，在四块子区域内重新计算 Bernstein 控制张量。由凸包性质，只要所有控制张量的主弯矩都在屈服包络内，子区域内整个连续弯矩场都满足条件。

沿用六个初始方向、24 次线性规划预算与 0.15% 的方向拟合容差。独立用 de Casteljau 细分恒等式核对控制系数，并用四组虚位移的内外功、采样屈服比及独立运动学上界核对最终场。比较原拟合场与新拟合场，保留两者及历史解中最强的可行下界。

子区域的控制点是原控制点的凸组合，因此精确可行集只会保持或扩大。数值拟合受迭代预算与终止容差影响，局部变化能否改善最终承载区间要看本表实测结果。

| 板 / 载荷斑 (m) | 控制张量数（原→细分） | 原拟合 (MPa) | 细分拟合 (MPa) | 保留下界 (MPa) | 运动学上界 (MPa) | 剩余区间 (%) |
|---|---:|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 900→3600 | 1.958807 | 1.951649 | 1.958807 | 2.048945 | 4.3992 |
| 2 × 1 / 2 × 1 | 324→1296 | 0.521422 | 0.523246 | 0.523880 | 0.529146 | 0.9952 |
| 1 × 1 / 1 × 1 | 324→1296 | 0.891037 | 0.894735 | 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 900→3600 | 1.875612 | 1.877051 | 1.877051 | 1.902763 | 1.3513 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-angular-fit-gap.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --bisect-control-patches --check-against docs/assets/gap_pp3_von_karman/dh36-bisected-controls.json
```

[回归系数与虚功残差](assets/gap_pp3_von_karman/dh36-bisected-controls.json) · [原始下界](DH36-ANGULAR-FIT-GAP.md)
