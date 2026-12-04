# DH36 简支板中央受压时，屋脊应沿哪条轴？

厚 20 mm 的简支板在中央矩形区域受均布压力，DH36 屈服应力取 374.2 MPa。采用小挠度刚塑性屈服线机制。在两条板轴上分别优化屋脊的端距 d，同时保留单顶点机制作为边界候选。Johansen 的铰弯矩为 mₚ=σᵧt²/4，平面应力理想 J2 圆柱铰的铰弯矩为 2mₚ/√3。

设沿屋脊板长为 a、横向板宽为 b，载荷斑为 u × v。归一化挠度大于 s 的受压面积为 min(u,a−2ds) min(v,b(1−s))。在 s∈[0,1] 上积分得外功系数 W(d)，它随 d 为正的凹函数。内功除以铰弯矩为 4a/b+2b/d。对内外功比的导数取符号，在 0<d≤a/2 内二分求最小值。分别沿 x、y 轴计算，再选择较小的可行上界。

| 板 / 受压区 (m) | 入选轴 | 端距 (m) | 单顶点上界 (MPa) | 屋脊上界 (MPa) |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | x | 0.956564 | 2.052754 | 2.048945 |
| 1 × 2 / 0.5 × 0.5 | y | 0.956564 | 2.052754 | 2.048945 |
| 2 × 1 / 2 × 1 | x | 0.651388 | 0.561300 | 0.529146 |
| 1 × 1 / 1 × 1 | x | 0.500000 | 0.898080 | 0.898080 |
| 1 × 1 / 0.8 × 0.25 | x | 0.411340 | 2.550005 | 2.485853 |
| 1 × 1 / 0.25 × 0.8 | y | 0.411340 | 2.550005 | 2.485853 |
| 2 × 1 / 1 × 0.25 | x | 0.726930 | 2.052754 | 1.902763 |

两种屈服准则共 14 个工况与独立计算比较，最大绝对差为 4.66e-10 Pa。均布正方板的 Johansen 上界与解析值 24mₚ/a² 相符。上界的优化范围为这两组屋脊机制；它与静力认证下界之间的区间仍需单独报告。

## 调用和复算

调用 `optimal_ridge_patch_upper_bound` 返回压力、轴与端距。若需同时检查静力与运动学界，在 `plastic_bound_bracket` 中指定 `optimize_ridge=True`。独立参考逐条计算铰线长度与转角，沿竖向条带积分受压区挠度，用 SciPy 标量极小化分别搜索两轴。额外核验旋转 90°、方板全载、无效尺寸与常规区间入口。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_dh36_axis_aware_ridge.py > /tmp/dh36-ridge.json
diff -u docs/assets/gap_pp3_von_karman/dh36-axis-aware-ridge.json /tmp/dh36-ridge.json
python -m pytest -q tests/test_plate_patch_plastic_bounds.py
```

[全部对照及量化误差](assets/gap_pp3_von_karman/dh36-axis-aware-ridge.json) · [已认证的静力下界](DH36-CROSSED-RIDGE-CONTROLS.md)

[缩放平衡场并重新认证钢板承载下界](DH36-AFFINE-EQUILIBRIUM-TRANSFER.md)
