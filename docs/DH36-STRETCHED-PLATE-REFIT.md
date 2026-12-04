# 在拉伸后的钢板上重新拟合平衡系数

从 2 × 1 m 简支 DH36 板与 0.5 × 0.5 m 中央载荷斑出发，板和载荷斑一起作非等比缩放，保持板厚 20 mm 和屈服应力 374.2 MPa。先迁移原板的已平衡场，在新几何上认证下界，再对同一组弯矩与压力系数作一次有界联合优化。系数步幅按其 Bernstein 控制分量归一化为 0.05，最多更新 30 次。每个候选载荷独立重新认证并与原下界比较。

| 板 / 载荷斑 (m) | 迁移下界 (MPa) | 重新拟合后保留下界 (MPa) | 两轴屋脊上界 (MPa) | 剩余区间占上界 |
|---|---:|---:|---:|---:|
| 1.5 × 1 / 0.375 × 0.5 | 1.967896 | 2.081221 | 2.371800 | 12.2514% |
| 2.5 × 1 / 0.625 × 0.5 | 1.260626 | 1.333797 | 1.893796 | 29.5702% |
| 0.75 × 2.4 / 0.375 × 0.6 | 1.367867 | 1.475748 | 3.169279 | 53.4358% |

三个新场分别用四个正弦试位移核对内外虚功，最大绝对残差为 9.31e-10 N。上界用独立的屈服线机制，剩余区间给出所用小挠度 Johansen 模型的承载压力范围。

## 复算

两次独立运行的完整场、虚功残差和主弯矩认证逐字节相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_stretched_refit.py "$d" >/tmp/refit.json
diff -u "$d/dh36-stretched-plate-refit.json" /tmp/refit.json
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

[三个认证场与虚功残差](assets/gap_pp3_von_karman/dh36-stretched-plate-refit.json) · [先迁移弯矩场的几何对照](DH36-AFFINE-EQUILIBRIUM-TRANSFER.md)

[直接在目标几何上构造平衡场](DH36-TARGET-GEOMETRY-FIELDS.md)
