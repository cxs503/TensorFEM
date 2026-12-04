# 把已平衡的钢板弯矩场用于另一块矩形板

原始工况为 2 × 1 m 的简支 DH36 板，中央 0.5 × 0.5 m 区域均匀受压，板厚 20 mm，屈服应力 374.2 MPa。板与受压斑一起按两个坐标方向缩放。采用 Johansen 小挠度刚塑性模型。

设 D = diag(sₓ,sᵧ)，将原坐标 x 映射到 Dx。新弯矩张量为 D M(x) Dᵀ。两次空间求导恰抵消两个尺度因子，平衡方程中的压力保持相同。条带压力分量不变，位势和法向再分配系数乘 sₓsᵧ。互换两轴时，交换法向分量及条带，法向再分配系数改变符号。坐标映射可保留平衡，但改变弯矩的最大主值，因此每个新场都对全板重新做屈服认证。

| 板 / 受压斑 (m) | 认证下界 (MPa) | 独立屋脊上界 (MPa) | 剩余区间占上界 |
|---|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.964571 | 2.048945 | 4.1179% |
| 1 × 2 / 0.5 × 0.5 | 1.964571 | 2.048945 | 4.1179% |
| 1 × 0.5 / 0.25 × 0.25 | 7.858284 | 8.195779 | 4.1179% |
| 1.5 × 1 / 0.375 × 0.5 | 1.967896 | 2.371800 | 17.0294% |
| 2.5 × 1 / 0.625 × 0.5 | 1.260626 | 1.893796 | 33.4339% |
| 0.75 × 2.4 / 0.375 × 0.6 | 1.367867 | 3.169279 | 56.8398% |

每个工况在 512 个有正负坐标的测试点，独立计算原张量并施加矩阵变换，再与变换后系数重建的张量比较。最大分量绝对差为 1.14e-09 N。相似缩放另与下界按 1/s² 变化的解析关系对照。非等比拉伸所得下界是该迁移场的承载能力，进一步优化弯矩分配可能收紧区间。

## 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_affine_transfer.py "$d/dh36-ridge-grid-crossed.json" > /tmp/transferred.json
diff -u "$d/dh36-affine-equilibrium-transfer.json" /tmp/transferred.json
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

[六个压力区间及张量检验](assets/gap_pp3_von_karman/dh36-affine-equilibrium-transfer.json) · [两轴屋脊的参考上界](DH36-AXIS-AWARE-RIDGE.md)

[重新拟合迁移场的承载下界](DH36-STRETCHED-PLATE-REFIT.md)
