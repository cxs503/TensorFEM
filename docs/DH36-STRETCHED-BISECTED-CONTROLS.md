# 把屈服约束放到更小的子矩形，能怎样改变钢板的承载下界？

四边简支 DH36 钢板厚 20 mm，屈服应力 374.2 MPa，中央施加均布矩形压力。小挠度 Johansen 模型的单位宽度塑性弯矩为 37420 N。给定静力平衡弯矩的分片多项式表示，用各片的 Bernstein 控制系数约束场的最大主弯矩。控制系数包络可以比场内达到的峰值更宽。把每个多项式片在两轴都对半分后，用四个子片的控制系数重新约束同一个函数空间。

```text
一片上的弯矩多项式   ┌────┬────┐
                 │    │    │   每块控制点约束主弯矩
                 ├────┼────┤
                 │    │    │   施加载荷与外部支座保持相同
                 └────┴────┘
```

在五矩形、九矩形与上一轮继续拟合的场中，选择独立认证下界最高的场来初始化。沿最强种子场的主弯矩方向添加控制约束，约束每个归一化系数相对种子的增量绝对值不超过 0.05，以最多八次线性规划拟合控制点，然后独立细分认证全板，并对四个正弦试位移核对内外虚功。最终保留新候选和原有有效下界中较高的值。上界仍由独立屋脊机制提供。

| 板尺寸 (m) | 原下界 (MPa) | 子片候选认证下界 (MPa) | 保留下界 (MPa) | 上界 (MPa) | 剩余区间占上界 |
|---|---:|---:|---:|---:|---:|
| 1.5 × 1 | 2.298532 | 2.314659 | 2.314659 | 2.371800 | 2.4092% |
| 2.5 × 1 | 1.697577 | 1.703752 | 1.703752 | 1.893796 | 10.0351% |
| 0.75 × 2.4 | 2.418191 | 2.430801 | 2.430801 | 3.169279 | 23.3011% |

## 复现

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_stretched_continuation.py "$d" --bisect-controls >/tmp/bisected.json
diff -u "$d/dh36-target-bisected-continuation.json" /tmp/bisected.json
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

此配置重复求解两次，完整场和证书逐字节一致；默认选项重新生成了此前归档的三个控制场。

[完整系数、独立证书和四组虚功残差](assets/gap_pp3_von_karman/dh36-target-bisected-continuation.json) · [原控制场](DH36-STRETCHED-CERTIFIED-CONTINUATION.md)
