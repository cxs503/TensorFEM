# 从已认证的弯矩场继续求解，钢板极限载荷区间能收紧多少？

四边简支的 DH36 矩形钢板厚 20 mm，屈服应力 374.2 MPa，中央矩形压力斑逐渐加压。采用小挠度刚塑性 Johansen 模型，单位宽度塑性弯矩为 37420 N。求一个能证明结构仍可平衡的压力下界，并用独立的屈服线机制给出上界。

```text
四边简支 ┌──────────────────────┐
         │       中央压力斑     │
         │       ┌──────┐       │
         │       └──────┘       │
         └──────────────────────┘
平衡弯矩场 → 静力下界      屈服线与虚位移 → 运动学上界
```

沿用上一算例的 25 对势函数半宽与九个重分布矩形。针对每块板，从五矩形和九矩形归档中选取独立认证压力更高的场作为初始解。缺少的后四组系数从零开始。初始解在九矩形控制点上重新计算主弯矩；在原有八个初始方向之外加入该场的主方向，最多再解八次线性规划。对候选场独立细分认证，再与原已认证下界取较大者。另用四个不同的正弦虚位移直接核对内外虚功。屋脊运动学上界用独立机制计算。

| 板尺寸 (m) | 斑尺寸 (m) | 初始矩形数 | 原下界 (MPa) | 新候选认证下界 (MPa) | 保留下界 (MPa) | 上界 (MPa) | 剩余区间 / 上界 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.5 × 1 | 0.375 × 0.5 | 5 | 2.298532 | 2.292028 | 2.298532 | 2.371800 | 3.0891% |
| 2.5 × 1 | 0.625 × 0.5 | 5 | 1.667751 | 1.697577 | 1.697577 | 1.893796 | 10.3612% |
| 0.75 × 2.4 | 0.375 × 0.6 | 9 | 2.358740 | 2.418191 | 2.418191 | 3.169279 | 23.6990% |

2.5 × 1 m 板的区间占比从 11.94% 收窄到 10.36%，0.75 × 2.4 m 板从 25.57% 收窄到 23.70%。1.5 × 1 m 板保留原下界。区间同时受运动学机制与静力场的表达能力限制；上下界之间的压力仍需进一步验算。

## 复现

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_stretched_continuation.py "$d" >/tmp/continued.json
diff -u "$d/dh36-stretched-certified-continuation.json" /tmp/continued.json
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

两次独立求解得到相同的完整系数、主弯矩证书和虚功残差。原九矩形归档的十二项虚功残差用共用的积分函数逐项复现。

[完整系数、证书与逐项误差](assets/gap_pp3_von_karman/dh36-stretched-certified-continuation.json) · [九矩形基线](DH36-TARGET-REDISTRIBUTION.md) · [独立屋脊虚功上界](DH36-TARGET-RIDGE-MESH.md)

[把屈服约束放到更小的子矩形，能怎样改变钢板的承载下界？](DH36-STRETCHED-BISECTED-CONTROLS.md)
