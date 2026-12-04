# 载荷斑与支座之间的四个重分布矩形如何改变下界

从 2 × 1 m 简支 DH36 板与 0.5 × 0.5 m 中央载荷斑出发，板和载荷斑一起作非等比缩放，保持板厚 20 mm 和屈服应力 374.2 MPa。以先前直接在目标几何上拟合的五矩形静力场作基线。在目标几何上直接生成 25 对跨越载荷斑与板跨的势函数半宽，除五个原有重分布矩形外，另加四个中心矩形：横向取斑宽或其一半、纵向取斑与板跨的平均，或交换横纵方向。保持 25 对势函数半宽不变，同时允许有符号载荷和法向弯矩重分布。从八个主方向起步，最多作四次线性规划。用独立细分认证整个板域的主弯矩，并将通过认证的载荷与基线取最大值。

| 板 / 载荷斑 (m) | 五矩形基线下界 (MPa) | 九矩形候选与基线取大值的下界 (MPa) | 九矩形候选认证下界 (MPa) | 两轴屋脊上界 (MPa) | 剩余区间占上界 |
|---|---:|---:|---:|---:|---:|
| 1.5 × 1 / 0.375 × 0.5 | 2.298532 | 2.298532 | 2.262560 | 2.371800 | 3.0891% |
| 2.5 × 1 / 0.625 × 0.5 | 1.667751 | 1.667751 | 1.657899 | 1.893796 | 11.9361% |
| 0.75 × 2.4 / 0.375 × 0.6 | 2.346224 | 2.358740 | 2.358740 | 3.169279 | 25.5749% |

三个新场分别用四个正弦试位移核对内外虚功，最大绝对残差为 9.06e-10 N。上界用独立的屈服线机制，剩余区间给出所用小挠度 Johansen 模型的承载压力范围。

## 复算

两次独立运行的完整场、虚功残差和主弯矩认证逐字节相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_stretched_refit.py "$d" --crossed-strips >/tmp/refit.json
diff -u "$d/dh36-target-redistribution.json" /tmp/refit.json
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

[三个认证场与虚功残差](assets/gap_pp3_von_karman/dh36-target-redistribution.json) · [原五矩形静力场](DH36-TARGET-GEOMETRY-FIELDS.md)

[通过脊线拟合网格复算上界](DH36-TARGET-RIDGE-MESH.md)

[从已认证的弯矩场继续求解，钢板极限载荷区间能收紧多少？](DH36-STRETCHED-CERTIFIED-CONTINUATION.md)
