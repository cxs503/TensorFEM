# 怎样判断 DH36 板的承载区间还能靠细分收紧多少？

四边简支并约束角点，板厚 0.020 m，屈服应力 374.2 MPa。使用上一版交叉矩形重分配基底得到的四组平衡弯矩场。固定所有模态的相对幅值，仅允许整体乘以同一正数。各工况的独立运动学上界和历史静力下界均读自原归档。

在每块光滑矩形上，以张量积二次 Bernstein 系数表示弯矩张量。由于谱范数的凸性，全部控制张量的最大谱范数给出峰值的上界，角点的一侧极限给出下界。优先细分上界最高的矩形，以 de Casteljau 算法四分并更新上下界。设给定场的载荷为 q、峰值区间为 [L,H]，那么 q mₚ/H 是可认证载荷，q mₚ/L 是该固定场可达载荷的上界。板的运动学上界须另行计算。

| 板 / 载荷斑 (m) | 细分次数 | 固定场原认证值 (MPa) | 细分后认证值 (MPa) | 保留的板下界 (MPa) | 运动学上界 (MPa) |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 16 | 1.959638 | 1.959638 | 1.959638 | 2.048945 |
| 2 × 1 / 2 × 1 | 27 | 0.524683 | 0.524836 | 0.524836 | 0.529146 |
| 1 × 1 / 1 × 1 | 37 | 0.895610 | 0.895611 | 0.898080 | 0.898080 |
| 2 × 1 / 1 × 0.25 | 30 | 1.877051 | 1.877051 | 1.877051 | 1.902763 |

2 × 1 m 全板受压算例的可认证下界增加 153.42 Pa，与独立运动学上界的差距缩为 0.8145%。中央 0.5 × 0.5 m 方斑的固定场区间已在双精度输出中闭合，继续细分同一场对该下界无实质增益。

独立校验包括简支单向均布条带的解析解 8mₚ/L²，以及前次独立高阶积分得到的屈服比和四种虚位移的内外功差，按本次幅值同比例换算。两遍输出一致。本例对既定试函数场作双精度认证。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_fixed_field_interval.py "$d/dh36-crossed-patch-extents.json" > /tmp/fixed-field.json
diff -u "$d/dh36-fixed-field-interval.json" /tmp/fixed-field.json
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
```

[工况与全部区间](assets/gap_pp3_von_karman/dh36-fixed-field-interval.json) · [初始平衡场](DH36-CROSSED-PATCH-EXTENTS.md)

[按铰线核对静力场和运动学上界之间的差距](DH36-HINGE-WORK-GAP.md)
