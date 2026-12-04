# 如何区分弯矩拟合的收敛误差与板的承载区间？

取厚度 20 mm、屈服应力 374.2 MPa 的 DH36 简支板，约束四角抬起。沿用中央方形和狭长载荷斑的弯矩基底、边界条件、独立运动学上界和先前静力下界。初始检查六个主轴方向，每轮解一个线性规划，再按完整 Bernstein 控制张量的最大主弯矩重新缩放，使候选场满足屈服条件。

将当前线性规划的最优目标与历次可行解中最强的压力相减，再除以该目标。这个比例衡量给定基底中有限方向约束的数值松弛；本例在比例达到 0.15% 或最多 24 次拟合时结束。板的物理承载区间另用独立运动学上界和保留的静力下界计算。

复算时检查四个虚位移的内外功差，再比较两个区间。观察原下界是否仍强于本轮场，同时检查预算用尽的算例有无达到拟合容差。

| 板 / 载荷斑 (m) | 拟合次数 | 达到容差 | 方向拟合差 (%) | 本轮可行值 (MPa) | 保留下界 (MPa) | 运动学上界 (MPa) | 承载区间 (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 18 | 是 | 0.0472 | 1.958807 | 1.958807 | 2.048945 | 4.3992 |
| 2 × 1 / 2 × 1 | 4 | 是 | 0.1025 | 0.521422 | 0.523880 | 0.529146 | 0.9952 |
| 1 × 1 / 1 × 1 | 4 | 是 | 0.0656 | 0.891037 | 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 6 | 是 | 0.0095 | 1.875612 | 1.875785 | 1.902763 | 1.4178 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-inner-outer-redistribution.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --check-against docs/assets/gap_pp3_von_karman/dh36-angular-fit-gap.json
```

[回归系数与虚功残差](assets/gap_pp3_von_karman/dh36-angular-fit-gap.json) · [原始下界](DH36-INNER-OUTER-REDISTRIBUTION.md)
