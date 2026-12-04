# 用已有平衡弯矩场初始化方向约束，能否收紧 DH36 板的承载区间？

保持 20 mm 简支 DH36 钢板、载荷斑、Bernstein 控制区域和弯矩基底与上一节相同。读取上一节得到的条带压力与自平衡场系数，在当前每个控制张量上重新计算最大主弯矩，并按当前材料的塑性弯矩重新缩放以保证可行。

把这个可行弯矩场在各控制点的主方向转成新的线性约束，与原来的六个初始方向共同启动线性规划。约束都来自同一个屈服准则。预算仍为 24 次拟合，方向优化容差为 0.15%。每次都保留已得到的最强可行解。

用四组虚位移的内外功检验载荷平衡，并独立取样计算主弯矩和屈服比。表中保留下界还与历史可行下界比较，再与独立运动学上界构成承载区间。由此可区分方向拟合精度与连续板的真实极限载荷区间。

| 板 / 载荷斑 (m) | 初始场重新认证 (MPa) | 新拟合 (MPa) | 保留下界 (MPa) | 运动学上界 (MPa) | 剩余区间 (%) |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.951649 | 1.959638 | 1.959638 | 2.048945 | 4.3586 |
| 2 × 1 / 2 × 1 | 0.523246 | 0.523246 | 0.523880 | 0.529146 | 0.9952 |
| 1 × 1 / 1 × 1 | 0.894735 | 0.895610 | 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 1.877051 | 1.877051 | 1.877051 | 1.902763 | 1.3513 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-bisected-controls.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --bisect-control-patches --use-previous-field --check-against docs/assets/gap_pp3_von_karman/dh36-seeded-controls.json
```

[回归系数与虚功残差](assets/gap_pp3_von_karman/dh36-seeded-controls.json) · [原始下界](DH36-BISECTED-YIELD-CONTROLS.md)
