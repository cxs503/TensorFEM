# 在载荷斑内部和支座之间增加自平衡弯矩场，能否提高可行承载下界？

沿用四个 20 mm DH36 板工况。以 a、b 表示板长宽，以 u、v 表示载荷斑长宽。在原有弯矩势函数之外，增加 (u/4,v/4)、(u/8,v/4)、(u/4,v/8)、(u/8,v/8)、(u/4,b/2)、(a/2,v/4) 六种半宽的自平衡势函数，重复半宽仅计一次。它们改变允许的弯矩分布，同时保持相同的施加载荷与支座条件。

给新增模式填入零幅值，将上一节求得的平衡场嵌入扩展基底。新增分片边界会改变 Bernstein 控制区域，因此重新计算初始场的屈服证书。随后在相同 24 次拟合预算、0.15% 方向优化容差下优化新场，并用四种独立虚位移核对内外功。

表中将重新认证的初始下界、新拟合下界与运动学上界并列。比较最终的承载区间，判断扩大允许的平衡场是否带来可量化的改善。

| 板 / 载荷斑 (m) | 初始场重新认证 (MPa) | 新拟合 (MPa) | 保留下界 (MPa) | 运动学上界 (MPa) | 剩余区间 (%) |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.959638 | 1.959638 | 1.959638 | 2.048945 | 4.3586 |
| 2 × 1 / 2 × 1 | 0.523246 | 0.523246 | 0.523880 | 0.529146 | 0.9952 |
| 1 × 1 / 1 × 1 | 0.895610 | 0.895610 | 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 1.877051 | 1.877051 | 1.877051 | 1.902763 | 1.3513 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-seeded-controls.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --bisect-control-patches --use-previous-field --enrich-patch-cores --check-against docs/assets/gap_pp3_von_karman/dh36-enriched-controls.json
```

[回归系数与虚功残差](assets/gap_pp3_von_karman/dh36-enriched-controls.json) · [前一组平衡场](DH36-SEEDED-YIELD-REFINEMENT.md)
