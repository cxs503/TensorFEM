# 用已有长宽尺度的全部组合重分配弯矩，能否缩小 DH36 板的承载区间？

取四边简支、角点约束的 20 mm 厚 DH36 板。屈服应力为 374.2 MPa，对应单位宽度塑性弯矩 mₚ=σᵧh²/4=37.42 kN·m/m。保持均布压力作用在表中给定的中央矩形内。从现有再分配矩形中提取所有不同的宽和高，再将每个宽与每个高配对。保留原有矩形的顺序，只在末尾增加缺少的组合，跳过原始压力斑本身。每个新增矩形提供两种条带减扭矩的自平衡场。

原有的场系数直接继承，新矩形的场系数补零，再独立重算控制张量的最大主弯矩以认证初值。拟合仍用相同的 24 次预算和 0.15% 相对方向优化容差。若 HiGHS 返回数值求解异常，程序改用内点法重新求解相同的约束和目标。两种路径均以同一主弯矩和虚功判据复核。物理承载区间以运动学上界作分母。

核对步骤包含四种虚位移的内外功积分和实际屈服比。对照每组板的前次与本次保留下界，可以判断此前未配对的空间尺度是否改变了可认证承载范围。

练习：先独立核对全板受载的 1 m 方板。理想 Johansen 模型给出 p=24mₚ/L²，代入上面的强度和厚度应得 0.898080 MPa。再找出长宽组合确实提高下界的一行，用 (上界−下界)/上界 重算剩余区间，并检查归档中 observed_yield_ratio 是否超过 1。

| 板 / 载荷斑 (m) | 再分配矩形数 | 前次下界 (MPa) | 保留下界 (MPa) | 上界 (MPa) | 剩余区间 (%) |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 63 | 1.959638 | 1.959638 | 2.048945 | 4.3586 |
| 2 × 1 / 2 × 1 | 15 | 0.524118 | 0.524683 | 0.529146 | 0.8435 |
| 1 × 1 / 1 × 1 | 15 | 0.898080 | 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 63 | 1.877051 | 1.877051 | 1.902763 | 1.3513 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-normal-moment-redistribution.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --bisect-control-patches --use-previous-field --enrich-patch-cores --signed-load-components --normal-redistribution --cross-patch-extents --check-against docs/assets/gap_pp3_von_karman/dh36-crossed-patch-extents.json
```

[回归系数与虚功残差](assets/gap_pp3_von_karman/dh36-crossed-patch-extents.json) · [前一组平衡场](DH36-NORMAL-MOMENT-REDISTRIBUTION.md)
