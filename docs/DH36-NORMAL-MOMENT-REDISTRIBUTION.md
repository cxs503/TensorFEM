# 单独改变两个法向弯矩分布，能否提高 DH36 板的承载下界？

沿用四边简支、角点固定的 20 mm 厚 DH36 板，比较四种中央矩形载荷。此前每个乘积势函数 F=f(x)g(y) 同时改变两个法向弯矩和扭矩。本算例为每个势函数新增独立系数 B，使 Mxx 增加 B·Fyy、Myy 减去 B·Fxx，Mxy 保持原值。

新增场的平衡方程左端等于 B·(Fxxyy−Fyyxx)=0。因 f 和 g 在各自支承边为零，新增场也满足该边法向弯矩为零的条件。先将已知平衡场嵌入新空间，把新增系数置零，并按屈服准则重新认证。随后在相同方向拟合预算下优化各系数。

用独立积分逐点重建两个法向弯矩及扭矩，计算最大主弯矩比，并对四种虚位移比较内外功。表中的下界已经过 Bernstein 控制张量的屈服认证；列出的虚功差用于检验外载平衡。

| 板 / 载荷斑 (m) | 前次下界 (MPa) | 保留下界 (MPa) | 运动学上界 (MPa) | 剩余区间 (%) | 最大虚功差绝对值 (N) |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.959638 | 1.959638 | 2.048945 | 4.3586 | 6.98e-10 |
| 2 × 1 / 2 × 1 | 0.523880 | 0.524118 | 0.529146 | 0.9503 | 3.6e-10 |
| 1 × 1 / 1 × 1 | 0.898080 | 0.898080 | 0.898080 | 0.0000 | 1.6e-10 |
| 2 × 1 / 1 × 0.25 | 1.877051 | 1.877051 | 1.902763 | 1.3513 | 5.82e-11 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-signed-load-components.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --bisect-control-patches --use-previous-field --enrich-patch-cores --signed-load-components --normal-redistribution --check-against docs/assets/gap_pp3_von_karman/dh36-normal-moment-redistribution.json
```

[回归系数与虚功残差](assets/gap_pp3_von_karman/dh36-normal-moment-redistribution.json) · [前一组平衡场](DH36-SIGNED-LOAD-COMPONENTS.md)
