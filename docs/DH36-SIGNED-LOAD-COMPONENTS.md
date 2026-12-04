# 允许条带与扭矩的载荷分量带符号，板的认证承载下界会提高吗？

取四边简支且角点固定的 20 mm DH36 板。中央矩形上施加均布压力。扭矩场、横向条带场和纵向条带场各自平衡相同形状的单位载荷。因此叠加后，施加于同一矩形的总压力等于三个系数之和。单个系数为负表示弯矩场的线性组合，实际外载仍由三项之和确定。

以之前已认证的平衡场为可行初值，保留相同的势函数、子区、Bernstein 分片和方向拟合预算。放开三个载荷分量各自的非负限制。重新认证主弯矩，按屈服面缩放；独立积分四种虚位移下的内外功，并与运动学上界核对。

读表时先把扭矩、横条带和纵条带的压力分量相加，得到新拟合压力。保留下界取新拟合与之前可行下界的较大值。区间宽度为上、下界之差除以上界。

| 板 / 载荷斑 (m) | 三个分量：扭 / 横 / 纵 (MPa) | 前次下界 (MPa) | 保留下界 (MPa) | 上界 (MPa) | 区间宽度 (%) |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.959638 / 0.000000 / 0.000000 | 1.959638 | 1.959638 | 2.048945 | 4.3586 |
| 2 × 1 / 2 × 1 | 0.172371 / 0.000000 / 0.350875 | 0.523880 | 0.523880 | 0.529146 | 0.9952 |
| 1 × 1 / 1 × 1 | 0.895342 / 0.000000 / 0.000269 | 0.898080 | 0.898080 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 1.478714 / 0.000000 / 0.398337 | 1.877051 | 1.877051 | 1.902763 | 1.3513 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-enriched-controls.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --bisect-control-patches --use-previous-field --enrich-patch-cores --signed-load-components --check-against docs/assets/gap_pp3_von_karman/dh36-signed-load-components.json
```

[回归系数与虚功残差](assets/gap_pp3_von_karman/dh36-signed-load-components.json) · [前一组平衡场](DH36-ENRICHED-POTENTIAL-CORES.md)
