# 交叉配置 Airy 势函数的核心宽高能提高板的静力承载下界吗？

四边简支、角点约束，20 mm 厚 DH36 板屈服应力为 374.2 MPa。对中央矩形内的均布压力，用上一版相同的条带、扭矩、正负压力分量和再分配矩形。改变的量是乘积势 F=f(x)g(y) 的核心半宽组合。对局部载荷，两轴各有七种已有尺度，补齐到 49 种组合；对全板载荷，补齐到 25 种。老系数沿用，新增系数初始为零。

每个势函数提供 Airy 张量 (Fᵧᵧ,Fₓₓ,−Fₓᵧ)，以及独立法向重分配 (Fᵧᵧ,−Fₓₓ,0)。两者的双散度都为零，因此保持原始载荷。材料屈服弯矩 mₚ=37.42 kN·m/m，以 Bernstein 控制张量的最大主弯矩认证场。24 次拟合预算后，以自适应细分重新认证固定场，并与先前已认证下界取大值。独立校验包括四种虚位移与解析简支方板，运动学上界单独取自既有机制。

练习：用 24mₚ/L² 求 1 m 全载方板的解析极限，再核对其保留下界。读取四个虚功残差和屈服比。对中央方斑，通过 (运动学上界−保留下界)/运动学上界 判断这次改变是否缩小了承载区间。

| 板 / 载荷斑 (m) | 势函数数 | 前次最强下界 (MPa) | 本次固定场认证 (MPa) | 保留板下界 (MPa) | 剩余区间 (%) |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 49 | 1.959638 | 1.959638 | 1.959638 | 4.3586 |
| 2 × 1 / 2 × 1 | 25 | 0.524836 | 0.525345 | 0.525345 | 0.7185 |
| 1 × 1 / 1 × 1 | 25 | 0.898080 | 0.895611 | 0.898080 | 0.0000 |
| 2 × 1 / 1 × 0.25 | 49 | 1.877051 | 1.877051 | 1.877051 | 1.3513 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_plate_mechanism_lp_bound.py
python scripts/verify_dh36_static_moment_basis.py docs/assets/gap_pp3_von_karman/dh36-crossed-patch-extents.json --include-plate-scale --refine-directions --inner-regions --initial-directions 6 --fit-budget 24 --relative-fit-tolerance .0015 --bisect-control-patches --use-previous-field --enrich-patch-cores --signed-load-components --normal-redistribution --cross-patch-extents --cross-core-extents --check-against docs/assets/gap_pp3_von_karman/dh36-crossed-potential-cores.json
python scripts/verify_dh36_fixed_field_interval.py docs/assets/gap_pp3_von_karman/dh36-crossed-potential-cores.json > /tmp/crossed-cores.json
diff -u docs/assets/gap_pp3_von_karman/dh36-crossed-potential-intervals.json /tmp/crossed-cores.json
```

[拟合幅值和虚功残差](assets/gap_pp3_von_karman/dh36-crossed-potential-cores.json) · [固定场认证](assets/gap_pp3_von_karman/dh36-crossed-potential-intervals.json)
