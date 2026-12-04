# DH36 简支板交叉位势的受控比较

板厚 20 mm，屈服应力 374.2 MPa。对中央矩形均压区，两组计算从相同的已归档平衡弯矩场出发。对照组在原有基底上再做一次联合调整。扩展组把此前新增对角线位势的横、纵坐标两两组合，在原有分区内增加自平衡弯矩模式。两组采用相同的 0.05 归一化系数步幅和最多 30 次约束更新。比较候选场经全板递归 Bernstein 认证后的压力。

| 板 / 受压区 (m) | 原基底继续优化 (MPa) | 交叉基底 (MPa) | 最佳已证下界 (MPa) | 独立上界 (MPa) | 剩余区间占上界 |
|---|---:|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 1.963232 | 1.964571 | 1.964571 | 2.048945 | 4.1179% |
| 2 × 1 / 2 × 1 | 0.525685 | 0.525813 | 0.525813 | 0.529146 | 0.6299% |
| 1 × 1 / 1 × 1 | 0.897063 | 0.897103 | 0.898080 | 0.898080 | 0.0000% |
| 2 × 1 / 1 × 0.25 | 1.878759 | 1.879347 | 1.879347 | 1.902763 | 1.2306% |

独立运动学上界取自[屋脊屈服线基准](DH36-RIDGE-MOMENT-REFIT.md)引用的载荷机制。均布正方板的解析压力为 24mₚ/a²，等于 0.898080 MPa。每个候选场另外检验四个正弦试位移的内外虚功，残差绝对值须小于 10⁻⁷ N。表中最佳下界还包括此前独立认证的压力。

从 TensorFEM 根目录复算两组场、载荷证书和虚功误差：

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
for mode in control crossed; do
  python scripts/verify_dh36_ridge_moment_refit.py "$d" --ridge-grid "$mode" > "/tmp/$mode.json"
  diff -u "$d/dh36-ridge-grid-$mode.json" "/tmp/$mode.json"
done
python -m pytest -q tests/test_dh36_ridge_moment_refit.py tests/test_plate_patch_plastic_bounds.py
```

[原基底计算](assets/gap_pp3_von_karman/dh36-ridge-grid-control.json) · [交叉基底计算](assets/gap_pp3_von_karman/dh36-ridge-grid-crossed.json)

[对照两轴的屋脊运动学上界](DH36-AXIS-AWARE-RIDGE.md)
