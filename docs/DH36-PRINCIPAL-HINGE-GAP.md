# 钢板斑外铰线的弯矩大小和方向各贡献多少？

沿用[分段虚功工况](DH36-HINGE-WORK-GAP.md)的四边简支 DH36 板、20 mm 板厚、374.2 MPa 屈服应力和中央矩形压力。单位宽度塑性弯矩 mₚ=37,420 N。读取已认证静力场和独立的屋脊运动学上界，按铰线法向分解二者之间的压力差。

设 M 为局部对称弯矩张量，λₘᵢₙ 为它最小的带符号主值。铰线单位法向为 n，Mₙₙ=nᵀMn。对本案向上且凹的位移模式，每单位斜率跳量和线长的虚功差为 mₚ+Mₙₙ。它等于两项之和：

- **主弯矩大小项** mₚ+λₘᵢₙ。它衡量该点最有利主方向距离负塑限的余量。
- **方向项** Mₙₙ−λₘᵢₙ。它衡量沿实际铰线法向所能利用的弯矩与最有利主方向之间的差异。

在每段铰线上，以斜率跳量和线长加权积分，再除以载荷斑上的位移积分。下表单位为 kPa，斑外列只计四条对角线位于载荷区以外的部分。

| 板 / 载荷斑 (m) | 全部铰线大小项 | 全部铰线方向项 | 斑外对角线大小项 | 斑外对角线方向项 |
|---|---:|---:|---:|---:|
| 2 × 1 / 0.5 × 0.5 | 29.185 | 60.121 | 27.194 | 56.733 |
| 2 × 1 / 全板 | 2.824 | 1.486 | 0 | 0 |
| 1 × 1 / 全板 | 2.4694 | 0.00004 | 0 | 0 |
| 2 × 1 / 1 × 0.25 | 7.516 | 18.196 | 5.989 | 15.466 |

中央方斑斑外对角线的 83.927 kPa 中，方向项占 67.60%。沿真实铰线作局部投影可定位余量；能提高多少静力下界仍须以满足全板平衡和屈服条件的新场验证。均布正方板行专指选定静力场，另一个可行场已经达到解析解。

逐区域两项之和均恢复独立归档的总差。主值含平方根，分别用 32 点和 64 点高斯规则复核，四个工况的方向项最大阶次差为 0.00337 Pa。两次 64 点计算逐字节一致，原有总差回归仍可逐字节重建。[分区贡献和积分阶次差](assets/gap_pp3_von_karman/dh36-principal-hinge-gap.json) · [固定静力场证书](DH36-FIXED-FIELD-CERTIFICATE.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
python scripts/verify_dh36_principal_hinge_gap.py "$d" > /tmp/dh36-principal.json
diff -u "$d/dh36-principal-hinge-gap.json" /tmp/dh36-principal.json
python -m pytest -q tests/test_dh36_hinge_work_gap.py tests/test_plate_mechanism_lp_bound.py
```

[重新拟合并认证沿铰线构造的平衡场](DH36-RIDGE-MOMENT-REFIT.md)
