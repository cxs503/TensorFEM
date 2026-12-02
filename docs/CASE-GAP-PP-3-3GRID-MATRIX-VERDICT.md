# GAP-PP-3 低温钢板三网格载荷与卸载判定

本文依据已入库的三网格数据。旧版表格同时引用了互不相容的屈服压力和误差，相关结论已经撤回。[原版文档](https://github.com/cxs503/TensorFEM/blob/dfce4dcb/docs/CASE-GAP-PP-3-3GRID-MATRIX-VERDICT.md) · [复核记录](AUDIT-GAP-PP-3-3GRID-BUNDLE.md)

## 1 案例（几何/材料/载荷）

| 项 | 值 |
|---|---|
| 板 | a=2.0 m, b=1.0 m, t=0.02 m（aspect=2.00, t/b=0.0200） |
| 钢级 / 温度 | DH36 / -20.0 °C |
| 流变应力 σ_y | 374.2000 MPa（linear fit） |
| 等向硬化 H | 1000.0000 MPa |
| 斑 | 0.5 x 0.5 m 中心斑 |
| 单元 | 分层 Mindlin Shell4（Q4, 2x2 Gauss），layers = 9 |
| 解析首次屈服压力 p_y | 0.7125 MPa |
| 屈服线上限 p_UB | 2.0528 MPa |
| 条带下限 p_LB | 0.5702 MPa |
| Ilyushin 正弦上限 | 1.7060 MPa |
| 上下界宽度比（可接受性） | 3.60 |

## 2 方法

1. `low_temperature_flow_stress` 给低温流变应力档；`analytic_first_yield_pressure`（Navier 双正弦 + Mises 表面应力 6M/t²）给屈服压力；`yield_line_patch_upper_bound`、`ilyushin_sine_upper_bound`、`strip_lower_bound` 给塑性上下界。
2. `run_patch_plastic_path` 载荷控制积分分层壳（几何刚度 + 面内嵌固），Newton 失败或收敛到截面外状态时二分增量；到峰值后卸载读永久挠度。
3. `limit_load_from_path` 用双切线 / 2 倍挠度 / 刚度三类定义提取极限载荷并过可接受性门。
4. `scripts/gap_pp3_3grid_study.py` 逐网格求解（对齐网格族 8x4 / 16x8 / 24x12，斑边必须落在单元边上），`gap_pp3_3grid_merge.py` 合并并计算判据块。

## 3 归档计算结果

| 网格 | 单元 | 自由度 | 弹性偏置 | 首次屈服 (MPa) | 原始偏差 | 路径极限估计 (MPa) | 相对屈服线上限 | 零压残余挠度 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8x4 | 32 | 270 | -15.57% | 0.9241 | +29.70% | 1.4248 | -30.59% | 25.906 |
| 16x8 | 128 | 918 | -3.23% | 0.8597 | +20.66% | 1.4273 | -30.47% | 14.560 |
| 24x12 | 288 | 1950 | -1.38% | 0.8582 | +20.44% | 1.4086 | -31.38% | 卸载未完成 |

使用 `python scripts/rebuild_gap_pp3_3grid_verdict_doc.py` 可重建表格。压力为板面局部斑载压力。永久挠度取卸载到零压后的板中心挠度。[原始数据](assets/gap_pp3_3grid_results.json)

## 4 验收判断

- **首次屈服仍待验证。** 最细网格的首次屈服压力比线性 Navier 参考高 20.44%。本算例包含几何非线性及面内约束，线性小挠度参考的边界和力学假设不同。现有三网格序列也不足以支持 Richardson 外推。
- **极限压力与屈服线上限的 10% 误差目标尚未达到。** 三个路径估计均落在 0.5702 至 2.0528 MPa 的宽参考区间内。最细网格的路径估计比上限低 31.38%。此指标比较路径提取值与理论上限，不能据此认定精确塌落载荷。
- **零压残余挠度有两组有效值。** 24×12 网格最后一次卸载至零压未收敛，记录的 23.283 mm 是部分卸载挠度。将它计入三网格永久挠度收敛比较会高估证据。历史归档只有加载曲线和卸载摘要，新算例同时记录每个收敛卸载步的压力和挠度。

运行 `python scripts/audit_gap_pp3_3grid_bundle.py docs/assets/gap_pp3_3grid_results.json` 检查归档数据的代数一致性。

新输出中的 `load_history.loading` 与 `load_history.unloading` 分别记录每个收敛增量的实际压力（Pa）、中心挠度（m）、等效塑性应变、外推表面 Mises 应力（Pa）和截面弯矩比。表面外推采用弹性线性厚度分布，用于定位首次屈服。进入塑性后，该外推值不宜作为真实表面应力。各网格的加载梯级、卸载目标及约束写入同一证据包。可用下列命令重算并独立复核。

```sh
for grid in 8x4 16x8 24x12; do
    python scripts/gap_pp3_3grid_study.py --grids "$grid" --out "outputs/plate-$grid.json" || exit 1
done
python scripts/gap_pp3_3grid_merge.py outputs/plate-8x4.json outputs/plate-16x8.json outputs/plate-24x12.json --out outputs/plate-history.json
python scripts/audit_gap_pp3_3grid_bundle.py outputs/plate-history.json
```

## 小挠度自由面内边界的独立弹性对照

在相同尺寸、材料和压力斑上施加 1000 Pa，关闭几何非线性并允许面内自由变形。此载荷下三个网格均未出现塑性应变。Navier 解保留到两个方向的第 61 阶奇数谐波，在与壳单元相同的 2×2 面内高斯位置采样，同时记录板中心及角点。等效表面应力包括弯矩和扭矩产生的剪应力。对支承边上的点，挠度为零时扭矩仍可非零。

| 网格 | 解析高斯点峰值相对解析中心 | FE 与同位置解析峰值的偏差 | 中心挠度偏差 | 由弹性应力线性推算的首次屈服压力 (MPa) |
|---|---:|---:|---:|---:|
| 8×4 | −2.536% | −13.361% | −4.885% | 0.843885 |
| 16×8 | −0.636% | −2.603% | −0.743% | 0.736322 |
| 24×12 | −0.282% | −1.085% | +0.045% | 0.722451 |

最细网格上的 0.722451 MPa 是由未屈服弹性场推算的压力。它与上表采用面内约束、几何非线性的实际加载路径有不同的力学含义。运行 `PYTHONPATH=src python scripts/verify_patch_plate_elastic_sampling.py` 复现。[完整弹性场采样](assets/gap_pp3_elastic_sampling.json)

## 带卸载原始步的重新计算

8×4 网格的应力首次越过屈服阈值时，按相邻加载步插值得到 0.924096 MPa，与历史归档相符。此次计算接受了 6 个加载点，路径极限估计为 1.414530 MPa，3 个预定卸载步完成后，零压中心残余挠度为 24.314 mm。历史归档有 7 个加载点，给出的对应值为 1.424753 MPa 和 25.906 mm。相同的预定加载梯级产生了不同的接受路径，目前尚未确定差异来源。[包含应力、弯矩和挠度的本次原始记录](assets/gap_pp3_accepted_paths/plate-8x4.json)

## 各向同性硬化截面承载判据

对 1 m 方板、厚度 20 mm、三层积分、初始屈服强度 355 MPa、硬化模量 20 GPa 的算例，旧判据把每一步的弯矩限制在初始塑性弯矩的 8/9，最后接受的压力为 1.213689 MPa。按层采用当前流动应力后，六个预定加载步全部完成。终点压力为 1.447381 MPa，最大归一化弯矩为 0.949658，最大等效塑性应变为 0.00121348。两次计算的表面初始屈服压力均为 0.809347 MPa，相对 Navier 参考 0.804101 MPa 高 0.65%。

在每个面内高斯点，对 J2 等效弯矩使用三角不等式，上界为各层当前流动应力乘以层厚和距中面距离绝对值的总和。硬化模量为零时还原初始截面上界。回归同时检查两个积分点，防止硬化位置的承载力掩盖另一位置的超载。

```bash
PYTHONPATH=src python -m pytest -q tests/test_plate_patch_plastic_limit.py -k 'hardened_section_bound or yield_is_detected'
```

从历史三网格的压力和中心挠度逐步复算，使用原报告的 0.30 刚度判据，三个网格的极限估计分别为 1.424753、1.427323 和 1.408611 MPa。后两个网格的末段柔度未达到弹性柔度的三倍，切线交点 0.509350 和 0.072375 MPa 仅存入拒绝记录。修复前通用提取器可能把这两个正值选作极限值，或用其放大方法间离差。历史表中人工选取的刚度判据结果与本次复算一致。各网格复算使用已归档的加载步，仅校验极限载荷提取算法。[历史加载路径](assets/gap_pp3_3grid_results.json)

## 塑性参考的屈服面与加载面积

在 1 m 方板、厚度 20 mm、屈服应力 355 MPa、中心 0.5 × 0.5 m 压力斑上，同一个四条对角铰线机构的 Johansen 上界为 1.704000 MPa。对理想弹塑性平面应力 J2 材料，铰线法向弯矩在切向弯矩等于其一半、扭矩为零时达到最大值，等于单轴塑性弯矩的 2/√3 倍；对应的连续截面上界为 1.9676 MPa。三层中点积分又将该机构的离散塑性弯矩乘以 8/9。这里的上界用于小变形、理想塑性纯弯曲；具有硬化或面内膜力的加载路径需单独判定。调用 `yield_line_patch_upper_bound(..., yield_criterion="von_mises")` 复算。

对于光滑的 Johansen 双正弦机构，外力功现按矩形载荷范围解析积分。即使压力斑窄于积分单元、其中没有积分点，也能获得非零的外力功。积分点仍用于计算全板内耗散。运行 `PYTHONPATH=src python -m pytest -q tests/test_plate_patch_plastic_bounds.py` 核对屈服椭圆、外力功及网格加密结果。
