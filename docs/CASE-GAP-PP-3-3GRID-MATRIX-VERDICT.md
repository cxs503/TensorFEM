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

## 方板回归中的加载终点与极限估计

8×8 方板、三层积分、硬化模量 1 MPa 的近理想塑性算例完成六个预定加载步，终点压力 2.412302 MPa。用第一点与原点确定弹性斜率，再用最后两个接受点确定末段斜率，两直线在 1.607723 MPa 相交。双挠度法给出 1.618940 MPa。按同一套默认判据，所有有效估计的范围为 1.465574–1.996308 MPa，最大值比最小值高 36.21%。

双切线估计相对 Johansen 连续截面铰线上界低 5.65%，相对 J2 连续截面铰线上界低 18.29%，相对三层中点积分的理想塑性 J2 铰线上界低 8.08%。拟合末点的挠度为 0.319654 m，约为板厚的 16 倍，超出小转角结果可用于工程解释的范围。因此本次对照只校验路径提取和参考量；方板极限载荷的物理精度仍需验证。[六个接受点、材料参数、各判据与参考量](assets/gap_pp3_square_anchor_tangents.json)

## 中等转角下的膜应变与卸载

`geometric=True` 现按 von Kármán 运动学把横向斜率产生的膜应变加入分层本构更新，并在同一高斯点计算内力、材料切线和初应力切线。旧版只修改迭代切线。以 2 m² 斜四边形单元施加斜率 (0.03, −0.02)，厚度 20 mm，得到解析面内应力 (117.6923, 77.3077, −48.4615) MPa 和沿该位移方向的内力虚功 7800 J。单元在空间旋转 0.7 rad 后得到相同的材料坐标应力；中心差分检验了切线。

对 1 m 方板、0.5 m 方形中心压力斑、面内约束、4×4 网格，两种算法在 1 kPa 下的中心挠度均为 0.014219 mm；在 0.8 MPa 下分别为 11.375456 mm（旧）和 9.099338 mm（修正）。两条路径的层内累积塑性应变均为零，卸载后均回到零挠度。差异来自挠曲产生的膜力。[相同载荷下的完整路径](assets/gap_pp3_von_karman/square_pressure_sweep.json)

对 DH36 低温矩形板，修正后的 8×4 网格完成五个加载和三个卸载步。表面外推应力插值得到首次屈服压力 1.029239 MPa，零压力残余挠度 1.612805 mm。该路径的末段柔度为初始柔度的 0.362 倍，各极限载荷判据均未触发。后续网格须采用相同的膜应变模型才能参与加密对照。[加载、卸载、判据与参考量](assets/gap_pp3_von_karman/plate-8x4.json)

## 与独立解析条带解的四网格对照

两端面内不可移动的简支条带长 1 m、厚 10 mm，泊松比为零，承受 30 kPa 均布压力。条带参考解直接求解常轴力下的挠曲微分方程，并由两端位移相容方程确定轴力。Shell4 采用一排四边形，通过右端轴向反力除以宽度测出膜力。各网格均保持弹性。

| 跨度单元数 | 跨中挠度 (mm) | 挠度相对偏差 | 膜力 (kN/m) | 膜力相对偏差 |
|---:|---:|---:|---:|---:|
| 4 | 7.81072 | +0.341% | 301.492 | −5.779% |
| 8 | 7.79385 | +0.124% | 315.584 | −1.376% |
| 16 | 7.78686 | +0.034% | 318.912 | −0.336% |
| 32 | 7.78497 | +0.010% | 319.732 | −0.079% |

运行 `PYTHONPATH=src python scripts/verify_layered_shell_membrane_strip.py` 复算。这里检验的是中等挠度下膜力和挠度的网格收敛；塑性残余挠度仍由独立的加载—卸载路径评估。[解析值与四网格数据](assets/gap_pp3_von_karman/restrained_strip.json)

## DH36 矩形板的三网格加载与零压残余挠度

采用相同的 von Kármán 膜应变、压力斑、材料、面内约束和压力序列，逐网格计算。各网格均完成五个加载步和三个卸载步，最后一个接受点的压力为零。

| 网格 | 表面首次屈服压力 (MPa) | 零压中心残余挠度 (mm) | 检出的极限载荷 |
|---|---:|---:|---|
| 8×4 | 1.029239 | 1.612805 | 未检出 |
| 16×8 | 0.939778 | 2.387325 | 未检出 |
| 24×12 | 0.935133 | 2.468507 | 未检出 |

从 16×8 加密到 24×12，首次屈服压力降低 0.49%，残余挠度增加 3.40%（均相对 16×8）。这两个变化衡量网格敏感性。细网格首次屈服压力比线性 Navier 值高 31.24%，两种模型的膜力条件不同，尚缺同等约束的独立塑性参考。数据审核的 31 项检查中有一项警告，Navier 偏差序列的表观阶数过低，不能据此外推精度。当前压力路径也不足以给出极限压力误差。[三网格完整逐步记录](assets/gap_pp3_von_karman/three_grids.json)

32×16 网格复算的首次屈服压力为 0.931945 MPa，零压残余挠度为 2.499786 mm，五个加载与三个卸载步均完成。相对 24×12，屈服压力再降 0.34%，残余挠度增加 1.27%。全程未检出极限压力。[32×16 载荷历史](assets/gap_pp3_von_karman/plate-32x16.json)

## 等双轴塑性截面的自由回弹

令厚 20 mm 的板在两个方向承受相同曲率，峰值 0.236667 m⁻¹ 为表面屈服曲率的两倍。材料参数为 E = 210 GPa、ν = 0.3、初始屈服应力 355 MPa、各向同性硬化模量 H = 2 GPa。等双轴应力下，J2 等效应力等于一个主应力的绝对值，每个拉伸方向的塑性应变为等效塑性应变的一半。等双轴弹性模量 B = E/(1−ν)，屈服后切线为 1/(1/B + 1/(2H))。对弹性芯和两侧塑性区分别积分，得到每方向峰值弯矩 32736.294 N（单位宽度）；卸载到弯矩为零，按弹性截面刚度 B t³/12 回弹，残余曲率为 0.07298520 m⁻¹。

关闭厚度修正时，4 层至 32 层的残余曲率偏差由 −4.00% 降至 −0.059%。原有厚度修正开启时，两者分别为 −10.00% 和 −0.156%。重新提交相同峰值位移时，四层模型的弯矩变化了 1277.24 N。原因在于层内弯矩使用本步材料切线乘以总曲率，塑性状态重新计算时切线可能切换。该现象单独列为求解缺口。运行 `PYTHONPATH=src python scripts/verify_layered_shell_springback.py` 可复算两种厚度积分的十组数据。[截面参考与实测结果](assets/gap_pp3_von_karman/section_springback.json)

### 每层两个独立材料点的厚度积分

`LayeredShell4Model(..., gauss_thickness=True)` 在每层的两个 Gauss 点分别更新 J2 塑性历史，并用这两个点的应力和一致切线积分内力与刚度。原有层中点应力仍可用于观察。重启时保留完整材料点历史。旧的单中点塑性状态只能以层内常量初始化新规则。常规板算例继续使用其原先指定的厚度规则。

在上述等双轴回弹算例中，9 层时屈服界面落在层内，峰值弯矩偏差为 +0.147%，残余曲率偏差为 −0.329%，同一已接受位移重算的弯矩差低于 10⁻⁸ N。4、8、16 和 32 层恰好让屈服界面落在层边界，两个 Gauss 点精确积分分段二次的弯矩被积函数，误差在双精度舍入范围内。卸载到零弯矩时，积分点未发生额外塑性流动。这一结果验证指定截面和荷载路径；整板压力斑的极限载荷与截面验收分开记录。[三种厚度规则、十五组回弹数据](assets/gap_pp3_von_karman/section_springback_gauss.json)

压力斑板的加载和卸载也可以显式选择每层两个材料点。调用 `plate_capacity_summary(..., gauss_thickness=True)` 或执行 `PYTHONPATH=src python scripts/gap_pp3_3grid_study.py --gauss-thickness --grids 8x4 --out /tmp/plate-gauss-8x4.json`。截面屈服判定、当前硬化容量、弯矩和表面应力外推均使用实际积分位置。积分点按厚度从下至上排序。对单层、厚度 2 的截面，两个采样位置为 ±1/√3；解析线性应力在表面达到 100 时，归一化弯矩为 2/3，离散理想塑性截面上限为 2/√3。

DH36 矩形板 8×4 网格、9 层、每层 2 点完成五个加载和三个卸载步。首次屈服压力为 1.029239 MPa，零压残余挠度为 1.708902 mm。旧规则在相同网格和载荷下为 1.612805 mm，新结果高 5.96%。两条路径均未检出极限压力。这个对照衡量厚度积分对整板卸载的影响。[每个接受步的实测结果](assets/gap_pp3_von_karman/plate-gauss-8x4.json)

## 屈服压力对加载步长的敏感性

对相同面内约束和相同 von Kármán 膜应变，沿纯弹性平衡路径求解“最大表面等效应力 = 374.2 MPa”。均质截面的弹性应力沿厚度线性，用两层即可恢复表面应力。数值求根后在根两侧各 1 Pa 重新求平衡，确认应力从下方穿过目标。该方法独立于压力斑弹塑性路径的加载步长和已屈服材料点的应力外推，两者共享 Shell4 空间离散。

| 网格 | 弹性平衡路径的表面屈服压力 (MPa) | 原五步加载、旧厚度规则的插值偏差 |
|---|---:|---:|
| 8×4 | 1.024967 | +0.42% |
| 16×8 | 0.873934 | +7.53% |
| 24×12 | 0.859073 | +8.85% |
| 32×16 | 0.853885 | +9.14% |

原加载序列从 0.641263 MPa 一步跳到 1.068771 MPa。在 16×8 双 Gauss 点计算中，该步已经发生层内塑性；按两个端点外推应力插值得到 1.018689 MPa，比相同网格的弹性屈服事件高 16.56%。16×8 网格卸载到零压的残余挠度为 2.468936 mm。[四网格逐次平衡应力](assets/gap_pp3_von_karman/elastic_surface_yield.json) · [16×8 双点载荷路径](assets/gap_pp3_von_karman/plate-gauss-16x8.json)

用 `PYTHONPATH=src python scripts/verify_patch_surface_yield.py --grids 8x4,16x8,24x12,32x16` 复算。弹塑性求解器现支持 `yield_bracket_Pa`；超过指定压力区间宽度的首次屈服试步会先二分，只有接受的应力与塑性历史才进入下一步。用 `--gauss-thickness --yield-bracket-pa 5000` 控制压力斑网格研究的首次屈服区间。线性小板回归以一次低载弹性解独立预测屈服压力，检查事件区间宽度、屈服压力和最终载荷。

8×4 整板首次屈服的步长对照采用相同材料、网格、厚度积分和目标载荷。原五步路径给出 1,029,239.48 Pa，比同网格弹性平衡根高 4,272.64 Pa。将首次屈服试步区间限制在 5,000 Pa 后，共接受 12 个加载点，得到 1,024,967.05 Pa，落入独立求根的 ±1 Pa 核对区间。两条路径均完成三步卸载，残余挠度均为 1.708902 mm。该结果验证了粗网格上的屈服定位；空间离散误差需另行衡量。[细化加载路径](assets/gap_pp3_von_karman/plate-gauss-refined-8x4.json)

16×8 网格在同样的 5,000 Pa 试步限制下，以 871,716.51 Pa 和 875,056.42 Pa 两个已接受平衡状态夹住首次表面屈服。插值结果为 873,934.44 Pa，比同网格独立弹性平衡根高 0.60 Pa。原五步路径高估 144,755.05 Pa（16.56%）。细化后共接受 12 个加载点，三步卸载后的永久挠度从 2.468936 mm 变为 2.468925 mm。该载荷路径仍未检出极限压力。[细化加载与卸载记录](assets/gap_pp3_von_karman/plate-gauss-refined-16x8.json)

可使用 `scripts/compare_patch_surface_yield.py` 复核以上数字。第一个参数为 `elastic_surface_yield.json`，后续参数为同一配置的一个或多个网格结果。脚本核对板尺寸、材料、面内约束和屈服强度，逐网格输出已接受加载点夹住的压力区间、对独立根的 Pa 偏差以及卸载残余挠度。[8×4 和 16×8 的复核结果](assets/gap_pp3_von_karman/bracketed_surface_yield_comparison.json)

24×12 网格的 12 个加载点将首次表面屈服夹在 858356.87 至 861696.78 Pa。插值压力为 859073.53 Pa，比同网格的独立弹性平衡根高 0.47 Pa（0.0000544%）。三步卸载后的永久挠度为 2.565261 mm，比 16×8 网格高 3.90%。前者核对加载事件定位，后者显示残余挠度仍有空间离散误差。[24×12 加卸载路径](assets/gap_pp3_von_karman/plate-gauss-refined-24x12.json) · [三种网格逐项对照](assets/gap_pp3_von_karman/bracketed_surface_yield_comparison.json)

## 独立薄板解对首次表面屈服的核对

对同一块 2 m × 1 m × 20 mm 四边简支、面内受约束的 DH36 板，在中央 0.5 m × 0.5 m 区域均匀加压。独立 Ritz 解以正弦基函数求解 Föppl–von Kármán 薄板的膜与弯曲能量平衡，在上下表面寻找 von Mises 应力首次达到 374.2 MPa 的压力。该解与 Shell4 使用相同材料和载荷，位移基函数、平衡方程组装和应力取样各自独立。Kirchhoff 薄板忽略横向剪切变形。

| 每个方向保留的模态数 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|
| 屈服压力 (kPa) | 843.16 | 847.73 | 849.98 | 848.51 | 847.22 |

十阶解在板中心首次达到屈服，中心挠度为 12.261 mm。将每轴积分点数从 60 增至 80、四分之一板的每轴应力采样数从 97 增至 129，十阶压力变化小于 0.001 Pa。模态截断的影响更大，八至十阶间的压力跨度为 2.75 kPa。与十阶解对照，24×12 和 32×16 的 Shell4 弹性屈服压力分别高 1.40% 和 0.79%。这个误差同时包含板模型与空间离散差异。亚帕级的同网格求根核对只衡量事件定位精度。[模态阶数、应力峰值位置、平衡残差和四个 Shell4 网格的偏差](assets/gap_pp3_von_karman/ritz_surface_yield.json)

在仓库根目录运行以下命令可重建表格及积分加密对照。小载荷测试按相同截断阶数与 Navier 解核对中心柔度和表面应力，有限载荷测试用能量差分核对平衡。

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python scripts/verify_patch_ritz_yield.py --orders 1 2 3 4 5 6 --samples 65
python scripts/verify_patch_ritz_yield.py --orders 7 8 9 10 --samples 97
python scripts/verify_patch_ritz_yield.py --orders 10 --quadrature-factor 8 --samples 129
python -m pytest -q tests/test_patch_ritz_yield.py
```

## 横向剪切与平面应力取样位置

新增 Mindlin–von Kármán 独立 Ritz 解，按 Shell4 的剪切修正系数 5/6 计算横向剪切能，四边固定挠度和面内位移，边界转角自由。每个方向的转角使用独立基函数，边界切向转角由附加自由度表示。在线弹性截面上先求转角平衡并消去转角，再求非线性膜平衡。回归用未消元的完整能量核对方向导数，并与边界切向转角固定时的解析 Navier 刚度上界对照。

在相同 12 阶、每轴 84 个积分点和四分之一板 129×129 个应力采样点下，Kirchhoff 解为 846.623 kPa，Mindlin 解为 846.310 kPa。计入剪切后压力降低 0.037%，屈服时中心挠度从 12.256 增至 12.280 mm。Mindlin 的 8、10、12 阶压力分别为 849.913、847.029、846.310 kPa。这批解仍可见模态截断误差。

Shell4 在每个单元的四个平面 Gauss 点处外推上下表面应力。在相同位置观察独立 Mindlin 解，可以分开应力取样与其余差异。下表的取样偏移以 846.310 kPa 为基准，最后一列以同一组 Gauss 点的独立解为基准。

| Shell4 网格 | 同点 Mindlin 屈服压力 (kPa) | 取样偏移 (kPa) | Shell4 相对同点 Mindlin 的偏差 |
|---|---:|---:|---:|
| 8×4 | 875.099 | +28.788 | +17.126% |
| 16×8 | 853.140 | +6.830 | +2.437% |
| 24×12 | 849.300 | +2.990 | +1.151% |
| 32×16 | 847.982 | +1.672 | +0.696% |
| 48×24 | 847.050 | +0.740 | +0.312% |
| 64×32 | 846.726 | +0.415 | +0.166% |

32×16 的 Shell4 压力为 853.885 kPa。按相同位置取样后，仍比独立解高 5.902 kPa。可用 `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/verify_patch_ritz_yield.py --plate-theory mindlin --orders 12 --quadrature-factor 7 --samples 129` 复算，在命令后加 `--shell-gauss-grid 32 16` 切换到同点取样。48×24 的 Shell4 压力为 849.693 kPa，与同点参考相差 2.643 kPa。64×32 网格采用稀疏切线，压力为 848.134 kPa，与同点参考相差 1.408 kPa。六个 Gauss 网格都使用同一阶数与积分规则。[压力、峰值坐标、中心挠度与平衡残差](assets/gap_pp3_von_karman/ritz_mindlin_yield.json)

## 稀疏切线矩阵与加卸载验证

分层 Shell4 可用 `sparse_tangent=True` 逐单元组装 COO 切线，约束消元后用 CPU SuperLU 求解牛顿增量。该选项沿用同一内力、材料更新及屈服区间细化过程。8×4、16×8 网格的首次表面屈服弹性平衡根与原稠密求解均相差小于 0.000001 Pa。8×4 板的稀疏弹塑性路径复现了稠密路径的 12 个加载点与 3 个卸载点，零压残余挠度为 1.708902 mm。两单元回归还逐步比较了反力、位移、应力和塑性硬化变量。

48×24 网格有 7,350 个自由度，完整双精度稠密矩阵需要 432,180,000 字节。实装 COO 矩阵的数值和坐标索引共占 9,145,440 字节，减少 97.88%。这里测量的是已组装切线本身；单元缓存、材料历史、约束消元及 LU 因子另占内存。[四个网格的存储、屈服根和加卸载对照](assets/gap_pp3_von_karman/sparse_shell4_comparison.json)

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_patch_surface_yield.py --grids 8x4,16x8,32x16,48x24 --storage-only
python scripts/verify_patch_surface_yield.py --grids 8x4,16x8 --sparse-tangent
python scripts/gap_pp3_3grid_study.py --grids 8x4 --gauss-thickness --yield-bracket-pa 5000 --sparse-tangent --out /tmp/plate-sparse-8x4.json
```

## 48×24 网格的独立参考解阶数检查

中心压力斑和所选位移、转角基函数关于板中线具有反射对称性。新增
`--fold-quadrature` 选项将原 Gauss 规则的镜像节点成对计权，奇数规则
的中心点保留一次。每轴 84 个节点时，实际计算的平面点由 7056 降为
1764。12 阶首次屈服压力与完整积分相差小于 0.000001 Pa。回归同时覆盖
奇数、偶数积分规则以及 Kirchhoff、Mindlin 两种理论。

| 每轴模态数 | 每轴 Gauss 点数 | 同点 Mindlin 压力 (kPa) | Shell4 压力相对偏高 |
|---:|---:|---:|---:|
| 12 | 84 | 847.050 | 0.312% |
| 14 | 98 | 847.223 | 0.292% |
| 16 | 112 | 847.669 | 0.239% |
| 18 | 126 | 847.274 | 0.286% |

固定 16 阶，将每轴积分点从 112 增至 128，压力变化小于 0.000001 Pa。
固定 48×24 的应力观测点，12 至 18 阶的压力跨度为 0.619 kPa，随阶数
非单调。因此 0.312% 是相对 12 阶解的偏差，当前阶数扫描给出的范围是
0.239% 至 0.312%。[各阶压力、峰值位置、挠度与残差](assets/gap_pp3_von_karman/mindlin_modal_refinement_48x24.json)

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python scripts/verify_patch_ritz_yield.py --plate-theory mindlin --orders 12 14 16 18 --quadrature-factor 7 --shell-gauss-grid 48 24 --fold-quadrature
python scripts/verify_patch_ritz_yield.py --plate-theory mindlin --orders 16 --quadrature-factor 8 --shell-gauss-grid 48 24 --fold-quadrature
```

64×32 壳网格给出的首次表面屈服压力为 848.134 kPa。按相同 Gauss 点观察
12、14、16、18 阶 Mindlin 解，分别为 846.726、846.879、847.368、
846.933 kPa。Shell4 相对偏差分别为 0.166%、0.148%、0.090%、0.142%。
与 48×24 对照时，四个阶数均显示网格加密后偏差减小。两张壳网格都可见
参考压力随模态阶数非单调变化。用上面的阶数扫描命令并指定
`--shell-gauss-grid 64 32` 即可复算。[64×32 同点阶数扫描](assets/gap_pp3_von_karman/mindlin_modal_refinement_64x32.json)

## 反向屈服后的自由回弹

采用相同 DH36 参数，在矩形截面上先施加双向等曲率 +0.317888 m⁻¹，再反向到
−0.254311 m⁻¹，最后卸至零弯矩。独立参考在每根纤维上使用等双轴平面应力的标量
屈服条件和各向同性硬化律，再对厚度积分。正向与反向参考弯矩分别为
35.6061 和 −34.9522 kN·m/m，释放后的曲率为 −0.0761563 m⁻¹。

Shell4 每层使用两个独立 J2 点。4、9、16、32 层的残余曲率相对误差依次为
+1.271%、+0.889%、+0.412%、−0.055%。32 层反向弯矩偏差为 +0.0234%。
这项验证覆盖反向塑性累积与零弯矩释放；整板卸载后的永久挠度需用整板网格研究评定。
用 `PYTHONPATH=src python scripts/verify_layered_shell_reverse_bending.py` 复算。
[材料参数、各层数的弯矩和残余曲率](assets/gap_pp3_von_karman/reverse_bending_section.json)

逐纤维检查采用各自的实际 Gauss 位置和对应网格的释放曲率。覆盖全部四种层数、
四个面内积分点以及正向、反向和释放三个状态。相对独立标量纤维解，最大应力分量
绝对偏差为 5.22×10⁻⁷ Pa，最大等效塑性应变绝对偏差为 9.55×10⁻¹⁸。
这将厚度积分导致的截面曲率偏差与材料点应力更新误差区分开来。

## 32×16 整板加载、卸载与首次屈服

在 2 m × 1 m、厚 0.020 m 的 DH36 板上，中心 0.5 m × 0.5 m 区域承受均布压力。
本次运行使用面内受约束的 von Kármán 壳、每层两个 Gauss 积分点和稀疏切线矩阵。
12 个加载点中，首次表面屈服落在 851677.054 至 855016.964 Pa 之间。
由路径插值得到 853885.183 Pa；相同网格上的独立弹性求根为 853884.532 Pa，
相差 0.652 Pa。该比较检验同一离散模型中的首次屈服提取。与连续板模型的空间离散误差须另行对照。

峰值压力为 1.923788 MPa。三步卸载到零压力后，中心残余挠度为 2.595806 mm，
较 24×12 网格增加 0.0305 mm。这里记录了整板回弹的网格变化；残余挠度尚缺独立实测参考，峰值压力也未被确认为极限载荷。

```sh
p=docs/assets/gap_pp3_von_karman
PYTHONPATH=src python scripts/gap_pp3_3grid_study.py --grids 32x16 --gauss-thickness --yield-bracket-pa 5000 --sparse-tangent --out /tmp/plate32.json
PYTHONPATH=src python scripts/compare_patch_surface_yield.py "$p/elastic_surface_yield.json" /tmp/plate32.json
```

[加载与卸载原始路径](assets/gap_pp3_von_karman/plate-gauss-refined-32x16.json) · [独立屈服根与压力区间](assets/gap_pp3_von_karman/bracketed_surface_yield_sparse_32x16.json)

## 正应变与剪应变交叉加载的平面应力材料点

采用与整板相同的弹性模量 206 GPa、泊松比 0.3、屈服强度 374.2 MPa 和线性各向同性硬化模量 1 GPa。以工程应变向量 (εxx, εyy, γxy) 控制六个状态：弹性加载、正应变屈服、增加剪应变、反转正应变、反转剪应变、回到零总应变。最后一步仍保留残余应力。

独立参考直接以平面内三个应力分量和一个等效塑性应变增量为未知量，联立平面弹性关系、关联流动法则和屈服条件。等效应力满足 q² = σxx² − σxxσyy + σyy² + 3τxy²；工程剪切塑性增量为 Δα·3τxy/q。壳材料点使用三维返回映射并局部求解 σzz = 0。每一步都提交前一状态，然后比较两种积分的应力、面内塑性应变、等效塑性应变和切线。

六步中应力分量的最大绝对差为 0.00230 Pa，工程塑性应变分量差小于 4.32e−15，等效塑性应变差小于 5.83e−15。固定上一步状态，以 1e−7 和 1e−8 的应变扰动对独立参考求中心差分，算法切线的最大相对 Frobenius 范数差为 1.03e−9。零总应变时 σxx 约为 370.37 MPa，累计等效塑性应变为 0.01114。本项验证材料点的非比例加载路径；整板回弹的物理精度仍需独立参考。

```sh
PYTHONPATH=.:src python scripts/verify_shell_cross_loading.py
PYTHONPATH=.:src python -m pytest -q tests/test_shell_cross_loading.py
```

[材料参数、各分量应力、状态误差与两档切线扰动](assets/gap_pp3_von_karman/nonproportional_plane_stress.json)

### 纯扭曲屈服及自由卸载

对边长 1 m、厚 0.02 m 的单个分层壳施加均匀工程扭曲率
κ = ∂θy/∂y − ∂θx/∂x，厚度坐标 z 处的工程剪应变为 κz。
弹性模量 206 GPa、泊松比 0.3、初始屈服应力 374.2 MPa、各向同性
硬化模量 1 GPa。把扭曲率加载到首次表面屈服值的 2.3 倍，再从已提交
的塑性历史释放至扭矩为零。报告的扭矩 Mxy 是单位宽度力矩，单位为 N。

纯剪切下等效应力为 √3 |τ|，屈服后剪切切线为 (1/G+3/H)⁻¹。
独立参考把截面分成弹性芯和两侧塑性区，分别积分 zτ(z)。
解析峰值为 20297.08448 N。卸载沿弹性斜率 Gt³/12，剩余工程扭曲率为
0.24289303 m⁻¹。计算使用每层两个高斯点，卸载过程中所有积分点的
等效塑性应变增量均为零。

| 厚度层数 | 峰值单位宽度扭矩 (N) | 峰值相对误差 | 自由扭曲率 (m⁻¹) | 自由扭曲率相对误差 |
|---:|---:|---:|---:|---:|
| 4 | 20397.7404 | +0.49591% | 0.24098741 | −0.78455% |
| 8 | 20329.2237 | +0.15834% | 0.24228457 | −0.25051% |
| 16 | 20284.0806 | −0.06407% | 0.24313922 | +0.10136% |
| 32 | 20297.2440 | +0.00079% | 0.24289001 | −0.00124% |

复现使用 `PYTHONPATH=src python scripts/verify_shell_twist_release.py`，
回归使用 `PYTHONPATH=.:src:scripts python -m pytest -q tests/test_shell_twist_release.py`。
此处验证截面扭矩与释放，整板边界约束和空间网格收敛仍由整板算例衡量。
[原始数值和解析参考](assets/gap_pp3_von_karman/pure_twist_release.json)

### 弹塑性壳卸载时的厚向应变预测

对已有塑性历史的材料点，令厚向应力为零可得弹性试算的起始值
εzz = εpzz − ν/(1−ν) [(εxx−εpxx)+(εyy−εpyy)]。给定的面内残余应力
已经带有相容的厚向弹性应变。随后按原有 J2 返回映射检验屈服，
需要时再用一致切线做厚向凝聚。

本例先施加双轴拉伸和剪切，随后分三步弹性卸载，再反向加载至屈服。
在同一条路径上，原起始值的五步返回映射调用次数为 4、2、2、2、3；
使用已提交塑性应变后为 4、1、1、1、4。五步合计从 13 次降至 11 次。
反向塑性步多一次试算。上述计数针对材料点，整板耗时要另行测量。

对照独立的面内四未知量积分，五步应力分量最大绝对误差为
0.0003179 Pa。三步弹性卸载过程中等效塑性应变保持不变。
用 `PYTHONPATH=src:scripts python scripts/verify_shell_unload_predictor.py` 复算。
带非零面内残余应力的回归可用
`PYTHONPATH=.:src:scripts python -m pytest -q tests/test_layered_shell4_plasticity.py -k elastic_unload_after_yield`。
[逐步应变、应力、参考及迭代计数](assets/gap_pp3_von_karman/shell_unload_predictor.json)

## 48×24 整板首次屈服与三步卸载

保持 32×16 工况的 DH36 板厚、材料、面内约束、中心压力区域和加载阶梯，
将空间网格加密到 48×24。12 个接受的加载点将首次表面屈服括在
848337.144–851677.054 Pa。路径插值为 849693.878 Pa，独立求解同一网格的
弹性平衡得到 849693.164 Pa，根的压力区间宽度为 2 Pa。两种方法的估计值
相差 0.714 Pa。这项数值比较适用于首次表面屈服。

| 网格 | 首次表面屈服压力 (Pa) | 峰值中心挠度 (mm) | 自由卸载至零压力后的中心挠度 (mm) |
|---|---:|---:|---:|
| 32×16 | 853885.183 | 20.383295 | 2.595806 |
| 48×24 | 849693.878 | 20.384238 | 2.620694 |

两张网格的峰值压力均为 1.923788 MPa。细网格经三步卸载，残余挠度增加
0.024888 mm。极限载荷判据未触发，残余挠度的物理误差仍需独立试验或解法评估。

48×24 长算例从提交 `0219e47c3fea98768cec6c2f208dc6814b1630bb` 启动。
在该版本运行下列第一条求解命令，再在含归档文件的版本执行第二条命令，可复核压力区间与误差。

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/gap_pp3_3grid_study.py --grids 48x24 --gauss-thickness --yield-bracket-pa 5000 --sparse-tangent --out /tmp/plate48.json
python scripts/compare_patch_surface_yield.py docs/assets/gap_pp3_von_karman/elastic_surface_yield.json /tmp/plate48.json
```

[48×24 接受步与材料状态摘要](assets/gap_pp3_von_karman/plate-gauss-refined-48x24.json) ·
[独立根与误差对照](assets/gap_pp3_von_karman/bracketed_surface_yield_sparse_48x24.json)


### 未屈服分层截面的弹性积分

对无初始残余应力、所有材料点的塑性应变与硬化量均为零的截面，膜应变和曲率给出沿厚度线性变化的平面应力。von Mises 等效应力是凸函数。两外表面都在屈服面内时，可直接积分该截面的膜力与弯矩，并保留每层中点和两个高斯点的应力输出。已出现塑性历史、存在残余应力或接近屈服面的截面仍逐纤维积分。

在 20 mm 厚的方形单元上取轴向应变 0.0002、曲率 0.031 m⁻¹，使泊松横向应力为零。解析膜力为 Etε = 824000 N/m，解析单位宽度弯矩为 Et³κ/12 = 4257.333333 N。分别用一层、三层及九层复核。九层单元的内力和切线与逐纤维积分的相对差为 3.118e-16 和 1.049e-15。一次单元响应的单线程 CPU 中位耗时由 16.105 降到 2.094 ms，计时覆盖单元力、切线和状态输出。

在 8×4 与 16×8 整板上按已有的 12 个加载点和 3 个卸载点复算，与已归档的逐纤维结果逐步比对。两张网格中最大的中心挠度差为 1.211e-13 m，首次屈服压力的最大差为 1.106e-08 Pa。永久挠度使用卸载后的位移，独立解析解仅覆盖弹性截面。

```sh
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_virgin_gauss_section.py
python -m pytest -q tests/test_layered_shell4_plasticity.py tests/test_layered_shell4_membrane_work.py tests/test_layered_shell_reverse_bending.py
for n in 8x4 16x8; do
  python scripts/gap_pp3_3grid_study.py --grids "$n" --gauss-thickness --yield-bracket-pa 5000 --sparse-tangent --out "section-$n.json"
done
```

[解析截面与逐步对照](assets/gap_pp3_von_karman/virgin_gauss_section.json) · [8×4 整板历史](assets/gap_pp3_von_karman/plate-gauss-elastic-section-8x4.json) · [16×8 整板历史](assets/gap_pp3_von_karman/plate-gauss-elastic-section-16x8.json)

## Unloading increment refinement

The 2 m × 1 m × 0.020 m DH36 plate at −20 °C carries a central 0.5 m square patch. Each run uses nine layers with two Gauss points per layer and the same loading history to 1,923,788.169 Pa. Compare unloading from that state in 3, 6 and 12 equal pressure decrements to zero. The last column compares the centre deflection at the three common pressures (two thirds of peak, one third of peak and zero) against the archived three-step path on the same mesh.

| Mesh | Decrements | Permanent deflection (mm) | Largest difference at shared pressures (m) |
|---|---:|---:|---:|
| 8x4 | 3 | 1.7089020033 | 0.000e+00 |
| 8x4 | 6 | 1.7089020033 | 2.184e-12 |
| 8x4 | 12 | 1.7089020033 | 2.184e-12 |
| 16x8 | 3 | 2.4689246842 | 0.000e+00 |
| 16x8 | 6 | 2.4689246842 | 1.879e-12 |
| 16x8 | 12 | 2.4689246842 | 1.879e-12 |

This measures pressure-increment sensitivity for these two meshes and this peak load. The three-step path is a numerical baseline. Independent elastic first-yield comparisons elsewhere in this report do not supply an experimental permanent deflection.

Reproduce from the repository root with NumPy and SciPy installed:

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for count in 3 6 12; do
  python scripts/gap_pp3_3grid_study.py --grids 8x4,16x8 --gauss-thickness \
    --yield-bracket-pa 5000 --sparse-tangent --unload-steps "$count" --out "/tmp/plate-unload-$count.json"
done
python -m pytest -q tests/test_gap_pp3_3grid_mesh_family.py
```

The [six-step](assets/gap_pp3_von_karman/plate-unload-6.json) and [twelve-step](assets/gap_pp3_von_karman/plate-unload-12.json) archives include all accepted load and unload samples and solver controls.

### 64×32 整板首次表面屈服与零载残余挠度

2 m × 1 m 的 DH36 钢板厚 20 mm，温度为 −20 °C，中央 0.5 m × 0.5 m 区域承受压力。沿用面内约束、von Kármán 膜应变和逐层双高斯点，保持与 32×16、48×24 网格相同的加载及卸载控制。64×32 的 12 个加载点覆盖首次表面屈服，随后完成 3 个规定卸载目标。最后一段经自适应二分，多接受了一个 320631.362 Pa 中间点，卸载路径实际记录 4 个点，末点为零压。

| 同网格压力路径首次屈服 | 独立弹性求根 | 差值 | 包含独立根的加载区间 |
|---:|---:|---:|---:|
| 848134.275 Pa | 848134.134 Pa | +0.141 Pa | 844997.234 至 848337.144 Pa |

在同一组空间观测点上，与 12、14、16、18 阶独立 Mindlin 模态解比较，首次屈服压力相对偏差分别为 +0.166%、+0.148%、+0.090%、+0.142%。前表的亚帕差衡量同网格路径定位精度。模态对照进一步检验空间近似。

最高接受压力为 1.923788 MPa，此时中心挠度为 20.384575 mm。卸载至零压力后，中心残余挠度为 2.629958 mm，较 48×24 的 2.620694 mm 增加 0.009264 mm。残余挠度的网格差用于检查离散敏感性，独立弹性参考的适用范围止于首次屈服。此次加载没有测得极限载荷。

[完整加载与卸载路径](assets/gap_pp3_von_karman/plate-gauss-refined-64x32.json) · [同网格独立根与压力区间](assets/gap_pp3_von_karman/bracketed_surface_yield_sparse_64x32.json) · [四组独立 Mindlin 模态结果](assets/gap_pp3_von_karman/mindlin_modal_refinement_64x32.json)

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/gap_pp3_3grid_study.py --grids 64x32 --gauss-thickness --yield-bracket-pa 5000 --sparse-tangent --out /tmp/plate64.json
python scripts/check_patch_plate_64_path.py /tmp/plate64.json
python scripts/compare_patch_surface_yield.py docs/assets/gap_pp3_von_karman/elastic_surface_yield.json /tmp/plate64.json
```

### 24×12 整板按压力对齐的卸载增量检验

保持上一节的板尺寸、材料、面内约束和最高压力，使用相同的稀疏切线。每条路径均从零载开始重新加载。逐个对照载入压力、中心挠度、表面 von Mises 应力和最大硬化变量后，再比较三档卸载步数。用压力值查找共有点，自适应二分可在规定目标之间插入额外接受点。

| 规定卸载目标数 | 实际接受点数 | 零载中心挠度 (mm) | 共有压力点最大挠度差 (m) |
|---:|---:|---:|---:|
| 3 | 3 | 2.5652612941 | 0.000e+00 |
| 6 | 6 | 2.5652612941 | 1.814e-12 |
| 12 | 12 | 2.5652612941 | 1.814e-12 |

独立同网格弹性根位于已接受的首次屈服区间内，与压力路径的屈服定位相差 +0.467 Pa。另用已归档的稠密切线三目标计算复核零载残余挠度，两者相差 2.436e-15 m。上述卸载结果衡量数值敏感性，试验残余挠度仍缺独立物理参考。

[压力对齐结果及两项独立对照](assets/gap_pp3_von_karman/unload-24x12-comparison.json) · [3 个目标](assets/gap_pp3_von_karman/unload-24x12-3.json) · [6 个目标](assets/gap_pp3_von_karman/unload-24x12-6.json) · [12 个目标](assets/gap_pp3_von_karman/unload-24x12-12.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for count in 3 6 12; do
  python scripts/gap_pp3_3grid_study.py --grids 24x12 --gauss-thickness --yield-bracket-pa 5000 --sparse-tangent --unload-steps "$count" --out "/tmp/unload-24x12-$count.json" || exit 1
done
python scripts/check_patch_plate_unload_refinement.py /tmp/unload-24x12-{3,6,12}.json
```


## Extending the restrained DH36 plate pressure path to 3 MPa

Keep the 2 × 1 × 0.020 m plate, central 0.5 m square patch, restrained in-plane motion, −20°C DH36 material, 1 GPa isotropic hardening and nine layers with two Gauss points each. Apply the original pressure ladder through 1.923788169 MPa, then append four targets to reach 3 MPa. Independently repeat with eight extension targets, inserting the midpoint of each new interval. Unload toward zero in three target decrements with the existing adaptive subdivision. Validate every original loading point against the archived path and compare the first-yield pressure to the independent elastic surface-stress root. The final stiffness ratio is the slope Δp/Δw between the last two accepted loading states divided by the initial secant from rest.

| Mesh | Extension targets | First yield minus elastic root (Pa) | Peak deflection (mm) | Permanent deflection (mm) | Final / initial stiffness | Code-reported limit (Pa) |
|---|---:|---:|---:|---:|---:|---|
| 8x4 | 4 | +0.210 | 26.604447 | 8.398671 | 3.10274 | unresolved |
| 8x4 | 8 | +0.210 | 26.601607 | 8.392122 | 3.14242 | unresolved |
| 16x8 | 4 | +0.596 | 27.305218 | 9.739469 | 3.18038 | unresolved |
| 16x8 | 8 | +0.596 | 27.301586 | 9.731900 | 3.20709 | unresolved |

The independent elastic solution checks first yield. Agreement between the two extended pressure paths measures increment sensitivity of the computed deflection. The endpoint is a prescribed test pressure. Ultimate strength requires separate evidence of a limiting branch.

[Four added targets](assets/gap_pp3_von_karman/plate-3mpa-coarse.json) · [Eight added targets](assets/gap_pp3_von_karman/plate-3mpa-fine.json) · [Independent first-yield roots](assets/gap_pp3_von_karman/elastic_surface_yield.json) · [Comparison of all four paths](assets/gap_pp3_von_karman/plate-3mpa-comparison.json)

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/assets/gap_pp3_von_karman
for mode in coarse fine; do
  targets=(2250000 2500000 2750000 3000000)
  if [ "$mode" = fine ]; then targets=(2086894.0845 2250000 2375000 2500000 2625000 2750000 2875000 3000000); fi
  python scripts/gap_pp3_3grid_study.py --grids 8x4,16x8 --gauss-thickness --sparse-tangent --yield-bracket-pa 5000 --additional-load-pa "${targets[@]}" --out "/tmp/plate-3mpa-$mode.json"
done
python scripts/compare_patch_plate_continuation.py /tmp/plate-3mpa-coarse.json /tmp/plate-3mpa-fine.json "$d" | diff "$d/plate-3mpa-comparison.json" -
```
