# m28983 — SENB TPB LEFM 峰值载荷交叉验证（round 2，求解器/案例缺陷修复）

**Verdict: honest-FAIL**（峰值载荷误差 43.0%，容差 10%）。本轮修复 2 个真实缺陷，误差由 68.4% 收敛到 43.0%。

## 1. 问题与参考值出处

案例 `FEM-SENB-TPB1976-XVAL`：SENB 三点弯曲（a0/W=0.2, S=4W），LEFM 峰值载荷
`P_LEFM = K_Ic·B·W^1.5/(S·f(a/W))`，`K_Ic = sqrt(E·G_F)`（平面应力），
`f(a/W)` 取 Srawley-Gross / ASTM E399-22 闭式。参考值：

| 量 | ref | 出处 |
|---|---|---|
| K_Ic | 1732050.8 Pa^0.5 | `senb_lefm_peak_load`（Hillerborg 1976 LEFM） |
| P_LEFM | 70929.5 N | `P=K_Ic·B·W^1.5/(S·f(a/W))` |
| f(a/W=0.2) | 1.17488 | `senb_handbook_shape_factor`（ASTM E399-22） |

上轮（m28949）结果：峰值 22389.13 N，误差 68.43% → FAIL。

## 2. 根因（两个真实缺陷，均有证据）

### 缺陷 A：半模型跨距几何错误（求解器核心）

`build_influence_model` 把半模型铺在 `x∈[0.5W, S]`，支座（固定 y-DOF 的远端角点）
落在 `x=S`。由对称性，全试样支座间距 = `2S−W`（S=4W 时为 7W），而非规定的 `S=4W`。
LEFM 峰值载荷 ∝ 1/跨距，模拟峰值被压低 `S/(2S−W)=4/7≈0.571` 倍。

**修复**：半模型跨距改为 `S/2`（对称面→支座），镜像后全跨距恰为 `S`。

### 缺陷 B：基准脚本导入陈旧代码（案例实现）

`run.py` 的 `sys.path.insert(0, .../benchmarks/src)` 指向**不存在**的目录
（只上溯两级），于是 `import tensorfem` 回退到 pip 可编辑安装 —— 它指向
**上一轮 m28949 工作树**的旧代码。即：基准脚本（含上轮）从未真正执行过本仓
`src/tensorfem/fictitious_crack.py`。

**修复**：`sys.path` 上溯三级到仓根 `src/`，确保测试对象是本仓求解器。

## 3. 修复前后对照

| 量 | 修前 (m28949 代码) | 修后 (本仓 src) | ref | 修后误差 |
|---|---|---|---|---|
| P_peak (N) | 22389.13 | **40445.65** | 70929.5 | **42.98%** |
| n_dof | 39592 | 22638 | - | - |
| 全跨距 | 7W | 4W (=S) | 4W | ✅ |

K_Ic、f(a/W) 两项解析参考修前修后均精确（误差 ~1e-6 / ~1e-9）。

## 4. 回归单元测试

`tests/test_senb_half_span_geometry.py`（3 条断言）：
- 半跨距 = S/2（非 S−0.5W）
- 镜像全跨距 = S
- 支座在对称面 S/2 处

**双向验证**：临时回退几何修复 → 3 failed；恢复修复 → 3 passed。

## 5. 剩余偏差分析（未解，下轮建议）

修后 got/ref = 40445.65/70929.5 = **0.570 ≈ 1/2**，提示可能仍存在因子 2 量级问题，
或属模型-参考口径差：

- 本案例 l_ch=W、a0/W=0.2，**不在 LEFM 渐近区**；内聚力（cohesive-crack）模型峰值
  载荷与纯 LEFM 峰值载荷在物理上并不恒等。
- 候选根因（下轮逐一排除）：
  1. 半模型载荷归一（0.5 N 半载荷 vs 全载荷口径）；
  2. 内聚力牵引在对称面的因子 2（`C[:,j]=-2·u`、`a_load=2·u` 的物理含义复核）；
  3. 模型-参考口径差（l_ch=W 非 LEFM 区）。
- **下轮建议**：用 `elastic_stress_intensity_from_compliance` 在**纯线弹性**（无软化）
  下直接对 K_I 做收敛性/量级核对，把「求解器 K_I 是否等于手册 K_I」与「内聚力峰值
  是否等于 LEFM 峰值」两件事解耦。若线弹性 K_I 已对，则剩余偏差属物理限制，
  应如实记为模型口径而非求解器 bug。

## 6. 工件

- `benchmarks/FEM-SENB-TPB1976-XVAL/verdict.json`（mission_id=m28983, round=2）
- `benchmarks/FEM-SENB-TPB1976-XVAL/figures/`（load_cmod / load_deflection / process_zone / energy_balance / fix_progression）
- `tests/test_senb_half_span_geometry.py`（回归单测）
- 报告：tensor/reports id=26374

## 7. 生态摩擦（如实记录）

- **pip 可编辑安装指向他单工作树**：`tensorfem` 的 editable install 指向
  `/root/tp-agent/work/m28949`（上一轮工作树）。任何依赖 `import tensorfem` 的脚本，
  若未显式把**本仓** src 插到 `sys.path[0]`，都会静默跑他单代码。这是跨单污染隐患，
  建议平台层统一「基准脚本必须导入本仓 src」的守卫。
