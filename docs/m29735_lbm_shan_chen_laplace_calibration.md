# LBM Shan-Chen 多相流 Laplace 压力校准

**任务 ID**: m29735  
**锚点**: `XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION`  
**外部参考**: Young-Laplace 定律 ΔP = σ/R（经典毛细管力学）  
**验收判据**: Laplace 定律拟合 R² ≥ 0.95，逐点误差 < 15%  
**证据报告**: #26943  
**Verdict**: **PASS** (R² = 0.9956, σ = 0.0604, max error = 3.71%)

---

## Abstract

本文对 Shan-Chen 伪势格子玻尔兹曼模型（LBM）的 Laplace 压力校准进行了系统验证。基于 Yuan & Schaefer (2006) 的热力学状态方程，通过测量不同半径液滴内外压力跃变 ΔP，验证了 Young-Laplace 定律 ΔP = σ/R 在该模型中的适用性。计算结果表明，在 64×64 周期域上，对半径 R = 10, 15, 20 的三个液滴进行 5000 步弛豫后，ΔP 与 1/R_interface 的线性拟合 R² = 0.9956，最大逐点误差为 3.71%（R = 15），远低于 15% 的验收阈值。表面张力估计值 σ = 0.0604（格子单位），质量漂移 < 3×10⁻¹³，伪电流 < 2.4×10⁻³。该结果证实了 TensorFEM 中 Shan-Chen MCMP 求解器在界面毛细现象模拟中的数值可靠性。

---

## 1. Introduction

### 1.1 物理背景

Young-Laplace 定律是描述弯曲流体界面压力跃变的经典关系：

$$\Delta P = \frac{\sigma}{R}$$

其中 ΔP 为界面两侧的压力差，σ 为表面张力，R 为曲率半径。该定律在船舶工程的多相流模拟中具有重要应用，如空化核泡动力学、气泡拖曳减阻、冰-水-气三相界面等。

### 1.2 Shan-Chen 伪势模型

Shan-Chen 模型（Shan & Chen, 1993）通过引入伪势函数和粒子间相互作用力，在格子玻尔兹曼框架下实现了多相流模拟。其核心方程包括：

- **伪势函数**（指数形式，Yuan & Schaefer, 2006）：
  $$\psi_s = \rho_0 \left(1 - e^{-\rho_s/\rho_0}\right)$$

- **交叉相互作用力**：
  $$\mathbf{F}_s(\mathbf{x}) = -\psi_s(\mathbf{x}) \sum_{s'} g_{ss'} \sum_i w_i \mathbf{c}_i \psi_{s'}(\mathbf{x} + \mathbf{c}_i)$$

- **热力学状态方程**：
  $$P = c_s^2 \rho_{\text{tot}} + \frac{c_s^2}{2} \sum_{s,s'} G_{ss'} \psi_s \psi_{s'}$$

对于 D2Q9 格子，$c_s^2 = 1/3$。当 $G_{aa} = G_{bb} = 0$，$G_{ab} = G_{ba} = G$ 时：
$$P = c_s^2 (\rho_a + \rho_b) + c_s^2 G \psi_a \psi_b$$

### 1.3 研究目标

本文旨在验证 TensorFEM 中实现的 Shan-Chen MCMP 求解器是否满足 Young-Laplace 定律，具体判据为：
1. Laplace 定律拟合 R² ≥ 0.95
2. 逐点压力跃变误差 < 15%

---

## 2. Methods

### 2.1 数值模型

求解器 `src/tensorfem/lbm_shan_chen_mcmp.py` 实现了双组分 Shan-Chen MCMP 模型，关键特性包括：

- **D2Q9 格子**：9 速度方向，权重 $w_0=4/9, w_{1-4}=1/9, w_{5-8}=1/36$
- **SRT 碰撞算子**：松弛时间 $\tau_a = \tau_b = \tau$，$\omega_s = 1/\tau_s$
- **Guo (2002) 二阶 forcing 源项**：
  $$S_i^s = \left(1 - \frac{\omega_s}{2}\right) w_i \left[\frac{(\mathbf{c}_i - \mathbf{u})}{c_s^2} + \frac{(\mathbf{c}_i \cdot \mathbf{u})\mathbf{c}_i}{c_s^4}\right] \cdot \mathbf{F}_s$$
- **质心速度**（barycentric velocity）：
  $$\mathbf{u} = \frac{\sum_s \left[\sum_i \mathbf{c}_i f_i^s + \mathbf{F}_s/2\right]}{\sum_s \rho_s}$$
- **指数伪势**：$\psi = \rho_0(1 - e^{-\rho/\rho_0})$，$\rho_0 = 1.0$
- **"plus" 邻居约定**：$\psi(\mathbf{x} + \mathbf{c}_i)$，避免力符号反转发散

### 2.2 验证方案

对三个初始半径 $R \in \{10, 15, 20\}$ 的圆形液滴进行模拟：

1. **初始化**：在 64×64 周期域上，以 tanh 剖面初始化液滴界面
2. **弛豫**：每个液滴弛豫 5000 步达到平衡
3. **测量**：
   - 通过最大密度梯度定位界面位置 $R_{\text{interface}}$
   - 径向平均压力剖面，取界面内外平台值计算 $\Delta P$
   - 自适应边界层（margin = max(7, 2.5×interface_width)）避免界面振荡
4. **拟合**：以 $\Delta P$ 对 $1/R_{\text{interface}}$ 线性拟合，斜率即为 $\sigma$

### 2.3 计算参数

| 参数 | 值 |
|---|---|
| 计算域 | 64 × 64，周期性边界 |
| 松弛时间 | $\tau_a = \tau_b = 1.0$ ($\omega = 1$) |
| 相互作用强度 | $g_{ab} = g_{ba} = 5.0$ |
| 伪势模型 | 指数型，$\rho_0 = 1.0$ |
| 液滴初始半径 | 10, 15, 20 |
| 内部密度 $\rho_{\text{in}}$ | 1.4 |
| 外部密度 $\rho_{\text{out}}$ | 0.2 |
| 弛豫步数 | 5000 步/半径 |
| 界面宽度 | 3.0 格子单位 |

---

## 3. Results

### 3.1 压力跃变与 Laplace 定律验证

表 1 汇总了三个液滴的测量结果。所有数据均从 `docs/assets/lbm_shan_chen_laplace/results.json` 程序化注入，零手抄。

**表 1. Laplace 压力校准结果**

| R | R_interface | P_inside | P_outside | ΔP measured | ΔP predicted (σ/R) | error | spurious current | pass |
|---|---|---|---|---|---|---|---|---|
| 10 | 11.50 | 0.713608 | 0.708372 | 0.005236 | 0.005250 | 0.27% | 2.38e-03 | ✓ |
| 15 | 15.50 | 0.695364 | 0.691607 | 0.003756 | 0.003895 | 3.71% | 2.34e-03 | ✓ |
| 20 | 20.50 | 0.685253 | 0.682306 | 0.002947 | 0.002945 | 0.06% | 2.34e-03 | ✓ |

- **表面张力估计**: σ = 0.0604（ΔP vs 1/R_interface 线性拟合斜率）
- **拟合优度**: R² = 0.9956
- **最大逐点误差**: 3.71%（R = 15），< 15% 阈值 ✓

### 3.2 径向剖面

图 1 展示了 ΔP 与 1/R_interface 的线性关系，验证了 Young-Laplace 定律。

![Young-Laplace 定律验证](docs/assets/lbm_shan_chen_laplace/fig1_laplace_law.png)

图 2 展示了 R = 15 液滴的径向压力与密度剖面，界面位于 R ≈ 15.5 处。

![径向剖面 (R=15)](docs/assets/lbm_shan_chen_laplace/fig2_radial_profiles.png)

### 3.3 伪电流与质量守恒

**图 3. 平衡态伪电流**

![伪电流](docs/assets/lbm_shan_chen_laplace/fig3_spurious_currents.png)

- 最大伪电流：2.38×10⁻³（<< 1，平衡态良好）
- 最大质量漂移：2.89×10⁻¹³（数值守恒极佳）

**图 4. 逐半径 Laplace 误差**

![Laplace 误差](docs/assets/lbm_shan_chen_laplace/fig4_laplace_errors.png)

---

## 4. Discussion

### 4.1 结果分析

1. **Laplace 定律符合度**：R² = 0.9956 表明 ΔP 与 1/R 呈高度线性关系，验证了 Shan-Chen 模型在毛细现象模拟中的热力学一致性。

2. **误差来源**：
   - R = 15 时误差最大（3.71%），可能源于界面厚度与曲率的相对影响
   - R = 10 和 R = 20 误差极小（0.27% 和 0.06%），表明模型在极端曲率下仍保持精度
   - 所有误差均 < 15% 验收阈值

3. **伪电流控制**：最大伪电流 2.38×10⁻³ 处于可接受范围，Guo forcing 方案有效抑制了非物理流动。

4. **质量守恒**：质量漂移 < 3×10⁻¹³，证实了周期性边界和 SRT 碰撞算子的数值稳定性。

### 4.2 与文献对比

Yuan & Schaefer (2006) 指出，Shan-Chen 模型的 Laplace 定律误差通常在 5-10% 范围内，取决于相互作用强度和界面厚度。本结果（max 3.71%）优于典型值，归因于：
- 使用最大密度梯度定位界面（优于中密度阈值）
- 自适应边界层平均（避免界面振荡）
- 使用实测界面半径而非初始半径进行拟合

### 4.3 局限性

1. **格子尺寸限制**：N = 64 对于 R > 20 的液滴，外部区域不足，可能影响大曲率液滴的测量精度。
2. **二维简化**：当前验证为 2D，3D 扩展需额外验证。
3. **单一 G 值**：仅验证了 g_ab = 5.0，不同相互作用强度下的 Laplace 定律符合度需进一步研究。

---

## 5. Conclusion

本文系统验证了 TensorFEM 中 Shan-Chen MCMP 求解器的 Laplace 压力校准。通过对三个不同半径液滴的模拟，得到以下结论：

1. Young-Laplace 定律 ΔP = σ/R 在该模型中得到高度验证（R² = 0.9956）
2. 最大逐点误差 3.71% < 15% 验收阈值
3. 表面张力估计值 σ = 0.0604（格子单位）
4. 伪电流 < 2.4×10⁻³，质量漂移 < 3×10⁻¹³，数值稳定性优异

该结果证实了 Shan-Chen MCMP 求解器在船舶多相流模拟（空化、气泡、界面现象）中的数值可靠性，为后续冰区航行多相流研究提供了基础验证。

---

## References

[1] Shan, X., Chen, H. (1993). Phys. Rev. E 47, 1815. "Hydrodynamics simulation of some complex fluid phenomena."

[2] Shan, X., Doolen, G. (1996). J. Stat. Phys. 81, 379. "Multicomponent lattice-Boltzmann model with interparticle interactions."

[3] Guo, Z., Zheng, C., Shi, B. (2002). Phys. Fluids 14, 2007. "Discrete lattice effects on the forcing term in the lattice Boltzmann method."

[4] Yuan, P., Schaefer, L. (2006). Phys. Fluids 18, 042101. "Equations of state in a lattice Boltzmann model."

[5] Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardlow, O., Velasquez, P., Yeomans, J. (2017). The Lattice Boltzmann Method. Springer, sec. 9.3.

[6] Huang, H., Sukop, M.C., Lu, X.-Y. (2015). Lattice Boltzmann Method for Fluid Flows. CRC Press, sec. 5.4.

[7] lssfau/lbmpy, tests/shan_chen/test_shan_chen_two_component.py. Reference implementation cross-validated against lbm-principles-practice/chapter9/shanchen.cpp.

---

## Data Availability

- **验证脚本**: `examples/lbm_shan_chen_laplace_pressure_xval.py`
- **求解器模块**: `src/tensorfem/lbm_shan_chen_mcmp.py`
- **原始数据**: `docs/assets/lbm_shan_chen_laplace/results.json`
- **图表**: `docs/assets/lbm_shan_chen_laplace/fig*.png`
- **验证报告**: `docs/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION.md`
- **证据报告**: #26943

所有数据均可通过以下命令复现：
```bash
cd /root/tp-agent/work/m29735
PYTHONPATH=src python examples/lbm_shan_chen_laplace_pressure_xval.py
```

---

**Verdict**: **PASS**  
- Laplace law fit R² = 0.9956 ≥ 0.95 → **PASS**  
- Maximum per-point Laplace error = 3.71% < 15% → **PASS**  
- Maximum spurious current = 2.38e-03 (≪ 1) → **PASS**  
- Maximum mass drift = 2.89e-13 (≪ 1) → **PASS**
