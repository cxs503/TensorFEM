#!/usr/bin/env python3
"""Post the FEM-TORSION-SQUARE independent R1 audit report (m30092)."""
import base64
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

ART = "/root/tp-agent/work/m30092/artifacts/FEM-TORSION-SQUARE"

def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

markdown = """## ① 案例介绍（物理背景 / 几何 / 参数表）

**FEM-TORSION-SQUARE**（mission m30092, 独立复核 R1，复核对象 m30073）：Saint-Venant 扭转——
方截面棱柱受纯端部扭矩。扭转是位移型有限元最经典的失分点：精确位移场**翘曲**（`u_z = theta w(x,y)`），
剪应力峰值落在**侧表面**（等参单元最弱处），纯弯曲补片测试无法覆盖。本单独立复核 TensorFEM
`solid3d.hex8_stiffness` / `hex20_stiffness` / `sparse_core` 生产路径对 Timoshenko & Goodier
（3rd ed., 1970）Sec. 117 闭式解的复现。

| 参数 | 值 | 说明 |
|---|---|---|
| 截面边长 `a = b` | 1.0 m | 正方形 |
| 杆长 `L` | 4.0 m | `nz = 4*segments` |
| 弹性模量 `E` | 1.0e9 Pa | `G = E/(2(1+nu))` |
| 泊松比 `nu` | 0.3 | |
| 扭矩 `T` | 1.0 N.m | 端面周向线性牵引 `t = c(-y,x)` |
| 单元 | HEX8 (2x2x2) / HEX20 (3x3x3) | 全积分 |
| 网格阶梯 | HEX8 2/4/6/8 段每边；HEX20 1/2/3/4 | `nz = 4*segments` |
| 门限 | rel_tol = 0.03 | 规格注入 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

独立复核流程（不信任上轮报告，逐项重建）：
1. **接力**：`git merge --no-edit agent/m30073`（fast-forward 语义，共享对象库），上轮工作树
   `/root/tp-agent/work/m30073` 只读。
2. **重跑**：按 `verdict.json` 的 `repro_cmd` 原样执行（配置零改动）——
   `OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src python3 benchmarks/FEM-TORSION-SQUARE/run.py --out artifacts/FEM-TORSION-SQUARE`。
   run.py 内部：① 参考值验证（闭式级数 vs 规格 ref、Prandtl 函数梯形积分、PDE 残差、薄条渐近）；
   ② HEX8/HEX20 网格阶梯 FE 求解（`solve_torsion_bar`，扭转率=内窗 0.25L..0.75L 逐截面转角最小二乘斜率）；
   ③ 侧表面峰值剪应力回收（`torsion_boundary_peak`，HEX8 表面直接 / HEX20 Barlow 外推）；
   ④ 判定（`make_verdict`，最细网格六量全部 ≤3% 且参考值机器精度）。
3. **独立复算**：闭式级数 `J = a b^3/3 - (64 b^4/pi^5) sum tanh(n pi a/(2b))/n^5`（500 项）独立实现，
   与参考值对账；边界中点真峰值独立求值；`theta = T/(GJ)` 独立求值。
4. **查造假**：`git diff 47303552..7b873805`（m30073 提交 vs 父提交）——仅新增 7 个文件，
   未改任何 `src/`、未改参考值、未放宽容差、未改测试凑过；`got` 非硬编码（由 FE 求解器实时产出）。
5. **回归**：`pytest tests/test_fem_torsion_square_benchmark.py -q`（6 项全过）。

## ③ 计算结果（数字表，程序化注入零手抄）

重跑结果与 m30073 **逐位一致**（12 个 got/rel_error 差值全为 0.00e+00）：

| 量 | 参考值 | HEX8 最细 (8x8x32) | 误差 | HEX20 最细 (4x4x16) | 误差 |
|---|---|---|---|---|---|
| 扭转率 `theta` [rad/m] | 1.849520e-8 | 1.824812e-8 | 1.336% | 1.847343e-8 | 0.118% |
| 扭转常数 `J` [m^4] | 0.140577 | 0.142480 | 1.354% | 0.140743 | 0.118% |
| 峰值剪应力 `tau_max` [Pa] | 4.786155 | 4.695864 | 1.887% | 4.882727 | 2.018% |

参考值独立复算：`J_square` 级数=0.140577014955180（rel 7.1e-12，机器精度）；`J_2to1` 级数=
0.457363354239168（rel 2.2e-12）；`tau_max` 真峰值（边界中点）=4.803873 Pa（参考值为半格
内移下界，低 0.37%）；`theta_exact = T/(GJ) = 1.849520e-8`。粗网格诚实负控保留：HEX8 2x2x8
15.7%、4x4x16 4.96%；HEX20 1x1x4 14.2%。

## ④ 结果图（场量云图 + 与解析解/基线的比较曲线）

三图由 `run.py` 从 results.json 重建（零手抄）：
- `fig_convergence.png`：扭转率/J 误差 vs `h/a` 双对数，3% 门限红线，`O(h^2)` 引导线——HEX8/HEX20
  均单调收敛，HEX20 最细 0.12% 贴线。
- `fig_peak_shear.png`：质心（旧 WITHHELD）vs 表面回收（best）vs 精确全局峰值——HEX8 表面直接
  1.89%、HEX20 Barlow 外推 2.02% 均入 3% 门。
- `fig_warping.png`：HEX8 8x8x32 中面翘曲 FE vs 精确 vs 差值（RdBu 云图，翘曲误差 2.18%）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **`tau_max` 参考值是下界**：`max_shear_stress` 在离边界半格的内网格扫描（严格下界），
   比边界真峰值 4.803873 Pa 低 0.37%。这不影响判定——FE 回收峰值对参考值与真峰值均 <3%
   （HEX8 2.25% 下、HEX20 1.64% 上），且与 T&G 表 alpha=0.208（4.8077 Pa）偏差 0.45% 属
   4 位表舍入量级。
2. **规格「4x4x8 已在 3% 门内」未复现**：代码 4 段/边网格是 4x4x16（256 元）→ 4.96%；
   3% 门在 HEX8 6x6x24（2.33%）、HEX20 3x3x12（0.33%）才达到。这是网格分辨率澄清，
   非参考值错误（verdict.notes 已如实记录）。
3. **HEX20 峰值回收选 Barlow 外推**：3x3x3 高斯点 r≈0.775 不在边界，r=1 直接采样是外推
   会过冲（4.953，3.5% 超）；Barlow 外推（4.883）是标准做法且入 3% 门。选择有物理依据，
   非「调参凑过」。
4. **适用范围**：本案例验证 3-D 实体路径的扭转承载（翘曲+边界剪应力），不覆盖塑性/大变形/
   开口薄壁；`E=1e9 Pa` 为刚度标定值，非真实材料。

## ⑥ 误差判定（关键量 vs 基准误差逐项，显式回答「是否 <3%」）

| 关键量 | 基准 | 误差 | <3%? |
|---|---|---|---|
| 扭转率 HEX8 最细 | T/(GJ)=1.849520e-8 | 1.336% | ✅ |
| 扭转率 HEX20 最细 | 同上 | 0.118% | ✅ |
| J HEX8 最细 | 0.140577 m^4 | 1.354% | ✅ |
| J HEX20 最细 | 0.140577 m^4 | 0.118% | ✅ |
| 峰值剪应力 HEX8 最细 | 4.786155 Pa | 1.887% | ✅ |
| 峰值剪应力 HEX20 最细 | 4.786155 Pa | 2.018% | ✅ |
| 参考值 J_square / J_2to1 | 闭式级数 | 7e-12 / 2e-12（机器精度） | ✅ |

**六量全部 <3% → 独立复核判定 PASS**。m30073 的 PASS 报告可信：重跑逐位一致、参考值独立
复算对账、无造假迹象（仅新增文件、got 非硬编码、容差未动）。审计工件：
`benchmarks/FEM-TORSION-SQUARE/audit.json`（verdict=PASS）。
"""

figures = [
    {"name": "fig_convergence.png", "caption": "扭转率/J 误差 vs h/a 收敛曲线（3% 门限）", "png_base64": b64(f"{ART}/fig_convergence.png")},
    {"name": "fig_peak_shear.png", "caption": "侧表面峰值剪应力回收：质心 vs 表面 vs 精确", "png_base64": b64(f"{ART}/fig_peak_shear.png")},
    {"name": "fig_warping.png", "caption": "中面翘曲场：FE vs 精确 vs 差值", "png_base64": b64(f"{ART}/fig_warping.png")},
]

payload = {
    "title": "FEM-TORSION-SQUARE (m30092): 独立复核 R1 —— m30073 PASS 可信，重跑逐位一致、六量全部 <3%",
    "summary": "PASS（独立复核）。重跑 m30073 基准逐位一致（12 个 got/rel_error 差值全 0）；最细网格 HEX8 8x8x32 / HEX20 4x4x16 上扭转率 1.34%/0.12%、J 1.35%/0.12%、峰值剪应力 1.89%/2.02% 全部 ≤3% 门限。参考值独立复算机器精度（J_square rel 7e-12、J_2to1 rel 2e-12）；tau_max 参考值为半格下界（低真峰值 0.37%）但 FE 对参考值与真峰值均 <3%。m30073 提交仅新增 7 文件、未改 src/参考值/容差/测试，got 非硬编码——无造假迹象。",
    "scenario_key": "BENCH-FEM-TORSION-SQUARE",
    "mission_id": "30092",
    "tags": ["TensorFEM", "torsion", "Saint-Venant", "benchmark", "independent-audit", "HEX8", "HEX20", "PASS"],
    "markdown": markdown,
    "figures": figures,
}

# 1. login
login = urllib.request.Request(
    f"{BASE}/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"},
)
token = json.loads(urllib.request.urlopen(login).read())["access_token"]

# 2. post report
req = urllib.request.Request(
    f"{BASE}/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
)
resp = urllib.request.urlopen(req)
result = json.loads(resp.read())
print(f"Report posted: {result}")
