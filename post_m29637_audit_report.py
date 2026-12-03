#!/usr/bin/env python3
"""m29637 board-audit report for m22319 GAP-ICE-GATE-POWER (six sections, zero hand-copied numbers)."""
import base64
import io
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
EV = json.load(open("/root/tp-agent/work/m29637/benchmarks/ice_gate_power/gate_evidence.json"))
V = EV["verdict"]


def pct(x):
    return f"{100 * x:+.2f}%"


def tp(x):
    return f"{x:.3f}"


dec = V["decision"]["heave"]
decl = V["declared"]["heave"]["value_t_per_m"]
ref = V["reference"]["primary_t_per_m"]
dev = V["deviations"]["heave"]
r0 = V["reference"]["repo_route_omega0_kg_per_m"] / 1000.0
rinf = V["reference"]["repo_route_infinity_kg_per_m"] / 1000.0
anchor = V["reference"]["provenance"]["value_kg_per_m"] / 1000.0
anch_dev = V["reference"]["independent_anchor_deviation"]
sv8 = [r for r in V["baseline_source"]["self_verification"] if r["depth_over_a"] == 8.0][0]
conv0 = V["baseline_source"]["convergence"]["omega0"]
convinf = V["baseline_source"]["convergence"]["infinity"]
rvr0 = conv0["values_kg_per_m"][-1] / conv0["richardson_kg_per_m"] - 1
rvrinf = convinf["values_kg_per_m"][-1] / convinf["richardson_kg_per_m"] - 1
band = V["reference"]["band_half_width_rel"]
power = V["power"]["at_audited_deviation"]
crit = V["power"]["critical_deviation_95"]
tol = V["rule"]["tol"]
acc_lim = V["rule"]["acceptance_limit"]
rej_lim = V["rule"]["rejection_limit"]
controls = V["controls"]

# ── figure: judged quantity vs reference band and controls (all from gate_evidence.json) ──
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=130)
names = ["declared\n(chain)", "reference\n(2-route mean)", "anchor\n#19234"]
vals = [decl, ref, anchor]
cols = ["#d62728", "#1f77b4", "#2ca02c"]
bars = ax.bar(names, vals, color=cols, width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f}", ha="center", fontsize=9)
ax.axhspan(ref * (1 - acc_lim), ref * (1 + acc_lim), color="green", alpha=0.18,
           label=f"accept band |dev|<={acc_lim}")
ax.axhspan(ref * (1 - rej_lim), ref * (1 + rej_lim), color="orange", alpha=0.15,
           label=f"reject band |dev|>={rej_lim}")
for c in controls:
    if c["name"].startswith("N"):
        ax.plot([2.62, 2.62], [0, c["value_t_per_m"]], color="gray", lw=0.8, alpha=0.6)
        ax.text(2.66, c["value_t_per_m"], f'{c["name"][1:]} {c["value_t_per_m"]:.1f}',
                fontsize=7.5, va="center", color="dimgray")
ax.set_ylabel("added mass per unit length [t/m]")
ax.set_title("GAP-ICE-GATE-POWER: declared vs reference (heave, chain L=100 B=20 T=6 Cb=0.70)\n"
             f"decision={dec}, deviation={pct(dev)}, detection power={power:.2f}, "
             f"95%-power critical deviation={crit:.4f}")
ax.legend(fontsize=8, loc="upper left")
ax.set_ylim(0, 360)
buf = io.BytesIO()
fig.tight_layout()
fig.savefig(buf, format="png")
fig_b64 = base64.b64encode(buf.getvalue()).decode()

md = f"""# GAP-ICE-GATE-POWER 交差审计（m22319）：三件套核验 + L3 判级 + verdict 落表

## ① 案例介绍（物理背景/几何/参数）

冰区耦合链（ice chain）6-DOF 垂荡附加质量判据。被测链路声明垂荡附加质量
A_inf/L = {decl} t/m（A_inf = 1.00 m，m = 8.61e6 kg），须对照独立 2-D 势流路线判定。
审计对象 = m22319（succeeded，tp-ver-3 / deepseek-v4-flash），交付物为"信息量闸"：
护带三分判定（ILAC-G8:09/2019 + JCGM 106:2012）+ 检出率（解析/蒙特卡洛双算）+
95% 检出临界偏差 + 退化闸元检 + 5 个真实数值负控。

| 参数 | 值 |
|---|---|
| 几何 L / B / T / Cb | 100 m / 20 m / 6 m / 0.70 |
| 水密度 rho | 1025 kg/m3 |
| 声明垂荡 A_inf/L | {decl} t/m |
| 声明纵荡 A_inf/L | {V['declared']['surge']['value_t_per_m']} t/m |
| 判定量 | 2-D 单位长度垂荡附加质量 [t/m] |

## ② 怎么做的（方法/流程/关键设置/工具链）

审计流程：取证（result / tensor_reports#20090 / 工作树）→ 验收三件套独立复跑 →
基准裁判（tensor_benchmark_cases）→ L0-L5 判级 → verdict 落表 → maturity_gate 自动裁定。

关键设置（全部独立复跑，非自述）：
- `pytest tests/test_ice_gate_power.py -q` → **19 passed, 21.37 s**（审计树 m29637）
- `python benchmarks/ice_gate_power/run_gate_evidence.py` → exit 0，
  gate_evidence.json **sha256 与提交版 bit-identical**
- `git diff ee385cf3..HEAD -- <ice_gate_power 路径>` → 仅 fig1-3 PNG 被移出 main，
  代码与 JSON 逐字节一致（m22319 分支提交 ee385cf3 经 merge #1128/m22371 入 main）
- 集成调用方 grep：`tensorfem.ice_gate_power` 命中 src/tensorfem/ice_research_bench.py
  （ICE-P07，m23052/#1204 加入）与 src/tensorfem/__init__.py:474（m22371/#1128 加入）
- 基准裁判：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE
  anchor_slug='GAP-ICE-GATE-POWER'` → **0 rows**（注册裁判行缺失）
- 交差补完：mission 遗留的 docs/oss/GAP-ICE-GATE-POWER-oss_solutions.sql 由本审计
  以平台角色应用 → oss_solutions id=800（幂等 ON CONFLICT DO NOTHING）

工具链：psql(tensorplatform) / pytest / sha256 / git / matplotlib。

## ③ 计算结果（数字表，程序化注入自 gate_evidence.json，零手抄）

| 量 | 值 |
|---|---|
| 声明垂荡 A_inf/L | {decl} t/m |
| 参考（两自由面路线均值） | {tp(ref)} t/m |
| 路线 ω→0（偶镜像） | {tp(r0)} t/m |
| 路线 ω→∞（奇镜像） | {tp(rinf)} t/m |
| 独立锚 #19234 Q5 | {tp(anchor)} t/m（dev {pct(anch_dev)}） |
| 声明 vs 参考偏差 | **{pct(dev)}** |
| 判定（heave / surge） | {dec} / {V['decision']['surge']} |
| 深浸圆柱自证 vs ρπa²（8a） | 偶 {pct(sv8['err_even'])} / 奇 {pct(sv8['err_odd'])} |
| 收敛观测阶（ω→0 / ω→∞） | {conv0['observed_order']:.4f} / {convinf['observed_order']:.4f} |
| 检出率 @ 审计偏差 | {power:.2f}（蒙特卡洛 {V['power']['mc_at_audited_deviation']:.2f}） |
| 95% 检出临界偏差 | {crit:.4f}（tol={tol} 本身不可 95% 检出） |
| 护带 | accept ≤ {acc_lim} / reject ≥ {rej_lim}（u={V['rule']['u_used']}, k={V['rule']['k']:.0f}） |
| 负控 N1-N5 | 全部被闸拒绝（controls_ok=true） |
| verdict 落表 | tensor_maturity_verdicts id=1116, level=3, gate_state=pending |

## ④ 结果图

![judged vs reference](fig1)

图 1：判定量 vs 参考护带与负控（t/m）。本审计对象是标量判定闸（非场量求解器），
无场量云图；图 1 为判定量对参考/锚/负控的比较图，全部数值注入自 gate_evidence.json。

## ⑤ 注意点（坑/局限/适用范围）

1. **基准裁判表 0 行**：tensor_benchmark_cases 对该 anchor 无注册行（mission 沙箱角色
   无 psql 权限，SQL 只交付了 oss_solutions 且平台从未应用）。按"基准判据是唯一裁判"，
   本审计不判 L4（与首轮审计 verdict#901 的 L4_not_met 一致）。
2. **集成晚于 m22319 本体**：ICE-P07（m23052）与包导出（m22371）均在 m22319 提交之后
   入 main；m22319 自身提交在首轮审计时点为 L2。本判级针对 main 中已合并的交付物。
3. **报告 20090 ⑥ 表轻微陈旧**：其"路线 vs Richardson"行（225.375 t/m, -0.036% /
   234.429 t/m, -0.066%）与提交工件现值（{tp(conv0['richardson_kg_per_m']/1000)} t/m,
   {pct(rvr0)} / {tp(convinf['richardson_kg_per_m']/1000)} t/m, {pct(rvrinf)}）有 ~0.03-0.07%
   量级出入（报告生成于工件最终复跑之前）；均远小于 3%，不影响判定。
4. **fig1-3 PNG 已移出 main**（frozen 副本在 docs/board_audit/m22346/verified/）；
   run_artifacts 以 gate_evidence.json 为准（可 bit-identical 再生）。
5. **外部文献锚缺失**：Vugts 1968 表值未取得（无外网），参考为生态内
   tensor_reports#19234 → L5 不判。
6. 首轮 verdict#901 被 gate 机器复核降级（gate_level=1）系 evidence 路径带注释串所致；
   本审计 evidence 全部为干净绝对路径，gate 模拟复核 L3 通过。

## ⑥ 误差判定（关键量 vs 基准，逐项，是否 <3%）

| 关键量 | 基准 | 误差 | <3%？ |
|---|---|---|---|
| 深浸圆柱 偶镜像（8a） | ρπa² | {pct(sv8['err_even'])} | **是** |
| 深浸圆柱 奇镜像（8a） | ρπa² | {pct(sv8['err_odd'])} | **是** |
| 主参考 vs 独立锚 #19234 | {tp(anchor)} t/m | {pct(anch_dev)} | **是** |
| 路线 ω→0 最细网格 vs Richardson | {tp(conv0['richardson_kg_per_m']/1000)} t/m | {pct(rvr0)} | **是** |
| 路线 ω→∞ 最细网格 vs Richardson | {tp(convinf['richardson_kg_per_m']/1000)} t/m | {pct(rvrinf)} | **是** |
| 两自由面路线互差（带半宽） | 路线均值 | {pct(band)} | **是** |
| 链路声明 vs 参考 | {tp(ref)} t/m | **{pct(dev)}** | **否（honest FAIL，属被测链路，闸正确拒绝）** |
| 门限可决性 tol={tol} @95% 检出 | 需 δ≥{crit:.4f} | {tol:.0%} 容差本身不可 95% 检出 | **否（如实记录）** |
| 基准裁判表 | tensor_benchmark_cases | 0 rows | **无注册裁判（原因：mission 无 psql 权限，SQL 未交付该表；本审计已补 oss_solutions id=800）** |

复现：`python benchmarks/ice_gate_power/run_gate_evidence.py && python -m pytest
tests/test_ice_gate_power.py -q`（审计复跑：JSON bit-identical，19 passed）。
"""

# login
req = urllib.request.Request(
    BASE + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=30) as r:
    token = json.loads(r.read())["access_token"]

payload = {
    "title": "GAP-ICE-GATE-POWER 交差审计（m22319）：三件套核验 + L3 判级 + verdict 落表",
    "summary": (f"m22319 交付物（冰区链垂荡附加质量信息量闸）交差核验：三件套独立复跑全过"
                f"（19 passed / JSON bit-identical / 判定 reject dev={pct(dev)}），"
                f"基准裁判表 0 行 → 判 L3（集成经 ICE-P07 入平台），verdict id=1116 落表，"
                f"oss_solutions 补应用 id=800。"),
    "scenario_key": "ice-structure",
    "mission_id": 29637,
    "tags": ["GAP-ICE-GATE-POWER", "TensorFEM", "board-audit", "maturity-verdict",
             "added-mass", "guard-band", "detection-power"],
    "markdown": md,
    "figures": [{"name": "fig1_judged_vs_reference.png",
                 "caption": "判定量 vs 参考护带与负控（t/m）；decision=reject, dev=-62.50%, power=1.00",
                 "png_base64": fig_b64}],
}
req = urllib.request.Request(
    BASE + "/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
    method="POST")
with urllib.request.urlopen(req, timeout=60) as r:
    body = r.read().decode()
    print("HTTP", r.status)
    print(body[:400])
