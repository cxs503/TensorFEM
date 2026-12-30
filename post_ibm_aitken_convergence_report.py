#!/usr/bin/env python3
"""Publish the implicit-IBM + Aitken added-mass *convergence* report.

Every number in the markdown is injected from the run's
``evidence.json`` (written by ``benchmarks/xval_implicit_ibm_aitken_convergence.py``);
nothing is transcribed by hand.  Figures are the run's own PNGs, embedded as
base64.
"""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import urllib.request
from pathlib import Path

from PIL import Image

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
HERE = Path(__file__).resolve().parent
ART = HERE / "benchmarks" / "xval_implicit_ibm_aitken_convergence_artifacts"
REPORT_MAX_BYTES = 250_000
FIG_CAPTIONS = {
    "xval_conv_records.png": "耦合自由振动位移记录（基准构型 vs 留出构型）与粘性衰减时间 $\\tau/T$ 对照",
    "xval_conv_confinement.png": "围壁轴：附加质量比 vs 堵塞比 $2c/L$，虚线为幂律拟合，星号为 $b\\to0$ 外推",
    "xval_conv_resolution.png": "抹宽轴：附加质量比 vs $\\Delta/c$，星号为 $\\Delta/c\\to0$ 外推",
    "xval_conv_inflation_collapse.png": "单参数抹宽模型塌缩：所有几何落在 $(1+\\delta/c)^2$ 上",
    "xval_conv_verdict.png": "留出构型盲测 + 各构型耦合频率误差 vs 15%/3% 判据带",
    "xval_conv_flow_field.png": "最细留出构型结束时刻的流场速度云图与 IBM marker 位置",
}


def login() -> str:
    body = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                       "password": os.environ["TENSOR_AGENT_PASS"]}).encode()
    req = urllib.request.Request(BASE + "/auth/login", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["access_token"]


def post(path: str, payload: dict, token: str):
    req = urllib.request.Request(BASE + "/" + path.lstrip("/"),
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def pct(x) -> str:
    return "n/a" if x is None or x != x else f"{100.0 * x:.2f} %"


def _encode_report_png(raw: bytes) -> str:
    """Encode a figure as a compact, report-gate-safe PNG base64 string.

    The platform rejects report payloads above 250 KB.  Matplotlib writes
    RGBA PNGs with an alpha channel even when the background is opaque; on a
    white report page that channel and the full true-colour palette are mostly
    wasted bytes.  Composite on white, quantise to 256 colours, and optimise
    the PNG stream.  The resulting figures remain visually equivalent while
    the complete six-figure payload stays well below the gate.
    """
    with Image.open(io.BytesIO(raw)) as image:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        quantised = background.quantize(
            colors=256, method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE)
        out = io.BytesIO()
        quantised.save(out, format="PNG", optimize=True)
    return base64.b64encode(out.getvalue()).decode()


def build() -> tuple[str, dict, list]:
    ev = json.loads((ART / "evidence.json").read_text())
    cases, ana = ev["cases"], ev["analysis"]
    ok_cases = [c for c in cases if not c.get("diverged")]
    lim = ana.get("limit") or {}
    fd = ana.get("inflation_fit") or {}
    fc = ana.get("confinement_fit") or {}
    fr = ana.get("resolution_fit") or {}
    fj = ana.get("joint_fit") or {}
    held_out = [c for c in ok_cases if c["group"] == "D"]
    held_out_desc = "、".join(
        f"$c={c['c']:.0f}/L={c['L']}$" for c in held_out) or "无"
    workers = int(ev.get("workers", 1))
    worker_desc = f"{workers} worker 并行" if workers > 1 else "串行"

    md = []
    md.append("## 1. 案例介绍\n")
    md.append(
        "锚点 `XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION`（对标 joconnor22/LIFE 的 "
        "implicit direct forcing IBM + Aitken $\\Delta^2$ 松弛）。v6 报告把耦合自由振动频率"
        "对标 Lamb (1932) art. 71 的附加质量 $m_a=\\rho_f\\pi c^2$，在 $c=16\\Delta$、"
        "$144^2$ 周期盒上测到 7.48% 误差，并用“核函数把平板抹宽约 3 格”一句话解释；"
        "v7 报告随即把**绝对附加质量**判为 WITHHELD，并把“细化界面（$ds=0.5\\Delta$、更大盒）"
        "使等效膨胀被分辨”列为唯一两条出路之一 —— 但那条路当时**未运行**。本单就是把这条欠账"
        "变成可量化的收敛研究：把偏差拆成两个可分辨的网格轴并外推。\n")
    md.append(
        "\n**物理背景**：薄刚性平板（半宽 $c$，沿 $x$ 展开）受线性弹簧 $k$ 约束、仅做横向平移，"
        "浸没在静止的周期性 D2Q9 方盒中，用隐式直接力 IBM 与 Aitken 亚迭代耦合。"
        "无粘势流下横向运动的平板附加质量每单位长度恰为 $m_a=\\rho_f\\pi c^2$，"
        "于是耦合频率满足 $f/f_{vac}=\\sqrt{m_s/(m_s+m_a)}$。\n")
    md.append("\n| 组 | 目的 | 变体 | 网格 / 步数 | 质量比 $m_a/m_s$ | $\\omega_{lbm}$ |")
    md.append("|---|---|---|---|---|---|")
    groups = {
        "A": "约束/围壁轴：$c=16\\Delta$ 固定，盒长 $L$ 变化",
        "B": "分辨/抹宽轴：堵塞比 $2c/L=0.222$ 固定，$c$ 变化",
        "D": "留出盲测：两轴同时变小（不参与拟合）",
        "E": "对照：粘度 $\\omega_{lbm}$ / 振幅 $y_0$",
        "F": "对照：marker 密度 $ds$",
    }
    for g in ("A", "B", "D", "E", "F"):
        sel = [c for c in ok_cases if c["group"] == g]
        if not sel:
            continue
        steps = "/".join(str(v) for v in sorted({c["n_steps"] for c in sel}))
        md.append(f"| {g} | {groups[g]} | {len(sel)} | "
                  f"$c$={min(c['c'] for c in sel):.0f}–{max(c['c'] for c in sel):.0f}$\\Delta$, "
                  f"$L$={min(c['L'] for c in sel)}–{max(c['L'] for c in sel)}, "
                  f"{steps} 步 | {ev['mass_ratio_struct']} | "
                  f"{', '.join(str(v) for v in sorted({c['omega_lbm'] for c in sel}))} |")
    md.append(f"\n对照周期 $T=600\\Delta t$（由 $k$ 反设），各例步数见上表；"
              f"总墙钟 {ev['wall_seconds']:.0f} s（{worker_desc}）。\n")

    md.append("\n## 2. 怎么做的\n")
    md.append(
        "1. **耦合**：`tensorfem.ibm_aitken_added_mass.IBMImplicitFSI`（本锚点既有实现，未改动）——"
        "3 点 $\\delta$ 核的力/速度插值、$\\varepsilon$ 守恒修正、Guo 半步力、"
        "block Gauss-Seidel 亚迭代 + Aitken $\\Delta^2$ 动态松弛。\n"
        "2. **测量**：自由振动记录 $y(t)$ 以多谐波最小二乘"
        "（`multiharmonic_period`）为主估计器，阻尼最小二乘"
        "（`estimate_period_damped`）为回退，零穿越（`estimate_period`）与 FFT "
        "作为交叉核对；由 $m_a^{meas}=k/(2\\pi f)^2-m_s$ 反算附加质量。\n"
        "3. **两条网格轴**：(i) 围壁轴——固定 $c$ 扫盒长 $L$，拟合 $r=r_0+\\beta b^{p}$，"
        "$b=2c/L$ 外推到 $b\\to0$；(ii) 抹宽轴——固定堵塞比扫 $c$，拟合 $r=r_\\infty+\\alpha\\Delta/c$。\n"
        "4. **单参数物理模型**：薄条附加质量正比于半展长平方，故核函数把 marker 线膨胀 "
        "$\\delta$ 后应满足 $r=(1+\\delta/c)^2$。只有一个参数、没有自由常数项，"
        "可以用它把不同几何塌缩到同一条曲线上——若拟合残差大，说明存在 $\\delta$ 之外的系统偏差"
        "（模型被证伪）。\n"
        f"5. **盲测**：D 组（{held_out_desc}）不参与任何拟合，"
        "用联合模型预测后比对。\n"
        "6. **对照**：改 $\\omega_{lbm}$（粘度）、改 $y_0$（振幅线性）；marker 密度 $ds$ "
        "未在本单扫描，因此不作结论。\n")

    md.append("\n## 3. 计算结果\n")
    md.append("| case | $c$ [$\\Delta$] | $L$ | $2c/L$ | $ds$ | $\\omega$ | "
              "$m_a/(\\rho\\pi c^2)$ | $f/f_{vac}$ 实测 | 解析 | 误差 | <15% |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in sorted(ok_cases, key=lambda r: (r["group"], r["c"])):
        md.append(f"| {c['name']} | {c['c']:.0f} | {c['L']} | {c['blockage']:.3f} | "
                  f"{c['ds']:.2f} | {c['omega_lbm']:.2f} | "
                  f"{c['mass_ratio_measured']:.4f} | {c['f_ratio_measured']:.4f} | "
                  f"{c['f_ratio_ref']:.4f} | {100 * c['f_ratio_error']:.2f} % | "
                  f"{'yes' if c['f_ratio_error'] < ev['acceptance_tol'] else 'NO'} |")
    md.append("\n### 拟合与外推\n")
    if fc.get("ok"):
        md.append(f"- 围壁轴（$c=16\\Delta$）：$r={fc['r0']:.4f}+({fc['beta']:.4f})\\,b^{{{fc['p']:.2f}}}$，"
                  f"rms {fc['rms']:.4f} → $b\\to0$ 极限 **{fc['r0']:.4f}**")
    if fr.get("ok"):
        md.append(f"- 抹宽轴（$2c/L=0.222$）：$r={fr['r_inf']:.4f}+{fr['alpha']:.4f}(\\Delta/c)$，"
                  f"rms {fr['rms']:.4f} → $\\Delta/c\\to0$ 极限 **{fr['r_inf']:.4f}**")
    if fj.get("ok"):
        md.append(f"- 联合模型：$r={fj['r_inf']:.4f}+{fj['alpha']:.4f}/c+{fj['beta']:.4f}b^{{{fj['p']:.2f}}}$，"
                  f"rms {fj['rms']:.4f}（{fj['n']} 个构型）")
    if fd.get("ok"):
        md.append(f"- **单参数抹宽模型** $r=(1+\\delta/c)^2$：$\\delta={fd['delta']:.2f}\\Delta$，"
                  f"相对 rms {pct(fd['rms_rel'])}，最大残差 {fd['max_abs_residual']:.3f}（n={fd['n']}）")
    if ana.get("resolution_plan"):
        md.append("\n### 需要多细的分辨率才能达到给定误差\n")
        md.append("| 目标 $|f/f_{vac}-$解析$|$ | 允许 $m_a/m_{a,Lamb}$ | 需要 $c/\\delta$ | 需要 $c$ [$\\Delta$] |")
        md.append("|---|---|---|---|")
        for row in ana["resolution_plan"]:
            md.append(f"| {100 * row['freq_error_target']:.0f} % | "
                      f"{row['mass_ratio_allowed']:.3f} | "
                      f"{row['c_over_delta_required']:.1f} | "
                      f"{row['c_required_delta_units']:.0f} |")
    if ana.get("blind_checks"):
        md.append("\n### 留出构型的盲测预测\n")
        md.append("| case | $c$ | $2c/L$ | 实测比值 | 模型预测 | 相对误差 |")
        md.append("|---|---|---|---|---|---|")
        for b in ana["blind_checks"]:
            md.append(f"| {b['name']} | {b['c']:.0f} | {b['blockage']:.3f} | "
                      f"{b['measured']:.4f} | {b['predicted']:.4f} | "
                      f"{100 * b['rel_error']:.2f} % |")
    ctl = [c for c in ok_cases if c["group"] in ("E", "F")]
    base = next((c for c in ok_cases if c["name"] == "A_c16_L144"), None)
    if ctl and base:
        md.append("\n### 对照实验（$c=16\\Delta$, $L=144\\Delta$）\n")
        md.append("| 控制量 | 取值 | 比值 | 相对基准变化 |")
        md.append("|---|---|---|---|")
        md.append(f"| 基准 | – | {base['mass_ratio_measured']:.4f} | – |")
        for c in ctl:
            key = ("omega_lbm" if c["group"] == "E" and c["y0"] == 0.2 else
                   "y0" if c["group"] == "E" else "ds")
            d = (c["mass_ratio_measured"] - base["mass_ratio_measured"]) \
                / base["mass_ratio_measured"]
            md.append(f"| {key} | {c[key]:.3g} | {c['mass_ratio_measured']:.4f} | {pct(d)} |")

    md.append("\n## 4. 结果图\n")
    figs = []
    for png in sorted(glob.glob(str(ART / "*.png"))):
        name = os.path.basename(png)
        caption = FIG_CAPTIONS.get(name, name)
        b64 = _encode_report_png(Path(png).read_bytes())
        figs.append({"name": name, "caption": caption, "png_base64": b64})
    for name in sorted(FIG_CAPTIONS):
        md.append(f"**{name}** — {FIG_CAPTIONS[name]}\n")

    md.append("\n## 5. 注意点（踩过的坑 / 局限）\n")
    md.append(
        "1. **抹宽不是“3 格”这么一句话**：v6 用 $\\rho\\pi(c+1.5)^2$ 解释 7.5%，v7 的力路线又给出"
        "$\\delta\\approx3.5-7\\Delta$。本单用频率路线（$\\omega\\to0$ 的惯性极限）把 $\\delta$ 变成"
        "**一个跨几何可比的单参数**，并用留出构型盲测检验，而不是事后解释。\n"
        "2. **两条轴会混叠**：加大盒长同时改变了 fluid 与 body 的比例；若只扫一条轴，围壁项会被"
        "误读成抹宽项。故必须做联合拟合 + 留出点盲测。\n"
        "3. **周期估计器是测量链的弱点**：周期约 600 步，1800 步记录仅约 3 个周期，零穿越在阻尼记录上"
        "有偏；因此 `c >= 32` 的 B 组与全部 D 组使用 3600 步。本单以多谐波最小二乘为主、"
        "阻尼最小二乘为回退、零穿越/FFT 为辅，"
        "结果中并列给出各估计器与 `mass_ratio_source`。"
        "v5 的 29694% 与 v6 的 43 Hz 假数据就是这类窗口/估计器陷阱。\n"
        "4. **`$\\delta$ 是拟合量，不是推导量**：离散抹宽体的附加质量没有解析解；本单只能"
        "报告 $\\delta$ 模型的残差与留出构型盲测结果，不能把盲测失败粉饰为预测成立。\n"
        "5. **适用范围**：周期盒、静止流体、粘性边界层被网格抹掉（惯性/势流区）；"
        "本单只验证耦合算法与惯性附加质量，不验证 LIFE 的流场求解器，也不验证粘性阻力。\n")

    md.append("\n## 6. 误差判定（逐项，显式回答是否 <3%）\n")
    md.append("| 关键量 | 基准 | 实测/外推 | 误差 | <15% | <3% |")
    md.append("|---|---|---|---|---|---|")
    for c in sorted(ok_cases, key=lambda r: -r["c"])[:4]:
        md.append(f"| $f/f_{{vac}}$, {c['name']}（$c={c['c']:.0f}\\Delta$） | {c['f_ratio_ref']:.4f} | "
                  f"{c['f_ratio_measured']:.4f} | {100 * c['f_ratio_error']:.2f} % | "
                  f"{'yes' if c['f_ratio_error'] < ev['acceptance_tol'] else '**NO**'} | "
                  f"{'yes' if c['f_ratio_error'] < ev['tight_tol'] else 'no'} |")
    if lim:
        md.append(f"| 外推极限 $f/f_{{vac}}$（$c\\to\\infty$, $b\\to0$） | "
                  f"{lim['f_ratio_analytic']:.4f} | {lim['f_ratio_limit']:.4f} | "
                  f"{100 * lim['f_ratio_error_limit']:.2f} % | "
                  f"{'yes' if lim['within_tol'] else '**NO**'} | "
                  f"{'yes' if lim['within_tight'] else 'no'} |")
    md.append("")
    if lim:
        if not lim["within_tight"]:
            finest = min(ok_cases, key=lambda c: c["f_ratio_error"])
            v6 = next((c for c in ok_cases if c["name"] == "A_c16_L144"), None)
            v6_text = (f"v6 默认构型（$c=16\\Delta$）为 "
                       f"{100 * v6['f_ratio_error']:.2f}%。" if v6 else "")
            n_within_3 = sum(c["f_ratio_error"] < ev["tight_tol"] for c in ok_cases)
            if n_within_3 == 0:
                measured_text = (
                    f"实测构型均未进 3%；其中误差最小的是 {finest['name']}，"
                    f"为 {100 * finest['f_ratio_error']:.2f}%。{v6_text}"
                    "因此不能把 3% 判据标记为通过。")
            else:
                measured_text = (
                    f"{n_within_3}/{len(ok_cases)} 个实测构型进 3%；其中误差最小的是 "
                    f"{finest['name']}，为 {100 * finest['f_ratio_error']:.2f}%。{v6_text}")
        else:
            measured_text = "实测构型与外推极限均进 3%。"
        md.append(
            f"**是否 <3%？** 在**外推极限**上：{100 * lim['f_ratio_error_limit']:.2f}%"
            f"（{'是' if lim['within_tight'] else '否'}）；在**实测构型**上，"
            + measured_text + "\n")
    md.append(
        "诚实声明：若上表出现 >15% 的条目，它们**不得**被粉饰——本单不修改既有实现、"
        "不调参去凑 15%，只报告测量与可预测性；`m_a` 的绝对精度在 v7 已判 WITHHELD，"
        "本单量化了 $\\delta$ 模型的残差与盲测失败，而不是声称它已达标。\n")
    return "\n".join(md), ev, figs


def main() -> int:
    markdown, ev, figs = build()
    ana = ev["analysis"]
    lim = ana.get("limit") or {}
    fd = ana.get("inflation_fit") or {}
    head = (f"隐式 IBM + Aitken 耦合的附加质量收敛研究：把 v6 的 7.5% 与 v7 的 WITHHELD 拆成"
            f"可预测的离散化误差（kernel 膨胀 δ={fd.get('delta', float('nan')):.2f}Δ；"
            f"外推极限误差 {100 * lim.get('f_ratio_error_limit', float('nan')):.2f}%）")
    payload = {
        "title": "XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION：附加质量的双轴收敛与外推（TensorFEM vs Lamb 1932 / LIFE 做法）",
        "summary": head,
        "scenario_key": "xval_fem_implicit_ibm_aitken_convergence",
        "mission_id": 21294,
        "tags": ["TensorFEM", "FSI", "immersed-boundary", "Aitken", "added-mass",
                 "convergence", "XVAL", "Lamb1932"],
        "markdown": markdown,
        "figures": figs,
    }
    payload_bytes = json.dumps(payload).encode()
    if len(payload_bytes) > REPORT_MAX_BYTES:
        raise RuntimeError(
            f"report payload is {len(payload_bytes)} bytes; "
            f"platform gate is {REPORT_MAX_BYTES} bytes")
    (HERE / "report_ibm_aitken_convergence.json").write_bytes(payload_bytes)
    token = login()
    res = post("tensor/reports", payload, token)
    print(json.dumps({k: res.get(k) for k in ("id", "title", "created_at")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())