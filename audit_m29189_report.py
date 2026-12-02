import base64
import json
import os
import urllib.request

BASE = os.environ["TENSOR_API_BASE"]
tok = open("/tmp/tok.txt").read().strip()

tab = json.load(open("docs/m29189/audit_verdict_table.json"))
rows = tab["rows"]

def b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()

figs = [
    {"name": "fig_demo2_flexural_limit.png",
     "caption": "m23052 demo2 复跑输出：FE 首裂弯矩场 vs Kelvin/Nevel 解析极限（audit re-run 2026-12-02）",
     "png_base64": b64("docs/m29189/fig_demo2_flexural_limit.png")},
    {"name": "fig_audit_verdicts.png",
     "caption": "审计复跑 4 条 demo 判据 rel_error vs gate（对数轴，全绿=全过）",
     "png_base64": b64("docs/m29189/fig_audit_verdicts.png")},
]

row_lines = "\n".join(
    f"| {r['name']} | {r['rel_error']:.3e} | {r['gate']:.1e} | {'PASS' if r['passed'] else 'FAIL'} | {'是' if r['lt_3pct'] else '否'} |"
    for r in rows)

md = f"""# m23052（ICE-SHOW-RESEARCH-BENCH·冰区研究台）交差审计 — TensorFEM

## ① 案例介绍
被审对象：mission 23052（TensorFEM，status=succeeded，PR#1204/#1343 已合并入 main）。
交付物=冰区研究台：(a) 问题库 ICE_PROBLEMS（14 条，全带判据+参考锚）；(b) 两个一键 demo
（ice_pressure_area 解析压力-面积律；ice_plate_flexural_limit FE 首裂弯矩场）；
(c) ICE-* 任务榜视图 ice_task_board。物理背景：IACS UR I2 / ISO 19906 局部冰压力-面积律
p(A)∝A^-0.3；冰覆盖板首裂弯矩的 Kelvin/Nevel 解析极限。本单=交差核验（非重做），
基准裁判=tensor_benchmark_cases（anchor_slug='ICE-SHOW-RESEARCH-BENCH'）。

## ② 怎么做的
取证链（全部机器可复核）：
1. GET /tensor/missions/23052 → result/headline/changed_files/fail_stage；
2. GET /tensor/reports?mission_id=23052 → **0 行**（报告从未发布）；
3. psql tensor_benchmark_cases WHERE anchor_slug='ICE-SHOW-RESEARCH-BENCH' → **0 行**（全表 177 行；
   在库 ICE 锚点：CASE-BEM-ICE-DISPERSION / CASE-BEM-ICE-SPHERE-HEAVE / H1-BROKEN-ICE-DEM /
   H3-ICE-PLATE-FEM / JOUR-ICE-STRUCT-GUARD）；
4. pytest tests/test_ice_research_bench.py（合并后 main 复跑）→ **9 passed, 7.43s**；
5. demo 复跑（python API）→ 两 demo all_passed=True，出图；
6. 一键复现验证：`python3 -m tensorfem.ice_research_bench` → **exit 0 零输出**
   （文件 430 行无 `__main__` 守卫，CLI 为静默 no-op）；
7. feature_ledger：slug=ICE-SHOW-RESEARCH-BENCH status=**open**（验收含「红队=demo 一键复现」）。
判级后 INSERT tensor_maturity_verdicts（id=983，verdict_by=board-audit，level=2，gate_state=pending）。

## ③ 计算结果（程序化注入，零手抄；源=docs/m29189/audit_verdict_table.json）
| 判据 | rel_error | gate | 判定 | <3% |
|---|---|---|---|---|
{row_lines}

问题库自检：n_problems=14，n_with_criterion=14，n_with_reference=14，unique_ids=true，passed=true。
任务榜：14 行，check passed。

## ④ 结果图
- 图1：demo2 复跑输出（FE 弯矩场 vs Kelvin/Nevel 解析极限）；
- 图2：4 条判据 rel_error vs gate 汇总（全过）。
（审计单无独立场量云图需求；demo 原图即场量输出，已内嵌。）

## ⑤ 注意点（缺口，honest）
1. **无报告**：tensor_reports 无 mission_id=23052 行（goal 要求「平台报告发布」；
   mission fail_stage=budget_exhausted+forced_finish，预算耗尽被强制收尾）；
2. **无基准登记**：tensor_benchmark_cases 无该锚点行 → 基准裁判（唯一裁判）无法对
   注册 ref/tolerance 逐项裁 got；demo 参考值=模块内部 Kelvin/Nevel 解析解，非 case pool 登记值；
3. **一键复现断链**：`python -m tensorfem.ice_research_bench` 静默 no-op（无 `__main__` 守卫），
   feature_ledger 红队判据「第三者环境一键跑通」按交付态 **FAIL**；可用路径=python API import main；
4. **无持久工件**：m23052 工作树已删；demo 图写 tempfile 即删；run_artifacts 不可复核；
5. 验收记录：acceptance_criteria_status=not_declared；server_quality_audit.gate_valid=false。

## ⑥ 误差判定（逐项 vs 基准，显式回答 <3%）
- fe_vs_kelvin：got=28021.021192998935 vs ref=27423.625474215485 → 2.178% → **<3%：是**；
- fe_vs_nevel：got=28021.021192998935 vs ref=27429.005852079346 → 2.158% → **<3%：是**；
- route_agreement_logspace：4.44e-16（机器精度不变量）→ **<3%：是**；
- recovered_exponent：9.25e-16（恢复 alpha=0.3）→ **<3%：是**。
**声明**：上述 ref 为模块内部解析锚，非 tensor_benchmark_cases 登记基准（该锚点 0 行），
故「基准裁判逐项核 got 是否在容差内」无法按注册容差执行——这是本单判 L2 而非 L4 的核心依据。

## 判级结论
**L2（独立功能实现：真代码 输入→计算→输出）**。非 L3：无主求解器/平台集成（独立展示面，
指向已验证模块的策展指针）。非 L4：基准验证链断（无登记基准 case、无持久工件、无报告、
一键复现断链）。问题库本体=L0 策展；两个 demo 承载 L2 实质。
verdict 已落表 id=983（gate_state=pending，待 maturity_gate 自动裁定 confirmed/reopened）。
"""

payload = {
    "title": "m23052 ICE-SHOW-RESEARCH-BENCH 交差审计：判 L2，verdict id=983 落表（无报告/无基准登记/一键复现断链）",
    "summary": "审计 m23052（TensorFEM 冰区研究台）：代码已合并 main、9 测试绿、2 demo 复跑全过（FE vs Kelvin/Nevel 2.16-2.18%<3%）；但 tensor_reports 0 行、tensor_benchmark_cases 该锚点 0 行、python -m 一键复现为静默 no-op、无持久工件 → 判 L2（非 L3/L4），verdict id=983 落表待 gate 裁定。",
    "scenario_key": "ICE-SHOW-RESEARCH-BENCH",
    "mission_id": 29189,
    "tags": ["board-audit", "TensorFEM", "ICE-SHOW-RESEARCH-BENCH", "maturity-verdict"],
    "markdown": md,
    "figures": figs,
}
open("/tmp/report_m29189.json", "w").write(json.dumps(payload, ensure_ascii=False))
print("payload bytes:", os.path.getsize("/tmp/report_m29189.json"))

r = urllib.request.Request(BASE + "/tensor/reports", data=json.dumps(payload, ensure_ascii=False).encode(),
                           method="POST", headers={"Content-Type": "application/json",
                                                    "Authorization": "Bearer " + tok})
try:
    with urllib.request.urlopen(r) as resp:
        out = json.loads(resp.read())
        print("POST", resp.status, str(out)[:300])
except urllib.error.HTTPError as e:
    print("POST", e.code, e.read()[:300])
