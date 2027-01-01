import json, base64, pathlib
root = pathlib.Path('/root/tp-agent/work/m37891')

def fig(name, caption):
    p = root / 'docs/assets/grillage_section_junction' / name
    return {"name": name, "caption": caption,
            "png_base64": base64.b64encode(p.read_bytes()).decode()}

figures = [
    fig('fig1_junction.png', '图1 六类加筋板架截面节点几何（t=25mm 口径，m21686 交付口径）'),
    fig('fig2_property_change.png', '图2 web_origin 修正前后六截面特性变化（A/形心/惯性矩/塑性模数）'),
    fig('fig3_ultimate_shift.png', '图3 修正对构件控制 p_ult 的影响（三工况，最大 +32.66%）'),
]
d = json.loads((root / 'docs/grillage_section_junction/differential.json').read_text())
summary = d['checks']['pytest_summary']

md = f"""# TensorFEM#1266 重开第3轮（m37891）：grillage 截面节点交付物漂移修复再交付

## ① 案例介绍
冰区船舶纵骨式板架（grillage）极限承载能力研究（锚点 GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE）的**截面节点修正**交付物（m21686，已随 #1063 落 main）：`benchmarks/grillage_section_junction.py`（+685）把纵骨腹板原点（web origin）从壳中面改到腹板根部，6 类截面（含 tee_section 闭式参照）A/形心/惯性矩/塑性模数差分 ≤9.8e-3%（R1 薄片法）/≤2.3e-14%（R2），构件控制 p_ult 最大移动 +32.66%（这是发表结果，不是误差）。本轮（第3次重开）处理的不是物理算例本身，而是它的**可复现性契约**：round-8 闭合注记（板厚 25→26 mm、板格利用率回到 <0.9、回归锁收紧）曾以手工补丁写进已入库的 round-7 文档，而生成器 `build_report()` 不含该句——重跑注册基准会**静默删除已发布记录**（第1轮发现的漂移缺陷）。

## ② 怎么做的
- 第1轮（m37854/d460cf94）与第2轮（m37878/b4d1fc1c+9597d950）均因未合并而关闭；本轮从当前 main（a1350754，恰为第1/2轮共同基线）切枝 agent/m37891，将第2轮修复 cherry-pick 原样再交付（6 文件，单一功能点）。
- 修复内容：①round-8 闭合注记移入 `build_report()` §5 第7条（生成器持有，重跑字节一致）；②新增回归锁 `test_round7_report_regenerates_byte_identical_from_checked_in_evidence`：从入库证据 `docs/grillage_section_junction/differential.json` 经 `build_report` 重建文档，要求与入库 round-7 文档**逐字节相等**（快车道 ~0.1 s，不调求解器）；③证据一手刷新。
- 工具链：pytest、skfem 求解器栈、基准 CLI（sections/cases/gates-ice/gates-plastic/report 分阶段前台短跑，符合 <2 min 计算门）。

## ③ 计算结果（本工单 m37891 一手重跑，2027-01-01）
| 检查项 | 结果 | 判定 |
|---|---|---|
| pytest ice_ultimate + section_junction | 33 passed (87.00 s) | PASS |
| pytest plastic_collapse | 10 passed (72.64 s) | PASS |
| grillage_ice_verification 门 | 40/40，失败 0 | PASS |
| grillage_plastic_verification 门 | 33/33，失败 0 | PASS |
| round7.md 再生 vs 入库 | 逐字节一致（round-8 注记得存） | PASS |
| 新回归锁（快车道） | 1 passed (5.77 s) | PASS |
| pytest.txt / differential.json checks | 已刷新为 m37891 一手数字 | — |

交付物精度（自再生 differential.json 复算，本轮未改动）：修正后截面特性 vs 两个非同源参照 R1 薄片法 ≤9.8e-3%、R2 tee_section ≤2.3e-14%；T12 手算代数链 ≤4.0e-5%。

## ④ 结果图
（内嵌 3 图：截面节点几何、修正前后特性变化、p_ult 影响；均为 m21686 交付的生成器产物，本轮验证其再生不漂移。）

## ⑤ 注意点
- differential.json 的 figures 块携带工单绝对路径（m37878→m37891 随工作树移动），系生成器既有行为，本轮不扩 scope 去改；round-7 文档本身不含绝对路径，回归锁不受影响。
- `tests/test_slow_lane.py` 注册表两项指向已改名测试（m21719/#1065 遗留）在 main 上预存失败，属单文件独立改动，按单一功能点纪律刻意不入本 PR。

## ⑥ 误差判定
关键量 vs 基准：R1 ≤9.8e-3%、R2 ≤2.3e-14%、T12 ≤4.0e-5%——**均 <3%**，逐项满足。p_ult +32.66% 的移动是修正本身的物理结论（有差分表与门链佐证），非误差。本轮无 honest-FAIL；唯一未完成项=合并本身（完成标准=PR 合并进 main 且 mission 保持 awaiting_pr_merge，由 pr-gate 记账）。

复现：`git checkout agent/m37891 && PYTHONPATH=src python -m pytest tests/test_grillage_section_junction.py -q && PYTHONPATH=src python benchmarks/grillage_section_junction.py all && git diff --exit-code docs/CASE-GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE-round7.md`

（本单一手 pytest 汇总：{summary}）
"""
payload = {
    "title": "TensorFEM#1266 重开第3轮（m37891）：grillage 截面节点 round-8 注记漂移修复再交付（生成器持有+字节级回归锁）",
    "summary": "第1/2轮修复均未合并，本轮自当前 main（a1350754）cherry-pick 再交付：round-8 闭合注记移入 build_report 生成器、新增 doc==build_report(evidence) 字节级回归锁；一手重跑 33+10 passed、40/40 ice 门、33/33 plastic 门、round7.md 再生字节一致。截面特性 vs 参照 ≤9.8e-3%（<3% 达标）。",
    "scenario_key": "GAP-PP-5-ICE-STRUCT-GRILLAGE-ULTIMATE",
    "mission_id": 37891,
    "tags": ["TensorFEM", "grillage", "ice-struct", "reopen-round3", "reproducibility", "m21686"],
    "markdown": md,
    "figures": figures,
}
json.dump(payload, open('/tmp/m37891_report.json', 'w'), ensure_ascii=False)
assert isinstance(payload["mission_id"], int)
print("payload bytes:", pathlib.Path('/tmp/m37891_report.json').stat().st_size)
