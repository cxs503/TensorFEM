#!/usr/bin/env python3
"""发布 m29480 交差审计报告（m17081 H1-BROKEN-ICE-DEM 审计）"""
import base64, json, os, urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
tok = open("/tmp/tok.txt").read().strip()
ROOT = "/root/tp-agent/work/m29480"

md = open(f"{ROOT}/docs/m29480/audit_m17081.md").read()

figs = []
for name, cap in [
    ("fig_floatation_heave", "干舷 vs 阿基米德（±5% 判据带）与垂荡周期 vs 2π/ω（审计再生）"),
    ("fig_floe_field_map", "碎冰场初始与船首扫掠后平面布居 + 航道走廊（审计再生）"),
    ("fig_clearing", "清空率/推土/残留 vs 航速；船首半顶角与摩擦敏感性（审计再生）"),
]:
    b64 = base64.b64encode(open(f"{ROOT}/docs/m29480/figs/{name}.png", "rb").read()).decode()
    figs.append({"name": f"{name}.png", "caption": cap, "png_base64": b64})

payload = {
    "title": "交差审计 m17081：H1-BROKEN-ICE-DEM 碎冰场浮态/接触/航道清空（TensorFEM）——L4 裁定落表",
    "summary": "独立复跑取证：22 测试全绿（53.6 s）、study 脚本 97.6 s 再生全部工件、44 个关键数值与报告 16104 逐项一致；基准判据干舷 9.7e-15<5% PASS、清空率 WITHHELD 如实报 PASS；裁定 L4，verdict id=1072 落表。另发现 m29439 前次审计虚报 verdict 落库（表中无行）与空合并滞留工件。",
    "scenario_key": "H1-BROKEN-ICE-DEM",
    "mission_id": 29480,
    "tags": ["H1-BROKEN-ICE-DEM", "TensorFEM", "board-audit", "m17081", "broken-ice", "maturity-verdict"],
    "markdown": md,
    "figures": figs,
}
body = json.dumps(payload, ensure_ascii=False).encode()
print("payload bytes:", len(body))
r = urllib.request.Request(BASE + "/tensor/reports", data=body, method="POST")
r.add_header("Authorization", "Bearer " + tok)
r.add_header("Content-Type", "application/json")
try:
    with urllib.request.urlopen(r, timeout=60) as resp:
        d = json.loads(resp.read().decode())
        print("POST status:", resp.status)
        print(json.dumps(d, ensure_ascii=False)[:500])
except urllib.error.HTTPError as e:
    print("HTTP ERROR", e.code, e.read().decode()[:500])
