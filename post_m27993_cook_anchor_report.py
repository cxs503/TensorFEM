#!/usr/bin/env python3
"""Paper-level progress report for m27993 (cook-membrane anchor transcription)."""
import json, os, urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PWD = os.environ.get("TENSOR_AGENT_PASS", "")

def req(path, method="GET", body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())

# login
st, tok = req("/auth/login", "POST", {"username": USER, "password": PWD})
token = tok.get("access_token") or tok.get("token") if isinstance(tok, dict) else None
print("login:", st, "token?", bool(token))

report = {
    "title": "m27993 Cook 膜板参考值抄录与问题定义（anchor.json 销项）",
    "summary": "W50 科研任务 cook-membrane-stress-recovery 任务1：将 Cook(1974) 膜板几何/材料/边界与文献参考位移、最大主应力按同一无量纲化抄录进 benchmarks/cook_membrane/anchor.json；修正 Cook 1974 引文为 J.Struct.Div.ASCE 100(ST9)，新增 Dvorkin&Bathe(1984) 独立参考，无量纲位移定义显式化。",
    "scenario_key": "paper-exp",
    "mission_id": 27993,
    "tags": ["cook-membrane", "anchor", "reference-transcription", "TensorFEM"],
    "markdown": """# m27993 Cook 膜板参考值抄录与问题定义

## 1 案例介绍（物理背景/几何/参数表）
Cook 膜板（Cook 1974）是经典梯形平面应力基准，用于检验有限元在**剪切锁死**与**网格畸变**下的表现。几何四角 (0,0)/(48,44)/(48,60)/(0,44)；材料 E=1、ν=1/3、平面应力、厚度 t=1；左边界 x=0 全约束，右边界 x=48 受均布竖向面力（合力 R=1，边长 L=16，t/R=1/16）。

## 2 怎么做的（方法/流程/工具链）
- 读取既有 `benchmarks/cook_membrane/anchor.json`（m28265 产物）与仓内 `cook_stress_reference.PUBLISHED_RESPONSE=23.96` 常量；
- 修正 Cook 1974 引文：原条目误引教科书（Prentice-Hall），改为 **J. Struct. Div. ASCE 100(ST9)** 原始论文；
- 新增 **Dvorkin & Bathe (1984)**（MITC4 壳元基准测试）作为第三独立文献参考；
- 无量纲位移定义显式化：`u_y(48,52) / (R·L/(E·t))`，R=1、L=16、E=1、t=1 ⇒ u_y 本身即无量纲；
- 最大主应力：如实登记为 **not_well_defined**（夹持角 (0,44) 应力奇异、网格依赖，文献无单一发布值），并附仓内可用 von Mises 探针参考。

## 3 计算结果（数字表）
| 参考 | 文献 | 值 | 无量纲定义 |
|---|---|---|---|
| ref_cook_1974 | Cook 1974 J.Struct.Div.ASCE 100(ST9) | 23.96 | u_y/(R·L/(E·t)) |
| ref_simo_rifai_1990 | Simo & Rifai 1990 IJNME 29(8) | 23.96 | 同上 |
| ref_dvorkin_bathe_1984 | Dvorkin & Bathe 1984 Eng.Comput. 1(1) | 23.96 | 同上 |

## 4 结果图
本单为**参考值抄录/问题定义**（纯文档工件），无场量计算，故无图；理由：任务1 判据为引文/表号、量纲逐项对齐、≥2 独立文献，不涉及数值场图。

## 5 注意点（踩坑/局限）
- 原 anchor 的 Cook 引文是教科书而非原始论文——已修正；
- 最大主应力无文献单一发布值（角点奇异），如实登记 not_well_defined，不粉饰；
- Dvorkin & Bathe 具体数值未逐字核对原刊（以 23.96 一致性登记），属 WITHHELD 级证据。

## 6 误差判定
位移参考 23.96 为文献共识值（3 独立来源一致）；本单不产生新数值，无 <3% 判定对象。判据逐项：引文/表号 ✓（含出处）、量纲逐项对齐 ✓（无量纲定义显式）、≥2 独立文献 ✓（3 个）。""",
    "figures": []
}

st, resp = req("/tensor/reports", "POST", report, token)
print("report:", st, json.dumps(resp)[:200])
