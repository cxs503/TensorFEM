#!/usr/bin/env python3
"""交差审计 m17081 取证 v2"""
import json, os, urllib.request, urllib.error

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
tok = open("/tmp/tok.txt").read().strip()

def req(method, path, body=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    r.add_header("Authorization", "Bearer " + tok)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")

st, d = req("GET", "/tensor/missions/17081")
print("mission status:", st)
if st == 200:
    m = d.get("data", d)
    print("keys:", list(m.keys()))
    for k in ("id", "title", "goal", "status", "repo", "branch", "result"):
        v = m.get(k)
        s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
        print(f"--- {k} ---")
        print(s[:5000])
    open("/tmp/m17081_mission.json", "w").write(json.dumps(m, ensure_ascii=False, indent=1))
else:
    print(json.dumps(d, ensure_ascii=False)[:2000])

# 找 benchmark 端点
for p in ["/tensor/benchmarks?anchor_slug=H1-BROKEN-ICE-DEM",
          "/tensor/benchmark_cases?anchor_slug=H1-BROKEN-ICE-DEM",
          "/tensor/benchmarks/cases?anchor_slug=H1-BROKEN-ICE-DEM"]:
    st2, d2 = req("GET", p)
    print("probe", p, "->", st2, json.dumps(d2, ensure_ascii=False)[:300])
