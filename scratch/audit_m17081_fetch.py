#!/usr/bin/env python3
"""交差审计 m17081 (H1-BROKEN-ICE-DEM) 取证脚本"""
import json, os, urllib.request, urllib.error

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")

def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")

def main():
    st, d = req("POST", "/auth/login", {"username": USER, "password": PASS})
    if st != 200:
        print("LOGIN FAIL", st, d)
        return
    tok = d.get("access_token", "")
    open("/tmp/tok.txt", "w").write(tok)
    print("login ok, token len", len(tok))

    # 1) mission m17081
    st, d = req("GET", "/tensor/missions/m17081", token=tok)
    print("mission status:", st)
    if st == 200:
        m = d.get("data", d)
        keep = {k: m.get(k) for k in ("id", "mission_id", "title", "goal", "status", "result", "repo", "branch", "created_at", "updated_at") if k in m}
        print(json.dumps(keep, ensure_ascii=False, indent=1)[:6000])
        open("/tmp/m17081_mission.json", "w").write(json.dumps(m, ensure_ascii=False, indent=1))
    else:
        print(d)

    # 2) benchmark cases for anchor
    st, d = req("GET", "/tensor/benchmark-cases?anchor_slug=H1-BROKEN-ICE-DEM", token=tok)
    print("bench status:", st)
    if st == 200:
        print(json.dumps(d, ensure_ascii=False, indent=1)[:4000])
        open("/tmp/m17081_bench.json", "w").write(json.dumps(d, ensure_ascii=False, indent=1))
    else:
        print(d)

if __name__ == "__main__":
    main()
