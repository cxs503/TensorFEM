#!/usr/bin/env python3
"""m29637 board-audit helper: fetch m22319 mission result + benchmark cases + reports."""
import json
import os
import sys
import urllib.request

BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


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
        print("LOGIN_FAIL", st, str(d)[:300])
        sys.exit(1)
    token = d.get("access_token") or d.get("token")
    with open("/tmp/m29637_token", "w") as f:
        f.write(token)
    print("LOGIN_OK")

    st, d = req("GET", "/tensor/missions/22319", token=token)
    print("MISSION_STATUS", st)
    with open("/tmp/m22319_mission.json", "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("MISSION_KEYS", list(d.keys()) if isinstance(d, dict) else type(d))

    st, d = req("GET", "/tensor/missions/22319/result", token=token)
    print("RESULT_STATUS", st)
    with open("/tmp/m22319_result.json", "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("RESULT_PREVIEW", json.dumps(d, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
