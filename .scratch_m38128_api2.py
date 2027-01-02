import json, os, urllib.request

BASE = "http://127.0.0.1:8010/api/v1"

def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except Exception:
            return e.code, None

s, d = req("POST", "/auth/login", {"username": "eco_admin", "password": "EcoTest!2026pass"})
tok = d.get("access_token", "") if s == 200 else ""
print("login:", s, "tok_len", len(tok))

for mid in (38127, 38128):
    s, d = req("GET", f"/tensor/missions/{mid}", token=tok)
    if s == 200:
        print(f"--- mission {mid}: status={d['status']}")
        print("    result:", json.dumps(d.get("result") or {}, ensure_ascii=False)[:600])
    else:
        print(f"--- mission {mid}: {s} {d}")
