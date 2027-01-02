import json, os, sys, urllib.request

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

def login(user, pw):
    s, d = req("POST", "/auth/login", {"username": user, "password": pw})
    if s == 200 and d and "access_token" in d:
        return d["access_token"]
    return None

def main():
    tok = None
    for u, p in [("eco_admin", "EcoTest!2026pass"),
                 (os.environ.get("TENSOR_AGENT_USER", ""), os.environ.get("TENSOR_AGENT_PASS", ""))]:
        if u:
            tok = login(u, p)
            if tok:
                break
    if not tok:
        print("NO_TOKEN")
        return
    s, d = req("GET", "/tensor/missions/38128", token=tok)
    print("MISSION 38128:", s)
    print(json.dumps(d, ensure_ascii=False, indent=1)[:3000])

main()
