import json, os, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

def req(method, path, body=None, tok=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if tok:
        r.add_header("Authorization", "Bearer " + tok)
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except Exception:
            return e.code, None

st, login = req("POST", "/auth/login", {"username": USER, "password": PASS})
assert st == 200, (st, login)
tok = login["access_token"]
open("/tmp/tok.txt", "w").write(tok)
print("LOGIN OK")

out = {}

st, d = req("GET", "/tensor/missions/23052", tok=tok)
out["mission"] = (st, d)

st, d = req("GET", "/tensor/reports?mission_id=23052", tok=tok)
if isinstance(d, dict) and isinstance(d.get("items"), list):
    out["reports_list"] = (st, [ {k: r.get(k) for k in ("id","title","scenario_key","mission_id","created_at")} for r in d["items"] ])
else:
    out["reports_list"] = (st, d)

for p in ["/tensor/benchmark-cases?anchor_slug=ICE-SHOW-RESEARCH-BENCH",
          "/tensor/benchmark_cases?anchor_slug=ICE-SHOW-RESEARCH-BENCH",
          "/tensor/benchmarks?anchor_slug=ICE-SHOW-RESEARCH-BENCH"]:
    st, d = req("GET", p, tok=tok)
    if st == 200:
        out["benchmark_cases"] = (st, d)
        break
    else:
        out.setdefault("benchmark_attempts", []).append((p, st))

print(json.dumps(out, ensure_ascii=False, default=str)[:5000])
