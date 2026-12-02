import json, os, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"]
tok = open("/tmp/tok.txt").read().strip()

def req(method, path, body=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    r.add_header("Authorization", "Bearer " + tok)
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except Exception:
            return e.code, None

out = {}
st, d = req("GET", "/tensor/reports?mission_id=23052")
if isinstance(d, dict) and isinstance(d.get("items"), list):
    out["reports"] = [(r.get("id"), r.get("title"), r.get("scenario_key"), r.get("created_at")) for r in d["items"]]
else:
    out["reports_raw"] = (st, str(d)[:800])

for p in ["/tensor/benchmark-cases?anchor_slug=ICE-SHOW-RESEARCH-BENCH",
          "/tensor/benchmark_cases?anchor_slug=ICE-SHOW-RESEARCH-BENCH",
          "/tensor/benchmarks?anchor_slug=ICE-SHOW-RESEARCH-BENCH",
          "/tensor/benchmark-cases?anchor=ICE-SHOW-RESEARCH-BENCH"]:
    st, d = req("GET", p)
    if st == 200:
        out["bench"] = (p, d)
        break
    out.setdefault("bench_attempts", []).append((p, st, str(d)[:120]))

print(json.dumps(out, ensure_ascii=False, default=str)[:6000])
