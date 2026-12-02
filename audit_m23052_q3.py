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
st, d = req("GET", "/openapi.json")
if st == 200 and isinstance(d, dict):
    paths = [p for p in d.get("paths", {}) if "bench" in p.lower() or "report" in p.lower()]
    out["paths"] = paths
else:
    out["openapi"] = (st, str(d)[:200])

# broader report search
st, d = req("GET", "/tensor/reports?limit=100")
if isinstance(d, dict) and isinstance(d.get("items"), list):
    hits = [ (r.get("id"), r.get("mission_id"), r.get("title")) for r in d["items"]
             if r.get("mission_id") == 23052 or "ICE-SHOW" in str(r.get("title","")) or "ice_research" in str(r.get("title","")).lower() ]
    out["report_hits"] = hits
    out["total_reports_page"] = len(d["items"])
print(json.dumps(out, ensure_ascii=False, default=str)[:3000])
