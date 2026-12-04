import json, os, urllib.request

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
pw = os.environ.get("TENSOR_AGENT_PASS", "")

def post(path, payload=None, token=None, full=False):
    url = base + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read().decode()
        return r.status, (b if full else b[:400])

status, body = post("/auth/login", {"username": user, "password": pw}, full=True)
tok = json.loads(body).get("access_token") or json.loads(body).get("token")
if not tok:
    print("NO TOKEN:", body[:200])
    raise SystemExit(1)
print("login ok")

status, body = post("/tensor/reports", json.load(open("/tmp/report_m30091.json")), tok)
print("report post status:", status)
print(body)
