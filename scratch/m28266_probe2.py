import json, os, urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")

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
    except Exception as e:
        return None, str(e)

st, body = req("POST", "/auth/login", {"username": os.environ.get("TENSOR_AGENT_USER", "eco_admin"), "password": os.environ.get("TENSOR_AGENT_PASS", "")})
token = body.get("access_token") or body.get("token")

# find research plan endpoints
for path in ["/tensor/research_plans", "/tensor/research_plans?limit=500", "/tensor/feature_ledger", "/tensor/features?limit=1000", "/tensor/campaigns?limit=300", "/tensor/campaign_plans"]:
    st, body = req("GET", path, token=token)
    print("==", path, st, str(body)[:120] if st != 200 else "")
    if st == 200:
        s = json.dumps(body)
        idx = s.lower().find("cook")
        if idx >= 0:
            print("cook hit:", s[max(0, idx-300):idx+3000])
        else:
            print("no cook hit; len", len(s))
