import base64
import json
import os
import urllib.request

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

md = open("docs/m30117/audit_report.md").read()

fig_path = "artifacts/FEM-PLATE-BUCKLE-CLAMPED/mode_and_convergence.png"
fig_b64 = None
if os.path.exists(fig_path):
    with open(fig_path, "rb") as f:
        fig_b64 = base64.b64encode(f.read()).decode()
    print("figure size KB:", len(fig_b64) // 1024)

report = {
    "title": "PASS — Independent Review R3: Clamped Square Plate Uniaxial Buckling (FEM-PLATE-BUCKLE-CLAMPED)",
    "summary": "Independent re-run confirms k_got=10.2795 (BFS C1 Hermite 24x24) vs verified reference k=10.0742 (rel_err 2.04% <= 5%). The proposed 5.907 is confirmed as a transcription defect: three independent discretisations (beam-mode Ritz 10.0802, polynomial Ritz 10.0742, anchor-register bracket [10.0723,10.0740]) agree on k~10.07 and none reproduces 5.907. Reference correction is legitimate (documented, tolerance unchanged, got not hard-coded). Verdict: PASS.",
    "scenario_key": "BENCH-FEM-PLATE-BUCKLE-CLAMPED",
    "mission_id": 30117,
    "tags": ["benchmark", "independent-review", "plate-buckling", "clamped", "TensorFEM", "R3"],
    "markdown": md,
    "figures": [
        {
            "name": "mode_and_convergence.png",
            "caption": "Critical mode field (|w|, k=10.2795) and mesh convergence ladder for the clamped square plate (BFS C1 Hermite FEM); verified reference 10.0742, proposed (defective) 5.907, SSSS anchor 4.0.",
            "png_base64": fig_b64,
        }
    ],
}

status, body = post("/tensor/reports", report, tok)
print("report post status:", status)
print(body)
