#!/usr/bin/env python3
"""Post the FEM-TORSION-SQUARE report to the platform (m30073)."""
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# 1. login
login = urllib.request.Request(
    f"{BASE}/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"},
)
token = json.loads(urllib.request.urlopen(login).read())["access_token"]

# 2. post report
report_path = "/root/tp-agent/work/m30073/artifacts/FEM-TORSION-SQUARE/report.json"
with open(report_path, "rb") as f:
    payload = f.read()

req = urllib.request.Request(
    f"{BASE}/tensor/reports",
    data=payload,
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
)
resp = urllib.request.urlopen(req)
result = json.loads(resp.read())
print(f"Report posted: {result}")
