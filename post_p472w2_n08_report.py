#!/usr/bin/env python3
"""Post the P472W2-N08 report to the tensor platform."""
import json
import os
import urllib.request

API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# Login
data = json.dumps({"username": USER, "password": PASS}).encode()
req = urllib.request.Request(
    f"{API}/auth/login", data=data, headers={"Content-Type": "application/json"}
)
token = json.loads(urllib.request.urlopen(req).read())["access_token"]

# Post report
with open("/root/tp-agent/work/m34349/report_p472w2_n08.json", "rb") as f:
    report = f.read()
req = urllib.request.Request(
    f"{API}/tensor/reports", data=report,
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
)
resp = urllib.request.urlopen(req)
print("posted:", resp.read()[:300])
