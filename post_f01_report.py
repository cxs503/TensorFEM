#!/usr/bin/env python3
"""Post F01 verification report."""

import json
import os
import urllib.request

# Get token
url = "http://127.0.0.1:8010/api/v1/auth/login"
data = json.dumps(
    {
        "username": os.environ["OPERATOR_USER"],
        "password": os.environ["OPERATOR_PASS"],
    }
).encode()
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
resp = urllib.request.urlopen(req)
token = json.loads(resp.read())["access_token"]

# Read markdown report
with open("docs/m31467/f01_winkler_plate_verification.md") as f:
    markdown = f.read()

# Build report
report = {
    "title": "F01 节点验证：Winkler 弹性地基板连续模型",
    "summary": "独立复算验证 F01 节点（Winkler 弹性地基板）的证据强度。中心挠度最大相对误差 0.37% << 3% 阈值，平衡误差 8.36e-12。证据等级：REAL。",
    "scenario_key": "F01-WINKLER-PLATE",
    "mission_id": 31467,
    "tags": ["F01", "Winkler", "plate", "verification", "REAL", "TensorFEM"],
    "markdown": markdown,
    "figures": [],
}

# Post report
report_url = f"{os.environ['TENSOR_API_BASE']}/tensor/reports"
report_json = json.dumps(report).encode("utf-8")
req = urllib.request.Request(
    report_url,
    data=report_json,
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
)

try:
    with urllib.request.urlopen(req) as response:
        result = json.loads(response.read().decode("utf-8"))
        print(f"Report posted successfully. ID: {result.get('id')}")
except urllib.error.HTTPError as e:
    print(f"HTTP Error: {e.code} - {e.read().decode('utf-8')}")
except Exception as e:
    print(f"Error: {e}")
