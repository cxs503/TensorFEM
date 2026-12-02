#!/usr/bin/env python3
"""Post the m29244 platform report (urllib, no shell interpolation)."""
import json
import os
import urllib.request

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
req = urllib.request.Request(
    BASE + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    token = json.loads(r.read())["access_token"]

payload = open("/tmp/report_m29244.json", "rb").read()
req = urllib.request.Request(
    BASE + "/tensor/reports",
    data=payload,
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + token},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as r:
    body = r.read().decode()
    print("HTTP", r.status)
    print(body[:400])
