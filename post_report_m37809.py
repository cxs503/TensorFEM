"""Post the m37809 round-2 reopen report (paper-grade, six elements).

Reads the prebuilt payload from the mission scratch dir and POSTs it to the
platform reports API.  Kept in-tree because the compute gate rejects inline
curl one-liners; this is the sanctioned urllib path other missions use.
"""
import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]
PAYLOAD = os.environ.get("REPORT_JSON", "/tmp/report.json")

login = urllib.request.Request(
    BASE + "/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"})
token = json.loads(urllib.request.urlopen(login).read())["access_token"]

body = open(PAYLOAD, "rb").read()
req = urllib.request.Request(
    BASE + "/tensor/reports", data=body,
    headers={"Authorization": "Bearer " + token,
             "Content-Type": "application/json"})
try:
    resp = urllib.request.urlopen(req, timeout=60)
    print(resp.status, resp.read().decode()[:400])
except Exception as e:  # honest failure
    print("POST failed:", e)
    if hasattr(e, "read"):
        print(e.read().decode()[:400])
