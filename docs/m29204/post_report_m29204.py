#!/usr/bin/env python3
"""Publish the m29204 board-audit report to the TensorPlatform report store.

Credentials are read from /root/tp-agent/agent.env and are never printed.
Usage: python3 docs/m29204/post_report_m29204.py
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ENV = {}
for line in Path("/root/tp-agent/agent.env").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        ENV[k] = v

BASE = ENV["TENSOR_API_BASE"]
REPO = Path(__file__).resolve().parents[2]
PAYLOAD = REPO / "docs" / "m29204" / "report_payload_m18523.json"


def api(method: str, path: str, body: dict | None = None, token: str | None = None):
    req = urllib.request.Request(BASE + path, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(req, data=data, timeout=180) as r:
        return r.status, json.loads(r.read() or b"{}")


def main() -> int:
    status, data = api("POST", "/auth/login",
                       {"username": ENV["TENSOR_AGENT_USER"], "password": ENV["TENSOR_AGENT_PASS"]})
    token = data.get("access_token", "")
    print("login status", status, "token_len", len(token))
    if not token:
        print("login failed:", str(data)[:200])
        return 1
    payload = json.loads(PAYLOAD.read_text(encoding="utf-8"))
    print("payload bytes", PAYLOAD.stat().st_size)
    status, data = api("POST", "/tensor/reports", payload, token)
    print("post status", status)
    print(json.dumps(data, ensure_ascii=False)[:800])
    (REPO / "docs" / "m29204" / "report_post_response_m29204.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
