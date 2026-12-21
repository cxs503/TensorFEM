import os
import urllib.request
import json

url = "http://127.0.0.1:8010/api/v1/auth"
data = json.dumps(
    {
        "username": os.environ["OPERATOR_USER"],
        "password": os.environ["OPERATOR_PASS"],
    }
).encode()
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    resp = urllib.request.urlopen(req)
    print(json.loads(resp.read())["access_token"])
except Exception as e:
    print(f"Error: {e}")
