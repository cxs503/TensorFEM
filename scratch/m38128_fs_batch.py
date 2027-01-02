#!/usr/bin/env python3
"""m38128 full-suite local batch runner (stateful, one batch per invocation).

Local foreground gate = 120 s, so each batch runs with a 110 s timeout.
State in /tmp/m38128_fs_state.json.  A timed-out batch is retried with a
halved batch size (slow files eventually run alone); size grows back on
success.  Exit 3 = all files done.
"""
import json
import os
import re
import subprocess
import sys

ROOT = "/root/tp-agent/work/m38128"
STATE = "/tmp/m38128_fs_state.json"

st = {"done": [], "failed": {}, "n": 20}
if os.path.exists(STATE):
    st = json.load(open(STATE))

allf = sorted(
    "tests/" + f for f in os.listdir(os.path.join(ROOT, "tests"))
    if f.startswith("test_") and f.endswith(".py")
)
done = set(st["done"])
todo = [f for f in allf if f not in done]
if not todo:
    print("ALL_DONE total=%d failed_files=%d" % (len(allf), len(st["failed"])))
    sys.exit(3)

n = max(1, min(st.get("n", 20), len(todo)))
batch = todo[:n]
try:
    r = subprocess.run(
        [sys.executable, "-m", "pytest"] + batch +
        ["-q", "--no-header", "-p", "no:cacheprovider", "--tb=no", "-rf"],
        cwd=ROOT, capture_output=True, text=True, timeout=110)
    out = (r.stdout or "") + (r.stderr or "")
    rc = r.returncode
except subprocess.TimeoutExpired as e:
    out = ((e.stdout or b"").decode("utf-8", "replace")
           if isinstance(e.stdout, bytes) else (e.stdout or ""))
    rc = 124
if rc == 124:
    st["n"] = max(1, n // 2)
    json.dump(st, open(STATE, "w"))
    print("TIMEOUT n=%d -> n=%d head=%s"
          % (n, st["n"], batch[0].split("/")[-1][:40]))
    sys.exit(0)

fails = re.findall(r"^FAILED\s+(\S+)", out, re.M)
st["done"] += batch
st["n"] = min(20, n + 2)
for fl in fails:
    f = fl.split("::")[0]
    st["failed"].setdefault(f, []).append(fl)
tail = out.strip().splitlines()[-1] if out.strip() else "?"
json.dump(st, open(STATE, "w"))
print("n=%d rc=%d fails=%d | %s | done=%d/%d"
      % (n, rc, len(fails), tail[:90], len(st["done"]), len(allf)))
