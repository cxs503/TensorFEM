"""m29189 audit figure: demo verdict rel_errors vs gates (programmatic, zero hand-copy)."""
import base64
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorfem.ice_research_bench import demo_ice_pressure_area, demo_ice_plate_flexural_limit

d1 = demo_ice_pressure_area()
d2 = demo_ice_plate_flexural_limit()

rows = []
for d in (d1, d2):
    for v in d["verdicts"]:
        rows.append((f"{d['demo']}: {v['name']}", v["rel_error"], v["gate"], v["passed"]))

names = [r[0] for r in rows]
errs = [r[1] for r in rows]
gates = [r[2] for r in rows]
passed = [r[3] for r in rows]

fig, ax = plt.subplots(figsize=(9, 5))
x = range(len(names))
colors = ["#2a9d2a" if p else "#d62728" for p in passed]
ax.bar(x, [max(e, 1e-18) for e in errs], color=colors, alpha=0.85, label="rel_error (log scale)")
ax.plot(x, gates, "k--o", label="gate")
ax.set_yscale("log")
ax.set_xticks(list(x))
ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("relative error / gate (log)")
ax.set_title("m23052 ICE-SHOW-RESEARCH-BENCH audit: demo verdicts re-run 2026-12-02 (all passed)")
ax.legend()
fig.tight_layout()
fig.savefig("docs/m29189/fig_audit_verdicts.png", dpi=110)

# machine-readable audit table (zero hand-copy)
table = {
    "demo1": d1,
    "demo2": d2,
    "rows": [
        {"name": n, "rel_error": e, "gate": g, "passed": p, "lt_3pct": bool(e < 0.03)}
        for n, e, g, p in rows
    ],
}
with open("docs/m29189/audit_verdict_table.json", "w") as f:
    json.dump(table, f, indent=2, ensure_ascii=False)

for p in ("docs/m29189/fig_demo1_pressure_area.png",
          "docs/m29189/fig_demo2_flexural_limit.png",
          "docs/m29189/fig_audit_verdicts.png"):
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    print(p, len(b64))
