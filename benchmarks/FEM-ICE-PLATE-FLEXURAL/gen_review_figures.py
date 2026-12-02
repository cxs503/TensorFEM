#!/usr/bin/env python3
"""Independent-review figures for FEM-ICE-PLATE-FLEXURAL (m28982).

Two panels:
  (a) Mesh convergence of the FE first-crack load P_f, with the Nevel/Westergaard
      reference and the exact Kelvin reference as horizontal lines.
  (b) Three-way comparison (FE finest / Nevel closed form / exact Kelvin) of the
      first-crack load and of m_hat, showing the FE sits on the exact line and the
      1.77% gap is the Nevel reference's own approximation error at a/l=0.5.
"""
import json
import base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open("benchmarks/FEM-ICE-PLATE-FLEXURAL/results.json"))
conv = [(r["cells"], r["P_fem"]) for r in D]
P_nevel = 66458.98765076486
P_exact = 65273.82985979799
P_fem = conv[-1][1]
mhat_nevel = 0.1354218641923057
mhat_exact = 0.13788067927577022
mhat_fem = 0.13785911853252794

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

# (a) convergence
cells = [c for c, _ in conv]
Pf = [p for _, p in conv]
ax1.plot(cells, [p / 1e3 for p in Pf], "o-", color="tab:blue", lw=2,
         label="FEM (quarter model, MITC4)")
ax1.axhline(P_nevel / 1e3, color="tab:red", ls="--", lw=1.4,
            label=f"Nevel/Westergaard ref  {P_nevel/1e3:.2f} kN")
ax1.axhline(P_exact / 1e3, color="tab:green", ls=":", lw=1.8,
            label=f"exact Kelvin  {P_exact/1e3:.2f} kN")
ax1.set_xlabel("elements per side (quarter model)")
ax1.set_ylabel("first-crack load  $P_f$  [kN]")
ax1.set_title("(a) Mesh convergence of $P_f$  (a/l = 0.5)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)
for c, p in conv:
    ax1.annotate(f"{p/1e3:.1f}", (c, p / 1e3), textcoords="offset points",
                 xytext=(0, 8), ha="center", fontsize=7)

# (b) three-way comparison
import numpy as np
labels = ["$P_f$ [kN]", "$\\hat m$ [N.m/N]"]
fe = [P_fem / 1e3, mhat_fem]
ne = [P_nevel / 1e3, mhat_nevel]
ex = [P_exact / 1e3, mhat_exact]
x = np.arange(2)
w = 0.26
ax2.bar(x - w, fe, w, label="FEM (160 cells)", color="tab:blue")
ax2.bar(x, ne, w, label="Nevel closed form", color="tab:red")
ax2.bar(x + w, ex, w, label="exact Kelvin", color="tab:green")
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_title("(b) FE vs Nevel ref vs exact Kelvin")
ax2.grid(alpha=0.3, axis="y")
ax2.legend(fontsize=8)
for i, (f, n, e) in enumerate(zip(fe, ne, ex)):
    ax2.annotate(f"{f:.4g}", (i - w, f), textcoords="offset points",
                 xytext=(0, 3), ha="center", fontsize=7)
    ax2.annotate(f"{n:.4g}", (i, n), textcoords="offset points",
                 xytext=(0, 3), ha="center", fontsize=7)
    ax2.annotate(f"{e:.4g}", (i + w, e), textcoords="offset points",
                 xytext=(0, 3), ha="center", fontsize=7)

fig.suptitle("FEM-ICE-PLATE-FLEXURAL independent review (m28982): "
             "FE $P_f$=65.28 kN is +0.016% vs exact Kelvin; the 1.77% gap is the "
             "Nevel reference's own a/l=0.5 error", fontsize=9)
fig.tight_layout(rect=[0, 0, 1, 0.94])
path = "benchmarks/FEM-ICE-PLATE-FLEXURAL/fig_review.png"
fig.savefig(path, dpi=140)
plt.close(fig)
b64 = base64.b64encode(open(path, "rb").read()).decode()
json.dump({"path": path, "b64_len": len(b64)}, open("/tmp/fig_review_meta.json", "w"))
print("wrote", path, "b64_len", len(b64))
