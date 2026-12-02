#!/usr/bin/env python3
"""Generate figures for FEM-ICE-PLATE-FLEXURAL benchmark."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Load results
with open("benchmarks/FEM-ICE-PLATE-FLEXURAL/results.json") as f:
    results = json.load(f)

# Load verdict
with open("benchmarks/FEM-ICE-PLATE-FLEXURAL/verdict.json") as f:
    verdict = json.load(f)

# Figure 1: Convergence of P_f
cells = [r["cells"] for r in results]
P_fem = [r["P_fem"] for r in results]
P_ref = verdict["ref"]["first_crack_load_Pf"]
rel_errors = [r["rel_error"] for r in results]

fig, ax1 = plt.subplots(figsize=(8, 6))

ax1.semilogx(cells, P_fem, 'o-', label='P_f (FEM)', color='blue')
ax1.axhline(P_ref, color='red', linestyle='--', label=f'P_f (Ref) = {P_ref:.1f} N')
ax1.set_xlabel('Cells per side (log scale)')
ax1.set_ylabel('First-crack load P_f (N)', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.semilogx(cells, rel_errors, 's-', label='Rel. Error', color='green')
ax2.axhline(verdict["tolerance"]["rel_tol"], color='orange', linestyle=':', label=f'Tolerance ({verdict["tolerance"]["rel_tol"]*100:.0f}%)')
ax2.set_ylabel('Relative Error', color='green')
ax2.tick_params(axis='y', labelcolor='green')

fig.suptitle('FEM-ICE-PLATE-FLEXURAL: Convergence of First-Crack Load')
fig.legend(loc='upper left')
plt.tight_layout()
plt.savefig('benchmarks/FEM-ICE-PLATE-FLEXURAL/fig_convergence.png', dpi=150)
plt.close()

print("Figure saved: benchmarks/FEM-ICE-PLATE-FLEXURAL/fig_convergence.png")
