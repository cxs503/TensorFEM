"""Generate figures for the composite laminate Navier benchmark."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load data
with open(os.path.join(ARTIFACTS_DIR, "case_matrix.csv"), 'r') as f:
    import csv
    reader = csv.DictReader(f)
    data = list(reader)

# Load grid convergence
with open(os.path.join(ARTIFACTS_DIR, "grid_convergence.json"), 'r') as f:
    gci_data = json.load(f)

# Plot 1: Deflection convergence for each layup
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
layups = ["0/90", "+/-45", "QI"]
colors = ['b', 'g', 'r']

for idx, layup in enumerate(layups):
    ax = axes[idx]
    for t_a in [0.01, 0.1, 0.5]:
        subset = [d for d in data if d['layup'] == layup and float(d['t_a']) == t_a]
        meshes = [int(d['mesh']) for d in subset]
        errors = [float(d['rel_error_pct']) for d in subset]
        ax.plot(meshes, errors, 'o-', label=f't/a={t_a}', color=colors[[0.01, 0.1, 0.5].index(t_a)])
    ax.set_xlabel('Mesh size (N x N)')
    ax.set_ylabel('Relative error (%)')
    ax.set_title(f'Layup: {layup}')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "deflection_convergence.png"), dpi=150)
plt.close()

# Plot 2: Error vs t/a for finest mesh
fig, ax = plt.subplots(figsize=(10, 6))
for idx, layup in enumerate(layups):
    errors = []
    t_as = []
    for t_a in [0.01, 0.1, 0.5]:
        subset = [d for d in data if d['layup'] == layup and float(d['t_a']) == t_a]
        if subset:
            errors.append(float(subset[-1]['rel_error_pct']))
            t_as.append(t_a)
    ax.plot(t_as, errors, 'o-', label=layup, color=colors[idx])
ax.set_xlabel('Thickness-to-span ratio (t/a)')
ax.set_ylabel('Relative error (%)')
ax.set_title('Deflection error vs t/a (finest mesh)')
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "error_vs_t_a.png"), dpi=150)
plt.close()

print(f"Figures saved to {FIGURES_DIR}")
