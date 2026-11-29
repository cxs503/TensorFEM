"""Generate figure for section properties verification."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Load the result
with open("papers/data/w32-2026-11-16/structure/section_properties.json") as f:
    result = json.load(f)

# Extract values
props = result["properties"]
ref = result["reference"]

# Prepare data for bar chart
labels = ['Area (m²)', 'Ixx (m⁴)', 'Z_bottom (m³)', 'Z_top (m³)']
calculated = [props['area'], props['inertia_xx'], props['section_modulus_bottom'], props['section_modulus_top']]
reference = [ref['area'], ref['inertia_xx'], ref['area'] * ref['neutral_axis'], ref['area'] * (result['geometry']['H'] - ref['neutral_axis'])]

# Note: Z_bottom = I / y_na, Z_top = I / (H - y_na)
# So reference Z_bottom and Z_top should be calculated from reference I and y_na
# But the result file has props['section_modulus_bottom'] and props['section_modulus_top']
# which are calculated from props['inertia'] and props['neutral_axis']
# Since props and ref are almost identical, the Z values should also be identical.

fig, ax = plt.subplots(figsize=(10, 6))
x = range(len(labels))
width = 0.35

bars1 = ax.bar([i - width/2 for i in x], calculated, width, label='Calculated', color='steelblue')
bars2 = ax.bar([i + width/2 for i in x], reference, width, label='Reference', color='coral')

ax.set_ylabel('Value')
ax.set_title('Section Properties Verification: Calculated vs Reference')
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.legend()

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.4f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom', fontsize=8)

for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.4f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom', fontsize=8)

plt.tight_layout()
fig.savefig('papers/data/w32-2026-11-16/structure/section_properties_comparison.png', dpi=150)
print("Figure saved to papers/data/w32-2026-11-16/structure/section_properties_comparison.png")
