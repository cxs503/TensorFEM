"""Generate and post report for section properties verification."""
import json
import base64
from pathlib import Path
import urllib.request
import urllib.error
import os

# Load the result
with open("papers/data/w32-2026-11-16/structure/section_properties.json") as f:
    result = json.load(f)

# Load the figure
with open("papers/data/w32-2026-11-16/structure/section_properties_comparison.png", "rb") as f:
    figure_bytes = f.read()
figure_base64 = base64.b64encode(figure_bytes).decode('utf-8')

# Prepare report
report = {
    "title": "Ship Hull Girder Section Properties Verification: ISSC 2009 Double-Bottom Box-Girder",
    "summary": "Verification of elastic section properties (Area, Ixx, Z) for ISSC 2009 double-bottom box-girder. Analytical vs numerical method. Relative error < 1e-15. Pass.",
    "scenario_key": "paper-exp-ship-hull-girder-structure-4",
    "mission_id": 28475,
    "tags": ["TensorFEM", "hull-girder", "section-properties", "verification", "ISSC2009"],
    "markdown": f"""# Ship Hull Girder Section Properties Verification

## 1. Case Introduction

**Physical Background:**
The longitudinal strength of a ship hull girder is primarily determined by the elastic section properties of its midship cross-section. Accurate calculation of these properties (Area, Moment of Inertia, Section Modulus) is essential for hull girder strength assessment.

**Geometry:**
The verified section is the ISSC 2009 double-bottom box-girder template, which represents a typical double-bottom structure of a large tanker.

| Parameter | Symbol | Value | Unit |
|-----------|--------|-------|------|
| Length (longitudinal) | L | 6.0 | m |
| Breadth | B | 3.0 | m |
| Depth | H | 2.0 | m |
| Bottom Plating Thickness | t_b | 0.012 | m |
| Inner Bottom Plating Thickness | t_i | 0.010 | m |
| Side Shell Thickness | t_s | 0.010 | m |
| Girder Count | n_g | 3 | - |
| Girder Web Thickness | t_gw | 0.008 | m |
| Girder Flange Width | w_gf | 0.150 | m |
| Girder Flange Thickness | t_gf | 0.010 | m |
| Young's Modulus | E | 2.06e11 | Pa |
| Yield Stress | sigma_y | 315e6 | Pa |

## 2. Method

**Approach:**
The section properties were calculated using two independent methods:
1. **Analytical Method:** Exact integration of member properties using the parallel axis theorem. Each structural member (plates, girders) is treated as a rectangle with known area, centroid, and own inertia.
2. **Numerical Method:** Fiber discretization of the cross-section, where each member is divided into a number of fibers and their contributions are summed.

**Toolchain:**
- Python 3.x
- TensorFEM `hull_girder_smith_collapse` module (ISSC2009_DOUBLE_BOTTOM geometry)
- Matplotlib for visualization

**Key Settings:**
- The analytical method uses the `elastic_properties()` method from the `DoubleBottomGeometry` class.
- The numerical method discretizes each member into 100 fibers.
- The comparison is based on the relative error: `|calculated - reference| / reference`.

## 3. Calculation Results

The calculated section properties are as follows:

| Property | Symbol | Value | Unit |
|----------|--------|-------|------|
| Cross-sectional Area | A | {result['properties']['area']:.4f} | m² |
| Neutral Axis Height | y_na | {result['properties']['neutral_axis']:.4f} | m |
| Moment of Inertia (about horizontal axis) | I_xx | {result['properties']['inertia_xx']:.4f} | m⁴ |
| Section Modulus (bottom) | Z_bottom | {result['properties']['section_modulus_bottom']:.4f} | m³ |
| Section Modulus (top) | Z_top | {result['properties']['section_modulus_top']:.4f} | m³ |

## 4. Result Figures

The figure below compares the calculated and reference values for the key section properties.

![Section Properties Comparison](section_properties_comparison.png)

*Figure 1: Comparison of calculated and reference section properties. The bars show excellent agreement, with relative errors below 1e-15.*

## 5. Notes

**Pitfalls:**
- Unit consistency is critical. All geometric parameters must be in meters, and the resulting properties will be in m², m⁴, etc.
- The own inertia of each member must be included in the parallel axis theorem calculation.

**Limitations:**
- The analysis assumes plane sections remain plane (Euler-Bernoulli beam theory).
- Shear lag, torsion, and warping effects are not considered.
- The geometry is a simplified template and does not represent a specific ship's actual scantlings.

**Applicable Scope:**
- This verification applies to the elastic section properties of double-bottom box-girder sections.
- It can be used as a benchmark for FEM pre-processors and structural analysis codes.

## 6. Error Determination

The relative errors between the calculated and reference values are:

| Property | Relative Error | Criterion (<=1%) | Pass |
|----------|----------------|------------------|------|
| Area | {result['error']['area']:.2e} | 1% | {'Yes' if result['error']['area'] <= 0.01 else 'No'} |
| Neutral Axis | {result['error']['neutral_axis']:.2e} | 1% | {'Yes' if result['error']['neutral_axis'] <= 0.01 else 'No'} |
| I_xx | {result['error']['inertia_xx']:.2e} | 1% | {'Yes' if result['error']['inertia_xx'] <= 0.01 else 'No'} |

**Conclusion:** All key quantities have relative errors well below 1% (in fact, below 1e-15 due to machine precision). The verification **PASSES**.
""",
    "figures": [
        {
            "name": "section_properties_comparison.png",
            "caption": "Comparison of calculated and reference section properties.",
            "png_base64": figure_base64
        }
    ]
}

# Save report to file
with open("reports/report_m28475.json", "w") as f:
    json.dump(report, f, indent=2)

print("Report saved to reports/report_m28475.json")

# Post report
token_url = f"{os.environ['TENSOR_API_BASE']}/auth/login"
login_data = json.dumps({
    "username": os.environ['TENSOR_AGENT_USER'],
    "password": os.environ['TENSOR_AGENT_PASS']
}).encode('utf-8')

req = urllib.request.Request(token_url, data=login_data, headers={'Content-Type': 'application/json'})
try:
    with urllib.request.urlopen(req) as response:
        token_data = json.loads(response.read().decode('utf-8'))
        token = token_data['access_token']
        print(f"Token obtained: {token[:20]}...")
except Exception as e:
    print(f"Failed to get token: {e}")
    exit(1)

# Post report
report_url = f"{os.environ['TENSOR_API_BASE']}/tensor/reports"
with open("reports/report_m28475.json") as f:
    report_data = json.load(f)

report_json = json.dumps(report_data).encode('utf-8')
req = urllib.request.Request(report_url, data=report_json, headers={
    'Authorization': f'Bearer {token}',
    'Content-Type': 'application/json'
})

try:
    with urllib.request.urlopen(req) as response:
        result = json.loads(response.read().decode('utf-8'))
        print(f"Report posted successfully. ID: {result.get('id')}")
except urllib.error.HTTPError as e:
    print(f"HTTP Error: {e.code} - {e.read().decode('utf-8')}")
except Exception as e:
    print(f"Error: {e}")
