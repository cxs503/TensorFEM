# NGO-05 | Steady drag on symmetric sections from external coordinates

The CPU benchmark uses the existing TensorFEM C-grid, Q2/Q1 incompressible
equations, Newton solver, discrete adjoint and support reactions. Only
coordinates and optional section derivatives enter through a CSV. No flow
fields, model evaluation or force data from the geometry producer are used.

Require a header beginning with `x,y`, then at least three finite rows in
unit-chord coordinates. Use strictly increasing stations from 0 to 1 and
positive half-heights between two zeros. Each requested auxiliary column is
a derivative of half-height at fixed stations, zero at both tips. The example
interpolates linearly in sqrt(x) and fits a quadratic wall. It reports the
CSV trapezoidal area and the actual Q2 area separately. It does not enforce
equality of those two approximations.

## Reproduction

Install TensorFEM with the flow extra. Run from its repository root.
Use a separate checkout of [TensorCAD](https://github.com/cxs503/TensorCAD/tree/e8f70b3cb99af8466a0b802a398f1c5b1936191f)
with the neural extra to reproduce the optional input generator. An existing
CSV alone suffices for the FEM command. The exact CSV and weight hashes
are in [cpu.json](cpu.json). Retraining in a different runtime may
produce different hashes. Verify them before comparing values.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src
CAD=../TensorCAD
case_dir=$(mktemp -d)
PYTHONPATH="$CAD" python "$CAD/benchmarks/neural_airfoil/run.py" --output "$case_dir/model"

section () {
  PYTHONPATH="$CAD" python "$CAD/benchmarks/neural_airfoil/section.py" \
    --weights "$case_dir/model/weights.safetensors" --output "$case_dir/$1.csv" --t "$2" --z "$3"
}
section base 0.12 0
section plus 0.12 0.65
section minus 0.12 -0.65
section candidate 0.14 0.65
for name in base plus minus candidate; do
  python benchmarks/symmetric_airfoil.py "$case_dir/$name.csv" \
    --levels 1 2 3 4 --tangents dydz dydt --check
  python benchmarks/symmetric_airfoil.py "$case_dir/$name.csv" --extent 4 --levels 3 4
done

section dtp 0.12001 0
section dtm 0.11999 0
section dzp 0.12 0.00001
section dzm 0.12 -0.00001
for name in dtp dtm dzp dzm; do
  python benchmarks/symmetric_airfoil.py "$case_dir/$name.csv" --levels 2
done
```

The baseline, endpoints and candidate used 1025 cosine-spaced stations and a common
projected area of 0.08172488439806427 to roundoff. The geometry generator combines
a trained interior field with analytic tip closures and an area-normalized
redistribution proportional to exp(z (2x-1)). Thickness state t is 0.12
for the three controls. The candidate selected by the separate LBM screen uses
t = 0.14 and z = 0.65. The regenerated CSVs matched the supplied input bytes.

## Local CPU evidence

For Re 40, zero angle, unit chord and inflow, no-slip section, slip outer walls
and a natural exit in the box [-2,5] by [-2,2], the measured drag was

| Q2 elements | z = -0.65 | z = 0 | z = +0.65 |
| ---: | ---: | ---: | ---: |
| 120 | 0.80788313 | 0.79042083 | 0.78357489 |
| 480 | 0.80403958 | 0.78754320 | 0.78150553 |
| 1080 | 0.80274448 | 0.78685588 | 0.78116213 |
| 1920 | 0.80249486 | 0.78672225 | 0.78108623 |

The positive endpoint reduces discrete drag by 0.7164% on the finest grid.
Doubling extent to 4 changes the baseline from 0.78672225 to 0.73625592
and gives a 0.6226% decrease for the same comparison. Outer grid spacing
changes with extent. These figures describe the stated finite boxes and
mesh family. No unbounded flow, dynamical stability, optimum or experimental
validation follows from the refinement or the residual.

### Held-out solver evaluation of the LBM candidate

| Extent | Q2 elements | Baseline CD | Candidate CD | Drop relative to baseline |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 120 | 0.79042083 | 0.78351712 | 0.87342% |
| 2 | 480 | 0.78754320 | 0.78141151 | 0.77859% |
| 2 | 1080 | 0.78685588 | 0.78107795 | 0.73431% |
| 2 | 1920 | 0.78672225 | 0.78100297 | 0.72698% |
| 4 | 1080 | 0.73664874 | 0.73189546 | 0.64526% |
| 4 | 1920 | 0.73625592 | 0.73159976 | 0.63241% |

On level 4 the candidate minus the positive endpoint gives differences of
-8.326e-5 and -7.229e-5 for extents 2 and 4 respectively. The incremental
change from t is small relative to the changes in absolute CD with mesh
and outer extent. The comparison supports a reduction from baseline in these
specific steady solves. It leaves the ranking across other solvers and the
best continuous parameters open.

### Adjoint cross-checks

For each case `--check` compares CD derivatives on the first requested level
against two fresh FEM solves per direction, perturbing sampled heights
linearly by ±1e-5 times each supplied tangent. Maximum absolute discrepancy
over eight comparisons on 120 elements was 7.86e-12. The four additional
level-2 cases above regenerate the complete nonlinear geometry. Take the
difference in drag for each p/m pair divided by 2e-5. The gaps from the
baseline 480-element adjoint are 1.14e-11 for z and 1.17e-10 for t.
The derivative is mesh dependent. For example, dCD/dz at z=0.65 changes
from -0.00254 at 120 elements to -0.000830 at 1920 elements.
