# FEM-TORSION-SQUARE — Saint-Venant torsion of a square prism (benchmark R1)

**Mission**: m30073 · **Round**: 1 · **Verdict**: PASS

Verifies the TensorFEM 3-D solid path (`HEX8` 2×2×2 / `HEX20` 3×3×3 full
integration) against the Timoshenko & Goodier (3rd ed., 1970) Sec. 117 closed
form for a square prism under a pure end torque.  Three quantities are
compared, all against the closed-form series evaluated by the repo's own
`torsion_bar` reference (itself cross-checked against the 4-digit textbook
table):

| quantity | reference | finest-mesh error (HEX8 8×8×32 / HEX20 4×4×16) |
|---|---|---|
| twist rate `theta` | `T/(GJ)` = 1.8495e-8 rad/m | 1.34% / 0.12% |
| torsion constant `J` | 0.140577 m⁴ | 1.35% / 0.12% |
| peak shear `tau_max` | 4.78615 Pa | 1.89% / 2.02% |

All six ≤ 3% gate → **PASS**.

## Files

* `case.json` — machine-inserted case spec (reference values + tolerance).
* `run.py` — one-click reproducible runner (reference verification + FE
  ladder + boundary peak recovery + verdict + figures).
* `verdict.json` — PASS/FAIL verdict (written by `run.py`).
* `gen_report.py` — regenerates the paper-quality platform report from
  `artifacts/FEM-TORSION-SQUARE/results.json` (zero hand-copying).
* `tests/test_fem_torsion_square_benchmark.py` — regression gate (6 tests).

## Reproduce

```bash
OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src python3 \
    benchmarks/FEM-TORSION-SQUARE/run.py --out artifacts/FEM-TORSION-SQUARE
OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src python3 -m pytest \
    tests/test_fem_torsion_square_benchmark.py -q
```

## Spec-note (verified)

The case spec's claim that "the 4x4x8 HEX8 mesh is already within the 3% gate"
is **not** reproduced: the code's 4-segment-per-side mesh is `4x4x16` (256
elements) and gives 4.96% twist error; an explicit `4x4x8` mesh (128 elements)
gives the same 4.97%.  The 3% gate is reached at `6x6x24` (2.33%) for HEX8 and
`3x3x12` (0.33%) for HEX20.  This is a mesh-resolution clarification, not a
reference-value error (all three reference values are verified to machine
precision).  Coarse-mesh failures are retained in `results.json` as honest
negative controls.
