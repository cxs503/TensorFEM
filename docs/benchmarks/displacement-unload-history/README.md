# Material history during displacement-controlled unloading

A pressure-versus-deflection root search can overshoot zero and drive a trial into reverse yield. Only a nonnegative unloading state or the terminal state within the pressure tolerance is committed. A negative overshoot tightens the deflection bracket. On Newton failure the next probe halves the control increment from the last accepted state, without assuming a pressure sign.

## Exact spring

Use a perfectly plastic scalar spring with stiffness 100 Pa/m and yield pressure 10 Pa. At a peak displacement of 1.1 m and pressure 10 Pa the plastic offset is exactly 1 m. Unloading to zero on the physical branch recovers the elastic 0.1 m. Substitute the spring law for the shell equilibrium solve to isolate the production bracket. The previous search committed the reverse-yield trial and reported 0.72509765625 m. The corrected search returns 1.00009765625 m with the plastic offset exactly 1 m. With a test maximum trial increment of 0.18 m, the previous search failed at its first probe; the corrected search recovers the same result. Both successful terminal estimates have a remaining pressure within 0.02 Pa.

## Two control methods on the same plate

Use an 8 × 4 mesh on a 2 × 1 × 0.020 m plate, a central 0.5 × 0.5 m patch and restrained in-plane motion. Use four midpoint layers, von Kármán kinematics, Young's modulus 206 GPa, Poisson ratio 0.3, initial DH36 yield stress 374.2 MPa at −20 °C and hardening modulus 1 GPa. Scale each prescribed deflection by elastic compliance times the analytical first-yield pressure. Load each case twice and verify both loading histories are identical. From the same peak, independently lower the applied pressure in four and eight equal decrements to exactly 0 Pa. Both paths use the same shell material. The spring provides the independent analytical control.

The bracket accepts a finite residual pressure within 0.2% of peak. The penultimate column reports that actual pressure. Four versus eight force-controlled steps change residual displacement by less than 1e−10 mm for these cases. The last column measures the difference from the eight-step zero-load solution.

| Deflection ratio | Peak (MPa) | Previous estimate (mm) | New estimate (mm) | Force control at zero (mm) | Terminal bracket pressure (Pa) | New minus force (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.418020 | 0.014449 | 0.014449 | 0.000000 | 695.82 | 0.014449 |
| 3.0 | 6.357166 | — | 30.170060 | 30.125711 | 11615.29 | 0.044350 |
| 6.0 | 13.701647 | — | 81.179569 | 81.189482 | -16115.78 | -0.009912 |

At ratios 3 and 6, the original augmented Newton iteration failed at the first unloading trial. The current estimates agree with the force-controlled displacement to within 0.045 mm. The elastic case demonstrates the finite displacement error permitted by the pressure stopping criterion even when the true permanent deflection is zero. These comparisons exercise unloading, without establishing a limit load or experimental accuracy.

[spring-before](spring-before.json) · [spring](spring.json) · [plate-before](plate-before.json) · [plate](plate.json)

```sh
python -m pip install -e .
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/benchmarks/displacement-unload-history
python -m pytest -q tests/test_gap_pp3_plate_displacement_control.py
python scripts/verify_displacement_unload_spring.py --check-against "$d/spring.json"
python scripts/verify_displacement_unload_history.py --check-against "$d/plate.json"
```

To reproduce the before records with the original driver, keep the scripts from this revision and use a separate checkout for the solver imports.

```sh
git worktree add --detach /tmp/dh36-bracket-original a373580b60bc3e5bc5c23ed956bcad901b5aefab
PYTHONPATH=/tmp/dh36-bracket-original/src python scripts/verify_displacement_unload_spring.py --check-against "$d/spring-before.json"
PYTHONPATH=/tmp/dh36-bracket-original/src python scripts/verify_displacement_unload_history.py --check-against "$d/plate-before.json"
```
